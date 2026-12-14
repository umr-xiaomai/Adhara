"""Regression tests for packed document isolation and cold recall episodes."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from neural.config import BOS_ID, EOS_ID, NeuralBrainConfig
from neural.model import AdharaNeuralBrain


def _model(*, dropout: float = 0.0) -> AdharaNeuralBrain:
    torch.manual_seed(43)
    return AdharaNeuralBrain(
        NeuralBrainConfig(
            vocab_size=264,
            d_model=24,
            n_heads=3,
            n_kv_heads=1,
            n_layers=2,
            ffn_mult=2.0,
            max_seq_len=16,
            local_window_size=5,
            dropout=dropout,
            memory_dim=8,
            memory_hidden=16,
            memory_chunk_size=3,
            memory_init_std=0.1,
            tie_embeddings=False,
        )
    )


def _recall_inputs() -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    writes = (
        torch.tensor([[BOS_ID, *range(60, 65), EOS_ID]]),
        torch.tensor([[BOS_ID, *range(70, 87), EOS_ID]]),
        torch.tensor([[BOS_ID, *range(100, 107), EOS_ID]]),
    )
    question = [BOS_ID, *range(120, 134)]
    query = torch.tensor([question + [140, EOS_ID], question + [141, EOS_ID]])
    return writes, query


@pytest.mark.parametrize("checkpointing", [False, True])
def test_packed_memory_isolates_documents_across_chunks(checkpointing: bool):
    model = _model()
    model.gradient_checkpointing = checkpointing
    # The first boundary splits a memory chunk; the second starts on a chunk boundary.
    packed = torch.tensor([
        [BOS_ID, 10, 11, 12, 13, 14, EOS_ID, BOS_ID, 40, 41, 42, 43, 44, 45, 46, EOS_ID],
        [20, 21, 22, 23, 24, EOS_ID, BOS_ID, 50, 51, 52, 53, 54, 55, 56, 57, EOS_ID],
    ])
    prefix_tokens = (10 <= packed) & (packed < 30)
    changed = torch.where(prefix_tokens, packed + 100, packed)
    suffix = torch.arange(packed.shape[1]) >= torch.tensor([[7], [6]])

    with torch.no_grad():
        expected = model(changed)["logits"][suffix]
        shared = model(packed, isolate_documents=False)["logits"][suffix]
        changed_shared = model(changed, isolate_documents=False)["logits"][suffix]
        assert not torch.allclose(shared, changed_shared)

    actual = model(packed)["logits"][suffix]
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    actual.square().mean().backward()
    grad = model.tok_emb.weight.grad
    assert grad is not None
    assert torch.count_nonzero(grad[packed[prefix_tokens]]) == 0
    assert grad[packed[suffix]].norm() > 0


def test_recall_logits_match_sequential_online_writes():
    model = _model(dropout=0.25)
    live = deepcopy(model).eval()
    live.sync_live_memory_from_init()
    writes, query = _recall_inputs()

    with torch.no_grad():
        cold = live(query, use_live_memory=True)["logits"]
        for write in writes:
            stats = live.memorize_online(write, steps=3, allow_grow=False)
            assert stats["weight_delta"] > 0
            assert stats["grown_layers"] == 0
        expected = live(query, use_live_memory=True)["logits"]
        assert not torch.allclose(expected, cold)

        write_projection_shapes = []
        hook = model.blocks[0].memory.k_proj.register_forward_pre_hook(
            lambda _module, args: write_projection_shapes.append(tuple(args[0].shape[:2]))
        )
        try:
            actual = model(query, recall_writes=writes, return_hidden=True)
        finally:
            hook.remove()
        single = model(query[:1], recall_writes=writes)["logits"]

    assert [shape for shape in write_projection_shapes if shape[0] == 1] == [
        (1, 7), (1, 16), (1, 3), (1, 9),
    ]
    assert actual.keys() == {"logits", "hidden"}
    assert actual["logits"].shape == (*query.shape, model.config.vocab_size)
    assert actual["hidden"].shape == (*query.shape, model.config.d_model)
    torch.testing.assert_close(actual["logits"], expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(single, expected[:1], rtol=1e-5, atol=1e-6)
    assert model.training


@pytest.mark.parametrize("checkpointing", [False, True])
def test_recall_gradients_and_episode_state_isolation(checkpointing: bool):
    model = _model()
    model.gradient_checkpointing = checkpointing
    writes, query = _recall_inputs()
    with torch.no_grad():
        expected = model(query, recall_writes=writes)["logits"]

    # A real live write must neither influence the episode nor be overwritten by it.
    stats = model.memorize_online([BOS_ID, 200, 201, 202, EOS_ID], steps=3, allow_grow=False)
    assert stats["weight_delta"] > 0
    before = {name: value.clone() for name, value in model.state_dict().items()}
    rope_cos = model._rope_cos

    logits = model(query, recall_writes=writes)["logits"]
    torch.testing.assert_close(logits, expected)
    logits.square().mean().backward()

    grad = model.tok_emb.weight.grad
    assert grad is not None
    for write in writes:
        write_grad = grad[write[0, 1:-1]]
        assert torch.isfinite(write_grad).all()
        assert write_grad.norm() > 0
    for block in model.blocks:
        for param in (block.memory.k_proj.weight, block.memory.v_proj.weight):
            assert param.grad is not None
            assert torch.isfinite(param.grad).all()
            assert param.grad.norm() > 0

    with torch.no_grad():
        cold = model(query, recall_writes=())["logits"]
        assert not torch.allclose(logits, cold)
        torch.testing.assert_close(model(query, recall_writes=writes)["logits"], expected)
    assert model._rope_cos is rope_cos
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
