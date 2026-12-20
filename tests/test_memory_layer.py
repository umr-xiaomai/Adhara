"""CPU checks for packed and functional neural memory."""

from __future__ import annotations

import pytest
import torch

from neural.config import NeuralBrainConfig
from neural.memory_layer import NeuralLongTermMemory


@pytest.fixture
def memory() -> NeuralLongTermMemory:
    torch.manual_seed(43)
    config = NeuralBrainConfig(
        d_model=12,
        n_heads=3,
        n_layers=1,
        affect_dim=4,
        memory_dim=6,
        memory_hidden=7,
        memory_chunk_size=4,
        memory_max_lr=0.6,
        memory_init_std=0.25,
    )
    layer = NeuralLongTermMemory(config)
    with torch.no_grad():
        layer.gate_proj.weight.normal_(std=0.2)
    return layer


@pytest.fixture
def packed_inputs(memory):
    bos = torch.zeros(3, 19, dtype=torch.bool)
    bos[0, [0, 2, 5, 6, 7, 12]] = True
    bos[1, [0, 4, 9, 14, 17]] = True
    bos[2, 0] = True
    x = torch.randn(3, 19, memory.d_model)
    affect = torch.randn(3, memory.affect_dim)
    return x, affect, bos.cumsum(dim=1)


@torch.no_grad()
def _isolated_fragments(memory, x, affect, doc_ids):
    # Run each document separately while preserving the packed chunk alignment.
    q, k, v, alpha, eta, theta, read_gate = memory._project(x, affect)
    output = torch.empty_like(q)
    surprises = torch.empty_like(alpha)
    priors = memory.W1_init.unsqueeze(0), memory.W2_init.unsqueeze(0)
    step = memory.chunk_size

    for row, ids in enumerate(doc_ids.tolist()):
        changes = [i for i in range(1, len(ids)) if ids[i - 1] != ids[i]]
        for start, end in zip([0, *changes], [*changes, len(ids)]):
            W1, W2 = priors
            S1, S2 = torch.zeros_like(W1), torch.zeros_like(W2)
            for chunk_start in range(start // step * step, end, step):
                stop = min(chunk_start + step, end)
                fragment = (slice(row, row + 1), slice(max(chunk_start, start), stop))
                output[fragment] = memory._mlp_read(q[fragment], W1, W2)
                error = memory._mlp_read(k[fragment], W1, W2) - v[fragment]
                surprises[fragment] = 0.5 * error.square().sum(dim=-1)
                if stop < end:
                    W1, W2, S1, S2, _ = memory._chunk_surprise_step(
                        k[fragment], v[fragment], alpha[fragment], eta[fragment], theta[fragment],
                        W1, W2, S1, S2, priors=priors,
                    )
    mean_surprise = torch.stack([chunk.mean() for chunk in surprises.split(step, dim=1)]).mean()
    return memory.o_proj(output) * read_gate, mean_surprise


def test_packed_memory_matches_isolated_chunk_fragments(memory, packed_inputs):
    x, affect, doc_ids = packed_inputs
    actual = memory(x, affect, doc_ids=doc_ids)
    expected = _isolated_fragments(memory, x, affect, doc_ids)
    torch.testing.assert_close(actual, expected)


def test_document_boundary_blocks_gradients_and_keeps_same_document_writes(memory, packed_inputs):
    x, affect, doc_ids = packed_inputs
    x.requires_grad_()
    output, _ = memory(x, affect, doc_ids=doc_ids)
    grad, = torch.autograd.grad(output[0, 10:12].square().sum(), x)

    # Tokens 10 and 11 read the write at 7. Other tokens in their chunk cannot affect them yet.
    active = torch.zeros_like(doc_ids, dtype=torch.bool)
    active[0, [7, 10, 11]] = True
    assert torch.count_nonzero(grad[~active]) == 0
    assert (grad[active].abs().sum(dim=-1) > 0).all()


@pytest.mark.parametrize("autocast", [False, True])
def test_single_document_ids_preserve_unpacked_memory_math(memory, packed_inputs, autocast):
    x, affect, _ = packed_inputs
    memory.chunk_size = 3
    doc_ids = torch.arange(x.shape[0]).unsqueeze(1).expand(x.shape[:2])
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        packed = memory(x, affect, doc_ids=doc_ids)
        unpacked = memory(x, affect)
    torch.testing.assert_close(packed, unpacked, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_episode_matches_live_core_writes_and_batched_reads(memory, dtype):
    memory.to(dtype=dtype)
    state = None
    for write_args in ({}, {"steps": 2}):
        x = torch.randn(1, 9, memory.d_model, dtype=dtype)
        affect = torch.randn(1, memory.affect_dim, dtype=dtype)
        live_before = {name: value.clone() for name, value in memory.named_buffers()}

        output, state = memory.episode_step(x, affect, state, write=True, **write_args)

        for name, value in memory.named_buffers():
            torch.testing.assert_close(value, live_before[name], rtol=0, atol=0)
        assert memory.num_memory_banks == 1

        stats = memory.memorize_online(x, affect, steps=write_args.get("steps", 3), reward_scale=1.0)
        assert stats["routed_bank"] == 0
        assert stats["weight_delta"] > 0
        live_state = memory.live_W1, memory.live_W2, memory.live_S1, memory.live_S2
        torch.testing.assert_close(state, live_state, rtol=0, atol=0)
        live_output, _ = memory(x, affect, use_live_memory=True)
        torch.testing.assert_close(output, live_output, rtol=0, atol=0)

    query = torch.randn(3, 5, memory.d_model, dtype=dtype)
    query_affect = torch.randn(3, memory.affect_dim, dtype=dtype)
    output, next_state = memory.episode_step(query, query_affect, state, write=False)
    assert next_state is state
    live_output, _ = memory(query, query_affect, use_live_memory=True)
    torch.testing.assert_close(output, live_output, rtol=0, atol=0)


def test_episode_query_backpropagates_through_writes_and_prior(memory):
    first = torch.randn(1, 5, memory.d_model, requires_grad=True)
    second = torch.randn(1, 7, memory.d_model, requires_grad=True)
    write_affect = torch.randn(1, memory.affect_dim, requires_grad=True)
    query = torch.randn(2, 3, memory.d_model, requires_grad=True)
    query_affect = torch.randn(2, memory.affect_dim, requires_grad=True)

    _, first_state = memory.episode_step(first, write_affect, None, write=True)
    _, state = memory.episode_step(second, write_affect, first_state, write=True)
    output, _ = memory.episode_step(query, query_affect, state, write=False)
    output.square().sum().backward()

    for tensor in (first, second, write_affect, query, query_affect, *memory.parameters()):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
        assert torch.count_nonzero(tensor.grad) > 0
    assert torch.count_nonzero(memory.gate_proj.bias.grad) == 4


def test_dtype_cast_preserves_learned_fast_weights_and_momentum(memory):
    memory.spawn_memory_bank()
    memory.live_updates.fill_(3)
    with torch.no_grad():
        memory.live_W1[0, 0].add_(1e-5)
        memory.live_S1[0, 1] = 0.0000123456
    states = [memory.live_W1, memory.live_W2, memory.live_S1, memory.live_S2, memory.grown_banks[0]["W2"]]
    before = [s.clone() for s in states]
    memory.bfloat16().half().float()
    actual = [memory.live_W1, memory.live_W2, memory.live_S1, memory.live_S2, memory.grown_banks[0]["W2"]]
    torch.testing.assert_close(before, actual, rtol=0, atol=0)
