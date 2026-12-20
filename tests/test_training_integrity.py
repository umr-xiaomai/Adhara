"""End-to-end checks for restart, recomputation, and cached inference."""

import copy
import json

import pytest
import torch

from neural.config import NeuralBrainConfig
from neural.model import AdharaNeuralBrain
from neural.sparse_modules import block_sparse_gqa_attention, update_router_bias
from neural.trainer import train_from_scratch


def _brain(experts, top_k):
    return AdharaNeuralBrain(NeuralBrainConfig.from_preset(
        "adhara25_reasoner_tiny", d_model=32, n_layers=3, n_heads=4, delta_n_heads=4,
        delta_head_dim=8, linear_attn_ratio=2, latent_recur_steps=2, dropout=0.0,
        moe_num_experts=experts, moe_top_k=top_k, moe_expert_hidden=16, moe_aux_free_balance=True,
    ))


@pytest.mark.parametrize("thoughts, experts, top_k", [(0, 8, 2), (2, 8, 2), (4, 8, 2), (2, 128, 6)])
def test_recomputed_router_and_prompt_kv_match_eager(thoughts, experts, top_k):
    torch.manual_seed(17)
    brain = _brain(experts, top_k)
    replay = copy.deepcopy(brain)
    replay.gradient_checkpointing = True
    ids = torch.randint(10, 220, (2, 20))
    results = []
    for model in (brain, replay):
        out = model(ids[:, :10], coconut_suffix_ids=ids[:, 10:-1], coconut_suffix_targets=ids[:, 10:],
                    coconut_thought_steps=thoughts)
        out["loss"].backward()
        router = model.blocks[0].ffn
        assert not router.router_bias.any()
        results.append((out["logits"], router.router.weight.grad.clone(), router._router_load.clone()))
        update_router_bias(model)
        assert router.router_bias.any()
    for ref, actual in zip(*results):
        torch.testing.assert_close(ref, actual)


def test_sparse_retrieval_is_chunk_invariant_and_document_safe():
    torch.manual_seed(15)
    q, k, v = torch.randn(3, 1, 2, 192, 8)
    scorer = torch.randn(2, 8)

    def run(start, end, docs=None):
        return block_sparse_gqa_attention(
            q[:, :, start:end], k[:, :, :end], v[:, :, :end], q_offset=start,
            block_size=16, top_k_blocks=2, local_window=32, block_scorer=scorer,
            sub_tile=12, doc_ids=docs,
        )

    full = run(0, 192)
    pieces = [run(0, 95), run(95, 109), *(run(pos, pos + 1) for pos in range(109, 192))]
    torch.testing.assert_close(torch.cat(pieces, dim=2), full, atol=1e-6, rtol=1e-5)
    docs = (torch.arange(192)[None] >= 43).long()
    before = run(0, 192, docs)
    k[:, :, :43].mul_(-100)
    v[:, :, :43].add_(100)
    torch.testing.assert_close(run(0, 192, docs)[:, :, 43:], before[:, :, 43:], atol=0, rtol=0)


def test_resume_matches_uninterrupted_and_rejects_mixed_checkpoints(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(json.dumps({"text": f"Quiet garden {i} with many flowers."}) for i in range(80)))
    opts = dict(corpus_paths=[path], preset="adhara25_tiny", device="cpu", dtype="fp32", seed=13,
                grad_accum=1, batch_size=2, seq_len=24, grad_checkpoint=True, warmup_steps=4,
                val_split=0.0, num_workers=1, vocab_size=300, lr=0.002, verbose=False)
    full, split = tmp_path / "full", tmp_path / "split"
    train_from_scratch(soul_dir=full, steps=5, **opts)
    train_from_scratch(soul_dir=split, steps=2, schedule_steps=5, **opts)
    state = split / "trainer_state.pt"
    state.rename(split / "trainer_state.pt.pending")
    train_from_scratch(soul_dir=split, steps=3, **opts)
    ref = torch.load(full / "soul.pt", weights_only=True)["state_dict"]
    actual = torch.load(split / "soul.pt", weights_only=True)["state_dict"]
    for key in ref:
        torch.testing.assert_close(actual[key], ref[key], rtol=0, atol=0, msg=key)
    payload = torch.load(state, weights_only=True)
    payload["absolute_step"] = 2
    torch.save(payload, state)
    with pytest.raises(ValueError) as caught:
        train_from_scratch(soul_dir=split, steps=1, **opts)
    assert "absolute_step" in str(caught.value)
