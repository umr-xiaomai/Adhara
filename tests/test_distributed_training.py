"""Exercise rank-local data differences through real Gloo collectives."""

from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from neural.config import BOS_ID, NeuralBrainConfig
from neural.model import AdharaNeuralBrain
from neural.rlvr import (
    DreamingGRPOTrainer, ToolStepObservation, _sample_group_traces_batched, agentic_reason_loop,
)
from neural.sparse_modules import update_router_bias
from neural.tokenizer import ByteBPETokenizer
from neural.trainer import (
    _adamw_groups, _contrastive_views, _load_trainer_state, _save_offline_soul,
    _save_trainer_state, _wrap_fsdp_model,
)


def _exercise_ddp(rank, folder):
    from torch.nn.parallel import DistributedDataParallel

    torch.manual_seed(812)
    cfg = NeuralBrainConfig.from_preset(
        "adhara25_tiny", vocab_size=288, d_model=32, n_layers=3, n_heads=4,
        delta_n_heads=4, delta_head_dim=8, linear_attn_ratio=2, semantic_head_dim=16,
    )
    model = DistributedDataParallel(AdharaNeuralBrain(cfg), find_unused_parameters=True)
    opt = torch.optim.AdamW(model.parameters())
    for n in (2, 3):
        x = torch.full((n, 24), 30 + rank, dtype=torch.long)
        if rank:
            x[0, 8] = BOS_ID
        views = _contrastive_views(x, 12)
        assert (views is None) == (n == 2)
        y = model(x, targets=x, contrastive_views=views, contrastive_weight=0.1)
        y["loss"].backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    rng = np.random.default_rng(812 + rank)
    _save_trainer_state(folder, opt, None, rng, 2, is_master=rank == 0)
    expected = rng.integers(0, 2000, size=5)
    dist.barrier()
    assert _load_trainer_state(folder, opt, None, rng, expected_step=2, is_master=rank == 0)
    assert np.array_equal(expected, rng.integers(0, 2000, size=5))


def _exercise(rank, folder):
    device = torch.device("cpu")
    torch.manual_seed(901)
    cfg = NeuralBrainConfig.from_preset(
        "adhara25_tiny", vocab_size=288, d_model=32, n_layers=3, n_heads=4,
        delta_n_heads=4, delta_head_dim=8, linear_attn_ratio=2, semantic_head_dim=16,
        moe_num_experts=4, moe_top_k=2, moe_expert_hidden=16, moe_aux_free_balance=True,
    )
    raw = AdharaNeuralBrain(cfg)
    decay, no_decay = _adamw_groups(raw)
    net, fsdp = _wrap_fsdp_model(raw, device=device, amp_dtype=None, local_rank=rank)
    assert fsdp and sum(p.numel() for p in decay) > 0
    assert {id(p) for p in decay + no_decay} == {id(p) for p in net.parameters()}
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0}])
    x = torch.full((3, 24), 60 + rank, dtype=torch.long)
    if rank:
        x[:2, 8] = BOS_ID
    assert _contrastive_views(x, 12) is None
    x[0, 8] = 90
    views = _contrastive_views(x, 12)
    assert views is not None and len(views[0]) == 2
    x[0, 12] = BOS_ID
    for checkpoint in (False, True):
        raw.gradient_checkpointing = checkpoint
        out = net(x, targets=x, context_dropout_split=12, contrastive_views=views, contrastive_weight=0.1)
        out["loss"].backward()
        opt.step()
        update_router_bias(net)
        opt.zero_grad(set_to_none=True)
    bias = raw.blocks[0].ffn.router_bias
    peer = bias.clone()
    dist.broadcast(peer, src=0)
    torch.testing.assert_close(peer, bias)

    rng = np.random.default_rng(700 + rank)
    torch.manual_seed(441 + rank)
    opts = dict(fsdp_root=net, is_fsdp=True, is_master=rank == 0, device=device)
    _save_trainer_state(folder, opt, None, rng, 2, **opts)
    _save_offline_soul(raw, folder, tokenizer=ByteBPETokenizer(), extra_meta={"train_steps": 2},
                       train_model=net, is_fsdp=True, is_master=rank == 0)
    expected = rng.integers(0, 2000, size=5)
    expected_t = torch.rand(3)
    dist.barrier()
    opt.state.clear()
    assert _load_trainer_state(folder, opt, None, rng, expected_step=2, **opts)
    assert opt.state and np.array_equal(expected, rng.integers(0, 2000, size=5))
    torch.testing.assert_close(expected_t, torch.rand(3))
    if rank == 0:
        AdharaNeuralBrain.load_soul(folder)

    raw.gradient_checkpointing = False
    net.eval()
    prompt = torch.tensor([[BOS_ID, 30 + rank, 60 + rank]])
    with torch.no_grad():
        first = net(prompt)["logits"][0, -1].argmax().reshape(1)
        dist.broadcast(first, src=0)
        tokens, _ = _sample_group_traces_batched(
            net, prompt, group_size=1, max_new_tokens=3, temperature=0.5, top_k=1,
            n_thought_steps=0, latent_steps=None, latent_min_steps=1, stop_token_ids={int(first)},
        )[0]
    assert (len(tokens) == 1) == (rank == 0)
    trainer = DreamingGRPOTrainer(net, is_fsdp=True, group_size=2, n_thought_steps=0, kl_beta=0)
    score = trainer._score_group_with_shared_prefill(prompt, [tokens])[0][0]
    assert len(score) == len(tokens)
    (-score.mean()).backward()
    opt.zero_grad(set_to_none=True)

    class Env:
        def step(self, text, meta, turn):
            assert turn <= rank + 1
            return ToolStepObservation(observation="next", reward=0.5, passed=False, done=turn == rank + 1)

    trace = agentic_reason_loop(
        net, Env(), prompt[0].tolist(), encode_fn=lambda _: [42], max_turns=3,
        max_new_tokens_per_turn=2, n_thought_steps=1, stop_token_ids=[int(first)], top_k=1,
    )
    assert trace.turns_used == rank + 1
    lp, ent, _ = trainer._score_multiturn_trace(
        trace.full_token_ids, trace.action_positions, turn_spans=trace.turn_action_spans, n_thought_steps=1,
    )
    assert lp.numel() == len(trace.action_positions)
    (lp.mean() + ent).backward()


def _worker(rank, folder):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(folder / "init").as_uri(), rank=rank, world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        _exercise_ddp(rank, folder / "ddp")
        _exercise(rank, folder)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_uneven_batches_generation_and_sharded_resume(tmp_path: Path):
    mp.spawn(_worker, args=(tmp_path,), nprocs=2, join=True)
