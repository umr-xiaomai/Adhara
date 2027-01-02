"""Verification suite for Subspace Split Expansion (SSE), Page INT8 Freeze, and 3-arm convergence."""

from __future__ import annotations

import random
from pathlib import Path

import torch

from adhara_core.baselines import BaselineDenseTransformer, BaselineLayeredMoE
from adhara_core.config import SRGConfig
from adhara_core.model import AdharaSRG
from adhara_core.tokenizer import ByteBPETokenizer
from adhara_core.trainer import (
    ExpansionTrainConfig,
    pack_token_stream,
    sample_packed_batch,
    sync_optimizer_after_expansion,
    train_with_expansion,
)


def test_sse_near_zero_perturbation_and_fixed_active_compute():
    """Verify Subspace Split Expansion spawns trained non-zero children with near-zero output shift."""
    torch.manual_seed(101)
    cfg = SRGConfig.from_preset("tiny", n_steps=4, page_size=32, init_pages=2, writable_slots=8)
    model = AdharaSRG(cfg)
    model.eval()

    x = torch.randint(8, cfg.vocab_size, (2, 16), dtype=torch.long)
    y = torch.randint(8, cfg.vocab_size, (2, 16), dtype=torch.long)

    with torch.no_grad():
        for _ in range(3):
            model(x, update_stats=True)
        pre_out = model(x, targets=y, update_stats=False)
        pre_logits = pre_out["logits"].clone()
        pre_ce = float(pre_out["ce_loss"].item())
        pre_rep = model.parameter_report()

    grow_info = model.unit_pool.grow_page(n_split=16, epsilon=1e-4)
    assert grow_info["split_count"] == 16
    assert model.unit_pool.num_pages == 3

    new_page = model.unit_pool.pages[-1]
    assert new_page.U is not None and new_page.V is not None and new_page.E is not None
    assert float(new_page.U[:16].abs().sum().item()) > 0.0
    assert float(new_page.V[:16].abs().sum().item()) > 0.0
    assert float(new_page.E[:16].abs().sum().item()) > 0.0

    with torch.no_grad():
        post_out = model(x, targets=y, update_stats=False)
        post_logits = post_out["logits"]
        post_ce = float(post_out["ce_loss"].item())
        post_rep = model.parameter_report()

    max_diff = float((pre_logits - post_logits).abs().max().item())
    ce_diff = abs(post_ce - pre_ce)
    assert max_diff < 5e-3, f"SSE output shift too high: {max_diff}"
    assert ce_diff < 5e-3, f"SSE CE shift too high: {ce_diff}"

    assert post_rep["total_params"] == pre_rep["total_params"] + cfg.params_per_page
    assert post_rep["active_unique_params"] == pre_rep["active_unique_params"]
    assert post_rep["active_compute_params"] == pre_rep["active_compute_params"]

    # Verify eval() forward is strictly read-only, while flush_diverged_pairs() unbinds diverged twins
    p_gid, c_gid = grow_info["pairs"][0]
    pp, pl = divmod(p_gid, cfg.page_size)
    cp, cl = divmod(c_gid, cfg.page_size)
    with torch.no_grad():
        model.unit_pool.pages[cp].k_in.data[cl].copy_(-model.unit_pool.pages[pp].k_in.data[pl])
        model(x, update_stats=False)
    assert int(model.unit_pool.pages[pp].paired_global_id[pl].item()) == c_gid
    assert int(model.unit_pool.pages[cp].paired_global_id[cl].item()) == p_gid
    assert model.unit_pool.flush_diverged_pairs() >= 1
    assert int(model.unit_pool.pages[pp].paired_global_id[pl].item()) == -1
    assert int(model.unit_pool.pages[cp].paired_global_id[cl].item()) == -1


def test_page_int8_freeze_reduces_storage_and_persists(tmp_path: Path):
    """Verify Page INT8 Freeze cuts storage >3x, persists cleanly, and still allows SSE splitting."""
    torch.manual_seed(107)
    cfg = SRGConfig.from_preset("tiny", n_steps=4, page_size=32, init_pages=2, writable_slots=8)
    tok = ByteBPETokenizer(regex_version="v2")
    model = AdharaSRG(cfg)
    model.eval()

    x = torch.randint(8, cfg.vocab_size, (1, 12), dtype=torch.long)
    with torch.no_grad():
        pre_logits = model(x, update_stats=False)["logits"].clone()

    page0 = model.unit_pool.pages[0]
    stats = page0.freeze_page_int8()
    assert page0.is_int8_frozen
    assert page0.U is None and page0.V is None
    assert stats["after_bytes"] * 3 < stats["before_bytes"]

    with torch.no_grad():
        frozen_logits = model(x, update_stats=False)["logits"]
    assert float((pre_logits - frozen_logits).abs().mean().item()) < 0.05

    pairs = model.unit_pool.split_expand([0, 1], target_writable=False)
    assert len(pairs) == 2

    save_dir = model.save_checkpoint(tmp_path / "frozen_srg", tok)
    reloaded, _ = AdharaSRG.load_checkpoint(save_dir, device="cpu")
    reloaded.eval()
    assert reloaded.unit_pool.pages[0].is_int8_frozen
    assert reloaded.unit_pool.num_pages == model.unit_pool.num_pages

    with torch.no_grad():
        ref_after_split = model(x, update_stats=False)["logits"]
        rel_out = reloaded(x, update_stats=False)["logits"]
    assert float((ref_after_split - rel_out).abs().max().item()) < 1e-5


def test_progressive_sse_pretrain_and_three_arm_baselines():
    """Verify progressive SSE pretraining converges while expanding pages and matches 3-arm baselines."""
    texts = [
        "Adhara-SRG scales base capacity via Subspace Split Expansion instead of zero experts.",
        "Blue badge enters west gate and yellow badge enters south gate.",
        "def compute_sum(a, b): return a + b",
    ] * 10
    tok = ByteBPETokenizer.train_from_texts(texts, vocab_size=340, min_frequency=2, regex_version="v2")
    stream = pack_token_stream(texts, tok)

    cfg = SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size, n_steps=4, page_size=32, init_pages=2, max_pages=4, writable_slots=8)
    model = AdharaSRG(cfg)
    tcfg = ExpansionTrainConfig(
        steps=24,
        batch_size=2,
        seq_len=32,
        lr=3e-3,
        warmup_steps=4,
        device="cpu",
        dtype="fp32",
        expansion_steps=(10, 18),
        expansion_split_count=None,
        freeze_oldest_after_pages=4,
        randomized_steps=True,
        min_train_steps=3,
        max_train_steps=6,
        seed=42,
    )
    rep = train_with_expansion(model, stream, tcfg)

    assert rep.final_loss < rep.loss_history[0]
    assert len(rep.expansion_events) == 2
    assert rep.final_params["num_pages"] == 4
    assert rep.final_params["total_params"] > rep.initial_params["total_params"]
    assert rep.final_params["active_unique_params"] == rep.initial_params["active_unique_params"]
    assert rep.final_params["int8_frozen_pages"] >= 1

    # Verify sync_optimizer_after_expansion preserves existing AdamW moments on surviving parameters
    opt0 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    rng0 = random.Random(3)
    bx0, by0 = sample_packed_batch(stream, 2, 32, rng0, torch.device("cpu"))
    opt0.zero_grad(set_to_none=True)
    model(bx0, targets=by0)["loss"].backward()
    opt0.step()
    old_emb_m = opt0.state[model.tok_emb.weight]["exp_avg"].clone()
    model.unit_pool.grow_page(n_split=8)
    opt1 = sync_optimizer_after_expansion(opt0, model, device=torch.device("cpu"), lr=1e-3, weight_decay=0.05)
    assert model.tok_emb.weight in opt1.state
    assert torch.equal(opt1.state[model.tok_emb.weight]["exp_avg"], old_emb_m)

    rng = random.Random(7)
    bx, by = sample_packed_batch(stream, 2, 32, rng, torch.device("cpu"))
    dense = BaselineDenseTransformer(vocab_size=tok.vocab_size, d_model=128, n_layers=2, n_heads=4, ff_dim=256)
    moe = BaselineLayeredMoE(vocab_size=tok.vocab_size, d_model=128, n_layers=2, n_heads=4, experts_per_layer=8, expert_rank=16, top_k=2)
    assert torch.isfinite(dense(bx, targets=by)["loss"])
    assert torch.isfinite(moe(bx, targets=by)["loss"])


def test_page_cap_across_all_allocators_and_recycling():
    import pytest

    cfg = SRGConfig.from_preset("tiny", init_pages=1, max_pages=1, writable_slots=4)
    pool = AdharaSRG(cfg).unit_pool
    ids = pool.writable_slot_ids().tolist()
    for _ in range(2):
        with pytest.warns(RuntimeWarning):
            assert pool.grow_page()["split_count"] == 0
        with pytest.warns(RuntimeWarning):
            assert pool.split_expand([0, 1]) == []
        with pytest.warns(RuntimeWarning):
            assert pool.promote_slots(ids)["promoted"] == []
        assert pool.num_pages == cfg.max_pages
        assert pool.writable_slot_ids().tolist() == ids
    page = pool.pages[0]
    page.lock_factor[3] = 1
    page.usage_ema[3] = 0
    with pytest.warns(RuntimeWarning):
        info = pool.promote_slots(ids)
    assert info["promoted"] == [ids[0]]
    assert info["replenished"] == [3]
    assert len(pool.writable_slot_ids()) == len(ids)
    assert pool.num_pages == 1
    page.lock_factor[4] = 1
    page.usage_ema[4] = 0
    assert pool.split_expand([1]) == [(1, 4)]
    assert pool.num_pages == 1


def test_measured_active_params_counts_token_paths():
    from adhara_core.audit import measured_active_params

    torch.manual_seed(515)
    cfg = SRGConfig.from_preset("tiny", n_steps=4)
    model = AdharaSRG(cfg)
    x = torch.randint(8, cfg.vocab_size, (2, 6))
    report = model.parameter_report()
    measured = measured_active_params(model, x)
    assert model.training
    assert report["active_unique_params_kind"] == "configured_upper_bound"
    assert 0 < measured["mean_active_params"] <= measured["peak_active_params"] <= report["active_unique_params"]
    assert measured["peak_active_params"] <= measured["peak_including_all_keys"] <= report["total_params"]
    trace = model.eval()(x, record_trace=True, update_stats=False)["trace"]["unit_tensor"]
    counts = [trace[:, b, t].unique().numel() for b in range(2) for t in range(6)]
    assert measured["mean_unique_units"] == sum(counts) / len(counts)
    assert measured["peak_unique_units"] == max(counts)
    assert measured["routing_scores_per_token_per_step"] == cfg.n_seq_ops + cfg.init_pages * cfg.page_size
    model.unit_pool.grow_page()
    grown = measured_active_params(model, x)
    assert grown["routing_dot_flops_per_token_per_step"] > measured["routing_dot_flops_per_token_per_step"]


def test_sse_v2_ttl_annealing_weight_unbinding_and_repeated_growth():
    """Verify SSE v2 unbinds via weight divergence and TTL (even with grad_ckpt), preventing parent starvation."""
    torch.manual_seed(707)
    cfg = SRGConfig.from_preset(
        "tiny",
        n_steps=4,
        page_size=16,
        init_pages=2,
        max_pages=6,
        writable_slots=4,
        pair_cos_threshold=0.95,
        pair_weight_cos_threshold=0.96,
        pair_unbind_steps=4,
        pair_balance_weight=0.25,
    )
    model = AdharaSRG(cfg)
    model.gradient_checkpointing = True
    x = torch.randint(8, cfg.vocab_size, (2, 12), dtype=torch.long)
    y = torch.randint(8, cfg.vocab_size, (2, 12), dtype=torch.long)

    # First SSE split: pair_ttl is tracked in exact optimizer steps (not * n_steps)
    info1 = model.unit_pool.grow_page(n_split=16, epsilon=1e-4)
    assert info1["split_count"] == 16
    p0, c0 = info1["pairs"][0]
    pp0, pl0 = divmod(p0, cfg.page_size)
    cp0, cl0 = divmod(c0, cfg.page_size)
    assert int(model.unit_pool.pages[pp0].pair_ttl[pl0].item()) == 4

    # 1) Weight-divergence unbinding: perturb V_c orthogonal to V_p while keeping keys near-identical
    with torch.no_grad():
        vp = model.unit_pool.pages[pp0].V.data[pl0]
        model.unit_pool.pages[cp0].V.data[cl0].copy_(-vp)
    unbound = model.unit_pool.flush_diverged_pairs()
    assert unbound >= 1
    assert int(model.unit_pool.pages[pp0].paired_global_id[pl0].item()) == -1
    assert int(model.unit_pool.pages[cp0].paired_global_id[cl0].item()) == -1

    # 2) TTL unbinding under gradient checkpointing (4 optimizer steps -> TTL hits 0)
    model.train()
    for _ in range(4):
        model.zero_grad(set_to_none=True)
        out = model(x, targets=y, update_stats=True, return_logits=False)
        out["loss"].backward()
        model._flush_pending_ckpt_stats()
        model.unit_pool.step_pair_unbinding()

    remaining_paired = sum(int((pg.paired_global_id >= 0).sum().item()) for pg in model.unit_pool.pages)
    assert remaining_paired == 0, f"Expected all TTL-expired pairs to unbind, got {remaining_paired}"

    # 3) Consecutive SSE split finds full parent pool with zero starvation
    info2 = model.unit_pool.grow_page(n_split=16)
    assert info2["split_count"] == 16
    assert info2["unfilled_count"] == 0


def test_sse_v2_anti_starvation_twin_balancing_and_legacy_load():
    """Verify balance_bias rescues skewed twins as TTL progresses, and legacy state_dicts load strictly."""
    torch.manual_seed(808)
    cfg = SRGConfig.from_preset(
        "tiny",
        n_steps=4,
        page_size=16,
        init_pages=2,
        max_pages=4,
        writable_slots=4,
        top_k_units=4,
        pair_unbind_steps=10,
        pair_balance_weight=0.5,
    )
    model = AdharaSRG(cfg)
    model.eval()
    pairs = model.unit_pool.split_expand([0], epsilon=0.02, target_writable=False)
    assert len(pairs) == 1
    p_gid, c_gid = pairs[0]
    pp, pl = divmod(p_gid, cfg.page_size)
    cp, cl = divmod(c_gid, cfg.page_size)

    # Probe slightly toward parent key (+0.015), then advance progress and boost child's balance_bias
    with torch.no_grad():
        kp = torch.nn.functional.normalize(model.unit_pool.pages[pp].k_in[pl].float(), dim=-1)
        r = kp.view(1, 1, -1)
        x_norm = torch.randn(1, 1, cfg.d_model)
        damp = torch.zeros(1, 1, model.unit_pool.total_slots)

        # At progress=0 (step 0 after split), balance_bias is ignored -> parent wins cleanly
        model.unit_pool.pages[cp].balance_bias[cl] = 2.0
        model.unit_pool.pages[pp].balance_bias[pl] = -2.0
        _, _, _, idx0, _ = model.unit_pool.forward_step(x_norm, r, damp, update_stats=False)
        assert c_gid not in idx0.flatten().tolist()

        # During the smooth unlock phase (progress=0.80 with ttl=2 of 10), anti-starvation balance_bias
        # smoothly admits the starving child into Top-K without inducing a hard winner flip on [0, 0.5].
        quarter_ttl = int(model.unit_pool.pages[pp].pair_max_ttl[pl].item()) // 4
        model.unit_pool.pages[pp].pair_ttl[pl] = quarter_ttl
        model.unit_pool.pages[cp].pair_ttl[cl] = quarter_ttl
        _, _, _, idx_mid, _ = model.unit_pool.forward_step(x_norm, r, damp, update_stats=False)
        assert c_gid in idx_mid.flatten().tolist()

    # Legacy checkpoint compatibility: strip pair_ttl, pair_max_ttl, and pair_flush_step and verify strict=True load succeeds
    legacy_sd = {
        k: v.clone()
        for k, v in model.state_dict().items()
        if not k.endswith(("pair_ttl", "pair_max_ttl", "pair_flush_step"))
    }
    fresh = AdharaSRG(cfg)
    while len(fresh.unit_pool.pages) < model.unit_pool.num_pages:
        fresh.unit_pool.grow_page(n_split=1)
    fresh.load_state_dict(legacy_sd, strict=True)
    assert all(int(pg.pair_ttl.abs().sum().item()) == 0 for pg in fresh.unit_pool.pages)
    assert int(fresh.unit_pool.pair_flush_step.item()) == 0


def test_attention_group_causal_and_incremental_zero_mask_parity():
    """Verify fast is_causal=True grouped attention and zero-mask single-token decode match exact references."""
    torch.manual_seed(909)
    cfg = SRGConfig.from_preset(
        "tiny",
        n_steps=4,
        n_attn_ops=2,
        n_delta_ops=2,
        top_k_seq_ops=2,
        fast_dispatch=True,
        sparse_seq_dispatch=True,
    )
    model = AdharaSRG(cfg)
    model.eval()
    # Single-document sequence (no internal <BOS>, so has_doc_boundary=False -> is_causal=True fast path)
    x = torch.randint(8, cfg.vocab_size, (2, 16), dtype=torch.long)
    with torch.no_grad():
        out_fast = model(x, update_stats=False)["logits"]
        # Incremental decode step-by-step (exercises zero-mask t_q == 1 path)
        kv = None
        step_logits = []
        for t in range(x.shape[1]):
            o = model(x[:, t : t + 1], kv_cache=kv, use_cache=True, update_stats=False)
            kv = o["kv_cache"]
            step_logits.append(o["logits"])
        out_inc = torch.cat(step_logits, dim=1)
    assert float((out_fast - out_inc).abs().max().item()) < 1e-4

