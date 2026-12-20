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

    # Verify Paired Exclusion automatically unbinds once twin keys specialize below cosine threshold
    p_gid, c_gid = grow_info["pairs"][0]
    pp, pl = divmod(p_gid, cfg.page_size)
    cp, cl = divmod(c_gid, cfg.page_size)
    with torch.no_grad():
        model.unit_pool.pages[cp].k_in.data[cl].copy_(-model.unit_pool.pages[pp].k_in.data[pl])
        model(x, update_stats=False)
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
