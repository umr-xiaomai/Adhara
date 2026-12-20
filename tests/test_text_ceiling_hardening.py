"""Comprehensive regression & hardening tests for Adhara2.5 pure-text ceiling upgrades.

Covers:
1. Fine-grained doc-isolated Learned NSA++ (0.0 cross-<BOS> leakage in compressed branch & strict sub-tile causality).
2. Zero-sync sorted-dispatch MoE mathematical equivalence + DeepSeek-V3 style aux-loss-free dynamic router bias.
3. FSDP/DDP-safe unified AdharaNeuralBrain.forward() dispatch (Context-Dropout, InfoNCE, exact t->t+1 Coconut).
4. GICSB v2 portable bus fast-weight memory (bus_live_S Delta-Rule overwrite, zero-text v2 cartridge hot-plug
   across deeper/wider PCIe bus, v1 backward compatibility, strict save_soul/load_soul round-trip).
5. Unified SemanticHead micro-expert routing (causality, KV-cache equivalence, grow_d_model migration).
6. Open JSONL RLVR datasets (math/python_tests/exact/multiple choice), secret-stripped Python sandbox, per-turn continuous
   thought agentic GRPO, streaming <MEM>-aligned Coconut stage, and mixed/agentic GRPO stage + CLI flags.
7. Frontier cluster presets (adhara25_1b, adhara25_3b_moe, adhara25_7b_moe) config & param-scale checks.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from neural.config import AI_ID, BOS_ID, EOS_ID, MEM_ID, USER_ID, NeuralBrainConfig
from neural.growth import grow_d_model
from neural.model import AdharaNeuralBrain
from neural.rlvr import (
    DreamingGRPOTrainer,
    ExactStringVerifier,
    VerifierToolEnv,
    _run_sandboxed_python,
    load_rlvr_tasks_from_jsonl,
)
from neural.soul_bus import export_soul_cartridge, mount_soul_cartridge
from neural.sparse_modules import (
    AdditiveMoEBank,
    SparseMoESwiGLU,
    _dispatch_moe_experts,
    block_sparse_gqa_attention,
)
from neural.tokenizer import ByteBPETokenizer
from neural.trainer import _build_parser, train_coconut_stage, train_grpo_stage


def test_nsa_comp_branch_zero_cross_doc_leakage_and_sub_tile_causality() -> None:
    torch.manual_seed(101)
    # seq_len=96 with local_window=16, block_size=8, top_k_blocks=2 guarantees doc 1 tiles
    # have n_hist_blks >= 4 > k_top + 1, exercising the Learned NSA++ compressed summary branch!
    bsz, n_heads, seq_len, head_dim = 2, 4, 96, 16
    q = torch.randn(bsz, n_heads, seq_len, head_dim)
    k_a = torch.randn(bsz, n_heads, seq_len, head_dim)
    v_a = torch.randn(bsz, n_heads, seq_len, head_dim)

    # Pack two documents: doc 0 in [0..47], doc 1 in [48..95]
    doc_ids = torch.zeros((bsz, seq_len), dtype=torch.long)
    doc_ids[:, 48:] = 1

    # Perturb doc 0 heavily while keeping doc 1 identical
    k_b = k_a.clone()
    v_b = v_a.clone()
    k_b[:, :, :48, :] = torch.randn(bsz, n_heads, 48, head_dim) * 5.0
    v_b[:, :, :48, :] = torch.randn(bsz, n_heads, 48, head_dim) * 5.0

    scorer = torch.nn.Parameter(torch.randn(n_heads, head_dim) * 0.25)

    out_a = block_sparse_gqa_attention(
        q,
        k_a,
        v_a,
        local_window=16,
        block_size=8,
        top_k_blocks=2,
        doc_ids=doc_ids,
        block_scorer=scorer,
        sub_tile=8,
    )
    out_b = block_sparse_gqa_attention(
        q,
        k_b,
        v_b,
        local_window=16,
        block_size=8,
        top_k_blocks=2,
        doc_ids=doc_ids,
        block_scorer=scorer,
        sub_tile=8,
    )
    # Document 1 outputs must have ZERO leakage from Document 0 (even through compressed summary branch!)
    doc2_diff = float((out_a[:, :, 48:, :] - out_b[:, :, 48:, :]).abs().max().item())
    assert doc2_diff < 1e-6, f"cross-document leakage detected in NSA++ compressed branch: {doc2_diff}"

    # Strict causality with fine-grained sub_tile=8: perturbing tokens >= 64 must not affect tokens < 64
    k_fut = k_a.clone()
    v_fut = v_a.clone()
    q_fut = q.clone()
    q_fut[:, :, 64:, :] = torch.randn_like(q_fut[:, :, 64:, :]) * 3.0
    k_fut[:, :, 64:, :] = torch.randn_like(k_fut[:, :, 64:, :]) * 3.0
    v_fut[:, :, 64:, :] = torch.randn_like(v_fut[:, :, 64:, :]) * 3.0
    out_fut = block_sparse_gqa_attention(
        q_fut,
        k_fut,
        v_fut,
        local_window=16,
        block_size=8,
        top_k_blocks=2,
        doc_ids=doc_ids,
        block_scorer=scorer,
        sub_tile=8,
    )
    causal_diff = float((out_a[:, :, :64, :] - out_fut[:, :, :64, :]).abs().max().item())
    assert causal_diff == 0.0, f"future leakage detected under sub_tile=8: {causal_diff}"

    # Verify full AdharaNeuralBrain packed-document isolation with Learned NSA++ + sub_tile=8
    cfg = NeuralBrainConfig.from_preset(
        "adhara25_tiny",
        vocab_size=288,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=4,
        linear_attn_ratio=3,
        delta_n_heads=4,
        delta_head_dim=16,
        local_window_size=16,
        sparse_attn_block_size=8,
        sparse_attn_top_k=2,
        sparse_attn_learned_compress=True,
        sparse_attn_sub_tile=8,
        affect_dim=0,
    )
    model = AdharaNeuralBrain(cfg).eval()
    seq_a = torch.randint(8, 200, (1, 96), dtype=torch.long)
    seq_a[0, 0] = BOS_ID
    seq_a[0, 48] = BOS_ID
    seq_b = seq_a.clone()
    seq_b[0, 1:48] = torch.randint(8, 200, (47,), dtype=torch.long)
    with torch.no_grad():
        la = model(seq_a, use_live_memory=False, isolate_documents=True)["logits"]
        lb = model(seq_b, use_live_memory=False, isolate_documents=True)["logits"]
    full_doc2_diff = float((la[:, 48:, :] - lb[:, 48:, :]).abs().max().item())
    assert full_doc2_diff < 1e-5, f"full model cross-doc bleed: {full_doc2_diff}"


def test_zero_sync_moe_dispatch_equivalence_and_aux_free_balancing() -> None:
    torch.manual_seed(202)
    n_tok, d_model, h_dim, n_exp, top_k = 37, 32, 48, 8, 2
    flat_x = torch.randn(n_tok, d_model, requires_grad=True)
    w1 = torch.randn(n_exp, h_dim, d_model, requires_grad=True)
    w2 = torch.randn(n_exp, d_model, h_dim, requires_grad=True)
    w3 = torch.randn(n_exp, h_dim, d_model, requires_grad=True)
    # Intentionally omit experts 3 and 7 to verify empty-bucket handling
    allowed = torch.tensor([0, 1, 2, 4, 5, 6], dtype=torch.long)
    top_idx = allowed[torch.randint(0, len(allowed), (n_tok, top_k))]
    top_w = F.softmax(torch.randn(n_tok, top_k), dim=-1)

    # Zero-sync sorted dispatch (signature: x_flat, topk_idx, topk_weights, routed_w1, routed_w3, routed_w2)
    y_fast = _dispatch_moe_experts(flat_x, top_idx, top_w, w1, w3, w2)

    # Explicit naive reference loop
    y_ref = torch.zeros_like(flat_x)
    for e in range(n_exp):
        hit = top_idx == e
        if not bool(hit.any()):
            continue
        tok_pos, slot_pos = hit.nonzero(as_tuple=True)
        xe = flat_x[tok_pos]
        we = top_w[tok_pos, slot_pos].unsqueeze(-1)
        out_e = F.linear(F.silu(F.linear(xe, w1[e])) * F.linear(xe, w3[e]), w2[e])
        y_ref.index_add_(0, tok_pos, (out_e * we).to(dtype=y_ref.dtype))

    assert torch.allclose(y_fast, y_ref, atol=5e-4, rtol=1e-5)

    # Gradient equivalence
    grad_out = torch.randn_like(y_fast)
    g_fast = torch.autograd.grad((y_fast * grad_out).sum(), (flat_x, w1, w2, w3), retain_graph=True)
    g_ref = torch.autograd.grad((y_ref * grad_out).sum(), (flat_x, w1, w2, w3))
    for gf, gr in zip(g_fast, g_ref):
        assert torch.allclose(gf, gr, atol=5e-3, rtol=1e-4)

    # Test AdditiveMoEBank compatibility with _dispatch_moe_experts
    bank = AdditiveMoEBank(d_model, num_experts=4, top_k=2, expert_hidden=64)
    bank.routed_w2.data.normal_(std=0.02)
    xb = torch.randn(24, d_model)
    yb = bank(xb)
    assert yb.shape == xb.shape and float(yb.abs().sum().item()) > 0.0

    # Test DeepSeek-V3 aux-loss-free dynamic router_bias load balancing
    cfg_leg = NeuralBrainConfig.from_preset(
        "adhara25_tiny",
        vocab_size=288,
        d_model=d_model,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        moe_num_experts=6,
        moe_top_k=2,
        moe_expert_hidden=64,
        moe_aux_free_balance=False,
    )
    moe_legacy = SparseMoESwiGLU(cfg_leg)
    assert "router_bias" not in moe_legacy.state_dict()

    cfg_bal = NeuralBrainConfig.from_preset(
        "adhara25_tiny",
        vocab_size=288,
        d_model=d_model,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        moe_num_experts=6,
        moe_top_k=2,
        moe_expert_hidden=64,
        moe_aux_loss_weight=0.0,
        moe_aux_free_balance=True,
    )
    moe_bal = SparseMoESwiGLU(cfg_bal)
    moe_bal.aux_free_bias_lr = 0.05
    assert "router_bias" in moe_bal.state_dict()
    # Skew initial router_bias strongly toward expert 0 while router.weight varies per token
    with torch.no_grad():
        moe_bal.router.weight.normal_(std=0.25)
        moe_bal.router_bias.copy_(torch.tensor([0.8, -0.16, -0.16, -0.16, -0.16, -0.16]))

    moe_bal.train()
    x_probe = torch.randn(4, 32, d_model)
    with torch.no_grad():
        scores_before = F.softmax(moe_bal.router(x_probe.reshape(-1, d_model)).float(), dim=-1) + moe_bal.router_bias
        top_before = torch.topk(scores_before, k=2, dim=-1).indices
        load_before = torch.bincount(top_before.reshape(-1), minlength=6).float()
        imbalance_before = float((load_before.max() - load_before.min()).item())

    from neural.sparse_modules import update_router_bias

    for _ in range(60):
        out_m = moe_bal(torch.randn(4, 32, d_model))
        out_m.sum().backward()
        update_router_bias(moe_bal)
        moe_bal.zero_grad(set_to_none=True)
        assert moe_bal.last_aux_loss is None
        assert out_m.shape == (4, 32, d_model)

    with torch.no_grad():
        scores_after = F.softmax(moe_bal.router(x_probe.reshape(-1, d_model)).float(), dim=-1) + moe_bal.router_bias
        top_after = torch.topk(scores_after, k=2, dim=-1).indices
        load_after = torch.bincount(top_after.reshape(-1), minlength=6).float()
        imbalance_after = float((load_after.max() - load_after.min()).item())

    assert imbalance_after < imbalance_before * 0.5, (
        f"expected aux-free router_bias to reduce load imbalance: {imbalance_before} -> {imbalance_after}"
    )


def test_unified_fsdp_safe_forward_context_dropout_contrastive_and_coconut() -> None:
    torch.manual_seed(303)
    cfg = NeuralBrainConfig.from_preset(
        "adhara25_reasoner_tiny",
        vocab_size=288,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        linear_attn_ratio=1,
        delta_n_heads=4,
        delta_head_dim=16,
        affect_dim=0,
        semantic_head_dim=32,
        latent_recur_steps=2,
        latent_recur_mixer=True,
        enable_thought_proj=True,
    )
    model = AdharaNeuralBrain(cfg).eval()
    x = torch.randint(8, 250, (2, 24), dtype=torch.long)
    y = torch.randint(8, 250, (2, 24), dtype=torch.long)
    va, vb = x[:, :12], x[:, 4:16]

    # 1. Unified forward(context_dropout_split + contrastive_views) == direct calls
    out_unified = model(
        x,
        targets=y,
        use_live_memory=False,
        context_dropout_split=10,
        contrastive_views=(va, vb),
        contrastive_weight=0.1,
    )
    out_direct = model.forward_context_dropout(x, targets=y, split_idx=10)
    c_direct = model.contrastive_loss(va, vb)
    expected_loss = out_direct["loss"] + 0.1 * c_direct
    assert float((out_unified["loss"] - expected_loss).abs().item()) < 1e-5

    # 2. Unified Coconut forward exact t -> t+1 alignment + gradient into thought_proj
    model.train()
    prompt = x[:, :10]
    ans_tgt = x[:, 10:18]
    ans_in = ans_tgt[:, :-1]
    out_coco = model(
        prompt,
        use_live_memory=False,
        coconut_thought_steps=3,
        coconut_suffix_ids=ans_in,
        coconut_suffix_targets=ans_tgt,
    )
    assert out_coco["logits"].shape == (2, 8, cfg.vocab_size)
    # Cross-check exact alignment against manual forward_with_continuous_thought + rest
    pref = model.forward_with_continuous_thought(prompt, n_thought_steps=3, use_live_memory=False)
    rest = model(ans_in, past_kv=pref["present_kv"], use_live_memory=False, isolate_documents=False)
    ref_logits = torch.cat([pref["logits"][:, -1:, :], rest["logits"]], dim=1)
    assert float((out_coco["logits"] - ref_logits).abs().max().item()) < 1e-5

    model.zero_grad(set_to_none=True)
    out_coco["loss"].backward()
    assert model.thought_proj is not None
    assert model.thought_proj.fc2.weight.grad is not None
    assert float(model.thought_proj.fc2.weight.grad.abs().sum().item()) > 0.0


def test_gicsb_v2_portable_bus_memory_hotplug_widening_and_v1_compat(tmp_path: Path) -> None:
    torch.manual_seed(404)
    cfg_a = NeuralBrainConfig.from_preset(
        "adhara25_tiny",
        vocab_size=288,
        d_model=96,
        n_heads=4,
        n_kv_heads=2,
        n_layers=4,
        linear_attn_ratio=3,
        delta_n_heads=4,
        delta_head_dim=24,
        affect_dim=0,
        soul_bus_dim=32,
        soul_bus_slots=2,
        soul_bus_memory=True,
    )
    cfg_b = NeuralBrainConfig.from_preset(
        "adhara25_tiny",
        vocab_size=288,
        d_model=144,
        n_heads=4,
        n_kv_heads=2,
        n_layers=6,
        linear_attn_ratio=5,
        delta_n_heads=4,
        delta_head_dim=36,
        affect_dim=0,
        soul_bus_dim=64,
        soul_bus_slots=2,
        soul_bus_memory=True,
    )
    gen_a = AdharaNeuralBrain(cfg_a).eval()
    gen_b = AdharaNeuralBrain(cfg_b).eval()

    # Grow a bus expert + write live episodic memory into Gen-A's portable Soul Bus
    gen_a.grow_bus_experts(rank=8, label="gen_a_skill")
    with torch.no_grad():
        for blk in gen_a.blocks:
            if blk.soul_bus is not None:
                for exp in blk.soul_bus.bus_experts:
                    exp.up.weight.normal_(std=0.05)

    sample_ids = torch.randint(8, 250, (1, 16), dtype=torch.long)
    with torch.no_grad():
        logits_no_mem = gen_a(sample_ids, use_live_memory=False, use_bus_memory=False)["logits"]

    mem_rep = gen_a.memorize_bus_online(sample_ids, beta=0.6, decay=0.95)
    assert mem_rep["slots_updated"] == 2
    assert all(float(d["state_norm"]) > 0.0 for d in mem_rep["details"])

    with torch.no_grad():
        logits_with_mem = gen_a(sample_ids, use_live_memory=False, use_bus_memory=True)["logits"]
    assert float((logits_with_mem - logits_no_mem).abs().max().item()) > 1e-4

    # Export v2 cartridge -> verify zero raw text/tokens -> mount onto deeper & 2x wider PCIe Gen-B
    cart_path = tmp_path / "soul_v2.soulbus.pt"
    saved_cart = export_soul_cartridge(gen_a, cart_path, extra_meta={"label": "gen_a_full_soul"})
    assert saved_cart.is_file()
    raw_payload = torch.load(cart_path, map_location="cpu", weights_only=True)
    assert raw_payload["format"] == "adhara_soul_cartridge_v2"
    assert raw_payload["total_bus_memories"] == 2
    assert "text" not in raw_payload and "tokens" not in raw_payload and "history" not in raw_payload

    mnt_rep = mount_soul_cartridge(gen_b, cart_path, clear_existing=True)
    assert mnt_rep["mounted_experts"] == 2
    assert mnt_rep["mounted_bus_memories"] == 2
    assert mnt_rep["pcie_zero_padded"] is True

    # Verify bit-exact bus_live_S transfer into low PCIe heads [0:2] and exact 0.0 padding in new heads [2:4]
    a_slots = [blk.soul_bus for blk in gen_a.blocks if blk.soul_bus is not None]
    b_slots = [blk.soul_bus for blk in gen_b.blocks if blk.soul_bus is not None]
    for sa, sb in zip(a_slots, b_slots):
        assert sa.bus_live_S is not None and sb.bus_live_S is not None
        assert sb.bus_live_S.shape == (4, 16, 16)
        assert float((sb.bus_live_S[:2] - sa.bus_live_S).abs().max().item()) == 0.0
        assert float(sb.bus_live_S[2:].abs().max().item()) == 0.0

    # Strict save_soul / load_soul exact 0.0 round-trip with bus_live_S + bus_mem_src_heads
    soul_dir = tmp_path / "gen_b_mounted_soul"
    with torch.no_grad():
        pre_logits = gen_b(sample_ids, use_live_memory=False, use_bus_memory=True)["logits"]
    gen_b.save_soul(soul_dir, tokenizer=ByteBPETokenizer())
    loaded_b, _, _ = AdharaNeuralBrain.load_soul(soul_dir, device="cpu")
    loaded_b.eval()
    with torch.no_grad():
        post_logits = loaded_b(sample_ids, use_live_memory=False, use_bus_memory=True)["logits"]
    assert float((post_logits - pre_logits).abs().max().item()) == 0.0

    # Backward compatibility: mount a v1 cartridge (without bus_memories key)
    v1_payload = dict(raw_payload)
    v1_payload["format"] = "adhara_soul_cartridge_v1"
    v1_payload.pop("bus_memories", None)
    v1_path = tmp_path / "soul_v1.soulbus.pt"
    torch.save(v1_payload, v1_path)
    mnt_v1 = mount_soul_cartridge(gen_b, v1_path, clear_existing=True)
    assert mnt_v1["mounted_experts"] == 2 and mnt_v1["mounted_bus_memories"] == 0


def test_unified_semantic_routing_causality_kv_equiv_and_growth_migration(tmp_path: Path) -> None:
    torch.manual_seed(505)
    cfg = NeuralBrainConfig.from_preset(
        "adhara25_tiny",
        vocab_size=288,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=4,
        linear_attn_ratio=3,
        delta_n_heads=4,
        delta_head_dim=16,
        affect_dim=0,
        semantic_head_dim=32,
        unified_semantic_routing=True,
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_hidden=48,
        moe_aux_free_balance=True,
        soul_bus_dim=32,
        soul_bus_slots=2,
        soul_bus_memory=True,
    )
    model = AdharaNeuralBrain(cfg).eval()
    # Grow micro-experts across all layers -> must use SemanticHead routing_dim=32 instead of d_model=64!
    model.grow_micro_experts(rank=8, label="sem_routed_skill", layers=list(range(cfg.n_layers)))
    for blk in model.blocks:
        assert len(blk.ffn.micro_experts) == 1
        exp = blk.ffn.micro_experts[0]
        assert exp.routing_dim == 32 and tuple(exp.centroid.shape) == (64,)
        with torch.no_grad():
            exp.up.weight.normal_(std=0.05)
            exp.set_centroid(torch.randn(32))
            assert exp.routing_dim == 32 and float(exp.centroid[32:].abs().max().item()) == 0.0

    # Strict causality check under unified_semantic_routing=True
    seq_a = torch.randint(8, 250, (1, 16), dtype=torch.long)
    seq_b = seq_a.clone()
    seq_b[:, 10:] = torch.randint(8, 250, (1, 6), dtype=torch.long)
    with torch.no_grad():
        la = model(seq_a, use_live_memory=False, isolate_documents=False)["logits"]
        lb = model(seq_b, use_live_memory=False, isolate_documents=False)["logits"]
    assert float((la[:, :10, :] - lb[:, :10, :]).abs().max().item()) < 1e-5

    # Full sequence vs prefill + decode KV-cache equivalence
    with torch.no_grad():
        pref = model(seq_a[:, :10], use_live_memory=False, isolate_documents=False)
        dec = model(seq_a[:, 10:], past_kv=pref["present_kv"], use_live_memory=False, isolate_documents=False)
        cat_logits = torch.cat([pref["logits"], dec["logits"]], dim=1)
    assert float((cat_logits - la).abs().max().item()) < 1e-4

    # Write bus_live_S & skew router_bias, then grow width 64 -> 96 and verify full preservation!
    model.memorize_bus_online(seq_a, beta=0.5)
    with torch.no_grad():
        model.blocks[0].ffn.router_bias.copy_(torch.tensor([0.3, -0.1, 0.2, -0.4]))
        saved_bus_S = [
            blk.soul_bus.bus_live_S.clone() for blk in model.blocks if blk.soul_bus is not None and blk.soul_bus.bus_live_S is not None
        ]

    grow_rep = grow_d_model(model, 96)
    assert grow_rep["new_d_model"] == 96
    assert model.blocks[0].ffn.micro_experts[0].routing_dim == 32
    assert tuple(model.blocks[0].ffn.micro_experts[0].centroid.shape) == (96,)
    assert float(model.blocks[0].ffn.micro_experts[0].centroid[32:].abs().max().item()) == 0.0
    assert float((model.blocks[0].ffn.router_bias - torch.tensor([0.3, -0.1, 0.2, -0.4])).abs().max().item()) == 0.0
    grown_bus_S = [
        blk.soul_bus.bus_live_S for blk in model.blocks if blk.soul_bus is not None and blk.soul_bus.bus_live_S is not None
    ]
    assert len(grown_bus_S) == len(saved_bus_S)
    for g_s, o_s in zip(grown_bus_S, saved_bus_S):
        assert float((g_s - o_s).abs().max().item()) == 0.0

    # Exact save_soul / load_soul round-trip on grown semantic-routed model
    model.eval()
    with torch.no_grad():
        pre = model(seq_a, use_live_memory=False, use_bus_memory=True, isolate_documents=False)["logits"]
    sdir = tmp_path / "sem_routed_grown"
    model.save_soul(sdir, tokenizer=ByteBPETokenizer())
    loaded, _, _ = AdharaNeuralBrain.load_soul(sdir, device="cpu")
    loaded.eval()
    with torch.no_grad():
        post = loaded(seq_a, use_live_memory=False, use_bus_memory=True, isolate_documents=False)["logits"]
    assert float((post - pre).abs().max().item()) == 0.0


def test_open_jsonl_rlvr_sandbox_isolation_agentic_thought_and_3stage_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Secret environment stripping in Python RLVR sandbox
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_token")
    rc, stdout, stderr, timed_out = _run_sandboxed_python(
        "import os; assert os.environ.get('OPENAI_API_KEY') is None; assert os.environ.get('HF_TOKEN') is None; print('CLEAN')",
        timeout_s=3.0,
    )
    assert rc == 0 and timed_out is False and "CLEAN" in stdout and stderr == ""

    # 2. ExactStringVerifier & VerifierToolEnv
    ev = ExactStringVerifier()
    assert ev.verify("The answer is #### Tokyo", {"expected": "tokyo"}).passed is True
    v_env = VerifierToolEnv(ev)
    obs1 = v_env.step("#### Osaka", {"expected": "Tokyo"}, turn=1)
    assert obs1.done is False and obs1.passed is False and "VERIFY_FAIL" in obs1.observation
    obs2 = v_env.step("#### Tokyo", {"expected": "Tokyo"}, turn=2)
    assert obs2.done is True and obs2.passed is True and obs2.reward == 1.0

    # 3. Open JSONL RLVR dataset loader across all 4 verifier types + DDP sharding
    tok = ByteBPETokenizer()
    enc = lambda s: tok.encode(s, allow_special=False)
    tasks_path = tmp_path / "open_rlvr_tasks.jsonl"
    task_records = [
        {"id": "m1", "type": "math", "level": 1, "prompt": "Compute 12 + 30.", "expression": "12 + 30"},
        {
            "id": "p1",
            "type": "python_tests",
            "level": 2,
            "prompt": "Write def add1(x): return x + 1",
            "tests": ["assert add1(4) == 5"],
        },
        {"id": "e1", "type": "exact", "level": 1, "prompt": "Capital of Japan?", "expected": "Tokyo"},
        {"id": "r1", "type": "exact", "level": 3, "prompt": "Say OK-42.", "answers": ["OK-42", "ok-42"]},
    ]
    tasks_path.write_text("\n".join(json.dumps(r) for r in task_records), encoding="utf-8")
    ds = load_rlvr_tasks_from_jsonl([tasks_path])
    assert len(ds) == 4 and ds.levels == [1, 2, 3]
    b_r0 = ds.sample_batch(4, enc, seed=7, rank=0, world_size=2)
    b_r1 = ds.sample_batch(4, enc, seed=7, rank=1, world_size=2)
    assert {t.meta["id"] for t in b_r0}.isdisjoint({t.meta["id"] for t in b_r1})

    # 4. Agentic GRPO with direct RLVRTask input & exact per-turn continuous <MEM> thought gradient
    torch.manual_seed(606)
    cfg = NeuralBrainConfig.from_preset(
        "adhara25_reasoner_tiny",
        vocab_size=288,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        linear_attn_ratio=1,
        delta_n_heads=4,
        delta_head_dim=16,
        affect_dim=0,
        semantic_head_dim=0,
        latent_recur_steps=2,
        latent_recur_mixer=True,
        enable_value_head=True,
        enable_thought_proj=True,
    )
    model = AdharaNeuralBrain(cfg)
    assert model.thought_proj is not None
    tp_before = model.thought_proj.fc2.weight.detach().clone()
    grpo = DreamingGRPOTrainer(
        model,
        decode_fn=lambda ids: tok.decode(ids),
        lr=1e-3,
        group_size=4,
        grpo_epochs=1,
        n_thought_steps=2,
        max_new_tokens=4,
        temperature=1.0,
        top_k=16,
    )
    ag_rep = grpo.agentic_dreaming_step(
        [ds.sample_batch(1, enc, seed=1)[0]],
        encode_fn=enc,
        max_turns=2,
        use_continuous_thought=True,
        seed=19,
    )
    assert ag_rep["rollouts"] == 4 and ag_rep["updated"] is True
    tp_delta = float((model.thought_proj.fc2.weight.detach() - tp_before).abs().max().item())
    assert tp_delta > 0.0, "agentic_dreaming_step(use_continuous_thought=True) must update thought_proj!"

    # 5. Stage-2 streaming memmap Coconut with explicit <MEM>...<AI> reasoning spans + progressive stages
    soul_dir = tmp_path / "hardened_3stage_soul"
    model.save_soul(soul_dir, tokenizer=tok)

    cot_corpus = tmp_path / "cot_corpus.jsonl"
    cot_records = [
        {
            "messages": [
                {"role": "user", "content": f"Solve ({i} + 5) * 2 step by step."},
                {
                    "role": "assistant",
                    "thought": f"First compute {i} + 5 = {i + 5}, then multiply by 2 to get {(i + 5) * 2}.",
                    "content": f"#### {(i + 5) * 2}",
                },
            ]
        }
        for i in range(1, 30)
    ]
    cot_corpus.write_text("\n".join(json.dumps(r) for r in cot_records), encoding="utf-8")

    r2 = train_coconut_stage(
        corpus_paths=[cot_corpus],
        soul_dir=soul_dir,
        steps=4,
        batch_size=2,
        grad_accum=2,
        seq_len=32,
        n_thought_steps=2,
        coconut_stages=2,
        lr=2e-3,
        device="cpu",
        dtype="fp32",
        verbose=False,
    )
    assert r2["stage"] == "coconut"
    assert r2["coconut_stages"] == 2
    assert r2["mem_anchors_found"] > 0 and r2["mem_aligned_batches"] > 0
    assert (soul_dir / "coconut_stream.bin").is_file()

    # 6. Stage-3 mixed single+agentic GRPO driven by external JSONL RLVR tasks
    r3 = train_grpo_stage(
        soul_dir=soul_dir,
        corpus_paths=[cot_corpus],
        grpo_tasks=[tasks_path],
        steps=2,
        tasks_per_step=2,
        group_size=3,
        n_thought_steps=1,
        max_new_tokens=4,
        grpo_mode="mixed",
        max_turns=2,
        external_ratio=1.0,
        use_continuous_thought=True,
        lr=5e-4,
        use_onsp=True,
        device="cpu",
        verbose=False,
    )
    assert r3["stage"] == "grpo" and r3["grpo_mode"] == "mixed" and r3["external_tasks_loaded"] == 4
    assert r3["onsp_fitted"] is True and r3["steps_run"] == 2

    # 7. CLI parser exposes all new Coconut & Agentic GRPO flags
    ns = _build_parser().parse_args(
        [
            "--stage",
            "grpo",
            "--soul-dir",
            str(soul_dir),
            "--coconut-stages",
            "4",
            "--grpo-tasks",
            str(tasks_path),
            "--grpo-mode",
            "agentic",
            "--grpo-max-turns",
            "4",
            "--grpo-max-new-tokens",
            "128",
            "--grpo-external-ratio",
            "0.8",
            "--grpo-agentic-thought",
        ]
    )
    assert ns.coconut_stages == 4
    assert ns.grpo_mode == "agentic" and ns.grpo_max_turns == 4 and ns.grpo_max_new_tokens == 128
    assert ns.grpo_external_ratio == 0.8 and ns.grpo_agentic_thought is True
    assert ns.grpo_tasks == [str(tasks_path)]


def test_frontier_cluster_presets_config_validation() -> None:
    expected = {
        "adhara25_1b": (800_000_000, 1_500_000_000, False),
        "adhara25_3b_moe": (2_500_000_000, 4_500_000_000, True),
        "adhara25_7b_moe": (6_000_000_000, 10_000_000_000, True),
    }
    for name, (lo, hi, expect_moe) in expected.items():
        cfg = NeuralBrainConfig.from_preset(name)
        est = cfg.estimate_params()
        total = int(est["total_params"])
        assert lo <= total <= hi, f"preset {name} param estimate {total:,} outside [{lo:,}, {hi:,}]"
        assert cfg.linear_attn_ratio == 7
        assert cfg.sparse_attn_learned_compress is True
        assert cfg.sparse_attn_sub_tile > 0
        assert cfg.unified_semantic_routing is True
        assert cfg.soul_bus_memory is True
        if expect_moe:
            assert cfg.moe_num_experts >= 16 and cfg.moe_aux_free_balance is True
        else:
            assert cfg.moe_num_experts == 0
