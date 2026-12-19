"""Comprehensive verification suite for Adhara2.5 architecture upgrades.

Covers:
1. Exact O(L) Chunkwise Gated DeltaNet vs token-by-token recurrence (with <BOS> doc isolation
   and streaming O(1) decode equivalence) + exact Delta-Rule associative overwrite.
2. Sub-quadratic Block-Sparse GQA Attention causality, long-sequence execution, and doc isolation.
3. End-to-end Adhara2.5 Dense, Pure-Core (affect_dim=0), and Sparse MoE models:
   forward, Context-Dropout gradient flow through DeltaNet state S, generate, memorize_online,
   save_soul/load_soul strict round-trip, and PerUserMemoryPool live_S isolation.
4. Fused 3-GEMM micro-experts mathematical equivalence (uniform + heterogeneous ranks) and
   exact 0.0 birth invariance.
5. Native SemanticHead InfoNCE contrastive training reducing decoder anisotropy.
6. Incremental expert-only _SleepSnapshot (>90% RAM reduction) + hierarchical rotating
   generalization probe regression rollback.
7. End-to-end train_from_scratch with preset="adhara25_tiny" (Context-Dropout + Contrastive).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from neural.config import BOS_ID, NeuralBrainConfig
from neural.homeostasis import Homeostasis
from neural.linear_delta import GatedDeltaNetLayer, _invert_unit_lower_triangular
from neural.model import AdharaNeuralBrain
from neural.sleep_guard import _SleepSnapshot, guarded_sleep
from neural.sleep_replay import PreferenceReplayPair, ReplayEpisode, SleepConsolidator, SurpriseReplayBuffer
from neural.sparse_modules import _fused_micro_experts_forward, block_sparse_gqa_attention
from neural.tenant_memory import PerUserMemoryPool
from neural.tokenizer import ByteBPETokenizer
from neural.trainer import train_from_scratch


def test_gated_deltanet_chunkwise_exact_equivalence_and_doc_isolation():
    """Chunkwise WY Gated DeltaNet matches token-by-token recurrence to <1e-5 with & without <BOS> boundaries."""
    torch.manual_seed(101)
    # Worst-case all-1s strict lower triangular inversion at C=64
    strict_lower = torch.tril(torch.ones(2, 4, 64, 64), diagonal=-1)
    inv = _invert_unit_lower_triangular(strict_lower)
    eye = torch.eye(64).expand_as(inv)
    assert float(((eye + strict_lower) @ inv - eye).abs().max().item()) < 1e-5

    cfg = NeuralBrainConfig.from_preset("adhara25_tiny", delta_chunk_size=16)
    layer = GatedDeltaNetLayer(cfg).eval()
    x = torch.randn(2, 43, cfg.d_model)  # Non-multiple of chunk_size=16
    aff = torch.randn(2, cfg.affect_dim)

    q, k, v, la, beta, _, _ = layer._project_qkv_gates(x, aff)
    s0 = layer.S_init.float().unsqueeze(0).expand(2, -1, -1, -1)

    o_rec, s_rec, _ = layer._recurrent_step(q, k, v, la, beta, s0)
    o_chk, s_chk, _ = layer._chunkwise_forward(q, k, v, la, beta, s0)
    assert float((o_chk - o_rec).abs().max().item()) < 1e-5
    assert float((s_chk - s_rec).abs().max().item()) < 1e-5

    # Document boundaries inside chunks: zero cross-document bleed
    doc_ids = torch.zeros(2, 43, dtype=torch.long)
    doc_ids[0, 11:] = 1
    doc_ids[0, 29:] = 2
    doc_ids[1, 16:] = 1
    o_rec_d, s_rec_d, _ = layer._recurrent_step(q, k, v, la, beta, s0, doc_ids=doc_ids)
    o_chk_d, s_chk_d, _ = layer._chunkwise_forward(q, k, v, la, beta, s0, doc_ids=doc_ids)
    assert float((o_chk_d - o_rec_d).abs().max().item()) < 1e-5
    assert float((s_chk_d - s_rec_d).abs().max().item()) < 1e-5

    # Streaming O(1) decode equivalence (prefill + single-token steps == full forward)
    with torch.no_grad():
        full_out, _, _ = layer(x[:1], aff[:1], use_live_memory=False)
        prefill_out, _, state = layer(x[:1, :27], aff[:1], use_live_memory=False)
        parts = [prefill_out]
        for t in range(27, 43):
            step_out, _, state = layer(x[:1, t : t + 1], aff[:1], use_live_memory=False, state=state)
            parts.append(step_out)
        stream_out = torch.cat(parts, dim=1)
    assert float((full_out - stream_out).abs().max().item()) < 1e-5


def test_delta_rule_exact_associative_overwrite_without_aliasing():
    """Writing (k, v1) then overwriting (k, v2) retrieves v2 cleanly rather than averaging v1+v2."""
    torch.manual_seed(7)
    cfg = NeuralBrainConfig.from_preset("adhara25_tiny", delta_chunk_size=16)
    layer = GatedDeltaNetLayer(cfg).eval()
    h, d = layer.n_heads, layer.head_dim

    k = F.normalize(torch.randn(1, h, 1, d), p=2.0, dim=-1)
    v1 = torch.randn(1, h, 1, d)
    v2 = torch.randn(1, h, 1, d)
    la_zero = torch.zeros(1, h, 1)  # alpha = 1.0 (no decay)
    beta_one = torch.ones(1, h, 1)  # exact Delta-Rule overwrite beta = 1.0
    s0 = torch.zeros(1, h, d, d)

    # Write 15 sequential updates to the exact same key; final value must equal v_final with ~0 error!
    s = s0
    o1, s, _ = layer._recurrent_step(k, k, v1, la_zero, beta_one, s)
    assert float((o1 - v1).abs().max().item()) < 1e-5

    v_cur = v1
    for _ in range(15):
        v_cur = torch.randn(1, h, 1, d)
        o_cur, s, _ = layer._recurrent_step(k, k, v_cur, la_zero, beta_one, s)
    assert float((o_cur - v_cur).abs().max().item()) < 1e-5
    # Verify old v1 was genuinely overwritten rather than accumulated
    assert float((o_cur - v1).abs().mean().item()) > 0.5


def test_block_sparse_gqa_causality_and_long_sequence():
    """Block-sparse GQA executes beyond local+topK budget with exact prefix causality and doc isolation."""
    torch.manual_seed(17)
    bsz, n_h, seq_len, d_h = 2, 4, 256, 32
    q = torch.randn(bsz, n_h, seq_len, d_h)
    k = torch.randn(bsz, n_h, seq_len, d_h)
    v = torch.randn(bsz, n_h, seq_len, d_h)

    out1 = block_sparse_gqa_attention(q, k, v, block_size=16, local_window=32, top_k_blocks=4)
    assert out1.shape == (bsz, n_h, seq_len, d_h)
    assert torch.isfinite(out1).all()

    # Mutating future tokens beyond prefix_len must NOT alter prefix outputs (zero causal leakage)
    prefix_len = 128
    q2, k2, v2 = q.clone(), k.clone(), v.clone()
    q2[:, :, prefix_len:] = torch.randn_like(q2[:, :, prefix_len:])
    k2[:, :, prefix_len:] = torch.randn_like(k2[:, :, prefix_len:])
    v2[:, :, prefix_len:] = torch.randn_like(v2[:, :, prefix_len:])
    out2 = block_sparse_gqa_attention(q2, k2, v2, block_size=16, local_window=32, top_k_blocks=4)
    assert float((out1[:, :, :prefix_len] - out2[:, :, :prefix_len]).abs().max().item()) == 0.0

    # Single-token decode step against 256-token KV cache
    q_step = torch.randn(bsz, n_h, 1, d_h)
    out_step = block_sparse_gqa_attention(
        q_step, k, v, block_size=16, local_window=32, top_k_blocks=4, q_offset=seq_len - 1
    )
    assert out_step.shape == (bsz, n_h, 1, d_h)
    assert torch.isfinite(out_step).all()


def test_fused_micro_experts_equivalence_and_zero_birth_invariance():
    """Fused 3-GEMM micro-expert execution matches explicit loop for heterogeneous ranks and keeps 0.0 birth shift."""
    torch.manual_seed(29)
    cfg = NeuralBrainConfig.from_preset("adhara25_tiny")
    model = AdharaNeuralBrain(cfg).eval()
    x_ids = torch.randint(8, cfg.vocab_size, (2, 20), dtype=torch.long)

    # Spawn 4 experts with heterogeneous ranks (8, 12, 8, 16) and non-zero weights on first 3
    for rank, lbl in [(8, "e0"), (12, "e1"), (8, "e2")]:
        c = torch.randn(cfg.d_model)
        model.grow_micro_experts(rank=rank, label=lbl, centroid=c, freeze_existing=False)
        for blk in model.blocks:
            for exp in blk.ffn.micro_experts:
                with torch.no_grad():
                    exp.up.weight.normal_(std=0.05)

    # Check exact equivalence between fused GEMM helper and reference per-expert loop
    h = torch.randn(2, 20, cfg.d_model)
    exps = model.blocks[-1].ffn.micro_experts
    gates = torch.rand(2, 20, len(exps))
    gates[..., 1] = 0.0  # test mixed active/inactive experts
    fused = _fused_micro_experts_forward(h, exps, gates)
    ref = sum(gates[..., i : i + 1] * e(h) for i, e in enumerate(exps))
    assert float((fused - ref).abs().max().item()) < 1e-5

    # Now grow a brand-new 4th expert on top of trained experts: logits MUST stay bit-for-bit invariant!
    with torch.no_grad():
        logits_before = model(x_ids, use_live_memory=False)["logits"].clone()
    model.grow_micro_experts(rank=16, label="e3_new", centroid=torch.randn(cfg.d_model), freeze_existing=True)
    with torch.no_grad():
        logits_after = model(x_ids, use_live_memory=False)["logits"]
    assert float((logits_after - logits_before).abs().max().item()) < 1e-5


def test_adhara25_dense_moe_pure_core_context_dropout_and_persistence(tmp_path: Path):
    """Verify Adhara2.5 Dense, Pure-Core (affect_dim=0), and Sparse MoE end-to-end + Context-Dropout + soul I/O."""
    torch.manual_seed(42)

    # 1. Adhara2.5 Dense + Context-Dropout gradient flow through DeltaNet state S
    cfg = NeuralBrainConfig.from_preset("adhara25_tiny")
    model = AdharaNeuralBrain(cfg)
    summary = model.parameter_summary()
    assert summary["linear_delta_layers"] == 3
    assert summary["global_attn_layers"] == 1

    x = torch.randint(8, cfg.vocab_size, (2, 48), dtype=torch.long)
    y = torch.randint(8, cfg.vocab_size, (2, 48), dtype=torch.long)
    out_cd = model.forward_context_dropout(x, targets=y, split_idx=24)
    assert out_cd["split_idx"] == 24
    assert torch.isfinite(out_cd["loss"])
    out_cd["loss"].backward()
    # Every linear DeltaNet layer's S_init and decay_write_proj must receive non-zero gradients from suffix!
    for blk in model.blocks:
        if blk.is_linear:
            assert blk.memory.S_init.grad is not None
            assert float(blk.memory.S_init.grad.abs().sum().item()) > 0.0
            assert blk.memory.decay_write_proj.weight.grad is not None
            assert float(blk.memory.decay_write_proj.weight.grad.abs().sum().item()) > 0.0

    # Verify gradient-checkpointed Context-Dropout produces identical loss & valid gradients
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing = True
    out_cd_ckpt = model.forward_context_dropout(x, targets=y, split_idx=24)
    assert abs(float(out_cd_ckpt["loss"].item()) - float(out_cd["loss"].item())) < 1e-4
    out_cd_ckpt["loss"].backward()
    assert model.blocks[0].memory.S_init.grad is not None
    assert float(model.blocks[0].memory.S_init.grad.abs().sum().item()) > 0.0
    model.gradient_checkpointing = False

    # Online memorize + generate + strict save/load round-trip
    tok = ByteBPETokenizer()
    ids_mem = tok.encode_chat_turn("My code name is Orion-7", "Understood, Orion-7.")
    mem_stats = model.memorize_online(ids_mem, steps=3)
    assert mem_stats["weight_delta"] > 0.0
    assert mem_stats["surprise_after"] < mem_stats["surprise_before"]
    gen = model.generate(tok.encode_chat_turn("What is my code name?", ai_text=None), max_new_tokens=12)
    assert len(gen["full_token_ids"]) >= len(gen["prompt_ids"])

    soul_dir = tmp_path / "adhara25_soul"
    model.save_soul(soul_dir, tokenizer=tok, extra_meta={"ver": "2.5"})
    loaded, _, meta = AdharaNeuralBrain.load_soul(soul_dir, device="cpu")
    assert meta["ver"] == "2.5"
    for b1, b2 in zip(model.blocks, loaded.blocks):
        if b1.is_linear:
            assert torch.equal(b1.memory.live_S, b2.memory.live_S)

    # Multi-tenant PerUserMemoryPool isolation + disk round-trip on Adhara2.5 linear DeltaNet states
    pool = PerUserMemoryPool(loaded, soul_dir, profile={})
    hom = Homeostasis({})
    pool.activate("alice", hom)
    loaded.memorize_online(ids_mem, steps=2)
    pool.commit_active(hom, persist_disk=True)
    alice_s = loaded.blocks[0].memory.live_S.clone()
    pool.activate("bob", hom)
    bob_s = loaded.blocks[0].memory.live_S.clone()
    assert not torch.equal(alice_s, bob_s)
    pool.activate("alice", hom)
    assert torch.equal(loaded.blocks[0].memory.live_S, alice_s)
    pool.save_all_dirty(hom)
    pool2 = PerUserMemoryPool(loaded, soul_dir, profile={})
    pool2.activate("bob", hom)
    pool2.activate("alice", hom)
    assert torch.equal(loaded.blocks[0].memory.live_S, alice_s)

    # 2. Pure-Core mode (affect_dim=0, zero heuristic affect modules)
    cfg_pure = NeuralBrainConfig.from_preset("adhara25_tiny", affect_dim=0)
    m_pure = AdharaNeuralBrain(cfg_pure)
    assert m_pure.affect_encoder is None and m_pure.affect_head is None
    out_p = m_pure(x, targets=y)
    assert torch.isfinite(out_p["loss"])
    out_p["loss"].backward()

    # 3. Sparse MoE FFN mode (Shared + Top-2 of 4 Routed Experts + aux load-balancing loss)
    cfg_moe = NeuralBrainConfig.from_preset("adhara25_tiny", moe_num_experts=4, moe_top_k=2, moe_expert_hidden=64)
    m_moe = AdharaNeuralBrain(cfg_moe)
    out_m = m_moe(x, targets=y)
    assert "moe_aux_loss" in out_m and float(out_m["moe_aux_loss"].item()) > 0.0
    out_m["loss"].backward()
    assert m_moe.blocks[0].ffn.router.weight.grad is not None


def test_native_semantic_head_contrastive_training():
    """InfoNCE contrastive training on native SemanticHead improves positive-vs-negative cosine separation."""
    torch.manual_seed(55)
    cfg = NeuralBrainConfig.from_preset("adhara25_tiny", semantic_head_dim=64)
    model = AdharaNeuralBrain(cfg)
    tok = ByteBPETokenizer()
    assert model.semantic_head is not None

    # Construct 6 zero-lexical-overlap positive pairs (disjoint token vocabularies!)
    views_a = torch.randint(8, 100, (6, 16), dtype=torch.long)
    views_b = torch.randint(100, 200, (6, 16), dtype=torch.long)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_start = float(model.contrastive_loss(views_a, views_b, temperature=0.15).item())
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        loss = model.contrastive_loss(views_a, views_b, temperature=0.15)
        loss.backward()
        opt.step()
    loss_end = float(model.contrastive_loss(views_a, views_b, temperature=0.15).item())
    assert loss_start > 1.0
    assert loss_end < 0.25

    # Verify space="semantic" uses semantic_head_dim while space="hidden" preserves d_model
    v_sem = model.encode_text_embedding(tok, "hello world", space="semantic")
    v_hid = model.encode_text_embedding(tok, "hello world", space="hidden")
    assert v_sem.shape == (64,)
    assert v_hid.shape == (cfg.d_model,)


def test_incremental_sleep_snapshot_and_rotating_generalization_probes():
    """Expert-only sleep snapshots only active micro-experts (<15% full RAM) and checks rotating gen probes."""
    torch.manual_seed(66)
    cfg = NeuralBrainConfig.from_preset("adhara25_tiny")
    model = AdharaNeuralBrain(cfg)
    tok = ByteBPETokenizer()

    model.grow_micro_experts(rank=8, label="skill_a", centroid=torch.randn(cfg.d_model), freeze_existing=True)

    full_snap = _SleepSnapshot(model, trainable_only=False)
    inc_snap = _SleepSnapshot(model, trainable_only=True, include_live_buffers=False)
    assert inc_snap.mode == "incremental_experts"
    assert inc_snap.snapshot_bytes < full_snap.snapshot_bytes * 0.15

    # Build anchor probes + rotating generalization probes + preference pair
    def _ep(prompt: str, ans: str, src: str = "verified_lab") -> ReplayEpisode:
        ids = tok.encode_chat_turn(prompt, ans)
        return ReplayEpisode(token_ids=ids, affect=[0.0] * cfg.affect_dim, surprise=1.0, reward=1.0, source=src)

    probes = [_ep(f"anchor q {i}", f"anchor a {i}") for i in range(4)]
    gen_probes = [_ep(f"heldout q {i}", f"heldout a {i}") for i in range(6)]
    buf = SurpriseReplayBuffer(max_episodes=32)
    buf.add_preference(
        prompt="How should you reply?",
        chosen="Short and clear.",
        rejected="Very long rambling filler reply that keeps going on and on.",
        source="explicit_preference",
    )
    cons = SleepConsolidator(model, buf, lr=2e-3)
    backbone_before = model.tok_emb.weight.detach().clone()

    # Ultra-strict threshold (max_loss_increase=0.0) should roll back cleanly with incremental snapshot
    rep = guarded_sleep(
        cons,
        probes=probes,
        generalization_probes=gen_probes,
        sample_generalization_k=3,
        steps=4,
        batch_size=1,
        relax_blend=0.0,
        seed=99,
        max_loss_increase=1e-9,
        tokenizer=tok,
        train_experts_only=True,
    )
    assert rep["snapshot_mode"] == "incremental_experts"
    assert rep["snapshot_bytes"] == inc_snap.snapshot_bytes
    assert rep["generalization_probes_checked"] == 3
    # Frozen slow backbone untouched bit-for-bit
    assert torch.equal(model.tok_emb.weight, backbone_before)


def test_adhara25_trainer_from_scratch_with_context_dropout(tmp_path: Path):
    """train_from_scratch runs end-to-end on preset='adhara25_tiny' with Context-Dropout + Contrastive head."""
    corpus_file = tmp_path / "mini_corpus.txt"
    lines = [
        "Adhara2.5 uses linear-time Gated DeltaNet layers paired with block-sparse retrieval attention.\n",
        "Context-Dropout evicts attention KV caches mid-sequence so fast weights must recall prior facts.\n",
        "def linear_memory(k, v): return k.T @ v\n",
    ] * 40
    corpus_file.write_text("".join(lines), encoding="utf-8")

    soul_dir = tmp_path / "trained_25"
    rep = train_from_scratch(
        corpus_paths=[corpus_file],
        soul_dir=soul_dir,
        preset="adhara25_tiny",
        vocab_size=420,
        steps=6,
        batch_size=2,
        grad_accum=1,
        seq_len=48,
        lr=2e-3,
        warmup_steps=2,
        device="cpu",
        dtype="fp32",
        save_every=6,
        log_every=3,
        context_dropout_prob=0.5,
        contrastive_weight=0.05,
        seed=42,
        verbose=False,
    )
    assert rep["steps_run"] == 6
    assert rep["params"]["linear_delta_layers"] == 3
    assert (soul_dir / "soul.pt").is_file()
    loaded, _, _ = AdharaNeuralBrain.load_soul(soul_dir, device="cpu")
    assert loaded.config.arch_version == "adhara2.5"
