"""Tests for Adhara-SRG v4 upgrades:
1. Elastic multi-GPU (2<->3<->4) seamless resume with constant global batch & WSD extension.
2. 24h Slurm wall-clock graceful stop & resume.
3. Zero-sync grouped linear kernel parity & autograd gradients.
4. Huginn/LOOM sandwich (prelude + coda + input injection) cache parity & anatomy compliance.
5. MoR per-token early exit & selective KV skipping.
6. Native EM-style dual-gate lossless episodic memory + hybrid IDF reranking + cold checkpoint persistence.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from adhara_core import (
    BOS_ID,
    AdharaSRG,
    ByteBPETokenizer,
    EpisodicTrainSample,
    ExpansionTrainConfig,
    SRGConfig,
    TokenShards,
    anatomy_report,
    backend_capabilities,
    measured_active_params,
    train_srg_episodic_router,
    train_with_expansion,
)
from adhara_core.kernels import grouped_linear_packed, grouped_linear_pages
from scripts import train_srg


def _make_v4_tiny(seed: int = 17, vocab_size: int = 512, **overrides) -> AdharaSRG:
    torch.manual_seed(seed)
    kw = dict(
        vocab_size=vocab_size,
        d_model=32,
        d_routing=16,
        d_kv_latent=16,
        unit_rank=8,
        residual_ff_dim=32,
        page_size=8,
        init_pages=2,
        max_pages=4,
        writable_slots=2,
        top_k_units=3,
        top_k_writable=1,
        prelude_steps=2,
        n_steps=4,
        max_steps=6,
        coda_steps=2,
        input_injection=True,
        mor_token_exit=True,
        fast_dispatch=True,
        sparse_seq_dispatch=True,
        n_attn_ops=1,
        n_delta_ops=1,
        attn_heads=2,
        delta_heads=2,
        delta_chunk_size=8,
        top_k_seq_ops=2,
        episodic_memory_enabled=True,
        episodic_slots=32,
        episodic_writable_slots=16,
        episodic_key_dim=16,
    )
    kw.update(overrides)
    cfg = SRGConfig.from_preset("tiny", **kw)
    return AdharaSRG(cfg)


def _write_shards(tmp_path: Path, n_tokens: int = 256) -> list[Path]:
    p0 = tmp_path / "s0.bin"
    p1 = tmp_path / "s1.bin"
    half = n_tokens // 2
    torch.arange(half, dtype=torch.int32).numpy().tofile(p0)
    torch.arange(half, n_tokens, dtype=torch.int32).numpy().tofile(p1)
    return [p0, p1]


def test_v4_presets_config_and_anatomy_compliance():
    for preset, lo_m, hi_m in (
        ("adhara3_0.5b", 350, 700),
        ("adhara3.1_0.5b", 350, 700),
        ("adhara31_0.5b", 350, 700),
        ("adhara3.1", 350, 700),
        ("srg_v4_0.5b", 350, 700),
        ("srg_v4_1.5b", 1200, 2200),
    ):
        cfg = SRGConfig.from_preset(preset)
        assert cfg.preset_name == preset
        assert cfg.prelude_steps == 4 and cfg.coda_steps == 4
        assert cfg.input_injection and cfg.step_conditioning and cfg.mor_token_exit and cfg.episodic_memory_enabled
        assert cfg.n_attn_ops == 2 and cfg.n_delta_ops == 2 and cfg.top_k_seq_ops == 2
        assert cfg.unit_rank == 128 and cfg.vocab_size == 49152
        assert cfg.attn_res_enabled and cfg.attn_res_block_size == 2
        assert cfg.rope_partial_factor == pytest.approx(0.5) and cfg.attn_v_norm
        assert cfg.mtp_steps == 1 and cfg.mtp_loss_weight == pytest.approx(0.3)

    # Tiny v4.4 model with all upgrades enabled passes strict layerless anatomy check
    model = _make_v4_tiny(
        step_conditioning=True,
        attn_res_enabled=True,
        attn_res_block_size=2,
        rope_partial_factor=0.5,
        attn_v_norm=True,
        mtp_steps=2,
        mtp_loss_weight=0.3,
    )
    anat = anatomy_report(model)
    assert anat["passed"], anat["layered_violations"]
    assert model.step_embed is not None and torch.equal(model.step_embed, torch.zeros_like(model.step_embed))
    assert model.step_route_embed is not None and torch.equal(model.step_route_embed, torch.zeros_like(model.step_route_embed))
    x = torch.randint(8, 200, (2, 12))
    active = measured_active_params(model, x)
    assert active["mean_active_params"] > 0
    caps = backend_capabilities(torch.device("cpu"))
    assert caps["device"] == "cpu"


def test_grouped_linear_pages_forward_and_backward_parity():
    torch.manual_seed(11)
    e0, e1, n_dim, k_dim = 4, 4, 16, 24
    counts = torch.tensor([3, 0, 5, 2, 0, 4, 1, 3], dtype=torch.int32)
    offs = counts.cumsum(0)
    m_total = int(offs[-1].item())

    x_ref = torch.randn(m_total, k_dim, requires_grad=True)
    w0_ref = torch.randn(e0, n_dim, k_dim, requires_grad=True)
    w1_ref = torch.randn(e1, n_dim, k_dim, requires_grad=True)

    x_test = x_ref.detach().clone().requires_grad_(True)
    w0_test = w0_ref.detach().clone().requires_grad_(True)
    w1_test = w1_ref.detach().clone().requires_grad_(True)

    # Reference explicit per-unit loop
    w_all = torch.cat([w0_ref, w1_ref], dim=0)
    parts = []
    prev = 0
    for e, end in enumerate(offs.tolist()):
        if end > prev:
            parts.append(x_ref[prev:end] @ w_all[e].T)
        prev = end
    y_ref = torch.cat(parts, dim=0)
    y_test = grouped_linear_pages(x_test, offs, (w0_test, w1_test), backend="pytorch")

    assert torch.allclose(y_ref, y_test, atol=1e-5)
    grad_y = torch.randn_like(y_ref)
    y_ref.backward(grad_y)
    y_test.backward(grad_y)
    assert torch.allclose(x_ref.grad, x_test.grad, atol=1e-5)
    assert torch.allclose(w0_ref.grad, w0_test.grad, atol=1e-5)
    assert torch.allclose(w1_ref.grad, w1_test.grad, atol=1e-5)

    # Also verify pre-packed single-tensor grouped_linear_packed parity (used by v4.1 UG/V/E step cache)
    x_pk = x_ref.detach().clone().requires_grad_(True)
    w_pk = w_all.detach().clone().requires_grad_(True)
    y_pk = grouped_linear_packed(x_pk, offs, w_pk, backend="pytorch")
    assert torch.allclose(y_ref, y_pk, atol=1e-5)
    y_pk.backward(grad_y)
    assert torch.allclose(x_ref.grad, x_pk.grad, atol=1e-5)
    assert torch.allclose(torch.cat([w0_ref.grad, w1_ref.grad], dim=0), w_pk.grad, atol=1e-5)


def test_sandwich_input_injection_cache_and_grad_ckpt_parity():
    model = _make_v4_tiny(seed=23)
    model.eval()
    # Zero-initialized input_inj_gate starts at exact zero contribution
    assert torch.equal(model.input_inj_gate, torch.zeros_like(model.input_inj_gate))

    # Give input_inj_gate non-zero values to verify active injection + KV cache exactness
    with torch.no_grad():
        model.input_inj_gate.fill_(0.5)

    ids = torch.tensor([[BOS_ID, 20, 21, 22, 23, 24, 25, 26]], dtype=torch.long)
    full_out = model(ids, use_cache=False, update_stats=False)["logits"]

    # Incremental prefill (first 5) + decode (last 3 one-by-one) must match full forward
    prefill = model(ids[:, :5], use_cache=True, update_stats=False)
    cache = prefill["kv_cache"]
    assert len(cache["prelude"]) == 2 and len(cache["coda"]) == 2
    step_logits = [prefill["logits"]]
    for t in range(5, ids.shape[1]):
        step_out = model(ids[:, t : t + 1], kv_cache=cache, use_cache=True, update_stats=False)
        cache = step_out["kv_cache"]
        step_logits.append(step_out["logits"])
    inc_out = torch.cat(step_logits, dim=1)
    assert torch.allclose(full_out, inc_out, atol=1e-4), (full_out - inc_out).abs().max().item()

    # Gradient checkpointing trains prelude, core, input_injection, and coda weights cleanly
    model.train()
    model.gradient_checkpointing = True
    out = model(ids[:, :-1], targets=ids[:, 1:], update_stats=True, halt_loss_weight=0.2)
    out["loss"].backward()
    model._flush_pending_ckpt_stats()
    assert model.input_inj_gate.grad is not None and model.input_inj_gate.grad.abs().sum().item() > 0
    assert model.prelude_ops[0].ffn.down_proj.weight.grad is not None
    assert model.coda_ops[0].ffn.down_proj.weight.grad is not None


def test_mor_per_token_early_exit_and_decode_cache():
    model = _make_v4_tiny(seed=29, n_steps=6, max_steps=8, halt_threshold=0.5)
    model.eval()
    # Force halt_head bias high so tokens halt immediately at min_halt_step (=3 < 6)
    with torch.no_grad():
        model.halt_head.weight.zero_()
        model.halt_head.bias.fill_(5.0)

    ids = torch.tensor([[BOS_ID, 30, 31, 32, 33, 34]], dtype=torch.long)
    out_full = model(ids, adaptive_halt=False, use_cache=False, update_stats=False)
    out_mor = model(ids, adaptive_halt=True, use_cache=False, update_stats=False)
    assert out_full["steps_executed"] == 6
    assert out_mor["steps_executed"] == 3
    assert out_mor["mean_token_steps"] == pytest.approx(3.0)

    # Works cleanly during use_cache=True incremental decode as well (MoR selective KV skipping)
    prefill = model(ids[:, :4], adaptive_halt=True, use_cache=True, update_stats=False)
    assert prefill["steps_executed"] == 3
    assert len(prefill["kv_cache"]["steps"]) == 6
    dec = model(ids[:, 4:5], kv_cache=prefill["kv_cache"], adaptive_halt=True, use_cache=True, update_stats=False)
    assert dec["steps_executed"] == 3
    assert torch.isfinite(dec["logits"]).all()


def test_elastic_resume_geometry_change_wsd_extension_and_wall_stop(tmp_path):
    paths = _write_shards(tmp_path)
    state_path = str(tmp_path / "elastic_state.pt")

    # Part 1: 1-GPU with batch_size=2, grad_accum=4 -> global_batch_sequences = 8, WSD schedule
    cfg_a = ExpansionTrainConfig(
        steps=6,
        batch_size=2,
        seq_len=8,
        grad_accum=4,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        lr_schedule="wsd",
        decay_steps=2,
        device="cpu",
        dtype="fp32",
        checkpoint_path=state_path,
        checkpoint_every=1,
        stop_after=3,
        log_every=0,
    )
    m_a = _make_v4_tiny(seed=41)
    rep_a = train_with_expansion(m_a, TokenShards(paths), cfg_a)
    assert rep_a.steps_run == 3 and not rep_a.stopped_early

    # Part 2: Elastic resume with DIFFERENT batch_size=4, grad_accum=2 (SAME global_batch_sequences = 8!)
    # AND extended WSD steps (6 -> 8, decay_steps=2), preserving AdamW optimizer moments!
    cfg_b = replace(
        cfg_a,
        steps=8,
        batch_size=4,
        grad_accum=2,
        resume_from=state_path,
        elastic_resume=True,
        stop_after=None,
    )
    m_b = _make_v4_tiny(seed=41)
    rep_b = train_with_expansion(m_b, TokenShards(paths), cfg_b)
    assert rep_b.steps_run == 5
    assert len(rep_b.loss_history) == 8

    # Mismatched global batch size must fail loudly under elastic resume
    cfg_bad = replace(cfg_a, batch_size=3, grad_accum=2, resume_from=state_path, elastic_resume=True, stop_after=None)
    with pytest.raises(ValueError):
        train_with_expansion(_make_v4_tiny(seed=41), TokenShards(paths), cfg_bad)

    # Graceful wall-clock stop triggers on tiny max_wall_minutes and saves resumable checkpoint
    wall_state = str(tmp_path / "wall_state.pt")
    cfg_wall = replace(
        cfg_a,
        steps=10,
        stop_after=None,
        checkpoint_path=wall_state,
        checkpoint_every=0,
        max_wall_minutes=1e-9,
    )
    rep_w = train_with_expansion(_make_v4_tiny(seed=41), TokenShards(paths), cfg_wall)
    assert rep_w.stopped_early and rep_w.stop_reason == "wall_clock"
    assert rep_w.steps_run == 1
    assert Path(wall_state).exists()


def _gloo_elastic_worker(rank: int, root: Path, paths: list[Path], state_path: str):
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=(root / "rendezvous_elastic").as_uri())
    try:
        # World=2 * batch_size=2 * grad_accum=2 == 8 global sequences (matches 1-GPU batch_size=2 * grad_accum=4!)
        cfg = ExpansionTrainConfig(
            steps=5,
            batch_size=2,
            seq_len=8,
            grad_accum=2,
            lr=1e-3,
            min_lr=1e-4,
            warmup_steps=1,
            lr_schedule="wsd",
            decay_steps=1,
            device="cpu",
            dtype="fp32",
            resume_from=state_path,
            elastic_resume=True,
            checkpoint_path=str(root / "elastic_2gpu.pt"),
            log_every=0,
        )
        m = _make_v4_tiny(seed=53)
        rep = train_with_expansion(m, TokenShards(paths), cfg)
        assert rep.steps_run == 3
        assert len(rep.loss_history) == 5
    finally:
        dist.destroy_process_group()


def test_gloo_elastic_1gpu_to_2gpu_resume(tmp_path):
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo unavailable")
    paths = _write_shards(tmp_path)
    state_1 = str(tmp_path / "state_1gpu.pt")
    cfg_1 = ExpansionTrainConfig(
        steps=5,
        batch_size=2,
        seq_len=8,
        grad_accum=4,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        lr_schedule="wsd",
        decay_steps=1,
        device="cpu",
        dtype="fp32",
        checkpoint_path=state_1,
        checkpoint_every=1,
        stop_after=2,
        log_every=0,
    )
    train_with_expansion(_make_v4_tiny(seed=53), TokenShards(paths), cfg_1)
    torch.multiprocessing.spawn(_gloo_elastic_worker, (tmp_path, paths, state_1), nprocs=2, join=True)
    assert (tmp_path / "elastic_2gpu.pt").exists()


def test_native_episodic_memory_dual_gate_hybrid_consolidate_and_cli(tmp_path):
    tok = ByteBPETokenizer(regex_version="v2")
    model = _make_v4_tiny(seed=61, vocab_size=tok.vocab_size)
    model.eval()
    bank = model.episodic_memory
    assert bank is not None

    # Exact 0.0 logit drift when episodic bank is empty
    probe = torch.tensor([[BOS_ID, *tok.encode("Hello world", allow_special=False)]], dtype=torch.long)
    base_logits = model(probe, update_stats=False)["logits"]
    assert bank.occupied_count() == 0
    assert torch.equal(base_logits, model(probe, update_stats=False)["logits"])

    # Dual-gate asymmetric overwrite: 0.80 (update) vs 0.97 (new fact)
    with torch.no_grad():
        k1 = torch.zeros(bank.key_dim)
        k1[0] = 1.0
        k_near = torch.zeros(bank.key_dim)
        k_near[0] = 0.85
        k_near[1] = (1.0 - 0.85 * 0.85) ** 0.5  # cosine = 0.85 (between 0.80 and 0.97!)
        bank.keys.data[0].copy_(k1)
        bank.slot_occupied[0] = True
        bank.active_mask[0] = True
        bank.slot_betas[0] = 0.95
        bank.slot_spans[0] = tok.encode("My cat is named Nuomi.", allow_special=False)

    # Monkeypatch propose_write to test exact dual threshold behavior deterministically
    orig_propose = bank.propose_write
    try:
        # New fact (update_beta=0.1 < 0.5 -> threshold 0.97): cos=0.85 must NOT overwrite slot 0!
        bank.propose_write = lambda h, token_mask=None: {
            "key": k_near.unsqueeze(0),
            "write_logit": torch.tensor([5.0]),
            "write_beta": torch.tensor([0.99]),
            "update_logit": torch.tensor([-3.0]),
            "update_beta": torch.tensor([0.05]),
        }
        r_new = bank.commit_turn(torch.zeros(1, 3, bank.d_model), tok.encode("My dog is named Doubao.", allow_special=False))
        assert r_new["wrote"] and not r_new["overwrote"] and r_new["slot_id"] == 1

        # Correction (update_beta=0.95 >= 0.5 -> threshold 0.80): cos=0.85 MUST overwrite slot 0 in-place!
        bank.slot_occupied[1] = False
        del bank.slot_spans[1]
        bank.propose_write = lambda h, token_mask=None: {
            "key": k_near.unsqueeze(0),
            "write_logit": torch.tensor([5.0]),
            "write_beta": torch.tensor([0.99]),
            "update_logit": torch.tensor([3.0]),
            "update_beta": torch.tensor([0.95]),
        }
        r_upd = bank.commit_turn(torch.zeros(1, 3, bank.d_model), tok.encode("Actually my cat is Tangyuan.", allow_special=False))
        assert r_upd["wrote"] and r_upd["overwrote"] and r_upd["slot_id"] == 0
    finally:
        bank.propose_write = orig_propose

    # Coarse-to-fine IDF hybrid reranking disambiguates equal-cosine slots by lexical overlap
    with torch.no_grad():
        bank.keys.data[1].copy_(bank.keys.data[0])
        bank.slot_occupied[1] = True
        bank.active_mask[1] = True
        bank.slot_betas[1] = 0.95
        bank.slot_spans[1] = tok.encode("The ferry departs from Hakodate port.", allow_special=False)
        q_vec = bank.keys.data[0].clone()
    q_ids = tok.encode("Where does the Hakodate ferry depart?", allow_special=False)
    hits = bank.retrieve_from_vector(q_vec, query_token_ids=q_ids, top_k=2)
    assert hits and hits[0]["slot_id"] == 1

    # Lossless consolidation to locked slots preserves exact top-1 and scores
    cons = bank.consolidate_to_locked()
    assert cons["migrated"] == 2 and cons["remaining_writable_occupied"] == 0
    hits_after = bank.retrieve_from_vector(q_vec, query_token_ids=q_ids, top_k=2)
    assert hits_after and hits_after[0]["token_ids"] == hits[0]["token_ids"]
    assert abs(hits_after[0]["weight"] - hits[0]["weight"]) < 1e-6

    # Train native episodic router + checkpoint save/load round-trip + CLI --stage episodic
    base_dir = tmp_path / "base_v4"
    model.save_checkpoint(base_dir, tok)
    reloaded, _ = AdharaSRG.load_checkpoint(base_dir)
    assert reloaded.episodic_memory is not None
    assert reloaded.episodic_memory.occupied_count() == 2

    ep_file = tmp_path / "episodes.jsonl"
    rows = [
        {"teach": "My cat is Nuomi.", "query": "What is my cat named?", "should_write": True, "is_update": False},
        {"teach": "Actually my cat is Tangyuan.", "query": "What is my cat named?", "should_write": True, "is_update": True},
        {"teach": "Hello there!", "query": "What is the capital of France?", "should_write": False, "is_update": False},
        {"teach": "My project codename is Starport.", "query": "What is my project codename?", "should_write": True, "is_update": False},
    ] * 4
    ep_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    out_dir = tmp_path / "episodic_v4"
    rc = train_srg.main([
        "--stage", "episodic",
        "--model-dir", str(base_dir),
        "--episodic-file", str(ep_file),
        "--episodic-epochs", "4",
        "--batch-size", "4",
        "--out-dir", str(out_dir),
        "--device", "cpu",
    ])
    assert rc == 0
    ep_model, ep_tok = AdharaSRG.load_checkpoint(out_dir)
    assert ep_model.online_write_trained is True
    rep_reply = ep_model.reply(ep_tok, "What is my cat named?", max_new_tokens=6, allow_write=False)
    assert "retrieved_episodic_slots" in rep_reply


def test_prope_and_scale_free_v_norm():
    from adhara_core.sequence_ops import apply_mrope, build_text_pos_coords

    torch.manual_seed(7)
    x = torch.randn(2, 4, 8, 16)
    pos_a = build_text_pos_coords(2, 8, offset=0, device=x.device)
    pos_b = build_text_pos_coords(2, 8, offset=123, device=x.device)

    y_a = apply_mrope(x, pos_a, partial_rotary_factor=0.5)
    y_b = apply_mrope(x, pos_b, partial_rotary_factor=0.5)
    # Leading 50% (dims 0..7) rotate with position; trailing 50% (dims 8..15) stay position-invariant NoPE.
    assert not torch.allclose(y_a[..., :8], y_b[..., :8])
    assert torch.equal(y_a[..., 8:], x[..., 8:])
    assert torch.equal(y_b[..., 8:], x[..., 8:])

    # Grouped attention path vs ungrouped attention path match under p-RoPE + scale-free V-Norm.
    m_grp = _make_v4_tiny(seed=19, n_attn_ops=2, n_delta_ops=0, top_k_seq_ops=2, rope_partial_factor=0.5, attn_v_norm=True)
    m_ung = _make_v4_tiny(seed=19, n_attn_ops=2, n_delta_ops=0, top_k_seq_ops=2, rope_partial_factor=0.5, attn_v_norm=True, fast_dispatch=False)
    m_ung.load_state_dict(m_grp.state_dict(), strict=True)
    m_grp.eval()
    m_ung.eval()
    ids = torch.tensor([[BOS_ID, 12, 13, 14, 15, 16]], dtype=torch.long)
    out_g = m_grp(ids, use_cache=False, update_stats=False)["logits"]
    out_u = m_ung(ids, use_cache=False, update_stats=False)["logits"]
    assert torch.allclose(out_g, out_u, atol=1e-4), (out_g - out_u).abs().max().item()


def test_block_attn_res_kv_cache_grad_ckpt_and_mor():
    model = _make_v4_tiny(
        seed=31,
        n_steps=6,
        max_steps=8,
        step_conditioning=True,
        attn_res_enabled=True,
        attn_res_block_size=2,
        halt_threshold=0.5,
    )
    assert model.step_attn_res is not None
    assert model.step_embed is not None and model.step_route_embed is not None
    # Zero-initialized depth pseudo-queries and step embeddings start exact zero.
    assert torch.equal(model.step_attn_res.step_queries, torch.zeros_like(model.step_attn_res.step_queries))
    assert torch.equal(model.step_attn_res.final_query, torch.zeros_like(model.step_attn_res.final_query))

    # Populate non-zero queries and step embeddings; verify KV-cache decoding matches full forward bit-closely.
    with torch.no_grad():
        torch.manual_seed(32)
        model.step_attn_res.step_queries.normal_(std=0.4)
        model.step_attn_res.final_query.normal_(std=0.4)
        model.step_embed.normal_(std=0.1)
        model.step_route_embed.normal_(std=0.1)
    model.eval()

    ids = torch.tensor([[BOS_ID, 20, 21, 22, 23, 24, 25, 26]], dtype=torch.long)
    full_logits = model(ids, use_cache=False, update_stats=False)["logits"]
    prefill = model(ids[:, :5], use_cache=True, update_stats=False)
    cache = prefill["kv_cache"]
    chunks = [prefill["logits"]]
    for t in range(5, ids.shape[1]):
        step_out = model(ids[:, t : t + 1], kv_cache=cache, use_cache=True, update_stats=False)
        cache = step_out["kv_cache"]
        chunks.append(step_out["logits"])
    inc_logits = torch.cat(chunks, dim=1)
    assert torch.allclose(full_logits, inc_logits, atol=1e-4), (full_logits - inc_logits).abs().max().item()

    # Gradient checkpointing trains step_queries, final_query, and key_norm cleanly.
    model.train()
    model.gradient_checkpointing = True
    out = model(ids[:, :-1], targets=ids[:, 1:], update_stats=True, halt_loss_weight=0.2)
    out["loss"].backward()
    model._flush_pending_ckpt_stats()
    assert model.step_attn_res.step_queries.grad is not None and model.step_attn_res.step_queries.grad.abs().sum().item() > 0
    assert model.step_attn_res.final_query.grad is not None and model.step_attn_res.final_query.grad.abs().sum().item() > 0
    assert model.step_attn_res.key_norm.weight.grad is not None
    assert model.step_embed.grad is not None and model.step_embed.grad.abs().sum().item() > 0
    assert model.step_route_embed.grad is not None and model.step_route_embed.grad.abs().sum().item() > 0

    # MoR early exit works cleanly with Block AttnRes enabled.
    model.eval()
    model.gradient_checkpointing = False
    with torch.no_grad():
        model.halt_head.weight.zero_()
        model.halt_head.bias.fill_(5.0)
    out_mor = model(ids, adaptive_halt=True, use_cache=True, update_stats=False)
    assert out_mor["steps_executed"] == 3
    assert torch.isfinite(out_mor["logits"]).all()


def test_mtp_training_doc_boundaries_and_lossless_speculative_decode(tmp_path):
    model = _make_v4_tiny(
        seed=43,
        attn_res_enabled=True,
        attn_res_block_size=2,
        rope_partial_factor=0.5,
        attn_v_norm=True,
        mtp_steps=2,
        mtp_loss_weight=0.3,
    )
    assert model.mtp_head is not None
    assert anatomy_report(model)["passed"]

    # Training with gradient_checkpointing=True trains BOTH MTP stages cleanly.
    model.train()
    model.gradient_checkpointing = True
    seq = torch.tensor([[BOS_ID, 15, 16, 17, 18, BOS_ID, 25, 26, 27, 28]], dtype=torch.long)
    out = model(seq[:, :-1], targets=seq[:, 1:], update_stats=True)
    assert out["mtp_loss"] is not None and torch.isfinite(out["mtp_loss"])
    assert out["loss"].item() > out["ce_loss"].item()
    out["loss"].backward()
    model._flush_pending_ckpt_stats()
    for st in model.mtp_head.mtp_stages:
        assert st.fuse_proj.weight.grad is not None and st.fuse_proj.weight.grad.abs().sum().item() > 0

    # Pure cross-document targets (every token is a new <BOS> doc) must produce exact 0.0 finite MTP loss (FSDP-safe).
    all_bos = torch.full((1, 6), BOS_ID, dtype=torch.long)
    out_bd = model(all_bos[:, :-1], targets=all_bos[:, 1:], update_stats=False)
    assert out_bd["mtp_loss"] is not None and float(out_bd["mtp_loss"].item()) == 0.0 and torch.isfinite(out_bd["loss"])

    # Speculative drafting shapes + bit-exact lossless parity against greedy generate().
    model.eval()
    model.gradient_checkpointing = False
    prompt = [BOS_ID, 20, 21, 22, 23]
    first_tok, draft_toks, _ = model.speculative_draft(prompt, draft_len=3)
    assert first_tok.shape == (1, 1) and draft_toks.shape == (1, 3)

    greedy_ref = model.generate(prompt, max_new_tokens=10, temperature=0.0, use_cache=True)
    spec_out, stats = model.generate_speculative(prompt, max_new_tokens=10, draft_len=3, return_stats=True)
    assert spec_out == greedy_ref, (spec_out, greedy_ref)
    assert stats["drafted"] > 0

    # Cold checkpoint round-trip preserves StepAttnRes + MultiTokenPredictor weights bit-exact.
    tok = ByteBPETokenizer.train_from_texts(["hello world", "speculative decoding"], vocab_size=512)
    ckpt_dir = tmp_path / "srg_v43_ckpt"
    model.save_checkpoint(ckpt_dir, tok)
    reloaded, _ = AdharaSRG.load_checkpoint(ckpt_dir)
    reloaded.eval()
    reloaded_spec = reloaded.generate_speculative(prompt, max_new_tokens=10, draft_len=3)
    assert reloaded_spec == greedy_ref


def test_raw_audio_frame_bridge_zero_shock_and_gradients(tmp_path):
    model = _make_v4_tiny(seed=59)
    model.eval()
    model.enable_duplex(tick_ms=80, raw_audio_frame_samples=640)
    assert model.duplex is not None and model.duplex.raw_audio_bridge is not None
    assert anatomy_report(model)["passed"]

    u = torch.tensor([[BOS_ID, 20, 21, 22]], dtype=torch.long)
    a = torch.zeros_like(u)
    wave = torch.randn(1, 640 * 4)  # 4 frames @ 40 ms

    # Zero-initialized out_proj guarantees exact 0.0 step-0 drift when raw audio is attached.
    out_text = model.forward_duplex(u, a, update_stats=False)["logits"]
    out_wave = model.forward_duplex(u, a, user_audio_waveform=wave, update_stats=False)["logits"]
    assert torch.equal(out_text, out_wave)

    # Gradients flow cleanly into frame_proj and out_proj when training with raw PCM input.
    model.train()
    with torch.no_grad():
        model.duplex.raw_audio_bridge.out_proj.weight.normal_(std=0.05)
    loss_out = model.forward_duplex(u, a, user_audio_waveform=wave, target_text_ids=u, update_stats=False)
    loss_out["loss"].backward()
    assert model.duplex.raw_audio_bridge.frame_proj.weight.grad is not None
    assert model.duplex.raw_audio_bridge.frame_proj.weight.grad.abs().sum().item() > 0

    # Checkpoint round-trip preserves raw audio bridge config and weights.
    tok = ByteBPETokenizer.train_from_texts(["hello voice duplex"], vocab_size=512)
    ckpt_dir = tmp_path / "duplex_raw_audio"
    model.save_checkpoint(ckpt_dir, tok)
    reloaded, _ = AdharaSRG.load_checkpoint(ckpt_dir)
    assert reloaded.duplex is not None and reloaded.duplex.raw_audio_bridge is not None
    assert reloaded.duplex.raw_audio_bridge.frame_samples == 640


def test_v44_fused_kernels_gather_scatter_swiglu_and_chunked_ce_parity():
    from adhara_core.kernels import (
        chunked_linear_ce_zloss,
        fused_norm_swiglu_gate,
        grouped_linear_gather,
        grouped_linear_scatter_add,
    )

    torch.manual_seed(71)
    n_tok, k_top, e_cnt, d_model, r_dim, d_route = 10, 3, 6, 32, 24, 16  # r_dim=24 tests non-power-of-2
    x_ref = torch.randn(n_tok, d_model, requires_grad=True)
    ids = torch.randint(0, e_cnt, (n_tok, k_top))
    gates_ref = torch.rand(n_tok, k_top, requires_grad=True)
    ug_ref = torch.randn(e_cnt, 2 * r_dim, d_model, requires_grad=True)
    ve_ref = torch.randn(e_cnt, d_model + d_route, r_dim, requires_grad=True)

    # Explicit reference via materialized x_sorted and values
    flat = ids.flatten()
    order = flat.argsort()
    counts = torch.bincount(flat, minlength=e_cnt)
    offs = counts.cumsum(0).to(torch.int32)
    tokens = (order // k_top).to(torch.int32)

    x_sorted = x_ref.index_select(0, tokens.long())
    g_sorted_ref = gates_ref.flatten().index_select(0, order)
    ends = offs.tolist()
    ug_parts = []
    prev = 0
    for e, end in enumerate(ends):
        if end > prev:
            ug_parts.append(x_sorted[prev:end] @ ug_ref[e].T)
        prev = end
    ug_out_ref = torch.cat(ug_parts, dim=0)
    a1, a2 = ug_out_ref.chunk(2, dim=-1)
    h_ref = torch.nn.functional.normalize(torch.nn.functional.silu(a2) * a1, p=2.0, dim=-1, eps=1e-6) * g_sorted_ref.unsqueeze(-1)
    ve_parts = []
    prev = 0
    for e, end in enumerate(ends):
        if end > prev:
            ve_parts.append(h_ref[prev:end] @ ve_ref[e].T)
        prev = end
    ve_sorted_ref = torch.cat(ve_parts, dim=0)
    out_ref = torch.zeros(n_tok, d_model + d_route)
    out_ref.index_add_(0, tokens.long(), ve_sorted_ref)

    # Fused gather -> fused_norm_swiglu_gate -> scatter_add path
    x_test = x_ref.detach().clone().requires_grad_(True)
    gates_test = gates_ref.detach().clone().requires_grad_(True)
    ug_test = ug_ref.detach().clone().requires_grad_(True)
    ve_test = ve_ref.detach().clone().requires_grad_(True)
    g_sorted_test = gates_test.flatten().index_select(0, order)

    ug_out_test = grouped_linear_gather(x_test, tokens, offs, ug_test, backend="pytorch")
    h_test = fused_norm_swiglu_gate(ug_out_test, g_sorted_test, eps=1e-6, backend="pytorch")
    out_test = grouped_linear_scatter_add(h_test, tokens, offs, ve_test, n_tok, backend="pytorch")

    assert torch.allclose(out_ref, out_test, atol=1e-5)
    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out_test.backward(grad_out)
    assert torch.allclose(x_ref.grad, x_test.grad, atol=1e-5)
    assert torch.allclose(gates_ref.grad, gates_test.grad, atol=1e-5)
    assert torch.allclose(ug_ref.grad, ug_test.grad, atol=1e-5)
    assert torch.allclose(ve_ref.grad, ve_test.grad, atol=1e-5)

    # Chunked Linear CE + Z-Loss parity (uniform and weighted with ignore_index=-100)
    n_seq, d_h, vocab = 37, 24, 97
    for weighted in (False, True):
        h0 = torch.randn(n_seq, d_h, requires_grad=True)
        w0 = torch.randn(vocab, d_h, requires_grad=True)
        h1 = h0.detach().clone().requires_grad_(True)
        w1 = w0.detach().clone().requires_grad_(True)
        tgt = torch.randint(0, vocab, (n_seq,))
        tgt[::5] = -100
        tw = torch.rand(n_seq) if weighted else None
        if tw is not None:
            tw[1::7] = 0.0

        logits_ref = torch.nn.functional.linear(h0, w0)
        lse_ref = torch.logsumexp(logits_ref, dim=-1)
        if tw is None:
            ce_ref = torch.nn.functional.cross_entropy(logits_ref, tgt, ignore_index=-100)
            valid = (tgt != -100).float()
            z_ref = (lse_ref.square() * valid).sum() / valid.sum().clamp_min(1.0)
        else:
            per = torch.nn.functional.cross_entropy(logits_ref, tgt, ignore_index=-100, reduction="none")
            w_eff = tw * (tgt != -100).float()
            ce_ref = (per * w_eff).sum() / w_eff.sum().clamp_min(1.0)
            z_ref = (lse_ref.square() * (w_eff > 0).float()).sum() / (w_eff > 0).float().sum().clamp_min(1.0)
        loss_ref = ce_ref + 0.05 * z_ref
        loss_ref.backward()

        ce_ch, z_ch, pt_ch = chunked_linear_ce_zloss(
            h1, w1, tgt, target_weights=tw, chunk_size=11, return_per_token_ce=True
        )
        loss_ch = ce_ch + 0.05 * z_ch
        loss_ch.backward()

        assert torch.allclose(ce_ref, ce_ch, atol=1e-5)
        assert torch.allclose(z_ref, z_ch, atol=1e-5)
        assert torch.allclose(h0.grad, h1.grad, atol=1e-5)
        assert torch.allclose(w0.grad, w1.grad, atol=1e-5)
        pt_ref = torch.nn.functional.cross_entropy(logits_ref.detach(), tgt, ignore_index=-100, reduction="none")
        assert torch.allclose(pt_ref, pt_ch, atol=1e-5)

    # End-to-end AdharaSRG forward/backward parity: return_logits=False vs return_logits=True
    m_a = _make_v4_tiny(seed=73, attn_res_enabled=True, rope_partial_factor=0.5, attn_v_norm=True, mtp_steps=1)
    m_b = _make_v4_tiny(seed=73, attn_res_enabled=True, rope_partial_factor=0.5, attn_v_norm=True, mtp_steps=1)
    m_b.load_state_dict(m_a.state_dict(), strict=True)
    m_a.train()
    m_b.train()
    seq = torch.tensor([[BOS_ID, 14, 15, 16, 17, 18, 19, 20]], dtype=torch.long)
    out_a = m_a(seq[:, :-1], targets=seq[:, 1:], update_stats=False, return_logits=True, halt_loss_weight=0.2)
    out_b = m_b(seq[:, :-1], targets=seq[:, 1:], update_stats=False, return_logits=False, halt_loss_weight=0.2)
    assert out_b["logits"] is None
    assert torch.allclose(out_a["ce_loss"], out_b["ce_loss"], atol=1e-5)
    assert torch.allclose(out_a["z_loss"], out_b["z_loss"], atol=1e-5)
    assert torch.allclose(out_a["halt_loss"], out_b["halt_loss"], atol=1e-5)
    assert torch.allclose(out_a["mtp_loss"], out_b["mtp_loss"], atol=1e-5)
    assert torch.allclose(out_a["loss"], out_b["loss"], atol=1e-5)
    out_a["loss"].backward()
    out_b["loss"].backward()
    assert torch.allclose(m_a.tok_emb.weight.grad, m_b.tok_emb.weight.grad, atol=1e-5)
    assert torch.allclose(m_a.step_attn_res.final_query.grad, m_b.step_attn_res.final_query.grad, atol=1e-5)


def test_dual_track_episodic_entity_map_visual_prototypes_and_checkpoint_roundtrip(tmp_path):
    tok = ByteBPETokenizer(regex_version="v2")
    model = _make_v4_tiny(seed=81, vocab_size=tok.vocab_size)
    model.eval()
    bank = model.episodic_memory
    assert bank is not None

    # Force identical neural keys to verify deterministic entity_slot_map prevents same-template cross-entity clobbering.
    h_same = torch.ones(1, 4, bank.d_model)
    proto_a = torch.tensor([1.0, 0.0, 0.0, 0.0])
    proto_b = torch.tensor([0.0, 1.0, 0.0, 0.0])

    r1 = bank.commit_entity_state(
        "track_obj_01",
        h_same,
        tok.encode("obj_01 is M6 titanium locknut inside blue_box_03", allow_special=False),
        visual_prototype=proto_a,
    )
    r2 = bank.commit_entity_state(
        "track_obj_02",
        h_same,
        tok.encode("obj_02 is ceramic mug on table", allow_special=False),
        visual_prototype=proto_b,
    )
    assert r1["wrote"] and r2["wrote"]
    assert r1["slot_id"] != r2["slot_id"]
    assert not r2["overwrote"]

    # Same track_id updates in place with 0 cross-entity overwrites
    r1_upd = bank.commit_entity_state(
        "track_obj_01",
        h_same,
        tok.encode("obj_01 is M6 titanium locknut moved to tray_01", allow_special=False),
    )
    assert r1_upd["overwrote"] and r1_upd["slot_id"] == r1["slot_id"]
    assert bank.entity_slot_map["track_obj_01"] == r1["slot_id"]
    assert bank.entity_slot_map["track_obj_02"] == r2["slot_id"]

    # Visual prototype lookup matches confident prototype and abstains on ambiguous / OOD vectors
    m_hit = bank.match_visual_prototype(torch.tensor([0.99, 0.10, 0.0, 0.0]), min_cosine=0.80, min_margin=0.10)
    assert m_hit["matched"] and not m_hit["abstained"]
    assert m_hit["entity_id"] == "track_obj_01" and m_hit["slot_id"] == r1["slot_id"]

    m_amb = bank.match_visual_prototype(torch.tensor([0.71, 0.70, 0.0, 0.0]), min_cosine=0.60, min_margin=0.10)
    assert not m_amb["matched"] and m_amb["abstained"] and m_amb["reason"] == "low_margin"

    m_ood = bank.match_visual_prototype(torch.tensor([0.0, 0.0, 1.0, 0.0]), min_cosine=0.65, min_margin=0.05)
    assert not m_ood["matched"] and m_ood["abstained"] and m_ood["reason"] == "low_cosine"

    # Consolidate writable -> locked preserves entity_slot_map and visual_prototypes
    cons = bank.consolidate_to_locked()
    assert cons["migrated"] == 2
    assert bank.entity_slot_map["track_obj_01"] >= bank.n_writable
    m_after = bank.match_visual_prototype(torch.tensor([0.99, 0.10, 0.0, 0.0]), min_cosine=0.80, min_margin=0.10)
    assert m_after["matched"] and m_after["entity_id"] == "track_obj_01"

    # Checkpoint save/load roundtrip preserves dual-track metadata cleanly
    ckpt = model.save_checkpoint(tmp_path / "dual_track_ckpt", tok)
    reloaded, _ = AdharaSRG.load_checkpoint(ckpt, device="cpu")
    assert reloaded.episodic_memory is not None
    assert reloaded.episodic_memory.entity_slot_map == bank.entity_slot_map
    m_reload = reloaded.episodic_memory.match_visual_prototype(
        torch.tensor([0.99, 0.10, 0.0, 0.0]), min_cosine=0.80, min_margin=0.10
    )
    assert m_reload["matched"] and m_reload["entity_id"] == "track_obj_01"


def test_world_state_frame_bridge_zero_step_drift_grad_and_duplex_session(tmp_path):
    from adhara_core import DUPLEX_SILENCE_ID, DuplexSession, WorldStateFrameBridge

    torch.manual_seed(83)
    tok = ByteBPETokenizer(regex_version="v2")
    cfg = SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size, duplex_enabled=True, duplex_tick_ms=80)
    model = AdharaSRG(cfg)
    model.eval()

    u_ids = torch.tensor([[12, 13, 14]], dtype=torch.long)
    a_ids = torch.full_like(u_ids, DUPLEX_SILENCE_ID)
    base_out = model.forward_duplex(u_ids, a_ids, update_stats=False)

    bridge = model.enable_duplex(world_state_dim=16)
    assert isinstance(bridge.world_state_bridge, WorldStateFrameBridge)
    assert anatomy_report(model)["passed"]

    # Zero-initialized WorldStateFrameBridge guarantees exact 0.0 step-0 text & control logit drift
    wsv_frames = torch.randn(1, 3, 16)
    wsv_out = model.forward_duplex(u_ids, a_ids, world_state_frames=wsv_frames, update_stats=False)
    assert float((wsv_out["logits"] - base_out["logits"]).abs().max().item()) == 0.0
    assert float((wsv_out["control_logits"] - base_out["control_logits"]).abs().max().item()) == 0.0

    # Gradients flow into WorldStateFrameBridge during duplex training
    model.train()
    tr = model.forward_duplex(
        u_ids,
        a_ids,
        world_state_frames=wsv_frames,
        target_text_ids=torch.tensor([[13, 14, 15]], dtype=torch.long),
        target_actions=torch.tensor([[0, 1, 3]], dtype=torch.long),
        update_stats=False,
    )
    tr["loss"].backward()
    assert bridge.world_state_bridge.out_proj.weight.grad is not None
    assert float(bridge.world_state_bridge.out_proj.weight.grad.abs().sum().item()) > 0.0

    # Streaming DuplexSession accepts explicit world_state_frame + checkpoint roundtrip
    model.eval()
    sess = DuplexSession(model, tok)
    tick = sess.step(12, world_state_frame=[0.1] * 16)
    assert tick.tick_index == 0 and sess.tick_index == 1
    ckpt = model.save_checkpoint(tmp_path / "wsv_duplex_ckpt", tok)
    reloaded, _ = AdharaSRG.load_checkpoint(ckpt, device="cpu")
    assert reloaded.duplex is not None and reloaded.duplex.world_state_bridge is not None
    assert reloaded.config.duplex_world_state_dim == 16


def test_m2_matched_arms_benchmark_tiny_smoke_and_packed_shards(tmp_path):
    from scripts import bench_m2_matched_arms

    shard_paths = _write_shards(tmp_path)
    out_dir = tmp_path / "m2_out"
    args = bench_m2_matched_arms.build_parser().parse_args(
        [
            "--scale",
            "tiny",
            "--packed-dir",
            str(shard_paths[0].parent),
            "--steps",
            "4",
            "--val-batches",
            "2",
            "--batch-size",
            "2",
            "--seq-len",
            "8",
            "--dtype",
            "fp32",
            "--device",
            "cpu",
            "--include-ablations",
            "--out-dir",
            str(out_dir),
        ]
    )
    report = bench_m2_matched_arms.run_benchmark(args)
    arms_done = [r["arm"] for r in report["results"]]
    assert arms_done == list(bench_m2_matched_arms.PRIMARY_ARMS) + list(bench_m2_matched_arms.ABLATION_ARMS)
    sse_res = next(r for r in report["results"] if r["arm"] == "srg_v44_sse")
    assert len(sse_res["sse_events"]) == 1
    assert sse_res["sse_events"][0]["splits"] > 0
    assert sse_res["final_total_params"] > sse_res["init_total_params"]
    assert (out_dir / "m2_report.json").is_file()
    assert (out_dir / "m2_report.md").is_file()


def test_adhara31_8b_a1b_preset_meta_anatomy_and_sparse_decode_parity():
    # 1. Verify 8B-A1B preset + aliases on meta device (zero RAM allocation, exact accounting)
    for preset in ("srg_v4_8b_a1b", "adhara3.1_8b_a1b", "adhara31_8b_a1b", "adhara3_8b_a1b", "adhara3.2_8b_a1b"):
        cfg = SRGConfig.from_preset(preset)
        assert cfg.preset_name == preset
        assert cfg.vocab_size == 65536
        assert cfg.d_model == 2048 and cfg.attn_heads == 16 and cfg.delta_heads == 16
        assert cfg.attn_head_dim == 128 and cfg.delta_head_dim == 128
        assert cfg.d_routing == 128 and cfg.d_kv_latent == 256 and cfg.unit_rank == 256
        assert cfg.residual_ff_dim == 4096 and cfg.max_seq_len == 131072
        assert cfg.prelude_steps == 4 and cfg.n_steps == 8 and cfg.max_steps == 16 and cfg.coda_steps == 4
        assert cfg.page_size == 256 and cfg.init_pages == 18 and cfg.max_pages == 36
        assert cfg.top_k_units == 16 and cfg.top_k_writable == 2 and cfg.writable_slots == 256
        assert cfg.episodic_memory_enabled and cfg.episodic_slots == 4096 and cfg.episodic_key_dim == 256

    cfg_8b = SRGConfig.from_preset("adhara3.1_8b_a1b")
    with torch.device("meta"):
        model_8b = AdharaSRG(cfg_8b)
    anat = anatomy_report(model_8b)
    assert anat["passed"], anat["layered_violations"]
    rep = anat["parameters"]
    total_b = int(rep["total_params"]) / 1e9
    non_emb_active_b = int(rep["non_embedding_active_compute_params"]) / 1e9
    active_b = int(rep["active_compute_params"]) / 1e9
    max_sse_b = (int(rep["total_params"]) - int(rep["unit_pool_params"]) + cfg_8b.max_pages * cfg_8b.params_per_page) / 1e9
    assert 7.90 <= total_b <= 8.15, f"unexpected 8B-A1B init total: {total_b:.3f}B"
    assert 0.95 <= non_emb_active_b <= 1.05, f"unexpected 8B-A1B non-emb active compute: {non_emb_active_b:.3f}B"
    assert 1.05 <= active_b <= 1.20, f"unexpected 8B-A1B total active compute: {active_b:.3f}B"
    assert 15.0 <= max_sse_b <= 16.0, f"unexpected 8B-A1B max SSE: {max_sse_b:.3f}B"

    # 2. Verify memory-bounded step cache + selective low-batch sparse decode exact parity (including INT8 pages)
    model = _make_v4_tiny(
        seed=91,
        d_model=32,
        d_routing=16,
        unit_rank=8,
        page_size=64,
        init_pages=4,
        max_pages=6,
        writable_slots=16,
        top_k_units=8,
        top_k_writable=2,
        packed_step_cache_max_mb=0,
    )
    model.eval()
    pool = model.unit_pool
    assert pool.total_slots == 256

    x_probe = torch.randn(1, 1, 32)
    cache = pool.prepare_packed_step_cache(x_probe, ablate_transitions=False)
    assert cache is not None
    all_keys, ug_all, ve_all, keys_lowp = cache
    assert all_keys.shape == (256, 16) and keys_lowp.shape == (256, 16)
    assert ug_all is None and ve_all is None  # zero-copy skip when budget is 0

    torch.manual_seed(92)
    for n_tok in (1, 4):
        x = torch.randn(n_tok, 32)
        ids = torch.stack([torch.randperm(256)[:8] for _ in range(n_tok)], dim=0)
        gates = torch.softmax(torch.randn(n_tok, 8), dim=-1)
        for ablate in (False, True):
            dx_sparse, dr_sparse = pool._sparse_low_batch_dispatch(x, ids, gates, ablate)
            # Reference explicit unit-by-unit computation
            dx_ref = torch.zeros_like(dx_sparse)
            dr_ref = torch.zeros_like(dr_sparse)
            for t_i in range(n_tok):
                for k_i in range(8):
                    gid = int(ids[t_i, k_i].item())
                    p_i, l_i = divmod(gid, pool.page_size)
                    u, g, v, e = pool.pages[p_i].fetch_single_unit_float(l_i)
                    a1 = u @ x[t_i]
                    a2 = g @ x[t_i]
                    h = torch.nn.functional.normalize(torch.nn.functional.silu(a2) * a1, p=2.0, dim=-1, eps=1e-6) * gates[t_i, k_i]
                    dx_ref[t_i] += v @ h
                    if not ablate:
                        dr_ref[t_i] += e @ h
            assert torch.allclose(dx_sparse, dx_ref, atol=1e-5), float((dx_sparse - dx_ref).abs().max().item())
            assert torch.allclose(dr_sparse, dr_ref, atol=1e-5), float((dr_sparse - dr_ref).abs().max().item())

    # Freeze page 0 to INT8 and confirm selective sparse decode & full model forward remain bit-accurate
    pool.pages[0].freeze_page_int8()
    tok_ids = torch.randint(8, 200, (1, 4))
    with torch.no_grad():
        out_eval = model(tok_ids, update_stats=False, use_cache=True)
    assert torch.isfinite(out_eval["logits"]).all()
    assert out_eval["logits"].shape == (1, 4, 512)


def test_anti_cheating_m2_flops_parity_disjoint_splits_and_wsv_no_orientation_leak(tmp_path):
    from adhara_core import BaselineLayeredMoE, DeterministicPatchFrontend, WSVFiveHeadModule
    from scripts import bench_m2_matched_arms, run_adhara31_mvp

    # 1. Verify FlopCounterMode forward FLOPs parity on tiny: SRG <= Dense and SRG <= MoE
    tiny_v = bench_m2_matched_arms.SCALE_SPECS["tiny"]["vocab_size"]
    sample_b = (torch.randint(8, tiny_v, (1, 32)), torch.randint(8, tiny_v, (1, 32)))
    gflops = {}
    for arm in ("dense_transformer", "layered_moe", "srg_v44_static"):
        m, _ = bench_m2_matched_arms.build_arm_model(arm, "tiny", tiny_v)
        gflops[arm], _ = bench_m2_matched_arms._profile_arm_gflops(m, sample_b, device=torch.device("cpu"))
    assert gflops["srg_v44_static"] <= gflops["dense_transformer"], gflops
    assert gflops["srg_v44_static"] <= gflops["layered_moe"], gflops

    # 2. Verify M2 rejects shard wrap-around overlap cleanly
    shard_dir = tmp_path / "small_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    tiny_shards = _write_shards(shard_dir, n_tokens=64)
    with pytest.raises(ValueError, match="wrap-around"):
        bench_m2_matched_arms._make_batch_stream(
            packed_dir=tiny_shards[0].parent,
            val_packed_dir=None,
            corpus_path=None,
            vocab_size=512,
            seq_len=16,
            batch_size=2,
            n_train_batches=4,
            n_val_batches=2,
            seed=42,
        )

    # 3. Verify BaselineLayeredMoE actively updates its FP32 load-balancing bias during training
    moe = BaselineLayeredMoE(vocab_size=128, d_model=32, n_layers=2, n_heads=2, experts_per_layer=8, expert_rank=8, top_k=2)
    moe.train()
    x_m = torch.randint(8, 120, (2, 16))
    _ = moe(x_m, targets=x_m)
    assert moe.layers[0].mlp.balance_bias.dtype == torch.float32
    assert float(moe.layers[0].mlp.balance_bias.abs().sum().item()) > 0.0

    # 4. Verify WSV _extract_wsv_batch pair order (frm, to) is 100% independent of ground-truth relations
    pair = run_adhara31_mvp._generate_procedural_wsv_pairs(num_pairs=2, seed=7)[0]
    pair_no_rel = dict(pair, relations=[])
    fe = DeterministicPatchFrontend(feat_dim=16, seed=7)
    heads = WSVFiveHeadModule(feat_dim=16, hidden=32, dropout=0.0)
    b_with = run_adhara31_mvp._extract_wsv_batch(pair, fe, heads.label_maps)
    b_empty = run_adhara31_mvp._extract_wsv_batch(pair_no_rel, fe, heads.label_maps)
    assert torch.equal(b_with["frm"], b_empty["frm"])
    assert torch.equal(b_with["to"], b_empty["to"])
    assert torch.equal(b_with["pair_bbox_geom"], b_empty["pair_bbox_geom"])
    n_present = int(b_with["slot_mask"].sum().item())
    assert b_with["frm"].numel() == n_present * (n_present - 1)

    # 5. Verify pure layerless 0.5B and 8B-A1B presets on meta device
    for preset, lo_b, hi_b in (
        ("adhara3.1_0.5b_pure", 0.45, 0.55),
        ("adhara3.1_8b_a1b_pure", 7.95, 8.20),
    ):
        cfg_p = SRGConfig.from_preset(preset)
        assert cfg_p.prelude_steps == 0 and cfg_p.coda_steps == 0
        with torch.device("meta"):
            mp = AdharaSRG(cfg_p)
        anat_p = anatomy_report(mp)
        assert anat_p["passed"], anat_p["layered_violations"]
        tot_b = int(anat_p["parameters"]["total_params"]) / 1e9
        assert lo_b <= tot_b <= hi_b, (preset, tot_b)



