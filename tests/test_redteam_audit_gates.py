"""Automated CPU red-team verification gates (E01-E07, E17-E18) for Adhara3.1 / Adhara-SRG.

Covers every architecture, distributed-semantics, SSE v2, benchmark-fairness, WSV leak-freedom,
and embodied robotics safety invariant flagged in the adversarial red-team audit.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from adhara_core import (
    BOS_ID,
    EOS_ID,
    Adhara31WorldBrain,
    AdharaSRG,
    ByteBPETokenizer,
    DeterministicPatchFrontend,
    DuplexAction,
    DuplexSession,
    EntityState,
    ExpansionTrainConfig,
    HorizonSafetyGuard,
    SRGConfig,
    WSVFiveHeadModule,
    WorldStateBus,
    WorldStatePacket,
    train_with_expansion,
)
from adhara_core.trainer import _build_param_groups, _collect_no_decay_names


def _make_clean_srg(*, prelude: int = 1, n_steps: int = 6, coda: int = 1, mtp_steps: int = 0, seed: int = 42) -> AdharaSRG:
    torch.manual_seed(seed)
    cfg = SRGConfig.from_preset(
        "tiny",
        vocab_size=320,
        d_model=64,
        d_routing=32,
        d_kv_latent=32,
        unit_rank=16,
        residual_ff_dim=96,
        n_steps=n_steps,
        max_steps=max(n_steps + 2, 12),
        prelude_steps=prelude,
        coda_steps=coda,
        input_injection=True,
        step_conditioning=True,
        attn_res_enabled=True,
        attn_res_block_size=2,
        mtp_steps=mtp_steps,
        mtp_loss_weight=0.3 if mtp_steps > 0 else 0.0,
        z_loss_weight=0.0,
        page_size=16,
        init_pages=2,
        max_pages=4,
        writable_slots=4,
        top_k_units=4,
        top_k_writable=1,
        episodic_memory_enabled=True,
        episodic_slots=32,
        episodic_writable_slots=16,
    )
    return AdharaSRG(cfg)


@pytest.mark.parametrize("prelude,n_steps,coda", [(1, 6, 1), (0, 8, 0)])
@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_e01_training_forward_causality_and_cross_bos_prefix_invariance(prelude: int, n_steps: int, coda: int, grad_ckpt: bool):
    """E01 (P0-01): Training forward (update_stats=True, grad_ckpt False & True) has ZERO future/cross-BOS leakage."""
    base = _make_clean_srg(prelude=prelude, n_steps=n_steps, coda=coda, seed=42)
    m_a = copy.deepcopy(base)
    m_b = copy.deepcopy(base)
    m_a.gradient_checkpointing = grad_ckpt
    m_b.gradient_checkpointing = grad_ckpt
    m_a.train()
    m_b.train()

    g = torch.Generator().manual_seed(123)
    x1 = torch.randint(8, 200, (2, 64), generator=g)
    x1[:, 0] = BOS_ID
    x1[:, 32] = BOS_ID
    x2 = x1.clone()
    x2[:, 33:] = torch.randint(8, 200, (2, 31), generator=g)

    out1 = m_a(x1, update_stats=True, record_trace=not grad_ckpt)
    out2 = m_b(x2, update_stats=True, record_trace=not grad_ckpt)

    prefix_diff = float((out1["logits"][:, :32] - out2["logits"][:, :32]).abs().max().item())
    assert prefix_diff <= 1e-5, f"Future/cross-BOS training leakage detected: {prefix_diff}"
    if not grad_ckpt:
        op_diff = (out1["trace"]["seq_op_tensor"][:, :, :32] != out2["trace"]["seq_op_tensor"][:, :, :32]).sum().item()
        unit_diff = (out1["trace"]["unit_tensor"][:, :, :32] != out2["trace"]["unit_tensor"][:, :, :32]).sum().item()
        assert op_diff == 0 and unit_diff == 0, f"Prefix route flipped: ops={op_diff}, units={unit_diff}"


@pytest.mark.parametrize("mtp_steps", [1, 2])
def test_e02_mtp_zero_cross_bos_hidden_gradient_and_ce_invariance(mtp_steps: int):
    """E02 (P0-02): MTP 1- and 2-stage losses have exact 0.0 gradient & CE dependence across <BOS> boundaries."""
    model = _make_clean_srg(prelude=1, n_steps=3, coda=1, mtp_steps=mtp_steps, seed=77)
    model.eval()
    assert model.mtp_head is not None

    x = torch.tensor([[BOS_ID, 20, 21, 22, 23, BOS_ID, 40, 41, 42, 43, 44, 45]], dtype=torch.long)
    # Supervise ONLY document B (positions >= 5) so document A must receive exact 0.0 gradient.
    tgt = torch.tensor([[-100, 21, 22, 23, -100, 40, 41, 42, 43, 44, 45, -100]], dtype=torch.long)
    weights = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]], dtype=torch.float32)
    doc_ids = model.infer_doc_ids(x)
    pos = torch.arange(x.shape[1], dtype=torch.long).view(1, -1, 1)

    h1 = torch.randn(1, x.shape[1], model.d_model, requires_grad=True)
    loss1 = model.mtp_head.compute_loss(
        h1, tgt, model.tok_emb, model.final_norm, model._output_weight(),
        pos_coords=pos, doc_ids=doc_ids, target_weights=weights, vocab_size=model.vocab_size,
    )
    assert loss1 is not None
    loss1.backward()
    assert h1.grad is not None
    doc_a_grad_norm = float(h1.grad[:, :5, :].abs().max().item())
    assert doc_a_grad_norm <= 1e-8, f"MTP leaked gradient into prior document A: {doc_a_grad_norm}"

    # Completely overwrite document A hidden states & tokens -> document B MTP CE must be invariant.
    h2 = h1.detach().clone()
    h2[:, :5, :] = torch.randn_like(h2[:, :5, :]) * 10.0
    tgt2 = tgt.clone()
    tgt2[:, 1:4] = torch.tensor([[99, 98, 97]])
    loss2 = model.mtp_head.compute_loss(
        h2, tgt2, model.tok_emb, model.final_norm, model._output_weight(),
        pos_coords=pos, doc_ids=doc_ids, target_weights=weights, vocab_size=model.vocab_size,
    )
    assert loss2 is not None
    ce_diff = abs(float(loss1.detach().item()) - float(loss2.detach().item()))
    assert ce_diff <= 1e-6, f"MTP Doc-B loss shifted when Doc-A changed: {ce_diff}"


def test_e03_e04_sse_v2_optimizer_step_ttl_invariance_and_ckpt_parity(tmp_path: Path):
    """E03 & E04 (P0-05): TTL tracks exact optimizer steps across grad_accum, skipped steps, and save/reload."""
    torch.manual_seed(303)
    cfg = SRGConfig.from_preset(
        "tiny",
        vocab_size=320,
        d_model=64,
        d_routing=32,
        d_kv_latent=32,
        unit_rank=16,
        n_steps=4,
        page_size=16,
        init_pages=2,
        max_pages=4,
        writable_slots=4,
        top_k_units=4,
        pair_unbind_steps=6,
    )
    model = AdharaSRG(cfg)
    ev = model.unit_pool.grow_page(n_split=8, epsilon=0.02)
    assert ev["split_count"] == 8
    p0, c0 = ev["pairs"][0]
    pp, pl = divmod(p0, cfg.page_size)

    # Multiple microbatch forwards/backwards WITHOUT optimizer step must NOT decrement TTL!
    x = torch.randint(8, 200, (2, 16))
    y = torch.randint(8, 200, (2, 16))
    model.train()
    for _ in range(4):
        out = model(x, targets=y, update_stats=True, return_logits=False)
        out["loss"].backward()
    assert int(model.unit_pool.pages[pp].pair_ttl[pl].item()) == 6

    # Check train_with_expansion with grad_accum=1 vs grad_accum=4 over 3 optimizer steps -> identical TTL=3!
    stream = torch.randint(8, 200, (512,), dtype=torch.long)
    stream[::32] = BOS_ID
    m1 = copy.deepcopy(model)
    m4 = copy.deepcopy(model)
    train_with_expansion(
        m1, stream, ExpansionTrainConfig(steps=3, batch_size=4, seq_len=16, grad_accum=1, device="cpu", dtype="fp32", log_every=0)
    )
    train_with_expansion(
        m4, stream, ExpansionTrainConfig(steps=3, batch_size=1, seq_len=16, grad_accum=4, device="cpu", dtype="fp32", log_every=0)
    )
    assert int(m1.unit_pool.pages[pp].pair_ttl[pl].item()) == 3
    assert int(m4.unit_pool.pages[pp].pair_ttl[pl].item()) == 3

    # Persist pair_flush_step across save/reload -> identical unbinding trajectory on tick 4!
    m_cont = copy.deepcopy(m1)
    tok = ByteBPETokenizer(regex_version="v2")
    ckpt_dir = m1.save_checkpoint(tmp_path / "ttl_ckpt", tok)
    m_rel, _ = AdharaSRG.load_checkpoint(ckpt_dir, device="cpu")
    assert int(m_rel.unit_pool.pair_flush_step.item()) == int(m_cont.unit_pool.pair_flush_step.item()) == 3

    # Force V divergence on pair 0 right before the 4th optimizer step (flush_period=4)
    cp, cl = divmod(c0, cfg.page_size)
    with torch.no_grad():
        m_cont.unit_pool.pages[cp].V.data[cl].copy_(-m_cont.unit_pool.pages[pp].V.data[pl])
        m_rel.unit_pool.pages[cp].V.data[cl].copy_(-m_rel.unit_pool.pages[pp].V.data[pl])
    m_cont.unit_pool.step_pair_unbinding(flush_period=4)
    m_rel.unit_pool.step_pair_unbinding(flush_period=4)
    assert int(m_cont.unit_pool.pages[pp].paired_global_id[pl].item()) == -1
    assert int(m_rel.unit_pool.pages[pp].paired_global_id[pl].item()) == -1


def test_e05_fsdp_semantics_no_scalar_params_prewrap_wd_and_sharded_flush():
    """E05 (P0-03): Zero 0-D scalar params, pre-wrap canonical weight decay survives 1D FSDP sharding, shard-safe pair flush."""
    model = _make_clean_srg(prelude=1, n_steps=4, coda=1, mtp_steps=1, seed=55)
    assert model.episodic_memory is not None

    # A. Zero 0-D scalar parameters across the entire model (including episodic_memory.null_logit)
    scalars = [name for name, p in model.named_parameters() if p.dim() == 0]
    assert scalars == [], f"Found FSDP-incompatible 0-D scalar parameters: {scalars}"

    # Verify legacy 0-D null_logit checkpoint still loads strictly
    legacy_sd = {k: v.clone() for k, v in model.state_dict().items()}
    legacy_sd["episodic_memory.null_logit"] = torch.tensor(1.5, dtype=torch.float32)
    fresh = _make_clean_srg(prelude=1, n_steps=4, coda=1, mtp_steps=1, seed=55)
    fresh.load_state_dict(legacy_sd, strict=True)
    assert fresh.episodic_memory is not None and fresh.episodic_memory.null_logit.shape == (1,)
    assert abs(float(fresh.episodic_memory.null_logit.item()) - 1.5) < 1e-6

    # B. Pre-wrap canonical no-decay set classifies 1D FSDP-resharded parameters identically to unsharded model
    no_decay = _collect_no_decay_names(model)
    unsharded_groups = _build_param_groups(model, 0.1, no_decay_names=no_decay)
    unsharded_decay_count = len(unsharded_groups[0]["params"])
    assert unsharded_decay_count > 10

    class _FakeShardedWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self._fsdp_wrapped_module = inner

    sharded = copy.deepcopy(model)
    with torch.no_grad():
        for p in sharded.parameters():
            p.data = p.data.reshape(-1)  # Simulate 1-D FlatParameter shard views
    wrapped = _FakeShardedWrapper(sharded)
    sharded_groups = _build_param_groups(wrapped, 0.1, no_decay_names=no_decay)
    assert len(sharded_groups[0]["params"]) == unsharded_decay_count

    # C. flush_diverged_pairs never falsely unbinds or crashes when k_in/V are 1-D/empty FSDP shards
    model.unit_pool.grow_page(n_split=4, epsilon=0.02)
    unsharded_keys = torch.cat(
        [torch.nn.functional.normalize(p.k_in.float(), dim=-1) for p in model.unit_pool.pages], dim=0
    )
    with torch.no_grad():
        for idx, pg in enumerate(model.unit_pool.pages):
            pg.k_in = torch.nn.Parameter(torch.zeros(64 if idx == 0 else 0))
            assert pg.V is not None
            pg.V = torch.nn.Parameter(torch.zeros(64 if idx == 0 else 0))
    unbound = model.unit_pool.flush_diverged_pairs(all_keys=unsharded_keys)
    assert unbound == 0, f"Identical unsharded keys should not falsely unbind under FSDP shards, got {unbound}"


def test_e06_mor_mixed_batch_kv_cache_independence():
    """E06 (P1-06): Mixed-batch KV-cached decoding with adaptive_halt=True is 100% batch-independent."""
    model = _make_clean_srg(prelude=1, n_steps=6, coda=1, seed=66)
    model.eval()
    x_a = torch.randint(8, 200, (1, 8))
    x_b = torch.randint(8, 200, (1, 8))
    x_next_a = torch.randint(8, 200, (1, 1))
    x_next_b = torch.randint(8, 200, (1, 1))

    with torch.no_grad():
        # Single-sample reference with full depth (bsz=1 without adaptive early stop vs batched)
        out_pair = model(torch.cat([x_a, x_b], dim=0), use_cache=True, adaptive_halt=True, update_stats=False)
        out_pair_2 = model(
            torch.cat([x_next_a, x_next_b], dim=0),
            kv_cache=out_pair["kv_cache"],
            use_cache=True,
            adaptive_halt=True,
            update_stats=False,
        )
        # Replace sample B completely -> sample A's logits must stay identical!
        x_b2 = torch.randint(8, 200, (1, 8))
        x_next_b2 = torch.randint(8, 200, (1, 1))
        out_pair_alt = model(torch.cat([x_a, x_b2], dim=0), use_cache=True, adaptive_halt=True, update_stats=False)
        out_pair_alt_2 = model(
            torch.cat([x_next_a, x_next_b2], dim=0),
            kv_cache=out_pair_alt["kv_cache"],
            use_cache=True,
            adaptive_halt=True,
            update_stats=False,
        )
    diff_prefill = float((out_pair["logits"][0] - out_pair_alt["logits"][0]).abs().max().item())
    diff_decode = float((out_pair_2["logits"][0] - out_pair_alt_2["logits"][0]).abs().max().item())
    assert diff_prefill <= 1e-5, f"Mixed-batch prefill cross-talk: {diff_prefill}"
    assert diff_decode <= 1e-5, f"Mixed-batch KV decode cross-talk: {diff_decode}"


def test_e07_sse_v2_continuous_gate_zero_midpoint_jump():
    """E07 (P1-01): Losing-twin gate is C^0 continuous across progress=0.5 (zero sudden logit jump)."""
    torch.manual_seed(707)
    cfg = SRGConfig.from_preset(
        "tiny",
        vocab_size=320,
        d_model=64,
        d_routing=32,
        d_kv_latent=32,
        unit_rank=16,
        n_steps=4,
        page_size=8,
        init_pages=1,
        max_pages=2,
        writable_slots=1,
        top_k_units=8,  # Large K relative to pool so losing twin can enter Top-K at progress=0.5!
        top_k_writable=0,
        pair_unbind_steps=100,
        pair_balance_weight=0.0,
    )
    model = AdharaSRG(cfg)
    model.eval()
    pairs = model.unit_pool.split_expand([0], epsilon=0.02, target_writable=False)
    p_gid, c_gid = pairs[0]
    pp, pl = divmod(p_gid, cfg.page_size)
    cp, cl = divmod(c_gid, cfg.page_size)

    with torch.no_grad():
        kp = torch.nn.functional.normalize(model.unit_pool.pages[pp].k_in[pl].float(), dim=-1)
        r = kp.view(1, 1, -1)
        x_norm = torch.randn(1, 1, cfg.d_model)
        damp = torch.zeros(1, 1, model.unit_pool.total_slots)

        def _eval_at_ttl(ttl_val: int) -> tuple[torch.Tensor, float]:
            model.unit_pool.pages[pp].pair_ttl[pl] = ttl_val
            model.unit_pool.pages[cp].pair_ttl[cl] = ttl_val
            dx, _, _, top_idx, gates = model.unit_pool.forward_step(x_norm, r, damp, update_stats=False)
            ids = top_idx[0, 0].tolist()
            c_gate = float(gates[0, 0, ids.index(c_gid)].item()) if c_gid in ids else 0.0
            return dx, c_gate

        dx_49, g_49 = _eval_at_ttl(51)  # progress = 0.49
        dx_50, g_50 = _eval_at_ttl(50)  # progress = 0.50 (exact boundary)
        dx_51, g_51 = _eval_at_ttl(49)  # progress = 0.51
        _, g_99 = _eval_at_ttl(1)       # progress = 0.99

    assert g_49 == 0.0
    assert g_50 == 0.0, f"Expected exact 0.0 losing-twin gate at progress=0.50, got {g_50}"
    assert float((dx_50 - dx_49).abs().max().item()) <= 1e-5
    assert 0.0 <= g_51 <= g_99


def test_e17_dual_track_em_isolation_and_top1_margin_abstention():
    """E17 (P1-08 & P1-09): Saturated chat commits NEVER clobber tracked entities; top_k=1 still checks margin."""
    model = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=17)
    assert model.episodic_memory is not None
    mem = model.episodic_memory
    with torch.no_grad():
        mem.write_gate.bias.fill_(5.0)  # Force all chat turns to write

    # Fill 10 of 16 writable slots with tracked physical entities + multi-view prototypes
    h_dummy = torch.randn(1, 4, model.d_model)
    for i in range(10):
        v1 = torch.eye(16)[i]
        v2 = torch.nn.functional.normalize(torch.eye(16)[i] + 0.15 * torch.eye(16)[(i + 1) % 16], dim=-1)
        res = mem.commit_entity_state(f"ent_{i}", h_dummy, [10 + i, 20 + i], visual_prototype=v1)
        assert res["wrote"]
        res2 = mem.commit_entity_state(
            f"ent_{i}", h_dummy, [10 + i, 30 + i], visual_prototype=v2, append_visual_prototype=True
        )
        assert res2["overwrote"]
        sid = mem.entity_slot_map[f"ent_{i}"]
        assert mem.visual_prototypes[sid].shape == (2, 16)

    # Hammer with 40 chat turns (> 6 remaining chat slots -> triggers heavy eviction)
    for c in range(40):
        mem.commit_turn(torch.randn(1, 4, model.d_model), [100 + c, 101 + c], allow_write=True)

    # Zero tracked physical entities clobbered or evicted!
    assert len(mem.entity_slot_map) == 10
    for i in range(10):
        sid = mem.entity_slot_map[f"ent_{i}"]
        assert mem.slot_spans[sid] == [10 + i, 30 + i]
        assert mem.visual_prototypes[sid].shape == (2, 16)

    # top_k=1 MUST still enforce low_margin abstention on ambiguous query between ent_0 and ent_5
    ambig = torch.nn.functional.normalize(torch.eye(16)[0] + 0.99 * torch.eye(16)[5], dim=-1)
    m_top1 = mem.match_visual_prototype(ambig, top_k=1, min_cosine=0.4, min_margin=0.10, centered=False)
    assert m_top1["abstained"] is True and m_top1["reason"] == "low_margin"


def test_e18_world_state_bus_safety_latch_fifo_and_duplex_ram_bounds():
    """E18 (P0-12 & P1-10): Monotonic bus rejects stale frames, sticky safety latch holds, FIFO drops 0 tokens, RAM bounded."""
    bus = WorldStateBus(state_dim=32)
    roi_src = {"obj_1": torch.ones(8)}
    pkt_100 = WorldStatePacket(
        frame_ts_ms=100,
        visual_frontend="test",
        entities=[EntityState(track_id="obj_1", type_label="mug", present_after=True)],
    )
    seq1 = bus.publish(pkt_100, roi_features=roi_src)
    # Mutate caller objects after publish -> bus snapshot must stay immutable!
    pkt_100.entities[0].type_label = "CORRUPTED"
    roi_src["obj_1"].fill_(999.0)
    snap_pkt, _, snap_feats, _ = bus.snapshot()
    assert snap_pkt is not None and snap_pkt.entities[0].type_label == "mug"
    assert float(snap_feats["obj_1"].max().item()) == 1.0

    # Publish danger at ts=200 -> engages sticky safety latch
    danger = WorldStatePacket(
        frame_ts_ms=200,
        visual_frontend="test",
        horizon_margin_mm=0.4,
        abstention_triggered=True,
        abstention_reason="margin_le_1mm",
    )
    seq2 = bus.publish(danger)
    assert seq2 == seq1 + 1 and bus.is_safe_hold is True

    # Stale safe packet (ts=150 < 200) MUST be dropped!
    stale_safe = WorldStatePacket(frame_ts_ms=150, visual_frontend="test", horizon_margin_mm=50.0)
    seq_stale = bus.publish(stale_safe)
    assert seq_stale == seq2 and bus.dropped_stale_count == 1 and bus.is_safe_hold is True

    # Newer safe packet (ts=250) updates state, BUT sticky safety latch stays engaged until explicit clear!
    safe_250 = WorldStatePacket(frame_ts_ms=250, visual_frontend="test", horizon_margin_mm=50.0)
    bus.publish(safe_250)
    assert bus.is_safe_hold is True
    snap2, _, _, _ = bus.snapshot()
    assert snap2 is not None and snap2.abstention_triggered is True
    assert bus.acknowledge_safe_clear() is True
    assert bus.is_safe_hold is False

    # Bounded FIFO user token streaming in Adhara31WorldBrain drops 0 tokens
    srg = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=18)
    tok = ByteBPETokenizer(regex_version="v2")
    srg.enable_duplex(tick_ms=80, world_state_dim=32)
    brain = Adhara31WorldBrain(
        srg_model=srg,
        tokenizer=tok,
        visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=18),
        wsv_heads=WSVFiveHeadModule(16),
        horizon_guard=HorizonSafetyGuard(),
        world_state_dim=32,
    )
    msg = "hello world"
    expected_ids = tok.encode(msg, allow_special=False)
    assert len(expected_ids) >= 3
    streamed = [brain._next_user_token_id(msg)]
    for _ in range(len(expected_ids) - 1):
        streamed.append(brain._next_user_token_id(""))
    assert streamed == expected_ids
    assert brain._next_user_token_id("") == 0

    # DuplexSession clears _user_turn_ids on silence even when allow_write=False and bounds history
    sess = DuplexSession(srg, tok, silence_write_patience=2, max_user_turn_tokens=32)
    for t_id in range(10, 60):
        sess.step(t_id, allow_write=False, steps_override=1)
    assert len(sess._user_turn_ids) <= 32
    sess.step(0, allow_write=False, steps_override=1)
    sess.step(0, allow_write=False, steps_override=1)
    assert len(sess._user_turn_ids) == 0


def test_p0_07_08_10_m2_pure_ce_analytical_flops_and_wsv_no_gt_mask(tmp_path: Path):
    """Verify M2 pure-CE (z_loss=0), analytical FLOPs ledger (incl. SDPA), strict --corpus, and leak-free WSV loader."""
    from scripts import bench_m2_matched_arms, run_adhara31_mvp

    # 1. Pure CE on SRG M2 arms (loss == ce_loss identically)
    tiny_v = bench_m2_matched_arms.SCALE_SPECS["tiny"]["vocab_size"]
    m_srg, _ = bench_m2_matched_arms.build_arm_model("srg_v44_static", "tiny", tiny_v)
    assert isinstance(m_srg, AdharaSRG) and m_srg.config.z_loss_weight == 0.0
    x = torch.randint(8, tiny_v, (1, 32))
    out = m_srg(x, targets=x, update_stats=False, return_logits=False)
    assert abs(float(out["loss"].item()) - float(out["ce_loss"].item())) == 0.0

    # 2. Analytical FLOPs explicitly counts causal SDPA on Dense & MoE
    m_dense, _ = bench_m2_matched_arms.build_arm_model("dense_transformer", "tiny", tiny_v)
    dense_ledger = bench_m2_matched_arms._analytical_flops_ledger(m_dense, seq_len=64)
    assert dense_ledger["sdpa_causal_fwd_gflops"] > 0.0
    assert dense_ledger["total_analytical_fwd_gflops"] > dense_ledger["linear_fwd_gflops"]

    # 3. Missing --corpus path raises FileNotFoundError instead of silently falling back to synthetic data
    with pytest.raises(FileNotFoundError):
        bench_m2_matched_arms._make_batch_stream(
            packed_dir=None,
            val_packed_dir=None,
            corpus_path=tmp_path / "does_not_exist.txt",
            vocab_size=tiny_v,
            seq_len=16,
            batch_size=2,
            n_train_batches=2,
            n_val_batches=1,
            seed=42,
        )

    # 4. Default WSV manifest loader NEVER uses GT 'change' labels to erase observable bboxes
    manifest = tmp_path / "manifest.jsonl"
    row = {
        "pair_id": "p0",
        "split": "eval",
        "before": "b.png",
        "after": "a.png",
        "width": 100,
        "height": 100,
        "entities": [
            {"slot": 1, "type_key": "cup", "bbox_before": [10, 10, 30, 30], "bbox_after": [10, 10, 30, 30]},
        ],
        "changes": [{"slot": 1, "type": "appeared"}],
        "relations": [],
    }
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    clean_pairs, _ = run_adhara31_mvp._load_manifest_pairs(manifest)
    assert clean_pairs[0]["entities"][0]["bbox_before"] == [10, 10, 30, 30]


def test_codex_r1_p0a_p0b_p0c_p0d_and_p1_regressions(tmp_path: Path):
    """Regression gates covering all P0-A..D and P1 counterexamples surfaced by Codex gpt-6.3-astra."""
    from scripts import bench_m2_matched_arms

    # P0-A: Zero-supervised MTP batch keeps MTPStage attached to autograd (0.0 loss with valid grad_fn)
    m_mtp = _make_clean_srg(prelude=1, n_steps=3, coda=1, mtp_steps=2, seed=91)
    m_mtp.train()
    x_z = torch.tensor([[BOS_ID, 20, 21, 22, 23, 24, 25, 26]], dtype=torch.long)
    t_all_ign = torch.full_like(x_z, -100)
    out_z = m_mtp(x_z, targets=t_all_ign, update_stats=False, return_logits=True)
    assert out_z["mtp_loss"] is not None and float(out_z["mtp_loss"].item()) == 0.0
    assert out_z["mtp_loss"].requires_grad and out_z["ce_loss"] is not None and torch.isfinite(out_z["ce_loss"])
    out_z["loss"].backward()
    assert m_mtp.mtp_head is not None and m_mtp.mtp_head.mtp_stages[0].fuse_proj.weight.grad is not None

    # P0-B: Mid-forward danger race on WorldStateBus aborts SPEAK/TTS before commit + vec[1] & same-ts protection
    bus = WorldStateBus(state_dim=32)
    bus.publish(WorldStatePacket(frame_ts_ms=100, visual_frontend="test", horizon_margin_mm=10.0))
    srg = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=92)
    tok = ByteBPETokenizer(regex_version="v2")
    srg.enable_duplex(tick_ms=80, world_state_dim=32)
    brain = Adhara31WorldBrain(
        srg_model=srg, tokenizer=tok,
        visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=92),
        wsv_heads=WSVFiveHeadModule(16), horizon_guard=HorizonSafetyGuard(), world_state_dim=32,
    )
    orig_fwd = srg.forward_duplex

    def _racy_fwd(*args, **kwargs):
        res = orig_fwd(*args, **kwargs)
        # Simulate 20 Hz safety reflex latching mid-forward!
        bus.publish(WorldStatePacket(frame_ts_ms=102, visual_frontend="test", horizon_margin_mm=0.2))
        res["control_logits"] = torch.tensor([[[-5.0, 10.0, -5.0, -5.0]]])  # Force SPEAK logits
        return res

    srg.forward_duplex = _racy_fwd  # type: ignore[method-assign]
    r_race = brain.step_duplex_from_bus(bus, user_text="hi", steps_override=1)
    assert r_race.safe_hold is True and r_race.duplex.action == DuplexAction.YIELD
    assert r_race.duplex.abort_tts is True and r_race.duplex.tts_flushed == []

    # Same-timestamp safe frame (ts=102) MUST NOT overwrite danger at ts=102 or allow clear!
    bus.publish(WorldStatePacket(frame_ts_ms=102, visual_frontend="test", horizon_margin_mm=20.0))
    assert bus.acknowledge_safe_clear() is False
    # Newer safe frame (ts=105) keeps vec[1] == 1.0 while latched, then allows explicit clear
    bus.publish(WorldStatePacket(frame_ts_ms=105, visual_frontend="test", horizon_margin_mm=20.0))
    snap_p, snap_v, _, _ = bus.snapshot()
    assert snap_p is not None and snap_p.abstention_triggered is True and float(snap_v[1].item()) == 1.0
    assert bus.acknowledge_safe_clear(expected_version=bus.safety_version) is True
    assert bus.is_safe_hold is False

    # P0-C: Analytical FLOPs ledger reports executed dense seq FLOPs > algorithmic Top-K FLOPs and rejects unknown arms
    tiny_v = bench_m2_matched_arms.SCALE_SPECS["tiny"]["vocab_size"]
    m_srg, _ = bench_m2_matched_arms.build_arm_model("srg_v44_static", "tiny", tiny_v)
    led = bench_m2_matched_arms._analytical_flops_ledger(m_srg, seq_len=64)
    assert led["executed_dense_seq_fwd_gflops"] > led["total_analytical_fwd_gflops"]
    with pytest.raises(ValueError, match="unknown M2 arm"):
        bench_m2_matched_arms.build_arm_model("typo_arm_name", "tiny", tiny_v)

    # P1-05 & P1-06: At progress=0.50 losing twin stays -inf (never displaces normal unit), and no duplicate IDs
    torch.manual_seed(95)
    cfg_p = SRGConfig.from_preset(
        "tiny", vocab_size=320, d_model=64, d_routing=32, d_kv_latent=32, unit_rank=16,
        n_steps=2, page_size=8, init_pages=1, max_pages=2, writable_slots=2,
        top_k_units=8, top_k_writable=1, pair_unbind_steps=100, pair_balance_weight=0.0,
    )
    mp = AdharaSRG(cfg_p)
    mp.eval()
    p0, c0 = mp.unit_pool.split_expand([0], epsilon=0.02, target_writable=False)[0]
    pp, pl = divmod(p0, cfg_p.page_size)
    cp, cl = divmod(c0, cfg_p.page_size)
    with torch.no_grad():
        mp.unit_pool.pages[pp].pair_ttl[pl] = 50
        mp.unit_pool.pages[cp].pair_ttl[cl] = 50
        kp = torch.nn.functional.normalize(mp.unit_pool.pages[pp].k_in[pl].float(), dim=-1)
        _, _, _, top_idx, _ = mp.unit_pool.forward_step(
            torch.randn(1, 1, 64), kp.view(1, 1, -1), torch.zeros(1, 1, mp.unit_pool.total_slots), update_stats=False
        )
        ids = top_idx[0, 0].tolist()
        assert len(ids) == len(set(ids)), f"Duplicate unit IDs selected: {ids}"
        assert c0 not in ids, f"Losing twin displaced normal candidate at progress=0.50: {ids}"

    # P1-12: NaN visual query abstains, locked->writable update retires old prototype, query_memory_text succeeds
    assert srg.episodic_memory is not None
    mem = srg.episodic_memory
    h_d = torch.randn(1, 4, srg.d_model)
    v_a = torch.eye(16)[0]
    mem.commit_entity_state("obj_a", h_d, [15, 16], visual_prototype=v_a)
    mem.consolidate_to_locked()
    mem.commit_entity_state("obj_a", h_d, [15, 17], visual_prototype=v_a, append_visual_prototype=True)
    m_ok = mem.match_visual_prototype(v_a, min_cosine=0.5, min_margin=0.1, centered=False)
    assert m_ok["matched"] is True and m_ok["entity_id"] == "obj_a"
    m_nan = mem.match_visual_prototype(torch.full((16,), float("nan")), centered=False)
    assert m_nan["matched"] is False and m_nan["abstained"] is True
    # Verify query_memory_text no longer raises KeyError("score")
    with torch.no_grad():
        mem.null_logit.fill_(-10.0)
    hits = brain.query_memory_text("test", top_k=2)
    assert all("score" in h and "weight" in h for h in hits)


def test_codex_r1_p1_04_07_13_and_p2_01_regressions():
    """Verify exact per-stage MTP microbatch parity, fractional weights, fresh post-step unbind, and bounded duplex RAM."""
    from adhara_core import BaselineDenseTransformer, BaselineLayeredMoE
    from adhara_core.kernels import chunked_linear_ce_zloss
    from adhara_core.trainer import _mtp_stage_valid_weights

    # P1-04A: Fractional target_weights (< 1.0) split-microbatch matches full-batch CE exactly
    torch.manual_seed(104)
    h = torch.randn(4, 64)
    w = torch.randn(128, 64)
    t = torch.tensor([10, 20, 30, 40])
    tw = torch.tensor([0.2, 0.0, 1.0, 1.0])
    ce_full, _, _ = chunked_linear_ce_zloss(h, w, t, target_weights=tw, ignore_index=-100)
    ce_a, _, _ = chunked_linear_ce_zloss(h[:2], w, t[:2], target_weights=tw[:2], ignore_index=-100)
    ce_b, _, _ = chunked_linear_ce_zloss(h[2:], w, t[2:], target_weights=tw[2:], ignore_index=-100)
    ce_split = (0.2 * ce_a + 2.0 * ce_b) / 2.2
    assert abs(float(ce_full.item()) - float(ce_split.item())) <= 1e-5

    # P1-04B: Multi-stage MTP microbatch gradients match single-batch gradients across varying <BOS> density
    m_full = _make_clean_srg(prelude=1, n_steps=2, coda=1, mtp_steps=2, seed=105)
    m_acc = copy.deepcopy(m_full)
    m_full.train()
    m_acc.train()
    x_a = torch.tensor([[BOS_ID, 20, 21, 22, 23, 24, 25, 26]])
    x_b = torch.tensor([[BOS_ID, 30, BOS_ID, 31, BOS_ID, 32, 33, 34]])
    y_a = torch.tensor([[20, 21, 22, 23, 24, 25, 26, 27]])
    y_b = torch.tensor([[30, -100, 31, -100, 32, 33, 34, 35]])
    x_cat, y_cat = torch.cat([x_a, x_b], dim=0), torch.cat([y_a, y_b], dim=0)

    m_full(x_cat, targets=y_cat, update_stats=False, return_logits=False)["loss"].backward()

    ce_denoms = [float((y_a != -100).sum().item()), float((y_b != -100).sum().item())]
    mtp_denoms = [_mtp_stage_valid_weights(m_acc, x_a, y_a), _mtp_stage_valid_weights(m_acc, x_b, y_b)]
    tot_ce = sum(ce_denoms)
    tot_mtp = [mtp_denoms[0][k] + mtp_denoms[1][k] for k in range(2)]
    for xm, ym, cd, md in ((x_a, y_a, ce_denoms[0], mtp_denoms[0]), (x_b, y_b, ce_denoms[1], mtp_denoms[1])):
        m_acc(
            xm, targets=ym, update_stats=False, return_logits=False,
            loss_scale=cd / tot_ce,
            mtp_stage_scales=[md[k] / tot_mtp[k] for k in range(2)],
        )["loss"].backward()
    emb_diff = float((m_full.tok_emb.weight.grad - m_acc.tok_emb.weight.grad).abs().max().item())
    mtp_diff = float(
        (m_full.mtp_head.mtp_stages[0].fuse_proj.weight.grad - m_acc.mtp_head.mtp_stages[0].fuse_proj.weight.grad)
        .abs()
        .max()
        .item()
    )
    assert emb_diff <= 1e-5 and mtp_diff <= 1e-5, f"MTP microbatch grad mismatch: emb={emb_diff}, mtp={mtp_diff}"

    # P1-07: flush_diverged_pairs prefers fresh post-step keys over stale pre-step cached keys
    m_p = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=107)
    p0, c0 = m_p.unit_pool.grow_page(n_split=2, epsilon=0.02)["pairs"][0]
    stale_keys = torch.cat([torch.nn.functional.normalize(pg.k_in.float(), dim=-1) for pg in m_p.unit_pool.pages], dim=0)
    pp, pl = divmod(p0, m_p.config.page_size)
    cp, cl = divmod(c0, m_p.config.page_size)
    with torch.no_grad():
        m_p.unit_pool.pages[cp].k_in.data[cl].copy_(-m_p.unit_pool.pages[pp].k_in.data[pl])
    assert m_p.unit_pool.flush_diverged_pairs(all_keys=stale_keys) >= 1

    # P1-13: Head-preserving FIFO, bounded KV cache length, and O(1) continuous SPEAK decoder buffer
    srg = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=113)
    tok = ByteBPETokenizer(regex_version="v2")
    srg.enable_duplex(tick_ms=80, world_state_dim=32)
    brain = Adhara31WorldBrain(
        srg_model=srg, tokenizer=tok,
        visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=113),
        wsv_heads=WSVFiveHeadModule(16), horizon_guard=HorizonSafetyGuard(), world_state_dim=32,
    )
    first_expected = tok.encode("A", allow_special=False)[0]
    assert brain._next_user_token_id("A" + "b" * 600) == first_expected

    sess = DuplexSession(srg, tok, max_cache_tokens=6)
    for _ in range(12):
        sess.step(0, action_override=DuplexAction.SPEAK, steps_override=1)
    assert sess.kv_cache is not None
    assert sess.kv_cache["steps"][0]["shared_latent_kv"].shape[1] <= 6
    assert len(sess._pending_out_tokens) <= 8

    # P2-01: All-ignored targets produce finite 0.0 loss in Dense and MoE baselines
    for cls in (BaselineDenseTransformer, BaselineLayeredMoE):
        bm = cls(vocab_size=128, d_model=32, n_layers=1, n_heads=2) if cls is BaselineDenseTransformer else cls(
            vocab_size=128, d_model=32, n_layers=1, n_heads=2, experts_per_layer=4, expert_rank=8, top_k=2
        )
        xd = torch.randint(8, 120, (1, 8))
        out_ign = bm(xd, targets=torch.full_like(xd, -100))
        assert torch.isfinite(out_ign["loss"]) and float(out_ign["loss"].item()) == 0.0


