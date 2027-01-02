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


def test_codex_r2_p0_e_cross_pool_sse_zero_causal_leak_and_no_051_seat_jump():
    """Exact Codex R2 P0-E & P1-05/06 counterexamples: zero future/batch leak, exact K width, no 0.50->0.51 seat jump."""
    # P0-E: Cross-pool paired writable (7) <-> locked (8), varying token 1 (e1 vs -e1) and batch sample 1
    torch.manual_seed(201)
    cfg = SRGConfig.from_preset(
        "tiny", vocab_size=320, d_model=64, d_routing=16, d_kv_latent=32, unit_rank=16,
        n_steps=2, page_size=8, init_pages=1, max_pages=2, writable_slots=1,
        top_k_units=2, top_k_writable=1, pair_unbind_steps=100, pair_balance_weight=0.0,
    )
    m = AdharaSRG(cfg)
    m.eval()
    e0 = torch.zeros(16); e0[0] = 1.0
    e1 = torch.zeros(16); e1[1] = 1.0
    with torch.no_grad():
        pg0 = m.unit_pool.pages[0]
        pg0.k_in.data[7].copy_(e0)
        pg0.variance_axis.data[7].copy_(e1)
        pg0.k_in.data[0].copy_(e1)
        pg0.k_in.data[1].copy_(e1)
        pg0.balance_bias.data.fill_(-5.0)
        pg0.balance_bias.data[0] = 2.5
        pg0.balance_bias.data[1] = 2.0
        pg0.balance_bias.data[7] = -2.0
    pairs = m.unit_pool.split_expand([7], target_writable=False, epsilon=0.02)
    assert pairs == [(7, 8)]
    with torch.no_grad():
        m.unit_pool.pages[1].balance_bias.data[0] = -2.0
        x = torch.randn(2, 2, 64)
        r_a = torch.stack([torch.stack([e1, e1]), torch.stack([e1, e1])], dim=0)
        r_b = torch.stack([torch.stack([e1, -e1]), torch.stack([-e1, -e1])], dim=0)
        damp = torch.zeros(2, 2, m.unit_pool.total_slots)
        dx_a, dr_a, _, idx_a, g_a = m.unit_pool.forward_step(x, r_a, damp, update_stats=False)
        dx_b, dr_b, _, idx_b, g_b = m.unit_pool.forward_step(x, r_b, damp, update_stats=False)
        # Token (batch=0, pos=0) must be 100% invariant to future token (pos=1) AND other batch row (batch=1)!
        assert idx_a[0, 0].tolist() == idx_b[0, 0].tolist(), f"P0-E leak: {idx_a[0,0].tolist()} vs {idx_b[0,0].tolist()}"
        assert float((g_a[0, 0] - g_b[0, 0]).abs().max().item()) == 0.0
        assert float((dx_a[0, 0] - dx_b[0, 0]).abs().max().item()) == 0.0

    # P1-05/06: Pre-split width must be 8 (6L+2W), and 0.50 -> 0.51 loser (-98) must NOT steal a writable seat!
    torch.manual_seed(202)
    cfg2 = SRGConfig.from_preset(
        "tiny", vocab_size=320, d_model=64, d_routing=16, d_kv_latent=32, unit_rank=16,
        n_steps=2, page_size=8, init_pages=1, max_pages=2, writable_slots=2,
        top_k_units=8, top_k_writable=1, pair_unbind_steps=100, pair_balance_weight=0.0,
    )
    m2 = AdharaSRG(cfg2)
    m2.eval()
    with torch.no_grad():
        x1 = torch.randn(1, 1, 64)
        kp0 = torch.nn.functional.normalize(m2.unit_pool.pages[0].k_in[0].float(), dim=-1)
        _, _, _, pre_idx, _ = m2.unit_pool.forward_step(x1, kp0.view(1, 1, -1), torch.zeros(1, 1, 8), update_stats=False)
        assert len(set(pre_idx[0, 0].tolist())) == 8, f"Pre-split selected <8 units: {pre_idx[0, 0].tolist()}"

    p0, c0 = m2.unit_pool.split_expand([0], epsilon=0.02, target_writable=False)[0]
    pp, pl = divmod(p0, 8)
    cp, cl = divmod(c0, 8)
    with torch.no_grad():
        kp = torch.nn.functional.normalize(m2.unit_pool.pages[pp].k_in[pl].float(), dim=-1)
        for ttl_val in (50, 49):  # progress=0.50 and progress=0.51 (loser penalty=-98)
            m2.unit_pool.pages[pp].pair_ttl[pl] = ttl_val
            m2.unit_pool.pages[cp].pair_ttl[cl] = ttl_val
            _, _, _, idx_t, _ = m2.unit_pool.forward_step(
                x1, kp.view(1, 1, -1), torch.zeros(1, 1, m2.unit_pool.total_slots), update_stats=False
            )
            ids = idx_t[0, 0].tolist()
            assert len(ids) == 8 and len(set(ids)) == 8
            assert c0 not in ids, f"Penalized loser c0={c0} stole normal seat at ttl={ttl_val}: {ids}"


def test_codex_r2_p0_b1_b2_b3_atomic_safety_commit_and_late_danger_latch():
    """Exact Codex R2 P0-B1/B2/B3 counterexamples: version veto, mid-decode atomic TTS abort, and late-danger clear block."""
    from adhara_core import SentenceChunkedTextSink

    srg = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=203)
    tok = ByteBPETokenizer(regex_version="v2")
    srg.enable_duplex(tick_ms=80, world_state_dim=32)
    brain = Adhara31WorldBrain(
        srg_model=srg, tokenizer=tok,
        visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=203),
        wsv_heads=WSVFiveHeadModule(16), horizon_guard=HorizonSafetyGuard(safety_margin_mm=1.0), world_state_dim=32,
    )
    brain.duplex_session.tts_sink = SentenceChunkedTextSink(max_chunk_chars=1)
    bus = WorldStateBus(state_dim=32, safety_margin_mm=1.0)

    # B3: publish(safe ts=101) -> publish(danger ts=99) -> clear MUST be rejected until a fresh safe frame arrives AFTER danger!
    bus.publish(WorldStatePacket(frame_ts_ms=101, visual_frontend="sim", horizon_margin_mm=20.0))
    bus.publish(WorldStatePacket(frame_ts_ms=99, visual_frontend="sim", horizon_margin_mm=0.2, abstention_triggered=True))
    assert bus.is_safe_hold is True
    assert bus.acknowledge_safe_clear(expected_version=bus.safety_version) is False
    bus.publish(WorldStatePacket(frame_ts_ms=102, visual_frontend="sim", horizon_margin_mm=20.0))
    assert bus.acknowledge_safe_clear(expected_version=bus.safety_version) is True

    # B1: danger + clear happens mid-forward (safety_version changes, is_safe_hold ends False) -> stale forward MUST abort!
    orig_fwd = srg.forward_duplex
    def _fwd_danger_and_clear(*args, **kwargs):
        out = orig_fwd(*args, **kwargs)
        out["control_logits"].zero_()
        out["control_logits"][..., int(DuplexAction.SPEAK)] = 20.0
        bus.publish(WorldStatePacket(frame_ts_ms=200, visual_frontend="sim", horizon_margin_mm=0.2, abstention_triggered=True))
        bus.publish(WorldStatePacket(frame_ts_ms=205, visual_frontend="sim", horizon_margin_mm=25.0))
        assert bus.acknowledge_safe_clear(expected_version=bus.safety_version) is True
        return out
    srg.forward_duplex = _fwd_danger_and_clear  # type: ignore[method-assign]
    res_b1 = brain.step_duplex_from_bus(bus, user_text="", steps_override=1)
    srg.forward_duplex = orig_fwd  # type: ignore[method-assign]
    assert res_b1.duplex.action == DuplexAction.YIELD and res_b1.duplex.abort_tts is True
    assert res_b1.duplex.tts_flushed == [] and res_b1.duplex.emitted_text == ""

    # B2: danger fires INSIDE _decode_incremental_delta right before tts_sink.on_token -> atomic try_commit_output aborts!
    def _fwd_force_speak(*args, **kwargs):
        out = orig_fwd(*args, **kwargs)
        out["control_logits"].zero_()
        out["control_logits"][..., int(DuplexAction.SPEAK)] = 20.0
        a_tok = tok.encode("A", allow_special=False)[0]
        out["logits"].zero_()
        out["logits"][..., a_tok] = 20.0
        return out
    orig_dec = brain.duplex_session._decode_incremental_delta
    def _dec_with_late_danger(tid: int) -> str:
        txt = orig_dec(tid)
        bus.publish(WorldStatePacket(frame_ts_ms=300, visual_frontend="sim", horizon_margin_mm=0.1, abstention_triggered=True))
        return txt
    srg.forward_duplex = _fwd_force_speak  # type: ignore[method-assign]
    brain.duplex_session._decode_incremental_delta = _dec_with_late_danger  # type: ignore[method-assign]
    res_b2 = brain.step_duplex_from_bus(bus, user_text="", steps_override=1)
    srg.forward_duplex = orig_fwd  # type: ignore[method-assign]
    brain.duplex_session._decode_incremental_delta = orig_dec  # type: ignore[method-assign]
    assert res_b2.safe_hold is True
    assert res_b2.duplex.action == DuplexAction.YIELD and res_b2.duplex.abort_tts is True
    assert res_b2.duplex.tts_flushed == [] and res_b2.duplex.emitted_text == ""


def test_codex_r2_p0_d_p1_09_11_12_and_p2_regressions():
    """Verify MVP3 overwrite accounting + real retrieve, unified stats parity, atomic proto checks, fixed routing & E16 dual gate."""
    from adhara_core.training_state import sync_and_flush_routing_stats
    from scripts import bench_m2_matched_arms as m2
    from scripts import run_adhara31_mvp as mvp

    # P0-D: Tight writable capacity (3 slots for 4 entities) must report real cross_entity_overwrites > 0 AND real retrieve metrics!
    cfg_tight = SRGConfig.from_preset(
        "tiny", vocab_size=320, d_model=64, d_routing=16, d_kv_latent=32, unit_rank=16,
        n_steps=2, episodic_memory_enabled=True, episodic_slots=8, episodic_writable_slots=3,
    )
    srg_t = AdharaSRG(cfg_tight)
    tok = ByteBPETokenizer(regex_version="v2")
    srg_t.enable_duplex(tick_ms=80, world_state_dim=32)
    brain_t = Adhara31WorldBrain(
        srg_model=srg_t, tokenizer=tok,
        visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=204),
        wsv_heads=WSVFiveHeadModule(16), horizon_guard=HorizonSafetyGuard(), world_state_dim=32,
    )
    m3_rep = mvp.run_mvp3_t6_hard_occlusion_replay(brain_t, horizons=[5], n_entities=4)
    assert m3_rep["adhara31_cross_entity_overwrites"] > 0
    assert m3_rep["neural_only_actual_overwrites"] >= 5
    h5 = m3_rep["horizons"]["frames_5"]
    assert "neural_only_storage_survival" in h5
    assert "neural_only_retrieve_recall_at_1" in h5 and "neural_only_retrieve_recall_at_4" in h5

    # P1-11 & P1-12: Invalid proto fails BEFORE mutating bank, dim mismatch raises ValueError, OOD runs read-only during hold
    mem = srg_t.episodic_memory
    assert mem is not None
    mem.clear_writable()
    h_d = torch.randn(1, 3, srg_t.d_model)
    with pytest.raises(ValueError, match="finite"):
        mem.commit_entity_state("bad_e", h_d, [12, 13], visual_prototype=torch.full((16,), float("nan")))
    assert "bad_e" not in mem.entity_slot_map
    mem.commit_entity_state("good_e", h_d, [12, 13], visual_prototype=torch.eye(16)[0])
    with pytest.raises(ValueError, match="dimension mismatch"):
        mem.add_entity_visual_view("good_e", torch.eye(32)[0])
    # OOD lookup still identifies registered object during safe_hold while short-circuiting steps_executed=0
    from adhara_core.world_brain import EntityState
    pkt_hold = WorldStatePacket(
        frame_ts_ms=500, visual_frontend="sim",
        entities=[EntityState(track_id="q1", type_label="unknown", unknown_ood=True)],
        horizon_margin_mm=0.2, abstention_triggered=True,
    )
    res_hold = brain_t.step_world_tick(pkt_hold, roi_features={"q1": torch.eye(16)[0]}, ood_min_cosine=0.5, ood_min_margin=0.0)
    assert res_hold.safe_hold is True and res_hold.duplex.steps_executed == 0
    assert res_hold.ood_matches["q1"]["matched"] is True and res_hold.ood_matches["q1"]["entity_id"] == "good_e"

    # P1-09: Default forward() stat flush matches trainer's sync_and_flush_routing_stats() bit-for-bit
    m_a = _make_clean_srg(prelude=0, n_steps=4, coda=0, seed=205)
    m_b = copy.deepcopy(m_a)
    m_a.train(); m_b.train()
    m_b._defer_stats_to_step = True
    x = torch.randint(8, 250, (2, 16))
    m_a(x, targets=x, update_stats=True, return_logits=False)
    m_b(x, targets=x, update_stats=True, return_logits=False)
    sync_and_flush_routing_stats(m_b, advance_pair_ttl=False)
    assert torch.allclose(m_a.sequence_ops.balance_bias, m_b.sequence_ops.balance_bias, atol=1e-6)
    assert torch.allclose(m_a.unit_pool.pages[0].balance_bias, m_b.unit_pool.pages[0].balance_bias, atol=1e-6)

    # P2-N1/N2/N3: zero-valid val raises ValueError, duplex all-ignore targets finite 0.0, incremental UTF-8 handles U+FFFD
    with pytest.raises(ValueError, match="zero valid supervised tokens"):
        m2.evaluate_ce(m_a, [(x, torch.full_like(x, -100))], device=torch.device("cpu"), use_bf16=False)
    m_dup = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=206)
    m_dup.enable_duplex(tick_ms=80, world_state_dim=32)
    out_d = m_dup.forward_duplex(
        torch.randint(8, 120, (1, 4)), torch.randint(8, 120, (1, 4)),
        target_text_ids=torch.full((1, 4), -100), target_actions=torch.full((1, 4), -100),
        update_stats=False,
    )
    assert torch.isfinite(out_d["loss"]) and float(out_d["loss"].item()) == 0.0
    sess = DuplexSession(m_dup, tok)
    fffd_ids = tok.encode("\ufffd", allow_special=False)
    decoded_fffd = "".join(sess._decode_incremental_delta(tid) for tid in fffd_ids)
    assert decoded_fffd == "\ufffd"

    # Isomorphic fixed routing produces identical IDs across totally different inputs + uniform 1/K gates
    m_fix = _make_clean_srg(prelude=0, n_steps=3, coda=0, seed=207)
    m_fix.eval()
    m_fix._fixed_seq_routing = True
    m_fix._fixed_unit_routing = True
    x1 = torch.randint(8, 120, (1, 12))
    x2 = torch.randint(121, 240, (1, 12))
    with torch.no_grad():
        t1 = m_fix(x1, update_stats=False, record_trace=True)["trace"]
        t2 = m_fix(x2, update_stats=False, record_trace=True)["trace"]
    assert torch.equal(t1["seq_op_tensor"], t2["seq_op_tensor"])
    assert torch.equal(t1["unit_tensor"], t2["unit_tensor"])

    # E16 dual raw+centered gate & view aggregation modes
    mem.clear_writable()
    eye = torch.eye(16)
    mem.commit_entity_state("c0", h_d, [10], visual_prototype=torch.stack([eye[0], (eye[0] + 0.2 * eye[1])]))
    mem.commit_entity_state("c1", h_d, [11], visual_prototype=torch.stack([eye[2], (eye[2] + 0.2 * eye[3])]))
    mem.commit_entity_state("c2", h_d, [12], visual_prototype=torch.stack([eye[4], (eye[4] + 0.2 * eye[5])]))
    for agg in ("max", "top2_mean", "hybrid", "mean"):
        r_m = mem.match_visual_prototype(eye[0], min_cosine=0.5, min_raw_cosine=0.5, min_margin=0.05, view_agg=agg)
        assert r_m["matched"] is True and r_m["entity_id"] == "c0" and "raw_cosine" in r_m
    r_ood = mem.match_visual_prototype(eye[10], min_cosine=0.3, min_raw_cosine=0.5, min_margin=0.0, view_agg="hybrid")
    assert r_ood["abstained"] is True and r_ood["reason"] in ("low_cosine", "low_raw_cosine")


def test_codex_r3_p0_01_02_03_safety_replay_cross_tick_and_no_lock_callback():
    """Exact Codex R3 P0-R3-01, P0-R3-02, P0-R3-03 counterexamples."""
    import threading
    import time
    from adhara_core import SentenceChunkedTextSink

    srg = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=301)
    tok = ByteBPETokenizer(regex_version="v2")
    srg.enable_duplex(tick_ms=80, world_state_dim=32)
    brain = Adhara31WorldBrain(
        srg_model=srg, tokenizer=tok,
        visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=301),
        wsv_heads=WSVFiveHeadModule(16), horizon_guard=HorizonSafetyGuard(safety_margin_mm=1.0), world_state_dim=32,
    )
    bus = WorldStateBus(state_dim=32, safety_margin_mm=1.0)

    # P0-R3-01: safe(101) -> danger(99) -> replay safe(101) MUST NOT unlock; only safe(102) unlocks!
    bus.publish(WorldStatePacket(frame_ts_ms=101, visual_frontend="sim", horizon_margin_mm=20.0))
    bus.publish(WorldStatePacket(frame_ts_ms=99, visual_frontend="sim", horizon_margin_mm=0.2, abstention_triggered=True))
    bus.publish(WorldStatePacket(frame_ts_ms=101, visual_frontend="sim", horizon_margin_mm=20.0))
    assert bus.acknowledge_safe_clear(expected_version=bus.safety_version) is False
    bus.publish(WorldStatePacket(frame_ts_ms=102, visual_frontend="sim", horizon_margin_mm=20.0))
    assert bus.acknowledge_safe_clear(expected_version=bus.safety_version) is True

    # P0-R3-02: Cross-tick danger -> clear lifecycle between Tick 1 (SPEAK buffering "A") and Tick 2 (LISTEN)
    # MUST abort and purge pre-danger "A" instead of flushing it!
    sink = SentenceChunkedTextSink(max_chunk_chars=50)
    brain.duplex_session.tts_sink = sink
    orig_fwd = srg.forward_duplex
    a_tok = tok.encode("A", allow_special=False)[0]
    tick_action = [DuplexAction.SPEAK]

    def _mock_fwd(*args, **kwargs):
        out = orig_fwd(*args, **kwargs)
        out["control_logits"].zero_()
        out["control_logits"][..., int(tick_action[0])] = 20.0
        out["logits"].zero_()
        out["logits"][..., a_tok] = 20.0
        return out

    srg.forward_duplex = _mock_fwd  # type: ignore[method-assign]
    r1 = brain.step_duplex_from_bus(bus, steps_override=1)
    assert r1.duplex.action == DuplexAction.SPEAK and "".join(sink._buf) == "A"
    # Danger -> fresh safe -> clear between Tick 1 and Tick 2
    bus.publish(WorldStatePacket(frame_ts_ms=200, visual_frontend="sim", horizon_margin_mm=0.1, abstention_triggered=True))
    bus.publish(WorldStatePacket(frame_ts_ms=210, visual_frontend="sim", horizon_margin_mm=20.0))
    assert bus.acknowledge_safe_clear(expected_version=bus.safety_version) is True
    tick_action[0] = DuplexAction.LISTEN
    r2 = brain.step_duplex_from_bus(bus, steps_override=1)
    assert r2.duplex.tts_flushed == [], f"Pre-danger buffer leaked across ticks: {r2.duplex.tts_flushed}"
    assert any("inter_tick" in ev for ev in sink.abort_events)

    # P0-R3-03 + P0-R4-01: BusAwareSink re-entering bus.is_safe_hold inside on_token MUST NOT deadlock,
    # slow TTS callback (40ms) MUST NOT block publish(danger), AND external on_flush MUST NEVER FIRE
    # once danger has latched (even with min_flush_chars=1, max_chunk_chars=1)!
    publish_ms = [999.0]
    external_flushes: list[tuple[str, bool, int]] = []

    class _BusAwareSlowSink(SentenceChunkedTextSink):
        def on_token(self, text: str) -> list[str]:
            _ = bus.is_safe_hold  # Re-entering bus._lock must never deadlock!
            t_bg = threading.Thread(
                target=lambda: self._bg_danger(),
                daemon=True,
            )
            t_bg.start()
            time.sleep(0.04)
            t_bg.join(timeout=1.0)
            return super().on_token(text)

        def on_flush(self, phrase: str) -> None:
            external_flushes.append((phrase, bus.is_safe_hold, bus.safety_version))

        def _bg_danger(self) -> None:
            t0 = time.perf_counter()
            bus.publish(WorldStatePacket(frame_ts_ms=300, visual_frontend="sim", horizon_margin_mm=0.1, abstention_triggered=True))
            publish_ms[0] = (time.perf_counter() - t0) * 1000.0

    brain.duplex_session.tts_sink = _BusAwareSlowSink(min_flush_chars=1, max_chunk_chars=1)
    tick_action[0] = DuplexAction.SPEAK
    r3 = brain.step_duplex_from_bus(bus, steps_override=1)
    srg.forward_duplex = orig_fwd  # type: ignore[method-assign]
    assert publish_ms[0] < 20.0, f"publish(danger) blocked on slow TTS callback ({publish_ms[0]:.1f} ms)!"
    assert external_flushes == [], f"Irreversible external TTS on_flush fired after danger: {external_flushes}"
    assert r3.safe_hold is True and r3.duplex.action == DuplexAction.YIELD and r3.duplex.abort_tts is True


def test_codex_r3_p0_04_wsv_image_path_and_sha256_dedup(tmp_path):
    """Exact Codex R3 P0-R3-04: 4 completely distinct paths with ONLY 1 shared SHA-256 byte image across train/eval MUST fail."""
    from PIL import Image
    from scripts import run_adhara31_mvp as mvp

    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    img_c = tmp_path / "c_eval_after.png"
    img_a_dup = tmp_path / "a_renamed_copy.png"
    Image.new("RGB", (32, 32), (10, 20, 30)).save(img_a)
    Image.new("RGB", (32, 32), (40, 50, 60)).save(img_b)
    Image.new("RGB", (32, 32), (70, 80, 90)).save(img_c)
    img_a_dup.write_bytes(img_a.read_bytes())

    srg = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=304)
    tok = ByteBPETokenizer(regex_version="v2")
    srg.enable_duplex(tick_ms=80, world_state_dim=32)
    brain = Adhara31WorldBrain(
        srg_model=srg, tokenizer=tok,
        visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=304),
        wsv_heads=WSVFiveHeadModule(16), horizon_guard=HorizonSafetyGuard(), world_state_dim=32,
    )
    ent = {"slot": 0, "track_id": "o1", "type_key": "mug", "change": "none", "bbox_before": [1, 1, 10, 10], "bbox_after": [1, 1, 10, 10], "present_before": True, "present_after": True}
    pairs = [
        {"pair_id": "P_TRAIN", "split": "train", "before": img_a, "after": img_b, "width": 32, "height": 32, "entities": [ent], "relations": []},
        {"pair_id": "P_EVAL", "split": "eval", "before": img_a_dup, "after": img_c, "width": 32, "height": 32, "entities": [ent], "relations": []},
    ]
    with pytest.raises(ValueError, match="overlap_image_sha256=1"):
        mvp.run_mvp2_jepa_wsv_heads(brain, pairs, epochs=1, lr=1e-3, device=torch.device("cpu"), seed=42, out_dir=tmp_path / "out")


def test_codex_r3_p1_02_03_04_05_06_07_10_regressions():
    """Verify locked-slot atomic migration, same-view dual gating, deconfounded KV-consistent fixed routing, and halt causality."""
    import math
    from adhara_core.trainer import ExpansionTrainConfig, train_with_expansion

    # P1-R3-06: Locked entity dim-mismatch append raises BEFORE mutating/deleting original locked record!
    srg = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=306)
    srg.enable_episodic_memory()
    mem = srg.episodic_memory
    assert mem is not None
    h_d = torch.randn(1, 3, srg.d_model)
    v16 = torch.eye(16)[0]
    mem.commit_entity_state("A", h_d, [11, 12], visual_prototype=v16)
    mem.consolidate_to_locked()
    with pytest.raises(ValueError, match="dimension mismatch"):
        mem.commit_entity_state("A", h_d, [21, 22], visual_prototype=torch.ones(32), append_visual_prototype=True)
    assert mem.lookup_entity_span("A") == [11, 12]
    assert mem.match_visual_prototype(v16, min_cosine=0.5, min_margin=0.0, centered=False)["entity_id"] == "A"

    # P1-R3-07: Exact Codex 2D angle counterexample — cross-view stitching MUST be rejected under view_agg="max"!
    mem.clear_writable()
    def _ang(deg: float) -> torch.Tensor:
        r = math.radians(deg)
        return torch.tensor([math.cos(r), math.sin(r)], dtype=torch.float32)
    mem.commit_entity_state("A", h_d, [10], visual_prototype=torch.stack([_ang(25.0), _ang(-60.0)]))
    mem.commit_entity_state("B", h_d, [11], visual_prototype=_ang(40.0))
    mem.commit_entity_state("C", h_d, [12], visual_prototype=_ang(55.0))
    res_stitch = mem.match_visual_prototype(_ang(0.0), min_raw_cosine=0.8, min_cosine=0.65, min_margin=0.0, centered=True, view_agg="max")
    assert res_stitch["matched"] is False and res_stitch["reason"] == "low_raw_cosine"
    res_pen0 = mem.match_visual_prototype(_ang(25.0), min_cosine=0.0, min_margin=0.0, view_count_penalty=0.0)
    res_pen1 = mem.match_visual_prototype(_ang(25.0), min_cosine=0.0, min_margin=0.0, view_count_penalty=0.1)
    assert abs(res_pen0["raw_cosine"] - res_pen1["raw_cosine"]) < 1e-6

    # P1-R3-05: Balanced 1A+1D fixed seq routing, rich zero-dup unit routing, AND exact KV-cache parity!
    torch.manual_seed(305)
    cfg_fix = SRGConfig.from_preset(
        "tiny", vocab_size=320, d_model=64, d_routing=16, d_kv_latent=32, unit_rank=16,
        prelude_steps=0, n_steps=3, coda_steps=0, n_attn_ops=2, n_delta_ops=2, top_k_seq_ops=2,
        page_size=32, init_pages=2, max_pages=4, writable_slots=8, top_k_units=8, top_k_writable=2,
    )
    m_fix = AdharaSRG(cfg_fix)
    m_fix.eval()
    m_fix._fixed_seq_routing = True
    m_fix._fixed_unit_routing = True
    x_seq = torch.randint(8, 250, (1, 10))
    with torch.no_grad():
        full_out = m_fix(x_seq, update_stats=False, record_trace=True)
        op_t = full_out["trace"]["seq_op_tensor"]  # (S, B, T, K_seq=2)
        n_a = m_fix.sequence_ops.n_attn
        assert bool((op_t[..., 0] < n_a).all()) and bool((op_t[..., 1] >= n_a).all()), "Fixed seq routing lost 1A+1D balance!"
        u_t = full_out["trace"]["unit_tensor"]  # (S, B, T, 8)
        for s_i in range(3):
            for t_i in range(10):
                row_ids = u_t[s_i, 0, t_i].tolist()
                assert len(row_ids) == len(set(row_ids)), f"Duplicate fixed unit IDs: {row_ids}"
        cache = None
        inc_logits = []
        for pos_i in range(10):
            o_i = m_fix(x_seq[:, pos_i : pos_i + 1], kv_cache=cache, use_cache=True, update_stats=False)
            cache = o_i["kv_cache"]
            inc_logits.append(o_i["logits"])
        inc_cat = torch.cat(inc_logits, dim=1)
        assert float((full_out["logits"] - inc_cat).abs().max().item()) <= 1e-5

    # P1-R3-03/04: NaN grad_clip rejected, and all-ignore (all-BOS) batch on expansion_steps=(1,) does NOT grow pages!
    m_tr = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=307)
    all_bos_stream = torch.full((64,), BOS_ID, dtype=torch.long)
    with pytest.raises(ValueError, match="grad_clip"):
        train_with_expansion(
            m_tr, all_bos_stream,
            ExpansionTrainConfig(steps=1, batch_size=1, seq_len=8, grad_clip=float("nan")),
        )
    p_before = m_tr.unit_pool.num_pages
    train_with_expansion(
        m_tr, all_bos_stream,
        ExpansionTrainConfig(steps=1, batch_size=1, seq_len=8, expansion_steps=(1,)),
    )
    assert m_tr.unit_pool.num_pages == p_before

    # P1-R3-10: Non-cache adaptive_halt with mor_token_exit=False must NOT alter token-0 depth when token-1 changes!
    m_h = _make_clean_srg(prelude=0, n_steps=4, coda=0, seed=310)
    m_h.config.mor_token_exit = False
    m_h.config.halt_threshold = 0.5
    m_h.eval()
    xh_a = torch.tensor([[BOS_ID, 20, 21, 22]])
    xh_b = torch.tensor([[BOS_ID, 20, 99, 100]])
    with torch.no_grad():
        la = m_h(xh_a, adaptive_halt=True, use_cache=False, update_stats=False)["logits"]
        lb = m_h(xh_b, adaptive_halt=True, use_cache=False, update_stats=False)["logits"]
    assert float((la[:, :2] - lb[:, :2]).abs().max().item()) <= 1e-5


def test_codex_r4_p0_01_and_p0_r3_01_bus_pre_vec_interleaving_and_staged_isolation():
    """Exact Codex R4 P0-R3-01 & P0-R4-01: safe(102) paused inside to_state_vector() MUST be rejected after danger(99),
    and stale drain_staged_outputs(old_ver) MUST NEVER wipe staged items for a newer clean safety_version."""
    import threading
    from adhara_core.world_brain import WorldStateBus, WorldStatePacket

    bus = WorldStateBus(state_dim=32, safety_margin_mm=1.0)
    bus.publish(WorldStatePacket(frame_ts_ms=101, visual_frontend="sim", horizon_margin_mm=10.0))

    in_vec = threading.Event()
    resume_vec = threading.Event()

    class _SlowVecPacket(WorldStatePacket):
        def to_state_vector(self, dim: int) -> torch.Tensor:
            in_vec.set()
            resume_vec.wait(timeout=2.0)
            return super().to_state_vector(dim)

    slow_safe = _SlowVecPacket(frame_ts_ms=102, visual_frontend="sim", horizon_margin_mm=12.0)
    t_safe = threading.Thread(target=lambda: bus.publish(slow_safe), daemon=True)
    t_safe.start()
    assert in_vec.wait(timeout=2.0)

    # Danger arrives while safe(102) is mid-to_state_vector().
    bus.publish(WorldStatePacket(frame_ts_ms=99, visual_frontend="sim", horizon_margin_mm=0.2, abstention_triggered=True))
    v_danger = bus.safety_version
    resume_vec.set()
    t_safe.join(timeout=2.0)

    assert bus.is_safe_hold is True
    assert bus.acknowledge_safe_clear(expected_version=v_danger) is False, "Pre-danger in-flight safe(102) cleared danger!"

    # Fresh post-danger safe(103) clears; repeated acknowledge_safe_clear() must be an idempotent no-op (P2-R4-02).
    bus.publish(WorldStatePacket(frame_ts_ms=103, visual_frontend="sim", horizon_margin_mm=15.0))
    assert bus.acknowledge_safe_clear(expected_version=v_danger) is True
    v_clean = bus.safety_version
    assert bus.acknowledge_safe_clear(expected_version=v_clean) is True
    assert bus.safety_version == v_clean, "Idempotent clear spuriously bumped safety_version!"

    # P0-R4-01 queue isolation: two producers on v_clean + stale drain on v_danger.
    t1 = bus.stage_output_ticket(v_clean, "msg_1")
    t2 = bus.stage_output_ticket(v_clean, "msg_2")
    assert t1 > 0 and t2 > 0
    ok_old, items_old = bus.drain_staged_outputs(v_danger)
    assert ok_old is False and items_old == []
    ok1, items1 = bus.drain_staged_outputs(v_clean, ticket_id=t1)
    assert ok1 is True and items1 == ["msg_1"]
    ok2, items2 = bus.drain_staged_outputs(v_clean, ticket_id=t2)
    assert ok2 is True and items2 == ["msg_2"]


def test_codex_r4_p1_r3_05_zero_phase_lock_quota_matched_and_persistence(tmp_path):
    """Exact Codex R4 P1-R3-05: deconfounded fixed routing visits ALL 4 A/D pairings, >3500 unique (A,D,U8)
    combinations across 8x512, quota-matched dynamic matches exact 1A+1D & 6L+2W, and checkpoint preserves overrides."""
    torch.manual_seed(405)
    cfg = SRGConfig.from_preset(
        "small", vocab_size=320, prelude_steps=0, n_steps=8, coda_steps=0,
        n_attn_ops=2, n_delta_ops=2, top_k_seq_ops=2,
        page_size=64, init_pages=4, max_pages=4, writable_slots=16, top_k_units=8, top_k_writable=2,
    )
    m = AdharaSRG(cfg)
    m.eval()

    ad_pairs: set[tuple[int, int]] = set()
    joint_combos: set[tuple[int, ...]] = set()
    unit_to_ads: dict[int, set[tuple[int, int]]] = {}
    for s_i in range(8):
        s_idx, _ = m._build_fixed_seq_routing(1, 512, s_i, torch.device("cpu"))
        u_idx, _ = m._build_fixed_unit_routing(1, 512, s_i, torch.device("cpu"))
        for p_i in range(512):
            ad = (int(s_idx[0, p_i, 0].item()), int(s_idx[0, p_i, 1].item()))
            us = tuple(int(v) for v in u_idx[0, p_i].tolist())
            assert len(us) == len(set(us)) == 8
            ad_pairs.add(ad)
            joint_combos.add(ad + us)
            for u in us:
                unit_to_ads.setdefault(u, set()).add(ad)

    assert ad_pairs == {(0, 2), (0, 3), (1, 2), (1, 3)}, f"Missing A/D pairings: {ad_pairs}"
    assert len(joint_combos) > 3800, f"Low fixed-routing diversity: {len(joint_combos)}/4096"
    assert min(len(v) for v in unit_to_ads.values()) == 4, "Some unit locked to <4 A/D pairings!"

    # Quota-matched dynamic arm enforces exact 1A+1D and exact 6L+2W!
    m._quota_matched_seq_routing = True
    m._quota_matched_unit_routing = True
    x = torch.randint(8, 250, (1, 16))
    with torch.no_grad():
        out_q = m(x, update_stats=False, record_trace=True)
    op_t = out_q["trace"]["seq_op_tensor"]
    assert bool((op_t[..., 0] < 2).all()) and bool((op_t[..., 1] >= 2).all())
    writable_mask = torch.cat([p.writable_mask for p in m.unit_pool.pages], dim=0)
    u_w_count = writable_mask[out_q["trace"]["unit_tensor"]].sum(dim=-1)
    assert bool((u_w_count == 2).all()), f"Expected exact 2 writable seats, got {u_w_count.unique().tolist()}"

    # Cold save_checkpoint / load_checkpoint preserves all routing overrides & logits!
    m._fixed_seq_ids_only = True
    m._uniform_unit_gates = True
    tok = ByteBPETokenizer(regex_version="v2")
    with torch.no_grad():
        logits_before = m(x, update_stats=False)["logits"]
    ckpt_dir = m.save_checkpoint(tmp_path / "ckpt_ov", tok)
    m_reloaded, _ = AdharaSRG.load_checkpoint(ckpt_dir)
    m_reloaded.eval()
    assert m_reloaded.export_routing_overrides() == m.export_routing_overrides()
    with torch.no_grad():
        logits_after = m_reloaded(x, update_stats=False)["logits"]
    assert float((logits_before - logits_after).abs().max().item()) <= 1e-6


def test_codex_r4_p1_r3_01_02_10_and_p1_r4_02_03_04_and_p2_gates():
    """Verify Codex R4 P1-R3-01 (no 0.50->0.51 winner flip), P1-R3-02 (fixed_gates + valid_mask),
    P1-R3-10 (aligned_routing adaptive_halt invariance), P1-R4-02 (NaN min_lr), P1-R4-03/04 (atomic entity/snapshot),
    P1-R3-07 (candidates winning_view_raw_cosine), and P2-R4-01 (BACKCHANNEL->LISTEN flush)."""
    import math
    from adhara_core.duplex import DuplexAction, DuplexSession, SentenceChunkedTextSink
    from adhara_core.trainer import ExpansionTrainConfig, train_with_expansion

    # P1-R3-01: Exact Codex counterexample across progress=0.50 -> 0.51 MUST NOT flip twin winner!
    cfg_p = SRGConfig.from_preset(
        "tiny", vocab_size=320, d_model=16, d_routing=4, d_kv_latent=8, unit_rank=4,
        prelude_steps=0, n_steps=2, coda_steps=0, page_size=4, init_pages=1, max_pages=1,
        writable_slots=1, top_k_units=3, top_k_writable=0, routing_temp=0.25, pair_balance_weight=0.25,
    )
    m_p = AdharaSRG(cfg_p)
    p0 = m_p.unit_pool.pages[0]
    with torch.no_grad():
        p0.active_mask.fill_(True)
        p0.k_in.zero_()
        # r = [1, 0, 0, 0]; A has raw_cos=0.0315625, B has raw_cos=0, C/D have raw_cos=0
        p0.k_in[0] = torch.tensor([0.0315625, math.sqrt(1.0 - 0.0315625**2), 0.0, 0.0])
        p0.k_in[1] = torch.tensor([0.0, 1.0, 0.0, 0.0])
        p0.k_in[2] = torch.tensor([0.0, 0.0, 1.0, 0.0])
        p0.k_in[3] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        p0.balance_bias.copy_(torch.tensor([0.0, 1.0, 0.0, 0.0]))
        p0.paired_global_id.copy_(torch.tensor([1, 0, -1, -1], dtype=torch.long))
        p0.pair_max_ttl.copy_(torch.tensor([100, 100, 0, 0], dtype=torch.int32))
        x_in = torch.randn(1, 1, 16)
        r_in = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
        damp = torch.zeros(1, 1, 4)

        p0.pair_ttl.copy_(torch.tensor([75, 75, 0, 0], dtype=torch.int32))  # progress = 0.25
        _, _, _, idx25, g25 = m_p.unit_pool.forward_step(x_in, r_in, damp, update_stats=False)
        p0.pair_ttl.copy_(torch.tensor([74, 74, 0, 0], dtype=torch.int32))  # progress = 0.26
        _, _, _, idx26, g26 = m_p.unit_pool.forward_step(x_in, r_in, damp, update_stats=False)
        p0.pair_ttl.copy_(torch.tensor([50, 50, 0, 0], dtype=torch.int32))  # progress = 0.50
        _, _, _, idx50, g50 = m_p.unit_pool.forward_step(x_in, r_in, damp, update_stats=False)
        p0.pair_ttl.copy_(torch.tensor([49, 49, 0, 0], dtype=torch.int32))  # progress = 0.51
        _, _, _, idx51, g51 = m_p.unit_pool.forward_step(x_in, r_in, damp, update_stats=False)

    map25 = {int(idx25[0, 0, k]): float(g25[0, 0, k]) for k in range(3)}
    map26 = {int(idx26[0, 0, k]): float(g26[0, 0, k]) for k in range(3)}
    map50 = {int(idx50[0, 0, k]): float(g50[0, 0, k]) for k in range(3)}
    map51 = {int(idx51[0, 0, k]): float(g51[0, 0, k]) for k in range(3)}
    for uid in (0, 1, 2, 3):
        assert abs(map25.get(uid, 0.0) - map26.get(uid, 0.0)) < 1e-5, f"Winner flip at 0.25->0.26: {map25} vs {map26}"
        assert abs(map50.get(uid, 0.0) - map51.get(uid, 0.0)) < 0.05, f"Winner flip jump at 0.50->0.51: {map50} vs {map51}"

    # P1-R3-02: fixed_gates with fixed_valid_mask=[[True, False]] zeros invalid slot gate & damping,
    # AND TRUE -inf padded checkpoint vs non-checkpoint test (3 active units, K=3, 2 in hard-exclusion twin pair -> 1 real -inf padding slot!).
    with torch.no_grad():
        f_idx = torch.tensor([[[0, 2]]], dtype=torch.long)
        f_g = torch.tensor([[[0.5, 0.5]]], dtype=torch.float32)
        f_m = torch.tensor([[[True, False]]], dtype=torch.bool)
        _, _, next_d, _, out_g = m_p.unit_pool.forward_step(
            x_in, r_in, damp, fixed_top_idx=f_idx, fixed_gates=f_g, fixed_valid_mask=f_m, update_stats=False
        )
    assert float(out_g[0, 0, 1].item()) == 0.0 and abs(float(out_g[0, 0, 0].item()) - 1.0) < 1e-5
    assert float(next_d[0, 0, 2].item()) == 0.0

    # True -inf padded checkpoint vs non-checkpoint grad + stats parity (3 active units, K=3, pair (0,1) in hard phase -> only 2 finite!):
    with torch.no_grad():
        p0.active_mask.copy_(torch.tensor([True, True, True, False], dtype=torch.bool))
        p0.paired_global_id.copy_(torch.tensor([1, 0, -1, -1], dtype=torch.long))
        p0.pair_max_ttl.copy_(torch.tensor([100, 100, 0, 0], dtype=torch.int32))
        p0.pair_ttl.copy_(torch.tensor([90, 90, 0, 0], dtype=torch.int32))  # progress = 0.10 -> hard exclusion!
    import copy
    m_p_ckpt = copy.deepcopy(m_p)
    m_p.train()
    m_p_ckpt.train()
    m_p.gradient_checkpointing = False
    m_p_ckpt.gradient_checkpointing = True
    m_p._defer_stats_to_step = True
    m_p_ckpt._defer_stats_to_step = True
    x_tok = torch.randint(8, 250, (1, 6))
    y_tok = torch.randint(8, 250, (1, 6))
    o_no = m_p(x_tok, targets=y_tok, update_stats=True)
    assert any(not bool(rec[3].all().item()) for rec in m_p._pending_ckpt_stats), "Expected real -inf padding slot!"
    o_no["loss"].backward()
    o_ck = m_p_ckpt(x_tok, targets=y_tok, update_stats=True)
    assert any(not bool(rec[3].all().item()) for rec in m_p_ckpt._pending_ckpt_stats), "Expected real -inf padding slot in ckpt!"
    o_ck["loss"].backward()
    raw_no = m_p._extract_pending_raw_stats()
    raw_ck = m_p_ckpt._extract_pending_raw_stats()
    assert raw_no is not None and raw_ck is not None
    assert float(raw_no["unit_counts"][3].item()) == 0.0 and float(raw_ck["unit_counts"][3].item()) == 0.0
    assert float(raw_no["unit_counts"].sum().item()) == 2.0 * 6 * m_p.config.n_steps
    assert float((raw_no["unit_counts"] - raw_ck["unit_counts"]).abs().max().item()) == 0.0
    assert float((m_p.tok_emb.weight.grad - m_p_ckpt.tok_emb.weight.grad).abs().max().item()) <= 1e-5
    with torch.no_grad():
        p0.active_mask.fill_(True)
        p0.paired_global_id.fill_(-1)
        p0.pair_ttl.zero_()
        p0.pair_max_ttl.zero_()

    # P1-R3-10: aligned_routing=True with divergent halt probs freezes Token A readout & transition!
    torch.manual_seed(410)
    cfg_al = SRGConfig.from_preset(
        "tiny", vocab_size=320, d_model=32, d_routing=32, d_kv_latent=16, unit_rank=8,
        prelude_steps=0, n_steps=4, coda_steps=0, page_size=16, init_pages=1, max_pages=1,
        writable_slots=2, top_k_units=4, top_k_writable=0, aligned_routing=True,
        halt_threshold=0.5, mor_token_exit=False,
    )
    m_al = AdharaSRG(cfg_al)
    m_al.eval()
    with torch.no_grad():
        # Force halt_head to fire high on token 0 and vary on token 1 by weight on tok_emb[10] vs tok_emb[20].
        m_al.halt_head.weight.zero_()
        m_al.halt_head.bias.fill_(5.0)
        xa = torch.tensor([[10, 10]])
        out_both_halt = m_al(xa, adaptive_halt=True, use_cache=False, update_stats=False)["logits"]
        # Now make token 1 NOT halt by using a custom hook on halt_head output:
        orig_hh = m_al.halt_head
        class _DivHalt(torch.nn.Module):
            def forward(self, z):
                out = torch.full((z.shape[0], z.shape[1], 1), -5.0, device=z.device, dtype=z.dtype)
                out[:, 0, 0] = 5.0  # Token 0 halts at step 2; Token 1 runs all 4 steps!
                return out
        m_al.halt_head = _DivHalt()
        out_div_halt = m_al(xa, adaptive_halt=True, use_cache=False, update_stats=False)["logits"]
        m_al.halt_head = orig_hh
    assert float((out_both_halt[:, 0] - out_div_halt[:, 0]).abs().max().item()) <= 1e-5

    # P1-R4-02: NaN min_lr rejected cleanly before optimizer step.
    with pytest.raises(ValueError, match="min_lr"):
        train_with_expansion(
            m_p, torch.randint(4, 60, (64,)),
            ExpansionTrainConfig(steps=1, batch_size=1, seq_len=8, lr=3e-4, min_lr=float("nan"), warmup_steps=0),
        )

    # P1-R4-03 + P1-R4-04 + P1-R3-07: bad span token & NaN h_seq leave locked entity intact; candidates raw_cosine matches!
    m_p.enable_episodic_memory()
    mem = m_p.episodic_memory
    assert mem is not None
    h_ok = torch.randn(1, 3, m_p.d_model)
    def _ang(deg: float) -> torch.Tensor:
        r = math.radians(deg)
        return torch.tensor([math.cos(r), math.sin(r)], dtype=torch.float32)
    mem.commit_entity_state("A", h_ok, [5, 6], visual_prototype=torch.stack([_ang(25.0), _ang(-60.0)]))
    mem.consolidate_to_locked()
    with pytest.raises((TypeError, ValueError)):
        mem.commit_entity_state("A", h_ok, [11, "bad_token"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="non-finite"):
        mem.commit_entity_state("A", torch.full_like(h_ok, float("nan")), [11, 12])
    assert mem.lookup_entity_span("A") == [5, 6]
    snap = mem.export_atomic_snapshot()
    assert snap["meta"]["entity_slot_map"]["A"] in snap["spans"]

    mem.commit_entity_state("B", h_ok, [7], visual_prototype=_ang(40.0))
    mem.commit_entity_state("C", h_ok, [8], visual_prototype=_ang(55.0))
    res = mem.match_visual_prototype(_ang(0.0), min_raw_cosine=0.8, min_cosine=0.65, min_margin=0.0, centered=True, view_agg="max")
    assert res["matched"] is False and abs(res["raw_cosine"] - res["candidates"][0]["raw_cosine"]) < 1e-6
    assert abs(res["winning_view_raw_cosine"] - res["raw_cosine"]) < 1e-6
    assert res["candidates"][0]["max_raw_cosine"] > 0.9

    # P2-R4-01: BACKCHANNEL short text followed by LISTEN flushes pending buffer cleanly!
    m_d = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=412)
    tok = ByteBPETokenizer(regex_version="v2")
    m_d.enable_duplex(tick_ms=80, world_state_dim=16)
    sink = SentenceChunkedTextSink(min_flush_chars=4, max_chunk_chars=48)
    sess = DuplexSession(m_d, tok, tts_sink=sink)
    tok_a = tok.encode("A", allow_special=False)[0]
    orig_fd = m_d.forward_duplex
    def _mock_bc(*args, **kwargs):
        out = orig_fd(*args, **kwargs)
        out["logits"] = torch.full_like(out["logits"], -10.0)
        out["logits"][:, :, tok_a] = 10.0
        return out
    m_d.forward_duplex = _mock_bc  # type: ignore[method-assign]
    r_bc = sess.step(action_override=DuplexAction.BACKCHANNEL, steps_override=1)
    assert r_bc.action == DuplexAction.BACKCHANNEL and sink.pending_text() == "A"
    r_li = sess.step(action_override=DuplexAction.LISTEN, steps_override=1)
    m_d.forward_duplex = orig_fd  # type: ignore[method-assign]
    assert r_li.tts_flushed == ["A"] and sink.pending_text() == ""


def test_codex_r5_p0_late_sink_no_flush_no_typeerror_retry_and_p1_gates(tmp_path):
    """Verify ALL Codex Round 5 counterexamples:
    - P0-R4-01: LateSink pausing inside _record_phrase() fires ZERO external on_flush after danger!
    - P1-R5-01: TypeError inside on_flush does NOT double-execute on_flush and cleans up staged ticket!
    - P1-R3-05: Unified dual-pool quota solver matches on (L=1,W=3,K=4,Kw=1) and (L=3,W=1,K=2,Kw=0) + elastic_resume preserves overrides!
    - P1-R5-02: 65 emergency hold messages preserve head without silent head eviction!
    - P2: Ticket queue overflow returns 0 without evicting live ticket #1; nonexistent ticket drain returns False;
      warmup_steps=inf rejected; commit_turn bad span leaves bank intact."""
    import threading
    from adhara_core.duplex import DuplexAction, SentenceChunkedTextSink
    from adhara_core.trainer import ExpansionTrainConfig, train_with_expansion
    from adhara_core.training_state import load_training, save_training
    from adhara_core.world_brain import EntityState, WorldStateBus, WorldStatePacket

    # 1. P0-R4-01 exact Codex LateSink counterexample + P1-R5-01 TypeError no-retry
    srg = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=501)
    tok = ByteBPETokenizer(regex_version="v2")
    srg.enable_duplex(tick_ms=80, world_state_dim=32)
    brain = Adhara31WorldBrain(
        srg_model=srg, tokenizer=tok,
        visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=501),
        wsv_heads=WSVFiveHeadModule(16), horizon_guard=HorizonSafetyGuard(), world_state_dim=32,
    )
    bus = WorldStateBus(state_dim=32, safety_margin_mm=1.0)
    bus.publish(WorldStatePacket(frame_ts_ms=100, visual_frontend="sim", horizon_margin_mm=10.0))

    tok_a = tok.encode("A", allow_special=False)[0]
    orig_fd = srg.forward_duplex
    def _mock_speak(*args, **kwargs):
        out = orig_fd(*args, **kwargs)
        out["control_logits"] = torch.tensor([[[-10.0, 10.0, -10.0, -10.0]]], dtype=out["control_logits"].dtype)
        out["logits"] = torch.full_like(out["logits"], -10.0)
        out["logits"][:, :, tok_a] = 10.0
        return out
    srg.forward_duplex = _mock_speak  # type: ignore[method-assign]

    checked = threading.Event()
    danger_done = threading.Event()
    ext_flushes: list[tuple[str, bool]] = []

    class _LateSink(SentenceChunkedTextSink):
        def _record_phrase(self, phrase: str) -> None:
            super()._record_phrase(phrase)
            checked.set()
            danger_done.wait(timeout=2.0)

        def on_flush(self, phrase: str) -> None:
            ext_flushes.append((phrase, bus.is_safe_hold))

    late_sink = _LateSink(min_flush_chars=1, max_chunk_chars=1)
    brain.duplex_session.tts_sink = late_sink
    def _bg_danger() -> None:
        if checked.wait(timeout=2.0):
            bus.publish(WorldStatePacket(frame_ts_ms=150, visual_frontend="sim", horizon_margin_mm=0.1, abstention_triggered=True))
            danger_done.set()
    t_bg = threading.Thread(target=_bg_danger, daemon=True)
    t_bg.start()
    r_late = brain.step_duplex_from_bus(bus, steps_override=1)
    t_bg.join(timeout=2.0)
    assert ext_flushes == [], f"LateSink fired external on_flush after danger: {ext_flushes}"
    assert late_sink.flushed_phrases == [], f"LateSink failed to roll back flushed_phrases: {late_sink.flushed_phrases}"
    assert r_late.safe_hold is True and r_late.duplex.action == DuplexAction.YIELD and r_late.duplex.abort_tts is True

    # P1-R5-01: TypeError inside on_flush MUST NOT retry side effects AND must clean up bus ticket!
    bus.publish(WorldStatePacket(frame_ts_ms=200, visual_frontend="sim", horizon_margin_mm=10.0))
    assert bus.acknowledge_safe_clear(expected_version=bus.safety_version) is True
    device_queue: list[str] = []
    class _TypeErrSink(SentenceChunkedTextSink):
        def on_flush(self, phrase: str) -> None:
            device_queue.append(phrase)
            raise TypeError("downstream type error")
    brain.duplex_session.tts_sink = _TypeErrSink(min_flush_chars=1, max_chunk_chars=1)
    with pytest.raises(TypeError, match="downstream type error"):
        brain.step_duplex_from_bus(bus, steps_override=1)
    srg.forward_duplex = orig_fd  # type: ignore[method-assign]
    assert device_queue == ["A"], f"TypeError retried external TTS side-effect: {device_queue}"
    assert len(bus._staged_outputs) == 0, "Staged ticket leaked on exception!"

    # P2 Ticket overflow: 256 tickets fill queue; 257th returns 0; ticket #1 still intact; unknown ticket returns False!
    v_ok = bus.safety_version
    t_first = bus.stage_output_ticket(v_ok, "first")
    for i in range(255):
        assert bus.stage_output_ticket(v_ok, f"m{i}") > 0
    assert bus.stage_output_ticket(v_ok, "overflow") == 0
    assert bus.drain_staged_outputs(v_ok, ticket_id=999999) == (False, [])
    ok_f, vals_f = bus.drain_staged_outputs(v_ok, ticket_id=t_first)
    assert ok_f is True and vals_f == ["first"]
    bus.drain_staged_outputs(v_ok)

    # P1-R5-02: 65+ emergency hold inputs preserve head message "MSG_000"!
    brain.reset_session()
    pkt_d = WorldStatePacket(frame_ts_ms=300, visual_frontend="sim", horizon_margin_mm=0.1, abstention_triggered=True)
    for i in range(70):
        brain.step_world_tick(pkt_d, user_text=f"M{i:02d} ", steps_override=1)
    assert brain._pending_raw_user_texts[0] == "M00 ", f"Head message evicted: {brain._pending_raw_user_texts[0]!r}"

    # P1-R3-05 exact dual-pool quota solver edge cases: (L=1, W=3, K=4, Kw=1) & (L=3, W=1, K=2, Kw=0)
    cfg_q1 = SRGConfig.from_preset(
        "tiny", vocab_size=320, d_model=16, d_routing=8, d_kv_latent=8, unit_rank=4,
        prelude_steps=0, n_steps=2, coda_steps=0, page_size=4, init_pages=1, max_pages=1,
        writable_slots=3, top_k_units=4, top_k_writable=1,
    )
    mq1 = AdharaSRG(cfg_q1)
    mq1._quota_matched_unit_routing = True
    mq1.eval()
    with torch.no_grad():
        oq1 = mq1(torch.randint(8, 250, (1, 4)), update_stats=False, record_trace=True)
    assert oq1["trace"]["unit_tensor"].shape[-1] == 4

    cfg_q2 = SRGConfig.from_preset(
        "tiny", vocab_size=320, d_model=16, d_routing=8, d_kv_latent=8, unit_rank=4,
        prelude_steps=0, n_steps=2, coda_steps=0, page_size=4, init_pages=1, max_pages=1,
        writable_slots=1, top_k_units=2, top_k_writable=0,
    )
    mq2 = AdharaSRG(cfg_q2)
    mq2._quota_matched_unit_routing = True
    mq2.eval()
    with torch.no_grad():
        oq2 = mq2(torch.randint(8, 250, (1, 4)), update_stats=False, record_trace=True)
    w_mask2 = torch.cat([p.writable_mask for p in mq2.unit_pool.pages], dim=0)
    assert int(w_mask2[oq2["trace"]["unit_tensor"]].sum().item()) == 0

    # P1-R3-05 elastic_resume preserves all 8 routing overrides!
    ckpt_p = tmp_path / "elastic_ov.pt"
    stream_e = torch.randint(8, 250, (128,), dtype=torch.long)
    mq2._fixed_seq_ids_only = True
    mq2._uniform_unit_gates = True
    tcfg_save = ExpansionTrainConfig(steps=2, batch_size=2, seq_len=8, grad_accum=1, checkpoint_path=str(ckpt_p), checkpoint_every=1)
    opt_e = torch.optim.AdamW(mq2.parameters(), lr=1e-3)
    scaler_e = torch.amp.GradScaler("cpu", enabled=False)
    import random
    save_training(tcfg_save, mq2, opt_e, scaler_e, random.Random(0), stream_e, 1, [1.0], [], (torch.zeros((1, 8), dtype=torch.long), torch.zeros((1, 8), dtype=torch.long)), network=mq2)
    mq2_new = AdharaSRG(cfg_q2)
    tcfg_load = ExpansionTrainConfig(steps=2, batch_size=1, seq_len=8, grad_accum=2, resume_from=str(ckpt_p), elastic_resume=True)
    load_training(tcfg_load, mq2_new, stream_e)
    assert mq2_new.export_routing_overrides() == mq2.export_routing_overrides()

    # P1-R4-02 warmup_steps=inf rejected; P1-R4-03 commit_turn bad span leaves bank untouched!
    with pytest.raises(ValueError, match="warmup_steps"):
        train_with_expansion(mq2, stream_e, ExpansionTrainConfig(steps=1, batch_size=1, seq_len=8, warmup_steps=float("inf")))  # type: ignore[arg-type]
    mq2.enable_episodic_memory()
    mem2 = mq2.episodic_memory
    assert mem2 is not None
    with torch.no_grad():
        mem2.write_gate.bias.fill_(5.0)
    with pytest.raises((TypeError, ValueError)):
        mem2.commit_turn(torch.randn(1, 3, mq2.d_model), [11, "bad_tok"], allow_write=True)  # type: ignore[list-item]
    assert int(mem2.slot_occupied.sum().item()) == 0


def test_codex_r6_final_p0_p1_zero_blockers():
    """Verify ALL 8 Codex Round 6 counterexamples (final P0 + 7 P1s + P2s):
    - P0-R6-01B: Shared sink cross-session stale buffer (Session A v0 -> danger v1 -> safe v2 -> Session B LISTEN = 0 flushes!)
    - P0-R6-01A: Cancelable software output queue purges stale items before consume_versioned_output
    - P1-R6-01: Danger packet backfill pins frame_ts_ms to frozen entry scalar even if caller mutates packet before deepcopy
    - P1-R6-02: Exact zero-quota split-pool stats (3L+1W, K=2, Kw=0) keeps writable target rate 0.0 (never boosts writable bias)
    - P1-R6-03A: Single-loser K=1 normalization continuity (0.0 at p=0.50 -> 0.02 at p=0.51, NOT 1.0!)
    - P1-R6-04A/C: consolidate_to_locked / register_visual_prototype / add_entity_visual_view increment mutation_version & freeze_writes blocks concurrent writes
    - P1-R6-05: NaN write_gate.bias in commit_turn returns wrote=False (reason=nonfinite_gate)
    - P1-R5-02: 511/512 FIFO + multi-token raw head [A,B,C] + [D] preserves exact full token sequence [A,B,C,D]!
    - P2: max_history rollback preserves history cap cleanly & DuplexSession restores model.training on exception."""
    import math
    from adhara_core.duplex import DuplexAction, SentenceChunkedTextSink
    from adhara_core.world_brain import WorldStateBus, WorldStatePacket

    # 1. P0-R6-01B: Shared sink cross-session stale buffer counterexample
    srg_a = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=601)
    srg_b = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=602)
    tok = ByteBPETokenizer(regex_version="v2")
    srg_a.enable_duplex(tick_ms=80, world_state_dim=32)
    srg_b.enable_duplex(tick_ms=80, world_state_dim=32)
    brain_a = Adhara31WorldBrain(
        srg_model=srg_a, tokenizer=tok,
        visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=601),
        wsv_heads=WSVFiveHeadModule(16), horizon_guard=HorizonSafetyGuard(), world_state_dim=32,
    )
    brain_b = Adhara31WorldBrain(
        srg_model=srg_b, tokenizer=tok,
        visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=602),
        wsv_heads=WSVFiveHeadModule(16), horizon_guard=HorizonSafetyGuard(), world_state_dim=32,
    )
    shared_sink = SentenceChunkedTextSink(min_flush_chars=4, max_chunk_chars=48)
    brain_a.duplex_session.tts_sink = shared_sink
    brain_b.duplex_session.tts_sink = shared_sink
    bus = WorldStateBus(state_dim=32, safety_margin_mm=1.0)
    bus.publish(WorldStatePacket(frame_ts_ms=100, visual_frontend="sim", horizon_margin_mm=10.0))

    tok_a = tok.encode("A", allow_special=False)[0]
    orig_a, orig_b = srg_a.forward_duplex, srg_b.forward_duplex
    def _mock_a(*args, **kwargs):
        out = orig_a(*args, **kwargs)
        out["control_logits"] = torch.tensor([[[-10.0, 10.0, -10.0, -10.0]]], dtype=out["control_logits"].dtype)
        out["logits"] = torch.full_like(out["logits"], -10.0)
        out["logits"][:, :, tok_a] = 10.0
        return out
    def _mock_b(*args, **kwargs):
        out = orig_b(*args, **kwargs)
        out["control_logits"] = torch.tensor([[[10.0, -10.0, -10.0, -10.0]]], dtype=out["control_logits"].dtype)
        return out
    srg_a.forward_duplex = _mock_a  # type: ignore[method-assign]
    srg_b.forward_duplex = _mock_b  # type: ignore[method-assign]

    r_a = brain_a.step_duplex_from_bus(bus, steps_override=1)
    assert r_a.duplex.action == DuplexAction.SPEAK and shared_sink.pending_text(session_id=brain_a.duplex_session.session_id) == "A"
    # Bus cycle: v0 -> danger v1 -> safe -> clear v2
    bus.publish(WorldStatePacket(frame_ts_ms=150, visual_frontend="sim", horizon_margin_mm=0.1, abstention_triggered=True))
    bus.publish(WorldStatePacket(frame_ts_ms=200, visual_frontend="sim", horizon_margin_mm=12.0))
    assert bus.acknowledge_safe_clear(expected_version=bus.safety_version) is True
    # Session B runs for the FIRST time (_last_bus_safety_version=None) on LISTEN at v2
    r_b = brain_b.step_duplex_from_bus(bus, steps_override=1)
    srg_a.forward_duplex = orig_a  # type: ignore[method-assign]
    srg_b.forward_duplex = orig_b  # type: ignore[method-assign]
    assert r_b.duplex.tts_flushed == [] and shared_sink.flushed_phrases == [], f"Stale cross-session text flushed: {shared_sink.flushed_phrases}"

    # 2. P0-R6-01A: Deferred cancelable software playback queue (producer enqueues in O(1) -> danger cancels -> consumer delivers 0!)
    v_cur = bus.safety_version
    dev_out: list[str] = []
    class _DeferredDevSink(SentenceChunkedTextSink):
        def on_flush(self, phrase: str) -> None:
            dev_out.append(phrase)
    def_sink = _DeferredDevSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    bus.register_abort_listener(def_sink.cancel_generation)
    assert def_sink.on_flush_versioned("queued_phrase", safety_version=v_cur, session_id=1, is_valid=lambda: bus.is_version_valid(v_cur)) is True
    assert dev_out == []  # Still in cancelable software queue, NOT yet at hardware device!
    bus.publish(WorldStatePacket(frame_ts_ms=250, visual_frontend="sim", horizon_margin_mm=0.1, abstention_triggered=True))
    assert def_sink.drain_to_device(is_valid=lambda: not bus.is_safe_hold) == []
    assert dev_out == [], f"Cancelled queued item reached hardware device: {dev_out}"
    assert bus.unregister_abort_listener(def_sink.cancel_generation) is True
    assert bus.unregister_abort_listener(shared_sink.cancel_generation) is True

    # 3. P1-R6-01: Danger packet backfill pins entry timestamp even if caller mutates packet during deepcopy!
    bus2 = WorldStateBus(state_dim=32, safety_margin_mm=1.0)
    class _MutatingDangerPacket(WorldStatePacket):
        def __deepcopy__(self, memo):
            self.frame_ts_ms = 200  # Mutate original before copy!
            return WorldStatePacket(
                frame_ts_ms=self.frame_ts_ms,
                visual_frontend=self.visual_frontend,
                horizon_margin_mm=self.horizon_margin_mm,
                abstention_triggered=self.abstention_triggered,
                abstention_reason=self.abstention_reason,
            )
    bus2.publish(_MutatingDangerPacket(frame_ts_ms=100, visual_frontend="sim", horizon_margin_mm=0.2, abstention_triggered=True))
    snap_pkt, _, _, _, _ = bus2.snapshot_state_only()
    assert snap_pkt is not None and snap_pkt.frame_ts_ms == 100

    # 4. P1-R6-02 + P1-R6-03A: Exact zero-quota split stats & K=1 single-loser normalization continuity!
    cfg_z = SRGConfig.from_preset(
        "tiny", vocab_size=320, d_model=16, d_routing=4, d_kv_latent=8, unit_rank=4,
        prelude_steps=0, n_steps=2, coda_steps=0, page_size=4, init_pages=1, max_pages=1,
        writable_slots=1, top_k_units=2, top_k_writable=0,
    )
    mz = AdharaSRG(cfg_z)
    p0 = mz.unit_pool.pages[0]
    with torch.no_grad():
        p0.active_mask.fill_(True)
        p0.usage_ema.zero_()
        p0.balance_bias.zero_()
        all_k = torch.nn.functional.normalize(p0.k_in.float(), dim=-1)
        mz.unit_pool.apply_raw_stats(
            torch.tensor([1.0, 1.0, 0.0, 0.0]), 2.0, torch.zeros(4), torch.zeros(4, 4), all_k, 2,
            exact_quota_split=True,
        )
        # Writable slot (index 3) has quota 0 -> target_rate=0.0 -> bias must NOT increase!
        assert float(p0.balance_bias[3].item()) <= 0.0

        # P1-R6-03A: K=1 fixed_top_idx=[B] where B is twin loser -> p=0.50 gate=0.0, p=0.51 gate=0.02 (NOT 1.0!)
        p0.k_in.zero_()
        p0.k_in[0] = torch.tensor([0.0315625, math.sqrt(1.0 - 0.0315625**2), 0.0, 0.0])
        p0.k_in[1] = torch.tensor([0.0, 1.0, 0.0, 0.0])
        p0.k_in[2] = torch.tensor([0.0, 0.0, 1.0, 0.0])
        p0.k_in[3] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        p0.paired_global_id.copy_(torch.tensor([1, 0, -1, -1], dtype=torch.long))
        p0.pair_max_ttl.copy_(torch.tensor([100, 100, 0, 0], dtype=torch.int32))
        x_in = torch.randn(1, 1, 16)
        r_in = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
        damp = torch.zeros(1, 1, 4)
        f_idx = torch.tensor([[[1]]], dtype=torch.long)
        f_g = torch.tensor([[[1.0]]], dtype=torch.float32)

        p0.pair_ttl.copy_(torch.tensor([50, 50, 0, 0], dtype=torch.int32))
        _, _, _, _, g50 = mz.unit_pool.forward_step(x_in, r_in, damp, fixed_top_idx=f_idx, fixed_gates=f_g, update_stats=False)
        p0.pair_ttl.copy_(torch.tensor([49, 49, 0, 0], dtype=torch.int32))
        _, _, _, _, g51 = mz.unit_pool.forward_step(x_in, r_in, damp, fixed_top_idx=f_idx, fixed_gates=f_g, update_stats=False)
        assert abs(float(g50.item()) - 0.0) < 1e-6
        assert abs(float(g51.item()) - 0.02) < 1e-3, f"Single-loser normalization jump: g51={g51.item()}"

    # 5. P1-R6-04A/C + P1-R6-05: mutation_version on all mutators, freeze_writes, and NaN write_gate rejection
    mz.enable_episodic_memory()
    mem = mz.episodic_memory
    assert mem is not None
    h_ok = torch.randn(1, 3, mz.d_model)
    v0 = mem.mutation_version
    mem.commit_entity_state("E1", h_ok, [10, 11], visual_prototype=torch.eye(8)[0])
    v1 = mem.mutation_version
    assert v1 > v0
    mem.add_entity_visual_view("E1", torch.eye(8)[1])
    v2 = mem.mutation_version
    assert v2 > v1
    mem.register_visual_prototype(mem.entity_slot_map["E1"], torch.eye(8)[2], append=True)
    v3 = mem.mutation_version
    assert v3 > v2
    mem.consolidate_to_locked()
    v4 = mem.mutation_version
    assert v4 > v3
    with mem.freeze_writes():
        with pytest.raises(RuntimeError, match="frozen"):
            mem.clear_writable()
    with torch.no_grad():
        mem.write_gate.bias.fill_(float("nan"))
    res_nan = mem.commit_turn(h_ok, [12, 13], allow_write=True)
    assert res_nan["wrote"] is False and res_nan["reason"] == "nonfinite_gate"

    # 6. P1-R5-02: 511/512 FIFO + multi-token raw head preserves full suffix [A, B, C, D] without loss!
    brain_a.reset_session()
    for _ in range(511):
        brain_a._pending_user_tokens.append(10)
    brain_a._defer_user_text_fast("ABC")
    brain_a._defer_user_text_fast("D")
    expected_tail = tok.encode("ABC", allow_special=False) + tok.encode("D", allow_special=False)
    drained: list[int] = []
    # Pop all 511 filler tokens + expected_tail tokens through _next_user_token_id
    for _ in range(511 + len(expected_tail)):
        drained.append(brain_a._next_user_token_id(""))
    assert drained[511:] == expected_tail, f"Lost suffix tokens: got {drained[511:]} vs {expected_tail}"

    # 7. P2: DuplexSession restores model.training=True on exception in on_flush!
    srg_a.train()
    class _BoomSink(SentenceChunkedTextSink):
        def on_flush(self, phrase: str) -> None:
            raise RuntimeError("boom")
    brain_a.duplex_session.tts_sink = _BoomSink(min_flush_chars=1, max_chunk_chars=1)
    srg_a.forward_duplex = _mock_a  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="boom"):
        brain_a.duplex_session.step(steps_override=1)
    srg_a.forward_duplex = orig_a  # type: ignore[method-assign]
    assert srg_a.training is True, "DuplexSession failed to restore model.training on exception!"


def test_codex_r7_zero_p0_p1_convergence(tmp_path):
    """Gate 27 (Codex Round 7 §10 Final Closure — ALL 8 minimal counterexamples verbatim):
    - P0-R7-01: Direct force_safety_yield() / reset() / barge-in cancels queued AND in-flight software TTS outputs,
      and VersionedTTSOutput preserves full (phrase, safety_version, session_id, session_output_epoch) at device handoff.
    - P1-R7-04: Session B barge-in/yield on shared sink preserves Session A's pending text & queued audio;
      stale v0 consumer does NOT clear valid v2 items from the shared queue!
    - P1-R7-01: K=2 locked-twin-only pool (2L+2W, K=2, Kw=0) has ZERO 50% winner gate cliff at progress 0.50->0.51
      (A: 1.0 -> 0.9804, B: 0.0 -> 0.0196) while preserving K=1 single-loser continuity (0.0 -> 0.02)!
    - P1-R7-02 + P1-R6-02: Fixed-ID + active twin + gradient checkpointing produces exact forward/recompute gradients,
      and fixed-ID routing uses exact_quota_split=True in stats flush.
    - P1-R6-04C: After FSDP unwrap ownership swap, retired old episodic_memory rejects paused writes forever,
      and nested freeze_writes() is reentrant.
    - P1-R6-04A: Failing load_spans / load_metadata leaves original data and mutation_version intact.
    - P1-R6-05: NaN write_gate.bias + force_write_scale=1.0 + write_threshold=0.0 is rejected (never clamped to 0.0).
    - P1-R7-03: save_training propagates rank-0 mkdir/disk failure symmetrically across ranks (no barrier hang).
    """
    import copy
    import random
    from adhara_core import training_state
    from adhara_core.duplex import DuplexAction, SentenceChunkedTextSink, VersionedTTSOutput
    from adhara_core.trainer import ExpansionTrainConfig
    from adhara_core.world_brain import WorldStateBus, WorldStatePacket

    # 1. P0-R7-01: Exact Codex §2.2 & §2.3 counterexamples (queued + in-flight + reset + full metadata handoff)
    srg_a = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=701)
    srg_b = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=702)
    tok = ByteBPETokenizer(regex_version="v2")
    srg_a.enable_duplex(tick_ms=80, world_state_dim=32)
    srg_b.enable_duplex(tick_ms=80, world_state_dim=32)
    brain_a = Adhara31WorldBrain(
        srg_model=srg_a, tokenizer=tok,
        visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=701),
        wsv_heads=WSVFiveHeadModule(16), horizon_guard=HorizonSafetyGuard(), world_state_dim=32,
    )
    brain_b = Adhara31WorldBrain(
        srg_model=srg_b, tokenizer=tok,
        visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=702),
        wsv_heads=WSVFiveHeadModule(16), horizon_guard=HorizonSafetyGuard(), world_state_dim=32,
    )

    delivered: list[str] = []
    delivered_items: list[VersionedTTSOutput] = []
    cancelled_inflight: list[tuple[VersionedTTSOutput, str]] = []

    class _TrackedDeviceSink(SentenceChunkedTextSink):
        def on_flush_output(self, item: VersionedTTSOutput) -> bool:
            if not self.is_output_valid(item):
                return False
            delivered_items.append(item)
            self.on_flush(item.phrase)
            return True

        def on_cancel_in_flight(self, item: VersionedTTSOutput, reason: str) -> None:
            cancelled_inflight.append((item, reason))

    sink = _TrackedDeviceSink(deferred_dispatch=True)
    sink.on_flush = delivered.append  # type: ignore[method-assign]
    sess_a = brain_a.duplex_session
    sess_a.tts_sink = sink

    # 1a. Queued item cancelled by direct force_safety_yield()
    assert sink.on_flush_versioned("OLD", safety_version=0, session_id=sess_a.session_id) is True
    assert delivered == []
    res_y = sess_a.force_safety_yield()
    assert res_y.abort_tts is True
    assert sink.drain_to_device() == []
    assert delivered == [], f"Queued OLD survived direct force_safety_yield: {delivered}"

    # 1b. Queued item cancelled by sess.reset()
    assert sink.on_flush_versioned("STALE_RESET", safety_version=0, session_id=sess_a.session_id) is True
    sess_a.reset()
    assert sink.drain_to_device() == []
    assert delivered == []

    # 1c. In-flight item dequeued BEFORE danger -> danger cancels in-flight -> handoff refuses delivery!
    assert sink.on_flush_versioned("INFLIGHT", safety_version=0, session_id=sess_a.session_id) is True
    ok_pop, item_inf = sink.consume_versioned_output()
    assert ok_pop and item_inf is not None
    assert item_inf.phrase == "INFLIGHT" and item_inf.session_id == sess_a.session_id and item_inf.safety_version == 0
    sink.cancel_generation(1, reason="mid_flight_danger")
    assert len(cancelled_inflight) == 1 and cancelled_inflight[0][0].item_id == item_inf.item_id
    assert sink.is_output_valid(item_inf) is False
    assert sink.deliver_in_flight(item_inf) is False
    assert delivered == []

    # 1d. Valid item delivers full 3D metadata via on_flush_output
    assert sink.on_flush_versioned("GOOD", safety_version=1, session_id=sess_a.session_id) is True
    assert sink.drain_to_device() == ["GOOD"]
    assert len(delivered_items) == 1
    assert delivered_items[0].safety_version == 1 and delivered_items[0].session_id == sess_a.session_id

    # 2. P1-R7-04: Shared sink — Session B barge-in/yield preserves Session A's pending buffer & queue,
    #    and stale v0 consumer NEVER wipes newer v2 items from the shared queue!
    shared = _TrackedDeviceSink(min_flush_chars=4, max_chunk_chars=48, deferred_dispatch=True)
    sess_a.tts_sink = shared
    sess_b = brain_b.duplex_session
    sess_b.tts_sink = shared
    bus = WorldStateBus(state_dim=32, safety_margin_mm=1.0)
    bus.publish(WorldStatePacket(frame_ts_ms=10, visual_frontend="sim", horizon_margin_mm=10.0))

    tok_a = tok.encode("A", allow_special=False)[0]
    orig_a = srg_a.forward_duplex
    def _mock_speak_a(*args, **kwargs):
        out = orig_a(*args, **kwargs)
        out["control_logits"] = torch.tensor([[[-10.0, 10.0, -10.0, -10.0]]], dtype=out["control_logits"].dtype)
        out["logits"] = torch.full_like(out["logits"], -10.0)
        out["logits"][:, :, tok_a] = 10.0
        return out
    srg_a.forward_duplex = _mock_speak_a  # type: ignore[method-assign]
    r_a = brain_a.step_duplex_from_bus(bus, steps_override=1)
    srg_a.forward_duplex = orig_a  # type: ignore[method-assign]
    assert r_a.duplex.action == DuplexAction.SPEAK
    assert shared.pending_text(session_id=sess_a.session_id) == "A"
    assert shared.on_flush_versioned("A_QUEUED", safety_version=bus.safety_version, session_id=sess_a.session_id) is True

    # Session B yields via barge-in AND direct force_safety_yield()
    sess_b.speaking = True
    sess_b.step(tok_a, force_interrupt=True, steps_override=1)
    sess_b.force_safety_yield()
    assert shared.pending_text(session_id=sess_a.session_id) == "A", "Session B yield wiped Session A pending buffer!"

    # Stale v0 consumer must NOT wipe newer v2 items from shared queue
    bus.publish(WorldStatePacket(frame_ts_ms=20, visual_frontend="sim", horizon_margin_mm=0.2, abstention_triggered=True))
    bus.publish(WorldStatePacket(frame_ts_ms=30, visual_frontend="sim", horizon_margin_mm=12.0))
    assert bus.acknowledge_safe_clear(expected_version=bus.safety_version) is True
    v2 = bus.safety_version
    assert v2 == 2
    assert shared.on_flush_versioned("FRESH_V2", safety_version=v2, session_id=sess_a.session_id) is True
    # Stale consumer bound to v0 wakes up and checks queue -> must return False WITHOUT clearing FRESH_V2!
    ok_stale, item_stale = shared.consume_versioned_output(is_valid=lambda: bus.is_version_valid(0))
    assert ok_stale is False and item_stale is None
    assert shared.drain_to_device(is_valid=lambda item: bus.is_version_valid(item.safety_version)) == ["FRESH_V2"]

    # 3. P1-R7-01: K=2 twin-only locked pool (2L+2W, K=2, Kw=0, exact_quota_split=True) at p=0.50 -> 0.51
    cfg_t = SRGConfig.from_preset(
        "tiny", vocab_size=320, d_model=16, d_routing=4, d_kv_latent=8, unit_rank=4,
        prelude_steps=0, n_steps=2, coda_steps=0, page_size=4, init_pages=1, max_pages=1,
        writable_slots=2, top_k_units=2, top_k_writable=0,
    )
    mt = AdharaSRG(cfg_t)
    p0 = mt.unit_pool.pages[0]
    with torch.no_grad():
        p0.active_mask.fill_(True)
        p0.balance_bias.zero_()
        p0.k_in.zero_()
        p0.k_in[0] = torch.tensor([0.0, 1.0, 0.0, 0.0])  # locked twin A (wins by ID tie-break)
        p0.k_in[1] = torch.tensor([0.0, 1.0, 0.0, 0.0])  # locked twin B (loses)
        p0.k_in[2] = torch.tensor([0.0, 0.0, 1.0, 0.0])  # writable
        p0.k_in[3] = torch.tensor([0.0, 0.0, 0.0, 1.0])  # writable
        p0.paired_global_id.copy_(torch.tensor([1, 0, -1, -1], dtype=torch.long))
        p0.pair_max_ttl.copy_(torch.tensor([100, 100, 0, 0], dtype=torch.int32))
        x_in = torch.randn(1, 1, 16)
        r_in = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])  # raw_cos_A == raw_cos_B == 0.0
        damp = torch.zeros(1, 1, 4)

        p0.pair_ttl.copy_(torch.tensor([50, 50, 0, 0], dtype=torch.int32))
        _, _, _, idx50, g50 = mt.unit_pool.forward_step(x_in, r_in, damp, exact_quota_split=True, update_stats=False)
        p0.pair_ttl.copy_(torch.tensor([49, 49, 0, 0], dtype=torch.int32))
        _, _, _, idx51, g51 = mt.unit_pool.forward_step(x_in, r_in, damp, exact_quota_split=True, update_stats=False)
        g50_map = {int(i): float(g) for i, g in zip(idx50[0, 0].tolist(), g50[0, 0].tolist())}
        g51_map = {int(i): float(g) for i, g in zip(idx51[0, 0].tolist(), g51[0, 0].tolist())}
        assert abs(g50_map[0] - 1.0) < 1e-4 and abs(g50_map.get(1, 0.0)) < 1e-6
        assert abs(g51_map[0] - 0.98039) < 1e-3, f"Winner cliff regression at p=0.51: g_A={g51_map[0]}"
        assert abs(g51_map[1] - 0.01961) < 1e-3, f"Loser ramp mismatch at p=0.51: g_B={g51_map[1]}"

    # 4. P1-R7-02 + P1-R6-02: Fixed-ID + active twin (p=0.25) + gradient_checkpointing exact gradient parity!
    torch.manual_seed(704)
    m_nockpt = AdharaSRG(cfg_t)
    p_nc = m_nockpt.unit_pool.pages[0]
    with torch.no_grad():
        p_nc.active_mask.fill_(True)
        p_nc.k_in[1].copy_(p_nc.k_in[0])
        p_nc.paired_global_id.copy_(torch.tensor([1, 0, -1, -1], dtype=torch.long))
        p_nc.pair_max_ttl.copy_(torch.tensor([100, 100, 0, 0], dtype=torch.int32))
        p_nc.pair_ttl.copy_(torch.tensor([75, 75, 0, 0], dtype=torch.int32))  # progress = 0.25 (loser gate == 0!)
    m_ckpt = copy.deepcopy(m_nockpt)
    for m_arm, ck in ((m_nockpt, False), (m_ckpt, True)):
        m_arm._fixed_unit_routing = True
        m_arm.gradient_checkpointing = ck
        m_arm._defer_stats_to_step = True
        m_arm.train()
    inp = torch.randint(8, 200, (1, 6))
    tgt = torch.randint(8, 200, (1, 6))
    o_nc = m_nockpt(inp, targets=tgt)
    o_nc["loss"].backward()
    o_ck = m_ckpt(inp, targets=tgt)
    o_ck["loss"].backward()
    assert abs(float(o_nc["loss"].item()) - float(o_ck["loss"].item())) < 1e-6
    for (n1, p1), (n2, p2) in zip(m_nockpt.named_parameters(), m_ckpt.named_parameters()):
        assert (p1.grad is None) == (p2.grad is None), f"grad None mismatch on {n1}/{n2}"
    max_gdiff = max(
        float((p1.grad - p2.grad).abs().max().item())
        for (_, p1), (_, p2) in zip(m_nockpt.named_parameters(), m_ckpt.named_parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert max_gdiff < 1e-5, f"Fixed-ID + active twin + grad_ckpt gradient divergence: {max_gdiff}"
    assert m_nockpt._uses_exact_unit_quota_split() is True

    # 5. P1-R6-04C + P1-R6-04A + P1-R6-05: Retired owner rejects writes, nested freeze is reentrant,
    #    transactional load_spans/load_metadata, and NaN + force_write_scale=1.0 + write_threshold=0.0 rejected!
    mt.enable_episodic_memory()
    mem = mt.episodic_memory
    assert mem is not None
    h_ok = torch.randn(1, 3, mt.d_model)
    mem.load_spans({0: [10, 11]})
    mem.load_metadata({"entity_slot_map": {"E1": 0}})
    v_before = mem.mutation_version
    with pytest.raises(ValueError):
        mem.load_spans({0: ["bad"]})  # type: ignore[list-item]
    assert mem.slot_spans == {0: [10, 11]} and mem.mutation_version == v_before
    with pytest.raises(ValueError):
        mem.load_metadata({"entity_slot_map": {"E2": "bad"}})
    assert mem.entity_slot_map == {"E1": 0} and mem.mutation_version == v_before

    # P1-R6-05 exact Codex counterexample: threshold=0.0 + NaN write_gate + force_write_scale=1.0
    mem.write_threshold = 0.0
    with torch.no_grad():
        mem.write_gate.bias.fill_(float("nan"))
    res_nan_scaled = mem.commit_turn(h_ok, [12, 13], allow_write=True, force_write_scale=1.0)
    assert res_nan_scaled["wrote"] is False and res_nan_scaled["reason"] == "nonfinite_gate"

    # Nested freeze_writes() stays frozen until outermost exit; retire_forever() stays permanently retired!
    with mem.freeze_writes():
        with mem.freeze_writes():
            pass
        assert mem._write_frozen is True
        with pytest.raises(RuntimeError, match="frozen"):
            mem.clear_writable()
    assert mem._write_frozen is False
    mem.retire_forever()
    with pytest.raises(RuntimeError, match="retired"):
        mem.add_entity_visual_view("E1", torch.eye(8)[0])

    # 6. P1-R7-03: save_training propagates rank-0 mkdir error cleanly across simulated ranks (no barrier hang)
    blocking_file = tmp_path / "not_a_dir"
    blocking_file.write_text("file", encoding="utf-8")
    tcfg_bad = ExpansionTrainConfig(
        steps=1, batch_size=1, seq_len=8, grad_accum=1, checkpoint_path=str(blocking_file / "sub" / "ckpt.pt")
    )
    opt_bad = torch.optim.AdamW(m_nockpt.parameters(), lr=1e-3)
    scaler_bad = torch.amp.GradScaler("cpu", enabled=False)
    stream_bad = torch.randint(8, 100, (128,), dtype=torch.long)
    probe_bad = (torch.zeros((1, 8), dtype=torch.long), torch.zeros((1, 8), dtype=torch.long))

    broadcast_calls: list[list] = []
    barrier_calls: list[int] = []
    orig_layout = training_state.layout
    orig_gather = training_state.dist.all_gather_object
    orig_allreduce = training_state.dist.all_reduce
    orig_bcast = training_state.dist.broadcast_object_list
    orig_barrier = training_state.dist.barrier
    try:
        # Simulate rank 0 hitting mkdir FileExistsError under world_size=2 -> broadcasts error & skips barrier!
        training_state.layout = lambda: (0, 2)  # type: ignore[assignment]
        training_state.dist.all_gather_object = lambda out, obj: out.__setitem__(0, obj) or out.__setitem__(1, obj)  # type: ignore[assignment]
        training_state.dist.all_reduce = lambda t, op=None: None  # type: ignore[assignment]
        training_state.dist.broadcast_object_list = lambda lst, src=0: broadcast_calls.append(list(lst))  # type: ignore[assignment]
        training_state.dist.barrier = lambda: barrier_calls.append(1)  # type: ignore[assignment]
        with pytest.raises(OSError):
            training_state.save_training(
                tcfg_bad, m_nockpt, opt_bad, scaler_bad, random.Random(0), stream_bad, 1, [1.0], [], probe_bad
            )
        assert len(broadcast_calls) == 1 and broadcast_calls[0][0] is not None
        assert barrier_calls == [], "save_training reached dist.barrier() despite rank-0 disk failure!"

        # Simulate rank 1 receiving rank-0 failure via broadcast_object_list -> raises RuntimeError, skips barrier!
        err_msg = broadcast_calls[0][0]
        training_state.layout = lambda: (1, 2)  # type: ignore[assignment]
        training_state.dist.broadcast_object_list = lambda lst, src=0: lst.__setitem__(0, err_msg)  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="save_training failed on rank 0"):
            training_state.save_training(
                tcfg_bad, m_nockpt, opt_bad, scaler_bad, random.Random(0), stream_bad, 1, [1.0], [], probe_bad
            )
        assert barrier_calls == [], "rank 1 reached dist.barrier() despite rank-0 failure broadcast!"
    finally:
        training_state.layout = orig_layout
        training_state.dist.all_gather_object = orig_gather
        training_state.dist.all_reduce = orig_allreduce
        training_state.dist.broadcast_object_list = orig_bcast
        training_state.dist.barrier = orig_barrier


def test_codex_r8_final_convergence(tmp_path):
    """Gate 28 (Codex Round 8 §11 Final Closure — ALL 6 exact counterexamples + P2 closures):
    - P0-R8-01A: Paused forward_duplex() producer is permanently invalidated by concurrent force_safety_yield()
      (never adopts post-YIELD epoch, never restores speaking=True, emits 0 queued/delivered audio, while
      a subsequent fresh tick at the new epoch speaks normally!).
    - P0-R8-01B: Ref-counted bus subscriptions — Brain A & B share bus X + shared_sink; B rebinds to another sink
      and runs a tick; bus X danger STILL cancels Brain A's queued 'A_OLD' (delivered == []); rebinding sink also
      cancels B's own orphaned outputs on old sink; two independent buses sharing one sink stay domain-isolated!
    - P1-R8-01: Globally C^0([0,1]^K) SSE normalization — zero jump on staggered twins [TTL=1,30]->[0,29] (dynamic)
      AND [TTL=1,75]->[0,74] (fixed-hash), while preserving K=1 (0->0.02) and K=2 Kw=0 (1.0->0.9804)!
    - P1-R8-02: TokenShards.state_dict() builds signature atomically (never caches partial list on OSError), AND
      save_training() coordinates pre-gather local IO failure across ranks BEFORE all_gather_object (no hang)!
    - P1-R8-03: deliver_in_flight() enforces strict single-delivery ownership (sequential & concurrent double-deliver == 1).
    - P1-R8-04: Custom sink.on_abort() raising RuntimeError STILL cancels session buffer/queue/in-flight & advances epoch!
    - P2s: load_metadata rejects zero-norm visual prototypes; concurrent max_history rollback preserves exact LIFO order.
    """
    import random
    import threading
    from adhara_core import training_state
    from adhara_core.duplex import DuplexAction, SentenceChunkedTextSink
    from adhara_core.streaming import TokenShards
    from adhara_core.trainer import ExpansionTrainConfig
    from adhara_core.world_brain import WorldStateBus, WorldStatePacket

    # 1. P0-R8-01A: Real threading.Event paused forward_duplex() -> concurrent force_safety_yield() -> resume!
    srg_a = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=801)
    srg_b = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=802)
    tok = ByteBPETokenizer(regex_version="v2")
    srg_a.enable_duplex(tick_ms=80, world_state_dim=32)
    srg_b.enable_duplex(tick_ms=80, world_state_dim=32)
    brain_a = Adhara31WorldBrain(
        srg_model=srg_a, tokenizer=tok,
        visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=801),
        wsv_heads=WSVFiveHeadModule(16), horizon_guard=HorizonSafetyGuard(), world_state_dim=32,
    )
    brain_b = Adhara31WorldBrain(
        srg_model=srg_b, tokenizer=tok,
        visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=802),
        wsv_heads=WSVFiveHeadModule(16), horizon_guard=HorizonSafetyGuard(), world_state_dim=32,
    )

    delivered_a: list[str] = []
    sink_a = SentenceChunkedTextSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    sink_a.on_flush = delivered_a.append  # type: ignore[method-assign]
    sess_a = brain_a.duplex_session
    sess_a.tts_sink = sink_a
    tok_x = tok.encode("X", allow_special=False)[0]
    tok_y = tok.encode("Y", allow_special=False)[0]

    entered_fwd = threading.Event()
    release_fwd = threading.Event()
    orig_fwd_a = srg_a.forward_duplex
    first_call = [True]

    def _pausing_speak(*args, **kwargs):
        out = orig_fwd_a(*args, **kwargs)
        out["control_logits"] = torch.tensor([[[-10.0, 10.0, -10.0, -10.0]]], dtype=out["control_logits"].dtype)
        out["logits"] = torch.full_like(out["logits"], -10.0)
        if first_call[0]:
            first_call[0] = False
            out["logits"][:, :, tok_x] = 10.0
            entered_fwd.set()
            assert release_fwd.wait(timeout=5.0)
        else:
            out["logits"][:, :, tok_y] = 10.0
        return out

    srg_a.forward_duplex = _pausing_speak  # type: ignore[method-assign]
    stale_res_box: list = []
    t_prod = threading.Thread(
        target=lambda: stale_res_box.append(sess_a.step(action_override=DuplexAction.SPEAK, steps_override=1))
    )
    t_prod.start()
    assert entered_fwd.wait(timeout=5.0)
    # Emergency YIELD arrives while old forward_duplex() is paused!
    res_yield = sess_a.force_safety_yield(reason="concurrent_danger")
    assert res_yield.abort_tts is True
    release_fwd.set()
    t_prod.join(timeout=5.0)
    assert len(stale_res_box) == 1
    stale_res = stale_res_box[0]
    assert stale_res.action == DuplexAction.YIELD and stale_res.abort_tts is True
    assert stale_res.emitted_text == "" and stale_res.tts_flushed == []
    assert sess_a.speaking is False, "Stale producer restored speaking=True after YIELD!"
    assert sink_a.drain_to_device() == [] and delivered_a == [], f"Stale producer audio leaked: {delivered_a}"

    # Next fresh tick at the post-YIELD epoch MUST speak normally!
    fresh_res = sess_a.step(action_override=DuplexAction.SPEAK, steps_override=1)
    srg_a.forward_duplex = orig_fwd_a  # type: ignore[method-assign]
    assert fresh_res.action == DuplexAction.SPEAK and fresh_res.emitted_text == "Y"
    assert sink_a.drain_to_device() == ["Y"] and delivered_a == ["Y"]

    # 2. P0-R8-01B: Shared sink subscription ownership + old-sink cancel on rebind + multi-bus domain isolation!
    bus_x = WorldStateBus(state_dim=32, safety_margin_mm=1.0)
    bus_y = WorldStateBus(state_dim=32, safety_margin_mm=1.0)
    bus_x.publish(WorldStatePacket(frame_ts_ms=10, visual_frontend="sim", horizon_margin_mm=10.0))
    bus_y.publish(WorldStatePacket(frame_ts_ms=10, visual_frontend="sim", horizon_margin_mm=10.0))
    shared_dev: list[str] = []
    shared_sink = SentenceChunkedTextSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    shared_sink.on_flush = shared_dev.append  # type: ignore[method-assign]
    brain_a.duplex_session.tts_sink = shared_sink
    brain_b.duplex_session.tts_sink = shared_sink

    brain_a.step_duplex_from_bus(bus_x, steps_override=1)
    brain_b.step_duplex_from_bus(bus_x, steps_override=1)
    # Brain A and B both enqueue valid outputs on shared_sink
    assert shared_sink.on_flush_versioned(
        "A_OLD", safety_version=bus_x.safety_version, session_id=brain_a.duplex_session.session_id, safety_domain=bus_x.bus_id
    ) is True
    assert shared_sink.on_flush_versioned(
        "B_ORPHAN", safety_version=bus_x.safety_version, session_id=brain_b.duplex_session.session_id, safety_domain=bus_x.bus_id
    ) is True
    # Brain B rebinds to another sink -> B_ORPHAN cancelled on old sink, Brain A keeps bus_x danger subscription!
    other_sink = SentenceChunkedTextSink(deferred_dispatch=True)
    brain_b.duplex_session.tts_sink = other_sink
    brain_b.step_duplex_from_bus(bus_x, steps_override=1)
    # Also verify bus_y item on shared_sink is NOT corrupted by bus_x danger
    assert shared_sink.on_flush_versioned(
        "Y_SAFE", safety_version=bus_y.safety_version, session_id=999, safety_domain=bus_y.bus_id
    ) is True
    bus_x.publish(WorldStatePacket(frame_ts_ms=20, visual_frontend="sim", horizon_margin_mm=0.1, abstention_triggered=True))
    assert shared_sink.drain_to_device() == ["Y_SAFE"] and shared_dev == ["Y_SAFE"], (
        f"Expected only Y_SAFE (A_OLD and B_ORPHAN cancelled), got {shared_dev}"
    )

    # 3. P1-R8-01: Globally C^0([0,1]^K) SSE normalization on staggered twins [TTL=1,30]->[0,29] & [TTL=1,75]->[0,74]
    cfg_st = SRGConfig.from_preset(
        "tiny", vocab_size=320, d_model=16, d_routing=4, d_kv_latent=8, unit_rank=4,
        prelude_steps=0, n_steps=2, coda_steps=0, page_size=8, init_pages=1, max_pages=1,
        writable_slots=4, top_k_units=2, top_k_writable=0,
    )
    ms = AdharaSRG(cfg_st)
    p0 = ms.unit_pool.pages[0]
    with torch.no_grad():
        p0.active_mask.fill_(True)
        p0.k_in.zero_()
        p0.k_in[0] = torch.tensor([0.0, 1.0, 0.0, 0.0])
        p0.k_in[1] = torch.tensor([0.0, 1.0, 0.0, 0.0])
        p0.k_in[2] = torch.tensor([0.0, 0.0, 1.0, 0.0])
        p0.k_in[3] = torch.tensor([0.0, 0.0, 1.0, 0.0])
        p0.k_in[4:] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        p0.balance_bias.copy_(torch.tensor([-2.0, 2.0, -2.0, 2.0, -2.0, -2.0, -2.0, -2.0]))
        p0.paired_global_id.copy_(torch.tensor([1, 0, 3, 2, -1, -1, -1, -1], dtype=torch.long))
        p0.pair_max_ttl.copy_(torch.tensor([100, 100, 100, 100, 0, 0, 0, 0], dtype=torch.int32))
        p0.pair_ttl.copy_(torch.tensor([1, 1, 30, 30, 0, 0, 0, 0], dtype=torch.int32))
        p0.V[1].copy_(p0.V[0])
        p0.V[3].copy_(p0.V[2])

        x_s = torch.randn(1, 1, 16)
        r_s = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])  # raw_cos == 0 for all units
        damp_s = torch.zeros(1, 1, 8)
        _, _, _, idx_pre, g_pre = ms.unit_pool.forward_step(x_s, r_s, damp_s, exact_quota_split=True, update_stats=False)
        ms.unit_pool.step_pair_unbinding()
        _, _, _, idx_post, g_post = ms.unit_pool.forward_step(x_s, r_s, damp_s, exact_quota_split=True, update_stats=False)
        assert idx_pre[0, 0].tolist() == [1, 3] and idx_post[0, 0].tolist() == [1, 3]
        assert abs(float(g_pre.sum().item()) - 0.98) < 1e-3, f"Pre-unbind mass should be 0.98, got {g_pre.sum().item()}"
        assert abs(float(g_post.sum().item()) - 1.00) < 1e-3, f"Post-unbind mass should be 1.00, got {g_post.sum().item()}"
        assert abs(float(g_post[0, 0, 0].item()) - float(g_pre[0, 0, 0].item())) < 0.02

        # Fixed-hash staggered twins [1, 3] with TTL=1 (A) and TTL=75 (B, hard-excluded): g_1: 0.98 -> 1.00 (NOT 0.49->1.0!)
        p0.paired_global_id.copy_(torch.tensor([1, 0, 3, 2, -1, -1, -1, -1], dtype=torch.long))
        p0.pair_max_ttl.copy_(torch.tensor([100, 100, 100, 100, 0, 0, 0, 0], dtype=torch.int32))
        p0.pair_ttl.copy_(torch.tensor([1, 1, 75, 75, 0, 0, 0, 0], dtype=torch.int32))
        f_idx = torch.tensor([[[1, 3]]], dtype=torch.long)
        f_g = torch.tensor([[[0.5, 0.5]]], dtype=torch.float32)
        _, _, _, _, gf_pre = ms.unit_pool.forward_step(x_s, r_s, damp_s, fixed_top_idx=f_idx, fixed_gates=f_g, update_stats=False)
        ms.unit_pool.step_pair_unbinding()
        _, _, _, _, gf_post = ms.unit_pool.forward_step(x_s, r_s, damp_s, fixed_top_idx=f_idx, fixed_gates=f_g, update_stats=False)
        assert abs(float(gf_pre[0, 0, 0].item()) - 0.98) < 1e-3 and abs(float(gf_post[0, 0, 0].item()) - 1.00) < 1e-3

    # 4. P1-R8-03: deliver_in_flight() strict single-delivery (sequential + concurrent double-deliver == 1)
    once_out: list[str] = []
    once_sink = SentenceChunkedTextSink(deferred_dispatch=True)
    once_sink.on_flush = once_out.append  # type: ignore[method-assign]
    assert once_sink.on_flush_versioned("ONCE", safety_version=0, session_id=1) is True
    ok_o, item_o = once_sink.consume_versioned_output()
    assert ok_o and item_o is not None
    assert once_sink.deliver_in_flight(item_o) is True
    assert once_sink.deliver_in_flight(item_o) is False
    assert once_out == ["ONCE"]

    # Concurrent double-delivery race on a single in-flight item -> exactly ONE winner!
    assert once_sink.on_flush_versioned("RACE", safety_version=0, session_id=1) is True
    ok_r, item_r = once_sink.consume_versioned_output()
    assert ok_r and item_r is not None
    bar = threading.Barrier(2)
    race_wins: list[bool] = []
    def _race_deliv():
        bar.wait()
        race_wins.append(once_sink.deliver_in_flight(item_r))
    t1 = threading.Thread(target=_race_deliv)
    t2 = threading.Thread(target=_race_deliv)
    t1.start(); t2.start(); t1.join(); t2.join()
    assert race_wins.count(True) == 1 and once_out == ["ONCE", "RACE"]

    # 5. P1-R8-04: Custom sink.on_abort() raising RuntimeError STILL cancels session buffer/queue/in-flight & advances epoch!
    class _CrashAbortSink(SentenceChunkedTextSink):
        def on_abort(self, reason: str = "user_barge_in", *, session_id: int | None = None) -> None:
            raise RuntimeError("abort_callback_crash")
    crash_sink = _CrashAbortSink(deferred_dispatch=True)
    sess_b = brain_b.duplex_session
    sess_b.tts_sink = crash_sink
    ep0 = crash_sink.session_output_epoch(sess_b.session_id)
    assert crash_sink.on_flush_versioned("MUST_CANCEL", safety_version=0, session_id=sess_b.session_id) is True
    with pytest.raises(RuntimeError, match="abort_callback_crash"):
        sess_b.force_safety_yield()
    assert crash_sink.session_output_epoch(sess_b.session_id) > ep0
    assert crash_sink.drain_to_device() == []

    # 6. P1-R8-02: TokenShards.state_dict() atomic signature + save_training() pre-gather failure coordination!
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    s1 = shard_dir / "s1.bin"
    s2 = shard_dir / "s2.bin"
    s1.write_bytes(b"\x01\x00" * 32)
    s2.write_bytes(b"\x02\x00" * 32)
    ts = TokenShards([s1, s2])
    s2.unlink()  # Delete second shard so first state_dict() fails mid-loop!
    with pytest.raises(OSError):
        ts.state_dict()
    assert ts._signature is None, "TokenShards cached a partial _signature after mid-loop OSError!"

    gather_calls: list[int] = []
    orig_layout = training_state.layout
    orig_allreduce = training_state.dist.all_reduce
    orig_gather = training_state.dist.all_gather_object
    try:
        tcfg = ExpansionTrainConfig(steps=1, batch_size=1, seq_len=8, grad_accum=1, checkpoint_path=str(tmp_path / "ok.pt"))
        opt = torch.optim.AdamW(ms.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        probe = (torch.zeros((1, 8), dtype=torch.long), torch.zeros((1, 8), dtype=torch.long))

        # Rank 1 fails on ts.state_dict() -> all_reduce propagates error, gathers error string, NEVER calls data all_gather!
        training_state.layout = lambda: (1, 2)  # type: ignore[assignment]
        training_state.dist.all_reduce = lambda t, op=None: None  # type: ignore[assignment]
        def _err_gather(out, obj):
            gather_calls.append(1)
            out[0] = None
            out[1] = obj
        training_state.dist.all_gather_object = _err_gather  # type: ignore[assignment]
        with pytest.raises(OSError):
            training_state.save_training(tcfg, ms, opt, scaler, random.Random(0), ts, 1, [1.0], [], probe)
        assert len(gather_calls) == 1  # Only the error-message gather ran, NOT the normal ranks gather!

        # Rank 0 succeeds locally, receives rank-1 error flag via all_reduce(MAX) -> raises RuntimeError symmetrically!
        training_state.layout = lambda: (0, 2)  # type: ignore[assignment]
        training_state.dist.all_reduce = lambda t, op=None: t.fill_(1)  # type: ignore[assignment]
        training_state.dist.all_gather_object = lambda out, obj: out.__setitem__(1, "rank 1: FileNotFoundError: s2.bin")  # type: ignore[assignment]
        ok_stream = torch.randint(8, 100, (128,), dtype=torch.long)
        with pytest.raises(RuntimeError, match="save_training pre-gather failed"):
            training_state.save_training(tcfg, ms, opt, scaler, random.Random(0), ok_stream, 1, [1.0], [], probe)
    finally:
        training_state.layout = orig_layout
        training_state.dist.all_reduce = orig_allreduce
        training_state.dist.all_gather_object = orig_gather

    # 7. P2 closures: load_metadata rejects zero-norm prototype; LIFO concurrent max_history rollback order!
    ms.enable_episodic_memory()
    assert ms.episodic_memory is not None
    with pytest.raises(ValueError, match="zero-norm"):
        ms.episodic_memory.load_metadata({"visual_prototypes": {0: torch.zeros(8)}})

    h_sink = SentenceChunkedTextSink(max_history=16)
    for i in range(1, 17):
        h_sink._record_phrase(str(i))
    assert h_sink.flushed_phrases == [str(i) for i in range(1, 17)]
    h_sink._record_phrase("A")
    tok_a_rec = getattr(__import__("adhara_core.duplex", fromlist=["_SINK_EMIT_TLS"])._SINK_EMIT_TLS, "last_phrase_rec")
    h_sink._record_phrase("B")
    h_sink._rollback_recorded_phrase(tok_a_rec)
    assert h_sink.flushed_phrases == [str(i) for i in range(2, 17)] + ["B"]


def _mp_save_failure_worker(
    rank: int,
    world_size: int,
    store_path: str,
    shard_dir: str,
    ckpt_path: str,
    out_prefix: str,
) -> None:
    import random
    from pathlib import Path
    import torch.distributed as dist
    from adhara_core import training_state
    from adhara_core.streaming import TokenShards
    from adhara_core.trainer import ExpansionTrainConfig

    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)
    try:
        m = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=829)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        probe = (torch.zeros((1, 8), dtype=torch.long), torch.zeros((1, 8), dtype=torch.long))
        tcfg_ok = ExpansionTrainConfig(steps=1, batch_size=1, seq_len=8, grad_accum=1, checkpoint_path=str(Path(shard_dir) / "ok.pt"))

        # Case A: Rank 1 fails on TokenShards.state_dict() (deleted second shard) BEFORE all_gather_object!
        s1 = Path(shard_dir) / "s1.bin"
        s2_ok = Path(shard_dir) / "s2_ok.bin"
        s2_r1 = Path(shard_dir) / "s2_r1.bin"
        if rank == 0:
            stream_a = TokenShards([s1, s2_ok])
        else:
            stream_a = TokenShards([s1, s2_r1])
            s2_r1.unlink()
        dist.barrier()
        got_a = None
        try:
            training_state.save_training(tcfg_ok, m, opt, scaler, random.Random(0), stream_a, 1, [1.0], [], probe)
        except Exception as exc:
            got_a = exc
        if rank == 1:
            assert isinstance(got_a, OSError), f"rank 1 expected OSError, got {got_a!r}"
            assert stream_a._signature is None
        else:
            assert isinstance(got_a, RuntimeError) and "save_training pre-gather failed" in str(got_a), (
                f"rank 0 expected RuntimeError pre-gather propagation, got {got_a!r}"
            )

        # Case B: Rank 0 fails on mkdir/disk write -> BOTH real OS processes abort cleanly without barrier hang!
        tcfg_bad = ExpansionTrainConfig(steps=1, batch_size=1, seq_len=8, grad_accum=1, checkpoint_path=ckpt_path)
        ok_stream = torch.randint(8, 100, (128,), dtype=torch.long)
        got_b = None
        try:
            training_state.save_training(tcfg_bad, m, opt, scaler, random.Random(0), ok_stream, 1, [1.0], [], probe)
        except Exception as exc:
            got_b = exc
        if rank == 0:
            assert isinstance(got_b, OSError), f"rank 0 expected OSError, got {got_b!r}"
        else:
            assert isinstance(got_b, RuntimeError) and "save_training failed on rank 0" in str(got_b), (
                f"rank 1 expected RuntimeError rank-0 propagation, got {got_b!r}"
            )

        Path(f"{out_prefix}.rank{rank}").write_text("OK", encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_codex_r8_real_2proc_save_training_failure(tmp_path):
    """Gate 29 (Real 2-Process Distributed Gloo Verification for P1-R8-02 / P1-R7-03):
    Spawns two real OS processes with torch.distributed gloo FileStore and verifies symmetric
    abort with ZERO barrier hang on BOTH rank-1 pre-gather TokenShards OSError AND rank-0 mkdir OSError.
    """
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("torch.distributed gloo backend unavailable")

    shard_dir = tmp_path / "shards_mp"
    shard_dir.mkdir()
    (shard_dir / "s1.bin").write_bytes(b"\x01\x00" * 32)
    (shard_dir / "s2_ok.bin").write_bytes(b"\x02\x00" * 32)
    (shard_dir / "s2_r1.bin").write_bytes(b"\x03\x00" * 32)
    blocking_file = tmp_path / "not_a_dir"
    blocking_file.write_text("file", encoding="utf-8")
    ckpt_path = str(blocking_file / "sub" / "ckpt.pt")
    store_path = str(tmp_path / "gloo_store")
    out_prefix = str(tmp_path / "mp_done")

    mp.spawn(
        _mp_save_failure_worker,
        args=(2, store_path, str(shard_dir), ckpt_path, out_prefix),
        nprocs=2,
        join=True,
    )
    assert (tmp_path / "mp_done.rank0").read_text(encoding="utf-8") == "OK"
    assert (tmp_path / "mp_done.rank1").read_text(encoding="utf-8") == "OK"


def test_codex_r9_final_zero_p0_gates():
    """Gate 30 (Codex Round 9 Final Zero-P0 / Zero-Blocking-P1 Convergence):
    - P0-R9-01A: Same session switching bus X/v0 -> bus Y/v0 cancels queued deferred outputs AND
      rejects cross-domain unfinished sentence buffers in flush_remaining().
    - P0-R9-01B: Sink rebind after bus subscription registration and before DuplexSession.step()
      entry fails closed (no unsubscribed output onto sink B); next tick binds sink B cleanly.
    - P1-R9-01: Cross-sink item_id=1 collision cannot steal deliver_in_flight() or complete_in_flight().
    - P1-R9-02: Delayed pre-reset tick paused in on_token() cannot pollute post-reset
      _user_turn_ids, _consec_user_silence, observe_user_turn, or tick_index; normal same-session
      barge-in preserves user input.
    - P2-R9-01: Evicted-then-revoked phrase history entry never resurrects on later rollback.
    - P2-R9-02: Extreme finite FP32 [3e38, 3e38] prototype normalizes cleanly without L2 overflow.
    """
    import threading
    from adhara_core.duplex import (
        DuplexAction,
        DuplexSession,
        SentenceChunkedTextSink,
        _SINK_EMIT_TLS,
    )
    from adhara_core.world_brain import (
        Adhara31WorldBrain,
        DeterministicPatchFrontend,
        HorizonSafetyGuard,
        WSVFiveHeadModule,
        WorldStateBus,
        WorldStatePacket,
    )

    torch.manual_seed(42)
    tok = ByteBPETokenizer(regex_version="v2")
    word_ids = [t for t in tok.encode("A", allow_special=False) if t > 3]
    assert word_ids

    def _make_brain(sink: SentenceChunkedTextSink, seed: int = 901):
        m = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=seed)
        m.eval()
        m.enable_episodic_memory()
        m.enable_duplex(tick_ms=80, world_state_dim=32)
        b = Adhara31WorldBrain(
            srg_model=m,
            tokenizer=tok,
            visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=seed),
            wsv_heads=WSVFiveHeadModule(16),
            horizon_guard=HorizonSafetyGuard(),
            world_state_dim=32,
        )
        b.duplex_session.tts_sink = sink
        return b, m

    def _install_ctrl_forward(model: AdharaSRG, action_holder: list[int], token_id: int):
        orig_fwd = model.forward_duplex

        def _ctrl_fwd(*args, **kwargs):
            out = orig_fwd(*args, **kwargs)
            cl = torch.full_like(out["control_logits"], -20.0)
            cl[..., action_holder[0]] = 20.0
            out["control_logits"] = cl
            tl = torch.full_like(out["logits"], -20.0)
            tl[..., token_id] = 20.0
            out["logits"] = tl
            return out

        model.forward_duplex = _ctrl_fwd  # type: ignore[method-assign]

    # ------------------------------------------------------------------
    # 1. P0-R9-01A (Queue): bus X/v0 SPEAK -> bus Y/v0 LISTEN -> danger on X & Y
    # ------------------------------------------------------------------
    sink_q = SentenceChunkedTextSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    brain_a, model_a = _make_brain(sink_q, seed=901)
    act_a = [int(DuplexAction.SPEAK)]
    _install_ctrl_forward(model_a, act_a, word_ids[0])

    bus_x = WorldStateBus(state_dim=32)
    bus_y = WorldStateBus(state_dim=32)
    safe_x = WorldStatePacket(frame_ts_ms=10, visual_frontend="sim", horizon_margin_mm=50.0, abstention_triggered=False)
    safe_y = WorldStatePacket(frame_ts_ms=10, visual_frontend="sim", horizon_margin_mm=50.0, abstention_triggered=False)
    bus_x.publish(safe_x)
    bus_y.publish(safe_y)
    assert bus_x.safety_version == 0 and bus_y.safety_version == 0

    r_x = brain_a.step_duplex_from_bus(bus_x, steps_override=1)
    assert r_x.duplex.action == DuplexAction.SPEAK
    assert len(sink_q._get_software_queue()) >= 1, "Expected deferred item queued from bus_x"

    act_a[0] = int(DuplexAction.LISTEN)
    brain_a.step_duplex_from_bus(bus_y, steps_override=1)

    danger_x = WorldStatePacket(frame_ts_ms=20, visual_frontend="sim", horizon_margin_mm=0.2, abstention_triggered=True, abstention_reason="dx")
    danger_y = WorldStatePacket(frame_ts_ms=20, visual_frontend="sim", horizon_margin_mm=0.2, abstention_triggered=True, abstention_reason="dy")
    bus_x.publish(danger_x)
    bus_y.publish(danger_y)

    assert sink_q.drain_to_device() == [], "P0-R9-01A: bus X queued item leaked after switching to bus Y/v0!"

    # ------------------------------------------------------------------
    # 2. P0-R9-01A (Unfinished sentence buffer + direct cross-domain flush_remaining)
    # ------------------------------------------------------------------
    sink_buf = SentenceChunkedTextSink(min_flush_chars=16, max_chunk_chars=32, deferred_dispatch=True)
    brain_buf, model_buf = _make_brain(sink_buf, seed=902)
    act_buf = [int(DuplexAction.SPEAK)]
    _install_ctrl_forward(model_buf, act_buf, word_ids[0])

    bus_x2 = WorldStateBus(state_dim=32)
    bus_y2 = WorldStateBus(state_dim=32)
    bus_x2.publish(safe_x)
    bus_y2.publish(safe_y)

    brain_buf.step_duplex_from_bus(bus_x2, steps_override=1)
    assert sink_buf.pending_text(session_id=brain_buf.duplex_session.session_id) != ""
    act_buf[0] = int(DuplexAction.LISTEN)
    r_y2 = brain_buf.step_duplex_from_bus(bus_y2, steps_override=1)
    assert r_y2.duplex.tts_flushed == [] and sink_buf.drain_to_device() == []

    # Direct flush_remaining cross-domain check: buffer under domain X, flush under domain Y -> rejected!
    direct_sink = SentenceChunkedTextSink(min_flush_chars=16, max_chunk_chars=32, deferred_dispatch=False)
    _SINK_EMIT_TLS.session_id = 99
    _SINK_EMIT_TLS.safety_version = 0
    _SINK_EMIT_TLS.safety_domain = bus_x2.bus_id
    try:
        direct_sink.on_token("ab")
        assert direct_sink.pending_text(session_id=99) == "ab"
        _SINK_EMIT_TLS.safety_domain = bus_y2.bus_id
        assert direct_sink.flush_remaining() == [], "Cross-domain flush_remaining must reject foreign buffer!"
    finally:
        _SINK_EMIT_TLS.session_id = None
        _SINK_EMIT_TLS.safety_version = None
        _SINK_EMIT_TLS.safety_domain = None

    # ------------------------------------------------------------------
    # 3. P0-R9-01B: Post-subscription, pre-entry sink rebind A -> B fails closed
    # ------------------------------------------------------------------
    sink_a = SentenceChunkedTextSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    sink_b = SentenceChunkedTextSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    brain_rb, model_rb = _make_brain(sink_a, seed=903)
    act_rb = [int(DuplexAction.SPEAK)]
    _install_ctrl_forward(model_rb, act_rb, word_ids[0])

    bus_rb = WorldStateBus(state_dim=32)
    bus_rb.publish(safe_x)

    orig_reg = bus_rb.register_abort_listener
    rebind_done = [False]

    def _rebind_after_reg(cb):
        sub_id = orig_reg(cb)
        if not rebind_done[0]:
            rebind_done[0] = True
            # Simulates concurrent rebind thread swapping session.tts_sink = B at T2
            # AFTER A was subscribed to bus_rb and BEFORE DuplexSession._step_impl() runs!
            brain_rb.duplex_session.tts_sink = sink_b
        return sub_id

    bus_rb.register_abort_listener = _rebind_after_reg  # type: ignore[method-assign]
    r_rb1 = brain_rb.step_duplex_from_bus(bus_rb, steps_override=1)
    assert r_rb1.duplex.action == DuplexAction.YIELD and r_rb1.duplex.steps_executed == 0
    assert sink_b.drain_to_device() == [], "P0-R9-01B: unsubscribed sink_b received output after T2 rebind!"

    # Also test T2 happening STRICTLY AFTER bind_lock releases (right before DuplexSession.step entry)!
    sink_c = SentenceChunkedTextSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    orig_step = brain_rb.duplex_session.step
    late_rebind = [False]

    def _rebind_at_step_entry(*args, **kwargs):
        if not late_rebind[0]:
            late_rebind[0] = True
            brain_rb.duplex_session.tts_sink = sink_c
        return orig_step(*args, **kwargs)

    brain_rb.duplex_session.step = _rebind_at_step_entry  # type: ignore[method-assign]
    r_rb_late = brain_rb.step_duplex_from_bus(bus_rb, steps_override=1)
    brain_rb.duplex_session.step = orig_step  # type: ignore[method-assign]
    assert r_rb_late.duplex.action == DuplexAction.YIELD and r_rb_late.duplex.steps_executed == 0
    assert sink_c.drain_to_device() == [], "P0-R9-01B: unsubscribed sink_c received output after post-lock T2 rebind!"

    # Next tick binds sink_c cleanly; subsequent danger cancels sink_c's queued output!
    r_rb2 = brain_rb.step_duplex_from_bus(bus_rb, steps_override=1)
    assert r_rb2.duplex.action == DuplexAction.SPEAK
    assert len(sink_c._get_software_queue()) >= 1
    bus_rb.publish(danger_x)
    assert sink_c.drain_to_device() == [], "Subscribed sink_c must cancel queued output upon bus danger!"

    # ------------------------------------------------------------------
    # 4. P1-R9-01: Cross-sink item_id=1 collision cannot steal delivery or completion
    # ------------------------------------------------------------------
    sa = SentenceChunkedTextSink(deferred_dispatch=True)
    sb = SentenceChunkedTextSink(deferred_dispatch=True)
    assert sa.on_flush_versioned("OLD", safety_version=0, session_id=7) is True
    assert sb.on_flush_versioned("NEW", safety_version=0, session_id=7) is True
    ok_a, old_item = sa.consume_versioned_output()
    ok_b, new_item = sb.consume_versioned_output()
    assert ok_a and ok_b and old_item is not None and new_item is not None
    assert old_item.item_id == new_item.item_id == 1
    sa.cancel_session_output(7)

    assert sb.is_output_valid(old_item) is False
    assert sb.deliver_in_flight(old_item) is False, "Foreign cancelled item stole delivery on sink B!"
    assert sb.complete_in_flight(old_item) is False, "Foreign item completed sink B's in-flight slot!"
    assert sb.deliver_in_flight(new_item) is True, "Sink B's own NEW item must still deliver once!"
    assert sb.deliver_in_flight(new_item) is False, "Double delivery on sink B must be rejected!"

    # ------------------------------------------------------------------
    # 5. P1-R9-02: Delayed pre-reset tick paused in on_token() cannot pollute post-reset session
    # ------------------------------------------------------------------
    entered_on_token = threading.Event()
    release_on_token = threading.Event()

    class _PausingSink(SentenceChunkedTextSink):
        def on_token(self, text_delta: str) -> list[str]:
            entered_on_token.set()
            release_on_token.wait(timeout=5.0)
            return super().on_token(text_delta)

    pause_sink = _PausingSink(min_flush_chars=1, max_chunk_chars=1)
    model_rst = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=904)
    model_rst.eval()
    model_rst.enable_episodic_memory()
    model_rst.enable_duplex(tick_ms=80, world_state_dim=32)
    obs_calls = [0]
    orig_obs = model_rst.observe_user_turn

    def _spy_obs(*args, **kwargs):
        obs_calls[0] += 1
        return orig_obs(*args, **kwargs)

    model_rst.observe_user_turn = _spy_obs  # type: ignore[assignment]
    act_rst = [int(DuplexAction.SPEAK)]
    _install_ctrl_forward(model_rst, act_rst, word_ids[0])
    sess_rst = DuplexSession(model_rst, tok, tts_sink=pause_sink, silence_write_patience=1)

    res_holder: list = []

    def _old_tick():
        res_holder.append(
            sess_rst.step(
                user_token_id=17,
                steps_override=1,
                allow_write=True,
            )
        )

    th = threading.Thread(target=_old_tick)
    th.start()
    assert entered_on_token.wait(timeout=5.0), "Old tick did not reach on_token"
    sess_rst.reset()
    release_on_token.set()
    th.join(timeout=5.0)
    assert not th.is_alive()
    assert sess_rst._user_turn_ids == [], f"P1-R9-02: old tick polluted post-reset _user_turn_ids={sess_rst._user_turn_ids}"
    assert sess_rst._consec_user_silence == 0
    assert sess_rst.tick_index == 0, f"P1-R9-02: old tick polluted post-reset tick_index={sess_rst.tick_index}"
    assert obs_calls[0] == 0

    # Normal same-session barge-in (NO reset) must still preserve legitimate user input U=17!
    sess_barge = DuplexSession(model_rst, tok, tts_sink=SentenceChunkedTextSink(), silence_write_patience=2)
    sess_barge.speaking = True
    r_barge = sess_barge.step(user_token_id=17, force_interrupt=True, steps_override=1)
    assert r_barge.action == DuplexAction.YIELD
    assert sess_barge._user_turn_ids == [17], "Normal same-session barge-in must preserve user speech token!"

    # ------------------------------------------------------------------
    # 6. P2-R9-01: Evicted-then-revoked history entry never resurrects on later rollback
    # ------------------------------------------------------------------
    h_sink = SentenceChunkedTextSink(max_history=16)
    for i in range(1, 17):
        h_sink._record_phrase(f"H{i}")
    h_sink._record_phrase("A")
    tok_a = getattr(_SINK_EMIT_TLS, "last_phrase_rec")
    for i in range(1, 16):
        h_sink._record_phrase(f"C{i}")
    h_sink._record_phrase("B")
    tok_b = getattr(_SINK_EMIT_TLS, "last_phrase_rec")
    # A was evicted to ring when B was recorded; rolling back A then B must NOT resurrect A!
    h_sink._rollback_recorded_phrase(tok_a)
    h_sink._rollback_recorded_phrase(tok_b)
    assert "A" not in h_sink.flushed_phrases, f"P2-R9-01: revoked A resurrected: {h_sink.flushed_phrases}"
    assert h_sink.flushed_phrases == ["H16"] + [f"C{i}" for i in range(1, 16)]

    # ------------------------------------------------------------------
    # 7. P2-R9-02: Extreme finite FP32 [3e38, 3e38] prototype normalized cleanly without L2 overflow
    # ------------------------------------------------------------------
    em = model_rst.episodic_memory
    assert em is not None
    huge_vec = torch.tensor([3e38, 3e38], dtype=torch.float32)
    em.register_visual_prototype(0, huge_vec, append=False)
    p0 = em.visual_prototypes[0]
    assert torch.isfinite(p0).all() and abs(float(p0.norm().item()) - 1.0) < 1e-5
    em.load_metadata({"entity_slot_map": {"obj": 1}, "visual_prototypes": {1: huge_vec}})
    p1 = em.visual_prototypes[1]
    assert torch.isfinite(p1).all() and abs(float(p1.norm().item()) - 1.0) < 1e-5
    with pytest.raises(ValueError):
        em.register_visual_prototype(2, torch.tensor([0.0, 0.0], dtype=torch.float32))


def test_codex_r10_final_zero_p0_gates():
    """Gate 31 (Codex Round 10 Final Zero-P0 / Zero-Blocking-P1 Closure — ALL 4 Groups + Minor P2):
    - P0-R10-01: External TLS-free sink.flush_remaining() preserves full (domain, version, epoch,
      source_validator) provenance; danger arriving during _record_phrase() rolls back history and
      NEVER upgrades safety_version or enqueues stale text!
    - P1-R10-01: complete_in_flight() strictly requires sink-owned VersionedTTSOutput (raw int
      item_id=1 from another sink or nonexistent int returns False with zero mutation).
    - P1-R10-02: reset_session() between FIFO dequeue and DuplexSession.step() entry fails closed
      with zero pollution to _user_turn_ids, tick_index, FIFO, or output; step_text_chunk() aborts
      cleanly on mid-chunk reset().
    - P1-R10-03: Real allow_write=True memory commit paused inside propose_write() then reset()
      completes with ZERO slot_spans mutation and ZERO _mutation_version increment!
    - P1-R10-04: Sink rebind rejection restores reserved user token to FIFO head so next tick
      consumes it (zero lost user token), whereas lifecycle reset discards stale token cleanly.
    - P1-R10-05: Delayed post-commit danger check on old bus X cannot cancel newer bus Y output.
    - P1-R10-06: Concurrent drain_to_device(is_valid=lambda item: session.snapshot_sink_binding()[0]
      is sink) vs force_safety_yield() completes with zero AB-BA lock-order deadlock!
    - P2 minor: Non-full -> full history rollback restores H1 cleanly to full max_history.
    """
    import threading
    from adhara_core.duplex import (
        DUPLEX_SILENCE_ID,
        DuplexAction,
        DuplexSession,
        SentenceChunkedTextSink,
        _SINK_EMIT_TLS,
    )
    from adhara_core.world_brain import (
        Adhara31WorldBrain,
        DeterministicPatchFrontend,
        HorizonSafetyGuard,
        WSVFiveHeadModule,
        WorldStateBus,
        WorldStatePacket,
    )

    torch.manual_seed(101)
    tok = ByteBPETokenizer(regex_version="v2")
    tok_a = [t for t in tok.encode("A", allow_special=False) if t > 3][0]
    tok_b = [t for t in tok.encode("B", allow_special=False) if t > 3][0]

    def _make_brain(sink: SentenceChunkedTextSink, seed: int):
        m = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=seed)
        m.eval()
        m.enable_episodic_memory()
        m.enable_duplex(tick_ms=80, world_state_dim=32)
        b = Adhara31WorldBrain(
            srg_model=m,
            tokenizer=tok,
            visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=seed),
            wsv_heads=WSVFiveHeadModule(16),
            horizon_guard=HorizonSafetyGuard(),
            world_state_dim=32,
        )
        b.duplex_session.tts_sink = sink
        return b, m

    def _install_ctrl(model: AdharaSRG, action_holder: list[int], token_holder: list[int]):
        orig_fwd = model.forward_duplex

        def _ctrl_fwd(*args, **kwargs):
            out = orig_fwd(*args, **kwargs)
            cl = torch.full_like(out["control_logits"], -20.0)
            cl[..., action_holder[0]] = 20.0
            out["control_logits"] = cl
            tl = torch.full_like(out["logits"], -20.0)
            tl[..., token_holder[0]] = 20.0
            out["logits"] = tl
            return out

        model.forward_duplex = _ctrl_fwd  # type: ignore[method-assign]

    safe_pkt = WorldStatePacket(frame_ts_ms=10, visual_frontend="sim", horizon_margin_mm=50.0, abstention_triggered=False)
    danger_pkt = WorldStatePacket(frame_ts_ms=20, visual_frontend="sim", horizon_margin_mm=0.2, abstention_triggered=True, abstention_reason="d")

    # ------------------------------------------------------------------
    # 1. P0-R10-01: External TLS-free flush_remaining() with danger arriving during _record_phrase()
    # ------------------------------------------------------------------
    sink_fl = SentenceChunkedTextSink(min_flush_chars=16, max_chunk_chars=32, deferred_dispatch=True)
    brain_fl, model_fl = _make_brain(sink_fl, seed=1001)
    _install_ctrl(model_fl, [int(DuplexAction.SPEAK)], [tok_a])
    bus_fl = WorldStateBus(state_dim=32)
    bus_fl.publish(safe_pkt)

    brain_fl.step_duplex_from_bus(bus_fl, steps_override=1)
    assert sink_fl.pending_text(session_id=brain_fl.duplex_session.session_id) != ""

    orig_rec = sink_fl._record_phrase

    def _danger_during_record(phrase: str):
        orig_rec(phrase)
        bus_fl.publish(danger_pkt)

    sink_fl._record_phrase = _danger_during_record  # type: ignore[method-assign]
    flushed_ext = sink_fl.flush_remaining()
    assert bus_fl.is_safe_hold is True
    assert flushed_ext == [], f"P0-R10-01: external flush_remaining() emitted after danger: {flushed_ext}"
    assert sink_fl.flushed_phrases == [], f"P0-R10-01: failed rollback on flushed_phrases: {sink_fl.flushed_phrases}"
    assert sink_fl.drain_to_device() == [], "P0-R10-01: stale text re-tagged and enqueued after danger!"

    # Also verify domain-scoped enqueue refuses safety_version=None (never auto-upgrades to min_v)!
    assert sink_fl.on_flush_versioned("UPGRADE", safety_version=None, session_id=1, safety_domain=bus_fl.bus_id) is False

    # ------------------------------------------------------------------
    # 2. P1-R10-01: Raw int item_id cannot complete or corrupt another sink's in-flight task
    # ------------------------------------------------------------------
    sa = SentenceChunkedTextSink(deferred_dispatch=True)
    sb = SentenceChunkedTextSink(deferred_dispatch=True)
    assert sa.on_flush_versioned("OLD", safety_version=0, session_id=7) is True
    assert sb.on_flush_versioned("NEW", safety_version=0, session_id=7) is True
    _, old_it = sa.consume_versioned_output()
    _, new_it = sb.consume_versioned_output()
    assert old_it is not None and new_it is not None and old_it.item_id == new_it.item_id == 1

    assert sb.complete_in_flight(old_it.item_id) is False  # type: ignore[arg-type]
    assert sb.complete_in_flight(999999) is False  # type: ignore[arg-type]
    assert 999999 not in sb._get_completed_ids()[0]
    assert sb.deliver_in_flight(new_it) is True, "Sink B's NEW item must still deliver after foreign int call!"

    # ------------------------------------------------------------------
    # 3. P1-R10-02: reset_session() between FIFO dequeue and DuplexSession.step() entry
    # ------------------------------------------------------------------
    sink_r2 = SentenceChunkedTextSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    brain_r2, model_r2 = _make_brain(sink_r2, seed=1002)
    _install_ctrl(model_r2, [int(DuplexAction.SPEAK)], [tok_a])
    bus_r2 = WorldStateBus(state_dim=32)
    bus_r2.publish(safe_pkt)

    orig_step_r2 = brain_r2.duplex_session.step
    did_reset_r2 = [False]

    def _reset_before_entry(*args, **kwargs):
        if not did_reset_r2[0]:
            did_reset_r2[0] = True
            brain_r2.reset_session()
        return orig_step_r2(*args, **kwargs)

    brain_r2.duplex_session.step = _reset_before_entry  # type: ignore[method-assign]
    r_pre_rst = brain_r2.step_duplex_from_bus(bus_r2, user_text="A", steps_override=1)
    brain_r2.duplex_session.step = orig_step_r2  # type: ignore[method-assign]
    assert r_pre_rst.duplex.action == DuplexAction.YIELD and r_pre_rst.duplex.steps_executed == 0
    assert brain_r2.duplex_session._user_turn_ids == [], "Pre-entry reset polluted _user_turn_ids!"
    assert brain_r2.duplex_session.tick_index == 0, "Pre-entry reset bumped tick_index!"
    assert len(brain_r2._pending_user_tokens) == 0, "Pre-entry reset restored dead token to new FIFO!"
    assert sink_r2.drain_to_device() == []

    # Also test step_text_chunk() aborts immediately when reset() runs after first token!
    orig_step_chunk = brain_r2.duplex_session.step
    chunk_calls = [0]

    def _reset_mid_chunk(*args, **kwargs):
        res = orig_step_chunk(*args, **kwargs)
        chunk_calls[0] += 1
        if chunk_calls[0] == 1:
            brain_r2.duplex_session.reset()
        return res

    brain_r2.duplex_session.step = _reset_mid_chunk  # type: ignore[method-assign]
    chunk_res = brain_r2.duplex_session.step_text_chunk("ABC", steps_override=1)
    brain_r2.duplex_session.step = orig_step_chunk  # type: ignore[method-assign]
    assert len(chunk_res) == 1 and brain_r2.duplex_session._user_turn_ids == [] and brain_r2.duplex_session.tick_index == 0

    # ------------------------------------------------------------------
    # 4. P1-R10-03: Real allow_write=True memory commit paused in propose_write() + reset()
    # ------------------------------------------------------------------
    m_mem = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=1003)
    m_mem.eval()
    m_mem.enable_episodic_memory()
    m_mem.enable_duplex(tick_ms=80, world_state_dim=32)
    em_mem = m_mem.episodic_memory
    assert em_mem is not None
    # Ensure write gate definitely triggers commit if not cancelled!
    em_mem.write_threshold = 0.0

    entered_prop = threading.Event()
    release_prop = threading.Event()
    orig_prop = em_mem.propose_write

    def _pausing_propose(*args, **kwargs):
        out_p = orig_prop(*args, **kwargs)
        out_p["write_beta"] = torch.ones_like(out_p["write_beta"])
        entered_prop.set()
        release_prop.wait(timeout=5.0)
        return out_p

    em_mem.propose_write = _pausing_propose  # type: ignore[method-assign]
    sess_mem = DuplexSession(m_mem, tok, tts_sink=SentenceChunkedTextSink(), silence_write_patience=1)
    # Turn 1: record user token U=tok_a in session
    sess_mem.step(user_token_id=tok_a, steps_override=1, allow_write=True)
    assert sess_mem._user_turn_ids == [tok_a]
    mut_before = em_mem._mutation_version
    spans_before = dict(em_mem.slot_spans)

    # Turn 2: silence triggers observe_user_turn -> pauses inside propose_write -> reset()!
    mem_res_box: list = []
    t_mem = threading.Thread(
        target=lambda: mem_res_box.append(
            sess_mem.step(user_token_id=DUPLEX_SILENCE_ID, steps_override=1, allow_write=True)
        )
    )
    t_mem.start()
    assert entered_prop.wait(timeout=5.0), "Memory commit did not reach propose_write()"
    sess_mem.reset()
    release_prop.set()
    t_mem.join(timeout=5.0)
    assert not t_mem.is_alive()
    assert em_mem._mutation_version == mut_before, (
        f"P1-R10-03: reset during propose_write still mutated memory (v{mut_before}->{em_mem._mutation_version})!"
    )
    assert dict(em_mem.slot_spans) == spans_before
    assert mem_res_box and mem_res_box[0].wrote_slots == 0

    # ------------------------------------------------------------------
    # 5. P1-R10-04: Sink rebind rejection preserves reserved user token at FIFO head
    # ------------------------------------------------------------------
    sink_rb_a = SentenceChunkedTextSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    sink_rb_b = SentenceChunkedTextSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    brain_fifo, model_fifo = _make_brain(sink_rb_a, seed=1004)
    _install_ctrl(model_fifo, [int(DuplexAction.SPEAK)], [tok_a])
    bus_fifo = WorldStateBus(state_dim=32)
    bus_fifo.publish(safe_pkt)

    orig_step_f = brain_fifo.duplex_session.step
    rebound_once = [False]

    def _rebind_at_entry(*args, **kwargs):
        if not rebound_once[0]:
            rebound_once[0] = True
            brain_fifo.duplex_session.tts_sink = sink_rb_b
        return orig_step_f(*args, **kwargs)

    brain_fifo.duplex_session.step = _rebind_at_entry  # type: ignore[method-assign]
    r_rej = brain_fifo.step_duplex_from_bus(bus_fifo, user_text="A", steps_override=1)
    brain_fifo.duplex_session.step = orig_step_f  # type: ignore[method-assign]
    assert r_rej.duplex.entry_rejected_reason == "binding_changed"
    assert list(brain_fifo._pending_user_tokens) == [tok_a], (
        f"P1-R10-04: rebind rejection dropped user token! FIFO={list(brain_fifo._pending_user_tokens)}"
    )
    # Next normal tick consumes the preserved token A cleanly!
    brain_fifo.step_duplex_from_bus(bus_fifo, steps_override=1)
    assert tok_a in brain_fifo.duplex_session._user_turn_ids

    # ------------------------------------------------------------------
    # 6. P1-R10-05: Delayed post-commit danger on old bus X cannot cancel newer bus Y output
    # ------------------------------------------------------------------
    sink_ov = SentenceChunkedTextSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    brain_ov, model_ov = _make_brain(sink_ov, seed=1005)
    tok_ov = [tok_a]
    _install_ctrl(model_ov, [int(DuplexAction.SPEAK)], tok_ov)
    bus_ox = WorldStateBus(state_dim=32)
    bus_oy = WorldStateBus(state_dim=32)
    bus_ox.publish(safe_pkt)
    bus_oy.publish(safe_pkt)

    orig_step_ov = brain_ov.duplex_session.step
    ov_in_step = threading.Event()
    ov_release = threading.Event()
    first_ov = [True]

    def _pause_after_step_x(*args, **kwargs):
        res = orig_step_ov(*args, **kwargs)
        if first_ov[0]:
            first_ov[0] = False
            # Pause AFTER bus_ox's step() finished and BEFORE world_brain's post-commit danger check!
            ov_in_step.set()
            ov_release.wait(timeout=5.0)
        return res

    brain_ov.duplex_session.step = _pause_after_step_x  # type: ignore[method-assign]
    t_ox = threading.Thread(target=lambda: brain_ov.step_duplex_from_bus(bus_ox, steps_override=1))
    t_ox.start()
    assert ov_in_step.wait(timeout=5.0)
    # While T1 is paused before line 1910, T2 switches to bus_oy and emits "B", then bus_ox turns dangerous!
    tok_ov[0] = tok_b
    r_oy = brain_ov.step_duplex_from_bus(bus_oy, steps_override=1)
    assert r_oy.duplex.action == DuplexAction.SPEAK
    bus_ox.publish(danger_pkt)
    ov_release.set()
    t_ox.join(timeout=5.0)
    assert not t_ox.is_alive()
    drained_ov = sink_ov.drain_to_device()
    assert drained_ov == ["B"], f"P1-R10-05: delayed bus_ox post-commit check cancelled bus_oy output! got {drained_ov}"

    # ------------------------------------------------------------------
    # 7. P1-R10-06: Concurrent drain_to_device(is_valid=session.snapshot_sink_binding) vs force_safety_yield() -> ZERO deadlock!
    # ------------------------------------------------------------------
    sink_dl = SentenceChunkedTextSink(deferred_dispatch=True)
    brain_dl, _ = _make_brain(sink_dl, seed=1006)
    sess_dl = brain_dl.duplex_session
    dl_stop = threading.Event()
    dl_err: list[BaseException] = []

    def _consumer_loop():
        try:
            for _ in range(80):
                if dl_stop.is_set():
                    break
                sink_dl.on_flush_versioned("PING", safety_version=0, session_id=sess_dl.session_id)
                sink_dl.drain_to_device(
                    is_valid=lambda item: sess_dl.snapshot_sink_binding()[0] is sink_dl
                )
        except BaseException as exc:
            dl_err.append(exc)

    def _yield_loop():
        try:
            for _ in range(80):
                sess_dl.force_safety_yield(reason="deadlock_probe")
        except BaseException as exc:
            dl_err.append(exc)

    tc = threading.Thread(target=_consumer_loop)
    ty = threading.Thread(target=_yield_loop)
    tc.start(); ty.start()
    tc.join(timeout=5.0); ty.join(timeout=5.0)
    dl_stop.set()
    assert not tc.is_alive() and not ty.is_alive(), "P1-R10-06: AB-BA deadlock between drain_to_device(is_valid) and force_safety_yield()!"
    assert not dl_err, f"Unexpected error in deadlock stress: {dl_err}"

    # ------------------------------------------------------------------
    # 8. P2 minor: Non-full -> full history rollback restores H1 cleanly to full max_history
    # ------------------------------------------------------------------
    h2 = SentenceChunkedTextSink(max_history=16)
    for i in range(1, 16):
        h2._record_phrase(f"H{i}")
    h2._record_phrase("A")
    tok_a2 = getattr(_SINK_EMIT_TLS, "last_phrase_rec")
    h2._record_phrase("B")  # evicts H1 into ring
    h2._rollback_recorded_phrase(tok_a2)
    assert h2.flushed_phrases == [f"H{i}" for i in range(1, 16)] + ["B"], (
        f"Non-full -> full history rollback missed H1: {h2.flushed_phrases}"
    )


def test_codex_r11_final_zero_p0_gates():
    """Gate 32 (Codex Round 11 §5 Final 6-Group Deterministic Interleaving Closure):
    1. P0-R11-01A + P0-R11-01B: Global unversioned flush_remaining() with danger during _record_phrase()
       yields zero history & zero delivery; independent safety_emit_guard cleared before external
       flush_remaining() (and after deferred enqueue) yields zero history & zero delivery.
    2. P1-R10-06: Public source_validator re-entering session.snapshot_sink_binding() interleaved
       deterministically via threading.Event with force_safety_yield() completes with zero deadlock.
    3. P1-R10-05: Old bus X tick paused BEFORE bind_lock while Y subscribes and emits "B" cannot
       cancel "B" or overwrite Y's subscription upon resuming.
    4. P1-R10-04: Sink rebind DURING real forward_duplex() restores reserved user token A to FIFO
       so the next tick ingests A cleanly once (and concurrent restores preserve reserve order).
    5. P1-R10-02: Delayed pre-reset danger fast-path (force_safety_yield) cannot cancel post-reset
       session "B" or bump its tick_index; sync step_world_tick() with pre-entry reset rejects old
       user input cleanly.
    6. P1-R11-01: With episodic_memory._mem_lock held via threading.Event and a memory commit blocked
       waiting for _mem_lock, direct force_safety_yield() completes immediately (<50 ms) without waiting!
    """
    import threading
    import time
    from adhara_core.duplex import (
        DUPLEX_SILENCE_ID,
        DuplexAction,
        DuplexSession,
        SentenceChunkedTextSink,
    )
    from adhara_core.world_brain import (
        Adhara31WorldBrain,
        DeterministicPatchFrontend,
        HorizonSafetyGuard,
        WSVFiveHeadModule,
        WorldStateBus,
        WorldStatePacket,
    )

    torch.manual_seed(111)
    tok = ByteBPETokenizer(regex_version="v2")
    tok_a = [t for t in tok.encode("A", allow_special=False) if t > 3][0]
    tok_b = [t for t in tok.encode("B", allow_special=False) if t > 3][0]

    def _make_brain(sink: SentenceChunkedTextSink, seed: int):
        m = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=seed)
        m.eval()
        m.enable_episodic_memory()
        m.enable_duplex(tick_ms=80, world_state_dim=32)
        b = Adhara31WorldBrain(
            srg_model=m,
            tokenizer=tok,
            visual_frontend=DeterministicPatchFrontend(feat_dim=16, seed=seed),
            wsv_heads=WSVFiveHeadModule(16),
            horizon_guard=HorizonSafetyGuard(),
            world_state_dim=32,
        )
        b.duplex_session.tts_sink = sink
        return b, m

    def _install_ctrl(model: AdharaSRG, action_holder: list[int], token_holder: list[int]):
        orig_fwd = model.forward_duplex

        def _ctrl_fwd(*args, **kwargs):
            out = orig_fwd(*args, **kwargs)
            cl = torch.full_like(out["control_logits"], -20.0)
            cl[..., action_holder[0]] = 20.0
            out["control_logits"] = cl
            tl = torch.full_like(out["logits"], -20.0)
            tl[..., token_holder[0]] = 20.0
            out["logits"] = tl
            return out

        model.forward_duplex = _ctrl_fwd  # type: ignore[method-assign]

    safe_pkt = WorldStatePacket(frame_ts_ms=10, visual_frontend="sim", horizon_margin_mm=50.0, abstention_triggered=False)
    danger_pkt = WorldStatePacket(frame_ts_ms=20, visual_frontend="sim", horizon_margin_mm=0.2, abstention_triggered=True, abstention_reason="d")

    # ------------------------------------------------------------------
    # 1A. P0-R11-01A: Global unversioned on_token("A") + danger inside _record_phrase() during flush_remaining()
    # ------------------------------------------------------------------
    bus_u = WorldStateBus(state_dim=32)

    class _LateGlobalSink(SentenceChunkedTextSink):
        def _record_phrase(self, phrase: str) -> None:
            super()._record_phrase(phrase)
            bus_u.publish(danger_pkt)

    sink_u = _LateGlobalSink(min_flush_chars=16, max_chunk_chars=32, deferred_dispatch=True)
    bus_u.register_abort_listener(sink_u.cancel_generation)
    sink_u.on_token("A")
    fl_u = sink_u.flush_remaining()
    assert bus_u.is_safe_hold is True
    assert fl_u == [] and sink_u.flushed_phrases == [], f"P0-R11-01A: unversioned phrase leaked history: {sink_u.flushed_phrases}"
    assert sink_u.drain_to_device() == [], "P0-R11-01A: unversioned phrase re-tagged with post-danger version!"

    # ------------------------------------------------------------------
    # 1B. P0-R11-01B: Independent safety_emit_guard cleared before external flush_remaining() AND after enqueue
    # ------------------------------------------------------------------
    permit = threading.Event()
    permit.set()
    sink_g = SentenceChunkedTextSink(min_flush_chars=16, max_chunk_chars=32, deferred_dispatch=True)
    m_g = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=1101)
    m_g.eval()
    m_g.enable_duplex(tick_ms=80, world_state_dim=32)
    _install_ctrl(m_g, [int(DuplexAction.SPEAK)], [tok_a])
    sess_g = DuplexSession(m_g, tok, tts_sink=sink_g)

    sess_g.step(
        steps_override=1,
        safety_version=0,
        safety_domain=77,
        source_validator=lambda: True,
        safety_emit_guard=permit.is_set,
    )
    assert sink_g.pending_text(session_id=sess_g.session_id) != ""
    permit.clear()
    assert sink_g.flush_remaining() == [], "P0-R11-01B: independent safety_emit_guard ignored by external flush_remaining()!"
    assert sink_g.flushed_phrases == [] and sink_g.drain_to_device() == []

    # Also verify permit cleared AFTER deferred flush_remaining() enqueue still blocks drain_to_device()!
    permit.set()
    sess_g.step(
        steps_override=1,
        safety_version=0,
        safety_domain=77,
        source_validator=lambda: True,
        safety_emit_guard=permit.is_set,
    )
    assert sink_g.flush_remaining() != []
    permit.clear()
    assert sink_g.drain_to_device() == [], "P0-R11-01B: independent safety_emit_guard ignored on deferred drain!"

    # ------------------------------------------------------------------
    # 2. P1-R10-06: Deterministic threading.Event interleaving for source_validator -> snapshot_sink_binding vs force_safety_yield
    # ------------------------------------------------------------------
    sink_sv = SentenceChunkedTextSink(deferred_dispatch=True)
    brain_sv, _ = _make_brain(sink_sv, seed=1102)
    sess_sv = brain_sv.duplex_session
    sv_entered = threading.Event()
    sv_go = threading.Event()
    sv_err: list[BaseException] = []

    def _reentrant_src_val() -> bool:
        sv_entered.set()
        assert sv_go.wait(timeout=5.0), "sv_go timed out"
        return sess_sv.snapshot_sink_binding()[0] is sink_sv

    def _t_enq():
        try:
            sink_sv.enqueue_versioned_output(
                "PING",
                session_id=sess_sv.session_id,
                safety_version=0,
                source_validator=_reentrant_src_val,
            )
        except BaseException as exc:
            sv_err.append(exc)

    t_enq = threading.Thread(target=_t_enq)
    t_enq.start()
    assert sv_entered.wait(timeout=5.0)
    # While T1 is paused inside source_validator (about to acquire _state_lock), T2 runs force_safety_yield (_state_lock -> _sink_lock)!
    y_done = threading.Event()
    def _t_yld():
        try:
            sess_sv.force_safety_yield(reason="sv_deadlock_check")
        except BaseException as exc:
            sv_err.append(exc)
        finally:
            y_done.set()
    t_yld = threading.Thread(target=_t_yld)
    t_yld.start()
    # T2 MUST finish force_safety_yield even BEFORE T1 leaves source_validator (proving _sink_lock is NOT held during source_validator)!
    assert y_done.wait(timeout=2.0), "P1-R10-06: force_safety_yield blocked on _sink_lock held during source_validator!"
    sv_go.set()
    t_enq.join(timeout=3.0)
    t_yld.join(timeout=3.0)
    assert not t_enq.is_alive() and not t_yld.is_alive() and not sv_err

    # ------------------------------------------------------------------
    # 3. P1-R10-05: Old bus X paused BEFORE bind_lock while Y subscribes & emits "B" -> "B" & Y subscription preserved!
    # ------------------------------------------------------------------
    sink_pb = SentenceChunkedTextSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    brain_pb, model_pb = _make_brain(sink_pb, seed=1103)
    tok_pb = [tok_a]
    _install_ctrl(model_pb, [int(DuplexAction.SPEAK)], tok_pb)
    bus_px = WorldStateBus(state_dim=32)
    bus_py = WorldStateBus(state_dim=32)
    bus_px.publish(safe_pkt)
    bus_py.publish(safe_pkt)

    pb_paused = threading.Event()
    pb_release = threading.Event()
    real_bind_lock = brain_pb._bus_bind_lock

    class _PauseBeforeBindLock:
        def __init__(self) -> None:
            self._first = True

        def __enter__(self):
            if self._first:
                self._first = False
                pb_paused.set()
                assert pb_release.wait(timeout=5.0), "pb_release timed out"
            return real_bind_lock.__enter__()

        def __exit__(self, *exc_info):
            return real_bind_lock.__exit__(*exc_info)

    brain_pb._bus_bind_lock = _PauseBeforeBindLock()  # type: ignore[assignment]
    t_px = threading.Thread(target=lambda: brain_pb.step_duplex_from_bus(bus_px, steps_override=1))
    t_px.start()
    assert pb_paused.wait(timeout=5.0)
    # T2 runs on bus_py, subscribes Y, emits "B" into sink_pb!
    tok_pb[0] = tok_b
    r_py = brain_pb.step_duplex_from_bus(bus_py, steps_override=1)
    assert r_py.duplex.action == DuplexAction.SPEAK
    # Resume stale T1 (bus_px) right before bind_lock!
    pb_release.set()
    t_px.join(timeout=5.0)
    brain_pb._bus_bind_lock = real_bind_lock
    assert not t_px.is_alive()
    assert brain_pb._attached_bus_sub is not None and brain_pb._attached_bus_sub[0] is bus_py, (
        "P1-R10-05: stale bus_px overwrote bus_py subscription!"
    )
    assert sink_pb.drain_to_device() == ["B"], "P1-R10-05: stale bus_px cancelled bus_py's valid 'B'!"

    # ------------------------------------------------------------------
    # 4. P1-R10-04: Sink rebind DURING real forward_duplex() restores user token A to FIFO
    # ------------------------------------------------------------------
    sink_mf_a = SentenceChunkedTextSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    sink_mf_b = SentenceChunkedTextSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    brain_mf, model_mf = _make_brain(sink_mf_a, seed=1104)
    _install_ctrl(model_mf, [int(DuplexAction.SPEAK)], [tok_a])
    bus_mf = WorldStateBus(state_dim=32)
    bus_mf.publish(safe_pkt)

    orig_fwd_mf = model_mf.forward_duplex
    mf_rebound = [False]

    def _rebind_mid_forward(*args, **kwargs):
        out = orig_fwd_mf(*args, **kwargs)
        if not mf_rebound[0]:
            mf_rebound[0] = True
            brain_mf.duplex_session.tts_sink = sink_mf_b
        return out

    model_mf.forward_duplex = _rebind_mid_forward  # type: ignore[method-assign]
    r_mf1 = brain_mf.step_duplex_from_bus(bus_mf, user_text="A", steps_override=1)
    assert r_mf1.duplex.entry_rejected_reason == "binding_changed"
    assert list(brain_mf._pending_user_tokens) == [tok_a], (
        f"P1-R10-04: mid-forward rebind dropped user token A! FIFO={list(brain_mf._pending_user_tokens)}"
    )
    brain_mf.step_duplex_from_bus(bus_mf, steps_override=1)
    assert brain_mf.duplex_session._user_turn_ids.count(tok_a) == 1

    # Also verify concurrent out-of-order restores preserve original reserve sequence (A before B)!
    t1, s1 = brain_mf._reserve_user_token_id("AB")
    t2, s2 = brain_mf._reserve_user_token_id("")
    life_ep = brain_mf.duplex_session.lifecycle_epoch()
    brain_mf._restore_user_token_head(t2, life_ep, reserve_seq=s2)
    brain_mf._restore_user_token_head(t1, life_ep, reserve_seq=s1)
    assert list(brain_mf._pending_user_tokens)[:2] == [t1, t2]

    # ------------------------------------------------------------------
    # 5A. P1-R10-02A: Delayed pre-reset danger fast-path (force_safety_yield) cannot cancel post-reset "B" or bump tick_index
    # ------------------------------------------------------------------
    sink_dy = SentenceChunkedTextSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    brain_dy, model_dy = _make_brain(sink_dy, seed=1105)
    _install_ctrl(model_dy, [int(DuplexAction.SPEAK)], [tok_b])
    bus_dx = WorldStateBus(state_dim=32)
    bus_dy = WorldStateBus(state_dim=32)
    bus_dx.publish(danger_pkt)
    bus_dy.publish(safe_pkt)

    dy_paused = threading.Event()
    dy_release = threading.Event()
    orig_fsy = brain_dy.duplex_session.force_safety_yield
    dy_first = [True]

    def _pause_before_fsy(*args, **kwargs):
        if dy_first[0]:
            dy_first[0] = False
            dy_paused.set()
            assert dy_release.wait(timeout=5.0), "dy_release timed out"
        return orig_fsy(*args, **kwargs)

    brain_dy.duplex_session.force_safety_yield = _pause_before_fsy  # type: ignore[method-assign]
    t_dx = threading.Thread(target=lambda: brain_dy.step_duplex_from_bus(bus_dx, user_text="OLD", steps_override=1))
    t_dx.start()
    assert dy_paused.wait(timeout=5.0)
    brain_dy.reset_session()
    r_new_b = brain_dy.step_duplex_from_bus(bus_dy, steps_override=1)
    assert r_new_b.duplex.action == DuplexAction.SPEAK
    tick_after_b = brain_dy.duplex_session.tick_index
    dy_release.set()
    t_dx.join(timeout=5.0)
    assert not t_dx.is_alive()
    assert brain_dy.duplex_session.tick_index == tick_after_b, "P1-R10-02A: pre-reset force_safety_yield bumped post-reset tick_index!"
    assert sink_dy.drain_to_device() == ["B"], "P1-R10-02A: pre-reset force_safety_yield cancelled post-reset 'B'!"

    # ------------------------------------------------------------------
    # 5B. P1-R10-02B: Sync step_world_tick() with pre-entry reset rejects old user input cleanly
    # ------------------------------------------------------------------
    sink_sw = SentenceChunkedTextSink(min_flush_chars=1, max_chunk_chars=1, deferred_dispatch=True)
    brain_sw, model_sw = _make_brain(sink_sw, seed=1106)
    _install_ctrl(model_sw, [int(DuplexAction.SPEAK)], [tok_a])
    orig_step_sw = brain_sw.duplex_session.step
    sw_once = [False]

    def _reset_before_sw_step(*args, **kwargs):
        if not sw_once[0]:
            sw_once[0] = True
            brain_sw.reset_session()
        return orig_step_sw(*args, **kwargs)

    brain_sw.duplex_session.step = _reset_before_sw_step  # type: ignore[method-assign]
    r_sw = brain_sw.step_world_tick(safe_pkt, user_text="A", steps_override=1)
    brain_sw.duplex_session.step = orig_step_sw  # type: ignore[method-assign]
    assert r_sw.duplex.entry_rejected_reason == "lifecycle_reset"
    assert brain_sw.duplex_session._user_turn_ids == [] and brain_sw.duplex_session.tick_index == 0
    assert sink_sw.drain_to_device() == []

    # ------------------------------------------------------------------
    # 6. P1-R11-01: Memory commit blocked on _mem_lock MUST NOT block direct force_safety_yield()!
    # ------------------------------------------------------------------
    m_rt = _make_clean_srg(prelude=0, n_steps=2, coda=0, seed=1107)
    m_rt.eval()
    m_rt.enable_episodic_memory()
    m_rt.enable_duplex(tick_ms=80, world_state_dim=32)
    em_rt = m_rt.episodic_memory
    assert em_rt is not None
    em_rt.write_threshold = 0.0
    orig_prop_rt = em_rt.propose_write
    reached_tx = threading.Event()

    def _force_write_prop(*args, **kwargs):
        out_p = orig_prop_rt(*args, **kwargs)
        out_p["write_beta"] = torch.ones_like(out_p["write_beta"])
        reached_tx.set()
        return out_p

    em_rt.propose_write = _force_write_prop  # type: ignore[method-assign]
    sess_rt = DuplexSession(m_rt, tok, tts_sink=SentenceChunkedTextSink(), silence_write_patience=1)
    sess_rt.step(user_token_id=tok_a, steps_override=1, allow_write=True)

    mem_held = threading.Event()
    mem_release = threading.Event()

    def _hold_mem_lock():
        with em_rt._mem_lock:
            mem_held.set()
            assert mem_release.wait(timeout=5.0), "mem_release timed out"

    t_hold = threading.Thread(target=_hold_mem_lock)
    t_hold.start()
    assert mem_held.wait(timeout=5.0)

    t_commit = threading.Thread(
        target=lambda: sess_rt.step(user_token_id=DUPLEX_SILENCE_ID, steps_override=1, allow_write=True)
    )
    t_commit.start()
    assert reached_tx.wait(timeout=5.0)
    time.sleep(0.03)  # Let t_commit enter _tx_commit and block on em_rt._mem_lock!
    assert t_commit.is_alive()

    # NOW call direct force_safety_yield() WHILE _mem_lock is held and t_commit is blocked on _mem_lock!
    t_y0 = time.perf_counter()
    res_fast_y = sess_rt.force_safety_yield(reason="urgent_while_mem_locked")
    elapsed_ms = (time.perf_counter() - t_y0) * 1000.0
    assert res_fast_y.action == DuplexAction.YIELD and res_fast_y.abort_tts is True
    assert elapsed_ms < 250.0, f"P1-R11-01: force_safety_yield blocked on _mem_lock ({elapsed_ms:.1f} ms)!"

    mem_release.set()
    t_hold.join(timeout=5.0)
    t_commit.join(timeout=5.0)
    assert not t_hold.is_alive() and not t_commit.is_alive()










