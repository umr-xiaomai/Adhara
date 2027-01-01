"""Unit and end-to-end tests for Adhara3.1 (StarLife-WSV + JEPA + Adhara-SRG) world brain MVP."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adhara_core import (  # noqa: E402
    Adhara31WorldBrain,
    AdharaSRG,
    ByteBPETokenizer,
    DeterministicPatchFrontend,
    DuplexAction,
    EntityState,
    HorizonSafetyGuard,
    SRGConfig,
    WSVFiveHeadModule,
    WorldStatePacket,
    anatomy_report,
    load_wsv_heads,
    save_wsv_heads,
)
from scripts.run_adhara31_mvp import build_parser, run_mvp  # noqa: E402


def _make_tiny_brain() -> Adhara31WorldBrain:
    tok = ByteBPETokenizer()
    cfg = SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size)
    srg = AdharaSRG(cfg)
    # Test post-hoc attachment on an existing checkpoint without episodic/duplex initially enabled.
    assert srg.episodic_memory is None and srg.duplex is None
    frontend = DeterministicPatchFrontend(feat_dim=32, seed=7)
    wsv_heads = WSVFiveHeadModule(feat_dim=32, hidden=64, dropout=0.0)
    horizon = HorizonSafetyGuard(safety_margin_mm=1.0)
    return Adhara31WorldBrain(
        srg_model=srg,
        tokenizer=tok,
        visual_frontend=frontend,
        wsv_heads=wsv_heads,
        horizon_guard=horizon,
        world_state_dim=32,
        tick_ms=80,
    )


def test_adhara31_posthoc_mount_anatomy_and_zero_variance_system0(tmp_path: Path):
    brain = _make_tiny_brain()
    assert brain.srg.episodic_memory is not None
    assert brain.srg.duplex is not None and brain.srg.duplex.world_state_bridge is not None
    assert anatomy_report(brain.srg)["passed"]

    # Zero-variance deterministic System 0 perception
    img_b = torch.zeros((3, 64, 64))
    img_a = torch.zeros((3, 64, 64))
    img_b[0, 10:30, 10:30] = 0.9
    img_a[0, 10:30, 20:40] = 0.9
    dets = {
        "width": 64,
        "height": 64,
        "before": [{"id": "mug_1", "bbox": [10, 10, 30, 30]}],
        "after": [{"id": "mug_1", "bbox": [20, 10, 40, 30]}],
    }
    pkt1, f1 = brain.perceive_pair(img_b, img_a, dets, clearance_mm=4.5, ts_ms=1234)
    pkt2, f2 = brain.perceive_pair(img_b, img_a, dets, clearance_mm=4.5, ts_ms=1234)
    assert pkt1.to_contract_dict() == pkt2.to_contract_dict()
    assert torch.equal(f1["mug_1"], f2["mug_1"])
    assert pkt1.to_state_vector(32).shape == (32,)

    # WSV heads save/load roundtrip preserves exact deterministic output
    saved = save_wsv_heads(brain.wsv_heads, tmp_path / "wsv")
    reloaded = load_wsv_heads(saved)
    brain2 = Adhara31WorldBrain(
        srg_model=brain.srg,
        tokenizer=brain.tokenizer,
        visual_frontend=brain.visual_frontend,
        wsv_heads=reloaded,
        horizon_guard=brain.horizon_guard,
    )
    pkt3, _ = brain2.perceive_pair(img_b, img_a, dets, clearance_mm=4.5, ts_ms=1234)
    assert pkt3.to_contract_dict() == pkt1.to_contract_dict()


def test_adhara31_occlusion_persistence_oneshot_ood_and_1mm_yield():
    brain = _make_tiny_brain()

    # 1. Deterministic occlusion persistence across identical entity templates
    ent_a = EntityState(track_id="part_A", type_label="mug", change="displaced", host_id="blue_box_01", present_after=True)
    ent_b = EntityState(track_id="part_B", type_label="mug", change="displaced", host_id="red_box_02", present_after=True)
    pkt_init = WorldStatePacket(frame_ts_ms=100, visual_frontend="test", entities=[ent_a, ent_b], horizon_margin_mm=10.0)
    brain.step_world_tick(pkt_init, steps_override=1)

    # Now both become fully occluded (present_after=False, host_id=None)
    pkt_occ = WorldStatePacket(
        frame_ts_ms=5000,
        visual_frontend="test",
        entities=[
            EntityState(track_id="part_A", type_label="mug", change="disappeared", present_after=False, occluded=True),
            EntityState(track_id="part_B", type_label="mug", change="disappeared", present_after=False, occluded=True),
        ],
        horizon_margin_mm=10.0,
    )
    brain.step_world_tick(pkt_occ, steps_override=1)
    assert "host=blue_box_01" in (brain.lookup_entity_state("part_A") or "")
    assert "host=red_box_02" in (brain.lookup_entity_state("part_B") or "")

    # 2. 1-shot OOD visual prototype registration & calibrated abstention
    v1 = torch.zeros(32)
    v1[0:8] = 1.0
    v2 = torch.zeros(32)
    v2[8:16] = 1.0
    v_unseen = torch.zeros(32)
    v_unseen[16:24] = 1.0

    assert brain.identify_object(v1)["abstained"] is True
    reg = brain.register_unknown_object("ood_flange_1", v1, "M6 titanium flange")
    assert reg["wrote"] is True and reg["has_visual_prototype"] is True
    brain.register_unknown_object("ood_valve_2", v2, "pneumatic check valve")

    q1 = v1 + 0.05 * torch.ones(32)
    m1 = brain.identify_object(q1, min_cosine=0.70, min_margin=0.05)
    assert m1["matched"] is True and m1["entity_id"] == "ood_flange_1"
    assert "M6 titanium flange" in m1["decoded_text"]

    m_unseen = brain.identify_object(v_unseen, min_cosine=0.70, min_margin=0.05)
    assert m_unseen["matched"] is False and m_unseen["abstained"] is True

    # 3. 1 mm Horizon safety abstention immediately forces DuplexAction.YIELD + abort_tts
    brain.duplex_session.reset()
    brain.duplex_session.step(action_override=DuplexAction.SPEAK, steps_override=1)
    hz = brain.horizon_guard.evaluate_step(clearance_mm=0.9, action_delta_mm=(0.1, 0.0, 0.0))
    assert hz["abstention_triggered"] is True
    pkt_danger = WorldStatePacket(
        frame_ts_ms=6000,
        visual_frontend="test",
        horizon_margin_mm=hz["margin_mm"],
        collapse_risk=hz["collapse_risk"],
        abstention_triggered=True,
        abstention_reason=hz["abstention_reason"],
    )
    tick = brain.step_world_tick(pkt_danger, commit_visible_entities=False, steps_override=1)
    assert tick.safe_hold is True
    assert tick.duplex.action == DuplexAction.YIELD
    assert tick.duplex.abort_tts is True
    assert tick.duplex.steps_executed == 0  # Hardware safety reflex bypasses System-1 forward
    assert tick.duplex.tick_ms < 5.0


def test_centered_visual_prototypes_recover_anisotropic_cone_and_safety_reflex_bypasses_srg():
    brain = _make_tiny_brain()
    assert brain.srg.episodic_memory is not None

    # Simulate strongly anisotropic frozen ViT/V-JEPA 2 cone: all vectors share a large common mean direction
    torch.manual_seed(7)
    common = torch.ones(64) * 5.0
    deltas = torch.eye(64)[:10] * 1.2
    refs = [common + deltas[i] for i in range(6)]
    qrys = [common + deltas[i] + 0.08 * torch.randn(64) for i in range(6)]
    unseen = [common + deltas[6 + j] for j in range(3)]

    for i, rv in enumerate(refs):
        brain.register_unknown_object(f"part_{i}", rv, f"titanium_part_{i}")

    # Centered prototype space cleanly separates all 6 registered parts and rejects all 3 unseen distractors
    for i, qv in enumerate(qrys):
        m = brain.identify_object(qv, min_cosine=0.50, min_margin=0.15, centered=True)
        assert m["centered"] is True
        assert m["matched"] is True and m["entity_id"] == f"part_{i}"

    for uv in unseen:
        m = brain.identify_object(uv, min_cosine=0.50, min_margin=0.15, centered=True)
        assert m["centered"] is True
        assert m["matched"] is False and m["abstained"] is True

    # Verify Horizon 1 mm safety reflex never invokes srg.forward_duplex
    called = {"count": 0}
    orig_fd = brain.srg.forward_duplex

    def _spy(*args, **kwargs):
        called["count"] += 1
        return orig_fd(*args, **kwargs)

    brain.srg.forward_duplex = _spy  # type: ignore[method-assign]
    pkt_danger = WorldStatePacket(
        frame_ts_ms=7000,
        visual_frontend="test",
        horizon_margin_mm=0.4,
        collapse_risk=0.95,
        abstention_triggered=True,
        abstention_reason="clearance_below_1mm",
    )
    tick = brain.step_world_tick(pkt_danger, commit_visible_entities=False)
    assert called["count"] == 0
    assert tick.safe_hold is True and tick.duplex.action == DuplexAction.YIELD and tick.duplex.abort_tts is True


def test_vjepa2_batched_crop_and_hybrid_mode_contract():
    from adhara_core.world_brain import VJEPA2VisualFrontend

    fe = object.__new__(VJEPA2VisualFrontend)
    fe.model_id = "mock-vjepa2"
    fe.device = torch.device("cpu")
    fe.dtype = torch.float32
    fe.mode = "hybrid"
    fe.crop_padding = 0.08
    fe.crop_batch_size = 2
    fe._hidden_size = 16
    fe._feat_dim = 32
    fe.crop_size = 32
    fe.patch_size = 16
    fe.tubelet_size = 2
    fe.grid_hw = 2
    fe._mean = torch.zeros((1, 1, 3, 1, 1), dtype=torch.float32)
    fe._std = torch.ones((1, 1, 3, 1, 1), dtype=torch.float32)

    def _mock_encode(pv: torch.Tensor) -> torch.Tensor:
        # pv: (B, T, 3, H, W) -> deterministic spatial tokens (B, (T//2)*4, 16)
        bsz, n_t = pv.shape[0], pv.shape[1]
        n_tok = (n_t // 2) * (fe.grid_hw * fe.grid_hw)
        base = pv.mean(dim=(1, 3, 4))  # (B, 3)
        out = torch.zeros((bsz, n_tok, fe._hidden_size), dtype=torch.float32)
        for b in range(bsz):
            for t in range(n_tok):
                out[b, t, :3] = base[b] + 0.05 * (t + 1)
                out[b, t, 3] = 1.0
        return out

    fe._encode_clip_tokens = _mock_encode  # type: ignore[method-assign]
    assert fe.feat_dim == 32

    img_b = torch.rand((3, 64, 64))
    img_a = torch.rand((3, 64, 64))
    boxes = [[4.0, 4.0, 28.0, 28.0], None, [30.0, 20.0, 60.0, 58.0]]
    fb, fa = fe.encode_pair_rois(img_b, img_a, boxes, boxes, (64, 64))
    assert fb.shape == (3, 32) and fa.shape == (3, 32)
    assert torch.equal(fb[1], torch.zeros(32))
    # Batched crop matches single-crop output exactly
    single_0 = fe.encode_crop(img_b, boxes[0])
    assert torch.allclose(fb[0, 16:], single_0, atol=1e-5)


def test_run_adhara31_mvp_end_to_end_synthetic_smoke(tmp_path: Path):
    out_dir = tmp_path / "mvp_out"
    args = build_parser().parse_args(
        [
            "--frontend",
            "synthetic",
            "--srg-preset",
            "tiny",
            "--wsv-epochs",
            "6",
            "--wsv-hidden",
            "64",
            "--occlusion-horizons",
            "10,30",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--out-dir",
            str(out_dir),
        ]
    )
    report = run_mvp(args)
    assert report["mvp1_footprint_and_determinism"]["zero_variance_verified"] is True
    assert report["mvp2_jepa_wsv_heads"]["five_head_mean_macro_f1"] > 0.4
    assert report["mvp3_t6_hard_occlusion_replay"]["horizons"]["frames_30"]["adhara31_dual_track_recall"] == 1.0
    assert report["mvp4_t10_oneshot_visual_prototypes"]["oneshot_recognition_accuracy"] >= 0.75
    assert report["mvp5_duplex_safety_and_sse"]["world_state_bridge_step0_logit_drift"] == 0.0
    assert report["mvp5_duplex_safety_and_sse"]["safety_1mm_yield_rate"] == "10/10"
    assert report["mvp5_duplex_safety_and_sse"]["bargein_yield_rate"] == "10/10"
    assert report["mvp5_duplex_safety_and_sse"]["sse_growth"]["grown"] is True

    assert (out_dir / "mvp_report.json").is_file()
    assert (out_dir / "mvp_report.md").is_file()
    manifest = json.loads((out_dir / "sha256_manifest.json").read_text(encoding="utf-8"))
    assert "mvp_report.json" in manifest and "wsv_heads/wsv_heads.pt" in manifest


def test_multiview_visual_prototypes_and_world_state_bus(tmp_path: Path):
    from adhara_core import WorldStateBus

    brain = _make_tiny_brain()
    assert brain.srg.episodic_memory is not None

    # Simulate an object with 2 distinct viewpoint embeddings (front vs side) in an anisotropic cone
    common = torch.ones(64) * 4.0
    front_a = common + torch.eye(64)[0] * 1.5
    side_a = common + torch.eye(64)[1] * 1.5
    obj_b = common + torch.eye(64)[2] * 1.5
    obj_c = common + torch.eye(64)[3] * 1.5
    unseen_d = common + torch.eye(64)[4] * 1.5

    r = brain.register_object_views("custom_mug", [front_a], "starlife ceramic mug")
    assert r["num_views"] == 1
    assert brain.add_object_view("custom_mug", side_a) == 2
    brain.register_unknown_object("obj_b", obj_b, "steel wrench")
    brain.register_unknown_object("obj_c", obj_c, "glass beaker")

    # Query from side angle (far from front_a, close to side_a) matches cleanly via multi-view max cosine
    m_side = brain.identify_object(side_a + 0.05 * torch.eye(64)[5], min_cosine=0.5, min_margin=0.1, centered=True)
    assert m_side["matched"] is True and m_side["entity_id"] == "custom_mug"
    m_unseen = brain.identify_object(unseen_d, min_cosine=0.5, min_margin=0.1, centered=True)
    assert m_unseen["matched"] is False and m_unseen["abstained"] is True

    # Multi-view metadata round-trips cleanly through save/load checkpoint
    ckpt = brain.srg.save_checkpoint(tmp_path / "mv_ckpt", brain.tokenizer)
    reloaded, _ = AdharaSRG.load_checkpoint(ckpt, device="cpu")
    assert reloaded.episodic_memory is not None
    sid = reloaded.episodic_memory.entity_slot_map["custom_mug"]
    assert reloaded.episodic_memory.visual_prototypes[sid].shape == (2, 64)

    # Decoupled WorldStateBus feeds System-1 duplex safely and triggers <1 ms emergency safety latch
    bus = WorldStateBus(state_dim=32)
    safe_pkt = WorldStatePacket(frame_ts_ms=100, visual_frontend="test", horizon_margin_mm=10.0)
    assert bus.publish(safe_pkt) == 1
    assert bus.is_safe_hold is False
    t_ok = brain.step_duplex_from_bus(bus, user_text="hi", steps_override=1)
    assert t_ok.safe_hold is False and t_ok.duplex.steps_executed >= 1

    danger_pkt = WorldStatePacket(
        frame_ts_ms=150,
        visual_frontend="test",
        horizon_margin_mm=0.5,
        collapse_risk=0.9,
        abstention_triggered=True,
        abstention_reason="margin_le_1.0mm",
    )
    assert bus.publish(danger_pkt) == 2
    assert bus.is_safe_hold is True
    t_stop = brain.step_duplex_from_bus(bus, user_text="keep going")
    assert t_stop.safe_hold is True and t_stop.duplex.action == DuplexAction.YIELD
    assert t_stop.duplex.steps_executed == 0 and t_stop.duplex.abort_tts is True

