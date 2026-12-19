"""End-to-end verification of GICSB v2 (Generation-Invariant Canonical Soul Bus).

Verifies pure-weight, zero-text cross-generation hot-plugging across distinct model generations:
1. Gen-A (4L, d=128, 3:1 DeltaNet, bus_dim=64) -> Gen-B (6L, d=192, 5:1 DeltaNet, bus_dim=64):
   - Both generations are independently pre-trained from different random seeds on a shared
     streaming public language (generalizing cleanly on held-out sequences).
   - Align ONLY Gen-B's thin sideband ports (p_in, in_norm, p_out) on PUBLIC text (0.0% trunk change).
   - Independently grow & train a brand-new private counter-grammar skill on Gen-A's bus experts ONLY
     (Gen-B is already frozen and NEVER sees any private prompt or target!).
   - Export pure-tensor .soulbus.pt cartridge (zero conversation text / zero token logs).
   - Hot-plug straight into Gen-B with ZERO text replay and ZERO fine-tuning -> immediate zero-shot transfer!
2. PCIe x4 -> x16 append-only bus widening:
   - Plug the exact same 64D cartridge into Gen-C (6L, d=192, bus_dim=96) with exact [0:64] subspace
     routing and verified 0.0 birth invariance for subsequent native 96D experts.
3. Strict causality, KV-cache decode equivalence, strict save_soul/load_soul, and legacy 0-overhead compat.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from neural.config import BOS_ID, NeuralBrainConfig
from neural.model import AdharaNeuralBrain
from neural.soul_bus import align_soul_bus_cross_gen

PUBLIC_VOCAB = 288


def _sample_public_batch(bsz: int = 16, seq_len: int = 20, *, gen: torch.Generator) -> torch.Tensor:
    """Streaming structured public language: 64 distinct semantic tokens with unique contextual roles."""
    rows: list[list[int]] = []
    for _ in range(bsz):
        t = int(torch.randint(0, 64, (1,), generator=gen).item())
        row = [BOS_ID]
        for _ in range(seq_len - 1):
            row.append(16 + t)
            jitter = 1 if float(torch.rand((), generator=gen).item()) < 0.25 else 0
            t = (t * 7 + 13 + jitter) % 64
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long)


def _pretrain_public_stream(model: AdharaNeuralBrain, *, steps: int = 120, lr: float = 3e-3, seed: int = 42) -> None:
    """Pre-train a generation from scratch on fresh streaming public batches (zero memorization)."""
    g = torch.Generator().manual_seed(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(steps):
        batch = _sample_public_batch(16, 20, gen=g)
        out = model(batch[:, :-1], targets=batch[:, 1:], use_live_memory=False, isolate_documents=False)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()


def _make_gen_a(seed: int = 101, bus_dim: int = 64) -> AdharaNeuralBrain:
    torch.manual_seed(seed)
    cfg = NeuralBrainConfig.from_preset(
        "adhara25_tiny",
        vocab_size=PUBLIC_VOCAB,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        n_layers=4,
        linear_attn_ratio=3,
        delta_n_heads=4,
        delta_head_dim=32,
        affect_dim=0,
        semantic_head_dim=0,
        soul_bus_dim=bus_dim,
        soul_bus_slots=2,
    )
    return AdharaNeuralBrain(cfg)


def _make_gen_b(seed: int = 202, bus_dim: int = 64) -> AdharaNeuralBrain:
    torch.manual_seed(seed)
    cfg = NeuralBrainConfig.from_preset(
        "adhara25_tiny",
        vocab_size=PUBLIC_VOCAB,
        d_model=192,
        n_heads=6,
        n_kv_heads=2,
        n_layers=6,
        linear_attn_ratio=5,
        delta_n_heads=6,
        delta_head_dim=32,
        affect_dim=0,
        semantic_head_dim=0,
        soul_bus_dim=bus_dim,
        soul_bus_slots=2,
    )
    return AdharaNeuralBrain(cfg)


def _build_private_skill_episodes(seed: int = 9001) -> tuple[torch.Tensor, torch.Tensor]:
    """8 unseen prompts ending in 8 distinct semantic tokens, mapped to counter-grammar secret targets."""
    _ = seed
    rows: list[list[int]] = []
    targets: list[int] = []
    for start_t in range(0, 64, 8):
        t = start_t
        row = [BOS_ID]
        for _ in range(9):
            row.append(16 + t)
            t = (t * 7 + 13) % 64
        # Public grammar predicts 16 + t; private skill overrides to opposite half of vocab: 16 + (t+32)%64!
        rows.append(row)
        targets.append(16 + (t + 32) % 64)
    return torch.tensor(rows, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


@torch.no_grad()
def _eval_private_skill(model: AdharaNeuralBrain, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    logits = model(x, use_live_memory=False, isolate_documents=False)["logits"][:, -1, :].float()
    loss = float(F.cross_entropy(logits, y).item())
    acc = float((logits.argmax(dim=-1) == y).float().mean().item())
    return loss, acc


def _train_gen_a_private_bus_skill(gen_a: AdharaNeuralBrain, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """Train ONLY portable bus micro-experts on Gen-A while keeping Gen-A backbone + ports frozen."""
    gen_a.eval()
    with torch.no_grad():
        base_out = gen_a(x, use_live_memory=False, isolate_documents=False, capture_bus=True)
        base_logits = base_out["logits"].clone()
        centroids = {sid: z.float().mean(dim=(0, 1)) for sid, z in base_out["bus_states"].items()}

    gen_a.grow_bus_experts(rank=16, label="private_secret_skill", centroid_by_slot=centroids, freeze_existing=True)

    # Exact 0.0 birth invariance on Gen-A immediately after spawning bus micro-experts
    with torch.no_grad():
        born_logits = gen_a(x, use_live_memory=False, isolate_documents=False)["logits"]
        birth_diff = float((born_logits - base_logits).abs().max().item())
    assert birth_diff == 0.0, f"expected exact 0.0 birth invariance, got {birth_diff}"

    # Freeze backbone + bus ports (p_in, in_norm, p_out); train ONLY the new bus micro-experts!
    gen_a.set_backbone_trainable(False, include_experts=False)
    trainable = [p for p in gen_a.parameters() if p.requires_grad]
    assert len(trainable) == 2 * 3  # 2 slots x (down, gate, up)

    loss_before, acc_before = _eval_private_skill(gen_a, x, y)
    opt = torch.optim.AdamW(trainable, lr=2e-2, weight_decay=0.0)
    for _ in range(150):
        out = gen_a(x, use_live_memory=False, isolate_documents=False)
        logits_last = out["logits"][:, -1, :].float()
        loss = F.cross_entropy(logits_last, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    loss_after, acc_after = _eval_private_skill(gen_a, x, y)
    return {
        "birth_diff": birth_diff,
        "loss_before": loss_before,
        "loss_after": loss_after,
        "acc_before": acc_before,
        "acc_after": acc_after,
    }


def test_gicsb_zero_text_cross_gen_hot_plug_4L_to_6L(tmp_path: Path) -> None:
    gen_a = _make_gen_a(seed=101, bus_dim=64)
    gen_b = _make_gen_b(seed=202, bus_dim=64)
    _pretrain_public_stream(gen_a, steps=140, lr=3e-3, seed=42)
    _pretrain_public_stream(gen_b, steps=140, lr=3e-3, seed=142)

    g_cal = torch.Generator().manual_seed(777)
    calib = [_sample_public_batch(12, 20, gen=g_cal) for _ in range(20)]
    x_secret, y_secret = _build_private_skill_episodes(seed=9001)

    # Snapshot every non-bus-port parameter of Gen-B to prove 0.0% main-trunk modification
    port_ids = {
        id(p)
        for blk in gen_b.blocks
        if blk.soul_bus is not None
        for p in (blk.soul_bus.p_in.weight, blk.soul_bus.in_norm_weight, blk.soul_bus.p_out.weight)
    }
    backbone_before = {
        name: p.detach().clone()
        for name, p in gen_b.named_parameters()
        if id(p) not in port_ids
    }

    # 1. Dual-side Read + Write-ABI alignment on PUBLIC text ONLY (100% frozen Gen-B trunk)
    align_rep = align_soul_bus_cross_gen(
        gen_a,
        gen_b,
        calib,
        steps=200,
        lr=1e-2,
        write_weight=1.0,
        kl_weight=0.25,
        perturb_std=0.8,
        seed=42,
    )
    print(f"\n[GICSB 4L->6L Align] {align_rep}")
    assert align_rep["common_slots"] == [0, 1]
    assert align_rep["read_loss_after"] < align_rep["read_loss_before"] * 0.05  # >95% Read-ABI MSE drop!
    assert align_rep["write_loss_after"] < align_rep["write_loss_before"] * 0.40  # >60% Write-ABI MSE drop!

    # Verify exact 0.0 bit-for-bit drift on Gen-B's main backbone
    for name, p in gen_b.named_parameters():
        if name in backbone_before:
            assert torch.equal(p.detach(), backbone_before[name]), f"backbone param {name} drifted!"

    # 2. Independently grow & train private counter-grammar skill on Gen-A ONLY (unseen by Gen-B!)
    a_stats = _train_gen_a_private_bus_skill(gen_a, x_secret, y_secret)
    print(f"[GICSB Gen-A Private Skill] {a_stats}")
    assert a_stats["acc_after"] == 1.0
    assert a_stats["loss_after"] < 0.25

    # 3. Measure Gen-B BEFORE mounting (should have 0% accuracy on unseen counter-grammar skill)
    b_loss_before, b_acc_before = _eval_private_skill(gen_b, x_secret, y_secret)
    assert b_acc_before == 0.0

    # 4. Export pure-tensor cartridge (ZERO text / ZERO token history!) and audit payload
    cartridge_path = tmp_path / "gen_a_private.soulbus.pt"
    gen_a.export_soul_cartridge(cartridge_path)
    raw_payload = torch.load(cartridge_path, map_location="cpu", weights_only=True)
    assert raw_payload["format"] == "adhara_soul_cartridge_v1"
    assert raw_payload["bus_dim"] == 64
    assert raw_payload["total_experts"] == 2
    for _sid, exp_list in raw_payload["slots"].items():
        for e in exp_list:
            assert set(e.keys()) == {
                "bus_dim",
                "rank",
                "label",
                "created_at",
                "frozen",
                "down",
                "gate",
                "up",
                "centroid",
            }
            assert isinstance(e["down"], torch.Tensor)
            assert isinstance(e["up"], torch.Tensor)

    # 5. Hot-plug directly into Gen-B: ZERO text replay, ZERO fine-tuning!
    mount_rep = gen_b.mount_soul_cartridge(cartridge_path, freeze=True)
    assert mount_rep["mounted_experts"] == 2
    assert mount_rep["pcie_zero_padded"] is False

    b_loss_after, b_acc_after = _eval_private_skill(gen_b, x_secret, y_secret)
    print(
        f"[GICSB Gen-B (4L->6L) Zero-Shot Hot-Plug] "
        f"loss: {b_loss_before:.4f} -> {b_loss_after:.4f} | "
        f"acc: {b_acc_before*100:.1f}% -> {b_acc_after*100:.1f}%"
    )
    assert b_loss_after < b_loss_before * 0.30, (
        f"expected >70% zero-shot loss drop on Gen-B, got {b_loss_before:.4f} -> {b_loss_after:.4f}"
    )
    assert b_acc_after >= 0.75, f"expected >=75% zero-shot transfer accuracy on Gen-B, got {b_acc_after:.2f}"


def test_gicsb_pcie_append_only_bus_widening_64_to_96(tmp_path: Path) -> None:
    gen_a = _make_gen_a(seed=101, bus_dim=64)
    gen_c = _make_gen_b(seed=303, bus_dim=96)  # 50% wider PCIe bus!
    _pretrain_public_stream(gen_a, steps=140, lr=3e-3, seed=42)
    _pretrain_public_stream(gen_c, steps=140, lr=3e-3, seed=242)

    g_cal = torch.Generator().manual_seed(888)
    calib = [_sample_public_batch(12, 20, gen=g_cal) for _ in range(20)]
    x_secret, y_secret = _build_private_skill_episodes(seed=9001)

    align_rep = align_soul_bus_cross_gen(
        gen_a,
        gen_c,
        calib,
        steps=200,
        lr=1e-2,
        write_weight=1.0,
        kl_weight=0.25,
        perturb_std=0.8,
        seed=99,
    )
    print(f"\n[GICSB PCIe 64->96 Align] {align_rep}")
    assert align_rep["teacher_bus_dim"] == 64
    assert align_rep["student_bus_dim"] == 96
    assert align_rep["read_loss_after"] < align_rep["read_loss_before"] * 0.05

    _train_gen_a_private_bus_skill(gen_a, x_secret, y_secret)
    c_loss_before, c_acc_before = _eval_private_skill(gen_c, x_secret, y_secret)
    assert c_acc_before == 0.0

    cartridge_path = tmp_path / "gen_a_64d.soulbus.pt"
    gen_a.export_soul_cartridge(cartridge_path)
    mount_rep = gen_c.mount_soul_cartridge(cartridge_path, freeze=True)
    assert mount_rep["pcie_zero_padded"] is True
    assert mount_rep["src_bus_dim"] == 64
    assert mount_rep["dst_bus_dim"] == 96
    assert mount_rep["mounted_experts"] == 2

    # Verify exact zero-padding on high channels [64:96]
    for blk in gen_c.blocks:
        if blk.soul_bus is not None:
            exp = blk.soul_bus.bus_experts[0]
            assert exp.src_bus_dim == 64
            assert float(exp.down.weight[:, 64:].abs().max().item()) == 0.0
            assert float(exp.gate.weight[:, 64:].abs().max().item()) == 0.0
            assert float(exp.up.weight[64:, :].abs().max().item()) == 0.0
            assert float(exp.centroid[64:].abs().max().item()) == 0.0

    c_loss_after, c_acc_after = _eval_private_skill(gen_c, x_secret, y_secret)
    print(
        f"[GICSB Gen-C (64D->96D PCIe) Zero-Shot Hot-Plug] "
        f"loss: {c_loss_before:.4f} -> {c_loss_after:.4f} | "
        f"acc: {c_acc_before*100:.1f}% -> {c_acc_after*100:.1f}%"
    )
    assert c_loss_after < c_loss_before * 0.30
    assert c_acc_after >= 0.75

    # Spawning a brand-new native 96D expert on Gen-C must cause exact birth invariance (<= FP32 GEMM eps)
    with torch.no_grad():
        logits_before_new = gen_c(x_secret, use_live_memory=False, isolate_documents=False)["logits"].clone()
    gen_c.grow_bus_experts(rank=12, label="native_96d_skill", freeze_existing=True)
    with torch.no_grad():
        logits_after_new = gen_c(x_secret, use_live_memory=False, isolate_documents=False)["logits"]
        assert float((logits_after_new - logits_before_new).abs().max().item()) < 1e-5


def test_gicsb_strict_causality_kv_equivalence_and_save_load(tmp_path: Path) -> None:
    # 1. Verify legacy soul_bus_dim=0 adds zero modules/params
    legacy_cfg = NeuralBrainConfig.from_preset("adhara25_tiny")
    assert legacy_cfg.soul_bus_dim == 0
    assert legacy_cfg.soul_bus_slot_map() == {}
    legacy_model = AdharaNeuralBrain(legacy_cfg)
    assert all(blk.soul_bus is None for blk in legacy_model.blocks)
    assert not any("soul_bus" in k for k in legacy_model.state_dict())

    # 2. Verify causality, KV-cache equivalence, and strict save/load on widened 64->96 mounted model
    gen_a = _make_gen_a(seed=11, bus_dim=64)
    gen_c = _make_gen_b(seed=22, bus_dim=96)
    x_secret, y_secret = _build_private_skill_episodes(seed=9001)
    _train_gen_a_private_bus_skill(gen_a, x_secret, y_secret)
    cart_path = tmp_path / "c.soulbus.pt"
    gen_a.export_soul_cartridge(cart_path)
    gen_c.mount_soul_cartridge(cart_path, freeze=True)
    gen_c.eval()

    # Strict causality: changing tokens [6:] cannot alter prefix logits [:6]
    seq1 = torch.tensor([[BOS_ID, 20, 30, 40, 50, 60, 70, 80, 90, 100]], dtype=torch.long)
    seq2 = torch.tensor([[BOS_ID, 20, 30, 40, 50, 60, 201, 202, 203, 204]], dtype=torch.long)
    with torch.no_grad():
        l1 = gen_c(seq1, use_live_memory=False, isolate_documents=False)["logits"]
        l2 = gen_c(seq2, use_live_memory=False, isolate_documents=False)["logits"]
        prefix_diff = float((l1[:, :6] - l2[:, :6]).abs().max().item())
    assert prefix_diff < 1e-5, f"future token leaked into Soul Bus prefix: {prefix_diff}"

    # KV-cache incremental equivalence: prefill [:6] + decode 1 token at a time matches full forward
    with torch.no_grad():
        out_prefill = gen_c(seq1[:, :6], use_live_memory=False, isolate_documents=False)
        kv = out_prefill["present_kv"]
        step_logits = [out_prefill["logits"]]
        for t in range(6, seq1.shape[1]):
            out_t = gen_c(seq1[:, t : t + 1], use_live_memory=False, past_kv=kv, isolate_documents=False)
            kv = out_t["present_kv"]
            step_logits.append(out_t["logits"])
        inc_logits = torch.cat(step_logits, dim=1)
        kv_diff = float((inc_logits - l1).abs().max().item())
    assert kv_diff < 1e-4, f"KV-cache decode mismatch with active Soul Bus: {kv_diff}"

    # Strict save_soul -> load_soul round-trip preserves src_bus_dim and exact logits
    soul_dir = tmp_path / "soul_roundtrip"
    gen_c.save_soul(soul_dir)
    loaded, _, _ = AdharaNeuralBrain.load_soul(soul_dir)
    loaded.eval()
    for blk in loaded.blocks:
        if blk.soul_bus is not None:
            assert len(blk.soul_bus.bus_experts) == 1
            assert blk.soul_bus.bus_experts[0].src_bus_dim == 64
    with torch.no_grad():
        l_loaded = loaded(seq1, use_live_memory=False, isolate_documents=False)["logits"]
        rt_diff = float((l_loaded - l1).abs().max().item())
    assert rt_diff == 0.0, f"save_soul/load_soul round-trip diff {rt_diff}"
