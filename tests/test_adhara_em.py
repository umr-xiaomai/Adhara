"""CPU unit tests for Adhara-EM using a synthetic tiny MoE backbone (zero external LLM deps)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from adhara_em import (
    AdharaEMGraft,
    EMConfig,
    calibrate_joint_threshold,
    compute_conflict_score,
)


class _TinyExpert(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden, inter, bias=False)
        self.up = nn.Linear(hidden, inter, bias=False)
        self.down = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _TinyMoELayer(nn.Module):
    def __init__(self, hidden: int, inter: int, n_experts: int = 4) -> None:
        super().__init__()
        self.router = nn.Linear(hidden, n_experts, bias=False)
        self.experts = nn.ModuleList([_TinyExpert(hidden, inter) for _ in range(n_experts)])

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, None]:
        scores = F.softmax(self.router(h), dim=-1)
        out = torch.zeros_like(h)
        for i, exp in enumerate(self.experts):
            out = out + scores[..., i : i + 1] * exp(h)
        return h + out, None


class _TinyMoEInner(nn.Module):
    def __init__(self, vocab: int, hidden: int, layers: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_TinyMoELayer(hidden, hidden) for _ in range(layers)])

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids)
        for layer in self.layers:
            h, _ = layer(h)
        return h


class _TinyMoELM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32, layers: int = 4) -> None:
        super().__init__()
        self.model = _TinyMoEInner(vocab, hidden, layers)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.model(input_ids))


def test_em_zero_step_identity_and_brain_pack_roundtrip(tmp_path):
    torch.manual_seed(11)
    base = _TinyMoELM()
    cfg = EMConfig.from_preset("tiny_test")
    graft = AdharaEMGraft(base, cfg)
    ids = torch.randint(0, 64, (2, 10))

    assert graft.verify_zero_step_identity(ids) == 0.0
    graft.attach_bifurcation("model.layers.2.experts.0", torch.randn(32), threshold=-1.0)
    assert graft.verify_zero_step_identity(ids) == 0.0

    # Mutate memory & child weights, save Brain Pack, reload onto a fresh identical base
    with torch.no_grad():
        graft.memory.layer_scales.fill_(0.25)
        graft.memory.values_down[:2].normal_(std=0.2)
        graft.bifurcations["model.layers.2.experts.0"].branches[0].down_proj.weight.normal_(std=0.1)
    expected = graft(ids)
    pack_dir = graft.save_brain_pack(tmp_path / "brain_pack")
    assert (pack_dir / "config.json").is_file() and (pack_dir / "brain.pt").is_file()

    torch.manual_seed(11)
    fresh_base = _TinyMoELM()
    fresh_graft = AdharaEMGraft(fresh_base, EMConfig.load(pack_dir / "config.json"))
    fresh_graft.load_brain_pack(pack_dir)
    assert torch.equal(expected, fresh_graft(ids))
    assert fresh_graft.brain_param_count() == graft.brain_param_count()
    graft.remove_hooks()
    fresh_graft.remove_hooks()


def test_em_cross_layer_multihop_and_user_only_write():
    torch.manual_seed(22)
    base = _TinyMoELM()
    cfg = EMConfig.from_preset("tiny_test", write_gate_threshold=0.0)
    graft = AdharaEMGraft(base, cfg)
    ids = torch.randint(0, 64, (1, 8))

    # User-only write commits to writable slots; consolidate moves them to locked slots
    obs = graft.observe_user_turn(ids, allow_write=True, commit=True)
    assert obs["wrote"] and obs["committed"] > 0
    assert bool(graft.memory.slot_occupied[: cfg.writable_slots].any())
    moved = graft.memory.consolidate_to_locked()
    assert moved == obs["committed"]
    assert not bool(graft.memory.slot_occupied[: cfg.writable_slots].any())
    assert int(graft.memory.slot_occupied[cfg.writable_slots :].sum().item()) == moved

    # Cross-layer tap propagation: modifying layer_scales[0] changes hidden input seen by tap 1
    with torch.no_grad():
        graft.memory.values_down.normal_(std=0.3)
        graft.memory.layer_scales.copy_(torch.tensor([0.0, 0.5]))
    out_tap1_only = graft(ids)
    with torch.no_grad():
        graft.memory.layer_scales.copy_(torch.tensor([0.5, 0.5]))
    out_both_taps = graft(ids)
    assert not torch.equal(out_tap1_only, out_both_taps)
    graft.remove_hooks()


def test_em_conflict_calibration_and_causal_audits():
    g = torch.tensor([1.0, 2.0, -1.0])
    assert compute_conflict_score(g, g) == 0.0
    assert compute_conflict_score(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])) == 0.0
    assert compute_conflict_score(g, -g) > 0.0

    torch.manual_seed(33)
    anchor_h = torch.randn(200, 32)
    direction = torch.randn(32)
    thr = calibrate_joint_threshold(anchor_h, direction, delta=0.05)
    h_hat = F.normalize(anchor_h, dim=-1)
    d_hat = F.normalize(direction, dim=-1)
    act_rate = float(((h_hat @ d_hat) > thr).float().mean().item())
    assert act_rate <= 0.06

    # Train residual bifurcation on a distinct skill vector while keeping anchor outputs strictly unchanged
    base = _TinyMoELM()
    cfg = EMConfig.from_preset("tiny_test")
    graft = AdharaEMGraft(base, cfg)
    ids = torch.randint(0, 64, (2, 6))
    base_logits = graft(ids).detach()

    skill_dir = torch.zeros(32)
    skill_dir[0] = 1.0
    anchor_x = torch.zeros(4, 32)
    anchor_x[:, 1] = 1.0
    skill_x = torch.zeros(4, 32)
    skill_x[:, 0] = 1.0

    adapter = graft.attach_bifurcation("model.layers.2.experts.0", skill_dir, threshold=0.5)
    anchor_ref = adapter(anchor_x).detach()
    opt = torch.optim.AdamW(adapter.branches[0].parameters(), lr=5e-2)
    target = torch.ones_like(skill_x) * 0.5
    loss0 = float(F.mse_loss(adapter(skill_x), target).item())
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(adapter(skill_x), target)
        loss.backward()
        opt.step()
    loss_end = float(F.mse_loss(adapter(skill_x), target).item())
    assert loss_end < loss0
    assert torch.equal(adapter(anchor_x), anchor_ref)

    # Shuffle directions changes active routing; revert restores exact original base logits
    before_shuffle = adapter(skill_x).detach()
    adapter.shuffle_directions(seed=99)
    after_shuffle = adapter(skill_x).detach()
    assert not torch.equal(before_shuffle, after_shuffle)
    adapter.revert()
    assert torch.equal(graft(ids), base_logits)
    graft.remove_hooks()
