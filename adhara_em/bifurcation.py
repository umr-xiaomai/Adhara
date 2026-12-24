"""Residual parent-group expert bifurcation for frozen 4-bit/BF16 MoE backbones."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_conflict_score(skill_grad: torch.Tensor, anchor_grad: torch.Tensor) -> float:
    """First-order gradient conflict risk: max(0, -(anchor_grad . skill_grad))."""
    dot = float((anchor_grad.float() * skill_grad.float()).sum().item())
    return max(0.0, -dot)


@torch.no_grad()
def calibrate_joint_threshold(
    anchor_h: torch.Tensor,
    direction: torch.Tensor,
    delta: float = 0.05,
) -> float:
    """Return threshold b such that at most delta fraction of anchor states satisfy d^T h > b."""
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be in (0, 1)")
    h_flat = F.normalize(anchor_h.reshape(-1, anchor_h.shape[-1]).float(), dim=-1, eps=1e-6)
    d_norm = F.normalize(direction.reshape(-1).float(), dim=-1, eps=1e-6)
    scores = h_flat @ d_norm
    sorted_scores, _ = torch.sort(scores)
    n = int(sorted_scores.numel())
    if n == 0:
        return 0.0
    max_exceed = int(n * delta)
    idx = max(0, min(n - 1, n - 1 - max_exceed))
    return float(sorted_scores[idx].item())


class _ResidualBranch(nn.Module):
    """Low-rank SwiGLU residual delta branch with strictly zero-initialized down projection."""

    def __init__(self, hidden_size: int, rank: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, rank, bias=False)
        self.up_proj = nn.Linear(hidden_size, rank, bias=False)
        self.down_proj = nn.Linear(rank, hidden_size, bias=False)
        nn.init.normal_(self.gate_proj.weight, std=0.02)
        nn.init.normal_(self.up_proj.weight, std=0.02)
        nn.init.zeros_(self.down_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _execution_device(module: nn.Module, ref_param: nn.Parameter | None, fallback: torch.device) -> torch.device:
    for child in module.modules():
        hook = getattr(child, "_hf_hook", None)
        for device_hook in getattr(hook, "hooks", (hook,)):
            device = getattr(device_hook, "execution_device", None)
            if device is not None:
                device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
                if device.type != "meta":
                    return device
    if ref_param is None:
        return fallback
    if ref_param.device.type == "meta":
        raise ValueError("cannot place a bifurcation branch on an unresolved meta device")
    return ref_param.device


class ResidualBifurcationAdapter(nn.Module):
    """Wrap one frozen MoE expert or MLP block with zero-init local residual children."""

    def __init__(self, base_expert: nn.Module, hidden_size: int, *, max_children: int = 128) -> None:
        super().__init__()
        self.base_expert = base_expert
        self.hidden_size = int(hidden_size)
        self.max_children = int(max_children)
        self.branches = nn.ModuleList()
        self.register_buffer("directions", torch.empty((0, self.hidden_size), dtype=torch.float32))
        self.register_buffer("thresholds", torch.empty((0,), dtype=torch.float32))
        self._ranks: list[int] = []
        self.enabled: bool = True

    @property
    def num_children(self) -> int:
        return len(self.branches)

    def add_child(self, direction: torch.Tensor, threshold: float, rank: int) -> int:
        if self.num_children >= self.max_children:
            raise ValueError("max_children capacity reached on this expert")
        ref_param = next((p for p in self.base_expert.parameters() if p.is_floating_point()), None)
        dev = _execution_device(self.base_expert, ref_param, direction.device)
        dtype = torch.float32
        if ref_param is not None and ref_param.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            dtype = ref_param.dtype
        d_norm = F.normalize(direction.reshape(1, self.hidden_size).float(), dim=-1, eps=1e-6).to(dev)
        t_val = torch.tensor([float(threshold)], device=dev, dtype=torch.float32)
        self.directions = torch.cat([self.directions.to(dev), d_norm], dim=0)
        self.thresholds = torch.cat([self.thresholds.to(dev), t_val], dim=0)
        self.branches.append(_ResidualBranch(self.hidden_size, int(rank)).to(device=dev, dtype=dtype))
        self._ranks.append(int(rank))
        return self.num_children - 1

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        raw_out = self.base_expert(x, *args, **kwargs)
        is_tuple = isinstance(raw_out, tuple)
        base_out = raw_out[0] if is_tuple else raw_out
        if not self.enabled or self.num_children == 0:
            return raw_out
        flat_x = x.reshape(-1, self.hidden_size)
        h_hat = F.normalize(flat_x.float(), dim=-1, eps=1e-6)
        margins = h_hat @ self.directions.to(h_hat.device).T - self.thresholds.to(h_hat.device)
        best_margin, best_child = margins.max(dim=-1)
        active = best_margin > 0.0
        if not bool(active.any().item()):
            return raw_out
        delta_flat = torch.zeros_like(base_out.reshape(-1, self.hidden_size))
        for cid, branch in enumerate(self.branches):
            mask = active & (best_child == cid)
            if not bool(mask.any().item()):
                continue
            idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            sub_x = flat_x.index_select(0, idx)
            sub_delta = branch(sub_x.to(branch.gate_proj.weight)).to(delta_flat)
            delta_flat = delta_flat.index_add(0, idx, sub_delta)
        combined = base_out + delta_flat.view_as(base_out)
        return (combined, *raw_out[1:]) if is_tuple else combined

    @torch.no_grad()
    def revert(self) -> None:
        dev = self.directions.device
        self.branches = nn.ModuleList()
        self.directions = torch.empty((0, self.hidden_size), device=dev, dtype=torch.float32)
        self.thresholds = torch.empty((0,), device=dev, dtype=torch.float32)
        self._ranks.clear()

    @torch.no_grad()
    def shuffle_directions(self, seed: int) -> None:
        if self.num_children == 0:
            return
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        rand = F.normalize(torch.randn(self.directions.shape, generator=gen, dtype=torch.float32), dim=-1, eps=1e-6)
        self.directions.copy_(rand.to(self.directions.device))

    def child_state_dict(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "max_children": self.max_children,
            "ranks": list(self._ranks),
            "directions": self.directions.detach().cpu(),
            "thresholds": self.thresholds.detach().cpu(),
            "branches": [branch.state_dict() for branch in self.branches],
        }

    def load_child_state_dict(self, sd: dict[str, Any]) -> None:
        self.revert()
        ranks = list(sd.get("ranks", []))
        dirs = sd["directions"]
        thrs = sd["thresholds"]
        branches_sd = list(sd["branches"])
        for i, (r, bsd) in enumerate(zip(ranks, branches_sd, strict=True)):
            self.add_child(dirs[i], float(thrs[i].item()), int(r))
            self.branches[i].load_state_dict(bsd, strict=True)
