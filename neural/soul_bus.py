"""Generation-Invariant Canonical Soul Bus (GICSB v2): Zero-Text Cross-Generation Neural ABI.

Enables pure-weight neural skill/memory cartridges (.soulbus.pt) grown on Generation A
(e.g. 4L d=128) to hot-plug directly into a completely different Generation B architecture
(e.g. 6L d=192, or wider PCIe-compatible bus_dim) with ZERO raw conversation text, ZERO
history replay, and ZERO modification to Generation B's main backbone weights:

1. CanonicalSoulBusSlot: thin per-generation (p_in, in_norm, p_out) sideband ports mapping
   trunk activations <-> fixed canonical manifold Z_soul (R^{D_bus}). Portable SwiGLU
   micro-experts and their routing centroids live exclusively inside Z_soul.
2. PCIe-Style Append-Only Bus Compatibility: cartridges trained on bus_dim D_A plug directly
   into wider D_B >= D_A buses by zero-padding channels [D_A : D_B] without any hypernetwork.
3. Dual-Side Read + Write-ABI Alignment (align_soul_bus_cross_gen): aligns BOTH
   - Read coordinates:  z_s^(B)(x) ~= z_s^(A)(x)
   - Write Jacobian:    Delta_logits^(B)(x; +dz) ~= Delta_logits^(A)(x; +dz)
   on public unlabeled calibration text while freezing 100% of Generation B's main trunk.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sparse_modules import _fused_micro_experts_forward


class CanonicalSoulBusSlot(nn.Module):
    """Generation-invariant sideband bus slot hosting portable SwiGLU micro-experts and optional Delta-Rule bus memory."""

    def __init__(
        self,
        slot_id: int,
        d_model: int,
        bus_dim: int,
        *,
        eps: float = 1e-6,
        enable_bus_memory: bool = False,
    ) -> None:
        super().__init__()
        self.slot_id = int(slot_id)
        self.d_model = int(d_model)
        self.bus_dim = int(bus_dim)
        self.eps = float(eps)
        self.enable_bus_memory = bool(enable_bus_memory)

        # Thin generation-specific sideband ports (the ONLY parameters aligned across generations)
        self.p_in = nn.Linear(self.d_model, self.bus_dim, bias=False)
        self.in_norm_weight = nn.Parameter(torch.ones(self.bus_dim))
        self.p_out = nn.Linear(self.bus_dim, self.d_model, bias=False)

        # Portable soul micro-experts living purely in R^{bus_dim} (independent of d_model / n_layers!)
        self.bus_experts = nn.ModuleList()

        # Optional portable Delta-Rule associative memory living purely in R^{bus_dim}
        # Fixed head_dim (16 when divisible) guarantees PCIe x4->x16 append-only compatibility across bus_dim upgrades!
        if self.enable_bus_memory:
            if self.bus_dim >= 16 and self.bus_dim % 16 == 0:
                self.bus_mem_head_dim = 16
            elif self.bus_dim >= 8 and self.bus_dim % 8 == 0:
                self.bus_mem_head_dim = 8
            else:
                self.bus_mem_head_dim = self.bus_dim
            self.bus_mem_heads = self.bus_dim // self.bus_mem_head_dim
            self.bus_mem_src_heads = self.bus_mem_heads
            self.register_buffer(
                "bus_live_S",
                torch.zeros(self.bus_mem_heads, self.bus_mem_head_dim, self.bus_mem_head_dim, dtype=torch.float32),
            )
            self.register_buffer("bus_live_updates", torch.zeros((), dtype=torch.long))
        else:
            self.bus_mem_head_dim = 0
            self.bus_mem_heads = 0
            self.bus_mem_src_heads = 0

        nn.init.orthogonal_(self.p_in.weight)
        nn.init.orthogonal_(self.p_out.weight, gain=0.25)

    def reset_bus_memory(self) -> None:
        if self.enable_bus_memory:
            self.bus_live_S.zero_()
            self.bus_live_updates.zero_()
            self.bus_mem_src_heads = self.bus_mem_heads

    @torch.no_grad()
    def memorize_bus_online(
        self,
        z: torch.Tensor,
        target_delta_z: torch.Tensor | None = None,
        *,
        steps: int = 1,
        decay: float = 0.98,
        beta: float = 0.5,
        norm_cap: float = 16.0,
    ) -> dict[str, Any]:
        """Write or overwrite associative Delta-Rule fast weights directly inside canonical manifold Z_soul."""
        if not self.enable_bus_memory:
            raise RuntimeError("memorize_bus_online requires config.soul_bus_memory=True")
        z_f = z.detach().float()
        if z_f.ndim == 2:
            z_f = z_f.unsqueeze(0)
        tgt_f = z_f if target_delta_z is None else target_delta_z.detach().float()
        if tgt_f.ndim == 2:
            tgt_f = tgt_f.unsqueeze(0)

        bsz, seq_len, dim = z_f.shape
        if dim != self.bus_dim:
            raise ValueError(f"bus memory input dim {dim} != bus_dim {self.bus_dim}")
        n_h = self.bus_mem_heads
        d_h = self.bus_mem_head_dim
        k_seq = F.normalize(z_f.reshape(bsz * seq_len, n_h, d_h), p=2.0, dim=-1, eps=1e-6)  # (N, H, Dh)
        v_seq = tgt_f.reshape(bsz * seq_len, n_h, d_h)  # (N, H, Dh)

        s_mat = self.bus_live_S.float().clone()  # (H, Dh, Dh)
        a_dec = max(0.0, min(1.0, float(decay)))
        b_lr = max(0.0, min(1.0, float(beta)))
        n_tok = int(k_seq.shape[0])
        err_before = 0.0
        err_after = 0.0
        for step_i in range(max(1, int(steps))):
            for t_i in range(n_tok):
                kt = k_seq[t_i]  # (H, Dh)
                vt = v_seq[t_i]  # (H, Dh)
                pred = torch.einsum("hd,hde->he", kt, s_mat)  # (H, Dh)
                if step_i == 0 and t_i == 0:
                    err_before = float((vt - pred).pow(2).mean().item())
                diff = vt - a_dec * pred
                s_mat = a_dec * s_mat + b_lr * torch.einsum("hd,he->hde", kt, diff)
            # Per-head Frobenius trust-region clamp
            s_norm = s_mat.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
            cap = float(max(1.0, norm_cap))
            s_mat = torch.where(s_norm > cap, s_mat * (cap / s_norm), s_mat)
        pred_after = torch.einsum("nhd,hde->nhe", k_seq, s_mat)
        err_after = float((v_seq - pred_after).pow(2).mean().item())

        self.bus_live_S.copy_(s_mat)
        self.bus_live_updates.add_(1)
        self.bus_mem_src_heads = self.bus_mem_heads
        return {
            "slot_id": self.slot_id,
            "updates": int(self.bus_live_updates.item()),
            "mse_before": round(err_before, 6),
            "mse_after": round(err_after, 6),
            "state_norm": round(float(self.bus_live_S.norm().item()), 4),
        }

    def export_bus_memory(self) -> dict[str, Any] | None:
        if not self.enable_bus_memory or int(self.bus_live_updates.item()) <= 0:
            return None
        src_h = min(self.bus_mem_heads, int(self.bus_mem_src_heads))
        return {
            "bus_dim": src_h * self.bus_mem_head_dim,
            "head_dim": self.bus_mem_head_dim,
            "num_heads": src_h,
            "updates": int(self.bus_live_updates.item()),
            "live_S": self.bus_live_S[:src_h].detach().to(device="cpu", dtype=torch.float32).clone(),
        }

    @torch.no_grad()
    def mount_bus_memory_state(self, state: dict[str, Any]) -> dict[str, Any]:
        if not self.enable_bus_memory:
            raise RuntimeError("target slot has enable_bus_memory=False; set config.soul_bus_memory=True")
        src_h = int(state["num_heads"])
        src_dh = int(state["head_dim"])
        if src_dh != self.bus_mem_head_dim:
            raise ValueError(f"bus memory head_dim mismatch: cartridge={src_dh}, target={self.bus_mem_head_dim}")
        if src_h > self.bus_mem_heads:
            raise ValueError(f"cartridge bus memory heads ({src_h}) > target ({self.bus_mem_heads})")
        self.bus_live_S.zero_()
        self.bus_live_S[:src_h].copy_(state["live_S"].to(device=self.bus_live_S.device, dtype=torch.float32))
        self.bus_live_updates.fill_(max(1, int(state.get("updates", 1))))
        self.bus_mem_src_heads = src_h
        return {
            "slot_id": self.slot_id,
            "src_heads": src_h,
            "dst_heads": self.bus_mem_heads,
            "pcie_zero_padded": src_h < self.bus_mem_heads,
            "updates": int(self.bus_live_updates.item()),
        }

    def read_bus(self, h: torch.Tensor) -> torch.Tensor:
        """Project trunk hidden state h (..., d_model) into normalized canonical bus Z_soul."""
        raw = self.p_in(h).float()
        inv_rms = torch.rsqrt(raw.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (raw * inv_rms * self.in_norm_weight.float()).to(dtype=h.dtype)

    @torch.no_grad()
    def spawn_bus_expert(
        self,
        rank: int | None = None,
        *,
        label: str = "",
        centroid: torch.Tensor | None = None,
        freeze_existing: bool = True,
        created_at: float | None = None,
        frozen: bool = False,
    ) -> Any:
        from .model import SwiGLUMicroExpert

        if freeze_existing:
            for existing in self.bus_experts:
                existing.set_frozen(True)
        eff_rank = int(rank) if rank is not None else min(64, max(8, self.bus_dim // 8))
        dev = self.p_in.weight.device
        dt = self.p_in.weight.dtype
        expert = SwiGLUMicroExpert(
            self.bus_dim,
            eff_rank,
            label=label,
            created_at=created_at,
            frozen=frozen,
        ).to(device=dev, dtype=dt)
        expert.centroid = expert.centroid.to(device=dev, dtype=torch.float32)
        expert.src_bus_dim = self.bus_dim
        if centroid is not None:
            vec = centroid.detach().float().reshape(-1)
            if vec.numel() < self.bus_dim:
                padded = torch.zeros(self.bus_dim, dtype=torch.float32)
                padded[: vec.numel()] = vec
                vec = padded
            expert.set_centroid(vec[: self.bus_dim])
        self.bus_experts.append(expert)
        return expert

    def bus_expert_param_count(self) -> int:
        return sum(p.numel() for exp in self.bus_experts for p in exp.parameters())

    def export_experts(self) -> list[dict[str, Any]]:
        """Serialize pure floating-point bus expert tensors (zero text/conversation logs)."""
        out: list[dict[str, Any]] = []
        for exp in self.bus_experts:
            src_d = min(self.bus_dim, int(getattr(exp, "src_bus_dim", self.bus_dim)))
            out.append(
                {
                    "bus_dim": src_d,
                    "rank": int(exp.rank),
                    "label": str(exp.label),
                    "created_at": float(exp.created_at),
                    "frozen": bool(exp.frozen),
                    "down": exp.down.weight[:, :src_d].detach().to(device="cpu", dtype=torch.float32).clone(),
                    "gate": exp.gate.weight[:, :src_d].detach().to(device="cpu", dtype=torch.float32).clone(),
                    "up": exp.up.weight[:src_d, :].detach().to(device="cpu", dtype=torch.float32).clone(),
                    "centroid": exp.centroid[:src_d].detach().to(device="cpu", dtype=torch.float32).clone(),
                }
            )
        return out

    @torch.no_grad()
    def mount_expert_state(self, state: dict[str, Any], *, freeze: bool = True) -> dict[str, Any]:
        """Hot-plug a portable bus expert tensor bundle with automatic PCIe x4->x16 zero-padding."""
        src_dim = int(state["bus_dim"])
        if src_dim > self.bus_dim:
            raise ValueError(
                f"cartridge bus_dim ({src_dim}) exceeds target slot bus_dim ({self.bus_dim})"
            )
        rank = int(state["rank"])
        exp = self.spawn_bus_expert(
            rank=rank,
            label=str(state.get("label", "")),
            freeze_existing=False,
            created_at=state.get("created_at"),
            frozen=bool(freeze),
        )
        dev = exp.down.weight.device
        dt = exp.down.weight.dtype
        exp.down.weight.zero_()
        exp.gate.weight.zero_()
        exp.up.weight.zero_()
        exp.centroid.zero_()

        # Copy into [0 : src_dim] channels; higher channels [src_dim : bus_dim] remain exact 0.0
        exp.down.weight[:, :src_dim].copy_(state["down"].to(device=dev, dtype=dt))
        exp.gate.weight[:, :src_dim].copy_(state["gate"].to(device=dev, dtype=dt))
        exp.up.weight[:src_dim, :].copy_(state["up"].to(device=dev, dtype=dt))
        exp.centroid[:src_dim].copy_(state["centroid"].to(device=dev, dtype=torch.float32))
        exp.src_bus_dim = src_dim
        if freeze:
            exp.set_frozen(True)
        return {
            "slot_id": self.slot_id,
            "src_bus_dim": src_dim,
            "dst_bus_dim": self.bus_dim,
            "pcie_zero_padded": src_dim < self.bus_dim,
            "rank": rank,
            "label": exp.label,
        }

    def forward(
        self,
        h: torch.Tensor,
        *,
        prefix_state: tuple[torch.Tensor, int] | None = None,
        doc_ids: torch.Tensor | None = None,
        bus_perturbation: torch.Tensor | None = None,
        return_bus: bool = False,
        use_bus_memory: bool = False,
    ) -> tuple[torch.Tensor | None, tuple[torch.Tensor, int] | None, torch.Tensor | None]:
        """Compute canonical bus residual delta_h (or None when idle and not capturing)."""
        has_experts = len(self.bus_experts) > 0
        has_bus_mem = (
            self.enable_bus_memory
            and bool(use_bus_memory)
            and int(self.bus_live_updates.item()) > 0
        )
        if not has_experts and not has_bus_mem and bus_perturbation is None and not return_bus:
            return None, None, None

        z = self.read_bus(h)  # (B, T, bus_dim)
        delta_z: torch.Tensor | None = None
        new_prefix: tuple[torch.Tensor, int] | None = None

        if has_experts:
            from .model import SwiGLU

            q_norm, new_prefix = SwiGLU._causal_prefix_query(z, prefix_state=prefix_state, doc_ids=doc_ids)
            centroids = torch.stack([exp.centroid.float() for exp in self.bus_experts], dim=0)  # (E, bus_dim)
            c_norms = centroids.norm(dim=-1)
            src_dims = [min(self.bus_dim, int(getattr(exp, "src_bus_dim", self.bus_dim))) for exp in self.bus_experts]
            if all(d == self.bus_dim for d in src_dims):
                sims = torch.matmul(q_norm, centroids.transpose(0, 1))  # (B, T, E)
            else:
                # Exact PCIe channel-width-invariant routing: each legacy expert normalizes over [0 : src_dim]
                sim_cols: list[torch.Tensor] = []
                for idx_e, d_src in enumerate(src_dims):
                    if d_src == self.bus_dim:
                        sim_cols.append(torch.matmul(q_norm, centroids[idx_e]))
                    else:
                        q_sub = F.normalize(q_norm[..., :d_src], p=2.0, dim=-1, eps=1e-6)
                        sim_cols.append(torch.matmul(q_sub, centroids[idx_e, :d_src]))
                sims = torch.stack(sim_cols, dim=-1)
            uninit = c_norms <= 1e-6
            gates = torch.sigmoid(6.0 * (sims - 0.25))
            gates = torch.where(sims > 0.0, gates, torch.zeros_like(gates))
            if bool(uninit.any()):
                gates = torch.where(uninit.view(1, 1, -1), torch.full_like(gates, 0.5), gates)
            gates = gates.to(dtype=z.dtype)
            delta_z = _fused_micro_experts_forward(z, self.bus_experts, gates)

        if has_bus_mem:
            bsz, seq_len, _ = z.shape
            zh = z.float().view(bsz, seq_len, self.bus_mem_heads, self.bus_mem_head_dim)
            qh = F.normalize(zh, p=2.0, dim=-1, eps=1e-6)
            mem_h = torch.einsum("bthd,hde->bthe", qh, self.bus_live_S.float())
            delta_mem = mem_h.reshape(bsz, seq_len, self.bus_dim).to(dtype=z.dtype)
            delta_z = delta_mem if delta_z is None else (delta_z + delta_mem)

        if bus_perturbation is not None:
            pert = bus_perturbation.to(device=z.device, dtype=z.dtype)
            if pert.shape[-1] < self.bus_dim:
                pert = F.pad(pert, (0, self.bus_dim - pert.shape[-1]))
            delta_z = pert if delta_z is None else (delta_z + pert)

        delta_h = self.p_out(delta_z) if delta_z is not None else None
        return delta_h, new_prefix, (z if return_bus else None)


def export_soul_cartridge(
    model: nn.Module,
    path: str | Path,
    *,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Export all Canonical Soul Bus micro-experts and portable bus_live_S fast weights to .soulbus.pt."""
    bus_dim = int(getattr(model.config, "soul_bus_dim", 0))
    if bus_dim <= 0:
        raise ValueError("export_soul_cartridge requires config.soul_bus_dim > 0")
    slots_payload: dict[int, list[dict[str, Any]]] = {}
    bus_mem_payload: dict[int, dict[str, Any]] = {}
    total_experts = 0
    for blk in getattr(model, "blocks", ()):
        slot = getattr(blk, "soul_bus", None)
        if isinstance(slot, CanonicalSoulBusSlot):
            exps = slot.export_experts()
            slots_payload[slot.slot_id] = exps
            total_experts += len(exps)
            mem_state = slot.export_bus_memory()
            if mem_state is not None:
                bus_mem_payload[slot.slot_id] = mem_state

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    payload = {
        "format": "adhara_soul_cartridge_v2" if bus_mem_payload else "adhara_soul_cartridge_v1",
        "bus_dim": bus_dim,
        "num_slots": len(slots_payload),
        "total_experts": total_experts,
        "total_bus_memories": len(bus_mem_payload),
        "slots": slots_payload,
        "bus_memories": bus_mem_payload,
        "meta": dict(extra_meta or {}),
    }
    torch.save(payload, tmp)
    os.replace(tmp, target)
    return target


@torch.no_grad()
def mount_soul_cartridge(
    model: nn.Module,
    path: str | Path,
    *,
    freeze: bool = True,
    clear_existing: bool = False,
) -> dict[str, Any]:
    """Hot-plug a pure-tensor .soulbus.pt cartridge (v1 or v2 with bus_live_S) into any compatible generation."""
    bus_dim = int(getattr(model.config, "soul_bus_dim", 0))
    if bus_dim <= 0:
        raise ValueError("mount_soul_cartridge requires target config.soul_bus_dim > 0")
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(Path(path), map_location="cpu")

    src_dim = int(payload["bus_dim"])
    if src_dim > bus_dim:
        raise ValueError(f"cannot mount bus_dim={src_dim} cartridge into narrower bus_dim={bus_dim} model")

    slot_map: dict[int, CanonicalSoulBusSlot] = {}
    for blk in getattr(model, "blocks", ()):
        slot = getattr(blk, "soul_bus", None)
        if isinstance(slot, CanonicalSoulBusSlot):
            slot_map[slot.slot_id] = slot
            if clear_existing:
                slot.bus_experts = nn.ModuleList()
                slot.reset_bus_memory()

    mounted: list[dict[str, Any]] = []
    raw_slots: dict[int, list[dict[str, Any]]] = payload.get("slots") or {}
    for slot_id_raw, exp_list in raw_slots.items():
        slot_id = int(slot_id_raw)
        if slot_id not in slot_map:
            continue
        target_slot = slot_map[slot_id]
        for exp_state in exp_list:
            mounted.append(target_slot.mount_expert_state(exp_state, freeze=freeze))

    mounted_mems: list[dict[str, Any]] = []
    raw_mems: dict[int, dict[str, Any]] = payload.get("bus_memories") or {}
    for slot_id_raw, mem_state in raw_mems.items():
        slot_id = int(slot_id_raw)
        if slot_id not in slot_map:
            continue
        target_slot = slot_map[slot_id]
        if target_slot.enable_bus_memory:
            mounted_mems.append(target_slot.mount_bus_memory_state(mem_state))

    return {
        "cartridge_path": str(path),
        "src_bus_dim": src_dim,
        "dst_bus_dim": bus_dim,
        "pcie_zero_padded": src_dim < bus_dim,
        "mounted_experts": len(mounted),
        "mounted_bus_memories": len(mounted_mems),
        "details": mounted,
        "bus_memory_details": mounted_mems,
    }


def align_soul_bus_cross_gen(
    teacher: Any,
    student: Any,
    calib_batches: Sequence[torch.Tensor],
    *,
    steps: int = 160,
    lr: float = 1e-2,
    write_weight: float = 1.0,
    kl_weight: float = 0.25,
    perturb_std: float = 0.8,
    seed: int = 42,
) -> dict[str, Any]:
    """Dual-side Read + Write-ABI alignment of student's thin bus ports to teacher on public text.

    Freezes 100% of teacher and 100% of student's main backbone weights (0.0% trunk drift);
    optimizes ONLY student's thin sideband ports (p_in, in_norm_weight, p_out) via:
      0. Closed-form Ridge warm-start for p_in[:D_A] on public calibration activations
      1. Read-ABI refinement:   z_s^(B)[..., :D_A] ~= z_s^(A)
      2. Write-ABI alignment:   Delta_logits^(B)(x; +dz) ~= Delta_logits^(A)(x; +dz)
         using per-slot multi-scale isotropic perturbations (zero cross-slot variance).
    """
    dim_a = int(teacher.config.soul_bus_dim)
    dim_b = int(student.config.soul_bus_dim)
    if dim_a <= 0 or dim_b <= 0:
        raise ValueError("both teacher and student must have config.soul_bus_dim > 0")
    if dim_a > dim_b:
        raise ValueError(f"student soul_bus_dim ({dim_b}) must be >= teacher soul_bus_dim ({dim_a})")
    if not calib_batches:
        raise ValueError("calib_batches must be non-empty")

    teacher_slots = {
        blk.soul_bus.slot_id: blk.soul_bus
        for blk in teacher.blocks
        if isinstance(getattr(blk, "soul_bus", None), CanonicalSoulBusSlot)
    }
    student_slots = {
        blk.soul_bus.slot_id: blk.soul_bus
        for blk in student.blocks
        if isinstance(getattr(blk, "soul_bus", None), CanonicalSoulBusSlot)
    }
    common_slots = sorted(set(teacher_slots) & set(student_slots))
    if not common_slots:
        raise ValueError("teacher and student share no common CanonicalSoulBusSlot IDs")

    # Strictly freeze 100% of student's main backbone; train ONLY thin sideband bus ports!
    saved_req = [(p, p.requires_grad) for p in student.parameters()]
    for p in student.parameters():
        p.requires_grad = False
    read_params: list[nn.Parameter] = []
    write_params: list[nn.Parameter] = []
    for sid in common_slots:
        slot = student_slots[sid]
        for p in (slot.p_in.weight, slot.in_norm_weight):
            p.requires_grad = True
            read_params.append(p)
        slot.p_out.weight.requires_grad = True
        write_params.append(slot.p_out.weight)

    was_t_train = teacher.training
    was_s_train = student.training
    teacher.eval()
    student.eval()
    device = student.tok_emb.weight.device
    gen = torch.Generator(device=device).manual_seed(int(seed))

    # Measure true pre-alignment Read-ABI error before Stage-0 Ridge warm-start
    with torch.no_grad():
        x0 = calib_batches[0].to(device=device, dtype=torch.long)
        oa_init = teacher(x0, use_live_memory=False, isolate_documents=False, capture_bus=True)
        ob_init = student(x0, use_live_memory=False, isolate_documents=False, capture_bus=True)
        read_before_ridge = float(
            (
                sum(
                    F.mse_loss(ob_init["bus_states"][sid][..., :dim_a].float(), oa_init["bus_states"][sid].float())
                    for sid in common_slots
                )
                / float(len(common_slots))
            ).item()
        )

    # Stage 0: Instant closed-form Ridge warm-start for p_in[:dim_a] on public calibration activations
    with torch.no_grad():
        h_b_buf: dict[int, list[torch.Tensor]] = {sid: [] for sid in common_slots}
        z_a_buf: dict[int, list[torch.Tensor]] = {sid: [] for sid in common_slots}
        hooks: list[Any] = []
        for sid in common_slots:
            def _make_hook(s_id: int) -> Any:
                def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                    h_b_buf[s_id].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]))
                return _hook
            hooks.append(student_slots[sid].p_in.register_forward_pre_hook(_make_hook(sid)))
        try:
            for xb_raw in calib_batches[: min(len(calib_batches), 16)]:
                xb = xb_raw.to(device=device, dtype=torch.long)
                out_ta = teacher(xb, use_live_memory=False, isolate_documents=False, capture_bus=True)
                for sid in common_slots:
                    z_a_buf[sid].append(out_ta["bus_states"][sid].detach().float().reshape(-1, dim_a))
                student(xb, use_live_memory=False, isolate_documents=False, capture_bus=True)
        finally:
            for hk in hooks:
                hk.remove()

        for sid in common_slots:
            hb = torch.cat(h_b_buf[sid], dim=0)  # (N, d_B)
            za = torch.cat(z_a_buf[sid], dim=0)  # (N, dim_a)
            gram = hb.transpose(0, 1) @ hb + 1e-2 * torch.eye(hb.shape[1], device=device, dtype=torch.float32)
            rhs = hb.transpose(0, 1) @ za  # (d_B, dim_a)
            w_sol = torch.linalg.solve(gram, rhs).transpose(0, 1)  # (dim_a, d_B)
            slot = student_slots[sid]
            slot.p_in.weight[:dim_a].copy_(w_sol.to(dtype=slot.p_in.weight.dtype))
            raw_proj = hb @ w_sol.transpose(0, 1)
            inv_rms = torch.rsqrt(raw_proj.pow(2).mean(dim=-1, keepdim=True) + slot.eps)
            normed = raw_proj * inv_rms
            scale_num = (normed * za).mean(dim=0)
            scale_den = normed.pow(2).mean(dim=0).clamp(min=1e-4)
            slot.in_norm_weight[:dim_a].copy_(
                (scale_num / scale_den).clamp(0.1, 4.0).to(dtype=slot.in_norm_weight.dtype)
            )

    n_steps = max(1, int(steps))
    opt_read = torch.optim.AdamW(read_params, lr=float(lr) * 0.15, weight_decay=0.0)
    opt_write = torch.optim.AdamW(write_params, lr=float(lr), weight_decay=0.0)
    sched_read = torch.optim.lr_scheduler.CosineAnnealingLR(opt_read, T_max=n_steps, eta_min=float(lr) * 0.01)
    sched_write = torch.optim.lr_scheduler.CosineAnnealingLR(opt_write, T_max=n_steps, eta_min=float(lr) * 0.05)

    write_first: float | None = None
    read_last = read_before_ridge
    write_last = 0.0

    try:
        for step_i in range(n_steps):
            x = calib_batches[step_i % len(calib_batches)].to(device=device, dtype=torch.long)
            bsz, seq_len = x.shape

            # 1. Clean base pass on both teacher and student (capture bus activations z_s)
            with torch.no_grad():
                out_a0 = teacher(x, use_live_memory=False, isolate_documents=False, capture_bus=True)
                logits_a0 = out_a0["logits"].float()
                bus_a = {sid: out_a0["bus_states"][sid].float() for sid in common_slots}

            out_b0 = student(x, use_live_memory=False, isolate_documents=False, capture_bus=True)
            logits_b0 = out_b0["logits"].float()
            bus_b = {sid: out_b0["bus_states"][sid].float() for sid in common_slots}

            read_mse = sum(
                F.mse_loss(bus_b[sid][..., :dim_a], bus_a[sid]) for sid in common_slots
            ) / float(len(common_slots))
            read_cos_loss = sum(
                1.0 - F.cosine_similarity(bus_b[sid][..., :dim_a], bus_a[sid], dim=-1).mean()
                for sid in common_slots
            ) / float(len(common_slots))
            read_loss = read_mse + 0.25 * read_cos_loss

            opt_read.zero_grad(set_to_none=True)
            read_loss.backward()
            nn.utils.clip_grad_norm_(read_params, 2.0)
            opt_read.step()
            sched_read.step()

            # 2. Per-slot multi-scale Write-ABI Jacobian alignment (zero cross-slot Hutchinson variance!)
            active_sid = common_slots[step_i % len(common_slots)]
            u_scale = float(torch.rand((), generator=gen, device=device).item())
            eff_std = float(perturb_std) * (0.5 + 3.0 * u_scale)
            dz_single = {
                active_sid: torch.randn(
                    (bsz, seq_len, dim_a), generator=gen, device=device, dtype=torch.float32
                )
                * eff_std
            }
            with torch.no_grad():
                out_a1 = teacher(
                    x, use_live_memory=False, isolate_documents=False, bus_perturbations=dz_single
                )
                delta_a = (out_a1["logits"].float() - logits_a0).detach()

            out_b1 = student(
                x, use_live_memory=False, isolate_documents=False, bus_perturbations=dz_single
            )
            delta_b = out_b1["logits"].float() - logits_b0.detach()

            v_common = min(int(delta_a.shape[-1]), int(delta_b.shape[-1]))
            da_c = delta_a[..., :v_common]
            db_c = delta_b[..., :v_common]
            denom = da_c.pow(2).mean().clamp(min=1e-6)
            rel_write_mse = F.mse_loss(db_c, da_c) / denom
            dir_loss = 1.0 - F.cosine_similarity(db_c, da_c, dim=-1).mean()
            write_loss = float(write_weight) * (rel_write_mse + 0.5 * dir_loss)
            if float(kl_weight) > 0.0:
                base_b = logits_b0[..., :v_common].detach()
                p_tgt = F.softmax(base_b + da_c, dim=-1)
                log_p_pred = F.log_softmax(base_b + db_c, dim=-1)
                kl_loss = F.kl_div(log_p_pred, p_tgt, reduction="batchmean") / float(max(1, seq_len))
                write_loss = write_loss + float(kl_weight) * kl_loss

            opt_write.zero_grad(set_to_none=True)
            write_loss.backward()
            nn.utils.clip_grad_norm_(write_params, 2.0)
            opt_write.step()
            sched_write.step()

            r_val = float(read_mse.detach().item())
            w_val = float(rel_write_mse.detach().item())
            if write_first is None:
                write_first = w_val
            read_last = r_val
            write_last = w_val
    finally:
        for p, flag in saved_req:
            p.requires_grad = flag
        if was_t_train:
            teacher.train()
        if was_s_train:
            student.train()

    return {
        "steps": n_steps,
        "common_slots": common_slots,
        "teacher_bus_dim": dim_a,
        "student_bus_dim": dim_b,
        "vocab_aligned_dim": min(int(teacher.config.vocab_size), int(student.config.vocab_size)),
        "read_loss_before": round(read_before_ridge, 5),
        "read_loss_after": round(read_last, 5),
        "write_loss_before": round(float(write_first or 0.0), 5),
        "write_loss_after": round(write_last, 5),
    }
