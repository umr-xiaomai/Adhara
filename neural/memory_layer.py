"""Titans-style GPU-Resident Neural Long-Term Memory Layer.

Memory lives directly inside dynamic fast-weight matrices (W1, W2) and momentum
buffers (S1, S2) resident in GPU VRAM (or CPU RAM fallback):
- Read:  y_t = M_t(q_t) = SiLU(q_t @ W1) @ W2
- Write: analytical surprise gradient descent on L(W; k_t, v_t) = 0.5 * ||M(k_t) - v_t||^2
         with self-learned forgetting gate alpha_t, write rate eta_t, and momentum theta_t,
         all conditioned jointly on semantic hidden states and the 4D Homeostasis affect vector.

No hardcoded rules, no external vector DB, no fixed maxlen FIFO context cutoff.
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NeuralBrainConfig
from .device_utils import autocast_disabled


_MemoryState = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
_ONLINE_DRIFT_CAP = 2.0


class NeuralLongTermMemory(nn.Module):
    """Dynamic fast-weight associative memory resident directly in model weights."""

    def __init__(self, config: NeuralBrainConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.d_k = config.memory_dim
        self.d_m = config.memory_hidden
        self.affect_dim = config.affect_dim
        self.chunk_size = config.memory_chunk_size
        self.max_lr = float(config.memory_max_lr)
        self.weight_norm_cap = float(config.memory_weight_norm_cap)
        self.grad_clip = float(config.memory_grad_clip)

        # Slow (meta-learned) projections
        self.q_proj = nn.Linear(self.d_model, self.d_k, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_k, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_k, bias=False)
        self.o_proj = nn.Linear(self.d_k, self.d_model, bias=False)

        # Plasticity gates conditioned jointly on hidden state and 4D Homeostasis emotion vector:
        # outputs -> [alpha_forget, eta_write, theta_momentum, out_read_gate]
        self.gate_proj = nn.Linear(self.d_model + self.affect_dim, 4, bias=True)

        # Learned initial fast-weight priors (meta-trained across chunks via backprop)
        self.W1_init = nn.Parameter(torch.empty(self.d_k, self.d_m))
        self.W2_init = nn.Parameter(torch.empty(self.d_m, self.d_k))

        # Persistent live VRAM fast weights + surprise momentum (Core Bank #0, saved in soul checkpoints)
        self.register_buffer("live_W1", torch.zeros(self.d_k, self.d_m))
        self.register_buffer("live_W2", torch.zeros(self.d_m, self.d_k))
        self.register_buffer("live_S1", torch.zeros(self.d_k, self.d_m))
        self.register_buffer("live_S2", torch.zeros(self.d_m, self.d_k))
        self.register_buffer("live_updates", torch.zeros((), dtype=torch.long))

        # Dynamic Neurogenesis: growable specialized fast-weight memory banks allocated on demand
        # as the brain accumulates new domains of knowledge (sparsely Top-K routed at inference).
        # Each item: {"W1", "W2", "S1", "S2", "centroid", "updates", "created_at"}
        self.grown_banks: list[dict[str, Any]] = []
        self.top_k_banks: int = 2

        self.reset_parameters(config.memory_init_std, config.n_layers)

    def _apply(self, fn: Any, recurse: bool = True) -> NeuralLongTermMemory:
        """Ensure dynamically grown memory bank tensors follow model.to(device/dtype) automatically."""
        # Fast updates can be smaller than one BF16/FP16 ULP of the
        # pretrained prior. Keep the write accumulators in FP32 even when
        # projections run at lower precision. Device moves still apply.
        live = {name: getattr(self, name) for name in ("live_W1", "live_W2", "live_S1", "live_S2")}
        priors = {"live_W1": self.W1_init.detach(), "live_W2": self.W2_init.detach()}
        super()._apply(fn, recurse=recurse)
        for name, old in live.items():
            target = getattr(self, name)
            if target.dtype in (torch.float16, torch.bfloat16):
                # On a pristine layer the live state must start at the same
                # rounded prior used by differentiable training episodes.
                # Preserve every bit of learned FP32 state across dtype casts.
                moved = old.to(device=target.device, dtype=torch.float32)
                if name in priors and not old.is_meta and priors[name].dtype != target.dtype:
                    untouched = (old == priors[name]).all().to(target.device) & (self.live_updates == 0)
                    moved = torch.where(untouched, target.float(), moved)
                setattr(self, name, moved)
        for bank in self.grown_banks:
            for key in ("W1", "W2", "S1", "S2", "centroid"):
                if key in bank and isinstance(bank[key], torch.Tensor):
                    moved = fn(bank[key])
                    bank[key] = (bank[key].to(device=moved.device, dtype=torch.float32)
                                 if moved.dtype in (torch.float16, torch.bfloat16) else moved)
        return self

    @property
    def num_memory_banks(self) -> int:
        return 1 + len(self.grown_banks)

    def grown_param_count(self) -> int:
        return sum(int(b["W1"].numel() + b["W2"].numel()) for b in self.grown_banks)

    @torch.no_grad()
    def spawn_memory_bank(self, centroid: torch.Tensor | None = None) -> int:
        """Neurogenesis: allocate a brand-new live fast-weight memory bank directly in VRAM/HBM.

        W1 starts aligned with the consolidated backbone basis (W1_init); W2 starts near-zero
        (1e-4 scale) so newly born banks cause near-zero perturbation to existing memories while
        preserving non-zero analytical gradients on both W1 and W2 from the very first write.
        """
        dev = self.live_W1.device
        dt = self.live_W1.dtype
        if centroid is None:
            c = torch.randn(self.d_k, device=dev, dtype=torch.float32)
            c = F.normalize(c, p=2.0, dim=-1, eps=1e-6).to(dt)
        else:
            c = F.normalize(centroid.detach().float().to(dev).reshape(self.d_k), p=2.0, dim=-1, eps=1e-6).to(dt)
        ts_now = time.time()
        bank: dict[str, Any] = {
            "W1": self.W1_init.detach().to(device=dev, dtype=dt).clone(),
            "W2": (self.W2_init.detach().float() * 1e-4).to(device=dev, dtype=dt).clone(),
            "S1": torch.zeros_like(self.live_S1),
            "S2": torch.zeros_like(self.live_S2),
            "centroid": c,
            "updates": 0,
            "created_at": ts_now,
            "last_accessed_at": ts_now,
            "pinned": False,
        }
        self.grown_banks.append(bank)
        return len(self.grown_banks) - 1

    @torch.no_grad()
    def prune_weak_banks(
        self,
        *,
        min_updates: int = 2,
        min_w2_norm: float = 0.02,
        min_age_seconds: float = 300.0,
        idle_window_seconds: float | None = None,
        max_banks: int | None = None,
        now: float | None = None,
    ) -> int:
        """Synaptic pruning: drop idle/low-signal grown banks oldest-first while protecting pinned/strong banks."""
        if not self.grown_banks:
            return 0
        ts = time.time() if now is None else float(now)
        kept: list[dict[str, Any]] = []
        pruned = 0
        for bank in self.grown_banks:
            if bool(bank.get("pinned", False)):
                kept.append(bank)
                continue
            created = float(bank.get("created_at", 0.0))
            last_acc = float(bank.get("last_accessed_at", created))
            age = max(0.0, ts - created)
            idle = max(0.0, ts - last_acc)
            updates = int(bank.get("updates", 0))
            w2_norm = float(bank["W2"].float().norm().item())
            is_weak = age >= float(min_age_seconds) and (updates < int(min_updates) or w2_norm < float(min_w2_norm))
            is_expired_idle = (
                idle_window_seconds is not None
                and idle >= float(idle_window_seconds)
                and updates <= int(min_updates)
                and w2_norm < float(min_w2_norm) * 4.0
            )
            if is_weak or is_expired_idle:
                pruned += 1
            else:
                kept.append(bank)

        if max_banks is not None and len(kept) > int(max_banks):
            # Evict unpinned oldest-idle / lowest-norm banks first until within cap
            while len(kept) > int(max_banks):
                unpinned = [i for i, b in enumerate(kept) if not bool(b.get("pinned", False))]
                if not unpinned:
                    break
                victim = min(
                    unpinned,
                    key=lambda i: (
                        float(kept[i].get("last_accessed_at", kept[i].get("created_at", 0.0))),
                        float(kept[i]["W2"].float().norm().item()),
                    ),
                )
                kept.pop(victim)
                pruned += 1

        self.grown_banks = kept
        return pruned

    def export_grown_banks(self) -> list[dict[str, Any]]:
        """Serialize grown memory banks to CPU tensors for soul.pt persistence."""
        out: list[dict[str, Any]] = []
        for bank in self.grown_banks:
            created = float(bank.get("created_at", 0.0))
            out.append(
                {
                    "W1": bank["W1"].detach().cpu(),
                    "W2": bank["W2"].detach().cpu(),
                    "S1": bank["S1"].detach().cpu(),
                    "S2": bank["S2"].detach().cpu(),
                    "centroid": bank["centroid"].detach().cpu(),
                    "updates": int(bank.get("updates", 0)),
                    "created_at": created,
                    "last_accessed_at": float(bank.get("last_accessed_at", created)),
                    "pinned": bool(bank.get("pinned", False)),
                }
            )
        return out

    @torch.no_grad()
    def load_grown_banks(self, serialized: list[dict[str, Any]] | None) -> None:
        """Restore previously grown memory banks onto this layer's active device & dtype."""
        self.grown_banks = []
        if not serialized:
            return
        dev = self.live_W1.device
        dt = self.live_W1.dtype
        for item in serialized:
            if not isinstance(item, dict) or "W1" not in item or "W2" not in item:
                continue
            created = float(item.get("created_at", 0.0))
            self.grown_banks.append(
                {
                    "W1": item["W1"].to(device=dev, dtype=dt).clone(),
                    "W2": item["W2"].to(device=dev, dtype=dt).clone(),
                    "S1": item["S1"].to(device=dev, dtype=dt).clone(),
                    "S2": item["S2"].to(device=dev, dtype=dt).clone(),
                    "centroid": item["centroid"].to(device=dev, dtype=dt).clone(),
                    "updates": int(item.get("updates", 0)),
                    "created_at": created,
                    "last_accessed_at": float(item.get("last_accessed_at", created)),
                    "pinned": bool(item.get("pinned", False)),
                }
            )

    def reset_parameters(self, init_std: float = 0.02, n_layers: int = 1) -> None:
        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.normal_(self.k_proj.weight, std=0.02)
        nn.init.normal_(self.v_proj.weight, std=0.02)
        nn.init.normal_(self.o_proj.weight, std=0.02 / max(1.0, (2.0 * n_layers) ** 0.5))

        nn.init.normal_(self.gate_proj.weight, std=0.01)
        # Sensible biological plasticity priors (fully learnable from step 0):
        # alpha ~ sigmoid(-3.0) ~= 0.047 (slow forgetting unless model chooses to forget)
        # eta   ~ max_lr * sigmoid(-1.0) ~= 0.27 * max_lr (moderate write rate)
        # theta ~ sigmoid(1.0) ~= 0.73 (smooth surprise momentum)
        # read  ~ sigmoid(-1.5) ~= 0.18 (gentle residual contribution at init)
        with torch.no_grad():
            self.gate_proj.bias.copy_(torch.tensor([-3.0, -1.0, 1.0, -1.5]))
            nn.init.normal_(self.W1_init, std=init_std)
            nn.init.normal_(self.W2_init, std=init_std)
        self.sync_live_from_init()

    @torch.no_grad()
    def sync_live_from_init(self) -> None:
        """Initialize or reset live VRAM fast weights from the slow prior (W1_init, W2_init)."""
        self.live_W1.copy_(self.W1_init.detach())
        self.live_W2.copy_(self.W2_init.detach())
        self.live_S1.zero_()
        self.live_S2.zero_()
        self.live_updates.zero_()

    @torch.no_grad()
    def relax_live_memory(self, blend: float = 0.15) -> None:
        """Gently relax live fast weights toward slow priors after sleep consolidation."""
        alpha = max(0.0, min(1.0, float(blend)))
        if alpha <= 0.0:
            return
        self.live_W1.mul_(1.0 - alpha).add_(self.W1_init.detach().to(self.live_W1.dtype), alpha=alpha)
        self.live_W2.mul_(1.0 - alpha).add_(self.W2_init.detach().to(self.live_W2.dtype), alpha=alpha)
        self.live_S1.mul_(1.0 - alpha)
        self.live_S2.mul_(1.0 - alpha)

    def _project(
        self, x: torch.Tensor, affect: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        # Unit L2 normalization prevents exploding gradients and prevents v -> 0 collapse
        q = F.normalize(self.q_proj(x), p=2.0, dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(x), p=2.0, dim=-1, eps=1e-6)
        v = F.normalize(self.v_proj(x), p=2.0, dim=-1, eps=1e-6)

        gate_input = x
        if self.affect_dim:
            if affect is None:
                raise ValueError("missing affect for configured memory gate")
            affect_exp = affect.to(dtype=x.dtype, device=x.device).unsqueeze(1).expand(bsz, seq_len, -1)
            gate_input = torch.cat([x, affect_exp], dim=-1)
        gate_raw = self.gate_proj(gate_input)
        alpha = torch.sigmoid(gate_raw[..., 0])
        eta = self.max_lr * torch.sigmoid(gate_raw[..., 1])
        theta = torch.sigmoid(gate_raw[..., 2])
        read_gate = torch.sigmoid(gate_raw[..., 3]).unsqueeze(-1)
        return q, k, v, alpha, eta, theta, read_gate

    @staticmethod
    def _mlp_read(u: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
        with autocast_disabled(u.device):
            z = torch.bmm(u.float(), W1.float())
            h = F.silu(z)
            return torch.bmm(h, W2.float())

    @torch.no_grad()
    def clamp_prior_norms(self, max_norm: float | None = None) -> tuple[float, float]:
        """Project W1_init / W2_init onto a bounded Frobenius ball to prevent FP16 runaway."""
        cap = float(max_norm) if max_norm is not None else max(self.weight_norm_cap, 16.0)
        n1 = float(self.W1_init.float().norm().item())
        if n1 > cap and n1 > 0.0:
            self.W1_init.mul_(cap / n1)
            n1 = cap
        n2 = float(self.W2_init.float().norm().item())
        if n2 > cap and n2 > 0.0:
            self.W2_init.mul_(cap / n2)
            n2 = cap
        return n1, n2

    def _clip_matrix_norm(self, mat: torch.Tensor, max_norm: float | torch.Tensor) -> torch.Tensor:
        norm = mat.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
        scale = torch.clamp(max_norm / norm, max=1.0)
        return mat * scale

    def _chunk_surprise_step(
        self,
        k_c: torch.Tensor,
        v_c: torch.Tensor,
        alpha_c: torch.Tensor,
        eta_c: torch.Tensor,
        theta_c: torch.Tensor,
        W1: torch.Tensor,
        W2: torch.Tensor,
        S1: torch.Tensor,
        S2: torch.Tensor,
        *,
        priors: tuple[torch.Tensor, torch.Tensor],
        carry_mask: torch.Tensor | None = None,
        write_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact analytical gradient of 0.5 * ||M(k) - v||^2 and update fast weights."""
        # Disable outer FP16/BF16 autocast so torch.bmm fast-weight math stays truly FP32
        with autocast_disabled(k_c.device):
            k32 = k_c.float()
            v32 = v_c.float()
            alpha32 = alpha_c.float()
            eta32 = eta_c.float()
            theta32 = theta_c.float()
            W1_32 = W1.float()
            W2_32 = W2.float()
            S1_32 = S1.float()
            S2_32 = S2.float()

            z = torch.bmm(k32, W1_32)
            W1_prior, W2_prior = priors
            if carry_mask is not None:
                z = torch.where(carry_mask, z, torch.bmm(k32, W1_prior.float()))
            sig_z = torch.sigmoid(z)
            h = z * sig_z  # exact SiLU(z)
            pred = torch.bmm(h, W2_32)
            if carry_mask is not None:
                pred = torch.where(carry_mask, pred, torch.bmm(h, W2_prior.float()))
                # Only the final document can carry a write into the next chunk.
                carry_tail = carry_mask[:, -1:, :]
                W1_32 = torch.where(carry_tail, W1_32, W1_prior.float())
                W2_32 = torch.where(carry_tail, W2_32, W2_prior.float())
                S1_32 = S1_32.masked_fill(~carry_tail, 0.0)
                S2_32 = S2_32.masked_fill(~carry_tail, 0.0)
            err = pred - v32

            # Associative surprise loss per batch item
            surprise = 0.5 * (err * err).sum(dim=-1).mean(dim=-1)

            # Token-weighted analytical gradients (important/surprising tokens write harder via eta_t)
            w_err = err * eta32.unsqueeze(-1)
            if write_mask is None:
                inv_l = 1.0 / float(max(1, k32.shape[1]))
                mean_theta = theta32.mean(dim=1, keepdim=True).unsqueeze(-1)
                mean_alpha = alpha32.mean(dim=1, keepdim=True).unsqueeze(-1)
            else:
                count = write_mask.sum(dim=1, keepdim=True, dtype=k32.dtype)
                inv_l = count.reciprocal().unsqueeze(-1)
                w_err = w_err.masked_fill(~write_mask.unsqueeze(-1), 0.0)
                mean_theta = (theta32.masked_fill(~write_mask, 0.0).sum(dim=1, keepdim=True) / count).unsqueeze(-1)
                mean_alpha = (alpha32.masked_fill(~write_mask, 0.0).sum(dim=1, keepdim=True) / count).unsqueeze(-1)
            grad_W2 = torch.bmm(h.transpose(1, 2), w_err)

            dh = torch.bmm(w_err, W2_32.transpose(1, 2))
            silu_prime = sig_z * (1.0 + z * (1.0 - sig_z))
            dz = dh * silu_prime
            grad_W1 = torch.bmm(k32.transpose(1, 2), dz)

            # A tensor denominator can promote the product under autocast.
            grad_W1 = self._clip_matrix_norm((grad_W1 * inv_l).to(grad_W1.dtype), self.grad_clip)
            grad_W2 = self._clip_matrix_norm((grad_W2 * inv_l).to(grad_W2.dtype), self.grad_clip)

            new_S1 = mean_theta * S1_32 - grad_W1
            new_S2 = mean_theta * S2_32 - grad_W2
            new_W1 = (1.0 - mean_alpha) * W1_32 + new_S1
            new_W2 = (1.0 - mean_alpha) * W2_32 + new_S2

            new_W1 = self._clip_matrix_norm(new_W1, self.weight_norm_cap)
            new_W2 = self._clip_matrix_norm(new_W2, self.weight_norm_cap)
            return new_W1, new_W2, new_S1, new_S2, surprise

    def forward(
        self,
        x: torch.Tensor,
        affect: torch.Tensor | None,
        *,
        use_live_memory: bool = False,
        doc_ids: torch.Tensor | None = None,
        bank_prefix_state: tuple[torch.Tensor, int] | None = None,
        return_prefix: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, int] | None]:
        """Read chunkwise or live memory. Packed training accepts monotonic [B, T] document IDs."""
        bsz, seq_len, _ = x.shape
        q, k, v, alpha, eta, theta, read_gate = self._project(x, affect)

        if use_live_memory:
            W1 = self.live_W1.float().unsqueeze(0).expand(bsz, -1, -1)
            W2 = self.live_W2.float().unsqueeze(0).expand(bsz, -1, -1)
            q32 = q.float()
            y32 = self._mlp_read(q32, W1, W2)
            new_bank_prefix: tuple[torch.Tensor, int] | None = None

            # Strictly causal prefix-mean + independent non-competing per-bank residual gates
            if self.grown_banks:
                if bank_prefix_state is not None:
                    prev_sum, prev_cnt = bank_prefix_state
                    running_sum = prev_sum.to(device=q32.device, dtype=torch.float32) + q32.cumsum(dim=1)
                    steps = torch.arange(1, seq_len + 1, device=q32.device, dtype=torch.float32).view(
                        1, seq_len, 1
                    ) + float(prev_cnt)
                    new_bank_prefix = (running_sum[:, -1:, :].detach(), int(prev_cnt) + seq_len)
                else:
                    running_sum = q32.cumsum(dim=1)
                    steps = torch.arange(1, seq_len + 1, device=q32.device, dtype=torch.float32).view(1, seq_len, 1)
                    new_bank_prefix = (running_sum[:, -1:, :].detach(), seq_len)

                q_prefix = F.normalize(running_sum / steps, p=2.0, dim=-1, eps=1e-6)  # (B, T, d_k)
                centroids = torch.stack([b["centroid"].float() for b in self.grown_banks], dim=0)  # (M, d_k)
                sims = torch.matmul(q_prefix, centroids.transpose(0, 1))  # (B, T, M)
                gates = torch.where(
                    sims > 0.15,
                    0.35 * torch.sigmoid(4.0 * sims) * sims.clamp(max=1.0),
                    torch.zeros_like(sims),
                )
                for bank_idx, bank in enumerate(self.grown_banks):
                    g = gates[..., bank_idx : bank_idx + 1]  # (B, T, 1)
                    if not bool((g > 0).any()):
                        continue
                    bank["last_accessed_at"] = time.time()
                    bW1 = bank["W1"].float().unsqueeze(0).expand(bsz, -1, -1)
                    bW2 = bank["W2"].float().unsqueeze(0).expand(bsz, -1, -1)
                    y32 = y32 + g * self._mlp_read(q32, bW1, bW2)

            y = y32.to(x.dtype)
            with torch.no_grad():
                pred = self._mlp_read(k.float(), W1, W2)
                err = pred - v.float()
                surprise = 0.5 * (err * err).sum(dim=-1).mean()
            out = self.o_proj(y) * read_gate
            return (out, surprise, new_bank_prefix) if return_prefix else (out, surprise)

        # Training / differentiable chunkwise Titans memory:
        # Chunk c reads from fast weights updated by chunks 0..c-1 (strictly causal).
        if doc_ids is not None and doc_ids.shape != (bsz, seq_len):
            raise ValueError(f"doc_ids must have shape {(bsz, seq_len)}, got {tuple(doc_ids.shape)}")
        W1 = self.W1_init.float().unsqueeze(0).expand(bsz, -1, -1)
        W2 = self.W2_init.float().unsqueeze(0).expand(bsz, -1, -1)
        priors = (W1, W2)
        S1 = torch.zeros_like(W1)
        S2 = torch.zeros_like(W2)

        outputs: list[torch.Tensor] = []
        surprises: list[torch.Tensor] = []
        step = self.chunk_size

        for start in range(0, seq_len, step):
            end = min(seq_len, start + step)
            chunk_docs = None
            carry_mask = None
            if doc_ids is not None:
                chunk_docs = doc_ids[:, start:end]
                if start > 0:
                    carry_mask = (chunk_docs == doc_ids[:, start - 1:start]).unsqueeze(-1)

            q_c = q[:, start:end, :].float()
            y_c = self._mlp_read(q_c, W1, W2)
            if carry_mask is not None:
                y_c = torch.where(carry_mask, y_c, self._mlp_read(q_c, *priors))
            if x.dtype == torch.float16:
                y_c = y_c.clamp(-1e4, 1e4)
            outputs.append(y_c.to(x.dtype))

            if end < seq_len:
                write_mask = (chunk_docs == chunk_docs[:, -1:]) if chunk_docs is not None else None
                W1, W2, S1, S2, surp = self._chunk_surprise_step(
                    k[:, start:end, :],
                    v[:, start:end, :],
                    alpha[:, start:end],
                    eta[:, start:end],
                    theta[:, start:end],
                    W1,
                    W2,
                    S1,
                    S2,
                    priors=priors,
                    carry_mask=carry_mask,
                    write_mask=write_mask,
                )
                surprises.append(surp.mean())
            else:
                # Compute final chunk surprise for telemetry without unnecessary extra update
                k_c = k[:, start:end, :].float()
                pred_last = self._mlp_read(k_c, W1, W2)
                if carry_mask is not None:
                    pred_last = torch.where(carry_mask, pred_last, self._mlp_read(k_c, *priors))
                err_last = pred_last - v[:, start:end, :].float()
                surprises.append(0.5 * (err_last * err_last).sum(dim=-1).mean())

        y_all = torch.cat(outputs, dim=1)
        mean_surprise = torch.stack(surprises).mean() if surprises else x.new_zeros(())
        out = self.o_proj(y_all) * read_gate
        return (out, mean_surprise, None) if return_prefix else (out, mean_surprise)

    @staticmethod
    def _online_write_gates(
        alpha: torch.Tensor, eta: torch.Tensor, reward_scale: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale = max(0.05, min(2.0, float(reward_scale)))
        return (alpha * 0.25).clamp(max=0.10), (eta * scale * 0.25).clamp(max=0.15)

    def _write_bank_tensor(
        self,
        k32: torch.Tensor,
        v32: torch.Tensor,
        online_alpha: torch.Tensor,
        scaled_eta: torch.Tensor,
        theta: torch.Tensor,
        W1: torch.Tensor,
        W2: torch.Tensor,
        S1: torch.Tensor,
        S2: torch.Tensor,
        W1_anchor: torch.Tensor,
        W2_anchor: torch.Tensor,
        *,
        steps: int,
        drift_cap: float,
    ) -> _MemoryState:
        with autocast_disabled(k32.device):
            cap1 = (W1_anchor.norm() + drift_cap).clamp_min(self.weight_norm_cap)
            cap2 = (W2_anchor.norm() + drift_cap).clamp_min(self.weight_norm_cap)
            seq_len = k32.shape[1]
            for _ in range(max(1, int(steps))):
                for start in range(0, seq_len, self.chunk_size):
                    end = min(seq_len, start + self.chunk_size)
                    k_c = k32[:, start:end, :]
                    v_c = v32[:, start:end, :]
                    alpha_c = online_alpha[:, start:end].float()
                    eta_c = scaled_eta[:, start:end].float()
                    theta_c = theta[:, start:end].float()

                    z = torch.bmm(k_c, W1)
                    sig_z = torch.sigmoid(z)
                    h = z * sig_z
                    pred = torch.bmm(h, W2)
                    err = pred - v_c

                    w_err = err * eta_c.unsqueeze(-1)
                    inv_l = 1.0 / float(max(1, k_c.shape[1]))
                    grad_W2 = self._clip_matrix_norm(torch.bmm(h.transpose(1, 2), w_err) * inv_l, self.grad_clip * 0.5)
                    dh = torch.bmm(w_err, W2.transpose(1, 2))
                    dz = dh * (sig_z * (1.0 + z * (1.0 - sig_z)))
                    grad_W1 = self._clip_matrix_norm(torch.bmm(k_c.transpose(1, 2), dz) * inv_l, self.grad_clip * 0.5)

                    mean_theta = theta_c.mean(dim=1, keepdim=True).unsqueeze(-1)
                    mean_alpha = alpha_c.mean(dim=1, keepdim=True).unsqueeze(-1)

                    S1 = mean_theta * S1 - grad_W1
                    S2 = mean_theta * S2 - grad_W2
                    dW1 = self._clip_matrix_norm((1.0 - mean_alpha) * (W1 - W1_anchor) + S1, drift_cap)
                    dW2 = self._clip_matrix_norm((1.0 - mean_alpha) * (W2 - W2_anchor) + S2, drift_cap)
                    W1 = self._clip_matrix_norm(W1_anchor + dW1, cap1)
                    W2 = self._clip_matrix_norm(W2_anchor + dW2, cap2)
            return W1, W2, S1, S2

    def episode_step(
        self,
        x: torch.Tensor,
        affect: torch.Tensor | None,
        state: _MemoryState | None,
        *,
        write: bool,
        steps: int = 3,
    ) -> tuple[torch.Tensor, _MemoryState]:
        """Optionally write the core state, then read it without mutating live memory.

        The state holds unbatched (W1, W2, S1, S2) matrices. Writes take one row.
        Reads broadcast the same state across all query rows.
        """
        if x.ndim != 3 or (write and x.shape[0] != 1):
            shape = "(1, T, D)" if write else "(B, T, D)"
            raise ValueError(f"episode_step expects shape {shape}, got {tuple(x.shape)}")
        if state is None:
            state = (self.W1_init, self.W2_init, torch.zeros_like(self.W1_init), torch.zeros_like(self.W2_init))

        q, k, v, alpha, eta, theta, read_gate = self._project(x, affect)
        if write and x.shape[1] > 0:
            online_alpha, scaled_eta = self._online_write_gates(alpha, eta, reward_scale=1.0)
            W1, W2, S1, S2 = state
            W1, W2, S1, S2 = self._write_bank_tensor(
                k.float(),
                v.float(),
                online_alpha,
                scaled_eta,
                theta,
                W1.float().unsqueeze(0),
                W2.float().unsqueeze(0),
                S1.float().unsqueeze(0),
                S2.float().unsqueeze(0),
                self.W1_init.float().unsqueeze(0),
                self.W2_init.float().unsqueeze(0),
                steps=steps,
                drift_cap=_ONLINE_DRIFT_CAP,
            )
            # Match the precision stored by the live core between writes.
            state = (
                W1.squeeze(0).to(self.live_W1.dtype),
                W2.squeeze(0).to(self.live_W2.dtype),
                S1.squeeze(0).to(self.live_S1.dtype),
                S2.squeeze(0).to(self.live_S2.dtype),
            )

        W1, W2, _, _ = state
        bsz = x.shape[0]
        y = self._mlp_read(
            q.float(),
            W1.float().unsqueeze(0).expand(bsz, -1, -1),
            W2.float().unsqueeze(0).expand(bsz, -1, -1),
        )
        if x.dtype == torch.float16:
            y = y.clamp(-1e4, 1e4)
        return self.o_proj(y.to(x.dtype)) * read_gate, state

    @torch.no_grad()
    def memorize_online(
        self,
        x: torch.Tensor,
        affect: torch.Tensor | None,
        *,
        steps: int = 1,
        reward_scale: float = 1.0,
        max_drift_from_init: float = _ONLINE_DRIFT_CAP,
        allow_grow: bool = False,
        growth_drift_threshold: float = 1.35,
        growth_surprise_threshold: float = 0.25,
        novelty_sim_threshold: float = 0.72,
    ) -> dict[str, Any]:
        """Write experience directly into live VRAM fast weights, with optional dynamic neurogenesis.

        Uses homeostatic elastic forgetting anchored to the consolidated prior (W1_init, W2_init).
        When allow_grow=True and the core bank approaches saturation on a novel high-surprise topic
        that doesn't match any existing grown bank centroid, spawns a brand-new specialized memory
        bank directly in VRAM/HBM so total knowledge capacity grows organically with experience.
        """
        if x.ndim != 3 or x.shape[0] != 1:
            raise ValueError(f"memorize_online expects shape (1, T, D), got {tuple(x.shape)}")
        if x.shape[1] == 0:
            return {
                "surprise_before": 0.0,
                "surprise_after": 0.0,
                "mean_alpha": 0.0,
                "mean_eta": 0.0,
                "mean_theta": 0.0,
                "weight_delta": 0.0,
                "grown_bank_index": -1,
                "routed_bank": 0,
            }

        _, k, v, alpha, eta, theta, _ = self._project(x, affect)
        online_alpha, scaled_eta = self._online_write_gates(alpha, eta, reward_scale)

        W1_anchor = self.W1_init.detach().float().unsqueeze(0)
        W2_anchor = self.W2_init.detach().float().unsqueeze(0)
        W1 = self.live_W1.float().unsqueeze(0).clone()
        W2 = self.live_W2.float().unsqueeze(0).clone()
        S1 = self.live_S1.float().unsqueeze(0).clone()
        S2 = self.live_S2.float().unsqueeze(0).clone()
        W1_orig = W1.clone()
        W2_orig = W2.clone()

        k32 = k.float()
        v32 = v.float()
        k_mean = F.normalize(k32.mean(dim=1).squeeze(0), p=2.0, dim=-1, eps=1e-6)

        pred_before = self._mlp_read(k32, W1, W2)
        err_before = pred_before - v32
        surprise_before = float((0.5 * (err_before * err_before).sum(dim=-1).mean()).item())

        core_drift = float((W1 - W1_anchor).norm().item() + (W2 - W2_anchor).norm().item())
        best_bank_idx = -1
        best_bank_sim = -1.0
        if self.grown_banks:
            centroids = torch.stack([b["centroid"].float() for b in self.grown_banks], dim=0)
            sims = torch.matmul(centroids, k_mean)
            best_val, best_pos = torch.max(sims, dim=0)
            best_bank_sim = float(best_val.item())
            best_bank_idx = int(best_pos.item())

        drift_cap = max(0.25, float(max_drift_from_init))
        grown_bank_index = -1
        routed_bank = 0
        delta = 0.0

        # Decide whether to route to a matching specialized bank, grow a new bank, or write Core Bank #0
        target_grown_idx: int | None = None
        if best_bank_idx >= 0 and best_bank_sim >= float(novelty_sim_threshold):
            target_grown_idx = best_bank_idx
        elif (
            allow_grow
            and core_drift >= float(growth_drift_threshold)
            and surprise_before >= float(growth_surprise_threshold)
        ):
            grown_bank_index = self.spawn_memory_bank(centroid=k_mean)
            target_grown_idx = grown_bank_index

        if target_grown_idx is not None:
            bank = self.grown_banks[target_grown_idx]
            routed_bank = target_grown_idx + 1
            bW1 = bank["W1"].float().unsqueeze(0).clone()
            bW2 = bank["W2"].float().unsqueeze(0).clone()
            bS1 = bank["S1"].float().unsqueeze(0).clone()
            bS2 = bank["S2"].float().unsqueeze(0).clone()
            bW1_orig, bW2_orig = bW1.clone(), bW2.clone()
            bW2_zero_anchor = torch.zeros_like(W2_anchor)

            bW1, bW2, bS1, bS2 = self._write_bank_tensor(
                k32,
                v32,
                online_alpha * 0.5,
                scaled_eta * 1.15,
                theta,
                bW1,
                bW2,
                bS1,
                bS2,
                W1_anchor,
                bW2_zero_anchor,
                steps=steps,
                drift_cap=drift_cap * 1.5,
            )
            delta += float(((bW1 - bW1_orig).norm() + (bW2 - bW2_orig).norm()).item())
            bank["W1"].copy_(bW1.squeeze(0).to(bank["W1"].dtype))
            bank["W2"].copy_(bW2.squeeze(0).to(bank["W2"].dtype))
            bank["S1"].copy_(bS1.squeeze(0).to(bank["S1"].dtype))
            bank["S2"].copy_(bS2.squeeze(0).to(bank["S2"].dtype))
            new_c = F.normalize(0.88 * bank["centroid"].float() + 0.12 * k_mean, p=2.0, dim=-1, eps=1e-6)
            bank["centroid"].copy_(new_c.to(bank["centroid"].dtype))
            bank["updates"] = int(bank.get("updates", 0)) + 1
            bank["last_accessed_at"] = time.time()

            pred_after_bank = self._mlp_read(k32, W1, W2) + 0.35 * self._mlp_read(k32, bW1, bW2)
            err_after = pred_after_bank - v32
            surprise_after = float((0.5 * (err_after * err_after).sum(dim=-1).mean()).item())
            self.live_updates.add_(1)
        else:
            W1, W2, S1, S2 = self._write_bank_tensor(
                k32,
                v32,
                online_alpha,
                scaled_eta,
                theta,
                W1,
                W2,
                S1,
                S2,
                W1_anchor,
                W2_anchor,
                steps=steps,
                drift_cap=drift_cap,
            )
            pred_after = self._mlp_read(k32, W1, W2)
            err_after = pred_after - v32
            surprise_after = float((0.5 * (err_after * err_after).sum(dim=-1).mean()).item())
            delta = float(((W1 - W1_orig).norm() + (W2 - W2_orig).norm()).item())

            self.live_W1.copy_(W1.squeeze(0).to(self.live_W1.dtype))
            self.live_W2.copy_(W2.squeeze(0).to(self.live_W2.dtype))
            self.live_S1.copy_(S1.squeeze(0).to(self.live_S1.dtype))
            self.live_S2.copy_(S2.squeeze(0).to(self.live_S2.dtype))
            self.live_updates.add_(1)

        return {
            "surprise_before": surprise_before,
            "surprise_after": surprise_after,
            "mean_alpha": float(online_alpha.mean().item()),
            "mean_eta": float(scaled_eta.mean().item()),
            "mean_theta": float(theta.mean().item()),
            "weight_delta": delta,
            "grown_bank_index": grown_bank_index,
            "routed_bank": routed_bank,
        }

    def live_stats(self) -> dict[str, Any]:
        return {
            "updates": int(self.live_updates.item()),
            "memory_banks": self.num_memory_banks,
            "grown_banks": len(self.grown_banks),
            "grown_params": self.grown_param_count(),
            "w1_norm": float(self.live_W1.float().norm().item()),
            "w2_norm": float(self.live_W2.float().norm().item()),
            "s1_norm": float(self.live_S1.float().norm().item()),
            "s2_norm": float(self.live_S2.float().norm().item()),
            "drift_from_init": float(
                (self.live_W1.float() - self.W1_init.detach().float()).norm().item()
                + (self.live_W2.float() - self.W2_init.detach().float()).norm().item()
            ),
        }
