"""Project Adhara v4.0 — Full Dynamic-Memory Neural Brain (Scratch-Initialized).

Architecture highlights:
- 100% random scratch initialization (zero pretrained base model weights)
- RMSNorm + RoPE Causal Self-Attention (Flash/SDPA accelerated on CUDA) + KV-cache
- Titans-style NeuralLongTermMemory living directly in GPU VRAM as dynamic weights
- Continuous 4D Homeostasis emotion conditioning via AdaLN modulation in every layer
- Learned Affect Predictor head predicting continuous (valence_delta, arousal)
- Full soul persistence saving both slow backbone weights and live VRAM fast memory
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint_fn

from .config import (
    AI_ID,
    BOS_ID,
    EOS_ID,
    MEM_ID,
    PAD_ID,
    SEP_ID,
    USER_ID,
    NeuralBrainConfig,
    default_latent_state,
)
from .linear_delta import GatedDeltaNetLayer
from .memory_layer import NeuralLongTermMemory
from .neurogenic import (
    EventDrivenPlasticity,
    consolidate_micro_expert_graph,
    expert_graph_summary as _expert_graph_summary,
)
from .sparse_modules import (
    ContinuousThoughtProjector,
    LatentRecurrentCore,
    ProcessValueHead,
    SemanticHead,
    SparseMoESwiGLU,
    _fused_micro_experts_forward,
    _rms_norm_head,
    block_sparse_gqa_attention,
)
from .soul_bus import (
    CanonicalSoulBusSlot,
    export_soul_cartridge as _export_soul_cartridge,
    mount_soul_cartridge as _mount_soul_cartridge,
)
from .tokenizer import ByteBPETokenizer


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "npu":
            try:
                import torch_npu  # type: ignore

                return torch_npu.npu_rms_norm(x, self.weight.to(x.dtype), self.eps)[0]
            except Exception:
                pass
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(x.dtype) * self.weight


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    *,
    trained_max_seq_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    eff_theta = float(theta)
    if trained_max_seq_len is not None and seq_len > trained_max_seq_len and head_dim > 2:
        # Dynamic NTK-aware RoPE base scaling for smooth extrapolation beyond trained_max_seq_len
        scale = float(seq_len) / float(max(1, trained_max_seq_len))
        eff_theta = eff_theta * (scale ** (float(head_dim) / float(head_dim - 2)))
    inv_freq = 1.0 / (eff_theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    # Repeat-interleave to full head_dim so _apply_rope executes via contiguous view+flip
    # (100% mathematically identical to interleaved (2i, 2i+1) RoPE, 13x-20x faster on Ascend NPU)
    cos = torch.cos(freqs).repeat_interleave(2, dim=-1)
    sin = torch.sin(freqs).repeat_interleave(2, dim=-1)
    return cos, sin


_ROPE_SIGN_CACHE: dict[tuple[str, int, torch.dtype], torch.Tensor] = {}


def _get_rope_sign(head_dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), head_dim, dtype)
    t = _ROPE_SIGN_CACHE.get(key)
    if t is None:
        t = torch.tensor([-1.0, 1.0], device=device, dtype=dtype).repeat(head_dim // 2)
        _ROPE_SIGN_CACHE[key] = t
    return t


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, Dh); cos/sin: (T, Dh) (or legacy (T, Dh/2))
    orig_dtype = x.dtype
    head_dim = x.shape[-1]
    if cos.shape[-1] == head_dim // 2:
        cos = cos.repeat_interleave(2, dim=-1)
        sin = sin.repeat_interleave(2, dim=-1)

    if x.device.type == "npu" and orig_dtype in (torch.float16, torch.bfloat16):
        c = cos.unsqueeze(0).unsqueeze(0).to(orig_dtype)
        s = sin.unsqueeze(0).unsqueeze(0).to(orig_dtype)
        sign = _get_rope_sign(head_dim, x.device, orig_dtype)
        x_rot = x.view(*x.shape[:-1], head_dim // 2, 2).flip(-1).view_as(x) * sign
        return x * c + x_rot * s

    xf = x.float()
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    sign = _get_rope_sign(head_dim, x.device, torch.float32)
    x_rot = xf.view(*xf.shape[:-1], head_dim // 2, 2).flip(-1).view_as(xf) * sign
    return (xf * c + x_rot * s).to(orig_dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: NeuralBrainConfig, *, layer_idx: int = 0) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.n_heads = config.n_heads
        self.n_kv_heads = config.effective_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = config.head_dim
        self.d_model = config.d_model
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.is_global = config.is_global_layer(self.layer_idx)
        self.window_size = 0 if self.is_global else int(config.local_window_size)
        self.sparse_block_size = int(config.sparse_attn_block_size) if self.is_global else 0
        self.sparse_top_k = int(config.sparse_attn_top_k)
        self.sparse_local_window = int(config.local_window_size) if int(config.local_window_size) > 0 else 512
        self.sparse_sub_tile = int(getattr(config, "sparse_attn_sub_tile", 0))
        self.use_qk_norm = bool(getattr(config, "qk_norm", False))
        self.dropout = float(config.dropout)

        # Packed QKV projection: [Q (q_dim), K (kv_dim), V (kv_dim)].
        # When n_kv_heads == n_heads (legacy checkpoints), shape is identically (3*d_model, d_model).
        self.qkv_proj = nn.Linear(self.d_model, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        if self.use_qk_norm:
            self.q_norm_weight: nn.Parameter | None = nn.Parameter(torch.ones(self.head_dim))
            self.k_norm_weight: nn.Parameter | None = nn.Parameter(torch.ones(self.head_dim))
        else:
            self.q_norm_weight = None
            self.k_norm_weight = None

        # Optional Learned NSA++ per-head intra-block salience scorer & dynamic branch gate (only allocated when enabled)
        if self.sparse_block_size > 0 and bool(getattr(config, "sparse_attn_learned_compress", False)):
            self.block_scorer: nn.Parameter | None = nn.Parameter(torch.empty(self.n_heads, self.head_dim))
            nn.init.normal_(self.block_scorer, std=0.02)
            if bool(getattr(config, "sparse_attn_branch_gate", False)):
                self.branch_gate_proj: nn.Linear | None = nn.Linear(self.d_model, self.n_heads, bias=True)
                nn.init.zeros_(self.branch_gate_proj.weight)
                nn.init.constant_(self.branch_gate_proj.bias, math.log(0.15 / 0.85))
            else:
                self.branch_gate_proj = None
        else:
            self.block_scorer = None
            self.branch_gate_proj = None

        nn.init.normal_(self.qkv_proj.weight, std=0.02)
        nn.init.normal_(self.o_proj.weight, std=0.02 / max(1.0, (2.0 * config.n_layers) ** 0.5))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        disable_dropout: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv_proj(x)
        q_raw, k_raw, v_raw = torch.split(qkv, [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q_raw.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, T, Dh)
        k = k_raw.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B, H_kv, T, Dh)
        v = v_raw.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_qk_norm and self.q_norm_weight is not None and self.k_norm_weight is not None:
            eps = 1e-6
            q = _rms_norm_head(q, self.q_norm_weight, eps)
            k = _rms_norm_head(k, self.k_norm_weight, eps)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        total_k = k.shape[2]

        # Adhara2.5 sub-quadratic block-sparse GQA path (never allocates an O(L^2) mask!)
        if self.sparse_block_size > 0 and attn_mask is None:
            present_kv = (k, v)
            k_attn = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
            v_attn = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v
            q_offset = total_k - seq_len
            branch_alpha: torch.Tensor | None = None
            if self.branch_gate_proj is not None:
                branch_alpha = torch.sigmoid(self.branch_gate_proj(x).float()).transpose(1, 2).unsqueeze(-1)
            attn_out = block_sparse_gqa_attention(
                q,
                k_attn,
                v_attn,
                block_size=self.sparse_block_size,
                local_window=self.sparse_local_window,
                top_k_blocks=self.sparse_top_k,
                dropout_p=self.dropout if self.training and not disable_dropout else 0.0,
                doc_ids=doc_ids if kv_cache is None else None,
                q_offset=q_offset,
                block_scorer=self.block_scorer,
                sub_tile=self.sparse_sub_tile,
                branch_alpha=branch_alpha,
            )
            out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
            return self.o_proj(out), present_kv

        # Context dropout and auxiliary forwards can supply document IDs without a dense mask.
        if attn_mask is None and doc_ids is not None and kv_cache is None:
            same = doc_ids[:, :, None] == doc_ids[:, None, :]
            attn_mask = same.tril().unsqueeze(1)
        eff_mask = attn_mask
        use_causal = kv_cache is None and seq_len > 1 and attn_mask is None

        if self.window_size > 0 and total_k > self.window_size:
            if seq_len == 1:
                # Autoregressive step on local sliding-window layer: O(1) KV-cache even at 1M-2M context!
                k = k[:, :, -self.window_size :, :]
                v = v[:, :, -self.window_size :, :]
                present_kv = (k, v)
                eff_mask = None
                use_causal = False
            else:
                # Multi-token prefill/training beyond window_size: apply exact causal sliding-window mask
                q_pos = torch.arange(total_k - seq_len, total_k, device=x.device).unsqueeze(1)
                k_pos = torch.arange(total_k, device=x.device).unsqueeze(0)
                dist = q_pos - k_pos
                sw_bool = ((dist >= 0) & (dist < self.window_size)).unsqueeze(0).unsqueeze(0)
                if eff_mask is not None:
                    if eff_mask.dtype == torch.bool:
                        eff_mask = eff_mask & sw_bool
                    else:
                        eff_mask = eff_mask.masked_fill(~sw_bool, -1e4)
                elif x.device.type == "npu":
                    eff_mask = torch.zeros(sw_bool.shape, device=x.device, dtype=x.dtype).masked_fill(~sw_bool, -1e4)
                else:
                    eff_mask = sw_bool
                use_causal = False
                present_kv = (k[:, :, -self.window_size :, :], v[:, :, -self.window_size :, :])
        else:
            present_kv = (k, v)

        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn = k
            v_attn = v

        if eff_mask is None and use_causal and x.device.type == "npu":
            # Avoid CANN 8.0 is_causal=True -inf mask tripping 910A FP16 hardware overflow flags
            causal = torch.tril(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool))
            eff_mask = torch.zeros((1, 1, seq_len, seq_len), device=x.device, dtype=q.dtype).masked_fill(
                ~causal.unsqueeze(0).unsqueeze(0), -1e4
            )
            use_causal = False

        if eff_mask is not None and eff_mask.is_floating_point() and eff_mask.dtype != q.dtype:
            eff_mask = eff_mask.to(dtype=q.dtype)

        # Native PyTorch SDPA automatically dispatches FlashAttention / cuDNN on CUDA.
        # When packed training passes a block-diagonal document-isolation mask, eff_mask
        # already encodes causality + same-document boundaries so unrelated docs never bleed.
        attn_out = F.scaled_dot_product_attention(
            q,
            k_attn,
            v_attn,
            attn_mask=eff_mask,
            dropout_p=self.dropout if self.training and not disable_dropout else 0.0,
            is_causal=use_causal,
        )
        out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(out), present_kv


class SwiGLUMicroExpert(nn.Module):
    """Zero-forgetting progressive low-rank SwiGLU micro-expert with cosine topic routing.

    At birth, ``up.weight`` is initialized to exact zeros so attaching any number of new
    experts produces bit-for-bit identical logits to the base model (zero forgetting).
    Previously grown experts can be frozen while newly spawned experts absorb a new
    persona, skill, or document domain.
    """

    def __init__(
        self,
        d_model: int,
        rank: int,
        *,
        label: str = "",
        created_at: float | None = None,
        frozen: bool = False,
        routing_dim: int | None = None,
        learnable_gate: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.rank = max(4, int(rank))
        self.label = str(label or "")[:128]
        self.created_at = float(time.time() if created_at is None else created_at)
        self.frozen = bool(frozen)
        self.learnable_gate = bool(learnable_gate)

        self.down = nn.Linear(self.d_model, self.rank, bias=False)
        self.gate = nn.Linear(self.d_model, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.d_model, bias=False)
        if self.learnable_gate:
            self.gate_scale = nn.Parameter(torch.tensor(6.0, dtype=torch.float32))
            self.gate_bias = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        else:
            self.gate_scale = None
            self.gate_bias = None
        self.register_buffer("centroid", torch.zeros(self.d_model, dtype=torch.float32))
        self.routing_dim: int = (
            max(1, min(self.d_model, int(routing_dim))) if routing_dim is not None else self.d_model
        )

        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.normal_(self.gate.weight, std=0.02)
        nn.init.zeros_(self.up.weight)  # Exact zero perturbation at birth
        if self.frozen:
            self.set_frozen(True)

    def _apply(self, fn: Any, recurse: bool = True) -> SwiGLUMicroExpert:
        # New experts are routed with FP32 centroids. Restoring them at
        # projection precision changes the gate and can flip a prediction.
        centroid = self.centroid
        super()._apply(fn, recurse=recurse)
        if not centroid.is_meta and self.centroid.dtype in (torch.bfloat16, torch.float16):
            self.centroid = centroid.to(device=self.centroid.device, dtype=torch.float32)
        return self

    def set_frozen(self, frozen: bool) -> None:
        self.frozen = bool(frozen)
        for p in self.parameters():
            p.requires_grad = not self.frozen

    @torch.no_grad()
    def set_centroid(self, vector: torch.Tensor) -> None:
        vec = vector.detach().to(device=self.centroid.device, dtype=torch.float32).reshape(-1)
        if vec.numel() > self.d_model or vec.numel() == 0:
            raise ValueError(f"centroid must have 1..{self.d_model} elements, got {vec.numel()}")
        norm = float(vec.norm().item())
        self.centroid.zero_()
        self.routing_dim = int(vec.numel())
        if norm > 1e-6:
            self.centroid[: self.routing_dim].copy_(vec / norm)

    def export_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "rank": self.rank,
            "label": self.label,
            "created_at": self.created_at,
            "frozen": self.frozen,
        }
        if int(getattr(self, "routing_dim", self.d_model)) != self.d_model:
            spec["routing_dim"] = int(self.routing_dim)
        if getattr(self, "learnable_gate", False):
            spec["learnable_gate"] = True
        return spec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.silu(self.down(x)) * self.gate(x))


class SwiGLU(nn.Module):
    def __init__(self, config: NeuralBrainConfig) -> None:
        super().__init__()
        hidden = config.ffn_hidden
        self.d_model = int(config.d_model)
        self.w1 = nn.Linear(config.d_model, hidden, bias=False)
        self.w3 = nn.Linear(config.d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, config.d_model, bias=False)
        # Progressive routing micro-experts: empty by default -> zero state_dict overhead
        # and 100% strict=True compatibility with v4.2/v4.3/v4.4 checkpoints.
        self.micro_experts = nn.ModuleList()
        self.top_k_experts = 2
        self.routing_decay = float(getattr(config, "micro_expert_routing_decay", 1.0))
        self.learnable_micro_expert_gate = bool(getattr(config, "learnable_micro_expert_gate", False))

        nn.init.normal_(self.w1.weight, std=0.02)
        nn.init.normal_(self.w3.weight, std=0.02)
        nn.init.normal_(self.w2.weight, std=0.02 / max(1.0, (2.0 * config.n_layers) ** 0.5))

    @torch.no_grad()
    def spawn_micro_expert(
        self,
        rank: int | None = None,
        *,
        label: str = "",
        centroid: torch.Tensor | None = None,
        freeze_existing: bool = True,
        created_at: float | None = None,
        frozen: bool = False,
        routing_dim: int | None = None,
        learnable_gate: bool | None = None,
    ) -> SwiGLUMicroExpert:
        if freeze_existing:
            for existing in self.micro_experts:
                existing.set_frozen(True)
        eff_rank = int(rank) if rank is not None else min(64, max(8, self.d_model // 16))
        eff_lg = self.learnable_micro_expert_gate if learnable_gate is None else bool(learnable_gate)
        dev = self.w1.weight.device
        dt = self.w1.weight.dtype
        expert = SwiGLUMicroExpert(
            self.d_model,
            eff_rank,
            label=label,
            created_at=created_at,
            frozen=frozen,
            routing_dim=routing_dim,
            learnable_gate=eff_lg,
        ).to(device=dev, dtype=dt)
        expert.centroid = expert.centroid.to(device=dev, dtype=torch.float32)
        if centroid is not None:
            expert.set_centroid(centroid)
        self.micro_experts.append(expert)
        return expert

    def micro_expert_param_count(self) -> int:
        return sum(p.numel() for exp in self.micro_experts for p in exp.parameters())

    @staticmethod
    def _ema_segment(
        x_seg: torch.Tensor,
        decay: float,
        *,
        init_sum: torch.Tensor | None = None,
        init_w: float | torch.Tensor = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal bias-corrected EMA over (B, T, D) via truncated exponential conv1d (exact up to 1e-7)."""
        bsz, seq_len, dim = x_seg.shape
        dev = x_seg.device
        if seq_len == 1 and init_sum is not None:
            w_prev = (
                init_w.to(device=dev, dtype=torch.float32)
                if isinstance(init_w, torch.Tensor)
                else torch.full((bsz, 1, 1), float(init_w), device=dev, dtype=torch.float32)
            )
            s_new = decay * init_sum.to(device=dev, dtype=torch.float32) + x_seg
            w_new = decay * w_prev + 1.0
            return s_new / w_new.clamp(min=1e-6), s_new[:, -1:, :].detach(), w_new[:, -1:, :].detach()

        if decay <= 1e-6:
            k_len = 1
        else:
            k_len = min(seq_len, max(1, int(math.ceil(math.log(1e-7) / math.log(decay)))))
        exps = torch.pow(
            torch.full((k_len,), decay, device=dev, dtype=torch.float32),
            torch.arange(k_len - 1, -1, -1, device=dev, dtype=torch.float32),
        )
        u = x_seg.transpose(1, 2)  # (B, D, T)
        if k_len > 1:
            u_pad = F.pad(u, (k_len - 1, 0))
            kernel = exps.view(1, 1, k_len).expand(dim, 1, k_len)
            s_out = F.conv1d(u_pad, kernel, groups=dim).transpose(1, 2)
            ones_pad = F.pad(torch.ones((1, 1, seq_len), device=dev, dtype=torch.float32), (k_len - 1, 0))
            w_out = F.conv1d(ones_pad, exps.view(1, 1, k_len)).view(1, seq_len, 1).expand(bsz, -1, -1)
        else:
            s_out = x_seg
            w_out = torch.ones((bsz, seq_len, 1), device=dev, dtype=torch.float32)

        has_init = init_sum is not None and (
            (isinstance(init_w, torch.Tensor) and bool((init_w > 0).any()))
            or (not isinstance(init_w, torch.Tensor) and float(init_w) > 0.0)
        )
        if has_init:
            assert init_sum is not None
            w_prev = (
                init_w.to(device=dev, dtype=torch.float32)
                if isinstance(init_w, torch.Tensor)
                else torch.full((bsz, 1, 1), float(init_w), device=dev, dtype=torch.float32)
            )
            t_pow = torch.pow(
                torch.full((seq_len,), decay, device=dev, dtype=torch.float32),
                torch.arange(1, seq_len + 1, device=dev, dtype=torch.float32),
            ).view(1, seq_len, 1)
            s_out = s_out + init_sum.to(device=dev, dtype=torch.float32) * t_pow
            w_out = w_out + w_prev * t_pow

        return s_out / w_out.clamp(min=1e-6), s_out[:, -1:, :].detach(), w_out[:, -1:, :].detach()

    @staticmethod
    def _causal_prefix_mean(
        x: torch.Tensor,
        *,
        prefix_state: tuple[torch.Tensor, int | float | torch.Tensor] | None = None,
        doc_ids: torch.Tensor | None = None,
        decay: float = 1.0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, int | float | torch.Tensor]]:
        """Compute strictly causal prefix mean or bias-corrected EMA (B, T, D) in FP32."""
        bsz, seq_len, _ = x.shape
        x_f = x.float()
        eff_decay = float(decay)
        use_ema = 0.0 < eff_decay < (1.0 - 1e-7)

        if doc_ids is not None and prefix_state is None and seq_len > 1:
            if bool((doc_ids[:, -1] != doc_ids[:, 0]).any()):
                q_rows: list[torch.Tensor] = []
                last_sums: list[torch.Tensor] = []
                last_ws: list[torch.Tensor] = []
                for b in range(bsz):
                    row_x = x_f[b]
                    row_d = doc_ids[b]
                    q_b = torch.empty_like(row_x)
                    start = 0
                    while start < seq_len:
                        d_val = row_d[start]
                        end = start + 1
                        while end < seq_len and row_d[end] == d_val:
                            end += 1
                        seg = row_x[start:end]
                        if use_ema:
                            seg_mean, s_last, w_last = SwiGLU._ema_segment(seg.unsqueeze(0), eff_decay)
                            q_b[start:end] = seg_mean[0]
                            if end == seq_len:
                                last_sums.append(s_last)
                                last_ws.append(w_last)
                        else:
                            seg_steps = torch.arange(
                                1, end - start + 1, device=x.device, dtype=torch.float32
                            ).unsqueeze(-1)
                            seg_sum = seg.cumsum(dim=0)
                            q_b[start:end] = seg_sum / seg_steps
                            if end == seq_len:
                                last_sums.append(seg_sum[-1:].unsqueeze(0))
                        start = end
                    q_rows.append(q_b)
                if use_ema:
                    return torch.stack(q_rows, dim=0), (torch.cat(last_sums, dim=0), torch.cat(last_ws, dim=0))
                return torch.stack(q_rows, dim=0), (torch.cat(last_sums, dim=0).detach(), seq_len)

        if use_ema:
            init_s = prefix_state[0] if prefix_state is not None else None
            init_w: float | torch.Tensor = prefix_state[1] if prefix_state is not None else 0.0
            mean_ema, s_last, w_last = SwiGLU._ema_segment(x_f, eff_decay, init_sum=init_s, init_w=init_w)
            return mean_ema, (s_last, w_last)

        if prefix_state is not None:
            prev_sum, prev_cnt = prefix_state
            prev_c = float(prev_cnt.mean().item()) if isinstance(prev_cnt, torch.Tensor) else float(prev_cnt)
            running_sum = prev_sum.to(device=x.device, dtype=torch.float32) + x_f.cumsum(dim=1)
            steps = torch.arange(1, seq_len + 1, device=x.device, dtype=torch.float32).view(1, seq_len, 1) + prev_c
            new_cnt: int | float = int(prev_c) + seq_len
        else:
            running_sum = x_f.cumsum(dim=1)
            steps = torch.arange(1, seq_len + 1, device=x.device, dtype=torch.float32).view(1, seq_len, 1)
            new_cnt = seq_len

        return running_sum / steps, (running_sum[:, -1:, :].detach(), new_cnt)

    @staticmethod
    def _causal_prefix_query(
        x: torch.Tensor,
        *,
        prefix_state: tuple[torch.Tensor, int | float | torch.Tensor] | None = None,
        doc_ids: torch.Tensor | None = None,
        decay: float = 1.0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, int | float | torch.Tensor]]:
        """Compute strictly causal unit-normalized prefix mean or EMA queries (B, T, D)."""
        mean_h, new_prefix = SwiGLU._causal_prefix_mean(
            x, prefix_state=prefix_state, doc_ids=doc_ids, decay=decay
        )
        return F.normalize(mean_h, p=2.0, dim=-1, eps=1e-6), new_prefix

    @staticmethod
    def _compute_expert_gates(
        x: torch.Tensor,
        experts: nn.ModuleList,
        *,
        prefix_state: tuple[torch.Tensor, int | float | torch.Tensor] | None = None,
        doc_ids: torch.Tensor | None = None,
        semantic_head: SemanticHead | None = None,
        decay: float = 1.0,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, int | float | torch.Tensor]]:
        """Compute strictly causal non-competing per-expert gates in hidden or isotropic SemanticHead space."""
        mean_h, new_prefix = SwiGLU._causal_prefix_mean(
            x, prefix_state=prefix_state, doc_ids=doc_ids, decay=decay
        )
        q_hid = F.normalize(mean_h, p=2.0, dim=-1, eps=1e-6)
        r_dims = [int(getattr(exp, "routing_dim", exp.d_model)) for exp in experts]
        sem_dim = int(semantic_head.out_dim) if semantic_head is not None else -1
        use_sem = semantic_head is not None and any(rd == sem_dim for rd in r_dims)
        q_sem = semantic_head(mean_h) if use_sem else None

        centroids = torch.stack([exp.centroid.float() for exp in experts], dim=0)  # (E, d_model)
        c_norms = centroids.norm(dim=-1)  # (E,)
        if not use_sem and all(rd == int(x.shape[-1]) for rd in r_dims):
            sims = torch.matmul(q_hid, centroids.transpose(0, 1))
        else:
            sim_cols: list[torch.Tensor] = []
            for idx_e, rd in enumerate(r_dims):
                if q_sem is not None and rd == sem_dim:
                    sim_cols.append(torch.matmul(q_sem, centroids[idx_e, :sem_dim]))
                elif rd == int(x.shape[-1]):
                    sim_cols.append(torch.matmul(q_hid, centroids[idx_e]))
                else:
                    q_sub = F.normalize(mean_h[..., :rd], p=2.0, dim=-1, eps=1e-6)
                    sim_cols.append(torch.matmul(q_sub, centroids[idx_e, :rd]))
            sims = torch.stack(sim_cols, dim=-1)

        uninit = c_norms <= 1e-6
        has_learnable = any(getattr(exp, "gate_scale", None) is not None for exp in experts)
        if has_learnable:
            scale_list: list[torch.Tensor] = []
            bias_list: list[torch.Tensor] = []
            for exp in experts:
                gs = getattr(exp, "gate_scale", None)
                gb = getattr(exp, "gate_bias", None)
                if gs is not None and gb is not None:
                    scale_list.append(gs.to(device=sims.device, dtype=torch.float32).clamp(1.0, 20.0))
                    bias_list.append(gb.to(device=sims.device, dtype=torch.float32).clamp(-0.5, 0.9))
                else:
                    scale_list.append(torch.tensor(6.0, device=sims.device, dtype=torch.float32))
                    bias_list.append(torch.tensor(0.25, device=sims.device, dtype=torch.float32))
            scales = torch.stack(scale_list).view(1, 1, -1)
            biases = torch.stack(bias_list).view(1, 1, -1)
            gates = torch.sigmoid(scales * (sims - biases))
        else:
            gates = torch.sigmoid(6.0 * (sims - 0.25))
        gates = torch.where(sims > 0.0, gates, torch.zeros_like(gates))
        if bool(uninit.any()):
            gates = torch.where(uninit.view(1, 1, -1), torch.full_like(gates, 0.5), gates)
        return gates.to(dtype=out_dtype), new_prefix

    def forward(
        self,
        x: torch.Tensor,
        *,
        prefix_state: tuple[torch.Tensor, int] | None = None,
        doc_ids: torch.Tensor | None = None,
        return_prefix: bool = False,
        semantic_head: SemanticHead | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, int] | None]:
        base = self.w2(F.silu(self.w1(x)) * self.w3(x))
        n_exp = len(self.micro_experts)
        if n_exp == 0:
            return (base, None) if return_prefix else base

        gates, new_prefix = self._compute_expert_gates(
            x,
            self.micro_experts,
            prefix_state=prefix_state,
            doc_ids=doc_ids,
            semantic_head=semantic_head,
            decay=self.routing_decay,
            out_dtype=base.dtype,
        )
        delta = _fused_micro_experts_forward(x, self.micro_experts, gates)
        out = base + delta
        return (out, new_prefix) if return_prefix else out


class AffectEncoder(nn.Module):
    """Maps continuous 4D Homeostasis state [energy, boredom, valence, social_drive] to d_model."""

    def __init__(self, affect_dim: int, d_model: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(affect_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        for mod in self.net:
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, std=0.02)
                nn.init.zeros_(mod.bias)

    def forward(self, affect: torch.Tensor) -> torch.Tensor:
        return self.net(affect)


class AdharaBlock(nn.Module):
    """Cognitive layer: Adhara2 (Attn + Titans MLP) or Adhara2.5 (O(L) Gated DeltaNet / Sparse GQA)."""

    def __init__(self, config: NeuralBrainConfig, *, layer_idx: int = 0) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_linear = config.is_linear_layer(self.layer_idx)
        self.is_v25_hybrid = int(config.linear_attn_ratio) > 0
        self.has_affect = int(config.affect_embed_dim) > 0

        self.norm1 = RMSNorm(config.d_model, eps=config.norm_eps)
        if self.is_linear:
            self.attn: CausalSelfAttention | None = None
            self.norm2: RMSNorm | None = None
            self.memory: NeuralLongTermMemory | GatedDeltaNetLayer | None = GatedDeltaNetLayer(
                config, layer_idx=self.layer_idx
            )
        elif self.is_v25_hybrid:
            self.attn = CausalSelfAttention(config, layer_idx=self.layer_idx)
            self.norm2 = None
            self.memory = None
        else:
            self.attn = CausalSelfAttention(config, layer_idx=self.layer_idx)
            self.norm2 = RMSNorm(config.d_model, eps=config.norm_eps)
            self.memory = NeuralLongTermMemory(config)

        self.norm3 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn: SwiGLU | SparseMoESwiGLU = (
            SparseMoESwiGLU(config) if int(config.moe_num_experts) > 0 else SwiGLU(config)
        )

        # AdaLN modulation driven by continuous latent embedding (optional: skipped when affect_dim == 0)
        if self.has_affect:
            n_mod = 4 if self.is_v25_hybrid else 6
            self.affect_mod: nn.Linear | None = nn.Linear(config.affect_embed_dim, n_mod * config.d_model, bias=True)
            nn.init.normal_(self.affect_mod.weight, std=0.01)
            nn.init.zeros_(self.affect_mod.bias)
        else:
            self.affect_mod = None

        # Optional Generation-Invariant Canonical Soul Bus sideband slot (skipped when soul_bus_dim == 0)
        bus_slot_id = config.soul_bus_slot_map().get(self.layer_idx)
        if bus_slot_id is not None and int(config.soul_bus_dim) > 0:
            self.soul_bus: CanonicalSoulBusSlot | None = CanonicalSoulBusSlot(
                bus_slot_id,
                config.d_model,
                int(config.soul_bus_dim),
                eps=config.norm_eps,
                enable_bus_memory=bool(getattr(config, "soul_bus_memory", False)),
            )
        else:
            self.soul_bus = None

    @staticmethod
    def _modulate(h: torch.Tensor, shift: torch.Tensor | None, scale: torch.Tensor | None) -> torch.Tensor:
        if shift is None or scale is None:
            return h
        return h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def _memory_input(
        self,
        x: torch.Tensor,
        affect_emb: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        disable_dropout: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor]]:
        if self.affect_mod is not None and affect_emb is not None:
            shift1, scale1, shift2, scale2, shift3, scale3 = self.affect_mod(affect_emb).chunk(6, dim=-1)
        else:
            shift1 = scale1 = shift2 = scale2 = shift3 = scale3 = None
        h1 = self._modulate(self.norm1(x), shift1, scale1)
        assert self.attn is not None and self.norm2 is not None
        attn_out, present_kv = self.attn(
            h1,
            cos,
            sin,
            kv_cache=kv_cache,
            attn_mask=attn_mask,
            doc_ids=doc_ids,
            disable_dropout=disable_dropout,
        )
        x = x + attn_out
        h2 = self._modulate(self.norm2(x), shift2, scale2)
        return x, h2, shift3, scale3, present_kv

    def _memory_residual(
        self,
        x: torch.Tensor,
        mem_out: torch.Tensor,
        shift: torch.Tensor | None,
        scale: torch.Tensor | None,
        *,
        ffn_prefix: tuple[torch.Tensor, int] | None = None,
        doc_ids: torch.Tensor | None = None,
        return_prefix: bool = False,
        semantic_head: SemanticHead | None = None,
        ffn_input_capture: dict[int, torch.Tensor] | None = None,
        capture_layer_idx: int = -1,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, int] | None]:
        x = x + mem_out
        h3 = self._modulate(self.norm3(x), shift, scale)
        if ffn_input_capture is not None and capture_layer_idx >= 0:
            ffn_input_capture[capture_layer_idx] = h3
        if return_prefix:
            ffn_out, new_ffn_prefix = self.ffn(
                h3, prefix_state=ffn_prefix, doc_ids=doc_ids, return_prefix=True, semantic_head=semantic_head
            )
            return x + ffn_out, new_ffn_prefix
        return x + self.ffn(
            h3, prefix_state=ffn_prefix, doc_ids=doc_ids, return_prefix=False, semantic_head=semantic_head
        )

    def _apply_soul_bus(
        self,
        x: torch.Tensor,
        *,
        bus_prefix: tuple[torch.Tensor, int] | None = None,
        doc_ids: torch.Tensor | None = None,
        bus_perturbation: torch.Tensor | None = None,
        bus_capture_out: dict[int, torch.Tensor] | None = None,
        use_bus_memory: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, int] | None]:
        if self.soul_bus is None:
            return x, None
        want_bus = bus_capture_out is not None
        delta_h, new_bus_prefix, z = self.soul_bus(
            x,
            prefix_state=bus_prefix,
            doc_ids=doc_ids,
            bus_perturbation=bus_perturbation,
            return_bus=want_bus,
            use_bus_memory=use_bus_memory,
        )
        if want_bus and z is not None:
            bus_capture_out[self.soul_bus.slot_id] = z
        if delta_h is not None:
            x = x + delta_h
        return x, new_bus_prefix

    def forward(
        self,
        x: torch.Tensor,
        affect: torch.Tensor | None,
        affect_emb: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        use_live_memory: bool = False,
        kv_cache: tuple[Any, ...] | None = None,
        attn_mask: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        bus_perturbation: torch.Tensor | None = None,
        bus_capture_out: dict[int, torch.Tensor] | None = None,
        use_bus_memory: bool = False,
        semantic_head: SemanticHead | None = None,
        ffn_input_capture: dict[int, torch.Tensor] | None = None,
        capture_layer_idx: int = -1,
        carry_same_doc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[Any, ...]]:
        if self.is_linear:
            assert isinstance(self.memory, GatedDeltaNetLayer)
            if self.affect_mod is not None and affect_emb is not None:
                shift1, scale1, shift3, scale3 = self.affect_mod(affect_emb).chunk(4, dim=-1)
            else:
                shift1 = scale1 = shift3 = scale3 = None
            if kv_cache is not None and len(kv_cache) >= 4 and kv_cache[0] == "delta":
                delta_state: tuple[torch.Tensor, torch.Tensor | None] | None = (kv_cache[1], kv_cache[2])
                if carry_same_doc is not None:
                    # The prior is only unsharded while this block is running under FSDP.
                    prior = self.memory.S_init.to(kv_cache[1]).unsqueeze(0)
                    delta_state = (torch.where(carry_same_doc, kv_cache[1], prior), kv_cache[2])
                prev_seen = int(kv_cache[3])
                ffn_prefix = kv_cache[4] if len(kv_cache) > 4 else None
                bus_prefix = kv_cache[5] if len(kv_cache) > 5 else None
            else:
                delta_state = None
                prev_seen = 0
                ffn_prefix = None
                bus_prefix = None
            h1 = self._modulate(self.norm1(x), shift1, scale1)
            mem_out, mem_surprise, (s_next, conv_next) = self.memory(
                h1,
                affect,
                use_live_memory=use_live_memory,
                state=delta_state,
                doc_ids=doc_ids,
            )
            x, new_ffn_prefix = self._memory_residual(
                x,
                mem_out,
                shift3,
                scale3,
                ffn_prefix=ffn_prefix,
                doc_ids=doc_ids,
                return_prefix=True,
                semantic_head=semantic_head,
                ffn_input_capture=ffn_input_capture,
                capture_layer_idx=capture_layer_idx,
            )
            x, new_bus_prefix = self._apply_soul_bus(
                x,
                bus_prefix=bus_prefix,
                doc_ids=doc_ids,
                bus_perturbation=bus_perturbation,
                bus_capture_out=bus_capture_out,
                use_bus_memory=use_bus_memory,
            )
            new_seen = prev_seen + int(x.shape[1])
            if new_bus_prefix is not None:
                return x, mem_surprise, ("delta", s_next, conv_next, new_seen, new_ffn_prefix, new_bus_prefix)
            return x, mem_surprise, ("delta", s_next, conv_next, new_seen, new_ffn_prefix)

        if self.is_v25_hybrid:
            assert self.attn is not None
            if self.affect_mod is not None and affect_emb is not None:
                shift1, scale1, shift3, scale3 = self.affect_mod(affect_emb).chunk(4, dim=-1)
            else:
                shift1 = scale1 = shift3 = scale3 = None
            attn_kv = (kv_cache[0], kv_cache[1]) if (kv_cache is not None and len(kv_cache) >= 2) else None
            ffn_prefix = kv_cache[2] if (kv_cache is not None and len(kv_cache) > 2) else None
            bus_prefix = kv_cache[3] if (kv_cache is not None and len(kv_cache) > 3) else None
            h1 = self._modulate(self.norm1(x), shift1, scale1)
            attn_out, present_kv = self.attn(
                h1, cos, sin, kv_cache=attn_kv, attn_mask=attn_mask, doc_ids=doc_ids
            )
            x, new_ffn_prefix = self._memory_residual(
                x,
                attn_out,
                shift3,
                scale3,
                ffn_prefix=ffn_prefix,
                doc_ids=doc_ids,
                return_prefix=True,
                semantic_head=semantic_head,
                ffn_input_capture=ffn_input_capture,
                capture_layer_idx=capture_layer_idx,
            )
            x, new_bus_prefix = self._apply_soul_bus(
                x,
                bus_prefix=bus_prefix,
                doc_ids=doc_ids,
                bus_perturbation=bus_perturbation,
                bus_capture_out=bus_capture_out,
                use_bus_memory=use_bus_memory,
            )
            zero_surp = torch.zeros((), device=x.device, dtype=torch.float32)
            if new_bus_prefix is not None:
                full_kv: tuple[Any, ...] = (present_kv[0], present_kv[1], new_ffn_prefix, new_bus_prefix)
            elif new_ffn_prefix is not None:
                full_kv = (present_kv[0], present_kv[1], new_ffn_prefix)
            else:
                full_kv = present_kv
            return x, zero_surp, full_kv

        # Legacy Adhara2 block: Attention + Titans NeuralLongTermMemory + SwiGLU
        assert isinstance(self.memory, NeuralLongTermMemory)
        attn_kv = (kv_cache[0], kv_cache[1]) if kv_cache is not None else None
        ffn_prefix = kv_cache[2] if (kv_cache is not None and len(kv_cache) > 2) else None
        mem_prefix = kv_cache[3] if (kv_cache is not None and len(kv_cache) > 3) else None
        bus_prefix = kv_cache[4] if (kv_cache is not None and len(kv_cache) > 4) else None
        x, h2, shift3, scale3, present_kv = self._memory_input(
            x, affect_emb, cos, sin, kv_cache=attn_kv, attn_mask=attn_mask, doc_ids=doc_ids
        )
        mem_out, mem_surprise, new_mem_prefix = self.memory(
            h2,
            affect,
            use_live_memory=use_live_memory,
            doc_ids=doc_ids,
            bank_prefix_state=mem_prefix,
            return_prefix=True,
        )
        x, new_ffn_prefix = self._memory_residual(
            x,
            mem_out,
            shift3,
            scale3,
            ffn_prefix=ffn_prefix,
            doc_ids=doc_ids,
            return_prefix=True,
            semantic_head=semantic_head,
            ffn_input_capture=ffn_input_capture,
            capture_layer_idx=capture_layer_idx,
        )
        x, new_bus_prefix = self._apply_soul_bus(
            x,
            bus_prefix=bus_prefix,
            doc_ids=doc_ids,
            bus_perturbation=bus_perturbation,
            bus_capture_out=bus_capture_out,
            use_bus_memory=use_bus_memory,
        )
        if new_bus_prefix is not None:
            full_kv = (present_kv[0], present_kv[1], new_ffn_prefix, new_mem_prefix, new_bus_prefix)
        elif new_ffn_prefix is not None or new_mem_prefix is not None:
            full_kv = (present_kv[0], present_kv[1], new_ffn_prefix, new_mem_prefix)
        else:
            full_kv = present_kv
        return x, mem_surprise, full_kv

    def recall_step(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        affect: torch.Tensor | None,
        affect_emb: torch.Tensor | None,
        state: tuple[torch.Tensor, ...] | None,
        *,
        write: bool,
    ) -> tuple[torch.Tensor, ...]:
        """Apply one message to this layer and return its updated episode state."""
        bsz = x.shape[0]
        aff_exp = affect.expand(bsz, -1) if affect is not None else None
        emb_exp = affect_emb.expand(bsz, -1) if affect_emb is not None else None
        if self.is_linear:
            assert isinstance(self.memory, GatedDeltaNetLayer)
            if self.affect_mod is not None and emb_exp is not None:
                shift1, scale1, shift3, scale3 = self.affect_mod(emb_exp).chunk(4, dim=-1)
            else:
                shift1 = scale1 = shift3 = scale3 = None
            h1 = self._modulate(self.norm1(x), shift1, scale1)
            mem_out, new_state = self.memory.episode_step(h1, aff_exp, state, write=write, steps=1)
            return (self._memory_residual(x, mem_out, shift3, scale3), *new_state)
        if self.is_v25_hybrid:
            assert self.attn is not None
            if self.affect_mod is not None and emb_exp is not None:
                shift1, scale1, shift3, scale3 = self.affect_mod(emb_exp).chunk(4, dim=-1)
            else:
                shift1 = scale1 = shift3 = scale3 = None
            h1 = self._modulate(self.norm1(x), shift1, scale1)
            attn_out, _ = self.attn(h1, cos, sin, disable_dropout=True)
            return (self._memory_residual(x, attn_out, shift3, scale3),)
        assert isinstance(self.memory, NeuralLongTermMemory)
        x, h2, shift3, scale3, _ = self._memory_input(
            x, emb_exp, cos, sin, disable_dropout=True
        )
        mem_out, state = self.memory.episode_step(
            h2, aff_exp, state, write=write, steps=3
        )
        return (self._memory_residual(x, mem_out, shift3, scale3), *state)

    @torch.no_grad()
    def memorize_step(
        self,
        x: torch.Tensor,
        affect: torch.Tensor | None,
        affect_emb: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        steps: int = 3,
        reward_scale: float = 1.0,
        allow_grow: bool = False,
        growth_drift_threshold: float = 1.35,
        growth_surprise_threshold: float = 0.25,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        """Forward through this block and update live VRAM fast weights when present."""
        if self.is_linear:
            assert isinstance(self.memory, GatedDeltaNetLayer)
            if self.affect_mod is not None and affect_emb is not None:
                shift1, scale1, shift3, scale3 = self.affect_mod(affect_emb).chunk(4, dim=-1)
            else:
                shift1 = scale1 = shift3 = scale3 = None
            h1 = self._modulate(self.norm1(x), shift1, scale1)
            stats = self.memory.memorize_online(
                h1,
                affect,
                steps=steps,
                reward_scale=reward_scale,
                allow_grow=allow_grow,
                growth_drift_threshold=growth_drift_threshold,
                growth_surprise_threshold=growth_surprise_threshold,
            )
            mem_out, _, _ = self.memory(h1, affect, use_live_memory=True)
            return self._memory_residual(x, mem_out, shift3, scale3), stats
        if self.is_v25_hybrid:
            assert self.attn is not None
            if self.affect_mod is not None and affect_emb is not None:
                shift1, scale1, shift3, scale3 = self.affect_mod(affect_emb).chunk(4, dim=-1)
            else:
                shift1 = scale1 = shift3 = scale3 = None
            h1 = self._modulate(self.norm1(x), shift1, scale1)
            attn_out, _ = self.attn(h1, cos, sin)
            return self._memory_residual(x, attn_out, shift3, scale3), None
        assert isinstance(self.memory, NeuralLongTermMemory)
        x, h2, shift3, scale3, _ = self._memory_input(x, affect_emb, cos, sin)
        stats = self.memory.memorize_online(
            h2,
            affect,
            steps=steps,
            reward_scale=reward_scale,
            allow_grow=allow_grow,
            growth_drift_threshold=growth_drift_threshold,
            growth_surprise_threshold=growth_surprise_threshold,
        )
        mem_out, _ = self.memory(h2, affect, use_live_memory=True)
        return self._memory_residual(x, mem_out, shift3, scale3), stats


class AdharaNeuralBrain(nn.Module):
    """Project Adhara v4.0 Scratch-Initialized Dynamic-Memory Neural Brain."""

    def __init__(self, config: NeuralBrainConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        if int(config.affect_dim) > 0:
            self.affect_encoder: AffectEncoder | None = AffectEncoder(config.affect_dim, config.affect_embed_dim)
        else:
            self.affect_encoder = None
        self.blocks = nn.ModuleList([AdharaBlock(config, layer_idx=idx) for idx in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Learned continuous latent state head (skipped when affect_dim == 0):
        # - Legacy 4D checkpoints: outputs [valence_delta, arousal] (dim=2) for strict state_dict compatibility
        # - v4.3 unlabeled latent state (default 16D): outputs [candidate (D), update_gate (D)] (dim=2*D)
        if int(config.affect_dim) > 0:
            affect_out_dim = 2 if int(config.affect_dim) == 4 else 2 * int(config.affect_dim)
            self.affect_head: nn.Sequential | None = nn.Sequential(
                nn.Linear(config.d_model, max(32, config.d_model // 2)),
                nn.SiLU(),
                nn.Linear(max(32, config.d_model // 2), affect_out_dim),
            )
        else:
            self.affect_head = None

        # Adhara2.5 native isotropic contrastive semantic projection head (disabled by default for v1.0.1 compat)
        if int(config.semantic_head_dim) > 0:
            self.semantic_head: SemanticHead | None = SemanticHead(
                config.d_model, int(config.semantic_head_dim), eps=config.norm_eps
            )
        else:
            self.semantic_head = None

        # Optional Universal Adaptive-Halting Latent Recurrent Reasoning Core (disabled when latent_recur_steps == 0)
        if int(config.latent_recur_steps) > 0:
            self.latent_core: LatentRecurrentCore | None = LatentRecurrentCore(config)
        else:
            self.latent_core = None

        # Optional Native PRM Process Value Head V(h_t) in (0, 1) (disabled by default for legacy compat)
        if bool(getattr(config, "enable_value_head", False)):
            self.value_head: ProcessValueHead | None = ProcessValueHead(config.d_model, eps=config.norm_eps)
        else:
            self.value_head = None

        # Optional Continuous Latent Thought Projector for lossless Coconut-style <MEM> deliberation
        if bool(getattr(config, "enable_thought_proj", False)):
            self.thought_proj: ContinuousThoughtProjector | None = ContinuousThoughtProjector(
                config.d_model, eps=config.norm_eps
            )
        else:
            self.thought_proj = None

        nn.init.normal_(self.tok_emb.weight, std=0.02)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=0.02)
        if self.affect_head is not None:
            for mod in self.affect_head:
                if isinstance(mod, nn.Linear):
                    nn.init.normal_(mod.weight, std=0.02)
                    nn.init.zeros_(mod.bias)

        # Non-persistent RoPE cache (lazily sized up to 8192 at boot so 1M/2M configs start in <1ms)
        init_rope_len = min(int(config.max_seq_len), 8192)
        cos, sin = _build_rope_cache(init_rope_len, config.head_dim, config.rope_theta, torch.device("cpu"))
        self.register_buffer("_rope_cos", cos, persistent=False)
        self.register_buffer("_rope_sin", sin, persistent=False)
        self._rope_bucket_len: int = init_rope_len

    @property
    def effective_inference_ctx_len(self) -> int:
        """Effective context window at inference (linear hybrid models extrapolate cleanly to 4x+)."""
        base = int(self.config.max_seq_len)
        if int(self.config.linear_attn_ratio) > 0:
            return max(base, min(max(base * 4, 131_072), 2_097_152))
        if base >= 2048 and float(self.config.rope_theta) >= 100_000.0:
            return max(base, min(base * 2, 2_097_152))
        return base

    def _get_rope(
        self, seq_len: int, offset: int, device: torch.device, *, update_cache: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        need = offset + seq_len
        base = int(self.config.max_seq_len)
        if need <= base:
            # Cap lazy cache allocation to max(need, min(base, 8192)) so 1M/2M configs never waste RAM on short prompts
            alloc_len = max(need, min(base, 8192))
            target_bucket = base
        elif need <= base * 2:
            alloc_len = base * 2
            target_bucket = base * 2
        elif need <= base * 4:
            alloc_len = base * 4
            target_bucket = base * 4
        else:
            alloc_len = need
            target_bucket = need
        if (
            need > self._rope_cos.shape[0]
            or target_bucket != self._rope_bucket_len
            or self._rope_cos.device != device
        ):
            cos, sin = _build_rope_cache(
                alloc_len,
                self.config.head_dim,
                self.config.rope_theta,
                device,
                trained_max_seq_len=base,
            )
            if update_cache:
                self._rope_cos = cos
                self._rope_sin = sin
                self._rope_bucket_len = target_bucket
        else:
            cos, sin = self._rope_cos, self._rope_sin
        return cos[offset:need], sin[offset:need]

    def _normalize_affect(
        self, affect: torch.Tensor | Sequence[float] | None, bsz: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor | None:
        target_dim = int(self.config.affect_dim)
        if target_dim <= 0:
            return None
        default_vec = torch.tensor(default_latent_state(target_dim), device=device, dtype=dtype)

        if affect is None:
            return default_vec.unsqueeze(0).expand(bsz, -1)
        if not isinstance(affect, torch.Tensor):
            t = torch.tensor(list(affect), device=device, dtype=dtype)
        else:
            t = affect.to(device=device, dtype=dtype)
        if t.ndim == 1:
            t = t.unsqueeze(0).expand(bsz, -1)
        if t.shape[0] != bsz:
            raise ValueError(f"affect batch size mismatch: expected {bsz}, got {t.shape[0]}")
        cur_dim = int(t.shape[-1])
        if cur_dim == target_dim:
            return t
        if cur_dim > target_dim:
            return t[:, :target_dim]
        pad = default_vec[cur_dim:target_dim].unsqueeze(0).expand(bsz, -1)
        return torch.cat([t, pad], dim=-1)

    @staticmethod
    def evolve_latent_state(
        prev_state: Sequence[float],
        predicted_head: Sequence[float],
        *,
        surprise: float = 0.0,
        interaction_signal: float = 0.5,
    ) -> list[float]:
        """Smoothly evolve unlabeled continuous latent state via learned gated transition + real surprise."""
        dim = len(prev_state)
        if dim == 0:
            return []
        if len(predicted_head) >= 2 * dim:
            cand = predicted_head[:dim]
            gates = predicted_head[dim : 2 * dim]
        else:
            cand = list(predicted_head[:dim]) + [0.0] * max(0, dim - len(predicted_head))
            gates = [0.2] * dim

        # Modulate update plasticity smoothly by genuine neural prediction surprise (higher surprise -> stronger shift)
        surprise_gain = 0.65 + 0.70 * math.tanh(max(0.0, float(surprise)) / 4.0)
        out: list[float] = []
        for i in range(dim):
            g = max(0.02, min(0.65, float(gates[i]) * surprise_gain))
            val = (1.0 - g) * float(prev_state[i]) + g * float(cand[i])
            # Gentle physiological decay toward zero resting equilibrium + subtle surprise/trust boundary cue
            if i == dim - 1:
                val = 0.75 * val + 0.25 * math.tanh(max(0.0, float(surprise)) / 3.5)
            elif i == dim - 2:
                val = 0.80 * val + 0.20 * (2.0 * max(0.0, min(1.0, float(interaction_signal))) - 1.0)
            out.append(max(-1.0, min(1.0, val)))
        return out

    @staticmethod
    def _kv_offset(past_kv: list[Any] | None) -> int:
        if not past_kv:
            return 0
        best = 0
        for kv in past_kv:
            if kv is None:
                continue
            if isinstance(kv, tuple) and len(kv) >= 2 and kv[0] == "latent_core":
                continue
            if isinstance(kv, tuple) and len(kv) >= 4 and kv[0] == "delta":
                best = max(best, int(kv[3]))
            elif isinstance(kv, tuple) and len(kv) >= 1 and isinstance(kv[0], torch.Tensor):
                best = max(best, int(kv[0].shape[2]))
        return best

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        inputs_embeds: torch.Tensor | None = None,
        affect: torch.Tensor | Sequence[float] | None = None,
        targets: torch.Tensor | None = None,
        use_live_memory: bool = False,
        past_kv: list[Any] | None = None,
        return_hidden: bool = False,
        return_values: bool = False,
        isolate_documents: bool = True,
        recall_writes: tuple[torch.Tensor, ...] | None = None,
        position_offset: int | None = None,
        logits_tail: int = 0,
        capture_bus: bool = False,
        bus_perturbations: dict[int, torch.Tensor] | None = None,
        use_bus_memory: bool = False,
        latent_steps: int | None = None,
        latent_min_steps: int = 1,
        context_dropout_split: int | None = None,
        contrastive_views: tuple[torch.Tensor, torch.Tensor] | None = None,
        contrastive_weight: float = 0.0,
        coconut_thought_steps: int = 0,
        coconut_suffix_ids: torch.Tensor | None = None,
        coconut_suffix_targets: torch.Tensor | None = None,
        continuous_thought_steps: int = 0,
        capture_ffn_layers: Sequence[int] | None = None,
        require_kv: bool = False,
    ) -> dict[str, Any]:
        """Run the model (discrete ``input_ids`` or continuous ``inputs_embeds``) or a recall episode.

        Supports FSDP/DDP-safe unified dispatch for ``context_dropout_split``, ``contrastive_views``,
        and Stage-2 Coconut ``coconut_suffix_ids``/``coconut_suffix_targets``, arbitrary test-time
        depth scaling via ``latent_steps`` / ``latent_min_steps``, native process-value estimation
        via ``return_values``, portable GICSB bus memory via ``use_bus_memory``, and continuous
        latent thought steps via ``inputs_embeds``.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("specify exactly one of input_ids or inputs_embeds")
        if coconut_suffix_ids is not None or coconut_suffix_targets is not None:
            if input_ids is None:
                raise ValueError("coconut suffix training requires discrete prompt input_ids")
            pref = self.forward_with_continuous_thought(
                input_ids,
                n_thought_steps=int(coconut_thought_steps),
                affect=affect,
                use_live_memory=use_live_memory,
                latent_steps=latent_steps,
                latent_min_steps=latent_min_steps,
            )
            first_logit = pref["logits"][:, -1:, :]
            if coconut_suffix_ids is not None and coconut_suffix_ids.shape[1] > 0:
                rest = self.forward(
                    coconut_suffix_ids,
                    affect=affect,
                    use_live_memory=use_live_memory,
                    past_kv=pref["present_kv"],
                    isolate_documents=False,
                    latent_steps=latent_steps,
                    latent_min_steps=latent_min_steps,
                )
                logits = torch.cat([first_logit, rest["logits"]], dim=1)
                surp = rest["memory_surprise"]
            else:
                logits = first_logit
                surp = pref["memory_surprise"]
            loss = None
            if coconut_suffix_targets is not None:
                tgt = coconut_suffix_targets[:, : logits.shape[1]]
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    tgt.reshape(-1),
                    ignore_index=PAD_ID,
                )
            return {
                "logits": logits,
                "loss": loss,
                "memory_surprise": surp,
                "thought_steps": int(coconut_thought_steps),
            }
        if (
            int(continuous_thought_steps) > 0
            and input_ids is not None
            and inputs_embeds is None
            and past_kv is None
            and targets is None
            and context_dropout_split is None
            and recall_writes is None
        ):
            return self.forward_with_continuous_thought(
                input_ids,
                affect=affect,
                n_thought_steps=int(continuous_thought_steps),
                use_live_memory=use_live_memory,
                latent_steps=latent_steps,
                latent_min_steps=latent_min_steps,
                return_values=return_values,
            )
        if context_dropout_split is not None and input_ids is not None and targets is not None:
            out = self.forward_context_dropout(
                input_ids,
                affect=affect,
                targets=targets,
                split_idx=int(context_dropout_split),
            )
            if (
                contrastive_views is not None
                and float(contrastive_weight) > 0.0
                and self.semantic_head is not None
                and out.get("loss") is not None
            ):
                c_loss = self.contrastive_loss(contrastive_views[0], contrastive_views[1])
                out["loss"] = out["loss"] + float(contrastive_weight) * c_loss
                out["contrastive_loss"] = c_loss.detach()
            return out
        if recall_writes is not None:
            if input_ids is None or use_live_memory or past_kv is not None or targets is not None:
                raise ValueError(
                    "recall_writes requires input_ids, use_live_memory=False, past_kv=None, and targets=None"
                )
            return self._forward_recall(input_ids, recall_writes, affect, return_hidden=return_hidden)
        if inputs_embeds is not None:
            if inputs_embeds.ndim != 3:
                raise ValueError(f"inputs_embeds must be 3D (B, T, D), got {tuple(inputs_embeds.shape)}")
            bsz, seq_len, _ = inputs_embeds.shape
            device = inputs_embeds.device
            x = inputs_embeds.to(dtype=self.tok_emb.weight.dtype)
        else:
            assert input_ids is not None
            if input_ids.ndim != 2:
                raise ValueError(f"input_ids must be 2D (B, T), got {tuple(input_ids.shape)}")
            bsz, seq_len = input_ids.shape
            device = input_ids.device
            x = self.tok_emb(input_ids)
        affect_t = self._normalize_affect(affect, bsz, device, x.dtype)
        affect_emb = self.affect_encoder(affect_t) if (self.affect_encoder is not None and affect_t is not None) else None

        # Global & linear layers preserve exact total token offset even when sliding-window layers trim KV!
        offset = int(position_offset) if position_offset is not None else self._kv_offset(past_kv)
        cos, sin = self._get_rope(seq_len, offset, device)

        # Document isolation across <BOS> boundaries:
        # - Adhara2.5 (linear DeltaNet + block-sparse attention): O(T) 1D doc_ids ONLY (zero O(T^2) mask!)
        # - Legacy Adhara2: exact block-diagonal causal mask for packed SDPA
        attn_mask: torch.Tensor | None = None
        doc_ids: torch.Tensor | None = None
        is_linear_or_sparse = int(self.config.linear_attn_ratio) > 0 or int(self.config.sparse_attn_block_size) > 0
        if input_ids is not None and isolate_documents and past_kv is None and seq_len > 1 and not use_live_memory:
            doc_ids = (input_ids == BOS_ID).cumsum(dim=-1)
            if not is_linear_or_sparse:
                same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
                causal = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
                bool_mask = (same_doc & causal).unsqueeze(1)
                if device.type == "npu":
                    npu_mod = getattr(torch, "npu", None)
                    mask_dtype = (
                        npu_mod.get_autocast_dtype()
                        if (
                            npu_mod is not None
                            and hasattr(npu_mod, "is_autocast_enabled")
                            and npu_mod.is_autocast_enabled()
                            and hasattr(npu_mod, "get_autocast_dtype")
                        )
                        else x.dtype
                    )
                    attn_mask = torch.zeros(bool_mask.shape, device=device, dtype=mask_dtype).masked_fill(
                        ~bool_mask, -1e4
                    )
                else:
                    attn_mask = bool_mask

        present_kv: list[Any] = []
        surprises: list[torch.Tensor] = []

        want_ffn_set = (
            {int(i) for i in capture_ffn_layers if 0 <= int(i) < len(self.blocks)}
            if capture_ffn_layers
            else set()
        )
        ffn_captures: dict[int, torch.Tensor] | None = {} if want_ffn_set else None
        use_ckpt = (
            self.gradient_checkpointing
            and self.training
            and past_kv is None
            and not use_live_memory
            and not capture_bus
            and bus_perturbations is None
            and not want_ffn_set
        )
        pinned_lc = int(getattr(self.config, "latent_core_layer_idx", -1))
        mid_layer_idx = (
            max(0, min(len(self.blocks) - 1, pinned_lc))
            if pinned_lc >= 0
            else max(0, (len(self.blocks) // 2) - 1)
        )
        latent_ponder_loss: torch.Tensor | None = None
        latent_stats: dict[str, float] | None = None
        latent_present_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        latent_past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        if past_kv is not None and len(past_kv) > len(self.blocks):
            extra_kv = past_kv[len(self.blocks)]
            if isinstance(extra_kv, tuple) and len(extra_kv) == 2 and extra_kv[0] == "latent_core":
                latent_past_kv = extra_kv[1]
        bus_states: dict[int, torch.Tensor] | None = {} if capture_bus else None
        routing_sem_head = (
            self.semantic_head
            if (bool(getattr(self.config, "unified_semantic_routing", False)) and self.semantic_head is not None)
            else None
        )
        eff_bus_mem = bool(use_bus_memory) or (bool(use_live_memory) and bool(getattr(self.config, "soul_bus_memory", False)))

        for idx, block in enumerate(self.blocks):
            layer_past = past_kv[idx] if (past_kv is not None and idx < len(past_kv)) else None
            b_pert = (
                bus_perturbations.get(block.soul_bus.slot_id)
                if (bus_perturbations is not None and block.soul_bus is not None)
                else None
            )
            if use_ckpt:
                def _run_block(
                    h_in: torch.Tensor,
                    aff_in: torch.Tensor | None,
                    aff_emb_in: torch.Tensor | None,
                    blk: AdharaBlock = block,
                ) -> tuple[torch.Tensor, torch.Tensor, tuple[Any, ...]]:
                    return blk(
                        h_in,
                        aff_in,
                        aff_emb_in,
                        cos,
                        sin,
                        use_live_memory=False,
                        kv_cache=None,
                        attn_mask=attn_mask,
                        doc_ids=doc_ids,
                        use_bus_memory=eff_bus_mem,
                        semantic_head=routing_sem_head,
                    )

                x, surp, kv = grad_checkpoint_fn(_run_block, x, affect_t, affect_emb, use_reentrant=False)
                if require_kv:
                    present_kv.append(kv)
                surprises.append(surp)
            else:
                x, surp, kv = block(
                    x,
                    affect_t,
                    affect_emb,
                    cos,
                    sin,
                    use_live_memory=use_live_memory,
                    kv_cache=layer_past,
                    attn_mask=attn_mask,
                    doc_ids=doc_ids,
                    bus_perturbation=b_pert,
                    bus_capture_out=bus_states,
                    use_bus_memory=eff_bus_mem,
                    semantic_head=routing_sem_head,
                    ffn_input_capture=ffn_captures,
                    capture_layer_idx=(idx if idx in want_ffn_set else -1),
                )
                present_kv.append(kv)
                surprises.append(surp)

            if self.latent_core is not None and idx == mid_layer_idx:
                want_latent_kv = self.latent_core.use_mixer and (not use_ckpt or require_kv)
                if want_latent_kv:
                    x, latent_ponder_loss, latent_stats, latent_present_kv = self.latent_core(
                        x,
                        cos=cos,
                        sin=sin,
                        doc_ids=doc_ids,
                        past_kv=latent_past_kv,
                        steps_override=latent_steps,
                        min_steps=latent_min_steps,
                        return_kv=True,
                    )
                else:
                    x, latent_ponder_loss, latent_stats = self.latent_core(
                        x,
                        cos=cos,
                        sin=sin,
                        doc_ids=doc_ids,
                        past_kv=None,
                        steps_override=latent_steps,
                        min_steps=latent_min_steps,
                        return_kv=False,
                        grad_checkpoint=use_ckpt,
                    )

        if latent_present_kv is not None:
            present_kv.append(("latent_core", latent_present_kv))

        h_final = self.final_norm(x)
        if targets is None and int(logits_tail) > 0 and h_final.shape[1] > int(logits_tail):
            logits = self.lm_head(h_final[:, -int(logits_tail) :, :])
        else:
            logits = self.lm_head(h_final)

        pooled = h_final[:, -1, :]
        dim = int(self.config.affect_dim)
        if self.affect_head is not None and dim > 0:
            affect_raw = self.affect_head(pooled)
            if dim == 4:
                predicted_affect: torch.Tensor | None = torch.stack(
                    [torch.tanh(affect_raw[..., 0]), torch.sigmoid(affect_raw[..., 1])], dim=-1
                )
            else:
                cand = torch.tanh(affect_raw[..., :dim])
                gate = torch.sigmoid(affect_raw[..., dim:] - 1.5)
                predicted_affect = torch.cat([cand, gate], dim=-1)
        else:
            predicted_affect = torch.zeros((bsz, 0), device=device, dtype=torch.float32)

        moe_aux_terms = [
            blk.ffn.last_aux_loss
            for blk in self.blocks
            if isinstance(blk.ffn, SparseMoESwiGLU) and blk.ffn.last_aux_loss is not None
        ]
        moe_aux_loss = torch.stack(moe_aux_terms).mean() if moe_aux_terms else None

        loss = None
        z_loss_detached: torch.Tensor | None = None
        if targets is not None:
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=PAD_ID,
            )
            loss = ce_loss
            z_w = float(getattr(self.config, "z_loss_weight", 0.0))
            if z_w > 0.0:
                valid_mask = (targets != PAD_ID).float()
                denom_z = valid_mask.sum().clamp(min=1.0)
                lse = torch.logsumexp(logits.float(), dim=-1)
                z_loss = (lse.pow(2) * valid_mask).sum() / denom_z
                loss = loss + z_w * z_loss
                z_loss_detached = z_loss.detach()
            if dim > 0 and dim != 4 and predicted_affect is not None and affect_t is not None:
                state_aux = F.mse_loss(predicted_affect[..., :dim].float(), affect_t.float())
                gate_reg = (predicted_affect[..., dim:].float() - 0.2).pow(2).mean()
                loss = loss + 0.01 * state_aux + 0.005 * gate_reg
            if moe_aux_loss is not None:
                loss = loss + moe_aux_loss
            if latent_ponder_loss is not None:
                loss = loss + latent_ponder_loss

        out: dict[str, Any] = {
            "logits": logits,
            "loss": loss,
            "memory_surprise": torch.stack(surprises).detach().mean(),
            "present_kv": present_kv,
            "predicted_affect": predicted_affect,
        }
        if z_loss_detached is not None:
            out["z_loss"] = z_loss_detached
        if moe_aux_loss is not None:
            out["moe_aux_loss"] = moe_aux_loss.detach()
        if latent_stats is not None:
            out["latent_recur_stats"] = latent_stats
            out["epistemic_uncertainty"] = latent_stats["epistemic_uncertainty"]
        if capture_bus and bus_states is not None:
            out["bus_states"] = bus_states
        if ffn_captures is not None:
            out["ffn_layer_inputs"] = ffn_captures
        if return_values and self.value_head is not None:
            p_vals, v_logits = self.value_head(h_final, return_logits=True)
            out["process_values"] = p_vals
            out["process_value_logits"] = v_logits
        if return_hidden:
            out["hidden"] = h_final
        if (
            contrastive_views is not None
            and float(contrastive_weight) > 0.0
            and self.semantic_head is not None
            and out.get("loss") is not None
        ):
            c_loss = self.contrastive_loss(contrastive_views[0], contrastive_views[1])
            out["loss"] = out["loss"] + float(contrastive_weight) * c_loss
            out["contrastive_loss"] = c_loss.detach()
        return out

    def project_thought(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project continuous hidden state (B, K, D) back into token-embedding space for latent thinking."""
        if self.thought_proj is not None:
            return self.thought_proj(hidden).to(dtype=self.tok_emb.weight.dtype)
        # Fallback normalized-identity projection matching tok_emb RMS scale when thought_proj is disabled
        hf = hidden.float()
        inv_rms = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + self.config.norm_eps)
        emb_rms = self.tok_emb.weight.detach().float().pow(2).mean(dim=-1).sqrt().mean().clamp(min=1e-3)
        return (hf * inv_rms * emb_rms).to(dtype=self.tok_emb.weight.dtype)

    def forward_with_continuous_thought(
        self,
        input_ids: torch.Tensor,
        *,
        n_thought_steps: int = 4,
        affect: torch.Tensor | Sequence[float] | None = None,
        use_live_memory: bool = False,
        latent_steps: int | None = None,
        latent_min_steps: int = 1,
        return_values: bool = False,
    ) -> dict[str, Any]:
        """Run prompt prefill followed by M differentiable continuous latent thought steps (Coconut-style).

        Intermediate thought steps stay in continuous dense vector space instead of collapsing to
        1-hot discrete tokens, updating KV-cache and DeltaNet working memory end-to-end before
        emitting the final answer logits / KV state.
        """
        out = self.forward(
            input_ids,
            affect=affect,
            use_live_memory=use_live_memory,
            isolate_documents=False,
            return_hidden=True,
            require_kv=True,
            return_values=return_values,
            latent_steps=latent_steps,
            latent_min_steps=latent_min_steps,
        )
        n_steps = max(0, int(n_thought_steps))
        thought_values: list[torch.Tensor] = []
        if return_values and "process_values" in out:
            thought_values.append(out["process_values"][:, -1])
        if n_steps == 0:
            out["thought_steps"] = 0
            out["thought_values"] = thought_values
            return out

        h_cur = out["hidden"][:, -1:, :]
        kv = out["present_kv"]
        last_out = out
        for _ in range(n_steps):
            e_thought = self.project_thought(h_cur)
            last_out = self.forward(
                inputs_embeds=e_thought,
                affect=affect,
                use_live_memory=use_live_memory,
                past_kv=kv,
                isolate_documents=False,
                return_hidden=True,
                return_values=return_values,
                latent_steps=latent_steps,
                latent_min_steps=latent_min_steps,
            )
            h_cur = last_out["hidden"][:, -1:, :]
            kv = last_out["present_kv"]
            if return_values and "process_values" in last_out:
                thought_values.append(last_out["process_values"][:, -1])

        last_out["thought_steps"] = n_steps
        last_out["thought_values"] = thought_values
        return last_out

    @torch.no_grad()
    def reason_with_search(self, prompt_ids: Sequence[int] | torch.Tensor, **kwargs: Any) -> Any:
        """System-2 multi-candidate reasoning with continuous thought, PRM backtracking, and verification."""
        from .rlvr import reason_with_search as _reason_with_search

        return _reason_with_search(self, prompt_ids, **kwargs)

    def forward_context_dropout(
        self,
        input_ids: torch.Tensor,
        *,
        affect: torch.Tensor | Sequence[float] | None = None,
        targets: torch.Tensor,
        split_idx: int | None = None,
        isolate_documents: bool = True,
    ) -> dict[str, Any]:
        """Context-Dropout training pass: write prefix into DeltaNet state S, hard-evict Attention KV, predict suffix.

        Strictly isolates packed ``<BOS>`` documents across BOTH prefix and suffix passes and resets
        carried DeltaNet states whenever ``split_idx`` crosses a document boundary, while supporting
        full activation checkpointing end-to-end.
        """
        bsz, seq_len = input_ids.shape
        if seq_len < 16 or int(self.config.linear_attn_ratio) <= 0:
            return self.forward(
                input_ids,
                affect=affect,
                targets=targets,
                use_live_memory=False,
                isolate_documents=isolate_documents,
            )
        s_idx = int(split_idx) if split_idx is not None else seq_len // 2
        s_idx = max(4, min(seq_len - 4, s_idx))

        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        device = input_ids.device
        doc_ids_full: torch.Tensor | None = None
        doc_ids_pre: torch.Tensor | None = None
        doc_ids_suf: torch.Tensor | None = None
        bridge_same: torch.Tensor | None = None
        if isolate_documents and seq_len > 1:
            doc_ids_full = (input_ids == BOS_ID).cumsum(dim=-1)
            doc_ids_pre = doc_ids_full[:, :s_idx]
            doc_ids_suf = doc_ids_full[:, s_idx:]
            bridge_same = (doc_ids_full[:, s_idx] == doc_ids_full[:, s_idx - 1]).view(bsz, 1, 1, 1)

        x1 = self.tok_emb(input_ids[:, :s_idx])
        affect_t = self._normalize_affect(affect, bsz, device, x1.dtype)
        affect_emb = self.affect_encoder(affect_t) if (self.affect_encoder is not None and affect_t is not None) else None
        cos1, sin1 = self._get_rope(s_idx, 0, device)

        saved_states: list[torch.Tensor | None] = []
        pinned_lc = int(getattr(self.config, "latent_core_layer_idx", -1))
        mid_layer_idx = (
            max(0, min(len(self.blocks) - 1, pinned_lc))
            if pinned_lc >= 0
            else max(0, (len(self.blocks) // 2) - 1)
        )
        routing_sem_head = (
            self.semantic_head
            if (bool(getattr(self.config, "unified_semantic_routing", False)) and self.semantic_head is not None)
            else None
        )
        for idx, block in enumerate(self.blocks):
            if block.is_linear:
                if use_ckpt:
                    def _prefix_linear(
                        h_in: torch.Tensor,
                        aff_in: torch.Tensor | None,
                        aff_emb_in: torch.Tensor | None,
                        blk: AdharaBlock = block,
                    ) -> tuple[torch.Tensor, torch.Tensor]:
                        h_out, _, kv_out = blk(
                            h_in,
                            aff_in,
                            aff_emb_in,
                            cos1,
                            sin1,
                            use_live_memory=False,
                            kv_cache=None,
                            doc_ids=doc_ids_pre,
                            semantic_head=routing_sem_head,
                        )
                        return h_out, kv_out[1]

                    x1, s_state = grad_checkpoint_fn(_prefix_linear, x1, affect_t, affect_emb, use_reentrant=False)
                else:
                    x1, _, kv_out = block(
                        x1,
                        affect_t,
                        affect_emb,
                        cos1,
                        sin1,
                        use_live_memory=False,
                        kv_cache=None,
                        doc_ids=doc_ids_pre,
                        semantic_head=routing_sem_head,
                    )
                    s_state = kv_out[1]
                saved_states.append(s_state)
            else:
                if use_ckpt:
                    def _prefix_attn(
                        h_in: torch.Tensor,
                        aff_in: torch.Tensor | None,
                        aff_emb_in: torch.Tensor | None,
                        blk: AdharaBlock = block,
                    ) -> torch.Tensor:
                        h_out, _, _ = blk(
                            h_in,
                            aff_in,
                            aff_emb_in,
                            cos1,
                            sin1,
                            use_live_memory=False,
                            kv_cache=None,
                            doc_ids=doc_ids_pre,
                            semantic_head=routing_sem_head,
                        )
                        return h_out

                    x1 = grad_checkpoint_fn(_prefix_attn, x1, affect_t, affect_emb, use_reentrant=False)
                else:
                    x1, _, _ = block(
                        x1,
                        affect_t,
                        affect_emb,
                        cos1,
                        sin1,
                        use_live_memory=False,
                        kv_cache=None,
                        doc_ids=doc_ids_pre,
                        semantic_head=routing_sem_head,
                    )
                saved_states.append(None)
            if self.latent_core is not None and idx == mid_layer_idx:
                x1, _, _ = self.latent_core(
                    x1, cos=cos1, sin=sin1, doc_ids=doc_ids_pre, grad_checkpoint=use_ckpt
                )
        del x1

        # Pass 2: suffix runs strictly from carried same-doc DeltaNet states S (all attention KV evicted!)
        suf_len = seq_len - s_idx
        x2 = self.tok_emb(input_ids[:, s_idx:])
        cos2, sin2 = self._get_rope(suf_len, 0, device)
        surprises: list[torch.Tensor] = []
        latent_ponder_loss: torch.Tensor | None = None
        latent_stats: dict[str, float] | None = None
        for idx, (block, s_prev) in enumerate(zip(self.blocks, saved_states)):
            if block.is_linear and s_prev is not None:
                if use_ckpt:
                    def _suffix_linear(
                        h_in: torch.Tensor,
                        aff_in: torch.Tensor | None,
                        aff_emb_in: torch.Tensor | None,
                        s_in: torch.Tensor,
                        blk: AdharaBlock = block,
                    ) -> tuple[torch.Tensor, torch.Tensor]:
                        h_out, surp_out, _ = blk(
                            h_in,
                            aff_in,
                            aff_emb_in,
                            cos2,
                            sin2,
                            use_live_memory=False,
                            kv_cache=("delta", s_in, None, 0, None),
                            carry_same_doc=bridge_same,
                            doc_ids=doc_ids_suf,
                            semantic_head=routing_sem_head,
                        )
                        return h_out, surp_out

                    x2, surp = grad_checkpoint_fn(
                        _suffix_linear, x2, affect_t, affect_emb, s_prev, use_reentrant=False
                    )
                else:
                    x2, surp, _ = block(
                        x2,
                        affect_t,
                        affect_emb,
                        cos2,
                        sin2,
                        use_live_memory=False,
                        kv_cache=("delta", s_prev, None, 0, None),
                        carry_same_doc=bridge_same,
                        doc_ids=doc_ids_suf,
                        semantic_head=routing_sem_head,
                    )
                surprises.append(surp)
            else:
                if use_ckpt:
                    def _suffix_attn(
                        h_in: torch.Tensor,
                        aff_in: torch.Tensor | None,
                        aff_emb_in: torch.Tensor | None,
                        blk: AdharaBlock = block,
                    ) -> tuple[torch.Tensor, torch.Tensor]:
                        h_out, surp_out, _ = blk(
                            h_in,
                            aff_in,
                            aff_emb_in,
                            cos2,
                            sin2,
                            use_live_memory=False,
                            kv_cache=None,
                            doc_ids=doc_ids_suf,
                            semantic_head=routing_sem_head,
                        )
                        return h_out, surp_out

                    x2, surp = grad_checkpoint_fn(_suffix_attn, x2, affect_t, affect_emb, use_reentrant=False)
                else:
                    x2, surp, _ = block(
                        x2,
                        affect_t,
                        affect_emb,
                        cos2,
                        sin2,
                        use_live_memory=False,
                        kv_cache=None,
                        doc_ids=doc_ids_suf,
                        semantic_head=routing_sem_head,
                    )
                surprises.append(surp)
            if self.latent_core is not None and idx == mid_layer_idx:
                x2, latent_ponder_loss, latent_stats = self.latent_core(
                    x2, cos=cos2, sin=sin2, doc_ids=doc_ids_suf, grad_checkpoint=use_ckpt
                )

        h_final = self.final_norm(x2)
        logits = self.lm_head(h_final)
        tgt_suf = targets[:, s_idx:]
        ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_suf.reshape(-1), ignore_index=PAD_ID)

        dim = int(self.config.affect_dim)
        loss = ce_loss
        z_loss_detached: torch.Tensor | None = None
        z_w = float(getattr(self.config, "z_loss_weight", 0.0))
        if z_w > 0.0:
            valid_mask = (tgt_suf != PAD_ID).float()
            denom_z = valid_mask.sum().clamp(min=1.0)
            lse = torch.logsumexp(logits.float(), dim=-1)
            z_loss = (lse.pow(2) * valid_mask).sum() / denom_z
            loss = loss + z_w * z_loss
            z_loss_detached = z_loss.detach()
        if self.affect_head is not None and dim > 0:
            affect_raw = self.affect_head(h_final[:, -1, :])
            if dim == 4:
                predicted_affect: torch.Tensor = torch.stack(
                    [torch.tanh(affect_raw[..., 0]), torch.sigmoid(affect_raw[..., 1])], dim=-1
                )
            else:
                cand = torch.tanh(affect_raw[..., :dim])
                gate = torch.sigmoid(affect_raw[..., dim:] - 1.5)
                predicted_affect = torch.cat([cand, gate], dim=-1)
                if affect_t is not None:
                    state_aux = F.mse_loss(cand.float(), affect_t.float())
                    gate_reg = (gate.float() - 0.2).pow(2).mean()
                    loss = loss + 0.01 * state_aux + 0.005 * gate_reg
        else:
            predicted_affect = torch.zeros((bsz, 0), device=device, dtype=torch.float32)

        moe_aux_terms = [
            blk.ffn.last_aux_loss
            for blk in self.blocks
            if isinstance(blk.ffn, SparseMoESwiGLU) and blk.ffn.last_aux_loss is not None
        ]
        if moe_aux_terms:
            loss = loss + torch.stack(moe_aux_terms).mean()
        if latent_ponder_loss is not None:
            loss = loss + latent_ponder_loss

        cd_out: dict[str, Any] = {
            "logits": logits,
            "loss": loss,
            "memory_surprise": torch.stack(surprises).detach().mean(),
            "present_kv": [],
            "predicted_affect": predicted_affect,
            "split_idx": s_idx,
        }
        if z_loss_detached is not None:
            cd_out["z_loss"] = z_loss_detached
        if latent_stats is not None:
            cd_out["latent_recur_stats"] = latent_stats
            cd_out["epistemic_uncertainty"] = latent_stats["epistemic_uncertainty"]
        return cd_out

    @staticmethod
    def _symmetric_infonce(
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        temperature: float,
    ) -> torch.Tensor:
        labels_offset = 0
        all_z_a = z_a
        all_z_b = z_b
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            ws = dist.get_world_size()
            rk = dist.get_rank()
            gathered_a = [torch.zeros_like(z_a) for _ in range(ws)]
            gathered_b = [torch.zeros_like(z_b) for _ in range(ws)]
            dist.all_gather(gathered_a, z_a.detach())
            dist.all_gather(gathered_b, z_b.detach())
            gathered_a[rk] = z_a
            gathered_b[rk] = z_b
            all_z_a = torch.cat(gathered_a, dim=0)
            all_z_b = torch.cat(gathered_b, dim=0)
            labels_offset = rk * int(z_a.shape[0])
        temp = max(1e-4, float(temperature))
        sim_ab = torch.matmul(z_a, all_z_b.transpose(0, 1)) / temp
        sim_ba = torch.matmul(z_b, all_z_a.transpose(0, 1)) / temp
        labels = torch.arange(labels_offset, labels_offset + z_a.shape[0], device=z_a.device)
        return 0.5 * (F.cross_entropy(sim_ab, labels) + F.cross_entropy(sim_ba, labels))

    def contrastive_loss(
        self,
        ids_a: torch.Tensor,
        ids_b: torch.Tensor,
        *,
        temperature: float = 0.07,
    ) -> torch.Tensor:
        """Symmetric in-batch InfoNCE loss training the native SemanticHead with cross-layer alignment."""
        if self.semantic_head is None:
            raise RuntimeError("contrastive_loss requires config.semantic_head_dim > 0")
        do_align = bool(getattr(self.config, "unified_semantic_routing", False)) and len(self.blocks) >= 2
        align_layers = sorted({len(self.blocks) // 2, len(self.blocks) - 1}) if do_align else None
        out_a = self.forward(
            ids_a,
            use_live_memory=False,
            return_hidden=True,
            isolate_documents=False,
            capture_ffn_layers=align_layers,
        )
        out_b = self.forward(
            ids_b,
            use_live_memory=False,
            return_hidden=True,
            isolate_documents=False,
            capture_ffn_layers=align_layers,
        )
        h_a = out_a["hidden"]
        h_b = out_b["hidden"]
        mask_a = (ids_a != PAD_ID) & (ids_a != BOS_ID)
        mask_b = (ids_b != PAD_ID) & (ids_b != BOS_ID)
        w_a = mask_a.to(h_a.dtype).unsqueeze(-1)
        w_b = mask_b.to(h_b.dtype).unsqueeze(-1)
        denom_a = w_a.sum(dim=1).clamp(min=1.0)
        denom_b = w_b.sum(dim=1).clamp(min=1.0)
        pool_a = (h_a * w_a).sum(dim=1) / denom_a
        pool_b = (h_b * w_b).sum(dim=1) / denom_b
        z_a = self.semantic_head(pool_a)  # (B, D_sem) unit-normalized
        z_b = self.semantic_head(pool_b)  # (B, D_sem) unit-normalized
        loss_final = self._symmetric_infonce(z_a, z_b, temperature)
        if not do_align or not align_layers:
            return loss_final
        caps_a = out_a.get("ffn_layer_inputs") or {}
        caps_b = out_b.get("ffn_layer_inputs") or {}
        align_losses: list[torch.Tensor] = []
        for l_idx in align_layers:
            if l_idx not in caps_a or l_idx not in caps_b:
                continue
            la = caps_a[l_idx]
            lb = caps_b[l_idx]
            pool_la = (la * w_a.to(la.dtype)).sum(dim=1) / denom_a.to(la.dtype)
            pool_lb = (lb * w_b.to(lb.dtype)).sum(dim=1) / denom_b.to(lb.dtype)
            z_la = self.semantic_head(pool_la)
            z_lb = self.semantic_head(pool_lb)
            within = self._symmetric_infonce(z_la, z_lb, temperature)
            cross = 0.5 * (
                self._symmetric_infonce(z_la, z_b, temperature)
                + self._symmetric_infonce(z_a, z_lb, temperature)
            )
            align_losses.append(0.5 * (within + cross))
        if not align_losses:
            return loss_final
        return 0.5 * loss_final + 0.5 * (torch.stack(align_losses).mean())

    def _default_write_window_size(self) -> int:
        return min(2048, max(1, int(self.config.max_seq_len)))

    # Episode lengths and support counts vary between training batches.
    @torch.compiler.disable
    def _forward_recall(
        self,
        input_ids: torch.Tensor,
        recall_writes: tuple[torch.Tensor, ...],
        affect: torch.Tensor | Sequence[float] | None,
        *,
        return_hidden: bool,
    ) -> dict[str, Any]:
        bsz, seq_len = input_ids.shape
        if bsz == 0 or seq_len == 0:
            raise ValueError("recall_writes requires a nonempty query batch and sequence")

        device = input_ids.device
        window_size = self._default_write_window_size()
        write_ids: list[torch.Tensor] = []
        for ids in recall_writes:
            if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
                raise ValueError(f"each recall write must have shape (1, T) with T > 0, got {tuple(ids.shape)}")
            write_ids.extend(ids.to(device=device).split(window_size, dim=1))
        if write_ids and torch.stack([(ids == PAD_ID).any() for ids in write_ids]).any():
            raise ValueError("recall writes must be unpadded")

        dtype = self.tok_emb.weight.dtype
        affect_t = self._normalize_affect(None, 1, device, dtype)
        if affect is not None and affect_t is not None:
            query_affect = self._normalize_affect(affect, bsz, device, dtype)
            if query_affect is not None and not torch.equal(query_affect, affect_t.expand(bsz, -1)):
                raise ValueError("recall_writes requires the default affect")
        affect_emb = self.affect_encoder(affect_t) if (self.affect_encoder is not None and affect_t is not None) else None

        # Write windows stay within the base RoPE context and all messages start at position zero.
        ropes: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
        if write_ids:
            max_write_len = max(ids.shape[1] for ids in write_ids)
            cos, sin = self._get_rope(max_write_len, 0, device, update_cache=False)
            ropes = tuple((cos[: ids.shape[1]], sin[: ids.shape[1]]) for ids in write_ids)
        ropes += (self._get_rope(seq_len, 0, device, update_cache=False),)

        states: list[tuple[torch.Tensor, ...] | None] = [None] * len(self.blocks)
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        h_final: torch.Tensor | None = None
        message_ids = (*write_ids, input_ids)
        for message_idx, ids in enumerate(message_ids):
            x = self.tok_emb(ids)
            cos, sin = ropes[message_idx]
            is_write = message_idx < len(write_ids)
            for layer_idx, block in enumerate(self.blocks):
                state = states[layer_idx]
                if use_ckpt:
                    def _run_step(
                        h_in: torch.Tensor,
                        aff_in: torch.Tensor,
                        aff_emb_in: torch.Tensor,
                        cos_in: torch.Tensor,
                        sin_in: torch.Tensor,
                        *state_in: torch.Tensor,
                        blk: AdharaBlock = block,
                        write: bool = is_write,
                    ) -> tuple[torch.Tensor, ...]:
                        return blk.recall_step(
                            h_in,
                            cos_in,
                            sin_in,
                            aff_in,
                            aff_emb_in,
                            tuple(state_in) if state_in else None,
                            write=write,
                        )

                    step = grad_checkpoint_fn(
                        _run_step,
                        x,
                        affect_t,
                        affect_emb,
                        cos,
                        sin,
                        *(state or ()),
                        use_reentrant=False,
                    )
                else:
                    step = block.recall_step(
                        x, cos, sin, affect_t, affect_emb, state, write=is_write
                    )
                x = step[0]
                states[layer_idx] = tuple(step[1:]) if len(step) > 1 else None
            if not is_write:
                h_final = self.final_norm(x)

        if h_final is None:
            raise RuntimeError("recall episode did not process its query")
        out = {"logits": self.lm_head(h_final)}
        if return_hidden:
            out["hidden"] = h_final
        return out

    @torch.no_grad()
    def memorize_online(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        affect: torch.Tensor | Sequence[float] | None = None,
        steps: int = 3,
        reward_scale: float = 1.0,
        allow_grow: bool = False,
        growth_drift_threshold: float = 1.35,
        growth_surprise_threshold: float = 0.25,
        window_size: int | None = None,
    ) -> dict[str, Any]:
        """Directly write an arbitrary-length sequence into live VRAM fast-weight memory across all layers.

        Sequences longer than `window_size` (default `min(2048, max_seq_len)`) are streamed chronologically
        in non-overlapping O(1)-VRAM chunks so 16K-128K+ histories are absorbed without silent truncation.
        """
        was_training = self.training
        self.eval()
        try:
            device = self.tok_emb.weight.device
            if isinstance(token_ids, torch.Tensor):
                ids = token_ids.to(device=device, dtype=torch.long)
                if ids.ndim == 1:
                    ids = ids.unsqueeze(0)
            else:
                ids = torch.tensor([list(token_ids)], device=device, dtype=torch.long)

            total_tokens = int(ids.shape[1])
            if total_tokens == 0:
                return {
                    "surprise_before": 0.0,
                    "surprise_after": 0.0,
                    "weight_delta": 0.0,
                    "grown_layers": 0,
                    "windows_streamed": 0,
                    "tokens_absorbed": 0,
                    "layers": [],
                }

            win = (
                int(window_size)
                if window_size is not None and int(window_size) > 0
                else self._default_write_window_size()
            )
            affect_t = self._normalize_affect(affect, 1, device, self.tok_emb.weight.dtype)
            affect_emb = (
                self.affect_encoder(affect_t) if (self.affect_encoder is not None and affect_t is not None) else None
            )

            windows_streamed = 0
            total_weight_delta = 0.0
            total_grown_layers = 0
            surprise_before_acc = 0.0
            surprise_after_acc = 0.0
            mean_alpha_acc = 0.0
            mean_eta_acc = 0.0
            mean_theta_acc = 0.0
            last_layer_stats: list[dict[str, Any]] = []

            for start in range(0, total_tokens, win):
                chunk_ids = ids[:, start : start + win]
                x = self.tok_emb(chunk_ids)
                cos, sin = self._get_rope(chunk_ids.shape[1], 0, device)

                layer_stats: list[dict[str, Any]] = []
                for block in self.blocks:
                    x, stats = block.memorize_step(
                        x,
                        affect_t,
                        affect_emb,
                        cos,
                        sin,
                        steps=steps,
                        reward_scale=reward_scale,
                        allow_grow=allow_grow,
                        growth_drift_threshold=growth_drift_threshold,
                        growth_surprise_threshold=growth_surprise_threshold,
                    )
                    if stats is not None:
                        layer_stats.append(stats)

                n_blk = max(1, len(layer_stats))
                windows_streamed += 1
                surprise_before_acc += sum(s["surprise_before"] for s in layer_stats) / n_blk
                surprise_after_acc += sum(s["surprise_after"] for s in layer_stats) / n_blk
                mean_alpha_acc += sum(s["mean_alpha"] for s in layer_stats) / n_blk
                mean_eta_acc += sum(s["mean_eta"] for s in layer_stats) / n_blk
                mean_theta_acc += sum(s["mean_theta"] for s in layer_stats) / n_blk
                total_weight_delta += sum(s["weight_delta"] for s in layer_stats)
                total_grown_layers += sum(1 for s in layer_stats if int(s.get("grown_bank_index", -1)) >= 0)
                last_layer_stats = layer_stats

            denom = float(max(1, windows_streamed))
            return {
                "surprise_before": surprise_before_acc / denom,
                "surprise_after": surprise_after_acc / denom,
                "mean_alpha": mean_alpha_acc / denom,
                "mean_eta": mean_eta_acc / denom,
                "mean_theta": mean_theta_acc / denom,
                "weight_delta": total_weight_delta,
                "grown_layers": total_grown_layers,
                "windows_streamed": windows_streamed,
                "tokens_absorbed": total_tokens,
                "layers": last_layer_stats,
            }
        finally:
            if was_training:
                self.train()

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        *,
        seen_tokens: set[int],
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        banned_ids: Sequence[int] = (PAD_ID,),
    ) -> int:
        next_logits = logits.float().squeeze(0).clone()
        for bid in banned_ids:
            next_logits[int(bid)] = -float("inf")

        if repetition_penalty > 1.0 and seen_tokens:
            for tid in seen_tokens:
                val = next_logits[tid]
                next_logits[tid] = val / repetition_penalty if val > 0 else val * repetition_penalty

        if temperature <= 1e-5:
            return int(torch.argmax(next_logits).item())
        scaled = next_logits / float(temperature)
        if top_k > 0 and top_k < scaled.numel():
            top_vals, _ = torch.topk(scaled, top_k)
            scaled[scaled < top_vals[-1]] = -float("inf")
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            cumprobs = torch.cumsum(probs, dim=-1)
            remove = cumprobs > top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            scaled[sorted_indices[remove]] = -float("inf")
        probs = F.softmax(scaled, dim=-1)
        if not torch.isfinite(probs).all() or probs.sum() <= 0:
            return int(torch.argmax(next_logits).item())
        return int(torch.multinomial(probs, num_samples=1).item())

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Sequence[int] | torch.Tensor,
        *,
        affect: torch.Tensor | Sequence[float] | None = None,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.12,
        use_live_memory: bool = True,
        stop_token_ids: Sequence[int] = (EOS_ID, USER_ID, SEP_ID),
        latent_steps: int | None = None,
        latent_min_steps: int = 1,
        continuous_thought_steps: int = 0,
    ) -> dict[str, Any]:
        """Pure neural autoregressive generation reading directly from live VRAM memory."""
        was_training = self.training
        self.eval()
        try:
            device = self.tok_emb.weight.device
            if isinstance(prompt_ids, torch.Tensor):
                ids = prompt_ids.to(device=device, dtype=torch.long)
                if ids.ndim == 1:
                    ids = ids.unsqueeze(0)
            else:
                ids = torch.tensor([list(prompt_ids)], device=device, dtype=torch.long)

            if ids.shape[1] == 0:
                raise ValueError("prompt_ids must not be empty")

            eff_ctx = self.effective_inference_ctx_len
            max_prompt = max(1, eff_ctx - 1)
            if ids.shape[1] > max_prompt:
                ids = ids[:, -max_prompt:]

            stop_set = {int(t) for t in stop_token_ids}
            generated: list[int] = []
            seen_tokens = set(int(t) for t in ids[0].tolist())
            stopped_reason = "max_new_tokens"

            n_ct = max(0, int(continuous_thought_steps))
            if n_ct > 0:
                out = self.forward_with_continuous_thought(
                    ids,
                    n_thought_steps=n_ct,
                    affect=affect,
                    use_live_memory=use_live_memory,
                    latent_steps=latent_steps,
                    latent_min_steps=latent_min_steps,
                )
            else:
                out = self.forward(
                    ids,
                    affect=affect,
                    use_live_memory=use_live_memory,
                    past_kv=None,
                    logits_tail=1,
                    latent_steps=latent_steps,
                    latent_min_steps=latent_min_steps,
                )
            past_kv = out["present_kv"]
            logits = out["logits"][:, -1, :]
            predicted_affect = out["predicted_affect"][0].float().tolist()
            memory_surprise = float(out["memory_surprise"].float().item())

            max_gen = max(1, min(int(max_new_tokens), max(1, eff_ctx - ids.shape[1] - n_ct)))
            for _ in range(max_gen):
                next_id = self._sample_next_token(
                    logits,
                    seen_tokens=seen_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                )
                if next_id in stop_set:
                    stopped_reason = "stop_token"
                    break

                generated.append(next_id)
                seen_tokens.add(next_id)

                next_tensor = torch.tensor([[next_id]], device=device, dtype=torch.long)
                step_out = self.forward(
                    next_tensor,
                    affect=affect,
                    use_live_memory=use_live_memory,
                    past_kv=past_kv,
                    latent_steps=latent_steps,
                    latent_min_steps=latent_min_steps,
                )
                past_kv = step_out["present_kv"]
                logits = step_out["logits"][:, -1, :]

            return {
                "prompt_ids": ids[0].tolist(),
                "new_token_ids": generated,
                "full_token_ids": ids[0].tolist() + generated,
                "predicted_affect": predicted_affect,
                "memory_surprise": memory_surprise,
                "stopped_reason": stopped_reason,
            }
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def generate_with_thought(
        self,
        prompt_ids: Sequence[int] | torch.Tensor,
        *,
        affect: torch.Tensor | Sequence[float] | None = None,
        max_think_tokens: int = 96,
        max_reply_tokens: int = 256,
        think_temperature: float = 0.65,
        reply_temperature: float = 0.75,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.12,
        use_live_memory: bool = True,
        stop_token_ids: Sequence[int] = (EOS_ID, USER_ID, SEP_ID),
        latent_steps: int | None = None,
        latent_min_steps: int = 1,
        continuous_thought_steps: int = 0,
    ) -> dict[str, Any]:
        """Two-phase single-KV-cache generation: internal <MEM> thought -> <AI> spoken reply."""
        was_training = self.training
        self.eval()
        try:
            device = self.tok_emb.weight.device
            if isinstance(prompt_ids, torch.Tensor):
                ids = prompt_ids.to(device=device, dtype=torch.long)
                if ids.ndim == 1:
                    ids = ids.unsqueeze(0)
            else:
                ids = torch.tensor([list(prompt_ids)], device=device, dtype=torch.long)

            if ids.shape[1] == 0:
                raise ValueError("prompt_ids must not be empty")
            if int(ids[0, -1].item()) != MEM_ID:
                ids = torch.cat([ids, torch.tensor([[MEM_ID]], device=device, dtype=torch.long)], dim=1)

            eff_ctx = self.effective_inference_ctx_len
            max_prompt = max(2, eff_ctx - 4)
            if ids.shape[1] > max_prompt:
                ids = ids[:, -max_prompt:]

            stop_set = {int(t) for t in stop_token_ids}
            seen_tokens = set(int(t) for t in ids[0].tolist())
            thought_ids: list[int] = []
            reply_ids: list[int] = []

            # Prefill prompt ending with <MEM>
            n_ct = (
                max(0, min(int(continuous_thought_steps), max(0, eff_ctx - ids.shape[1] - 3)))
                if self.thought_proj is not None
                else 0
            )
            out = self.forward(
                ids,
                affect=affect,
                use_live_memory=use_live_memory,
                past_kv=None,
                return_hidden=(n_ct > 0),
                logits_tail=1,
                latent_steps=latent_steps,
                latent_min_steps=latent_min_steps,
            )
            past_kv = out["present_kv"]
            logits = out["logits"][:, -1, :]
            predicted_affect = out["predicted_affect"][0].float().tolist()
            memory_surprise = float(out["memory_surprise"].float().item())

            cur_len = ids.shape[1]
            ct_ran = 0
            if n_ct > 0:
                h_ct = out["hidden"][:, -1:, :]
                for _ in range(n_ct):
                    e_th = self.project_thought(h_ct)
                    ct_out = self.forward(
                        inputs_embeds=e_th,
                        affect=affect,
                        use_live_memory=use_live_memory,
                        past_kv=past_kv,
                        return_hidden=True,
                        latent_steps=latent_steps,
                        latent_min_steps=latent_min_steps,
                    )
                    past_kv = ct_out["present_kv"]
                    h_ct = ct_out["hidden"][:, -1:, :]
                    logits = ct_out["logits"][:, -1, :]
                    cur_len += 1
                    ct_ran += 1

            # Phase 1: internal thought generation until AI_ID (or max_think_tokens)
            think_budget = max(0, min(int(max_think_tokens), max(0, eff_ctx - cur_len - 2)))
            think_stopped = "continuous_only" if (ct_ran > 0 and think_budget == 0) else "max_think_tokens"
            for _ in range(think_budget):
                next_id = self._sample_next_token(
                    logits,
                    seen_tokens=seen_tokens,
                    temperature=think_temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    banned_ids=(PAD_ID, MEM_ID),
                )
                if next_id == AI_ID or next_id in stop_set:
                    think_stopped = "transition_to_reply"
                    break
                thought_ids.append(next_id)
                seen_tokens.add(next_id)
                cur_len += 1

                next_t = torch.tensor([[next_id]], device=device, dtype=torch.long)
                step_out = self.forward(
                    next_t,
                    affect=affect,
                    use_live_memory=use_live_memory,
                    past_kv=past_kv,
                    latent_steps=latent_steps,
                    latent_min_steps=latent_min_steps,
                )
                past_kv = step_out["present_kv"]
                logits = step_out["logits"][:, -1, :]

            # Feed atomic <AI> transition token into the same KV cache so reply attends directly to thought
            ai_t = torch.tensor([[AI_ID]], device=device, dtype=torch.long)
            ai_out = self.forward(
                ai_t,
                affect=affect,
                use_live_memory=use_live_memory,
                past_kv=past_kv,
                latent_steps=latent_steps,
                latent_min_steps=latent_min_steps,
            )
            past_kv = ai_out["present_kv"]
            logits = ai_out["logits"][:, -1, :]
            cur_len += 1

            # Phase 2: spoken reply generation
            reply_budget = max(1, min(int(max_reply_tokens), eff_ctx - cur_len))
            reply_stopped = "max_reply_tokens"
            seen_reply = set(int(t) for t in ids[0].tolist())
            for _ in range(reply_budget):
                next_id = self._sample_next_token(
                    logits,
                    seen_tokens=seen_reply,
                    temperature=reply_temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    banned_ids=(PAD_ID, MEM_ID, AI_ID),
                )
                if next_id in stop_set:
                    reply_stopped = "stop_token"
                    break
                reply_ids.append(next_id)
                seen_reply.add(next_id)

                next_t = torch.tensor([[next_id]], device=device, dtype=torch.long)
                step_out = self.forward(
                    next_t,
                    affect=affect,
                    use_live_memory=use_live_memory,
                    past_kv=past_kv,
                    latent_steps=latent_steps,
                    latent_min_steps=latent_min_steps,
                )
                past_kv = step_out["present_kv"]
                logits = step_out["logits"][:, -1, :]

            return {
                "prompt_ids": ids[0].tolist(),
                "thought_token_ids": thought_ids,
                "new_token_ids": reply_ids,
                "full_token_ids": ids[0].tolist() + thought_ids + [AI_ID] + reply_ids,
                "predicted_affect": predicted_affect,
                "memory_surprise": memory_surprise,
                "continuous_thought_steps": ct_ran,
                "thought_stopped_reason": think_stopped,
                "stopped_reason": reply_stopped,
            }
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def generate_autonomous(
        self,
        user_prompt_ids: Sequence[int] | torch.Tensor,
        *,
        affect: torch.Tensor | Sequence[float] | None = None,
        max_think_tokens: int = 96,
        max_reply_tokens: int = 256,
        think_temperature: float = 0.50,
        reply_temperature: float = 0.55,
        top_p: float = 0.85,
        top_k: int = 50,
        repetition_penalty: float = 1.12,
        use_live_memory: bool = True,
        stop_token_ids: Sequence[int] = (EOS_ID, USER_ID, SEP_ID),
        on_event: Callable[[dict[str, Any]], None] | None = None,
        latent_steps: int | None = None,
        latent_min_steps: int = 1,
        continuous_thought_steps: int = 0,
    ) -> dict[str, Any]:
        """Single-model autonomous generation: the neural network itself decides <MEM> (think) vs <AI> (direct).

        If `on_event` is supplied, emits real-time token events:
          - {"type": "think_start", "think_probability": float}
          - {"type": "think_token", "token_id": int}
          - {"type": "think_end"}
          - {"type": "reply_token", "token_id": int}
        """
        was_training = self.training
        self.eval()
        try:
            device = self.tok_emb.weight.device
            if isinstance(user_prompt_ids, torch.Tensor):
                ids = user_prompt_ids.to(device=device, dtype=torch.long)
                if ids.ndim == 1:
                    ids = ids.unsqueeze(0)
            else:
                ids = torch.tensor([list(user_prompt_ids)], device=device, dtype=torch.long)

            if ids.shape[1] == 0:
                raise ValueError("user_prompt_ids must not be empty")

            eff_ctx = self.effective_inference_ctx_len
            max_prompt = max(2, eff_ctx - 4)
            if ids.shape[1] > max_prompt:
                ids = ids[:, -max_prompt:]

            stop_set = {int(t) for t in stop_token_ids}
            out = self.forward(
                ids,
                affect=affect,
                use_live_memory=use_live_memory,
                past_kv=None,
                logits_tail=1,
                latent_steps=latent_steps,
                latent_min_steps=latent_min_steps,
            )
            past_kv = out["present_kv"]
            decision_logits = out["logits"][:, -1, :].float().squeeze(0)
            predicted_affect = out["predicted_affect"][0].float().tolist()
            memory_surprise = float(out["memory_surprise"].float().item())

            # Autonomous neural choice between thinking (<MEM>) and direct reply (<AI>)
            pair_logits = torch.stack([decision_logits[AI_ID], decision_logits[MEM_ID]])
            pair_probs = F.softmax(pair_logits, dim=0)
            think_prob = float(pair_probs[1].item())
            chose_to_think = bool(decision_logits[MEM_ID].item() > decision_logits[AI_ID].item())

            thought_ids: list[int] = []
            reply_ids: list[int] = []
            cur_len = ids.shape[1]
            think_stopped = "skipped_direct"
            ct_ran = 0

            if chose_to_think:
                if on_event is not None:
                    on_event({"type": "think_start", "think_probability": think_prob})
                # Emit <MEM> into KV-cache and optionally run continuous latent thinking before discrete tokens
                n_ct = (
                    max(0, min(int(continuous_thought_steps), max(0, eff_ctx - cur_len - 3)))
                    if self.thought_proj is not None
                    else 0
                )
                mem_t = torch.tensor([[MEM_ID]], device=device, dtype=torch.long)
                mem_out = self.forward(
                    mem_t,
                    affect=affect,
                    use_live_memory=use_live_memory,
                    past_kv=past_kv,
                    return_hidden=(n_ct > 0),
                    latent_steps=latent_steps,
                    latent_min_steps=latent_min_steps,
                )
                past_kv = mem_out["present_kv"]
                logits = mem_out["logits"][:, -1, :]
                cur_len += 1

                if n_ct > 0:
                    h_ct = mem_out["hidden"][:, -1:, :]
                    for _ in range(n_ct):
                        e_th = self.project_thought(h_ct)
                        ct_out = self.forward(
                            inputs_embeds=e_th,
                            affect=affect,
                            use_live_memory=use_live_memory,
                            past_kv=past_kv,
                            return_hidden=True,
                            latent_steps=latent_steps,
                            latent_min_steps=latent_min_steps,
                        )
                        past_kv = ct_out["present_kv"]
                        h_ct = ct_out["hidden"][:, -1:, :]
                        logits = ct_out["logits"][:, -1, :]
                        cur_len += 1
                        ct_ran += 1
                    if on_event is not None:
                        on_event({"type": "continuous_thought", "steps": ct_ran})

                seen_think = set(int(t) for t in ids[0].tolist())
                think_budget = max(0, min(int(max_think_tokens), max(0, eff_ctx - cur_len - 2)))
                think_stopped = "continuous_only" if (ct_ran > 0 and think_budget == 0) else "max_think_tokens"
                for _ in range(think_budget):
                    next_id = self._sample_next_token(
                        logits,
                        seen_tokens=seen_think,
                        temperature=think_temperature,
                        top_p=top_p,
                        top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        banned_ids=(PAD_ID, MEM_ID),
                    )
                    if next_id == AI_ID or next_id in stop_set:
                        think_stopped = "transition_to_reply"
                        break
                    thought_ids.append(next_id)
                    seen_think.add(next_id)
                    cur_len += 1
                    if on_event is not None:
                        on_event({"type": "think_token", "token_id": next_id})

                    next_t = torch.tensor([[next_id]], device=device, dtype=torch.long)
                    step_out = self.forward(
                        next_t,
                        affect=affect,
                        use_live_memory=use_live_memory,
                        past_kv=past_kv,
                        latent_steps=latent_steps,
                        latent_min_steps=latent_min_steps,
                    )
                    past_kv = step_out["present_kv"]
                    logits = step_out["logits"][:, -1, :]

                if on_event is not None:
                    on_event({"type": "think_end"})

            # Transition cleanly into spoken reply via <AI> on the same KV-cache
            ai_t = torch.tensor([[AI_ID]], device=device, dtype=torch.long)
            ai_out = self.forward(
                ai_t,
                affect=affect,
                use_live_memory=use_live_memory,
                past_kv=past_kv,
                latent_steps=latent_steps,
                latent_min_steps=latent_min_steps,
            )
            past_kv = ai_out["present_kv"]
            logits = ai_out["logits"][:, -1, :]
            cur_len += 1

            reply_budget = max(1, min(int(max_reply_tokens), eff_ctx - cur_len))
            reply_stopped = "max_reply_tokens"
            seen_reply = set(int(t) for t in ids[0].tolist())
            for _ in range(reply_budget):
                next_id = self._sample_next_token(
                    logits,
                    seen_tokens=seen_reply,
                    temperature=reply_temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    banned_ids=(PAD_ID, MEM_ID, AI_ID),
                )
                if next_id in stop_set:
                    reply_stopped = "stop_token"
                    break
                reply_ids.append(next_id)
                seen_reply.add(next_id)
                if on_event is not None:
                    on_event({"type": "reply_token", "token_id": next_id})

                next_t = torch.tensor([[next_id]], device=device, dtype=torch.long)
                step_out = self.forward(
                    next_t,
                    affect=affect,
                    use_live_memory=use_live_memory,
                    past_kv=past_kv,
                    latent_steps=latent_steps,
                    latent_min_steps=latent_min_steps,
                )
                past_kv = step_out["present_kv"]
                logits = step_out["logits"][:, -1, :]

            full = ids[0].tolist() + ([MEM_ID] + thought_ids if chose_to_think else []) + [AI_ID] + reply_ids
            return {
                "prompt_ids": ids[0].tolist(),
                "chose_to_think": chose_to_think,
                "think_probability": think_prob,
                "thought_token_ids": thought_ids,
                "new_token_ids": reply_ids,
                "full_token_ids": full,
                "predicted_affect": predicted_affect,
                "memory_surprise": memory_surprise,
                "continuous_thought_steps": ct_ran,
                "thought_stopped_reason": think_stopped,
                "stopped_reason": reply_stopped,
            }
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def sync_live_memory_from_init(self) -> None:
        for block in self.blocks:
            if block.memory is not None:
                block.memory.sync_live_from_init()

    @torch.no_grad()
    def relax_live_memory(self, blend: float = 0.15) -> None:
        for block in self.blocks:
            if block.memory is not None:
                block.memory.relax_live_memory(blend=blend)

    @torch.no_grad()
    def grow_memory_banks(self, count: int = 1) -> dict[str, int]:
        """Explicitly grow N brand-new fast-weight memory banks across every eligible layer (neurogenesis)."""
        added = 0
        for _ in range(max(1, int(count))):
            for block in self.blocks:
                if isinstance(block.memory, NeuralLongTermMemory):
                    block.memory.spawn_memory_bank()
                    added += 1
        summary = self.parameter_summary()
        return {
            "banks_added_total": added,
            "mean_memory_banks": summary["mean_memory_banks_per_layer"],
            "total_live_params": summary["total_live_params"],
            "grown_memory_weights": summary["grown_memory_weights"],
        }

    @torch.no_grad()
    def prune_memory_banks(
        self,
        *,
        min_updates: int = 2,
        min_w2_norm: float = 0.02,
        min_age_seconds: float = 300.0,
        idle_window_seconds: float | None = None,
        max_banks: int | None = None,
        now: float | None = None,
    ) -> dict[str, int]:
        """Synaptic pruning across all layers: recycle weak/expired grown memory banks."""
        pruned = 0
        for block in self.blocks:
            if block.memory is not None:
                pruned += block.memory.prune_weak_banks(
                    min_updates=min_updates,
                    min_w2_norm=min_w2_norm,
                    min_age_seconds=min_age_seconds,
                    idle_window_seconds=idle_window_seconds,
                    max_banks=max_banks,
                    now=now,
                )
        summary = self.parameter_summary()
        return {
            "banks_pruned_total": pruned,
            "total_live_params": summary["total_live_params"],
            "grown_memory_weights": summary["grown_memory_weights"],
        }

    @torch.no_grad()
    def grow_backbone_layers(self, num_new_layers: int = 4) -> dict[str, Any]:
        """Zero-forgetting Depth Up-Scaling: append new AdharaBlocks whose residual outputs start at exact 0.0.

        At birth, the enlarged backbone produces bit-for-bit identical logits to the smaller backbone
        (zero forgetting), while non-zero input projections allow immediate gradient flow during
        incremental V1 -> V2 -> V3 continual training without ever restarting from Step 0.
        """
        add_n = max(1, int(num_new_layers))
        old_n = len(self.blocks)
        new_n = old_n + add_n
        dev = self.tok_emb.weight.device
        dt = self.tok_emb.weight.dtype

        if self.latent_core is not None and int(getattr(self.config, "latent_core_layer_idx", -1)) < 0:
            self.config.latent_core_layer_idx = max(0, (old_n // 2) - 1)
        if int(getattr(self.config, "soul_bus_dim", 0)) > 0 and not getattr(
            self.config, "soul_bus_layer_indices", None
        ):
            self.config.soul_bus_layer_indices = [
                blk.layer_idx for blk in self.blocks if blk.soul_bus is not None
            ]
        self.config.n_layers = new_n
        for idx in range(old_n, new_n):
            blk = AdharaBlock(self.config, layer_idx=idx).to(device=dev, dtype=dt)
            # Zero-init residual output projections -> exact identity pass-through at birth!
            if blk.attn is not None:
                blk.attn.o_proj.weight.zero_()
            if blk.memory is not None:
                blk.memory.o_proj.weight.zero_()
            blk.ffn.w2.weight.zero_()
            if isinstance(blk.ffn, SparseMoESwiGLU):
                blk.ffn.routed_w2.zero_()
            self.blocks.append(blk)

        # Ensure final layer is always global when attention is present so position tracking stays exact
        if self.blocks[-1].attn is not None:
            self.blocks[-1].attn.is_global = True
            self.blocks[-1].attn.window_size = 0

        summary = self.parameter_summary()
        return {
            "old_layers": old_n,
            "new_layers": new_n,
            "added_layers": add_n,
            "total_live_params": summary["total_live_params"],
            "slow_backbone_params": summary["slow_backbone_params"],
        }

    @torch.no_grad()
    def grow_moe_experts(
        self,
        num_new_experts: int = 4,
        *,
        top_k: int = 2,
        expert_hidden: int | None = None,
    ) -> dict[str, Any]:
        """Zero-forgetting Sparse MoE expansion: Dense -> MoE metamorphosis or AdditiveMoEBank growth."""
        from .growth import grow_moe_experts as _grow_moe_experts

        return _grow_moe_experts(
            self,
            num_new_experts=num_new_experts,
            top_k=top_k,
            expert_hidden=expert_hidden,
        )

    @torch.no_grad()
    def grow_d_model(
        self,
        new_d_model: int,
        *,
        new_n_kv_heads: int | None = None,
    ) -> dict[str, Any]:
        """Full-architecture zero-forgetting width expansion (d_old -> d_new) preserving head_dim."""
        from .growth import grow_d_model as _grow_d_model

        return _grow_d_model(self, new_d_model=new_d_model, new_n_kv_heads=new_n_kv_heads)

    @torch.no_grad()
    def widen_ffn(self, new_ffn_hidden: int) -> dict[str, Any]:
        """Function-preserving FFN width growth (Net2WiderNet): expand SwiGLU hidden dim with zero forgetting."""
        old_hidden = int(self.config.ffn_hidden)
        target_hidden = max(64, ((int(new_ffn_hidden) + 63) // 64) * 64)
        if target_hidden <= old_hidden:
            raise ValueError(f"new_ffn_hidden ({target_hidden}) must be > current ffn_hidden ({old_hidden})")

        dev = self.tok_emb.weight.device
        dt = self.tok_emb.weight.dtype
        d_model = int(self.config.d_model)
        extra = target_hidden - old_hidden

        for blk in self.blocks:
            old_ffn = blk.ffn
            w1_new = nn.Linear(d_model, target_hidden, bias=False).to(device=dev, dtype=dt)
            w3_new = nn.Linear(d_model, target_hidden, bias=False).to(device=dev, dtype=dt)
            w2_new = nn.Linear(target_hidden, d_model, bias=False).to(device=dev, dtype=dt)

            nn.init.normal_(w1_new.weight[old_hidden:], std=0.02)
            nn.init.normal_(w3_new.weight[old_hidden:], std=0.02)
            w1_new.weight[:old_hidden].copy_(old_ffn.w1.weight)
            w3_new.weight[:old_hidden].copy_(old_ffn.w3.weight)

            w2_new.weight[:, :old_hidden].copy_(old_ffn.w2.weight)
            w2_new.weight[:, old_hidden:].zero_()  # exact zero output perturbation at birth!

            old_ffn.w1 = w1_new
            old_ffn.w3 = w3_new
            old_ffn.w2 = w2_new

        self.config.ffn_hidden_override = target_hidden
        self.config.ffn_mult = round(target_hidden / float(d_model), 4)
        summary = self.parameter_summary()
        return {
            "old_ffn_hidden": old_hidden,
            "new_ffn_hidden": target_hidden,
            "added_width": extra,
            "total_live_params": summary["total_live_params"],
            "slow_backbone_params": summary["slow_backbone_params"],
        }

    @torch.no_grad()
    def extend_context(
        self,
        new_max_seq_len: int,
        *,
        new_rope_theta: float | None = None,
    ) -> dict[str, Any]:
        """Progressive context window extension (4K -> 16K -> 128K -> 1M -> 2M) with zero weight reset."""
        old_len = int(self.config.max_seq_len)
        old_theta = float(self.config.rope_theta)
        target_len = max(old_len, int(new_max_seq_len))
        if new_rope_theta is not None:
            target_theta = float(new_rope_theta)
        elif target_len > old_len:
            ratio = float(target_len) / float(max(1, old_len))
            target_theta = max(old_theta, old_theta * (ratio ** 1.25))
        else:
            target_theta = old_theta

        self.config.max_seq_len = target_len
        self.config.rope_theta = target_theta
        self._rope_bucket_len = 0  # force clean RoPE cache rebuild on next forward
        return {
            "old_max_seq_len": old_len,
            "new_max_seq_len": target_len,
            "old_rope_theta": old_theta,
            "new_rope_theta": round(target_theta, 2),
            "kv_cache_gb_at_1m": round(self.config.kv_cache_bytes_for_context(1_048_576) / (1024**3), 3),
            "kv_cache_gb_at_2m": round(self.config.kv_cache_bytes_for_context(2_097_152) / (1024**3), 3),
        }

    @torch.no_grad()
    def encode_text_embedding(
        self,
        tokenizer: ByteBPETokenizer,
        text: str,
        *,
        use_live_memory: bool = False,
        max_tokens: int = 256,
        space: str = "semantic",
    ) -> torch.Tensor:
        """Compute a unit-normalized embedding using Adhara's own neural states (or native SemanticHead)."""
        dev = self.tok_emb.weight.device
        raw = str(text or "").strip()
        use_sem_head = space == "semantic" and self.semantic_head is not None
        out_dim = int(self.semantic_head.out_dim) if use_sem_head and self.semantic_head is not None else self.config.d_model
        if not raw:
            return torch.zeros(out_dim, dtype=torch.float32, device="cpu")
        ids = tokenizer.encode(raw, allow_special=False)[: max(1, min(int(max_tokens), self.config.max_seq_len - 2))]
        seq = [BOS_ID, *ids]
        inp = torch.tensor([seq], dtype=torch.long, device=dev)
        was_training = self.training
        self.eval()
        try:
            out = self.forward(inp, use_live_memory=use_live_memory, return_hidden=True, isolate_documents=False)
            hidden = out["hidden"][0].float()  # (T, d_model)
            # Exclude leading <BOS> when text tokens exist
            pooled = hidden[1:].mean(dim=0) if hidden.shape[0] > 1 else hidden.mean(dim=0)
            if use_sem_head and self.semantic_head is not None:
                vec = self.semantic_head(pooled.unsqueeze(0)).squeeze(0)
                return vec.detach().cpu()
            norm = float(pooled.norm().item())
            vec = (pooled / norm) if norm > 1e-6 else torch.zeros_like(pooled)
            return vec.detach().cpu()
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def embed_layer_centroids(
        self,
        tokenizer: ByteBPETokenizer,
        text: str,
        *,
        layers: Sequence[int] | None = None,
        use_live_memory: bool = False,
        max_tokens: int = 256,
        space: str = "auto",
    ) -> dict[int, torch.Tensor]:
        """Compute per-layer FFN-input unit-normalized centroids aligned to each layer's routing space."""
        n_layers = len(self.blocks)
        target_layers = (
            list(range(n_layers // 2, n_layers))
            if layers is None
            else sorted({int(i) for i in layers if 0 <= int(i) < n_layers})
        )
        if not target_layers:
            return {}
        raw = str(text or "").strip()
        use_sem = (
            (space == "semantic" and self.semantic_head is not None)
            or (
                space == "auto"
                and bool(getattr(self.config, "unified_semantic_routing", False))
                and self.semantic_head is not None
            )
        )
        out_dim = int(self.semantic_head.out_dim) if (use_sem and self.semantic_head is not None) else self.config.d_model
        if not raw:
            return {idx: torch.zeros(out_dim, dtype=torch.float32, device="cpu") for idx in target_layers}
        dev = self.tok_emb.weight.device
        ids = tokenizer.encode(raw, allow_special=False)[: max(1, min(int(max_tokens), self.config.max_seq_len - 2))]
        inp = torch.tensor([[BOS_ID, *ids]], dtype=torch.long, device=dev)
        was_training = self.training
        self.eval()
        try:
            out = self.forward(
                inp,
                use_live_memory=use_live_memory,
                isolate_documents=False,
                capture_ffn_layers=target_layers,
            )
            caps = out.get("ffn_layer_inputs") or {}
            res: dict[int, torch.Tensor] = {}
            for idx in target_layers:
                if idx not in caps:
                    continue
                h_l = caps[idx][0].float()
                pooled = h_l[1:].mean(dim=0) if h_l.shape[0] > 1 else h_l.mean(dim=0)
                if use_sem and self.semantic_head is not None:
                    vec = self.semantic_head(pooled.unsqueeze(0)).squeeze(0)
                else:
                    norm = float(pooled.norm().item())
                    vec = (pooled / norm) if norm > 1e-6 else torch.zeros_like(pooled)
                res[idx] = vec.detach().cpu()
            return res
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def grow_micro_experts(
        self,
        *,
        rank: int | None = None,
        label: str = "",
        centroid: torch.Tensor | None = None,
        centroid_by_layer: dict[int, torch.Tensor] | None = None,
        layers: Sequence[int] | None = None,
        freeze_existing: bool = True,
        learnable_gate: bool | None = None,
    ) -> dict[str, Any]:
        """Spawn zero-forgetting progressive routing micro-experts across selected layers.

        By default grows on the upper half of transformer layers (where persona, reasoning
        style, and domain specialization concentrate) and freezes older grown experts so
        new learning never overwrites previously acquired skills.
        """
        n_layers = len(self.blocks)
        if layers is None:
            target_layers = list(range(n_layers // 2, n_layers))
        else:
            target_layers = sorted({int(i) for i in layers if 0 <= int(i) < n_layers})
        if not target_layers:
            raise ValueError("no valid target layers selected for micro-expert growth")

        added = 0
        added_params = 0
        routing_dim = (
            int(self.semantic_head.out_dim)
            if (bool(getattr(self.config, "unified_semantic_routing", False)) and self.semantic_head is not None)
            else None
        )
        for idx in target_layers:
            layer_c = centroid_by_layer.get(idx, centroid) if centroid_by_layer is not None else centroid
            exp = self.blocks[idx].ffn.spawn_micro_expert(
                rank=rank,
                label=label,
                centroid=layer_c,
                freeze_existing=freeze_existing,
                routing_dim=routing_dim,
                learnable_gate=learnable_gate,
            )
            added += 1
            added_params += sum(p.numel() for p in exp.parameters())

        summary = self.parameter_summary()
        return {
            "experts_added": added,
            "layers": target_layers,
            "label": str(label or "")[:128],
            "added_params": added_params,
            "micro_experts_total": summary["micro_experts_total"],
            "grown_micro_expert_params": summary["grown_micro_expert_params"],
            "slow_backbone_params": summary["slow_backbone_params"],
            "total_live_params": summary["total_live_params"],
        }

    def micro_expert_summary(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for layer_idx, block in enumerate(self.blocks):
            for exp_idx, exp in enumerate(block.ffn.micro_experts):
                rows.append(
                    {
                        "layer": layer_idx,
                        "expert_index": exp_idx,
                        "rank": exp.rank,
                        "label": exp.label,
                        "frozen": exp.frozen,
                        "has_centroid": bool(float(exp.centroid.norm().item()) > 1e-6),
                        "params": sum(p.numel() for p in exp.parameters()),
                    }
                )
        return rows

    @torch.no_grad()
    def event_driven_learn(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        controller: EventDrivenPlasticity,
        affect: torch.Tensor | Sequence[float] | None = None,
        steps: int = 3,
        label: str = "",
        rank: int | None = None,
        allow_neurogenesis: bool = True,
        surprise_override: float | None = None,
    ) -> dict[str, Any]:
        """Event-driven plasticity step replacing fixed-clock updates: skip / local_overwrite / neurogenesis.

        Computes real next-token prediction surprise (NLL) and domain query centroid in a single
        forward pass, then dispatches:
          - ``skip``            -> zero weight writes (anti-chatter / low-surprise shield)
          - ``local_overwrite`` -> in-place Delta-Rule / fast-weight associative update
          - ``neurogenesis``    -> spawns birth-invariant micro-experts for the novel domain + fast-weight write
        """
        dev = self.tok_emb.weight.device
        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.to(device=dev, dtype=torch.long)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
        else:
            ids = torch.tensor([list(token_ids)], device=dev, dtype=torch.long)

        if ids.shape[1] < 2:
            return {
                "action": "skip",
                "reason": "too_short",
                "surprise": 0.0,
                "novelty": 0.0,
                "weight_delta": 0.0,
                "experts_added": 0,
            }

        was_training = self.training
        self.eval()
        try:
            x_in = ids[:, :-1]
            y_tgt = ids[:, 1:]
            target_layers = list(range(len(self.blocks) // 2, len(self.blocks)))
            out = self.forward(
                x_in,
                affect=affect,
                use_live_memory=True,
                return_hidden=True,
                isolate_documents=False,
                capture_ffn_layers=target_layers,
            )
            logits = out["logits"][0].float()
            nll = float(F.cross_entropy(logits, y_tgt[0], ignore_index=PAD_ID).item())
            surp = float(surprise_override) if surprise_override is not None else nll
            hidden = out["hidden"][0].float()
            pooled = hidden[1:].mean(dim=0) if hidden.shape[0] > 1 else hidden.mean(dim=0)
            use_sem = bool(getattr(self.config, "unified_semantic_routing", False)) and self.semantic_head is not None
            if use_sem and self.semantic_head is not None:
                q_vec = self.semantic_head(pooled.unsqueeze(0)).squeeze(0).detach().cpu()
            else:
                q_vec = F.normalize(pooled, p=2.0, dim=0, eps=1e-6).detach().cpu()

            rep_experts = self.blocks[-1].ffn.micro_experts
            existing_centroids = [exp.centroid.detach().cpu() for exp in rep_experts]
            decision = controller.evaluate(
                surprise=surp,
                query_vec=q_vec,
                existing_centroids=existing_centroids,
                allow_neurogenesis=allow_neurogenesis,
            )

            experts_added = 0
            mem_stats: dict[str, Any] = {"weight_delta": 0.0}
            if decision.action == "neurogenesis":
                caps = out.get("ffn_layer_inputs") or {}
                layer_centroids: dict[int, torch.Tensor] = {}
                for l_idx in target_layers:
                    if l_idx not in caps:
                        continue
                    h_l = caps[l_idx][0].float()
                    p_l = h_l[1:].mean(dim=0) if h_l.shape[0] > 1 else h_l.mean(dim=0)
                    if use_sem and self.semantic_head is not None:
                        layer_centroids[l_idx] = self.semantic_head(p_l.unsqueeze(0)).squeeze(0).detach().cpu()
                    else:
                        layer_centroids[l_idx] = F.normalize(p_l, p=2.0, dim=0, eps=1e-6).detach().cpu()
                grow_rep = self.grow_micro_experts(
                    rank=rank,
                    label=label or f"auto_domain_{len(rep_experts)}",
                    centroid=q_vec,
                    centroid_by_layer=layer_centroids or None,
                    freeze_existing=True,
                )
                experts_added = int(grow_rep["experts_added"])
                mem_stats = self.memorize_online(
                    ids, affect=affect, steps=steps, reward_scale=decision.write_scale
                )
            elif decision.action == "local_overwrite":
                mem_stats = self.memorize_online(
                    ids, affect=affect, steps=steps, reward_scale=decision.write_scale
                )

            return {
                "action": decision.action,
                "reason": decision.reason,
                "surprise": decision.surprise,
                "novelty": decision.novelty,
                "nearest_expert_index": decision.nearest_expert_index,
                "nearest_similarity": decision.nearest_similarity,
                "write_scale": decision.write_scale,
                "experts_added": experts_added,
                "weight_delta": float(mem_stats.get("weight_delta", 0.0)),
            }
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def consolidate_expert_graph(
        self,
        *,
        merge_cosine_threshold: float = 0.90,
        prune_up_norm_threshold: float = 1e-6,
        preserve_unfrozen: bool = True,
    ) -> dict[str, Any]:
        """Sleep-time topology consolidation: prune inert experts and fuse redundant high-similarity experts."""
        return consolidate_micro_expert_graph(
            self,
            merge_cosine_threshold=merge_cosine_threshold,
            prune_up_norm_threshold=prune_up_norm_threshold,
            preserve_unfrozen=preserve_unfrozen,
        )

    def expert_graph_summary(self, *, edge_threshold: float = 0.35) -> dict[str, Any]:
        """Return sparse semantic graph topology (nodes + affinity edges) of grown micro-experts."""
        return _expert_graph_summary(self, edge_threshold=edge_threshold)

    @torch.no_grad()
    def grow_bus_experts(
        self,
        *,
        rank: int | None = None,
        label: str = "",
        centroid_by_slot: dict[int, torch.Tensor] | None = None,
        freeze_existing: bool = True,
    ) -> dict[str, Any]:
        """Spawn birth-invariant portable SwiGLU micro-experts across all Canonical Soul Bus slots."""
        if int(self.config.soul_bus_dim) <= 0:
            raise ValueError("grow_bus_experts requires config.soul_bus_dim > 0")
        added = 0
        added_params = 0
        slot_ids: list[int] = []
        for block in self.blocks:
            slot = block.soul_bus
            if slot is None:
                continue
            exp = slot.spawn_bus_expert(
                rank=rank,
                label=label,
                centroid=(centroid_by_slot or {}).get(slot.slot_id),
                freeze_existing=freeze_existing,
            )
            added += 1
            added_params += sum(p.numel() for p in exp.parameters())
            slot_ids.append(slot.slot_id)
        if added == 0:
            raise ValueError("no CanonicalSoulBusSlot found on model")
        summary = self.parameter_summary()
        return {
            "experts_added": added,
            "slot_ids": slot_ids,
            "bus_dim": int(self.config.soul_bus_dim),
            "label": str(label or "")[:128],
            "added_params": added_params,
            "soul_bus_experts_total": summary["soul_bus_experts_total"],
            "total_live_params": summary["total_live_params"],
        }

    @torch.no_grad()
    def memorize_bus_online(
        self,
        input_ids: Sequence[int] | torch.Tensor,
        *,
        target_delta_by_slot: dict[int, torch.Tensor] | None = None,
        steps: int = 2,
        decay: float = 0.98,
        beta: float = 0.5,
    ) -> dict[str, Any]:
        """Write/overwrite portable Delta-Rule fast memory directly into Canonical Soul Bus slots."""
        if int(self.config.soul_bus_dim) <= 0 or not bool(getattr(self.config, "soul_bus_memory", False)):
            raise ValueError("memorize_bus_online requires config.soul_bus_dim > 0 and config.soul_bus_memory=True")
        dev = self.tok_emb.weight.device
        ids = (
            input_ids.to(device=dev, dtype=torch.long)
            if isinstance(input_ids, torch.Tensor)
            else torch.tensor([list(input_ids)], device=dev, dtype=torch.long)
        )
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        was_train = self.training
        self.eval()
        try:
            cap = self.forward(ids, use_live_memory=False, isolate_documents=False, capture_bus=True)
            bus_states = cap.get("bus_states") or {}
            slot_reports: list[dict[str, Any]] = []
            for blk in self.blocks:
                slot = blk.soul_bus
                if slot is None or not slot.enable_bus_memory:
                    continue
                z = bus_states.get(slot.slot_id)
                if z is None:
                    continue
                tgt = (target_delta_by_slot or {}).get(slot.slot_id)
                slot_reports.append(
                    slot.memorize_bus_online(z, tgt, steps=steps, decay=decay, beta=beta)
                )
            return {
                "slots_updated": len(slot_reports),
                "bus_dim": int(self.config.soul_bus_dim),
                "details": slot_reports,
            }
        finally:
            if was_train:
                self.train()

    def export_soul_cartridge(
        self,
        path: str | Path,
        *,
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        """Export portable pure-tensor Canonical Soul Bus experts (.soulbus.pt, zero text)."""
        return _export_soul_cartridge(self, path, extra_meta=extra_meta)

    @torch.no_grad()
    def mount_soul_cartridge(
        self,
        path: str | Path,
        *,
        freeze: bool = True,
        clear_existing: bool = False,
    ) -> dict[str, Any]:
        """Hot-plug a portable .soulbus.pt cartridge onto this generation's Canonical Soul Bus."""
        return _mount_soul_cartridge(self, path, freeze=freeze, clear_existing=clear_existing)

    def set_backbone_trainable(self, trainable: bool, *, include_experts: bool = False) -> None:
        """Toggle grad on base backbone weights while preserving active micro-expert trainability."""
        expert_param_ids = {
            id(p)
            for block in self.blocks
            for exp in block.ffn.micro_experts
            for p in exp.parameters()
        }
        for block in self.blocks:
            if block.soul_bus is not None:
                for exp in block.soul_bus.bus_experts:
                    for p in exp.parameters():
                        expert_param_ids.add(id(p))
        for p in self.parameters():
            if id(p) in expert_param_ids:
                if include_experts:
                    p.requires_grad = bool(trainable)
            else:
                p.requires_grad = bool(trainable)

    def parameter_summary(self) -> dict[str, Any]:
        slow_params = sum(p.numel() for p in self.parameters())
        grown_micro_expert_params = sum(block.ffn.micro_expert_param_count() for block in self.blocks)
        micro_experts_total = sum(len(block.ffn.micro_experts) for block in self.blocks)
        soul_bus_slots = sum(1 for block in self.blocks if block.soul_bus is not None)
        soul_bus_experts_total = sum(
            len(block.soul_bus.bus_experts) for block in self.blocks if block.soul_bus is not None
        )
        soul_bus_expert_params = sum(
            block.soul_bus.bus_expert_param_count() for block in self.blocks if block.soul_bus is not None
        )
        core_fast_weights = 0
        grown_fast_weights = 0
        fast_momentum = 0
        total_banks = 0
        mem_layers = 0
        for block in self.blocks:
            m = block.memory
            if isinstance(m, NeuralLongTermMemory):
                mem_layers += 1
                core_fast_weights += m.live_W1.numel() + m.live_W2.numel()
                grown_fast_weights += m.grown_param_count()
                fast_momentum += m.live_S1.numel() + m.live_S2.numel() + sum(
                    int(b["S1"].numel() + b["S2"].numel()) for b in m.grown_banks
                )
                total_banks += m.num_memory_banks
            elif isinstance(m, GatedDeltaNetLayer):
                mem_layers += 1
                core_fast_weights += m.live_S.numel()
                total_banks += 1
        fast_weights = core_fast_weights + grown_fast_weights
        mean_banks = round(total_banks / max(1, mem_layers))
        linear_layers = sum(1 for b in self.blocks if b.is_linear)
        global_layers = sum(1 for b in self.blocks if b.attn is not None and b.attn.is_global)
        local_layers = sum(1 for b in self.blocks if b.attn is not None and not b.attn.is_global)
        return {
            "arch_version": self.config.arch_version,
            "slow_backbone_params": slow_params,
            "grown_micro_expert_params": grown_micro_expert_params,
            "micro_experts_total": micro_experts_total,
            "soul_bus_dim": int(self.config.soul_bus_dim),
            "soul_bus_slots": soul_bus_slots,
            "soul_bus_experts_total": soul_bus_experts_total,
            "soul_bus_expert_params": soul_bus_expert_params,
            "core_fast_memory_weights": core_fast_weights,
            "grown_memory_weights": grown_fast_weights,
            "live_fast_memory_weights": fast_weights,
            "live_fast_memory_momentum": fast_momentum,
            "total_memory_banks": total_banks,
            "mean_memory_banks_per_layer": mean_banks,
            "total_live_params": slow_params + fast_weights,
            "n_layers": len(self.blocks),
            "linear_delta_layers": linear_layers,
            "global_attn_layers": global_layers,
            "local_attn_layers": local_layers,
            "n_kv_heads": self.config.effective_kv_heads,
            "kv_cache_mb_at_1m": round(self.config.kv_cache_bytes_for_context(1_048_576) / (1024**2), 1),
        }

    def memory_stats(self) -> dict[str, Any]:
        layers = [block.memory.live_stats() for block in self.blocks if block.memory is not None]
        total_grown = sum(int(l.get("grown_banks", 0)) for l in layers)
        total_grown_params = sum(int(l.get("grown_params", 0)) for l in layers)
        return {
            "total_updates": layers[0]["updates"] if layers else 0,
            "total_grown_banks": total_grown,
            "total_grown_params": total_grown_params,
            "mean_memory_banks": round(sum(l.get("memory_banks", 1) for l in layers) / max(1, len(layers)), 2),
            "mean_drift_from_init": sum(l["drift_from_init"] for l in layers) / max(1, len(layers)),
            "mean_w1_norm": sum(l["w1_norm"] for l in layers) / max(1, len(layers)),
            "mean_w2_norm": sum(l["w2_norm"] for l in layers) / max(1, len(layers)),
            "layers": layers,
        }

    def save_soul(
        self,
        soul_dir: str | Path,
        *,
        tokenizer: ByteBPETokenizer | None = None,
        extra_meta: dict[str, Any] | None = None,
        write_meta_file: bool = True,
        state_dict_override: dict[str, Any] | None = None,
        trainer_state_id: str | None = None,
    ) -> Path:
        """Atomically persist config, slow weights, live fast memory, AND dynamically grown structures."""
        root = Path(soul_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.config.save(root / "config.json")
        if tokenizer is not None:
            tokenizer.save(root / "tokenizer.json")

        grown_banks = [
            block.memory.export_grown_banks() if block.memory is not None else [] for block in self.blocks
        ]
        has_grown = any(bool(layer_b) for layer_b in grown_banks)
        micro_experts_spec = [
            [exp.export_spec() for exp in block.ffn.micro_experts]
            for block in self.blocks
        ]
        has_micro_experts = any(bool(layer_e) for layer_e in micro_experts_spec)
        moe_extra_banks_spec = [
            [bank.export_spec() for bank in block.ffn.extra_moe_banks]
            if isinstance(block.ffn, SparseMoESwiGLU)
            else []
            for block in self.blocks
        ]
        has_moe_extra = any(bool(layer_b) for layer_b in moe_extra_banks_spec)
        soul_bus_experts_spec = [
            [
                {**exp.export_spec(), "src_bus_dim": int(getattr(exp, "src_bus_dim", block.soul_bus.bus_dim))}
                for exp in block.soul_bus.bus_experts
            ]
            if block.soul_bus is not None
            else []
            for block in self.blocks
        ]
        has_bus_experts = any(bool(layer_e) for layer_e in soul_bus_experts_spec)
        soul_bus_mem_spec = [
            int(block.soul_bus.bus_mem_src_heads)
            if (block.soul_bus is not None and block.soul_bus.enable_bus_memory)
            else 0
            for block in self.blocks
        ]
        has_bus_mem_spec = any(v > 0 for v in soul_bus_mem_spec)
        payload: dict[str, Any] = {
            "format_version": 4,
            "config": self.config.to_dict(),
            "state_dict": state_dict_override if state_dict_override is not None else self.state_dict(),
            "meta": extra_meta or {},
            "trainer_state_id": trainer_state_id or "",
        }
        if has_grown:
            payload["grown_banks"] = grown_banks
        if has_micro_experts:
            payload["micro_experts_spec"] = micro_experts_spec
        if has_moe_extra:
            payload["moe_extra_banks_spec"] = moe_extra_banks_spec
        if has_bus_experts:
            payload["soul_bus_experts_spec"] = soul_bus_experts_spec
        if has_bus_mem_spec:
            payload["soul_bus_mem_spec"] = soul_bus_mem_spec
        target = root / "soul.pt"
        tmp = root / "soul.pt.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, target)
        if write_meta_file and extra_meta is not None:
            meta_tmp = root / "meta.json.tmp"
            meta_tmp.write_text(json.dumps(extra_meta, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(meta_tmp, root / "meta.json")
        return target

    @classmethod
    def load_soul(
        cls,
        soul_dir: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> tuple[AdharaNeuralBrain, ByteBPETokenizer, dict[str, Any]]:
        """Load a v4 soul checkpoint (slow weights + live fast memory + any grown memory banks + tokenizer)."""
        root = Path(soul_dir)
        ckpt_path = root / "soul.pt"
        try:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except Exception:
            payload = torch.load(ckpt_path, map_location="cpu")
        config = NeuralBrainConfig.from_dict(payload["config"])
        model = cls(config)
        saved_experts = payload.get("micro_experts_spec")
        if isinstance(saved_experts, list):
            for block, layer_specs in zip(model.blocks, saved_experts):
                if not isinstance(layer_specs, list):
                    continue
                for spec in layer_specs:
                    if isinstance(spec, dict):
                        exp = block.ffn.spawn_micro_expert(
                            rank=int(spec.get("rank", 8)),
                            label=str(spec.get("label", "")),
                            freeze_existing=False,
                            created_at=spec.get("created_at"),
                            frozen=bool(spec.get("frozen", False)),
                            learnable_gate=bool(spec.get("learnable_gate", False)),
                        )
                        if "routing_dim" in spec:
                            exp.routing_dim = min(exp.d_model, max(1, int(spec["routing_dim"])))
        saved_moe_extra = payload.get("moe_extra_banks_spec")
        if isinstance(saved_moe_extra, list):
            for block, layer_banks in zip(model.blocks, saved_moe_extra):
                if not isinstance(block.ffn, SparseMoESwiGLU) or not isinstance(layer_banks, list):
                    continue
                for spec in layer_banks:
                    if isinstance(spec, dict):
                        block.ffn.append_moe_bank(
                            num_new_experts=int(spec.get("num_experts", 4)),
                            top_k=int(spec.get("top_k", 2)),
                            expert_hidden=int(spec.get("expert_hidden", block.ffn.expert_hidden)),
                        )
        saved_bus_experts = payload.get("soul_bus_experts_spec")
        if isinstance(saved_bus_experts, list):
            for block, layer_specs in zip(model.blocks, saved_bus_experts):
                if block.soul_bus is None or not isinstance(layer_specs, list):
                    continue
                for spec in layer_specs:
                    if isinstance(spec, dict):
                        exp = block.soul_bus.spawn_bus_expert(
                            rank=int(spec.get("rank", 8)),
                            label=str(spec.get("label", "")),
                            freeze_existing=False,
                            created_at=spec.get("created_at"),
                            frozen=bool(spec.get("frozen", False)),
                        )
                        exp.src_bus_dim = min(
                            block.soul_bus.bus_dim, int(spec.get("src_bus_dim", block.soul_bus.bus_dim))
                        )
        saved_bus_mem_spec = payload.get("soul_bus_mem_spec")
        if isinstance(saved_bus_mem_spec, list):
            for block, src_h in zip(model.blocks, saved_bus_mem_spec):
                if block.soul_bus is not None and block.soul_bus.enable_bus_memory and int(src_h) > 0:
                    block.soul_bus.bus_mem_src_heads = min(block.soul_bus.bus_mem_heads, int(src_h))
        model.load_state_dict(payload["state_dict"], strict=True)
        if dtype is not None:
            model = model.to(device=device, dtype=dtype)
        else:
            model = model.to(device=device)
        saved_grown = payload.get("grown_banks")
        if isinstance(saved_grown, list):
            for block, layer_banks in zip(model.blocks, saved_grown):
                if block.memory is not None:
                    block.memory.load_grown_banks(layer_banks)
        tok_path = root / "tokenizer.json"
        tokenizer = ByteBPETokenizer.load(tok_path) if tok_path.is_file() else ByteBPETokenizer()
        meta = dict(payload.get("meta") or {})
        model._trainer_state_id = payload.get("trainer_state_id")
        return model, tokenizer, meta
