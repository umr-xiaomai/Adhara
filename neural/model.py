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
from .memory_layer import NeuralLongTermMemory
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
        self.dropout = float(config.dropout)

        # Packed QKV projection: [Q (q_dim), K (kv_dim), V (kv_dim)].
        # When n_kv_heads == n_heads (legacy checkpoints), shape is identically (3*d_model, d_model).
        self.qkv_proj = nn.Linear(self.d_model, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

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
        disable_dropout: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv_proj(x)
        q_raw, k_raw, v_raw = torch.split(qkv, [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q_raw.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, T, Dh)
        k = k_raw.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B, H_kv, T, Dh)
        v = v_raw.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        total_k = k.shape[2]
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
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.rank = max(4, int(rank))
        self.label = str(label or "")[:128]
        self.created_at = float(time.time() if created_at is None else created_at)
        self.frozen = bool(frozen)

        self.down = nn.Linear(self.d_model, self.rank, bias=False)
        self.gate = nn.Linear(self.d_model, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.d_model, bias=False)
        self.register_buffer("centroid", torch.zeros(self.d_model, dtype=torch.float32))

        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.normal_(self.gate.weight, std=0.02)
        nn.init.zeros_(self.up.weight)  # Exact zero perturbation at birth
        if self.frozen:
            self.set_frozen(True)

    def set_frozen(self, frozen: bool) -> None:
        self.frozen = bool(frozen)
        for p in self.parameters():
            p.requires_grad = not self.frozen

    @torch.no_grad()
    def set_centroid(self, vector: torch.Tensor) -> None:
        vec = vector.detach().to(device=self.centroid.device, dtype=torch.float32).reshape(-1)
        if vec.numel() != self.d_model:
            raise ValueError(f"centroid must have {self.d_model} elements, got {vec.numel()}")
        norm = float(vec.norm().item())
        if norm > 1e-6:
            self.centroid.copy_(vec / norm)
        else:
            self.centroid.zero_()

    def export_spec(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "label": self.label,
            "created_at": self.created_at,
            "frozen": self.frozen,
        }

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
    ) -> SwiGLUMicroExpert:
        if freeze_existing:
            for existing in self.micro_experts:
                existing.set_frozen(True)
        eff_rank = int(rank) if rank is not None else min(64, max(8, self.d_model // 16))
        dev = self.w1.weight.device
        dt = self.w1.weight.dtype
        expert = SwiGLUMicroExpert(
            self.d_model,
            eff_rank,
            label=label,
            created_at=created_at,
            frozen=frozen,
        ).to(device=dev, dtype=dt)
        expert.centroid = expert.centroid.to(device=dev, dtype=torch.float32)
        if centroid is not None:
            expert.set_centroid(centroid)
        self.micro_experts.append(expert)
        return expert

    def micro_expert_param_count(self) -> int:
        return sum(p.numel() for exp in self.micro_experts for p in exp.parameters())

    @staticmethod
    def _causal_prefix_query(
        x: torch.Tensor,
        *,
        prefix_state: tuple[torch.Tensor, int] | None = None,
        doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, int]]:
        """Compute strictly causal unit-normalized prefix mean queries (B, T, D)."""
        bsz, seq_len, _ = x.shape
        x_f = x.float()
        if doc_ids is not None and prefix_state is None and seq_len > 1:
            # Segment-wise causal cumulative mean inside each <BOS>-delimited document
            if bool((doc_ids[:, -1] != doc_ids[:, 0]).any()):
                q_rows: list[torch.Tensor] = []
                last_sums: list[torch.Tensor] = []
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
                        seg_steps = torch.arange(
                            1, end - start + 1, device=x.device, dtype=torch.float32
                        ).unsqueeze(-1)
                        seg_sum = seg.cumsum(dim=0)
                        q_b[start:end] = F.normalize(seg_sum / seg_steps, p=2.0, dim=-1, eps=1e-6)
                        if end == seq_len:
                            last_sums.append(seg_sum[-1:])
                        start = end
                    q_rows.append(q_b)
                q_norm = torch.stack(q_rows, dim=0)
                return q_norm, (torch.stack(last_sums, dim=0).detach(), seq_len)

        if prefix_state is not None:
            prev_sum, prev_cnt = prefix_state
            running_sum = prev_sum.to(device=x.device, dtype=torch.float32) + x_f.cumsum(dim=1)
            steps = torch.arange(1, seq_len + 1, device=x.device, dtype=torch.float32).view(1, seq_len, 1) + float(
                prev_cnt
            )
            new_cnt = int(prev_cnt) + seq_len
        else:
            running_sum = x_f.cumsum(dim=1)
            steps = torch.arange(1, seq_len + 1, device=x.device, dtype=torch.float32).view(1, seq_len, 1)
            new_cnt = seq_len

        q_norm = F.normalize(running_sum / steps, p=2.0, dim=-1, eps=1e-6)
        return q_norm, (running_sum[:, -1:, :].detach(), new_cnt)

    def forward(
        self,
        x: torch.Tensor,
        *,
        prefix_state: tuple[torch.Tensor, int] | None = None,
        doc_ids: torch.Tensor | None = None,
        return_prefix: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, int] | None]:
        base = self.w2(F.silu(self.w1(x)) * self.w3(x))
        n_exp = len(self.micro_experts)
        if n_exp == 0:
            return (base, None) if return_prefix else base

        # Strictly causal prefix-mean query + independent non-competing per-expert residual gates:
        # (1) zero future-token leakage and exact prefill/KV-cache decode equivalence;
        # (2) no cross-expert softmax dilution or Top-K eviction -> exact 0.0 birth invariance
        #     even when previously grown experts are already trained.
        q_norm, new_prefix = self._causal_prefix_query(x, prefix_state=prefix_state, doc_ids=doc_ids)
        centroids = torch.stack([exp.centroid.float() for exp in self.micro_experts], dim=0)  # (E, d_model)
        c_norms = centroids.norm(dim=-1)  # (E,)
        sims = torch.matmul(q_norm, centroids.transpose(0, 1))  # (B, T, E)
        uninit = c_norms <= 1e-6
        gates = torch.sigmoid(6.0 * (sims - 0.25))
        gates = torch.where(sims > 0.0, gates, torch.zeros_like(gates))
        if bool(uninit.any()):
            gates = torch.where(uninit.view(1, 1, -1), torch.full_like(gates, 0.5), gates)
        gates = gates.to(dtype=base.dtype)

        delta = torch.zeros_like(base)
        for exp_id, expert in enumerate(self.micro_experts):
            gate_w = gates[..., exp_id : exp_id + 1]  # (B, T, 1)
            if not bool((gate_w > 0).any()):
                continue
            delta = delta + gate_w * expert(x)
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
    """Cognitive layer combining Causal Attention + Live VRAM Neural Memory + SwiGLU + Affect AdaLN."""

    def __init__(self, config: NeuralBrainConfig, *, layer_idx: int = 0) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.norm1 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config, layer_idx=self.layer_idx)

        self.norm2 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.memory = NeuralLongTermMemory(config)

        self.norm3 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLU(config)

        # AdaLN modulation driven by Homeostasis emotion embedding (compact bottleneck avoids VRAM bloat)
        self.affect_mod = nn.Linear(config.affect_embed_dim, 6 * config.d_model, bias=True)
        nn.init.normal_(self.affect_mod.weight, std=0.01)
        nn.init.zeros_(self.affect_mod.bias)

    @staticmethod
    def _modulate(h: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def _memory_input(
        self,
        x: torch.Tensor,
        affect_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
        disable_dropout: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        shift1, scale1, shift2, scale2, shift3, scale3 = self.affect_mod(affect_emb).chunk(6, dim=-1)
        h1 = self._modulate(self.norm1(x), shift1, scale1)
        attn_out, present_kv = self.attn(
            h1, cos, sin, kv_cache=kv_cache, attn_mask=attn_mask, disable_dropout=disable_dropout
        )
        x = x + attn_out
        h2 = self._modulate(self.norm2(x), shift2, scale2)
        return x, h2, shift3, scale3, present_kv

    def _memory_residual(
        self,
        x: torch.Tensor,
        mem_out: torch.Tensor,
        shift: torch.Tensor,
        scale: torch.Tensor,
        *,
        ffn_prefix: tuple[torch.Tensor, int] | None = None,
        doc_ids: torch.Tensor | None = None,
        return_prefix: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, int] | None]:
        x = x + mem_out
        h3 = self._modulate(self.norm3(x), shift, scale)
        if return_prefix:
            ffn_out, new_ffn_prefix = self.ffn(h3, prefix_state=ffn_prefix, doc_ids=doc_ids, return_prefix=True)
            return x + ffn_out, new_ffn_prefix
        return x + self.ffn(h3, prefix_state=ffn_prefix, doc_ids=doc_ids, return_prefix=False)

    def forward(
        self,
        x: torch.Tensor,
        affect: torch.Tensor,
        affect_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        use_live_memory: bool = False,
        kv_cache: tuple[Any, ...] | None = None,
        attn_mask: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[Any, ...]]:
        attn_kv = (kv_cache[0], kv_cache[1]) if kv_cache is not None else None
        ffn_prefix = kv_cache[2] if (kv_cache is not None and len(kv_cache) > 2) else None
        mem_prefix = kv_cache[3] if (kv_cache is not None and len(kv_cache) > 3) else None
        x, h2, shift3, scale3, present_kv = self._memory_input(
            x, affect_emb, cos, sin, kv_cache=attn_kv, attn_mask=attn_mask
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
            x, mem_out, shift3, scale3, ffn_prefix=ffn_prefix, doc_ids=doc_ids, return_prefix=True
        )
        if new_ffn_prefix is not None or new_mem_prefix is not None:
            full_kv: tuple[Any, ...] = (present_kv[0], present_kv[1], new_ffn_prefix, new_mem_prefix)
        else:
            full_kv = present_kv
        return x, mem_surprise, full_kv

    def recall_step(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        affect: torch.Tensor,
        affect_emb: torch.Tensor,
        state: tuple[torch.Tensor, ...] | None,
        *,
        write: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply one message to this layer and return its updated episode state."""
        bsz = x.shape[0]
        x, h2, shift3, scale3, _ = self._memory_input(
            x, affect_emb.expand(bsz, -1), cos, sin, disable_dropout=True
        )
        mem_out, state = self.memory.episode_step(
            h2, affect.expand(bsz, -1), state, write=write, steps=3
        )
        return (self._memory_residual(x, mem_out, shift3, scale3), *state)

    @torch.no_grad()
    def memorize_step(
        self,
        x: torch.Tensor,
        affect: torch.Tensor,
        affect_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        steps: int = 3,
        reward_scale: float = 1.0,
        allow_grow: bool = False,
        growth_drift_threshold: float = 1.35,
        growth_surprise_threshold: float = 0.25,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Forward through attention, update this layer's live VRAM memory, then continue through FFN."""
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
        self.affect_encoder = AffectEncoder(config.affect_dim, config.affect_embed_dim)
        self.blocks = nn.ModuleList([AdharaBlock(config, layer_idx=idx) for idx in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Learned continuous latent state head:
        # - Legacy 4D checkpoints: outputs [valence_delta, arousal] (dim=2) for strict state_dict compatibility
        # - v4.3 unlabeled latent state (default 16D): outputs [candidate (D), update_gate (D)] (dim=2*D)
        affect_out_dim = 2 if int(config.affect_dim) == 4 else 2 * int(config.affect_dim)
        self.affect_head = nn.Sequential(
            nn.Linear(config.d_model, max(32, config.d_model // 2)),
            nn.SiLU(),
            nn.Linear(max(32, config.d_model // 2), affect_out_dim),
        )

        nn.init.normal_(self.tok_emb.weight, std=0.02)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=0.02)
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
        """Exact attention window available at inference (2x NTK extrapolation on 2K+/4K+ long-context models)."""
        base = int(self.config.max_seq_len)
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
    ) -> torch.Tensor:
        target_dim = int(self.config.affect_dim)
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

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        affect: torch.Tensor | Sequence[float] | None = None,
        targets: torch.Tensor | None = None,
        use_live_memory: bool = False,
        past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_hidden: bool = False,
        isolate_documents: bool = True,
        recall_writes: tuple[torch.Tensor, ...] | None = None,
    ) -> dict[str, Any]:
        """Run the model or, with ``recall_writes``, run one isolated recall episode.

        Each support is an unpadded (1, T) token tensor. Query rows share the written
        state and use the default affect. The episode returns ``logits`` (B, T, V)
        and, if requested, the normalized query activations as ``hidden``.
        """
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (B, T), got {tuple(input_ids.shape)}")
        if recall_writes is not None:
            if use_live_memory or past_kv is not None or targets is not None:
                raise ValueError("recall_writes requires use_live_memory=False, past_kv=None, and targets=None")
            return self._forward_recall(input_ids, recall_writes, affect, return_hidden=return_hidden)
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        x = self.tok_emb(input_ids)
        affect_t = self._normalize_affect(affect, bsz, device, x.dtype)
        affect_emb = self.affect_encoder(affect_t)

        # Global layers always hold exact total token count even when local sliding-window layers trim KV!
        offset = (
            max((int(kv[0].shape[2]) for kv in past_kv if kv is not None), default=0)
            if past_kv is not None and len(past_kv) > 0
            else 0
        )
        cos, sin = self._get_rope(seq_len, offset, device)

        # Block-diagonal causal mask across <BOS> document boundaries during packed stream training/eval:
        # prevents cross-document attention leakage (e.g. English code leaking into Chinese chat).
        attn_mask: torch.Tensor | None = None
        doc_ids: torch.Tensor | None = None
        if isolate_documents and past_kv is None and seq_len > 1 and not use_live_memory:
            doc_ids = (input_ids == BOS_ID).cumsum(dim=-1)
            same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
            causal = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
            bool_mask = (same_doc & causal).unsqueeze(1)
            if device.type == "npu":
                # PyTorch 2.1 + CANN 8.0 torch_npu SDPA prefers additive float masks matching active autocast dtype
                # (avoid passing fp32 masks with fp16 QKV, which causes 910A SDPA memory blowup / AICore errors).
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

        present_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        surprises: list[torch.Tensor] = []

        use_ckpt = self.gradient_checkpointing and self.training and past_kv is None and not use_live_memory

        for idx, block in enumerate(self.blocks):
            layer_past = past_kv[idx] if past_kv is not None else None
            if use_ckpt:
                def _run_block(
                    h_in: torch.Tensor,
                    aff_in: torch.Tensor,
                    aff_emb_in: torch.Tensor,
                    blk: AdharaBlock = block,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    h_out, surp_out, _ = blk(
                        h_in,
                        aff_in,
                        aff_emb_in,
                        cos,
                        sin,
                        use_live_memory=False,
                        kv_cache=None,
                        attn_mask=attn_mask,
                        doc_ids=doc_ids,
                    )
                    return h_out, surp_out

                x, surp = grad_checkpoint_fn(_run_block, x, affect_t, affect_emb, use_reentrant=False)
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
                )
                present_kv.append(kv)
                surprises.append(surp)

        h_final = self.final_norm(x)
        logits = self.lm_head(h_final)

        pooled = h_final[:, -1, :]
        affect_raw = self.affect_head(pooled)
        dim = int(self.config.affect_dim)
        if dim == 4:
            predicted_affect = torch.stack(
                [torch.tanh(affect_raw[..., 0]), torch.sigmoid(affect_raw[..., 1])], dim=-1
            )
        else:
            cand = torch.tanh(affect_raw[..., :dim])
            gate = torch.sigmoid(affect_raw[..., dim:] - 1.5)
            predicted_affect = torch.cat([cand, gate], dim=-1)

        loss = None
        if targets is not None:
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=PAD_ID,
            )
            if dim != 4:
                # Tiny self-supervised latent alignment keeps affect_head trained end-to-end
                # (zero human emotion labels, zero dead parameters in HCCL/NCCL DDP).
                state_aux = F.mse_loss(predicted_affect[..., :dim].float(), affect_t.float())
                gate_reg = (predicted_affect[..., dim:].float() - 0.2).pow(2).mean()
                loss = ce_loss + 0.01 * state_aux + 0.005 * gate_reg
            else:
                loss = ce_loss

        out: dict[str, Any] = {
            "logits": logits,
            "loss": loss,
            "memory_surprise": torch.stack(surprises).detach().mean(),
            "present_kv": present_kv,
            "predicted_affect": predicted_affect,
        }
        if return_hidden:
            out["hidden"] = h_final
        return out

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
        if affect is not None:
            query_affect = self._normalize_affect(affect, bsz, device, dtype)
            if not torch.equal(query_affect, affect_t.expand(bsz, -1)):
                raise ValueError("recall_writes requires the default affect")
        affect_emb = self.affect_encoder(affect_t)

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
                x, *states[layer_idx] = step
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
            affect_emb = self.affect_encoder(affect_t)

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

            out = self.forward(ids, affect=affect, use_live_memory=use_live_memory, past_kv=None)
            past_kv = out["present_kv"]
            logits = out["logits"][:, -1, :]
            predicted_affect = out["predicted_affect"][0].float().tolist()
            memory_surprise = float(out["memory_surprise"].float().item())

            max_gen = max(1, min(int(max_new_tokens), eff_ctx - ids.shape[1]))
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
            out = self.forward(ids, affect=affect, use_live_memory=use_live_memory, past_kv=None)
            past_kv = out["present_kv"]
            logits = out["logits"][:, -1, :]
            predicted_affect = out["predicted_affect"][0].float().tolist()
            memory_surprise = float(out["memory_surprise"].float().item())

            cur_len = ids.shape[1]
            # Phase 1: internal thought generation until AI_ID (or max_think_tokens)
            think_budget = max(1, min(int(max_think_tokens), eff_ctx - cur_len - 2))
            think_stopped = "max_think_tokens"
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
                step_out = self.forward(next_t, affect=affect, use_live_memory=use_live_memory, past_kv=past_kv)
                past_kv = step_out["present_kv"]
                logits = step_out["logits"][:, -1, :]

            # Feed atomic <AI> transition token into the same KV cache so reply attends directly to thought
            ai_t = torch.tensor([[AI_ID]], device=device, dtype=torch.long)
            ai_out = self.forward(ai_t, affect=affect, use_live_memory=use_live_memory, past_kv=past_kv)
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
                step_out = self.forward(next_t, affect=affect, use_live_memory=use_live_memory, past_kv=past_kv)
                past_kv = step_out["present_kv"]
                logits = step_out["logits"][:, -1, :]

            return {
                "prompt_ids": ids[0].tolist(),
                "thought_token_ids": thought_ids,
                "new_token_ids": reply_ids,
                "full_token_ids": ids[0].tolist() + thought_ids + [AI_ID] + reply_ids,
                "predicted_affect": predicted_affect,
                "memory_surprise": memory_surprise,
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
            out = self.forward(ids, affect=affect, use_live_memory=use_live_memory, past_kv=None)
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

            if chose_to_think:
                if on_event is not None:
                    on_event({"type": "think_start", "think_probability": think_prob})
                # Emit <MEM> into KV-cache and think internally until <AI>
                mem_t = torch.tensor([[MEM_ID]], device=device, dtype=torch.long)
                mem_out = self.forward(mem_t, affect=affect, use_live_memory=use_live_memory, past_kv=past_kv)
                past_kv = mem_out["present_kv"]
                logits = mem_out["logits"][:, -1, :]
                cur_len += 1

                seen_think = set(int(t) for t in ids[0].tolist())
                think_budget = max(1, min(int(max_think_tokens), eff_ctx - cur_len - 2))
                think_stopped = "max_think_tokens"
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
                    step_out = self.forward(next_t, affect=affect, use_live_memory=use_live_memory, past_kv=past_kv)
                    past_kv = step_out["present_kv"]
                    logits = step_out["logits"][:, -1, :]

                if on_event is not None:
                    on_event({"type": "think_end"})

            # Transition cleanly into spoken reply via <AI> on the same KV-cache
            ai_t = torch.tensor([[AI_ID]], device=device, dtype=torch.long)
            ai_out = self.forward(ai_t, affect=affect, use_live_memory=use_live_memory, past_kv=past_kv)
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
                step_out = self.forward(next_t, affect=affect, use_live_memory=use_live_memory, past_kv=past_kv)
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
                "thought_stopped_reason": think_stopped,
                "stopped_reason": reply_stopped,
            }
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def sync_live_memory_from_init(self) -> None:
        for block in self.blocks:
            block.memory.sync_live_from_init()

    @torch.no_grad()
    def relax_live_memory(self, blend: float = 0.15) -> None:
        for block in self.blocks:
            block.memory.relax_live_memory(blend=blend)

    @torch.no_grad()
    def grow_memory_banks(self, count: int = 1) -> dict[str, int]:
        """Explicitly grow N brand-new fast-weight memory banks across every layer (neurogenesis)."""
        added = 0
        for _ in range(max(1, int(count))):
            for block in self.blocks:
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

        self.config.n_layers = new_n
        for idx in range(old_n, new_n):
            blk = AdharaBlock(self.config, layer_idx=idx).to(device=dev, dtype=dt)
            # Zero-init residual output projections -> exact identity pass-through at birth!
            blk.attn.o_proj.weight.zero_()
            blk.memory.o_proj.weight.zero_()
            blk.ffn.w2.weight.zero_()
            self.blocks.append(blk)

        # Ensure final layer is always global so KV-cache global position tracking stays exact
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
    ) -> torch.Tensor:
        """Compute a unit-normalized d_model sentence embedding using Adhara's own neural states."""
        dev = self.tok_emb.weight.device
        raw = str(text or "").strip()
        if not raw:
            return torch.zeros(self.config.d_model, dtype=torch.float32, device="cpu")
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
            norm = float(pooled.norm().item())
            vec = (pooled / norm) if norm > 1e-6 else torch.zeros_like(pooled)
            return vec.detach().cpu()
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
        layers: Sequence[int] | None = None,
        freeze_existing: bool = True,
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
        for idx in target_layers:
            exp = self.blocks[idx].ffn.spawn_micro_expert(
                rank=rank,
                label=label,
                centroid=centroid,
                freeze_existing=freeze_existing,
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

    def set_backbone_trainable(self, trainable: bool, *, include_experts: bool = False) -> None:
        """Toggle grad on base backbone weights while preserving active micro-expert trainability."""
        expert_param_ids = {
            id(p)
            for block in self.blocks
            for exp in block.ffn.micro_experts
            for p in exp.parameters()
        }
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
        core_fast_weights = sum(
            block.memory.live_W1.numel() + block.memory.live_W2.numel() for block in self.blocks
        )
        grown_fast_weights = sum(block.memory.grown_param_count() for block in self.blocks)
        fast_weights = core_fast_weights + grown_fast_weights
        fast_momentum = sum(
            block.memory.live_S1.numel()
            + block.memory.live_S2.numel()
            + sum(int(b["S1"].numel() + b["S2"].numel()) for b in block.memory.grown_banks)
            for block in self.blocks
        )
        total_banks = sum(block.memory.num_memory_banks for block in self.blocks)
        mean_banks = round(total_banks / max(1, len(self.blocks)))
        global_layers = sum(1 for b in self.blocks if b.attn.is_global)
        return {
            "slow_backbone_params": slow_params,
            "grown_micro_expert_params": grown_micro_expert_params,
            "micro_experts_total": micro_experts_total,
            "core_fast_memory_weights": core_fast_weights,
            "grown_memory_weights": grown_fast_weights,
            "live_fast_memory_weights": fast_weights,
            "live_fast_memory_momentum": fast_momentum,
            "total_memory_banks": total_banks,
            "mean_memory_banks_per_layer": mean_banks,
            "total_live_params": slow_params + fast_weights,
            "n_layers": len(self.blocks),
            "global_attn_layers": global_layers,
            "local_attn_layers": len(self.blocks) - global_layers,
            "n_kv_heads": self.config.effective_kv_heads,
            "kv_cache_mb_at_1m": round(self.config.kv_cache_bytes_for_context(1_048_576) / (1024**2), 1),
        }

    def memory_stats(self) -> dict[str, Any]:
        layers = [block.memory.live_stats() for block in self.blocks]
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
    ) -> Path:
        """Atomically persist config, slow weights, live fast memory, AND dynamically grown memory banks."""
        root = Path(soul_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.config.save(root / "config.json")
        if tokenizer is not None:
            tokenizer.save(root / "tokenizer.json")

        grown_banks = [block.memory.export_grown_banks() for block in self.blocks]
        has_grown = any(bool(layer_b) for layer_b in grown_banks)
        micro_experts_spec = [
            [exp.export_spec() for exp in block.ffn.micro_experts]
            for block in self.blocks
        ]
        has_micro_experts = any(bool(layer_e) for layer_e in micro_experts_spec)
        payload: dict[str, Any] = {
            "format_version": 4,
            "config": self.config.to_dict(),
            "state_dict": self.state_dict(),
            "meta": extra_meta or {},
        }
        if has_grown:
            payload["grown_banks"] = grown_banks
        if has_micro_experts:
            payload["micro_experts_spec"] = micro_experts_spec
        target = root / "soul.pt"
        tmp = root / "soul.pt.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, target)
        if extra_meta is not None:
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
                        block.ffn.spawn_micro_expert(
                            rank=int(spec.get("rank", 8)),
                            label=str(spec.get("label", "")),
                            freeze_existing=False,
                            created_at=spec.get("created_at"),
                            frozen=bool(spec.get("frozen", False)),
                        )
        model.load_state_dict(payload["state_dict"], strict=True)
        if dtype is not None:
            model = model.to(device=device, dtype=dtype)
        else:
            model = model.to(device=device)
        saved_grown = payload.get("grown_banks")
        if isinstance(saved_grown, list):
            for block, layer_banks in zip(model.blocks, saved_grown):
                block.memory.load_grown_banks(layer_banks)
        tok_path = root / "tokenizer.json"
        tokenizer = ByteBPETokenizer.load(tok_path) if tok_path.is_file() else ByteBPETokenizer()
        meta = dict(payload.get("meta") or {})
        return model, tokenizer, meta
