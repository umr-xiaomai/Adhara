"""Layerless autonomous sequence operator pool for Adhara-SRG (Self-Routing Graph).

Eliminates fixed Transformer layer schedules: exact M-RoPE causal attention operators
(LatentAttnOp) and linear-time chunkwise WY Gated DeltaNet operators (DeltaRecurrentOp)
coexist in one spherical routing-state space and are selected dynamically per token,
per routing step.

A compact per-step SharedLatentKV projection (d_kv_latent) guarantees:
1. Any token routing to any attention operator at step s observes all preceding tokens
   1..t at step s with zero dropped history.
2. Autoregressive decoding caches only one d_kv_latent vector per step regardless of
   how many sequence operators exist or which ones future tokens choose to invoke.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SRGConfig
from .device_utils import autocast_disabled


class RMSNorm(nn.Module):
    """Minimal FP32-safe RMSNorm."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(x.dtype) * self.weight.to(x.dtype)


def build_text_pos_coords(
    batch_size: int,
    seq_len: int,
    *,
    offset: int = 0,
    pos_ndims: int = 3,
    device: torch.device,
) -> torch.Tensor:
    """Build default (t, 0, 0) coordinates for text tokens (3D M-RoPE ready)."""
    t_pos = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
    coords = torch.zeros((batch_size, seq_len, pos_ndims), device=device, dtype=torch.float32)
    coords[:, :, 0] = t_pos.unsqueeze(0)
    return coords


def apply_mrope(
    x: torch.Tensor,
    pos_coords: torch.Tensor,
    *,
    theta: float = 10000.0,
) -> torch.Tensor:
    """Apply multi-dimensional rotary position embeddings (M-RoPE) in FP32."""
    _, _, _, head_dim = x.shape
    half = head_dim // 2
    p_dims = pos_coords.shape[-1]

    if p_dims >= 3 and half >= 3:
        spatial_each = max(1, half // 4)
        t_pairs = half - 2 * spatial_each
        sections = (t_pairs, spatial_each, spatial_each)
        axes = (0, 1, 2)
    else:
        sections = (half,)
        axes = (0,)

    angles_parts: list[torch.Tensor] = []
    for n_pairs, axis_idx in zip(sections, axes):
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, n_pairs, device=x.device, dtype=torch.float32) / max(1, n_pairs))
        )
        pos_axis = pos_coords[:, :, axis_idx].float()
        angles_parts.append(pos_axis.unsqueeze(-1) * inv_freq.view(1, 1, n_pairs))

    angles = torch.cat(angles_parts, dim=-1).unsqueeze(1)
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    x_f = x.float()
    x1 = x_f[..., :half]
    x2 = x_f[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


def _invert_unit_lower_triangular(strict_lower: torch.Tensor) -> torch.Tensor:
    """Compute exact (I + L)^{-1} for strictly lower-triangular L via block doubling."""
    c_len = int(strict_lower.shape[-1])
    if c_len < 2 or (c_len & (c_len - 1)) != 0:
        raise ValueError(f"chunk size must be a power of 2 >= 2, got {c_len}")
    batch_shape = strict_lower.shape[:-2]
    t_blocks = torch.ones(
        (*batch_shape, c_len, 1, 1),
        device=strict_lower.device,
        dtype=strict_lower.dtype,
    )
    b = 1
    while b < c_len:
        two_b = 2 * b
        n_pairs = c_len // two_b
        t_11 = t_blocks[..., 0::2, :, :]
        t_22 = t_blocks[..., 1::2, :, :]
        l_diag = (
            strict_lower.reshape(*batch_shape, n_pairs, two_b, n_pairs, two_b)
            .diagonal(dim1=-4, dim2=-2)
            .movedim(-1, -3)
        )
        a_21 = l_diag[..., b:, :b]
        t_21 = -torch.matmul(t_22, torch.matmul(a_21, t_11))
        zeros = torch.zeros_like(t_11)
        top = torch.cat([t_11, zeros], dim=-1)
        bot = torch.cat([t_21, t_22], dim=-1)
        t_blocks = torch.cat([top, bot], dim=-2)
        b = two_b
    return t_blocks.squeeze(-3)


def _safe_causal_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Call causal SDPA with automatic math fallback when a GPU build lacks flash_attn libraries."""
    try:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    except RuntimeError as exc:
        if "flash_attn" not in str(exc).lower() or not q.is_cuda:
            raise
        if hasattr(torch.backends, "cuda"):
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


class LatentAttnOp(nn.Module):
    """Exact causal M-RoPE attention operator reading from per-step SharedLatentKV."""

    def __init__(self, config: SRGConfig, op_id: int) -> None:
        super().__init__()
        self.op_id = int(op_id)
        self.d_model = int(config.d_model)
        self.d_routing = int(config.d_routing)
        self.d_kv_latent = int(config.d_kv_latent)
        self.n_heads = int(config.attn_heads)
        self.head_dim = int(config.attn_head_dim)
        self.rope_theta = float(config.rope_theta)
        self.window = config.attention_window
        self.summary = config.summary_block
        self.decay = config.attention_decay

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_up = nn.Linear(self.d_kv_latent, self.d_model, bias=False)
        self.v_up = nn.Linear(self.d_kv_latent, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.transition_proj = nn.Linear(self.d_model, self.d_routing, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
        self._reset_parameters(config.n_steps)

    def _reset_parameters(self, n_steps: int) -> None:
        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.normal_(self.k_up.weight, std=0.02)
        nn.init.normal_(self.v_up.weight, std=0.02)
        nn.init.normal_(self.o_proj.weight, std=0.02 / max(1.0, float(n_steps) ** 0.5))
        nn.init.normal_(self.transition_proj.weight, std=0.04)

    def forward(
        self,
        x_norm: torch.Tensor,
        z_all: torch.Tensor,
        q_pos_coords: torch.Tensor,
        kv_pos_coords: torch.Tensor,
        q_doc_ids: torch.Tensor | None = None,
        kv_doc_ids: torch.Tensor | None = None,
        ablate_transitions: bool = False,
        token_gate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, t_q, _ = x_norm.shape
        t_kv = z_all.shape[1]
        past_len = t_kv - t_q

        # Sparse-query fast path: only compute Q/SDPA/O for tokens that actually routed to this op
        if token_gate is not None and t_q > 1 and not self.window and not self.decay:
            active_mask = token_gate > 0
            per_b_counts = active_mask.long().sum(dim=1)
            max_act = int(per_b_counts.max().item())
            if 0 < max_act <= (t_q // 2):
                device = x_norm.device
                positions = torch.arange(t_q, device=device).expand(bsz, -1)
                chosen = positions.masked_fill(~active_mask, t_q).topk(max_act, largest=False).values
                valid_q = chosen < t_q
                idx_pad = chosen.clamp_max(t_q - 1)

                idx_x = idx_pad.unsqueeze(-1).expand(bsz, max_act, self.d_model)
                idx_p = idx_pad.unsqueeze(-1).expand(bsz, max_act, q_pos_coords.shape[-1])
                x_sub = torch.gather(x_norm, dim=1, index=idx_x)
                q_pos_sub = torch.gather(q_pos_coords, dim=1, index=idx_p)

                q = self.q_proj(x_sub).view(bsz, max_act, self.n_heads, self.head_dim).transpose(1, 2)
                k = self.k_up(z_all).view(bsz, t_kv, self.n_heads, self.head_dim).transpose(1, 2)
                v = self.v_up(z_all).view(bsz, t_kv, self.n_heads, self.head_dim).transpose(1, 2)

                q = apply_mrope(self.q_norm(q), q_pos_sub, theta=self.rope_theta)
                k = apply_mrope(self.k_norm(k), kv_pos_coords, theta=self.rope_theta)

                q_abs = (past_len + idx_pad).unsqueeze(2)  # (B, max_act, 1)
                k_abs = torch.arange(0, t_kv, device=device).view(1, 1, t_kv)
                mask = (k_abs <= q_abs).unsqueeze(1)  # (B, 1, max_act, t_kv)
                if q_doc_ids is not None and kv_doc_ids is not None and bool((kv_doc_ids != kv_doc_ids[:, :1]).any()):
                    q_doc_sub = torch.gather(q_doc_ids, dim=1, index=idx_pad)
                    mask = mask & (q_doc_sub.unsqueeze(2) == kv_doc_ids.unsqueeze(1)).unsqueeze(1)

                attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
                merged = attn_out.transpose(1, 2).contiguous().view(bsz, max_act, self.d_model)
                dx_sub = self.o_proj(merged)
                g_sub = torch.gather(token_gate, dim=1, index=idx_pad).to(dx_sub.dtype) * valid_q.to(dx_sub.dtype)
                dx_sub = dx_sub * g_sub.unsqueeze(-1)

                dx_full = torch.zeros((bsz, t_q, self.d_model), device=device, dtype=dx_sub.dtype)
                dx_full.scatter_add_(1, idx_x, dx_sub)
                if ablate_transitions:
                    dr_full = torch.zeros((bsz, t_q, self.d_routing), device=device, dtype=dx_sub.dtype)
                else:
                    dr_sub = self.transition_proj(dx_sub)
                    dr_full = torch.zeros((bsz, t_q, self.d_routing), device=device, dtype=dr_sub.dtype)
                    dr_full.scatter_add_(1, idx_pad.unsqueeze(-1).expand(bsz, max_act, self.d_routing), dr_sub)
                return dx_full, dr_full

        q = self.q_proj(x_norm).view(bsz, t_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_up(z_all).view(bsz, t_kv, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_up(z_all).view(bsz, t_kv, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_mrope(self.q_norm(q), q_pos_coords, theta=self.rope_theta)
        k = apply_mrope(self.k_norm(k), kv_pos_coords, theta=self.rope_theta)

        has_doc_split = (
            not self.window and q_doc_ids is not None
            and kv_doc_ids is not None
            and bool((kv_doc_ids != kv_doc_ids[:, :1]).any())
        )
        if self.window:
            attn_out = self._windowed(q, k, v, q_doc_ids, kv_doc_ids)
        elif not has_doc_split and past_len == 0 and not self.decay:
            attn_out = _safe_causal_sdpa(q, k, v)
        else:
            q_idx = torch.arange(past_len, past_len + t_q, device=x_norm.device).unsqueeze(1)
            k_idx = torch.arange(0, t_kv, device=x_norm.device).unsqueeze(0)
            causal = (k_idx <= q_idx).unsqueeze(0).unsqueeze(0)
            if has_doc_split:
                assert q_doc_ids is not None and kv_doc_ids is not None
                same_doc = (q_doc_ids.unsqueeze(2) == kv_doc_ids.unsqueeze(1)).unsqueeze(1)
                mask = causal & same_doc
            else:
                mask = causal.expand(bsz, 1, t_q, t_kv)
            if self.decay:
                # Head-specific distance priors in addition to the rotary coordinates.
                slopes = torch.linspace(0., 2.5, self.n_heads, device=q.device)
                prior = -(q_idx - k_idx).clamp_min(0).float().log1p() * slopes[:, None, None]
                mask = prior[None].expand(bsz, -1, -1, -1).masked_fill(~mask, -torch.inf)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)

        merged = attn_out.transpose(1, 2).contiguous().view(bsz, t_q, self.d_model)
        dx = self.o_proj(merged)
        if token_gate is not None:
            dx = dx * token_gate.to(dx.dtype).unsqueeze(-1)
        if ablate_transitions:
            dr = torch.zeros((bsz, t_q, self.d_routing), device=x_norm.device, dtype=dx.dtype)
        else:
            dr = self.transition_proj(dx)
        return dx, dr


    def _windowed(self, q, k, v, q_docs, kv_docs):
        """Batch adjacent query tiles. Pool only complete, older single-document blocks."""
        b, h, length, d = q.shape
        total = k.shape[2]
        device = q.device
        tile = min(128, self.window, length)
        groups = (length + tile - 1) // tile
        pad = groups * tile - length
        q = F.pad(q, (0, 0, 0, pad)).view(b, h, groups, tile, d).transpose(1, 2)
        queries = torch.arange(length + pad, device=device).view(groups, tile) + total - length
        local = queries[:, :1] + torch.arange(1 - self.window, tile, device=device)
        valid = (local[:, None] >= 0) & (local[:, None] <= queries[..., None])
        valid &= (local[:, None] > queries[..., None] - self.window)
        idx = local.clamp(0, total - 1)
        mask = valid[None].expand(b, -1, -1, -1)
        doc = None
        if kv_docs is not None and q_docs is not None:
            doc = F.pad(q_docs, (0, pad), value=-1).view(b, groups, tile)
            mask = mask & (doc[..., None] == kv_docs[:, idx][:, :, None])
        # Reuse overlapping views until the final SDPA packing step. Each
        # tile starts at the oldest valid key of its first query.
        prefix = total - length + 1 - self.window
        def tiles(full):
            tail = full[:, :, max(prefix, 0):]
            padded = F.pad(tail, (0, 0, max(0, -prefix), pad))
            return padded.unfold(2, self.window + tile - 1, tile).permute(0, 2, 1, 4, 3)

        keys, vals = tiles(k), tiles(v)
        blocks = total // self.summary if self.summary else 0
        if blocks:
            n = blocks * self.summary
            ends = torch.arange(self.summary - 1, n, self.summary, device=device)
            earlier = ends[None, None, None] <= queries[None, ..., None] - self.window
            earlier = earlier.expand(b, -1, -1, -1)
            if doc is not None:
                starts = ends + 1 - self.summary
                same = (kv_docs[:, starts] == kv_docs[:, ends])[:, None, None]
                earlier = earlier & same & (doc[..., None] == kv_docs[:, None, None, ends])
            mask = torch.cat((mask, earlier), -1)

            def append(local_values, full):
                pooled = full[:, :, :n].reshape(b, h, blocks, self.summary, d).mean(3)
                return torch.cat((local_values, pooled[:, None].expand(-1, groups, -1, -1, -1)), 3)
            keys = append(keys, k)
            vals = append(vals, v)
        out = F.scaled_dot_product_attention(q.flatten(0, 1), keys.flatten(0, 1), vals.flatten(0, 1),
                                             attn_mask=mask.flatten(0, 1)[:, None])
        return out.view(b, groups, h, tile, d).transpose(1, 2).reshape(b, h, -1, d)[:, :, :length]


class DeltaRecurrentOp(nn.Module):
    """O(L) chunkwise WY Gated DeltaNet sequence operator with gate-modulated recurrence."""

    def __init__(self, config: SRGConfig, op_id: int) -> None:
        super().__init__()
        self.op_id = int(op_id)
        self.d_model = int(config.d_model)
        self.d_routing = int(config.d_routing)
        self.n_heads = int(config.delta_heads)
        self.head_dim = int(config.delta_head_dim)
        self.inner_dim = self.n_heads * self.head_dim
        self.chunk_size = int(config.delta_chunk_size)
        self.conv_kernel = max(0, int(config.delta_conv_kernel))
        self.norm_eps = float(config.norm_eps)

        self.qkv_proj = nn.Linear(self.d_model, 3 * self.inner_dim, bias=False)
        self.g_proj = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, self.d_model, bias=False)
        self.transition_proj = nn.Linear(self.d_model, self.d_routing, bias=False)
        self.decay_write_proj = nn.Linear(self.d_model, 2 * self.n_heads, bias=True)
        self.o_norm_weight = nn.Parameter(torch.ones(self.head_dim))

        if self.conv_kernel > 1:
            self.qkv_conv: nn.Conv1d | None = nn.Conv1d(
                3 * self.inner_dim,
                3 * self.inner_dim,
                kernel_size=self.conv_kernel,
                groups=3 * self.inner_dim,
                bias=True,
            )
        else:
            self.qkv_conv = None

        self._reset_parameters(config.n_steps)

    def _reset_parameters(self, n_steps: int) -> None:
        nn.init.normal_(self.qkv_proj.weight, std=0.02)
        nn.init.normal_(self.g_proj.weight, std=0.02)
        nn.init.normal_(self.o_proj.weight, std=0.02 / max(1.0, float(n_steps) ** 0.5))
        nn.init.normal_(self.transition_proj.weight, std=0.04)
        nn.init.normal_(self.decay_write_proj.weight, std=0.01)
        with torch.no_grad():
            alpha_bias = torch.linspace(2.2, 5.0, steps=self.n_heads) if self.n_heads > 1 else torch.tensor([3.5])
            beta_bias = torch.full((self.n_heads,), -0.5)
            self.decay_write_proj.bias.copy_(torch.cat([alpha_bias, beta_bias], dim=0))
        if self.qkv_conv is not None:
            nn.init.normal_(self.qkv_conv.weight, std=0.02)
            nn.init.zeros_(self.qkv_conv.bias)

    def _apply_short_conv(
        self,
        qkv: torch.Tensor,
        conv_state: torch.Tensor | None,
        doc_ids: torch.Tensor | None,
        prev_doc_id: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.qkv_conv is None:
            return qkv, None
        bsz, seq_len, channels = qkv.shape
        k = self.conv_kernel
        u = qkv.transpose(1, 2)
        if conv_state is not None:
            u_cat = torch.cat([conv_state.to(device=u.device, dtype=u.dtype), u], dim=-1)
        else:
            pad = torch.zeros((bsz, channels, k - 1), device=u.device, dtype=u.dtype)
            u_cat = torch.cat([pad, u], dim=-1)
        w = self.qkv_conv.weight.to(u.dtype)
        b = self.qkv_conv.bias.to(u.dtype) if self.qkv_conv.bias is not None else None

        has_boundary = False
        if doc_ids is not None:
            if seq_len > 1 and bool((doc_ids[:, 1:] != doc_ids[:, :-1]).any()):
                has_boundary = True
            if prev_doc_id is not None and bool((doc_ids[:, 0] != prev_doc_id).any()):
                has_boundary = True

        if not has_boundary:
            conv_out = F.conv1d(u_cat, w, b, groups=channels)
            new_conv_state = u_cat[:, :, -(k - 1) :].detach()
            return conv_out.transpose(1, 2), new_conv_state

        assert doc_ids is not None
        hist_doc = (
            prev_doc_id.unsqueeze(1).expand(bsz, k - 1)
            if prev_doc_id is not None
            else doc_ids[:, :1].expand(bsz, k - 1)
        )
        doc_cat = torch.cat([hist_doc, doc_ids], dim=1)
        conv_out = u * w[:, 0, k - 1].view(1, channels, 1)
        for d in range(1, k):
            tap = u_cat[:, :, (k - 1 - d) : (k - 1 - d) + seq_len]
            tap_doc = doc_cat[:, (k - 1 - d) : (k - 1 - d) + seq_len]
            same = (tap_doc == doc_ids).to(u.dtype).unsqueeze(1)
            w_d = w[:, 0, k - 1 - d].view(1, channels, 1)
            conv_out = conv_out + tap * same * w_d
        if b is not None:
            conv_out = conv_out + b.view(1, channels, 1)
        tail_same = (doc_cat[:, -(k - 1) :] == doc_ids[:, -1:]).to(u.dtype).unsqueeze(1)
        new_conv_state = (u_cat[:, :, -(k - 1) :] * tail_same).detach()
        return conv_out.transpose(1, 2), new_conv_state

    def _recurrent_step(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_alpha: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
        doc_ids: torch.Tensor | None,
        prev_doc_id: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, _, seq_len, _ = q.shape
        s_cur = state
        outs: list[torch.Tensor] = []
        last_doc = prev_doc_id
        for t in range(seq_len):
            q_t = q[:, :, t, :]
            k_t = k[:, :, t, :]
            v_t = v[:, :, t, :]
            alpha_t = torch.exp(log_alpha[:, :, t]).unsqueeze(-1).unsqueeze(-1)
            if doc_ids is not None:
                cur_doc = doc_ids[:, t]
                if last_doc is not None:
                    same = (cur_doc == last_doc).to(alpha_t.dtype).view(bsz, 1, 1, 1)
                    alpha_t = alpha_t * same
                last_doc = cur_doc
            beta_t = beta[:, :, t].unsqueeze(-1)
            s_dec = s_cur * alpha_t
            v_pred = torch.einsum("bhkd,bhk->bhd", s_dec, k_t)
            u_t = beta_t * (v_t - v_pred)
            s_cur = s_dec + torch.einsum("bhk,bhd->bhkd", k_t, u_t)
            outs.append(torch.einsum("bhkd,bhk->bhd", s_cur, q_t))
        return torch.stack(outs, dim=2), s_cur

    def _chunkwise_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_alpha: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
        doc_ids: torch.Tensor | None,
        prev_doc_id: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_h, seq_len, d_h = q.shape
        c_len = self.chunk_size
        pad_len = (c_len - (seq_len % c_len)) % c_len
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))
            log_alpha = F.pad(log_alpha, (0, pad_len), value=0.0)
            beta = F.pad(beta, (0, pad_len), value=0.0)
            if doc_ids is not None:
                doc_ids = torch.cat([doc_ids, doc_ids[:, -1:].expand(bsz, pad_len)], dim=1)

        total_len = seq_len + pad_len
        n_chunks = total_len // c_len
        q_c = q.view(bsz, n_h, n_chunks, c_len, d_h)
        k_c = k.view(bsz, n_h, n_chunks, c_len, d_h)
        v_c = v.view(bsz, n_h, n_chunks, c_len, d_h)
        la_c = log_alpha.view(bsz, n_h, n_chunks, c_len)
        beta_c = beta.view(bsz, n_h, n_chunks, c_len)

        g_cum = torch.cumsum(la_c, dim=-1)
        decay_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
        tril_strict = torch.tril(torch.ones((c_len, c_len), device=q.device, dtype=torch.bool), diagonal=-1)
        tril_incl = torch.tril(torch.ones((c_len, c_len), device=q.device, dtype=torch.bool), diagonal=0)

        if doc_ids is not None:
            doc_c = doc_ids.view(bsz, n_chunks, c_len)
            same_pair = (doc_c.unsqueeze(-1) == doc_c.unsqueeze(-2)).unsqueeze(1)
            strict_mask = tril_strict & same_pair
            incl_mask = tril_incl & same_pair
            first_doc = doc_c[:, :, 0:1]
            same_first = (doc_c == first_doc).unsqueeze(1).to(q.dtype)
            prev_chunk_last = torch.empty((bsz, n_chunks), device=q.device, dtype=doc_ids.dtype)
            prev_chunk_last[:, 0] = prev_doc_id if prev_doc_id is not None else doc_c[:, 0, 0]
            if n_chunks > 1:
                prev_chunk_last[:, 1:] = doc_c[:, :-1, -1]
            carry_in = (doc_c[:, :, 0] == prev_chunk_last).to(q.dtype).view(bsz, 1, n_chunks, 1, 1)
            same_last = (doc_c == doc_c[:, :, -1:]).unsqueeze(1).to(q.dtype)
        else:
            strict_mask = tril_strict
            incl_mask = tril_incl
            same_first = None
            carry_in = None
            same_last = None

        decay_strict = torch.exp(decay_diff.masked_fill(~strict_mask, 0.0)) * strict_mask.to(q.dtype)
        decay_incl = torch.exp(decay_diff.masked_fill(~incl_mask, 0.0)) * incl_mask.to(q.dtype)

        kk_t = torch.matmul(k_c, k_c.transpose(-1, -2))
        strict_lower = (beta_c.unsqueeze(-1) * decay_strict) * kk_t
        t_mat = _invert_unit_lower_triangular(strict_lower)

        g_from_start = torch.exp(g_cum)
        if same_first is not None:
            g_from_start = g_from_start * same_first

        w_basis = torch.matmul(t_mat, (beta_c * g_from_start).unsqueeze(-1) * k_c)
        u_local = torch.matmul(t_mat, beta_c.unsqueeze(-1) * v_c)

        qk_t = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_incl
        g_to_end = torch.exp(g_cum[..., -1:] - g_cum)
        if same_last is not None:
            g_to_end = g_to_end * same_last
        k_end_scale = g_to_end.unsqueeze(-1) * k_c
        chunk_decay = torch.exp(g_cum[..., -1])
        if same_first is not None:
            chunk_decay = chunk_decay * same_first[..., -1]

        s_cur = state
        out_chunks: list[torch.Tensor] = []
        for idx in range(n_chunks):
            s_in = s_cur * carry_in[:, :, idx] if carry_in is not None else s_cur
            u_eff = u_local[:, :, idx] - torch.matmul(w_basis[:, :, idx], s_in)

            o_inter = torch.matmul(q_c[:, :, idx] * g_from_start[:, :, idx].unsqueeze(-1), s_in)
            o_intra = torch.matmul(qk_t[:, :, idx], u_eff)
            out_chunks.append(o_inter + o_intra)

            s_dec = s_in * chunk_decay[:, :, idx].unsqueeze(-1).unsqueeze(-1)
            s_cur = s_dec + torch.matmul(k_end_scale[:, :, idx].transpose(-1, -2), u_eff)

        out = torch.cat(out_chunks, dim=2)[:, :, :seq_len, :]
        return out, s_cur

    def forward(
        self,
        x_norm: torch.Tensor,
        token_gate: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        cache_entry: dict[str, Any] | None = None,
        ablate_transitions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        bsz, seq_len, _ = x_norm.shape
        conv_state = cache_entry.get("conv_state") if cache_entry is not None else None
        prev_state = cache_entry.get("state") if cache_entry is not None else None
        prev_doc_id = cache_entry.get("last_doc_id") if cache_entry is not None else None

        qkv_raw = self.qkv_proj(x_norm)
        qkv_conv, new_conv_state = self._apply_short_conv(qkv_raw, conv_state, doc_ids, prev_doc_id)
        q_raw, k_raw, v_raw = torch.split(qkv_conv, self.inner_dim, dim=-1)

        with autocast_disabled(x_norm.device):
            q = F.normalize(
                F.silu(q_raw.float()).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2),
                p=2.0,
                dim=-1,
                eps=1e-6,
            )
            k = F.normalize(
                F.silu(k_raw.float()).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2),
                p=2.0,
                dim=-1,
                eps=1e-6,
            )
            v = F.silu(v_raw.float()).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

            gate_raw = self.decay_write_proj(x_norm).float()
            alpha_logit, beta_logit = torch.split(gate_raw, self.n_heads, dim=-1)
            log_alpha = F.logsigmoid(alpha_logit).transpose(1, 2)
            beta = torch.sigmoid(beta_logit).transpose(1, 2) * token_gate.float().unsqueeze(1)

            if prev_state is None:
                s0 = torch.zeros(
                    (bsz, self.n_heads, self.head_dim, self.head_dim),
                    device=x_norm.device,
                    dtype=torch.float32,
                )
            else:
                s0 = prev_state.to(device=x_norm.device, dtype=torch.float32)

            if seq_len < self.chunk_size or seq_len == 1:
                o_f, s_end = self._recurrent_step(q, k, v, log_alpha, beta, s0, doc_ids, prev_doc_id)
            else:
                o_f, s_end = self._chunkwise_forward(q, k, v, log_alpha, beta, s0, doc_ids, prev_doc_id)

            inv_rms = torch.rsqrt(o_f.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
            o_norm = (o_f * inv_rms * self.o_norm_weight.float().view(1, 1, 1, self.head_dim)).to(x_norm.dtype)

        out_gate = torch.sigmoid(self.g_proj(x_norm)).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        merged = (o_norm * out_gate).transpose(1, 2).contiguous().view(bsz, seq_len, self.inner_dim)
        dx = self.o_proj(merged)
        if ablate_transitions:
            dr = torch.zeros((bsz, seq_len, self.d_routing), device=x_norm.device, dtype=dx.dtype)
        else:
            dr = self.transition_proj(dx)

        new_cache = {
            "state": s_end.detach(),
            "conv_state": new_conv_state,
            "last_doc_id": doc_ids[:, -1].detach() if doc_ids is not None else None,
        }
        return dx, dr, new_cache


class SequenceOpPool(nn.Module):
    """Layerless pool of autonomous LatentAttnOp and DeltaRecurrentOp sequence operators."""

    def __init__(self, config: SRGConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = int(config.d_model)
        self.d_routing = int(config.d_routing)
        self.d_kv_latent = int(config.d_kv_latent)
        self.n_attn = int(config.n_attn_ops)
        self.n_delta = int(config.n_delta_ops)
        self.n_total = self.n_attn + self.n_delta
        self.top_k = int(config.top_k_seq_ops)
        self.seq_op_temp = float(config.seq_op_temp)
        self.revisit_decay = float(config.revisit_decay)
        self.revisit_damping = float(config.revisit_damping)
        self.balance_lr = float(config.balance_lr)

        self.in_norm = RMSNorm(self.d_model, eps=config.norm_eps)
        self.latent_down = nn.Linear(self.d_model, self.d_kv_latent, bias=False)
        nn.init.normal_(self.latent_down.weight, std=0.02)

        self.attn_ops = nn.ModuleList(
            [LatentAttnOp(config, op_id=i) for i in range(self.n_attn)]
        )
        self.delta_ops = nn.ModuleList(
            [DeltaRecurrentOp(config, op_id=self.n_attn + i) for i in range(self.n_delta)]
        )

        # Spherical routing keys across all sequence operators (no layer numbers)
        keys = F.normalize(torch.randn(self.n_total, self.d_routing), p=2.0, dim=-1)
        self.op_keys = nn.Parameter(keys)

        self.register_buffer("balance_bias", torch.zeros(self.n_total, dtype=torch.float32))
        self.register_buffer("usage_ema", torch.full((self.n_total,), self.top_k / self.n_total, dtype=torch.float32))

    def _apply(self, fn: Any, recurse: bool = True) -> SequenceOpPool:
        bb, ue = self.balance_bias, self.usage_ema
        super()._apply(fn, recurse=recurse)
        if self.balance_bias.dtype in (torch.float16, torch.bfloat16):
            self.balance_bias = bb.to(device=self.balance_bias.device, dtype=torch.float32)
        if self.usage_ema.dtype in (torch.float16, torch.bfloat16):
            self.usage_ema = ue.to(device=self.usage_ema.device, dtype=torch.float32)
        return self

    def _attention_group(self, x, z, pos, kv_pos, docs, kv_docs, gates, ablate):
        """One Q/K/V projection and SDPA call per group for ordinary packed training."""
        ops = self.attn_ops
        n, b, t, d = len(ops), *x.shape
        heads, width, length = ops[0].n_heads, ops[0].head_dim, z.size(1)

        def project(name, inputs):
            weight = torch.cat([getattr(op, name).weight for op in ops])
            y = F.linear(inputs, weight)
            return y.view(b, -1, n, heads, width).permute(0, 2, 3, 1, 4)

        def norm(y, name, coords):
            weight = torch.stack([getattr(op, name).weight for op in ops])
            inv = torch.rsqrt(y.float().square().mean(-1, keepdim=True) + self.config.norm_eps)
            normalized = (y.float() * inv).to(y.dtype) * weight[None, :, None, None].to(y.dtype)
            return apply_mrope(normalized.flatten(1, 2), coords, theta=ops[0].rope_theta)

        q = norm(project("q_proj", x), "q_norm", pos)
        k = norm(project("k_up", z), "k_norm", kv_pos)
        v = project("v_up", z).flatten(1, 2)
        mask = None
        if docs is not None and kv_docs is not None:
            mask = (docs[:, :, None] == kv_docs[:, None]).tril(diagonal=length-t)[:, None]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        out = out.reshape(b, n, heads, t, width).permute(1, 0, 3, 2, 4).reshape(n, b*t, d)
        o = torch.stack([op.o_proj.weight for op in ops])
        dx = torch.bmm(out, o.transpose(1, 2))
        dx = dx * gates[..., :n].reshape(-1, n).T.to(dx.dtype).unsqueeze(-1)
        if ablate:
            dr = x.new_zeros(b, t, self.d_routing)
        else:
            e = torch.stack([op.transition_proj.weight for op in ops])
            dr = torch.bmm(dx, e.transpose(1, 2)).to(x.dtype).sum(0).view(b, t, -1)
        return dx.to(x.dtype).sum(0).view(b, t, d), dr

    def forward_step(
        self,
        x: torch.Tensor,
        routing_state: torch.Tensor,
        op_damping: torch.Tensor,
        *,
        pos_coords: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        step_cache: dict[str, Any] | None = None,
        ablate_transitions: bool = False,
        update_balance: bool = False,
        fixed_top_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any], torch.Tensor]:
        bsz, seq_len, _ = x.shape
        x_norm = self.in_norm(x)

        # SharedLatentKV bus for this routing step
        z_cur = self.latent_down(x_norm)
        if step_cache is not None and "shared_latent_kv" in step_cache:
            z_all = torch.cat([step_cache["shared_latent_kv"].to(z_cur.dtype), z_cur], dim=1)
            kv_pos = torch.cat([step_cache["pos_coords"].to(pos_coords.device), pos_coords], dim=1)
            if doc_ids is not None and step_cache.get("doc_ids") is not None:
                kv_doc = torch.cat([step_cache["doc_ids"].to(doc_ids.device), doc_ids], dim=1)
            else:
                kv_doc = doc_ids
        else:
            z_all = z_cur
            kv_pos = pos_coords
            kv_doc = doc_ids

        keys_unit = F.normalize(self.op_keys.float(), p=2.0, dim=-1, eps=1e-6)
        raw_cos = torch.matmul(routing_state.float(), keys_unit.transpose(0, 1))
        if fixed_top_idx is not None:
            top_idx = fixed_top_idx
        else:
            with torch.no_grad():
                scores = (
                    raw_cos / self.seq_op_temp
                    + self.balance_bias.view(1, 1, self.n_total)
                    - self.revisit_damping * op_damping.float()
                )
                _, top_idx = torch.topk(scores, k=self.top_k, dim=-1)

        top_raw = torch.gather(raw_cos, dim=-1, index=top_idx)
        raw_gates = torch.sigmoid(top_raw / self.seq_op_temp)
        norm_gates = raw_gates / (raw_gates.sum(dim=-1, keepdim=True) + 1e-6)

        dense_gates = torch.zeros((bsz, seq_len, self.n_total), device=x.device, dtype=torch.float32)
        dense_gates.scatter_add_(dim=-1, index=top_idx, src=norm_gates)

        if update_balance and self.training:
            with torch.no_grad():
                active_rate = (dense_gates > 0).float().mean(dim=(0, 1))
                self.apply_balance_update(active_rate)

        dx_total = torch.zeros_like(x)
        dr_total = torch.zeros((bsz, seq_len, self.d_routing), device=x.device, dtype=x.dtype)

        # BF16 and FP16 SDPA can round differently when changing the query
        # grouping. A one-ULP change can change discrete choices downstream.
        grouped = (self.config.fast_dispatch and self.n_attn > 1 and step_cache is None
                   and (not x.is_cuda or self.top_k == self.n_total)
                   and not self.config.attention_decay and not self.config.attention_window and x.dtype == z_cur.dtype == torch.float32)
        if grouped:
            dx_total, dr_total = self._attention_group(
                x_norm, z_all, pos_coords, kv_pos, doc_ids, kv_doc, dense_gates, ablate_transitions)
        for idx, op in enumerate(() if grouped else self.attn_ops):
            gate_c = dense_gates[:, :, idx]
            if not self.config.fast_dispatch and not bool((gate_c > 0).any()):
                continue
            dx_c, dr_c = op(
                x_norm,
                z_all,
                pos_coords,
                kv_pos,
                q_doc_ids=doc_ids,
                kv_doc_ids=kv_doc,
                ablate_transitions=ablate_transitions,
                token_gate=gate_c,
            )
            dx_total = dx_total + dx_c.to(dx_total.dtype)
            dr_total = dr_total + dr_c.to(dr_total.dtype)

        prev_delta_caches: list[dict[str, Any] | None] = (
            step_cache.get("delta_caches", [None] * self.n_delta)
            if step_cache is not None
            else [None] * self.n_delta
        )
        new_delta_caches: list[dict[str, Any] | None] = []
        for j, op in enumerate(self.delta_ops):
            gate_c = dense_gates[:, :, self.n_attn + j]
            has_any = self.config.fast_dispatch or bool((gate_c > 0).any())
            if not has_any and step_cache is None and prev_delta_caches[j] is None:
                new_delta_caches.append(None)
                continue
            dx_c, dr_c, new_dcache = op(
                x_norm,
                gate_c,
                doc_ids=doc_ids,
                cache_entry=prev_delta_caches[j],
                ablate_transitions=ablate_transitions,
            )
            new_delta_caches.append(new_dcache)
            if has_any:
                g = gate_c.to(dx_c.dtype).unsqueeze(-1)
                dx_total = dx_total + g * dx_c
                dr_total = dr_total + g * dr_c

        next_damping = self.revisit_decay * op_damping.float() + dense_gates.detach()
        new_step_cache = {
            "shared_latent_kv": z_all.detach(),
            "pos_coords": kv_pos.detach(),
            "doc_ids": kv_doc.detach() if kv_doc is not None else None,
            "delta_caches": new_delta_caches,
        }
        return dx_total, dr_total, next_damping, new_step_cache, top_idx

    @torch.no_grad()
    def apply_balance_update(self, active_rate: torch.Tensor) -> None:
        rate = active_rate.to(device=self.usage_ema.device, dtype=torch.float32)
        self.usage_ema.mul_(0.98).add_(0.02 * rate)
        target_rate = float(self.top_k) / float(self.n_total)
        self.balance_bias.add_(self.balance_lr * torch.sign(target_rate - self.usage_ema))
        self.balance_bias.clamp_(-2.0, 2.0)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def avg_active_params_per_call(self) -> int:
        bus_p = sum(p.numel() for p in self.in_norm.parameters()) + sum(p.numel() for p in self.latent_down.parameters())
        attn_p = sum(p.numel() for p in self.attn_ops.parameters())
        delta_p = sum(p.numel() for p in self.delta_ops.parameters())
        avg_op = (attn_p + delta_p) // max(1, self.n_total)
        return bus_p + self.op_keys.numel() + self.top_k * avg_op
