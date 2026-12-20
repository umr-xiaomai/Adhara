"""Adhara2.5 Linear-Time Chunkwise Gated DeltaNet Fast-Weight Layer.

Unifies sequence modeling and live VRAM associative memory into a single O(L)-time,
O(1)-memory operator:
- Exact Delta-Rule associative state update (per head, in FP32):
      S_t = alpha_t * S_{t-1} + beta_t * k_t @ (v_t - alpha_t * S_{t-1}^T @ k_t)^T
      o_t = S_t^T @ q_t
- Unit L2-normalized keys (||k_t||_2 = 1) guarantee non-expansive Householder-like
  transitions (eigenvalues in [1 - beta_t, 1]), preventing state explosion even at
  1M+ sequence lengths.
- Exact chunkwise WY-representation forward using block-recursive triangular
  inversion (pure batched GEMMs -> zero custom CUDA kernels required, runs natively
  on CUDA Tensor Cores, CPU, and Huawei Ascend NPU Cube units).
- Exact <BOS> document boundary isolation inside chunks (zero cross-document bleed).
- Exact O(1)-state streaming decode matching full-sequence prefill to FP32 precision.
- Native persistent live_S buffer for online continual writing, multi-turn overwrite,
  and per-user isolation.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NeuralBrainConfig
from .device_utils import autocast_disabled


def _invert_unit_lower_triangular(strict_lower: torch.Tensor) -> torch.Tensor:
    """Compute exact (I + L)^{-1} for strictly lower-triangular L via pure-GEMM block doubling.

    Args:
        strict_lower: Tensor of shape (..., C, C) where C is a power of 2 >= 2 and
            entries on or above the diagonal are zero.

    Returns:
        Unit lower-triangular inverse T = (I + L)^{-1} of shape (..., C, C).
    """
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
        # Extract off-diagonal lower-left b x b blocks A_21 for every pair in one view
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


class GatedDeltaNetLayer(nn.Module):
    """O(L) Chunkwise Gated DeltaNet with persistent VRAM live associative memory."""

    def __init__(self, config: NeuralBrainConfig, *, layer_idx: int = 0) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.d_model = int(config.d_model)
        self.n_heads = int(config.effective_delta_heads)
        self.head_dim = int(config.effective_delta_head_dim)
        self.inner_dim = self.n_heads * self.head_dim
        self.chunk_size = int(config.delta_chunk_size)
        self.conv_kernel = max(0, int(config.delta_conv_kernel))
        self.affect_dim = int(config.affect_dim)
        self.state_norm_cap = float(config.memory_weight_norm_cap)
        self.norm_eps = float(config.norm_eps)

        # Packed QKV + Output gate projections
        self.qkv_proj = nn.Linear(self.d_model, 3 * self.inner_dim, bias=False)
        self.g_proj = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, self.d_model, bias=False)

        # Optional short causal depthwise convolution on QKV for crisp local n-gram induction
        if self.conv_kernel > 1:
            self.qkv_conv = nn.Conv1d(
                3 * self.inner_dim,
                3 * self.inner_dim,
                kernel_size=self.conv_kernel,
                groups=3 * self.inner_dim,
                bias=True,
            )
        else:
            self.qkv_conv = None

        # Per-head decay (alpha) and Delta-Rule write step (beta), conditioned on x (and affect if enabled)
        gate_in = self.d_model + self.affect_dim
        self.decay_write_proj = nn.Linear(gate_in, 2 * self.n_heads, bias=True)

        # Per-head RMSNorm scaling before output gating
        self.o_norm_weight = nn.Parameter(torch.ones(self.head_dim))

        # Meta-learned initial associative state prior + persistent live VRAM associative state
        self.S_init = nn.Parameter(torch.zeros(self.n_heads, self.head_dim, self.head_dim))
        self.register_buffer("live_S", torch.zeros(self.n_heads, self.head_dim, self.head_dim, dtype=torch.float32))
        self.register_buffer("live_updates", torch.zeros((), dtype=torch.long))
        self.grown_banks: list[dict[str, Any]] = []
        self.top_k_banks: int = 2

        self._reset_parameters(config.n_layers)

    def _apply(self, fn: Any, recurse: bool = True) -> GatedDeltaNetLayer:
        live, prior = self.live_S, self.S_init.detach()
        super()._apply(fn, recurse=recurse)
        if self.live_S.dtype in (torch.float16, torch.bfloat16):
            current = live.to(device=self.live_S.device, dtype=torch.float32)
            if not live.is_meta and prior.dtype != self.live_S.dtype:
                pristine = (live == prior).all().to(self.live_S.device) & (self.live_updates == 0)
                current = torch.where(pristine, self.live_S.float(), current)
            self.live_S = current
        return self

    def _reset_parameters(self, n_layers: int) -> None:
        nn.init.normal_(self.qkv_proj.weight, std=0.02)
        nn.init.normal_(self.g_proj.weight, std=0.02)
        nn.init.normal_(self.o_proj.weight, std=0.02 / max(1.0, (2.0 * n_layers) ** 0.5))
        nn.init.normal_(self.decay_write_proj.weight, std=0.01)
        # Initialize bias so heads span diverse retention timescales (alpha in ~[0.92, 0.995]) and beta ~0.35
        with torch.no_grad():
            if self.n_heads > 1:
                alpha_bias = torch.linspace(2.4, 5.2, steps=self.n_heads)
            else:
                alpha_bias = torch.tensor([3.5])
            beta_bias = torch.full((self.n_heads,), -0.6)
            self.decay_write_proj.bias.copy_(torch.cat([alpha_bias, beta_bias], dim=0))
        if self.qkv_conv is not None:
            nn.init.normal_(self.qkv_conv.weight, std=0.02)
            nn.init.zeros_(self.qkv_conv.bias)
        nn.init.zeros_(self.S_init)
        self.live_S.zero_()
        self.live_updates.zero_()

    @property
    def num_memory_banks(self) -> int:
        return 1

    def grown_param_count(self) -> int:
        return 0

    def _apply_short_conv(
        self,
        qkv: torch.Tensor,
        conv_state: torch.Tensor | None,
        doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Causal depthwise Conv1d with exact O(1) ring-buffer streaming state and <BOS> doc isolation."""
        if self.qkv_conv is None:
            return qkv, None
        bsz, seq_len, channels = qkv.shape
        k = self.conv_kernel
        u = qkv.transpose(1, 2)  # (B, 3*inner, T)
        if conv_state is not None:
            u_cat = torch.cat([conv_state.to(device=u.device, dtype=u.dtype), u], dim=-1)
        else:
            pad = torch.zeros((bsz, channels, k - 1), device=u.device, dtype=u.dtype)
            u_cat = torch.cat([pad, u], dim=-1)
        w = self.qkv_conv.weight.to(u.dtype)
        b = self.qkv_conv.bias.to(u.dtype) if self.qkv_conv.bias is not None else None

        has_doc_boundary = (
            doc_ids is not None
            and seq_len > 1
            and k > 1
            and bool((doc_ids[:, 1:] != doc_ids[:, :-1]).any())
        )
        if not has_doc_boundary:
            conv_out = F.conv1d(u_cat, w, b, groups=channels)
            new_conv_state = u_cat[:, :, -(k - 1) :].detach()
            return conv_out.transpose(1, 2), new_conv_state

        # Packed multi-document fast tap sum: strictly zero out taps crossing any <BOS> boundary!
        assert doc_ids is not None
        conv_out = u * w[:, 0, k - 1].view(1, channels, 1)
        for d in range(1, k):
            tap = u_cat[:, :, (k - 1 - d) : (k - 1 - d) + seq_len]
            w_d = w[:, 0, k - 1 - d].view(1, channels, 1)
            same = torch.zeros((bsz, seq_len), device=u.device, dtype=u.dtype)
            if seq_len > d:
                same[:, d:] = (doc_ids[:, d:] == doc_ids[:, :-d]).to(u.dtype)
            if conv_state is not None:
                lim = min(d, seq_len)
                same[:, :lim] = (doc_ids[:, :lim] == doc_ids[:, :1]).to(u.dtype)
            conv_out = conv_out + tap * same.unsqueeze(1) * w_d
        if b is not None:
            conv_out = conv_out + b.view(1, channels, 1)
        doc_cat = torch.cat([doc_ids[:, :1].expand(bsz, k - 1), doc_ids], dim=1)
        tail_same = (doc_cat[:, -(k - 1) :] == doc_ids[:, -1:]).to(u.dtype).unsqueeze(1)
        new_conv_state = (u_cat[:, :, -(k - 1) :] * tail_same).detach()
        return conv_out.transpose(1, 2), new_conv_state

    def _project_qkv_gates(
        self,
        x: torch.Tensor,
        affect: torch.Tensor | None,
        conv_state: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, _ = x.shape
        qkv_raw = self.qkv_proj(x)
        qkv_conv, new_conv_state = self._apply_short_conv(qkv_raw, conv_state, doc_ids=doc_ids)
        q_raw, k_raw, v_raw = torch.split(qkv_conv, self.inner_dim, dim=-1)

        q = F.silu(q_raw).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = F.silu(k_raw).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = F.silu(v_raw).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        # Unit-norm keys guarantee strictly non-expansive Delta-Rule updates (zero explosion at 1M+ tokens)
        q = F.normalize(q.float(), p=2.0, dim=-1, eps=1e-6)
        k = F.normalize(k.float(), p=2.0, dim=-1, eps=1e-6)
        v = v.float()

        if self.affect_dim > 0 and affect is not None:
            aff_exp = affect.to(device=x.device, dtype=x.dtype).unsqueeze(1).expand(bsz, seq_len, -1)
            gate_in = torch.cat([x, aff_exp], dim=-1)
        else:
            gate_in = x
        gate_raw = self.decay_write_proj(gate_in).float()  # (B, T, 2*H)
        alpha_logit, beta_logit = torch.split(gate_raw, self.n_heads, dim=-1)
        # log_alpha in (-inf, 0), beta in (0, 1)
        log_alpha = F.logsigmoid(alpha_logit).transpose(1, 2)  # (B, H, T)
        beta = torch.sigmoid(beta_logit).transpose(1, 2)  # (B, H, T)

        out_gate = torch.sigmoid(self.g_proj(x)).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        return q, k, v, log_alpha, beta, out_gate, new_conv_state

    def _recurrent_step(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_alpha: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact token-by-token recurrence for T == 1 (or short decode bursts): O(1) memory."""
        bsz, n_h, seq_len, d_h = q.shape
        s_cur = state  # (B, H, Dh, Dh)
        outs: list[torch.Tensor] = []
        surprises: list[torch.Tensor] = []
        prev_doc = doc_ids[:, 0] if doc_ids is not None else None
        for t in range(seq_len):
            q_t = q[:, :, t, :]  # (B, H, Dh)
            k_t = k[:, :, t, :]
            v_t = v[:, :, t, :]
            alpha_t = torch.exp(log_alpha[:, :, t]).unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
            if doc_ids is not None and t > 0:
                same = (doc_ids[:, t] == prev_doc).to(alpha_t.dtype).view(bsz, 1, 1, 1)
                alpha_t = alpha_t * same
                prev_doc = doc_ids[:, t]
            beta_t = beta[:, :, t].unsqueeze(-1)  # (B, H, 1)
            s_dec = s_cur * alpha_t
            v_pred = torch.einsum("bhkd,bhk->bhd", s_dec, k_t)
            err = v_t - v_pred
            surprises.append(0.5 * err.pow(2).mean())
            u_t = beta_t * err
            s_cur = s_dec + torch.einsum("bhk,bhd->bhkd", k_t, u_t)
            o_t = torch.einsum("bhkd,bhk->bhd", s_cur, q_t)
            outs.append(o_t)
        return torch.stack(outs, dim=2), s_cur, torch.stack(surprises).mean()

    def _chunkwise_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_alpha: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact O(L * C) parallel chunkwise WY-representation Gated DeltaNet forward.

        All intra-chunk triangular solves (I + L)^{-1}, attention scores, and WY basis
        matrices are computed across ALL chunks simultaneously in parallel batched GEMMs;
        only the compact (B, H, Dh, Dh) state recurs across chunks.
        """
        bsz, n_h, seq_len, d_h = q.shape
        c_len = self.chunk_size
        pad_len = (c_len - (seq_len % c_len)) % c_len
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))
            # Padding tokens have log_alpha = 0 (alpha = 1) and beta = 0 => exact state identity!
            log_alpha = F.pad(log_alpha, (0, pad_len), value=0.0)
            beta = F.pad(beta, (0, pad_len), value=0.0)
            if doc_ids is not None:
                last_doc = doc_ids[:, -1:].expand(bsz, pad_len)
                doc_ids = torch.cat([doc_ids, last_doc], dim=1)

        total_len = seq_len + pad_len
        n_chunks = total_len // c_len

        # Reshape into (B, H, N, C, Dh) and (B, H, N, C)
        q_c = q.view(bsz, n_h, n_chunks, c_len, d_h)
        k_c = k.view(bsz, n_h, n_chunks, c_len, d_h)
        v_c = v.view(bsz, n_h, n_chunks, c_len, d_h)
        la_c = log_alpha.view(bsz, n_h, n_chunks, c_len)
        beta_c = beta.view(bsz, n_h, n_chunks, c_len)

        gamma = la_c.cumsum(dim=-1)  # (B, H, N, C), <= 0

        # Build causal and document-isolation masks across all chunks in parallel
        idx = torch.arange(c_len, device=q.device)
        strict_lower_mask = (idx.unsqueeze(1) > idx.unsqueeze(0)).view(1, 1, 1, c_len, c_len)
        causal_mask = (idx.unsqueeze(1) >= idx.unsqueeze(0)).view(1, 1, 1, c_len, c_len)

        if doc_ids is not None:
            doc_c = doc_ids.view(bsz, n_chunks, c_len)  # (B, N, C)
            same_doc = (doc_c.unsqueeze(-1) == doc_c.unsqueeze(-2)).unsqueeze(1)  # (B, 1, N, C, C)
            # Previous chunk's ending doc_id for each chunk (chunk 0 inherits its own first doc)
            prev_end_doc = torch.cat([doc_c[:, :1, :1], doc_c[:, :-1, -1:]], dim=1)  # (B, N, 1)
            from_prev_valid = (doc_c == prev_end_doc).unsqueeze(1)  # (B, 1, N, C)
            end_doc = doc_c[:, :, -1:]  # (B, N, 1)
            to_end_valid = (doc_c == end_doc).unsqueeze(1)  # (B, 1, N, C)
            chunk_no_reset = (doc_c[:, :, -1] == prev_end_doc[:, :, 0]).unsqueeze(1)  # (B, 1, N)
            valid_strict = strict_lower_mask & same_doc
            valid_causal = causal_mask & same_doc
        else:
            from_prev_valid = None
            to_end_valid = None
            chunk_no_reset = None
            valid_strict = strict_lower_mask
            valid_causal = causal_mask

        # Relative log-decay matrix exp(gamma_i - gamma_j) safely masked before exp
        rel_gamma = gamma.unsqueeze(-1) - gamma.unsqueeze(-2)  # (B, H, N, C, C)
        safe_strict = torch.where(valid_strict, rel_gamma.clamp(min=-60.0, max=0.0), torch.zeros_like(rel_gamma))
        decay_strict = torch.exp(safe_strict) * valid_strict.to(rel_gamma.dtype)

        safe_causal = torch.where(valid_causal, rel_gamma.clamp(min=-60.0, max=0.0), torch.zeros_like(rel_gamma))
        decay_causal = torch.exp(safe_causal) * valid_causal.to(rel_gamma.dtype)

        # Intra-chunk Gram matrices computed across ALL chunks simultaneously
        kk = torch.matmul(k_c, k_c.transpose(-1, -2))  # (B, H, N, C, C)
        qk = torch.matmul(q_c, k_c.transpose(-1, -2))  # (B, H, N, C, C)

        l_mat = beta_c.unsqueeze(-1) * decay_strict * kk
        t_inv = _invert_unit_lower_triangular(l_mat)  # (B, H, N, C, C)

        # Per-token decay from chunk start g_i = exp(gamma_i) (masked to 0 after any <BOS> reset)
        g_from_start = torch.exp(gamma.clamp(min=-60.0, max=0.0))  # (B, H, N, C)
        if from_prev_valid is not None:
            g_from_start = g_from_start * from_prev_valid.to(g_from_start.dtype)

        # Per-token decay to chunk end d_j = exp(gamma_{C-1} - gamma_j) (masked to 0 before last <BOS>)
        gamma_end = gamma[..., -1:]  # (B, H, N, 1)
        rel_to_end = (gamma_end - gamma).clamp(min=-60.0, max=0.0)
        d_to_end = torch.exp(rel_to_end)  # (B, H, N, C)
        if to_end_valid is not None:
            d_to_end = d_to_end * to_end_valid.to(d_to_end.dtype)

        g_chunk_end = torch.exp(gamma[..., -1].clamp(min=-60.0, max=0.0))  # (B, H, N)
        if chunk_no_reset is not None:
            g_chunk_end = g_chunk_end * chunk_no_reset.to(g_chunk_end.dtype)

        # Parallel WY basis projections across ALL chunks
        bk_g = (beta_c * g_from_start).unsqueeze(-1) * k_c  # (B, H, N, C, Dh)
        bv = beta_c.unsqueeze(-1) * v_c  # (B, H, N, C, Dh)
        w_all = torch.matmul(t_inv, bk_g)  # (B, H, N, C, Dh)
        u_base_all = torch.matmul(t_inv, bv)  # (B, H, N, C, Dh)
        m_causal_all = decay_causal * qk  # (B, H, N, C, C)
        q_scaled_all = g_from_start.unsqueeze(-1) * q_c  # (B, H, N, C, Dh)
        k_tail_all = d_to_end.unsqueeze(-1) * k_c  # (B, H, N, C, Dh)

        # Compact inter-chunk state recurrence (N = L / C tiny steps of (B, H, Dh, Dh))
        s_cur = state
        chunk_outs: list[torch.Tensor] = []
        surprise_acc = torch.zeros((), device=q.device, dtype=torch.float32)
        for c_idx in range(n_chunks):
            w_i = w_all[:, :, c_idx]  # (B, H, C, Dh)
            u_base_i = u_base_all[:, :, c_idx]
            u_i = u_base_i - torch.matmul(w_i, s_cur)  # (B, H, C, Dh)
            o_i = torch.matmul(q_scaled_all[:, :, c_idx], s_cur) + torch.matmul(m_causal_all[:, :, c_idx], u_i)
            chunk_outs.append(o_i)

            g_end_i = g_chunk_end[:, :, c_idx].unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
            s_cur = g_end_i * s_cur + torch.matmul(k_tail_all[:, :, c_idx].transpose(-1, -2), u_i)
            surprise_acc = surprise_acc + 0.5 * u_i.detach().pow(2).mean()

        out = torch.cat(chunk_outs, dim=2)  # (B, H, total_len, Dh)
        if pad_len > 0:
            out = out[:, :, :seq_len, :]
        return out, s_cur, surprise_acc / float(max(1, n_chunks))

    def _finalize_output(self, o: torch.Tensor, out_gate: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        # Per-head RMSNorm -> output gate -> output projection
        inv_rms = torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
        o_norm = o * inv_rms * self.o_norm_weight.float().view(1, 1, 1, -1)
        gated = (o_norm * out_gate.float()).to(target_dtype)
        bsz, n_h, seq_len, d_h = gated.shape
        merged = gated.transpose(1, 2).contiguous().view(bsz, seq_len, n_h * d_h)
        return self.o_proj(merged)

    def forward(
        self,
        x: torch.Tensor,
        affect: torch.Tensor | None = None,
        *,
        use_live_memory: bool = False,
        state: tuple[torch.Tensor, torch.Tensor | None] | None = None,
        doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor | None]]:
        """Run O(L) Gated DeltaNet forward and return (output, surprise, new_state)."""
        bsz, seq_len, _ = x.shape
        conv_in = state[1] if (state is not None and len(state) > 1) else None
        if state is not None and state[0] is not None:
            s_init = state[0].to(device=x.device, dtype=torch.float32)
        elif use_live_memory:
            s_init = self.live_S.detach().to(device=x.device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1, -1)
        else:
            s_init = self.S_init.float().unsqueeze(0).expand(bsz, -1, -1, -1)

        with autocast_disabled(x.device):
            q, k, v, log_alpha, beta, out_gate, new_conv_state = self._project_qkv_gates(
                x, affect, conv_state=conv_in, doc_ids=doc_ids
            )
            if seq_len <= 4:
                o_f, s_next, surprise = self._recurrent_step(
                    q, k, v, log_alpha, beta, s_init, doc_ids=doc_ids
                )
            else:
                o_f, s_next, surprise = self._chunkwise_forward(
                    q, k, v, log_alpha, beta, s_init, doc_ids=doc_ids
                )
        out = self._finalize_output(o_f, out_gate, x.dtype)
        return out, surprise, (s_next, new_conv_state)

    def episode_step(
        self,
        x: torch.Tensor,
        affect: torch.Tensor | None,
        state: tuple[torch.Tensor, ...] | None,
        *,
        write: bool,
        steps: int = 1,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Differentiable recall-episode write or read step sharing a clean S_t state."""
        bsz = x.shape[0]
        s_in = (
            state[0].to(device=x.device, dtype=torch.float32)
            if state is not None and len(state) > 0
            else self.S_init.float().unsqueeze(0).expand(bsz, -1, -1, -1)
        )
        if write:
            s_cur = s_in
            out = x
            for _ in range(max(1, int(steps))):
                out, _, (s_cur, _) = self.forward(
                    x, affect, use_live_memory=False, state=(s_cur, None), doc_ids=None
                )
            return out, (s_cur,)
        # Read-only query against written state (do not mutate returned state)
        if s_in.shape[0] == 1 and bsz > 1:
            s_query = s_in.expand(bsz, -1, -1, -1)
        else:
            s_query = s_in
        out, _, _ = self.forward(x, affect, use_live_memory=False, state=(s_query, None), doc_ids=None)
        return out, (s_in,)

    @torch.no_grad()
    def memorize_online(
        self,
        x: torch.Tensor,
        affect: torch.Tensor | None = None,
        *,
        steps: int = 3,
        reward_scale: float = 1.0,
        allow_grow: bool = False,
        growth_drift_threshold: float = 1.35,
        growth_surprise_threshold: float = 0.25,
    ) -> dict[str, Any]:
        """Directly write a conversation sequence into persistent VRAM live_S via Delta-Rule."""
        _ = (allow_grow, growth_drift_threshold, growth_surprise_threshold)
        scale = max(0.05, min(2.0, float(reward_scale)))
        s_cur = self.live_S.float().unsqueeze(0)  # (1, H, Dh, Dh)
        s_before = s_cur.clone()

        with autocast_disabled(x.device):
            q, k, v, log_alpha, beta, _, _ = self._project_qkv_gates(x, affect, conv_state=None)
            eff_beta = (beta * scale).clamp(max=0.98)
            # Measure initial associative surprise before write
            v_pred0 = torch.einsum("bhkd,bhtk->bhtd", s_cur, k)
            surp_before = float(0.5 * (v - v_pred0).pow(2).mean().item())

            for _ in range(max(1, int(steps))):
                if x.shape[1] <= 4:
                    _, s_cur, _ = self._recurrent_step(q, k, v, log_alpha, eff_beta, s_cur)
                else:
                    _, s_cur, _ = self._chunkwise_forward(q, k, v, log_alpha, eff_beta, s_cur)

            # Enforce soft Frobenius norm cap per head for lifelong stability
            head_norms = s_cur.flatten(2).norm(dim=-1, keepdim=True).unsqueeze(-1)
            cap_scale = torch.clamp(self.state_norm_cap / (head_norms + 1e-6), max=1.0)
            s_cur = s_cur * cap_scale

            v_pred1 = torch.einsum("bhkd,bhtk->bhtd", s_cur, k)
            surp_after = float(0.5 * (v - v_pred1).pow(2).mean().item())
            mean_alpha = float(torch.exp(log_alpha).mean().item())
            mean_beta = float(eff_beta.mean().item())

        weight_delta = float((s_cur - s_before).norm().item())
        self.live_S.copy_(s_cur.squeeze(0))
        self.live_updates.add_(1)
        return {
            "surprise_before": surp_before,
            "surprise_after": surp_after,
            "mean_alpha": mean_alpha,
            "mean_eta": mean_beta,
            "mean_theta": 0.0,
            "weight_delta": weight_delta,
            "grown_bank_index": -1,
        }

    @torch.no_grad()
    def sync_live_from_init(self) -> None:
        self.live_S.copy_(self.S_init.detach().float())
        self.live_updates.zero_()

    @torch.no_grad()
    def relax_live_memory(self, blend: float = 0.15) -> None:
        b = max(0.0, min(1.0, float(blend)))
        self.live_S.lerp_(self.S_init.detach().float(), b)

    @torch.no_grad()
    def clamp_prior_norms(self) -> None:
        norms = self.S_init.detach().float().flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1)
        scale = torch.clamp(self.state_norm_cap / (norms + 1e-6), max=1.0)
        self.S_init.mul_(scale.to(self.S_init.dtype))

    @torch.no_grad()
    def live_stats(self) -> dict[str, Any]:
        s_f = self.live_S.float()
        init_f = self.S_init.detach().float()
        return {
            "updates": int(self.live_updates.item()),
            "memory_banks": 1,
            "grown_banks": 0,
            "grown_params": 0,
            "drift_from_init": float((s_f - init_f).norm().item()),
            "w1_norm": float(s_f.norm().item()),
            "w2_norm": 0.0,
            "s1_norm": 0.0,
            "s2_norm": 0.0,
        }

    def export_grown_banks(self) -> list[dict[str, Any]]:
        return []

    @torch.no_grad()
    def load_grown_banks(self, raw_banks: Any) -> None:
        _ = raw_banks
        self.grown_banks.clear()

    @torch.no_grad()
    def prune_weak_banks(self, **kwargs: Any) -> int:
        _ = kwargs
        return 0
