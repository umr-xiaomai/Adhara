"""Layered benchmark controls with the same packed-document boundaries as SRG."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sequence_ops import RMSNorm, apply_mrope, build_text_pos_coords
from .config import BOS_ID


def _document_mask(input_ids: torch.Tensor) -> torch.Tensor | None:
    if not bool((input_ids[:, 1:] == BOS_ID).any()):
        return None
    docs = (input_ids == BOS_ID).long().cumsum(dim=1)
    return (docs[:, :, None] == docs[:, None, :]).tril().unsqueeze(1)


class _CausalAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int, rope_theta: float = 10000.0, *, n_layers: int = 1) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope_theta = rope_theta
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        nn.init.normal_(self.qkv.weight, std=0.02)
        nn.init.normal_(self.o_proj.weight, std=0.02 / math.sqrt(max(1.0, 2.0 * float(n_layers))))

    def forward(self, x: torch.Tensor, pos_coords: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_mrope(q, pos_coords, theta=self.rope_theta)
        k = apply_mrope(k, pos_coords, theta=self.rope_theta)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        return self.o_proj(out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model))


class _DenseSwiGLU(nn.Module):
    def __init__(self, d_model: int, ff_dim: int, *, n_layers: int = 1) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, ff_dim, bias=False)
        self.up = nn.Linear(d_model, ff_dim, bias=False)
        self.down = nn.Linear(ff_dim, d_model, bias=False)
        nn.init.normal_(self.gate.weight, std=0.02)
        nn.init.normal_(self.up.weight, std=0.02)
        nn.init.normal_(self.down.weight, std=0.02 / math.sqrt(max(1.0, 2.0 * float(n_layers))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _LayeredMoEFFN(nn.Module):
    def __init__(
        self,
        d_model: int,
        expert_rank: int,
        n_experts: int,
        top_k: int,
        *,
        n_layers: int = 1,
        balance_lr: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.balance_lr = float(balance_lr)
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        nn.init.normal_(self.gate.weight, std=0.02)
        self.U = nn.Parameter(torch.randn(n_experts, expert_rank, d_model) / math.sqrt(d_model))
        self.G = nn.Parameter(torch.randn(n_experts, expert_rank, d_model) / math.sqrt(d_model))
        self.V = nn.Parameter(
            torch.randn(n_experts, d_model, expert_rank) * (0.02 / math.sqrt(max(1.0, 2.0 * float(n_layers))))
        )
        # Auxiliary-free load-balancing bias (DeepSeek-V3 / SRG parity) preventing unfair MoE expert collapse.
        self.register_buffer("balance_bias", torch.zeros(n_experts, dtype=torch.float32))
        self.register_buffer("usage_ema", torch.full((n_experts,), float(top_k) / max(1.0, float(n_experts)), dtype=torch.float32))

    def _apply(self, fn: Any, recurse: bool = True) -> _LayeredMoEFFN:
        saved_b, saved_u = self.balance_bias, self.usage_ema
        super()._apply(fn, recurse=recurse)
        if self.balance_bias.dtype in (torch.float16, torch.bfloat16):
            self.balance_bias = saved_b.to(device=self.balance_bias.device, dtype=torch.float32)
        if self.usage_ema.dtype in (torch.float16, torch.bfloat16):
            self.usage_ema = saved_u.to(device=self.usage_ema.device, dtype=torch.float32)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        device = x.device
        dtype = x.dtype
        flat_x = x.reshape(-1, d)
        logits = self.gate(flat_x)
        routing_scores = logits.float() + self.balance_bias.unsqueeze(0)
        top_idx = torch.topk(routing_scores, k=self.top_k, dim=-1).indices
        top_w = torch.gather(logits, dim=-1, index=top_idx)
        probs = F.softmax(top_w.float(), dim=-1).to(dtype)

        n_tok = flat_x.shape[0]
        tok_ids = torch.arange(n_tok, device=device).unsqueeze(1).expand(n_tok, self.top_k).reshape(-1)
        exp_ids = top_idx.reshape(-1)
        weights = probs.reshape(-1)

        m_total = exp_ids.shape[0]
        counts = torch.bincount(exp_ids, minlength=self.n_experts)
        if self.training and self.balance_lr > 0.0 and n_tok > 0:
            with torch.no_grad():
                rate = counts.float() / float(n_tok)
                target = float(self.top_k) / float(max(1, self.n_experts))
                self.usage_ema.mul_(0.95).add_(rate, alpha=0.05)
                self.balance_bias.add_((target - rate).sign(), alpha=self.balance_lr).clamp_(-2.0, 2.0)
        order = torch.argsort(exp_ids)
        s_tok = tok_ids.index_select(0, order)
        s_w = weights.index_select(0, order)
        starts = torch.cumsum(counts, dim=0) - counts

        out = torch.zeros_like(flat_x)
        for b_lo, b_hi in ((1, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 256), (257, 10**9)):
            u_ids = torch.nonzero((counts >= b_lo) & (counts <= b_hi), as_tuple=False).squeeze(-1)
            if u_ids.numel() == 0:
                continue
            u_cnts = counts.index_select(0, u_ids)
            max_c = int(u_cnts.max().item())
            pos = torch.arange(max_c, device=device).unsqueeze(0)
            valid = pos < u_cnts.unsqueeze(1)
            src_idx = (starts.index_select(0, u_ids).unsqueeze(1) + pos).clamp(max=m_total - 1)

            tok_mat = s_tok.index_select(0, src_idx.reshape(-1)).view(-1, max_c)
            w_mat = s_w.index_select(0, src_idx.reshape(-1)).view(-1, max_c) * valid.to(dtype)
            x_pad = flat_x.index_select(0, tok_mat.reshape(-1)).view(-1, max_c, d)

            u_w = self.U.index_select(0, u_ids).to(dtype)
            g_w = self.G.index_select(0, u_ids).to(dtype)
            v_w = self.V.index_select(0, u_ids).to(dtype)

            h = (F.silu(torch.bmm(x_pad, g_w.transpose(1, 2))) * torch.bmm(x_pad, u_w.transpose(1, 2))) * w_mat.unsqueeze(-1)
            y = torch.bmm(h, v_w.transpose(1, 2))
            out.index_add_(0, tok_mat[valid], y[valid].to(dtype))
        return out.view(bsz, seq_len, d)


class _Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn: nn.Module, *, n_layers: int = 1) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = _CausalAttn(d_model, n_heads, n_layers=n_layers)
        self.norm2 = RMSNorm(d_model)
        self.mlp = ffn

    def forward(self, x: torch.Tensor, pos_coords: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), pos_coords, mask)
        x = x + self.mlp(self.norm2(x))
        return x


class BaselineDenseTransformer(nn.Module):
    """Standard layered Transformer baseline for 3-arm benchmarking."""

    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        ff_dim: int = 1408,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.layers = nn.ModuleList(
            [_Block(d_model, n_heads, _DenseSwiGLU(d_model, ff_dim, n_layers=n_layers), n_layers=n_layers) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)

    def forward(self, input_ids: torch.Tensor, *, targets: torch.Tensor | None = None) -> dict[str, Any]:
        bsz, seq_len = input_ids.shape
        pos = build_text_pos_coords(bsz, seq_len, pos_ndims=1, device=input_ids.device)
        x = self.tok_emb(input_ids)
        mask = _document_mask(input_ids)
        for layer in self.layers:
            x = layer(x, pos, mask)
        logits = F.linear(self.final_norm(x), self.tok_emb.weight.to(x.dtype))
        if targets is None:
            loss = None
        else:
            flat_t = targets.reshape(-1)
            if bool((flat_t != -100).any().item()):
                loss = F.cross_entropy(logits.reshape(-1, self.vocab_size).float(), flat_t, ignore_index=-100)
            else:
                loss = logits.sum() * 0.0
        return {"logits": logits, "loss": loss, "ce_loss": loss}

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class BaselineLayeredMoE(nn.Module):
    """Standard fixed-layer Sparse MoE baseline (stateless Linear router + auxiliary-free balancing)."""

    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        experts_per_layer: int = 192,
        expert_rank: int = 32,
        top_k: int = 16,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.layers = nn.ModuleList(
            [
                _Block(
                    d_model,
                    n_heads,
                    _LayeredMoEFFN(d_model, expert_rank, experts_per_layer, top_k, n_layers=n_layers),
                    n_layers=n_layers,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)

    def forward(self, input_ids: torch.Tensor, *, targets: torch.Tensor | None = None) -> dict[str, Any]:
        bsz, seq_len = input_ids.shape
        pos = build_text_pos_coords(bsz, seq_len, pos_ndims=1, device=input_ids.device)
        x = self.tok_emb(input_ids)
        mask = _document_mask(input_ids)
        for layer in self.layers:
            x = layer(x, pos, mask)
        logits = F.linear(self.final_norm(x), self.tok_emb.weight.to(x.dtype))
        if targets is None:
            loss = None
        else:
            flat_t = targets.reshape(-1)
            if bool((flat_t != -100).any().item()):
                loss = F.cross_entropy(logits.reshape(-1, self.vocab_size).float(), flat_t, ignore_index=-100)
            else:
                loss = logits.sum() * 0.0
        return {"logits": logits, "loss": loss, "ce_loss": loss}

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
