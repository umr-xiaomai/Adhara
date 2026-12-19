"""Adhara2.5 Sub-Quadratic Block-Sparse Attention, Contrastive Semantic Head, and Sparse MoE FFN.

All modules are 100% pure PyTorch (zero external libraries), compatible with CUDA, CPU,
and Huawei Ascend NPU:
1. BlockSparseCausalAttention: NSA-inspired sub-quadratic GQA attention that combines
   (a) attention sink block 0, (b) Top-K dynamically selected compressed historical blocks,
   and (c) exact causal local sliding window — never allocating an O(L^2) mask tensor!
2. SemanticHead: lightweight isotropic contrastive projection head fixing pure-decoder
   embedding anisotropy for zero-lexical-overlap semantic recall and write safety gating.
3. SparseMoESwiGLU: DeepSeek-style Shared + Top-K Routed MoE FFN with load-balancing aux
   loss and fused zero-forgetting post-deployment micro-experts.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt

from .config import NeuralBrainConfig


def _rms_norm_head(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Per-head RMSNorm over the last dim for QK-Norm stability."""
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(dtype=x.dtype)


def _sliding_window_causal_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    window_size: int,
    doc_ids: torch.Tensor | None = None,
    q_offset: int = 0,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Bounded O(L * W) tiled sliding-window causal SDPA that never allocates an (L, L) mask."""
    bsz, _n_h, t_q, _d_h = q.shape
    t_k = int(k.shape[2])
    w = int(window_size)
    if w <= 0 or w >= t_k:
        if doc_ids is None and q_offset == 0 and t_q == t_k and t_q > 1 and q.device.type != "npu":
            return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
        if t_q == 1 and doc_ids is None:
            return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        eff_w = max(1, t_k)
    else:
        eff_w = w

    if t_q == 1:
        k_start = max(0, t_k - eff_w)
        k_slice = k[:, :, k_start:, :]
        v_slice = v[:, :, k_start:, :]
        if doc_ids is None:
            return F.scaled_dot_product_attention(q, k_slice, v_slice, dropout_p=0.0, is_causal=False)
        pos_q = q_offset
        q_doc = doc_ids[:, pos_q : pos_q + 1].unsqueeze(2)  # (B, 1, 1)
        k_doc = doc_ids[:, k_start:t_k].unsqueeze(1)  # (B, 1, k_len)
        mask = (q_doc == k_doc).unsqueeze(1)
        if q.device.type == "npu":
            mask = torch.zeros(mask.shape, device=q.device, dtype=q.dtype).masked_fill(~mask, -1e4)
        return F.scaled_dot_product_attention(q, k_slice, v_slice, attn_mask=mask, dropout_p=0.0, is_causal=False)

    q_tile = min(max(64, eff_w), 512)
    out_chunks: list[torch.Tensor] = []
    for qs in range(0, t_q, q_tile):
        qe = min(t_q, qs + q_tile)
        q_cur = q[:, :, qs:qe, :]
        pos_start = q_offset + qs
        pos_end = q_offset + qe
        k_start = max(0, pos_start - eff_w + 1)
        k_slice = k[:, :, k_start:pos_end, :]
        v_slice = v[:, :, k_start:pos_end, :]

        q_pos = torch.arange(pos_start, pos_end, device=q.device).unsqueeze(1)
        k_pos = torch.arange(k_start, pos_end, device=q.device).unsqueeze(0)
        dist = q_pos - k_pos
        mask = ((dist >= 0) & (dist < eff_w)).unsqueeze(0).unsqueeze(0)
        if doc_ids is not None:
            q_doc = doc_ids[:, pos_start:pos_end].unsqueeze(2)
            k_doc = doc_ids[:, k_start:pos_end].unsqueeze(1)
            mask = mask & (q_doc == k_doc).unsqueeze(1)
        if q.device.type == "npu":
            mask = torch.zeros(mask.shape, device=q.device, dtype=q.dtype).masked_fill(~mask, -1e4)
        out_chunks.append(
            F.scaled_dot_product_attention(q_cur, k_slice, v_slice, attn_mask=mask, dropout_p=dropout_p, is_causal=False)
        )
    return torch.cat(out_chunks, dim=2)


def _fused_micro_experts_forward(
    x: torch.Tensor,
    experts: nn.ModuleList,
    gates: torch.Tensor,
) -> torch.Tensor:
    """Execute all active SwiGLUMicroExperts in 3 packed GEMMs instead of an E-step Python loop.

    Mathematically equivalent to summing ``gates[..., e:e+1] * expert(x)`` across all experts
    (supports both uniform and heterogeneous ranks, exact 0.0 birth invariance, exact autograd).
    """
    active_mask = (gates > 0).any(dim=(0, 1))  # (E,)
    active_indices = active_mask.nonzero(as_tuple=False).squeeze(-1)
    n_active = int(active_indices.numel())
    if n_active == 0:
        return torch.zeros_like(x)
    if n_active == 1:
        idx = int(active_indices[0].item())
        return gates[..., idx : idx + 1] * experts[idx](x)

    idx_list = active_indices.tolist()
    active_exps = [experts[i] for i in idx_list]
    w_down = torch.cat([e.down.weight for e in active_exps], dim=0)  # (R_tot, D)
    w_gate = torch.cat([e.gate.weight for e in active_exps], dim=0)  # (R_tot, D)
    w_up = torch.cat([e.up.weight for e in active_exps], dim=1)  # (D, R_tot)

    h_down = F.linear(x, w_down)  # (B, T, R_tot)
    h_gate = F.linear(x, w_gate)  # (B, T, R_tot)

    gates_act = gates.index_select(-1, active_indices)  # (B, T, E_act)
    ranks = [int(e.rank) for e in active_exps]
    if all(r == ranks[0] for r in ranks):
        r0 = ranks[0]
        gates_exp = gates_act.unsqueeze(-1).expand(-1, -1, -1, r0).reshape(x.shape[0], x.shape[1], n_active * r0)
    else:
        rank_t = torch.tensor(ranks, device=x.device, dtype=torch.long)
        gates_exp = torch.repeat_interleave(gates_act, rank_t, dim=-1)

    h_act = F.silu(h_down) * h_gate * gates_exp
    return F.linear(h_act, w_up)


def block_sparse_gqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_size: int,
    local_window: int,
    top_k_blocks: int,
    dropout_p: float = 0.0,
    doc_ids: torch.Tensor | None = None,
    q_offset: int = 0,
    block_scorer: torch.Tensor | None = None,
    sub_tile: int = 0,
    branch_alpha: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sub-quadratic O(T * (W + K * B)) causal block-sparse GQA attention without O(T^2) masks.

    Args:
        q: (B, H, T_q, Dh) query tensor.
        k: (B, H, T_k, Dh) expanded key tensor (matching H).
        v: (B, H, T_k, Dh) expanded value tensor (matching H).
        block_size: Token count per compressed history block (e.g. 64).
        local_window: Exact local causal sliding window size (e.g. 512 or 1024).
        top_k_blocks: Number of highest-scoring compressed historical blocks (besides sink block 0).
        dropout_p: Attention dropout during training.
        doc_ids: Optional (B, T_k) document IDs for packed <BOS> isolation.
        q_offset: Starting global position of q[:, :, 0] within [0, T_k).

    Returns:
        Attention output of shape (B, H, T_q, Dh).
    """
    bsz, n_h, t_q, d_h = q.shape
    t_k = int(k.shape[2])
    b_blk = max(8, int(block_size))
    w_loc = max(b_blk, int(local_window))
    k_top = max(1, int(top_k_blocks))

    # Short-sequence fast path: when full length already fits within local + sparse budget, run exact SDPA
    sparse_budget = w_loc + (k_top + 2) * b_blk
    if t_k <= sparse_budget:
        if doc_ids is not None and t_q > 1:
            q_doc = doc_ids[:, q_offset : q_offset + t_q]
            same_doc = q_doc.unsqueeze(2) == doc_ids.unsqueeze(1)
            q_pos = torch.arange(q_offset, q_offset + t_q, device=q.device).unsqueeze(1)
            k_pos = torch.arange(t_k, device=q.device).unsqueeze(0)
            mask = (same_doc & (k_pos <= q_pos).unsqueeze(0)).unsqueeze(1)
            if q.device.type == "npu":
                mask = torch.zeros(mask.shape, device=q.device, dtype=q.dtype).masked_fill(~mask, -1e4)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p, is_causal=False)
        if q_offset == 0 and t_q == t_k and t_q > 1:
            return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
        q_pos = torch.arange(q_offset, q_offset + t_q, device=q.device).unsqueeze(1)
        k_pos = torch.arange(t_k, device=q.device).unsqueeze(0)
        mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
        if q.device.type == "npu":
            mask = torch.zeros(mask.shape, device=q.device, dtype=q.dtype).masked_fill(~mask, -1e4)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p, is_causal=False)

    # Precompute compressed block summary keys/values for all complete blocks of size b_blk
    n_total_blks = t_k // b_blk
    k_blks_full = k[:, :, : n_total_blks * b_blk, :].view(bsz, n_h, n_total_blks, b_blk, d_h)
    v_blks_full = v[:, :, : n_total_blks * b_blk, :].view(bsz, n_h, n_total_blks, b_blk, d_h)
    scale = 1.0 / math.sqrt(float(d_h))
    if block_scorer is not None:
        # Learned NSA++ per-head intra-block salience pooling: focuses summary key/value on needles/entities
        salience = torch.einsum("bhnkd,hd->bhnk", k_blks_full.float(), block_scorer.float()) * scale
        sal_weights = F.softmax(salience, dim=-1).to(dtype=k_blks_full.dtype)
        k_summary = (sal_weights.unsqueeze(-1) * k_blks_full).sum(dim=3)  # (B, H, N_blks, Dh)
        v_summary = (sal_weights.unsqueeze(-1) * v_blks_full).sum(dim=3)  # (B, H, N_blks, Dh)
    else:
        k_summary = k_blks_full.mean(dim=3)  # (B, H, N_blks, Dh)
        v_summary = None

    # Single-token decode fast path (T_q == 1): O(1) bounded attention regardless of T_k
    if t_q == 1:
        local_start = max(0, q_offset - w_loc + 1)
        n_hist_blks = local_start // b_blk
        k_local = k[:, :, local_start : q_offset + 1, :]
        v_local = v[:, :, local_start : q_offset + 1, :]
        if n_hist_blks <= 0:
            return F.scaled_dot_product_attention(q, k_local, v_local, dropout_p=0.0, is_causal=False)

        if n_hist_blks <= k_top + 1:
            sel_len = n_hist_blks * b_blk
            k_sel = torch.cat([k[:, :, :sel_len, :], k_local], dim=2)
            v_sel = torch.cat([v[:, :, :sel_len, :], v_local], dim=2)
            return F.scaled_dot_product_attention(q, k_sel, v_sel, dropout_p=0.0, is_causal=False)

        # Always keep sink block 0 + top-K scoring historical blocks from [1 .. n_hist_blks-1]
        scores = torch.matmul(q, k_summary[:, :, 1:n_hist_blks, :].transpose(-1, -2)).squeeze(2) * scale  # (B, H, n-1)
        _, top_idx = torch.topk(scores, k=k_top, dim=-1, sorted=False)
        top_idx = top_idx + 1  # shift back after excluding block 0
        sink_idx = torch.zeros((bsz, n_h, 1), device=q.device, dtype=torch.long)
        blk_idx = torch.cat([sink_idx, top_idx], dim=-1)  # (B, H, 1 + K)
        gather_idx = blk_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, b_blk, d_h)
        k_hist = torch.gather(k_blks_full, 2, gather_idx).reshape(bsz, n_h, (1 + k_top) * b_blk, d_h)
        v_hist = torch.gather(v_blks_full, 2, gather_idx).reshape(bsz, n_h, (1 + k_top) * b_blk, d_h)
        k_sel = torch.cat([k_hist, k_local], dim=2)
        v_sel = torch.cat([v_hist, v_local], dim=2)
        fine_out = F.scaled_dot_product_attention(q, k_sel, v_sel, dropout_p=0.0, is_causal=False)
        if v_summary is not None:
            comp_out = F.scaled_dot_product_attention(
                q,
                k_summary[:, :, :n_hist_blks, :],
                v_summary[:, :, :n_hist_blks, :],
                dropout_p=0.0,
                is_causal=False,
            )
            alpha_t = (
                branch_alpha[:, :, :1, :].to(dtype=fine_out.dtype)
                if branch_alpha is not None
                else 0.15
            )
            return (1.0 - alpha_t) * fine_out + alpha_t * comp_out
        return fine_out

    # Multi-token prefill/training: iterate over fine-grained causal query tiles
    # Default tile aligns with block_size (e.g. 64 instead of coarse 256) so mid-sequence topic shifts
    # dynamically select their own Top-K blocks while keeping strict 0.0 future leakage via q_anchor = q_cur[:, :, :1].
    if int(sub_tile) > 0:
        q_tile = max(8, min(w_loc, int(sub_tile)))
    else:
        q_tile = max(b_blk, min(w_loc, b_blk))
    doc_blks_all: torch.Tensor | None = None
    blk_doc_first: torch.Tensor | None = None
    blk_doc_pure: torch.Tensor | None = None
    if doc_ids is not None and n_total_blks > 0:
        doc_blks_all = doc_ids[:, : n_total_blks * b_blk].view(bsz, n_total_blks, b_blk)
        blk_doc_first = doc_blks_all[:, :, 0]  # (B, N_blks)
        # A block summary is pure iff every token in the block belongs to the same document
        blk_doc_pure = (doc_blks_all == blk_doc_first.unsqueeze(-1)).all(dim=-1)  # (B, N_blks)
    out_chunks: list[torch.Tensor] = []
    for qs in range(0, t_q, q_tile):
        qe = min(t_q, qs + q_tile)
        q_cur = q[:, :, qs:qe, :]  # (B, H, q_len, Dh)
        q_len = qe - qs
        pos_start = q_offset + qs
        pos_end = q_offset + qe
        local_start = max(0, pos_start - w_loc)
        n_hist_blks = local_start // b_blk

        k_local = k[:, :, local_start:pos_end, :]
        v_local = v[:, :, local_start:pos_end, :]
        local_len = int(k_local.shape[2])

        # Local causal mask for [pos_start..pos_end) attending to [local_start..pos_end)
        q_pos = torch.arange(pos_start, pos_end, device=q.device).unsqueeze(1)
        k_loc_pos = torch.arange(local_start, pos_end, device=q.device).unsqueeze(0)
        loc_mask = (k_loc_pos <= q_pos).unsqueeze(0).unsqueeze(0)  # (1, 1, q_len, local_len)
        if doc_ids is not None:
            q_doc = doc_ids[:, pos_start:pos_end].unsqueeze(2)  # (B, q_len, 1)
            k_loc_doc = doc_ids[:, local_start:pos_end].unsqueeze(1)  # (B, 1, local_len)
            loc_mask = loc_mask & (q_doc == k_loc_doc).unsqueeze(1)  # (B, 1, q_len, local_len)

        if n_hist_blks <= 0:
            eff_mask = (
                torch.zeros(loc_mask.shape, device=q.device, dtype=q.dtype).masked_fill(~loc_mask, -1e4)
                if q.device.type == "npu"
                else loc_mask
            )
            out_chunks.append(
                F.scaled_dot_product_attention(q_cur, k_local, v_local, attn_mask=eff_mask, dropout_p=dropout_p)
            )
            continue

        if n_hist_blks <= k_top + 1:
            hist_len = n_hist_blks * b_blk
            k_sel = torch.cat([k[:, :, :hist_len, :], k_local], dim=2)
            v_sel = torch.cat([v[:, :, :hist_len, :], v_local], dim=2)
            if doc_ids is not None:
                q_doc = doc_ids[:, pos_start:pos_end].unsqueeze(2)
                k_h_doc = doc_ids[:, :hist_len].unsqueeze(1)
                hist_mask = (q_doc == k_h_doc).unsqueeze(1)
                full_mask = torch.cat([hist_mask, loc_mask.expand(bsz, 1, q_len, local_len)], dim=-1)
            else:
                hist_mask = torch.ones((1, 1, q_len, hist_len), device=q.device, dtype=torch.bool)
                full_mask = torch.cat([hist_mask, loc_mask], dim=-1)
            eff_mask = (
                torch.zeros(full_mask.shape, device=q.device, dtype=q.dtype).masked_fill(~full_mask, -1e4)
                if q.device.type == "npu"
                else full_mask
            )
            out_chunks.append(
                F.scaled_dot_product_attention(q_cur, k_sel, v_sel, attn_mask=eff_mask, dropout_p=dropout_p)
            )
            continue

        # Strictly causal 4-token anchor ending at tile start (pos_start): zero future leakage & doc-isolated
        a_start = max(0, qs - 3)
        q_hist = q[:, :, a_start : qs + 1, :]  # (B, H, a_len, Dh)
        if doc_ids is not None and q_hist.shape[2] > 1:
            a_doc = doc_ids[:, q_offset + a_start : pos_start + 1]  # (B, a_len)
            same_a = (a_doc == doc_ids[:, pos_start : pos_start + 1]).to(dtype=q_hist.dtype)
            w_a = same_a.view(bsz, 1, -1, 1)
            q_anchor = (q_hist * w_a).sum(dim=2, keepdim=True) / w_a.sum(dim=2, keepdim=True).clamp(min=1.0)
        elif q_hist.shape[2] > 1:
            q_anchor = q_hist.mean(dim=2, keepdim=True)
        else:
            q_anchor = q_hist
        scores = (
            torch.matmul(q_anchor, k_summary[:, :, 1:n_hist_blks, :].transpose(-1, -2)).squeeze(2) * scale
        )  # (B, H, n_hist_blks - 1)
        if doc_ids is not None and doc_blks_all is not None:
            # Strictly exclude cross-document historical blocks BEFORE Top-K selection so a prior
            # document's activations can never evict the current document's own Top-K blocks!
            anchor_doc = doc_ids[:, pos_start].view(bsz, 1, 1)  # (B, 1, 1)
            cand_has_doc = (doc_blks_all[:, 1:n_hist_blks, :] == anchor_doc).any(dim=-1)  # (B, n_hist_blks - 1)
            scores = scores.masked_fill(~cand_has_doc.unsqueeze(1), -1e9)
        _, top_idx = torch.topk(scores, k=k_top, dim=-1, sorted=False)
        top_idx = top_idx + 1
        sink_idx = torch.zeros((bsz, n_h, 1), device=q.device, dtype=torch.long)
        blk_idx = torch.cat([sink_idx, top_idx], dim=-1)  # (B, H, 1 + K)
        gather_idx = blk_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, b_blk, d_h)
        k_hist = torch.gather(k_blks_full, 2, gather_idx).reshape(bsz, n_h, (1 + k_top) * b_blk, d_h)
        v_hist = torch.gather(v_blks_full, 2, gather_idx).reshape(bsz, n_h, (1 + k_top) * b_blk, d_h)

        k_sel = torch.cat([k_hist, k_local], dim=2)
        v_sel = torch.cat([v_hist, v_local], dim=2)
        hist_len = (1 + k_top) * b_blk

        if doc_ids is not None:
            # Gather doc_ids corresponding to selected historical blocks per head
            doc_blks = doc_ids[:, : n_total_blks * b_blk].view(bsz, 1, n_total_blks, b_blk).expand(-1, n_h, -1, -1)
            doc_gather = blk_idx.unsqueeze(-1).expand(-1, -1, -1, b_blk)
            k_h_doc = torch.gather(doc_blks, 2, doc_gather).reshape(bsz, n_h, 1, hist_len)
            q_doc = doc_ids[:, pos_start:pos_end].view(bsz, 1, q_len, 1)
            hist_mask = q_doc == k_h_doc  # (B, H, q_len, hist_len)
            full_mask = torch.cat([hist_mask, loc_mask.expand(bsz, n_h, q_len, local_len)], dim=-1)
        else:
            hist_mask = torch.ones((1, 1, q_len, hist_len), device=q.device, dtype=torch.bool)
            full_mask = torch.cat([hist_mask, loc_mask], dim=-1)

        eff_mask = (
            torch.zeros(full_mask.shape, device=q.device, dtype=q.dtype).masked_fill(~full_mask, -1e4)
            if q.device.type == "npu"
            else full_mask
        )
        fine_out = F.scaled_dot_product_attention(q_cur, k_sel, v_sel, attn_mask=eff_mask, dropout_p=dropout_p)
        if v_summary is not None:
            # Dual-branch NSA++ compressed global summary attention provides smooth exact gradients to block_scorer.
            # When packed <BOS> doc_ids are present, strictly mask out cross-document and mixed-boundary blocks
            # so summary attention guarantees exact 0.0 cross-document leakage!
            alpha_tile = (
                branch_alpha[:, :, qs:qe, :].to(dtype=fine_out.dtype)
                if branch_alpha is not None
                else 0.15
            )
            if doc_ids is not None and blk_doc_first is not None and blk_doc_pure is not None:
                q_doc = doc_ids[:, pos_start:pos_end].unsqueeze(2)  # (B, q_len, 1)
                c_doc = blk_doc_first[:, :n_hist_blks].unsqueeze(1)  # (B, 1, n_hist_blks)
                c_pure = blk_doc_pure[:, :n_hist_blks].unsqueeze(1)  # (B, 1, n_hist_blks)
                comp_valid = (q_doc == c_doc) & c_pure  # (B, q_len, n_hist_blks)
                has_any = comp_valid.any(dim=-1, keepdim=True)  # (B, q_len, 1)
                # Guard rows with zero valid pure historical blocks to prevent all-(-inf) NaN in SDPA
                safe_valid = comp_valid.clone()
                if not bool(has_any.all()):
                    safe_valid[:, :, 0] = safe_valid[:, :, 0] | (~has_any.squeeze(-1))
                comp_mask = safe_valid.unsqueeze(1)  # (B, 1, q_len, n_hist_blks)
                comp_eff = (
                    torch.zeros(comp_mask.shape, device=q.device, dtype=q.dtype).masked_fill(~comp_mask, -1e4)
                    if q.device.type == "npu"
                    else comp_mask
                )
                comp_out = F.scaled_dot_product_attention(
                    q_cur,
                    k_summary[:, :, :n_hist_blks, :],
                    v_summary[:, :, :n_hist_blks, :],
                    attn_mask=comp_eff,
                    dropout_p=dropout_p,
                    is_causal=False,
                )
                blend = has_any.unsqueeze(1).to(dtype=fine_out.dtype) * alpha_tile
                fine_out = (1.0 - blend) * fine_out + blend * comp_out
            else:
                comp_out = F.scaled_dot_product_attention(
                    q_cur,
                    k_summary[:, :, :n_hist_blks, :],
                    v_summary[:, :, :n_hist_blks, :],
                    dropout_p=dropout_p,
                    is_causal=False,
                )
                fine_out = (1.0 - alpha_tile) * fine_out + alpha_tile * comp_out
        out_chunks.append(fine_out)

    return torch.cat(out_chunks, dim=2)


def _apply_rope_inline(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply interleaved RoPE (cos/sin shape (T, Dh)) to (B, H, T, Dh)."""
    orig_dtype = x.dtype
    head_dim = x.shape[-1]
    if cos.shape[-1] == head_dim // 2:
        cos = cos.repeat_interleave(2, dim=-1)
        sin = sin.repeat_interleave(2, dim=-1)
    xf = x.float()
    c = cos.to(device=x.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    s = sin.to(device=x.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    sign = torch.tensor([-1.0, 1.0], device=x.device, dtype=torch.float32).repeat(head_dim // 2)
    x_rot = xf.view(*xf.shape[:-1], head_dim // 2, 2).flip(-1).view_as(xf) * sign
    return (xf * c + x_rot * s).to(orig_dtype)


class LatentRecurrentCore(nn.Module):
    """Universal Adaptive-Halting Latent Recurrent Reasoning Core (System-2 in Continuous Space).

    Applies a shared-weight latent refinement block for k = 1..K steps with a learned ACT
    halting gate and arbitrary test-time depth scaling (``steps_override > max_steps``):
      - When ``config.latent_recur_mixer=False``: strictly token-wise SwiGLU recurrence.
      - When ``config.latent_recur_mixer=True``: full-block input-injected recurrence combining
        problem-anchor gating + strictly causal RoPE GQA context re-scanning + SwiGLU deliberation,
        so each latent loop can re-read the prompt and earlier scratchpad tokens with exact
        per-step KV-cache equivalence and zero future-token leakage.
    """

    def __init__(self, config: NeuralBrainConfig) -> None:
        super().__init__()
        self.d_model = int(config.d_model)
        self.max_steps = max(1, int(config.latent_recur_steps))
        self.use_mixer = bool(getattr(config, "latent_recur_mixer", False))
        self.ponder_weight = max(0.0, float(config.latent_ponder_weight))
        self.halt_eps = max(1e-4, min(0.25, float(config.latent_halt_epsilon)))
        self.eps = float(config.norm_eps)
        hidden = max(64, ((int(self.d_model * 2.0) + 63) // 64) * 64)

        self.norm_weight = nn.Parameter(torch.ones(self.d_model))
        self.step_emb = nn.Parameter(torch.zeros(self.max_steps, self.d_model))
        self.w1 = nn.Linear(self.d_model, hidden, bias=False)
        self.w3 = nn.Linear(self.d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, self.d_model, bias=False)
        self.halting_head = nn.Linear(self.d_model, 1, bias=True)

        nn.init.normal_(self.step_emb, std=0.01)
        nn.init.normal_(self.w1.weight, std=0.02)
        nn.init.normal_(self.w3.weight, std=0.02)
        nn.init.normal_(self.w2.weight, std=0.02 / max(1.0, (2.0 * self.max_steps) ** 0.5))
        nn.init.normal_(self.halting_head.weight, std=0.01)
        nn.init.constant_(self.halting_head.bias, -0.5)

        if self.use_mixer:
            self.n_heads = int(config.n_heads)
            self.n_kv_heads = int(config.effective_kv_heads)
            self.n_rep = self.n_heads // self.n_kv_heads
            self.head_dim = int(config.head_dim)
            self.window_size = int(config.effective_latent_window)
            self.use_qk_norm = bool(getattr(config, "qk_norm", False))
            self.q_dim = self.n_heads * self.head_dim
            self.kv_dim = self.n_kv_heads * self.head_dim
            self.attn_norm_weight = nn.Parameter(torch.ones(self.d_model))
            self.qkv_proj = nn.Linear(self.d_model, self.q_dim + 2 * self.kv_dim, bias=False)
            if self.use_qk_norm:
                self.q_norm_weight: nn.Parameter | None = nn.Parameter(torch.ones(self.head_dim))
                self.k_norm_weight: nn.Parameter | None = nn.Parameter(torch.ones(self.head_dim))
            else:
                self.q_norm_weight = None
                self.k_norm_weight = None
            self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
            # Problem-anchor input injection prevents deep loops (k=8..64) from drifting away from the prompt
            self.anchor_gate = nn.Linear(self.d_model * 2, self.d_model, bias=True)
            nn.init.normal_(self.qkv_proj.weight, std=0.02)
            nn.init.normal_(self.o_proj.weight, std=0.02 / max(1.0, (2.0 * self.max_steps) ** 0.5))
            nn.init.normal_(self.anchor_gate.weight, std=0.01)
            nn.init.constant_(self.anchor_gate.bias, -1.5)

    @staticmethod
    def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (xf * inv * weight.float()).to(dtype=x.dtype)

    def _step_encoding(self, step_idx: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return step embedding supporting arbitrary test-time extrapolation beyond max_steps."""
        if step_idx < self.max_steps:
            return self.step_emb[step_idx].to(device=device, dtype=dtype)
        # Smooth sinusoidal continuation for test-time depth scaling (k >= max_steps)
        base = self.step_emb[-1].to(device=device, dtype=torch.float32)
        extra = float(step_idx - self.max_steps + 1)
        half = self.d_model // 2
        freq = torch.exp(
            -math.log(1000.0) * torch.arange(half, device=device, dtype=torch.float32) / float(max(1, half))
        )
        phase = extra * freq
        sin_ext = torch.cat([torch.sin(phase), torch.cos(phase)], dim=0)
        if sin_ext.numel() < self.d_model:
            sin_ext = F.pad(sin_ext, (0, self.d_model - sin_ext.numel()))
        return (base + 0.02 * sin_ext[: self.d_model]).to(dtype=dtype)

    def _refine_step(
        self,
        h: torch.Tensor,
        x_anchor_norm: torch.Tensor,
        step_idx: int,
        *,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        step_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        step_vec = self._step_encoding(step_idx, h.device, h.dtype)
        present_step_kv: tuple[torch.Tensor, torch.Tensor] | None = None

        if self.use_mixer:
            bsz, seq_len, _ = h.shape
            h_attn_in = self._rms_norm(h, self.attn_norm_weight, self.eps) + step_vec
            # Problem-anchor input injection keeps original prompt semantics available at every loop depth
            inj_g = torch.sigmoid(self.anchor_gate(torch.cat([h_attn_in, x_anchor_norm], dim=-1)))
            h_attn_in = h_attn_in + inj_g * x_anchor_norm

            qkv = self.qkv_proj(h_attn_in)
            q_raw, k_raw, v_raw = torch.split(qkv, [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
            q = q_raw.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = k_raw.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = v_raw.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if self.use_qk_norm and self.q_norm_weight is not None and self.k_norm_weight is not None:
                q = _rms_norm_head(q, self.q_norm_weight, self.eps)
                k = _rms_norm_head(k, self.k_norm_weight, self.eps)
            if cos is not None and sin is not None:
                q = _apply_rope_inline(q, cos, sin)
                k = _apply_rope_inline(k, cos, sin)
            if step_kv is not None:
                k = torch.cat([step_kv[0], k], dim=2)
                v = torch.cat([step_kv[1], v], dim=2)
            total_k = int(k.shape[2])
            if self.window_size > 0 and total_k > self.window_size:
                present_step_kv = (k[:, :, -self.window_size :, :], v[:, :, -self.window_size :, :])
            else:
                present_step_kv = (k, v)

            k_attn = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
            v_attn = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v

            attn_out = _sliding_window_causal_sdpa(
                q,
                k_attn,
                v_attn,
                window_size=self.window_size,
                doc_ids=doc_ids if step_kv is None else None,
                q_offset=total_k - seq_len,
                dropout_p=0.0,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
            damp = 1.0 if step_idx < self.max_steps else (1.0 / (1.0 + 0.25 * float(step_idx - self.max_steps + 1)))
            h = h + (damp * self.o_proj(attn_out))
        else:
            damp = 1.0 if step_idx < self.max_steps else (1.0 / (1.0 + 0.25 * float(step_idx - self.max_steps + 1)))

        h_norm = self._rms_norm(h, self.norm_weight, self.eps) + step_vec
        return h + (damp * self.w2(F.silu(self.w1(h_norm)) * self.w3(h_norm))), present_step_kv

    def forward(
        self,
        x: torch.Tensor,
        *,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        steps_override: int | None = None,
        min_steps: int = 1,
        return_kv: bool = False,
        grad_checkpoint: bool = False,
    ) -> Any:
        """Run adaptive latent recursion and return (refined_hidden, ponder_loss, stats[, step_kvs])."""
        bsz, seq_len, _ = x.shape
        device = x.device
        threshold = 1.0 - self.halt_eps
        eff_max_steps = max(1, int(steps_override)) if steps_override is not None else self.max_steps
        eff_min_steps = max(1, min(eff_max_steps, int(min_steps)))

        x_anchor_norm = self._rms_norm(x, self.attn_norm_weight, self.eps) if self.use_mixer else x
        h = x
        acc_out = torch.zeros_like(x, dtype=torch.float32)
        cum_halt = torch.zeros((bsz, seq_len, 1), device=device, dtype=torch.float32)
        remainder = torch.ones((bsz, seq_len, 1), device=device, dtype=torch.float32)
        n_updates = torch.zeros((bsz, seq_len, 1), device=device, dtype=torch.float32)
        still_running = torch.ones((bsz, seq_len, 1), device=device, dtype=torch.bool)
        div_accum = torch.zeros((), device=device, dtype=torch.float32)
        steps_executed = 0
        converged = False
        present_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if (self.use_mixer and return_kv) else None

        use_step_ckpt = bool(grad_checkpoint) and self.training and (not return_kv) and torch.is_grad_enabled()
        for k in range(eff_max_steps):
            steps_executed = k + 1
            prev_step_kv = past_kv[k] if (past_kv is not None and k < len(past_kv)) else None
            if use_step_ckpt:
                def _ckpt_refine(
                    h_in: torch.Tensor,
                    anchor_in: torch.Tensor,
                    step_i: int = k,
                    c_in: torch.Tensor | None = cos,
                    s_in: torch.Tensor | None = sin,
                    d_in: torch.Tensor | None = doc_ids,
                ) -> torch.Tensor:
                    out_step, _ = self._refine_step(
                        h_in, anchor_in, step_i, cos=c_in, sin=s_in, doc_ids=d_in, step_kv=None
                    )
                    return out_step

                h_next = _grad_ckpt(_ckpt_refine, h, x_anchor_norm, use_reentrant=False)
                new_step_kv = None
            else:
                h_next, new_step_kv = self._refine_step(
                    h,
                    x_anchor_norm,
                    k,
                    cos=cos,
                    sin=sin,
                    doc_ids=doc_ids,
                    step_kv=prev_step_kv,
                )
            if present_kvs is not None and new_step_kv is not None:
                present_kvs.append(new_step_kv)

            step_div = (h_next.float() - h.float()).norm(dim=-1) / (h.float().norm(dim=-1) + 1e-6)
            div_accum = div_accum + step_div.detach().mean()

            p_k = torch.sigmoid(self.halting_head(h_next).float())  # (B, T, 1)
            if (k + 1) < eff_min_steps:
                # Enforce minimum deliberation depth during forced test-time System-2 thinking
                p_k = p_k * 0.0
            is_last = k == eff_max_steps - 1
            will_halt = still_running & ((cum_halt + p_k >= threshold) | is_last)
            cont_running = still_running & (~will_halt)

            w_k = torch.where(will_halt, remainder, torch.where(cont_running, p_k, torch.zeros_like(p_k)))
            acc_out = acc_out + w_k * h_next.float()

            n_updates = n_updates + still_running.float()
            remainder = torch.where(cont_running, (remainder - p_k).clamp(min=0.0), remainder)
            cum_halt = torch.where(
                cont_running, cum_halt + p_k, torch.where(will_halt, torch.ones_like(cum_halt), cum_halt)
            )
            still_running = cont_running
            h = h_next

            # Early exit at eval when all tokens halt or fixed-point iteration converges
            can_early_exit = (not self.training) and (not bool(still_running.any())) and (present_kvs is None)
            if can_early_exit:
                break
            if (
                (not self.training)
                and (present_kvs is None)
                and ((k + 1) >= eff_min_steps)
                and (not is_last)
                and bool(still_running.any())
                and float(step_div.detach().mean().item()) < 1e-3
            ):
                acc_out = acc_out + torch.where(still_running, remainder, torch.zeros_like(remainder)) * h.float()
                still_running = torch.zeros_like(still_running)
                converged = True
                break

        mean_steps = float(n_updates.detach().mean().item())
        mean_div = float((div_accum / float(max(1, steps_executed))).item())
        ponder_loss = (n_updates + remainder).mean() * self.ponder_weight
        depth_frac = (mean_steps - 1.0) / float(max(1, eff_max_steps - 1)) if eff_max_steps > 1 else 0.0
        epistemic = max(0.0, min(1.0, 0.5 * depth_frac + 0.5 * math.tanh(mean_div * 2.0)))
        stats = {
            "mean_steps": round(mean_steps, 4),
            "steps_executed": float(steps_executed),
            "max_steps": float(eff_max_steps),
            "latent_divergence": round(mean_div, 5),
            "epistemic_uncertainty": round(epistemic, 4),
            "mixer_enabled": float(1.0 if self.use_mixer else 0.0),
            "converged": float(1.0 if converged else 0.0),
        }
        out_h = acc_out.to(dtype=x.dtype)
        if return_kv:
            return out_h, ponder_loss, stats, present_kvs
        return out_h, ponder_loss, stats


class ProcessValueHead(nn.Module):
    """Native Process Reward / Value Head V(h_t) in (0, 1) for self-critique, backtracking, and RLVR."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.eps = float(eps)
        mid = max(64, self.d_model // 2)
        self.norm_weight = nn.Parameter(torch.ones(self.d_model))
        self.fc1 = nn.Linear(self.d_model, mid, bias=True)
        self.fc2 = nn.Linear(mid, 1, bias=True)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.01)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, hidden: torch.Tensor, *, return_logits: bool = False) -> Any:
        hf = hidden.float()
        inv = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        hn = (hf * inv * self.norm_weight.float()).to(dtype=self.fc1.weight.dtype)
        logits = self.fc2(F.silu(self.fc1(hn))).squeeze(-1).float()
        probs = torch.sigmoid(logits)
        return (probs, logits) if return_logits else probs


class ContinuousThoughtProjector(nn.Module):
    """Identity-anchored projector feeding continuous hidden states back into embedding space (<MEM> thinking).

    Enables Coconut-style lossless superposition reasoning: intermediate thought steps remain
    continuous dense vectors instead of collapsing to 1-hot discrete tokens.
    """

    def __init__(self, d_model: int, eps: float = 1e-6, init_scale: float = 0.05) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.eps = float(eps)
        mid = max(64, self.d_model)
        self.norm_weight = nn.Parameter(torch.ones(self.d_model))
        self.fc1 = nn.Linear(self.d_model, mid, bias=False)
        self.fc2 = nn.Linear(mid, self.d_model, bias=False)
        self.out_scale = nn.Parameter(torch.tensor(float(init_scale), dtype=torch.float32))
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc2.weight)  # Exact normalized-identity skip at initialization

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hf = hidden.float()
        inv = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        hn = (hf * inv * self.norm_weight.float()).to(dtype=self.fc1.weight.dtype)
        delta = self.fc2(F.silu(self.fc1(hn)))
        scale = self.out_scale.abs().clamp(min=1e-3, max=2.0).to(dtype=hn.dtype)
        return (hn + delta) * scale


class SemanticHead(nn.Module):
    """Lightweight isotropic contrastive embedding head fixing pure-decoder anisotropy."""

    def __init__(self, d_model: int, out_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.out_dim = int(out_dim)
        self.eps = float(eps)
        mid = max(64, self.d_model // 2)
        self.norm_weight = nn.Parameter(torch.ones(self.d_model))
        self.fc1 = nn.Linear(self.d_model, mid, bias=False)
        self.fc2 = nn.Linear(mid, self.out_dim, bias=False)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.normal_(self.fc2.weight, std=0.02)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project hidden vectors (..., D) to unit L2-normalized semantic embeddings (..., out_dim)."""
        h_f = hidden.float()
        inv_rms = torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        h_norm = (h_f * inv_rms * self.norm_weight.float()).to(self.fc1.weight.dtype)
        z = self.fc2(F.silu(self.fc1(h_norm))).float()
        return F.normalize(z, p=2.0, dim=-1, eps=1e-6)


def _dispatch_moe_experts(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_w1: torch.Tensor,
    routed_w3: torch.Tensor,
    routed_w2: torch.Tensor,
) -> torch.Tensor:
    """Sorted-token single-sync MoE dispatch eliminating per-expert GPU-CPU stream stalls.

    Groups all ``(N_tok * top_k)`` assignments contiguously by expert ID via one ``argsort`` +
    one ``bincount`` instead of ``E`` separate ``bool(hit_mask.any())`` / ``nonzero()`` scans.
    Mathematically identical to summing weighted SwiGLU expert outputs per token.
    """
    n_tok = int(x_flat.shape[0])
    num_experts = int(routed_w1.shape[0])
    top_k = int(topk_idx.shape[1])
    if n_tok == 0 or num_experts == 0:
        return torch.zeros_like(x_flat)

    flat_e = topk_idx.reshape(-1)  # (N_tok * K,)
    flat_w = topk_weights.reshape(-1, 1)  # (N_tok * K, 1)
    flat_tok = torch.arange(n_tok, device=x_flat.device, dtype=torch.long).repeat_interleave(top_k)

    # Single sort groups every token routed to expert e into one contiguous memory slice
    order = torch.argsort(flat_e, stable=False)
    sorted_tok = flat_tok.index_select(0, order)
    sorted_w = flat_w.index_select(0, order)
    x_sorted = x_flat.index_select(0, sorted_tok)  # (N_tok * K, D)
    counts = torch.bincount(flat_e, minlength=num_experts).tolist()

    y_sorted = torch.empty_like(x_sorted)
    offset = 0
    for e_id, cnt in enumerate(counts):
        if cnt == 0:
            continue
        end = offset + cnt
        x_e = x_sorted[offset:end]
        h_e = F.silu(F.linear(x_e, routed_w1[e_id])) * F.linear(x_e, routed_w3[e_id])
        y_sorted[offset:end] = F.linear(h_e, routed_w2[e_id]) * sorted_w[offset:end]
        offset = end

    out_flat = torch.zeros_like(x_flat)
    out_flat.index_add_(0, sorted_tok, y_sorted)
    return out_flat


class AdditiveMoEBank(nn.Module):
    """Birth-invariant additive Top-K Sparse MoE expert bank (exact 0.0 output at birth, live gradients)."""

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int,
        expert_hidden: int,
        *,
        aux_loss_weight: float = 0.01,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_experts = max(1, int(num_experts))
        self.top_k = max(1, min(int(top_k), self.num_experts))
        self.expert_hidden = max(64, int(expert_hidden))
        self.aux_loss_weight = float(aux_loss_weight)

        self.router = nn.Linear(self.d_model, self.num_experts, bias=False)
        self.routed_w1 = nn.Parameter(torch.empty(self.num_experts, self.expert_hidden, self.d_model))
        self.routed_w3 = nn.Parameter(torch.empty(self.num_experts, self.expert_hidden, self.d_model))
        self.routed_w2 = nn.Parameter(torch.zeros(self.num_experts, self.d_model, self.expert_hidden))
        self.last_aux_loss: torch.Tensor | None = None

        nn.init.normal_(self.router.weight, std=0.02)
        nn.init.normal_(self.routed_w1, std=0.02)
        nn.init.normal_(self.routed_w3, std=0.02)
        # Exact zero output at birth -> zero eviction & zero softmax dilution of previously trained experts!

    def export_spec(self) -> dict[str, Any]:
        return {
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "expert_hidden": self.expert_hidden,
            "aux_loss_weight": self.aux_loss_weight,
        }

    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        router_logits = self.router(x_flat).float()
        router_probs = F.softmax(router_logits, dim=-1)
        topk_vals, topk_idx = torch.topk(router_probs, k=self.top_k, dim=-1)
        topk_weights = (topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-6)).to(x_flat.dtype)

        if self.training and self.aux_loss_weight > 0.0:
            one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float().sum(dim=1) / float(self.top_k)
            frac_tokens = one_hot.mean(dim=0)
            mean_probs = router_probs.mean(dim=0)
            self.last_aux_loss = float(self.num_experts) * (frac_tokens * mean_probs).sum() * self.aux_loss_weight
        else:
            self.last_aux_loss = None

        return _dispatch_moe_experts(
            x_flat, topk_idx, topk_weights, self.routed_w1, self.routed_w3, self.routed_w2
        )


class SparseMoESwiGLU(nn.Module):
    """DeepSeek-style Shared + Top-K Routed Sparse MoE FFN with fused continual micro-experts."""

    def __init__(self, config: NeuralBrainConfig) -> None:
        super().__init__()
        self.d_model = int(config.d_model)
        self.num_experts = int(config.moe_num_experts)
        self.top_k = int(config.moe_top_k)
        self.expert_hidden = int(config.effective_moe_expert_hidden)
        self.shared_hidden = (
            int(config.ffn_hidden_override) if int(config.ffn_hidden_override) > 0 else self.expert_hidden
        )
        self.aux_loss_weight = float(config.moe_aux_loss_weight)
        self.aux_free_balance = bool(getattr(config, "moe_aux_free_balance", False))
        self.aux_free_bias_lr = 0.01
        self.routing_decay = float(getattr(config, "micro_expert_routing_decay", 1.0))
        self.learnable_micro_expert_gate = bool(getattr(config, "learnable_micro_expert_gate", False))

        # Always-on shared SwiGLU expert preserves core syntax/knowledge stability
        self.w1 = nn.Linear(self.d_model, self.shared_hidden, bias=False)
        self.w3 = nn.Linear(self.d_model, self.shared_hidden, bias=False)
        self.w2 = nn.Linear(self.shared_hidden, self.d_model, bias=False)

        # Routed MoE experts stored as contiguous 3D tensors for sorted-token dispatch
        self.router = nn.Linear(self.d_model, self.num_experts, bias=False)
        self.routed_w1 = nn.Parameter(torch.empty(self.num_experts, self.expert_hidden, self.d_model))
        self.routed_w3 = nn.Parameter(torch.empty(self.num_experts, self.expert_hidden, self.d_model))
        self.routed_w2 = nn.Parameter(torch.empty(self.num_experts, self.d_model, self.expert_hidden))
        if self.aux_free_balance:
            # DeepSeek-V3 style auxiliary-loss-free routing bias (only registered when enabled -> 100% legacy compat)
            self.register_buffer("router_bias", torch.zeros(self.num_experts, dtype=torch.float32))
        else:
            self.router_bias = None

        # Birth-invariant additive MoE growth banks (empty by default -> 0 legacy state_dict change)
        self.extra_moe_banks = nn.ModuleList()

        # Identical post-deployment zero-forgetting continual micro-experts interface
        self.micro_experts = nn.ModuleList()
        self.top_k_experts = 2
        self.last_aux_loss: torch.Tensor | None = None

        scale = 0.02 / max(1.0, (2.0 * config.n_layers) ** 0.5)
        nn.init.normal_(self.w1.weight, std=0.02)
        nn.init.normal_(self.w3.weight, std=0.02)
        nn.init.normal_(self.w2.weight, std=scale)
        nn.init.normal_(self.router.weight, std=0.02)
        nn.init.normal_(self.routed_w1, std=0.02)
        nn.init.normal_(self.routed_w3, std=0.02)
        nn.init.normal_(self.routed_w2, std=scale)

    @torch.no_grad()
    def append_moe_bank(
        self,
        num_new_experts: int,
        *,
        top_k: int | None = None,
        expert_hidden: int | None = None,
    ) -> AdditiveMoEBank:
        """Append a birth-invariant zero-output Sparse MoE expert bank (exact 0.0 forgetting)."""
        dev = self.w1.weight.device
        dt = self.w1.weight.dtype
        eff_k = int(top_k) if top_k is not None else min(self.top_k, max(1, int(num_new_experts)))
        eff_h = int(expert_hidden) if expert_hidden is not None else self.expert_hidden
        bank = AdditiveMoEBank(
            self.d_model,
            int(num_new_experts),
            eff_k,
            eff_h,
            aux_loss_weight=self.aux_loss_weight,
        ).to(device=dev, dtype=dt)
        self.extra_moe_banks.append(bank)
        return bank

    @property
    def total_routed_experts(self) -> int:
        return self.num_experts + sum(int(b.num_experts) for b in self.extra_moe_banks)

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
    ) -> Any:
        from .model import SwiGLUMicroExpert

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

    def forward(
        self,
        x: torch.Tensor,
        *,
        prefix_state: tuple[torch.Tensor, int] | None = None,
        doc_ids: torch.Tensor | None = None,
        return_prefix: bool = False,
        semantic_head: SemanticHead | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, int] | None]:
        from .model import SwiGLU

        bsz, seq_len, dim = x.shape
        shared_out = self.w2(F.silu(self.w1(x)) * self.w3(x))

        # Top-K token-level sparse MoE routing + optional DeepSeek-V3 aux-loss-free bias balancing
        x_flat = x.reshape(-1, dim)  # (N_tok, D)
        router_logits = self.router(x_flat).float()  # (N_tok, E)
        router_probs = F.softmax(router_logits, dim=-1)
        if self.aux_free_balance and self.router_bias is not None:
            sel_scores = router_probs + self.router_bias.to(device=router_probs.device, dtype=router_probs.dtype)
            _, topk_idx = torch.topk(sel_scores, k=self.top_k, dim=-1)
            topk_vals = router_probs.gather(dim=-1, index=topk_idx)
        else:
            topk_vals, topk_idx = torch.topk(router_probs, k=self.top_k, dim=-1)
        topk_weights = (topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)

        aux_terms: list[torch.Tensor] = []
        if self.training:
            one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float().sum(dim=1) / float(self.top_k)
            frac_tokens = one_hot.mean(dim=0)
            if self.aux_free_balance and self.router_bias is not None:
                with torch.no_grad():
                    target_load = 1.0 / float(self.num_experts)
                    load_err = target_load - frac_tokens
                    self.router_bias.add_(self.aux_free_bias_lr * torch.sign(load_err)).clamp_(-3.0, 3.0)
            if self.aux_loss_weight > 0.0:
                mean_probs = router_probs.mean(dim=0)
                aux_terms.append(float(self.num_experts) * (frac_tokens * mean_probs).sum() * self.aux_loss_weight)

        routed_flat = _dispatch_moe_experts(
            x_flat, topk_idx, topk_weights, self.routed_w1, self.routed_w3, self.routed_w2
        )

        for bank in self.extra_moe_banks:
            routed_flat = routed_flat + bank(x_flat)
            if bank.last_aux_loss is not None:
                aux_terms.append(bank.last_aux_loss)

        self.last_aux_loss = torch.stack(aux_terms).mean() if aux_terms else None

        base = shared_out + routed_flat.view(bsz, seq_len, dim)
        n_exp = len(self.micro_experts)
        if n_exp == 0:
            return (base, None) if return_prefix else base

        gates, new_prefix = SwiGLU._compute_expert_gates(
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
