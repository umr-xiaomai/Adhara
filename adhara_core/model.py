"""Adhara-SRG (Self-Routing Graph) Foundation Model.

A layerless, self-routed, dynamically expandable post-Transformer architecture:
- Zero rigid layer stack (no layers.*.mlp, no static Transformer block array).
- Autonomous SequenceOpPool (LatentAttnOp + DeltaRecurrentOp) sharing one
  compact per-step SharedLatentKV projection.
- Unified PagedUnitPool hosting both locked foundation units and online
  Delta-writable slots inside one spherical routing-state space.
- Subspace Split Expansion (SSE) with a fixed dispatch budget and bounded pages.
- End-conditioned multi-slot OnlineSlotWriteHead with background sink slot (m=0).
"""

from __future__ import annotations

import math
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .config import AI_ID, BOS_ID, EOS_ID, MEM_ID, PAD_ID, SEP_ID, SRGConfig
from .contextual import SpanTransition, unit
from .duplex import DuplexBridge
from .episodic_memory import SRGEpisodicMemoryBank
from .kernels import chunked_linear_ce_zloss
from .sequence_ops import DeltaRecurrentOp, LatentAttnOp, RMSNorm, SequenceOpPool, build_text_pos_coords, ensure_sdpa_backend
from .tokenizer import ByteBPETokenizer
from .unit_pool import PagedUnitPool, UnitPage


class FixedStageOp(nn.Module):
    """Fixed pre-norm hybrid stage for Huginn/LOOM-style prelude & coda sandwich wrapping.

    Uses alternating Gated DeltaNet and M-RoPE Latent Attention paired with a SwiGLU FFN,
    avoiding rigid Transformer ``layers.*`` / ``.mlp.*`` naming conventions.
    """

    def __init__(self, config: SRGConfig, stage_id: int, *, use_attn: bool, total_stages: int) -> None:
        super().__init__()
        self.use_attn = bool(use_attn)
        self.d_model = int(config.d_model)
        self.seq_norm = RMSNorm(self.d_model, eps=config.norm_eps)
        if self.use_attn:
            self.latent_down = nn.Linear(self.d_model, int(config.d_kv_latent), bias=False)
            nn.init.normal_(self.latent_down.weight, std=0.02)
            self.seq_op: nn.Module = LatentAttnOp(config, op_id=stage_id)
        else:
            self.latent_down = None
            self.seq_op = DeltaRecurrentOp(config, op_id=stage_id)
        self.ffn = ResidualCore(self.d_model, config.residual_ff_dim, max(1, total_stages), config.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        pos_coords: torch.Tensor,
        doc_ids: torch.Tensor | None,
        stage_cache: dict[str, Any] | None = None,
        *,
        has_doc_boundary: bool | None = None,
        need_cache: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        bsz, seq_len, _ = x.shape
        x_norm = self.seq_norm(x)
        has_prior = bool(stage_cache)

        if self.use_attn:
            assert self.latent_down is not None and isinstance(self.seq_op, LatentAttnOp)
            z_cur = self.latent_down(x_norm)
            if stage_cache is not None and "shared_latent_kv" in stage_cache:
                z_all = torch.cat([stage_cache["shared_latent_kv"].to(z_cur.dtype), z_cur], dim=1)
                kv_pos = torch.cat([stage_cache["pos_coords"].to(pos_coords.device), pos_coords], dim=1)
                if doc_ids is not None and stage_cache.get("doc_ids") is not None:
                    kv_doc = torch.cat([stage_cache["doc_ids"].to(doc_ids.device), doc_ids], dim=1)
                else:
                    kv_doc = doc_ids
            else:
                z_all = z_cur
                kv_pos = pos_coords
                kv_doc = doc_ids
            dx_seq, _ = self.seq_op(
                x_norm,
                z_all,
                pos_coords,
                kv_pos,
                q_doc_ids=doc_ids,
                kv_doc_ids=kv_doc,
                ablate_transitions=True,
                token_gate=None,
                has_doc_split=has_doc_boundary if not has_prior else None,
            )
            new_cache: dict[str, Any] = (
                {
                    "shared_latent_kv": z_all.detach(),
                    "pos_coords": kv_pos.detach(),
                    "doc_ids": kv_doc.detach() if kv_doc is not None else None,
                }
                if need_cache
                else {}
            )
        else:
            assert isinstance(self.seq_op, DeltaRecurrentOp)
            ones_gate = torch.ones((bsz, seq_len), device=x.device, dtype=torch.float32)
            dx_seq, _, new_cache = self.seq_op(
                x_norm,
                ones_gate,
                doc_ids=doc_ids,
                cache_entry=stage_cache,
                ablate_transitions=True,
                has_doc_boundary=has_doc_boundary if not has_prior else None,
                need_cache=need_cache,
            )

        x_out = x + dx_seq
        x_out = x_out + self.ffn(x_out)
        return x_out, new_cache


class ResidualCore(nn.Module):
    """Compact invariant SwiGLU stabilizer (<1% of total parameters)."""

    def __init__(self, d_model: int, ff_dim: int, n_steps: int, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model, eps=norm_eps)
        self.gate_proj = nn.Linear(d_model, ff_dim, bias=False)
        self.up_proj = nn.Linear(d_model, ff_dim, bias=False)
        self.down_proj = nn.Linear(ff_dim, d_model, bias=False)
        self.scale = 1.0 / math.sqrt(max(1.0, float(n_steps)))
        nn.init.normal_(self.gate_proj.weight, std=0.02)
        nn.init.normal_(self.up_proj.weight, std=0.02)
        nn.init.normal_(self.down_proj.weight, std=0.02 * self.scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h)) * self.scale


class StepAttnRes(nn.Module):
    """Depth-wise Block Attention Residuals across SRG routing steps (Kimi AttnRes).

    Replaces static uniform residual accumulation with learned zero-initialized
    per-step pseudo-queries attending over accumulated block deltas along the depth axis.
    Zero cross-token interaction preserves exact incremental KV-cache equivalence.
    """

    def __init__(self, max_steps: int, d_model: int, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.max_steps = int(max_steps)
        self.d_model = int(d_model)
        # Zero-init queries yield uniform depth weights at step 0 for stable startup.
        self.step_queries = nn.Parameter(torch.zeros(self.max_steps, self.d_model))
        self.final_query = nn.Parameter(torch.zeros(self.d_model))
        self.key_norm = RMSNorm(self.d_model, eps=norm_eps)

    def _aggregate(
        self,
        hist_blocks: torch.Tensor,
        partial: torch.Tensor,
        in_block: int,
        query: torch.Tensor,
    ) -> torch.Tensor:
        vals = hist_blocks if in_block == 0 else torch.cat([hist_blocks, partial.unsqueeze(0)], dim=0)
        if vals.shape[0] == 1:
            return vals[0]
        keys = self.key_norm(vals)
        logits = torch.einsum("d,nbtd->nbt", query.float(), keys.float())
        weights = F.softmax(logits, dim=0).to(vals.dtype)
        return torch.einsum("nbt,nbtd->btd", weights, vals)

    def aggregate_step(
        self,
        hist_blocks: torch.Tensor,
        partial: torch.Tensor,
        in_block: int,
        step_idx: int,
    ) -> torch.Tensor:
        idx = min(max(0, int(step_idx)), self.max_steps - 1)
        return self._aggregate(hist_blocks, partial, in_block, self.step_queries[idx])

    def aggregate_final(
        self,
        hist_blocks: torch.Tensor,
        partial: torch.Tensor,
        in_block: int,
    ) -> torch.Tensor:
        return self._aggregate(hist_blocks, partial, in_block, self.final_query)


class MTPStage(nn.Module):
    """Single lightweight Multi-Token Prediction refinement stage sharing backbone embeddings."""

    def __init__(self, config: SRGConfig, stage_idx: int) -> None:
        super().__init__()
        self.d_model = int(config.d_model)
        self.h_norm = RMSNorm(self.d_model, eps=config.norm_eps)
        self.e_norm = RMSNorm(self.d_model, eps=config.norm_eps)
        self.fuse_proj = nn.Linear(self.d_model * 2, self.d_model, bias=False)
        nn.init.normal_(self.fuse_proj.weight, std=0.02)
        self.refiner = FixedStageOp(
            config,
            stage_id=int(config.prelude_steps) + int(config.coda_steps) + int(stage_idx),
            use_attn=True,
            total_stages=max(1, int(config.mtp_steps)),
        )

    def forward(
        self,
        prev_hidden: torch.Tensor,
        next_tok_emb: torch.Tensor,
        pos_coords: torch.Tensor,
        doc_ids: torch.Tensor | None,
        stage_cache: dict[str, Any] | None = None,
        *,
        has_doc_boundary: bool | None = None,
        need_cache: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        fused = self.fuse_proj(torch.cat([self.h_norm(prev_hidden), self.e_norm(next_tok_emb)], dim=-1))
        return self.refiner(
            fused,
            pos_coords,
            doc_ids,
            stage_cache=stage_cache,
            has_doc_boundary=has_doc_boundary,
            need_cache=need_cache,
        )


class MultiTokenPredictor(nn.Module):
    """Lightweight Multi-Token Prediction head for training lookahead and speculative drafting.

    Reuses the main model's token embeddings and output projection so overhead stays tiny,
    strictly respects <BOS> document boundaries during packed pretraining, and maintains
    incremental hidden & KV states across multi-step autoregressive drafting.
    """

    def __init__(self, config: SRGConfig) -> None:
        super().__init__()
        self.mtp_steps = int(config.mtp_steps)
        self.pos_ndims = int(config.pos_ndims)
        self.mtp_stages = nn.ModuleList([MTPStage(config, stage_idx=i) for i in range(self.mtp_steps)])

    def compute_loss(
        self,
        main_hidden: torch.Tensor,
        targets: torch.Tensor,
        tok_emb: nn.Embedding,
        final_norm_fn: Any,
        out_weight: torch.Tensor,
        *,
        pos_coords: torch.Tensor,
        doc_ids: torch.Tensor | None,
        target_weights: torch.Tensor | None = None,
        stage_loss_scales: Sequence[float] | None = None,
        use_ckpt: bool = False,
        vocab_size: int,
    ) -> torch.Tensor | None:
        cur_h = main_hidden
        cur_targets = targets
        cur_pos = pos_coords
        cur_docs = doc_ids
        cur_weights = target_weights
        cur_valid_row: torch.Tensor | None = None
        stage_losses: list[torch.Tensor] = []

        for stage_idx, stage in enumerate(self.mtp_stages):
            if cur_h.shape[1] <= 1:
                break
            h_prev = cur_h[:, :-1, :]
            tok_in = cur_targets[:, :-1]
            tgt_next = cur_targets[:, 1:]
            next_pos = cur_pos[:, 1:, :]
            next_docs = cur_docs[:, 1:] if cur_docs is not None else None
            next_weights = cur_weights[:, 1:] if cur_weights is not None else None

            valid_in = (tok_in != -100) & (tok_in != PAD_ID)
            if cur_valid_row is not None:
                valid_in = valid_in & cur_valid_row[:, :-1]
            if cur_docs is not None:
                same_doc = cur_docs[:, :-1] == cur_docs[:, 1:]
                valid_pair = valid_in & same_doc
            else:
                valid_pair = valid_in
            eff_tgt = torch.where(
                valid_pair & (tgt_next != PAD_ID),
                tgt_next,
                torch.full_like(tgt_next, -100),
            )

            tok_safe = tok_in.clamp(min=0, max=vocab_size - 1)
            tok_e = tok_emb(tok_safe).to(h_prev.dtype)

            # Strictly zero invalid / cross-<BOS> rows before fusion AND isolate them in unique
            # negative document IDs so subsequent valid tokens in the next document can never
            # attend to or backpropagate through a prior document's hidden state.
            valid_f = valid_pair.unsqueeze(-1).to(h_prev.dtype)
            h_prev_clean = h_prev * valid_f
            tok_e_clean = tok_e * valid_f
            invalid_doc_ids = -(
                torch.arange(1, h_prev.shape[1] + 1, device=h_prev.device, dtype=torch.long)
                .unsqueeze(0)
                .expand_as(valid_pair)
            )
            if next_docs is not None:
                stage_docs: torch.Tensor | None = torch.where(valid_pair, next_docs, invalid_doc_ids)
                has_boundary = bool(
                    stage_docs.shape[1] > 1 and (stage_docs[:, 1:] != stage_docs[:, :-1]).any()
                )
            elif not bool(valid_pair.all().item()):
                base_docs = torch.zeros_like(invalid_doc_ids)
                stage_docs = torch.where(valid_pair, base_docs, invalid_doc_ids)
                has_boundary = True
            else:
                stage_docs = None
                has_boundary = False

            if use_ckpt:
                def _mtp_fn(
                    h_in: torch.Tensor,
                    e_in: torch.Tensor,
                    _st: nn.Module = stage,
                    _pos: torch.Tensor = next_pos,
                    _docs: torch.Tensor | None = stage_docs,
                    _hb: bool = has_boundary,
                ) -> torch.Tensor:
                    y_out, _ = _st(h_in, e_in, _pos, _docs, None, has_doc_boundary=_hb, need_cache=False)
                    return y_out

                h_mtp = grad_checkpoint(_mtp_fn, h_prev_clean, tok_e_clean, use_reentrant=False)
            else:
                h_mtp, _ = stage(
                    h_prev_clean,
                    tok_e_clean,
                    next_pos,
                    stage_docs,
                    stage_cache=None,
                    has_doc_boundary=has_boundary,
                    need_cache=False,
                )

            flat_tgt = eff_tgt.reshape(-1)
            if next_weights is None:
                has_valid = bool((flat_tgt != -100).any().item())
            else:
                w_eff = next_weights.reshape(-1).float() * (flat_tgt != -100).float()
                has_valid = float(w_eff.sum().item()) > 0.0
            if has_valid:
                h_normed = final_norm_fn(h_mtp)
                ce_k, _, _ = chunked_linear_ce_zloss(
                    h_normed,
                    out_weight,
                    eff_tgt,
                    target_weights=next_weights,
                    ignore_index=-100,
                )
                if stage_loss_scales is not None and stage_idx < len(stage_loss_scales):
                    ce_k = ce_k * float(stage_loss_scales[stage_idx])
                stage_losses.append(ce_k)
            else:
                # Keep every MTPStage attached to the autograd graph with exact 0 loss so FSDP
                # executes identical backward reduce-scatter collectives on all ranks even when
                # one rank has zero locally supervised MTP targets.
                stage_losses.append(h_mtp.float().sum() * 0.0)

            cur_h = h_mtp
            cur_targets = eff_tgt
            cur_pos = next_pos
            cur_docs = stage_docs
            cur_weights = next_weights
            cur_valid_row = valid_pair

        if not stage_losses:
            return None
        return torch.stack(stage_losses).mean()

    @torch.no_grad()
    def draft(
        self,
        last_hidden: torch.Tensor,
        first_token: torch.Tensor,
        tok_emb: nn.Embedding,
        compute_logits_fn: Any,
        *,
        draft_len: int,
        past_pos: int,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Autoregressively draft future tokens while advancing MTP hidden states & KV caches."""
        bsz = last_hidden.shape[0]
        device = last_hidden.device
        n_steps = max(0, int(draft_len))
        if n_steps == 0:
            return torch.empty((bsz, 0), device=device, dtype=torch.long), []

        stage_caches: list[dict[str, Any] | None] = [None] * self.mtp_steps
        cur_h = last_hidden
        cur_tok = first_token
        drafted: list[torch.Tensor] = []
        step_logits: list[torch.Tensor] = []

        for step in range(n_steps):
            stage_idx = min(step, self.mtp_steps - 1)
            stage = self.mtp_stages[stage_idx]
            pos = build_text_pos_coords(
                bsz,
                1,
                offset=int(past_pos) + step,
                pos_ndims=self.pos_ndims,
                device=device,
            )
            tok_e = tok_emb(cur_tok).to(cur_h.dtype)
            cur_h, new_sc = stage(
                cur_h,
                tok_e,
                pos,
                doc_ids=None,
                stage_cache=stage_caches[stage_idx],
                has_doc_boundary=False,
                need_cache=True,
            )
            stage_caches[stage_idx] = new_sc
            logits = compute_logits_fn(cur_h)
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            drafted.append(next_tok)
            step_logits.append(logits)
            cur_tok = next_tok

        return torch.cat(drafted, dim=1), step_logits


def _clone_kv_cache(cache: Any) -> Any:
    """Deep-clone nested KV / DeltaNet cache dicts so speculative decode can roll back bit-exact."""
    if isinstance(cache, torch.Tensor):
        return cache.clone()
    if isinstance(cache, dict):
        return {k: _clone_kv_cache(v) for k, v in cache.items()}
    if isinstance(cache, list):
        return [_clone_kv_cache(v) for v in cache]
    if isinstance(cache, tuple):
        return tuple(_clone_kv_cache(v) for v in cache)
    return cache


class OnlineSlotWriteHead(nn.Module):
    """End-conditioned multi-slot write head for in-place writable-slot Delta updates.

    Uses multiplicative end-of-turn conditioning (preventing slot-softmax shift
    cancellation) and an explicit background slot (m=0) absorbing non-writable
    chatter or hypotheticals. Strictly reads user-turn hidden states only.
    """

    def __init__(self, config: SRGConfig) -> None:
        super().__init__()
        self.d_model = int(config.d_model)
        self.d_routing = int(config.d_routing)
        self.n_slots = int(config.write_slots)
        self.slot_dim = int(config.write_slot_dim)

        self.in_norm = RMSNorm(self.d_model, eps=config.norm_eps)
        self.token_key = nn.Linear(self.d_model, self.slot_dim, bias=False)
        self.end_cond = nn.Linear(self.d_model, self.slot_dim, bias=True)

        self.slot_base = nn.Parameter(torch.randn(self.n_slots + 1, self.slot_dim) * 0.1)
        self.slot_mod = nn.Parameter(torch.randn(self.n_slots + 1, self.slot_dim) * 0.1)

        cond_dim = self.d_model * 2 + 1
        bottleneck = max(64, self.d_model // 4)
        self.slot_trunk = nn.Sequential(
            nn.Linear(cond_dim, bottleneck, bias=True),
            nn.SiLU(),
        )
        self.route_proj = nn.Linear(bottleneck, self.d_routing, bias=False)
        self.value_proj = nn.Linear(bottleneck, self.d_model, bias=False)
        self.transition_proj = nn.Linear(bottleneck, self.d_routing, bias=False)
        self.beta_proj = nn.Linear(bottleneck, 1, bias=True)
        nn.init.constant_(self.beta_proj.bias, -0.5)
        self.context_gate = None
        if config.write_context_gate:
            self.context_gate = nn.Sequential(
                nn.Conv1d(2 * self.d_model, bottleneck, kernel_size=5, padding=2),
                nn.SiLU(),
            )
            self.context_logit = nn.Linear(bottleneck, 1)
            nn.init.zeros_(self.context_logit.weight)
            nn.init.zeros_(self.context_logit.bias)

    def init_span(self, cfg):
        """Learn turn-level span proposals in the pool's own address coordinates."""
        d, w = cfg.d_model, cfg.span_width
        hidden = min(160, d)
        self.span_encoder = nn.Sequential(nn.Conv1d(2*d, hidden, 5, padding=2), nn.SiLU(),
                                          nn.Conv1d(hidden, hidden, 3, padding=1), nn.SiLU())
        self.span_attention = nn.Linear(hidden, w + 2)
        self.span_address = nn.Linear(2 * (d + hidden), cfg.span_dim)
        self.span_target = nn.Linear(d + hidden, d)
        self.span_offset = nn.Parameter(torch.zeros(w, d))
        self.span_gate = nn.Linear(hidden, 1)

    def span_proposal(self, h, tokens, valid, *, return_attention=False, return_content=False):
        # Attention can select discontiguous constituents anywhere in the turn.
        raw = unit(tokens) * math.sqrt(self.d_model)
        seq = torch.cat((raw, self.in_norm(h)), -1).masked_fill(~valid[..., None], 0)
        features = self.span_encoder(seq.transpose(1, 2)).transpose(1, 2)
        masked = ~valid[..., None]
        scores = self.span_attention(features).float().masked_fill(masked, -1e9)
        weights = scores.softmax(1) * valid[..., None]
        pooled = weights.transpose(1, 2).to(raw.dtype) @ torch.cat((raw, features), -1)
        key = unit(self.span_address(pooled[:, :2].flatten(1)))
        content = pooled[:, 2:]
        values = unit(content[..., :self.d_model] + self.span_target(content) + self.span_offset)
        evidence = features.masked_fill(masked, -torch.inf).amax(1)
        evidence = evidence.masked_fill(~valid.any(-1, keepdim=True), 0)
        logits = self.span_gate(evidence)
        if self.context_gate is not None:
            context = self.context_gate(seq.transpose(1, 2))
            summary = context.masked_fill(~valid[:, None], -torch.inf).amax(-1)
            logits = logits + self.context_logit(summary.masked_fill(~valid.any(-1, keepdim=True), 0))
        proposal = key, values, logits.squeeze(-1).float()
        if return_content:
            return *proposal, weights[:, :, 2:], content
        return (*proposal, weights[:, :, 2:]) if return_attention else proposal

    def forward(
        self,
        h_seq: torch.Tensor,
        r_seq: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        tokens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len, _ = h_seq.shape
        h_norm = self.in_norm(h_seq)
        valid = (
            torch.ones((bsz, seq_len), device=h_seq.device, dtype=torch.bool)
            if token_mask is None
            else token_mask.to(device=h_seq.device, dtype=torch.bool)
        )

        lengths = valid.long().sum(dim=1).clamp(min=1) - 1
        end_idx = lengths.view(bsz, 1, 1).expand(bsz, 1, self.d_model)
        h_end = torch.gather(h_norm, dim=1, index=end_idx).squeeze(1)

        a_t = self.token_key(h_norm)
        c_end = torch.tanh(self.end_cond(h_end))
        q_m = self.slot_base.unsqueeze(0) + self.slot_mod.unsqueeze(0) * c_end.unsqueeze(1)

        logits = torch.einsum("bmd,btd->bmt", q_m, a_t) / math.sqrt(float(self.slot_dim))
        attn = F.softmax(logits, dim=1) * valid.unsqueeze(1).to(logits.dtype)

        attn_fg = attn[:, 1:, :]
        mass = attn_fg.sum(dim=-1)
        valid_len = valid.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        mass_ratio = (mass / valid_len).unsqueeze(-1)

        slot_x = torch.einsum("bmt,btd->bmd", attn_fg, h_norm) / (mass.unsqueeze(-1) + 1e-6)
        slot_r_base = torch.einsum("bmt,btd->bmd", attn_fg, r_seq) / (mass.unsqueeze(-1) + 1e-6)

        h_end_exp = h_end.unsqueeze(1).expand(bsz, self.n_slots, self.d_model)
        trunk = self.slot_trunk(torch.cat([slot_x, h_end_exp, mass_ratio.to(slot_x.dtype)], dim=-1))

        slot_routes = F.normalize(slot_r_base + self.route_proj(trunk), p=2.0, dim=-1, eps=1e-6)
        slot_v_targets = self.value_proj(trunk)
        slot_e_targets = self.transition_proj(trunk)
        beta_logits = self.beta_proj(trunk).squeeze(-1)
        if self.context_gate is not None:
            if tokens is None:
                raise ValueError("context gate requires current utterance embeddings")
            # This classifier only observes the user turn, after it has ended.
            inputs = torch.cat((unit(tokens) * math.sqrt(self.d_model), h_norm), dim=-1)
            inputs = inputs.masked_fill(~valid.unsqueeze(-1), 0)
            evidence = self.context_gate(inputs.transpose(1, 2))
            pooled = evidence.masked_fill(~valid.unsqueeze(1), -torch.inf).amax(-1)
            pooled = pooled.masked_fill(~valid.any(-1, keepdim=True), 0)
            beta_logits = beta_logits + self.context_logit(pooled)
        slot_betas = torch.sigmoid(beta_logits) * torch.clamp(mass, max=1.0)

        return {
            "slot_routes": slot_routes,
            "slot_x": slot_x,
            "slot_v_targets": slot_v_targets,
            "slot_e_targets": slot_e_targets,
            "slot_betas": slot_betas,
            "background_mass": attn[:, 0, :].sum(dim=-1) / valid_len.squeeze(-1),
        }


class AlignedRouter(nn.Module):
    """Learn a causal source distribution and a mixture over routing depths."""

    def __init__(self, cfg: SRGConfig):
        super().__init__()
        self.salience = nn.Linear(cfg.d_model, 1, bias=False)
        self.depth = nn.Linear(cfg.d_model, cfg.max_steps)
        self.read = nn.Linear(cfg.d_model, 1)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)
        nn.init.zeros_(self.salience.weight)
        nn.init.zeros_(self.depth.weight)
        nn.init.zeros_(self.depth.bias)

    def forward(self, x, docs, steps, previous):
        tokens = F.normalize(x.float(), dim=-1).to(x.dtype)
        all_tokens, all_docs = tokens, docs
        if previous is not None:
            all_tokens = torch.cat([previous[0], tokens], 1)
            all_docs = torch.cat([previous[1], docs], 1)
        length = all_tokens.shape[1]
        causal = torch.ones(x.size(1), length, dtype=torch.bool, device=x.device).tril(length - x.size(1))
        valid = (docs[:, :, None] == all_docs[:, None, :]) & causal
        scale = math.sqrt(x.size(-1))
        scores = self.salience(all_tokens * scale).transpose(1, 2).float()
        attention = scores.masked_fill(~valid, float("-inf")).softmax(-1)
        source = F.normalize(attention @ all_tokens.float(), dim=-1)
        context = valid.float() @ all_tokens.float() / valid.sum(-1, keepdim=True)
        read = self.read(tokens * scale).float().sigmoid()
        depth = self.depth(context.to(x.dtype) * scale)[..., :steps].float().softmax(-1)
        weights = torch.cat([1 - read, read * depth], -1)
        return source.to(x.dtype), weights, (all_tokens, all_docs)

    @staticmethod
    def transition(state, basis):
        probs = (40 * F.linear(state, basis)).softmax(-1)
        return F.normalize(probs @ basis, dim=-1)


class AdharaSRG(nn.Module):
    """Adhara-SRG (Self-Routing Graph) Foundation Model."""

    def __init__(self, config: SRGConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = int(config.d_model)
        self.d_routing = int(config.d_routing)
        self.vocab_size = int(config.vocab_size)
        self.gradient_checkpointing: bool = False
        self.online_write_trained = False
        self._pending_ckpt_stats: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._pending_ckpt_keys: torch.Tensor | None = None
        self._defer_stats_to_step: bool = False

        self.tok_emb = nn.Embedding(self.vocab_size, self.d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        self.aligned = AlignedRouter(config) if config.aligned_routing else None
        if self.aligned is None:
            self.routing_init = nn.Linear(self.d_model, self.d_routing, bias=False)
            nn.init.normal_(self.routing_init.weight, std=0.04)
        else:
            self.routing_init = nn.Identity()

        self.residual_core = ResidualCore(self.d_model, config.residual_ff_dim, config.n_steps, config.norm_eps)
        self.unit_in_norm = RMSNorm(self.d_model, eps=config.norm_eps)
        if config.residual_shift:
            self.residual_core.shift = nn.Parameter(torch.linspace(-0.5, 0.5, self.d_model))

        self.sequence_ops = SequenceOpPool(config)
        self.unit_pool = PagedUnitPool(config)
        self.write_head = OnlineSlotWriteHead(config)

        self.halt_head = nn.Linear(self.d_model + self.d_routing, 1, bias=True)
        nn.init.normal_(self.halt_head.weight, std=0.01)
        nn.init.constant_(self.halt_head.bias, -2.0)

        self.final_norm = RMSNorm(self.d_model, eps=config.norm_eps)
        if config.tie_embeddings:
            self.lm_head: nn.Linear | None = None
        else:
            self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
            nn.init.normal_(self.lm_head.weight, std=0.02)
        # Construct last so paired runs have identical initial backbone tensors.
        self.contextual = SpanTransition(config) if config.contextual_routing else None
        if config.span_top_k:
            self.write_head.init_span(config)
        self.duplex: DuplexBridge | None = DuplexBridge(config) if config.duplex_enabled else None

        # Optional Huginn/LOOM sandwich stages, input injection, and native EM episodic memory.
        total_fixed = int(config.prelude_steps) + int(config.coda_steps)
        if config.prelude_steps > 0:
            self.prelude_ops: nn.ModuleList | None = nn.ModuleList(
                [
                    FixedStageOp(
                        config,
                        stage_id=i,
                        use_attn=(config.prelude_steps == 1 or i % 2 == 1),
                        total_stages=max(1, total_fixed),
                    )
                    for i in range(config.prelude_steps)
                ]
            )
        else:
            self.prelude_ops = None
        if config.coda_steps > 0:
            self.coda_ops: nn.ModuleList | None = nn.ModuleList(
                [
                    FixedStageOp(
                        config,
                        stage_id=config.prelude_steps + i,
                        use_attn=(config.coda_steps == 1 or i % 2 == 1),
                        total_stages=max(1, total_fixed),
                    )
                    for i in range(config.coda_steps)
                ]
            )
        else:
            self.coda_ops = None
        if config.input_injection:
            self.input_inj_proj: nn.Linear | None = nn.Linear(self.d_model, self.d_model, bias=False)
            nn.init.normal_(self.input_inj_proj.weight, std=0.02)
            # Zero-initialized gate preserves exact step-0 identity at initialization.
            self.input_inj_gate: nn.Parameter | None = nn.Parameter(torch.zeros(self.d_model))
        else:
            self.input_inj_proj = None
            self.input_inj_gate = None
        if config.step_conditioning:
            # Zero-initialized per-step phase embeddings let shared core ops specialize across depth.
            self.step_embed: nn.Parameter | None = nn.Parameter(torch.zeros(config.max_steps, self.d_model))
            self.step_route_embed: nn.Parameter | None = nn.Parameter(torch.zeros(config.max_steps, self.d_routing))
        else:
            self.step_embed = None
            self.step_route_embed = None
        self.episodic_memory: SRGEpisodicMemoryBank | None = (
            SRGEpisodicMemoryBank(config) if config.episodic_memory_enabled else None
        )
        self.step_attn_res: StepAttnRes | None = (
            StepAttnRes(config.max_steps, self.d_model, config.norm_eps) if config.attn_res_enabled else None
        )
        self.mtp_head: MultiTokenPredictor | None = (
            MultiTokenPredictor(config) if config.mtp_steps > 0 else None
        )

    def enable_episodic_memory(
        self,
        *,
        slots: int | None = None,
        writable_slots: int | None = None,
        key_dim: int | None = None,
        max_span_tokens: int | None = None,
    ) -> SRGEpisodicMemoryBank:
        """Attach or upgrade native dual-track SRGEpisodicMemoryBank on an existing checkpoint."""
        self.config.episodic_memory_enabled = True
        if slots is not None:
            self.config.episodic_slots = int(slots)
        if writable_slots is not None:
            self.config.episodic_writable_slots = int(writable_slots)
        if key_dim is not None:
            self.config.episodic_key_dim = int(key_dim)
        if max_span_tokens is not None:
            self.config.episodic_max_span_tokens = int(max_span_tokens)
        self.config.__post_init__()
        dev = self.tok_emb.weight.device
        dtype = self.tok_emb.weight.dtype
        needs_new = (
            self.episodic_memory is None
            or self.episodic_memory.n_slots != self.config.episodic_slots
            or self.episodic_memory.n_writable != self.config.episodic_writable_slots
            or self.episodic_memory.key_dim != self.config.episodic_key_dim
        )
        if needs_new:
            self.episodic_memory = SRGEpisodicMemoryBank(self.config).to(device=dev, dtype=dtype)
        return self.episodic_memory

    def enable_duplex(
        self,
        *,
        tick_ms: int | None = None,
        audio_codebooks: int | None = None,
        audio_vocab_size: int | None = None,
        raw_audio_frame_samples: int | None = None,
        raw_audio_hop_samples: int | None = None,
        world_state_dim: int | None = None,
    ) -> DuplexBridge:
        """Attach or upgrade the dual-stream full-duplex bridge on an existing AdharaSRG checkpoint."""
        self.config.duplex_enabled = True
        if tick_ms is not None:
            self.config.duplex_tick_ms = int(tick_ms)
        if audio_codebooks is not None:
            self.config.duplex_audio_codebooks = int(audio_codebooks)
        if audio_vocab_size is not None:
            self.config.duplex_audio_vocab_size = int(audio_vocab_size)
        if raw_audio_frame_samples is not None:
            self.config.duplex_raw_audio_frame_samples = int(raw_audio_frame_samples)
        if raw_audio_hop_samples is not None:
            self.config.duplex_raw_audio_hop_samples = int(raw_audio_hop_samples)
        if world_state_dim is not None:
            self.config.duplex_world_state_dim = int(world_state_dim)
        self.config.__post_init__()
        dev = self.tok_emb.weight.device
        dtype = self.tok_emb.weight.dtype
        needs_new = (
            self.duplex is None
            or (
                self.config.duplex_audio_codebooks > 0
                and (
                    self.duplex.audio_bridge is None
                    or self.duplex.audio_bridge.num_codebooks != self.config.duplex_audio_codebooks
                    or self.duplex.audio_bridge.audio_vocab_size != self.config.duplex_audio_vocab_size
                )
            )
            or (
                self.config.duplex_raw_audio_frame_samples > 0
                and (
                    self.duplex.raw_audio_bridge is None
                    or self.duplex.raw_audio_bridge.frame_samples != self.config.duplex_raw_audio_frame_samples
                )
            )
            or (
                self.config.duplex_world_state_dim > 0
                and (
                    self.duplex.world_state_bridge is None
                    or self.duplex.world_state_bridge.state_dim != self.config.duplex_world_state_dim
                )
            )
        )
        if needs_new:
            prev_sd = self.duplex.state_dict() if self.duplex is not None else None
            new_bridge = DuplexBridge(self.config).to(device=dev, dtype=dtype)
            if prev_sd is not None:
                cur_sd = new_bridge.state_dict()
                compatible = {k: v for k, v in prev_sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
                new_bridge.load_state_dict(compatible, strict=False)
            self.duplex = new_bridge
        return self.duplex

    def _output_weight(self) -> torch.Tensor:
        return self.tok_emb.weight if self.lm_head is None else self.lm_head.weight

    def _compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        h = self.final_norm(hidden)
        return F.linear(h, self._output_weight().to(h.dtype))

    def _merge_span_logits(self, logits: torch.Tensor, read: torch.Tensor) -> torch.Tensor:
        if self.config.competitive_read:
            # A coherent, confident forecast has near-unit amplitude. Conflicting
            # forecasts cancel before measuring energy. A zero read is neutral.
            energy = (read.float() / 18.0).square().sum(-1, keepdim=True)
            logits = logits * (1 - energy.clamp(max=1)).to(logits.dtype)
        return logits + F.linear(read, unit(self.tok_emb.weight)).to(logits.dtype)

    @staticmethod
    def infer_doc_ids(input_ids: torch.Tensor, prev_last_doc: torch.Tensor | None = None) -> torch.Tensor:
        """Compute monotonically increasing per-document IDs whenever <BOS> appears."""
        doc_ids = torch.cumsum((input_ids == BOS_ID).long(), dim=1)
        if prev_last_doc is not None:
            doc_ids = doc_ids + prev_last_doc.to(input_ids.device).unsqueeze(1)
        return doc_ids

    def _run_step(
        self,
        x: torch.Tensor,
        routing_state: torch.Tensor,
        op_damping: torch.Tensor,
        unit_damping: torch.Tensor,
        pos_coords: torch.Tensor,
        doc_ids: torch.Tensor | None,
        step_cache: dict[str, Any] | None,
        *,
        n_steps_active: int,
        ablate_transitions: bool,
        update_stats: bool,
        slot_overrides: dict[int, dict[str, torch.Tensor]] | None,
        fixed_op_ids: torch.Tensor | None = None,
        fixed_unit_ids: torch.Tensor | None = None,
        fixed_unit_valid: torch.Tensor | None = None,
        fixed_members: torch.Tensor | None = None,
        has_doc_boundary: bool | None = None,
        need_cache: bool = True,
        key_cache: list[torch.Tensor] | None = None,
        valid_trace: list[torch.Tensor] | None = None,
        usage_trace: list[torch.Tensor] | None = None,
        x_anchor: torch.Tensor | None = None,
        step_idx: int = 0,
        pos_offset: int = 0,
        active_token_mask: torch.Tensor | None = None,
        precomputed_keys: torch.Tensor | None = None,
        precomputed_keys_lowp: torch.Tensor | None = None,
        packed_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any],
               torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        scale = 1.0 / math.sqrt(max(1.0, float(n_steps_active)))

        if self.input_inj_proj is not None and self.input_inj_gate is not None and x_anchor is not None and step_idx > 0:
            inj_w = (torch.tanh(self.input_inj_gate) * float(self.config.input_injection_scale)).to(x.dtype)
            x = x + inj_w * self.input_inj_proj(x_anchor)

        x_cond = x
        if self.step_embed is not None:
            s_i = min(max(0, int(step_idx)), self.step_embed.shape[0] - 1)
            x_cond = x + self.step_embed[s_i].to(x.dtype)
        if self.step_route_embed is not None and self.aligned is None:
            s_i = min(max(0, int(step_idx)), self.step_route_embed.shape[0] - 1)
            routing_state = F.normalize(
                routing_state.float() + self.step_route_embed[s_i].float(), p=2.0, dim=-1, eps=1e-6
            ).to(routing_state.dtype)

        fix_seq_full = bool(getattr(self, "_fixed_seq_routing", False))
        fix_seq_ids = bool(fix_seq_full or getattr(self, "_fixed_seq_ids_only", False))
        unif_seq_g = bool(fix_seq_full or getattr(self, "_uniform_seq_gates", False))
        quota_seq = bool(getattr(self, "_quota_matched_seq_routing", False))
        seq_pair = (
            self._build_fixed_seq_routing(x_cond.shape[0], x_cond.shape[1], step_idx, x_cond.device, pos_offset=pos_offset)
            if (fix_seq_ids or unif_seq_g)
            else (None, None)
        )
        dx_seq, dr_seq, next_op_damp, new_step_cache, op_ids = self.sequence_ops.forward_step(
            x_cond,
            routing_state,
            op_damping,
            pos_coords=pos_coords,
            doc_ids=doc_ids,
            step_cache=step_cache,
            ablate_transitions=ablate_transitions,
            update_balance=update_stats,
            fixed_top_idx=(seq_pair[0] if (fix_seq_ids and fixed_op_ids is None) else fixed_op_ids),
            fixed_gates=(seq_pair[1] if unif_seq_g else None),
            exact_1a_1d=quota_seq,
            has_doc_boundary=has_doc_boundary,
            need_cache=need_cache,
        )

        # Direct and recurrent reads must use the same features and keys.
        source = routing_state if self.aligned is not None else x_cond + dx_seq * scale
        if self.contextual is not None:
            routing_state = self.contextual.fuse(routing_state, source, dr_seq)
        x_for_pool = self.unit_in_norm(source)
        execution = []
        fix_unit_full = bool(getattr(self, "_fixed_unit_routing", False))
        fix_unit_ids = bool(fix_unit_full or getattr(self, "_fixed_unit_ids_only", False))
        unif_unit_g = bool(fix_unit_full or getattr(self, "_uniform_unit_gates", False))
        quota_unit = bool(getattr(self, "_quota_matched_unit_routing", False))
        fixed_u_pair = (
            self._build_fixed_unit_routing(x_for_pool.shape[0], x_for_pool.shape[1], step_idx, x_for_pool.device, pos_offset=pos_offset)
            if (fix_unit_ids or unif_unit_g)
            else (None, None)
        )
        sel_valid_out: list[torch.Tensor] = []
        dx_pool, dr_pool, next_unit_damp, unit_ids, unit_gates = self.unit_pool.forward_step(
            x_for_pool,
            routing_state,
            unit_damping,
            ablate_transitions=ablate_transitions,
            update_stats=update_stats,
            slot_overrides=slot_overrides,
            fixed_top_idx=(fixed_u_pair[0] if (fix_unit_ids and fixed_unit_ids is None) else fixed_unit_ids),
            fixed_gates=(fixed_u_pair[1] if unif_unit_g else None),
            fixed_valid_mask=fixed_unit_valid,
            exact_quota_split=quota_unit,
            fixed_members=fixed_members, member_trace=execution,
            key_cache=key_cache,
            valid_mask_out=sel_valid_out,
            active_token_mask=active_token_mask,
            precomputed_keys=precomputed_keys,
            precomputed_keys_lowp=precomputed_keys_lowp,
            packed_weights=packed_weights,
        )
        # P1-R7-02: Strictly separate raw selection_valid_mask (for exact gradient-checkpointing
        # recompute parity) from effective_usage_mask (valid_sel & gate > 0, for stats & trace).
        sel_valid = sel_valid_out[0] if sel_valid_out else torch.ones_like(unit_ids, dtype=torch.bool)
        eff_usage = sel_valid & (unit_gates.detach() > 0.0)
        if active_token_mask is not None:
            eff_usage = eff_usage & active_token_mask.to(device=eff_usage.device, dtype=torch.bool).unsqueeze(-1)
        if valid_trace is not None:
            valid_trace.append(sel_valid)
        if usage_trace is not None:
            usage_trace.append(eff_usage)

        # Scale steady residual core consistently with active routing depth for clean step extrapolation
        depth_ratio = math.sqrt(float(self.config.n_steps) / max(1.0, float(n_steps_active)))
        residual_input = source if self.config.sequential_residual and self.aligned is None else x_cond
        if self.config.residual_shift:
            # A single causal tap mixes adjacent features in the shared FFN.
            # Only one position survives a cached decode, reset on document change.
            previous = step_cache.get("shift") if step_cache else None
            if previous is None:
                previous = torch.zeros_like(residual_input[:, :1])
            shifted = torch.cat((previous, residual_input[:, :-1]), 1)
            if doc_ids is not None:
                last_doc = step_cache.get("shift_doc") if step_cache else None
                if last_doc is None:
                    last_doc = doc_ids[:, :1]
                prior = torch.cat((last_doc, doc_ids[:, :-1]), 1)
                shifted = shifted * (doc_ids == prior)[..., None]
                new_step_cache["shift_doc"] = doc_ids[:, -1:].clone()
            new_step_cache["shift"] = residual_input[:, -1:].detach().clone()
            residual_input = residual_input + self.residual_core.shift.tanh() * shifted
        dx_res = self.residual_core(residual_input) * depth_ratio
        x_next = x + scale * (dx_seq + dx_pool) + dx_res

        alpha_r = float(self.config.routing_momentum)
        r_raw = alpha_r * routing_state.float() + dr_seq.float() + dr_pool.float()
        r_next = dr_pool if self.aligned is not None else F.normalize(r_raw, dim=-1, eps=1e-6).to(x.dtype)
        return x_next, r_next, next_op_damp, next_unit_damp, new_step_cache, op_ids, unit_ids, routing_state, *execution[0]

    @torch.no_grad()
    def _discard_pending_ckpt_stats(self) -> None:
        self._pending_ckpt_stats.clear()
        self._pending_ckpt_keys = None

    @torch.no_grad()
    def _extract_pending_raw_stats(self) -> dict[str, Any] | None:
        """Aggregate raw routing counts and Oja sums from pending step records without mutating buffers."""
        if not self._pending_ckpt_stats:
            self._pending_ckpt_keys = None
            return None
        all_keys = self._pending_ckpt_keys
        if all_keys is None:
            all_keys = torch.cat(
                [F.normalize(p.k_in.float(), p=2.0, dim=-1, eps=1e-6) for p in self.unit_pool.pages], dim=0
            )
        device = all_keys.device
        n_ops = self.sequence_ops.n_total
        total_slots = all_keys.shape[0]
        d_routing = self.unit_pool.d_routing

        op_counts = torch.zeros(n_ops, device=device, dtype=torch.float32)
        op_tokens = torch.zeros(1, device=device, dtype=torch.float32)
        unit_counts = torch.zeros(total_slots, device=device, dtype=torch.float32)
        unit_tokens = torch.zeros(1, device=device, dtype=torch.float32)
        var_sum = torch.zeros(total_slots, device=device, dtype=torch.float32)
        oja_step = torch.zeros((total_slots, d_routing), device=device, dtype=torch.float32)
        k_eff_last = self.unit_pool.top_k

        for rec in self._pending_ckpt_stats:
            if len(rec) == 4:
                r_det, op_ids, unit_ids, u_valid = rec
            else:
                r_det, op_ids, unit_ids = rec
                u_valid = None
            indices = op_ids.reshape(-1)
            op_counts.scatter_add_(0, indices, torch.ones_like(indices, dtype=torch.float32))
            op_tokens.add_(float(max(1, op_ids.shape[0] * op_ids.shape[1])))

            u_raw = self.unit_pool._collect_step_raw_stats(r_det, unit_ids, all_keys, valid_mask=u_valid)
            unit_counts.add_(u_raw["counts"])
            unit_tokens.add_(u_raw["n_tok"])
            var_sum.add_(u_raw["var_sum"])
            oja_step.add_(u_raw["oja_step"])
            k_eff_last = int(u_raw["k_eff"])

        self._pending_ckpt_stats.clear()
        self._pending_ckpt_keys = None
        return {
            "op_counts": op_counts,
            "op_tokens": op_tokens,
            "unit_counts": unit_counts,
            "unit_tokens": unit_tokens,
            "var_sum": var_sum,
            "oja_step": oja_step,
            "all_keys": all_keys,
            "k_eff": k_eff_last,
        }

    _ROUTING_OVERRIDE_ATTRS: tuple[str, ...] = (
        "_fixed_seq_routing",
        "_fixed_unit_routing",
        "_fixed_seq_ids_only",
        "_fixed_unit_ids_only",
        "_uniform_seq_gates",
        "_uniform_unit_gates",
        "_quota_matched_seq_routing",
        "_quota_matched_unit_routing",
    )

    def export_routing_overrides(self) -> dict[str, bool]:
        """Snapshot all runtime routing-override switches for exact checkpoint & FSDP persistence (P1-R3-05)."""
        return {attr: bool(getattr(self, attr, False)) for attr in self._ROUTING_OVERRIDE_ATTRS}

    def load_routing_overrides(self, overrides: dict[str, Any] | None) -> None:
        """Restore saved routing-override switches cleanly across cold reload or FSDP unwrap."""
        if not overrides:
            return
        for attr in self._ROUTING_OVERRIDE_ATTRS:
            if attr in overrides:
                setattr(self, attr, bool(overrides[attr]))

    @staticmethod
    def _det_hash31(pos: torch.Tensor, step_idx: int, salt: int) -> torch.Tensor:
        """Overflow-free 31-bit deterministic causal integer mixer over (pos, step_idx, salt)."""
        m = 0x7FFFFFFF
        p = pos.to(torch.int64) & m
        s = int(step_idx) & m
        k = int(salt) & m
        h = (((p * 73856093) ^ (s * 19349663) ^ (k * 83492791)) + ((p + 1) * (s + 3) * 26544357)) & m
        h = (((h ^ (h >> 16)) * 45989) ^ ((h ^ (h >> 11)) * 65537)) & m
        h = ((h ^ (h >> 15)) * 73856093) & m
        return (h ^ (h >> 13)) & m

    @classmethod
    def _hash_uniform_k_subset(
        cls,
        pool_ids: torch.Tensor,
        pos: torch.Tensor,
        step_idx: int,
        k_pick: int,
        salt_base: int,
    ) -> torch.Tensor:
        """Deterministic causal hash-based without-replacement k-subset sampler via rank-shift decoding."""
        n_p = int(pool_ids.numel())
        seq_len = int(pos.numel())
        k_eff = min(int(k_pick), n_p)
        if k_eff <= 0:
            return torch.empty((seq_len, 0), device=pool_ids.device, dtype=torch.long)
        chosen_sorted: torch.Tensor | None = None
        picked_cols: list[torch.Tensor] = []
        for j in range(k_eff):
            r = cls._det_hash31(pos, step_idx, salt_base + j * 1009) % (n_p - j)
            val = r
            if chosen_sorted is not None:
                for col_i in range(j):
                    val = val + (val >= chosen_sorted[:, col_i]).to(torch.int64)
                chosen_sorted = torch.sort(torch.cat([chosen_sorted, val.unsqueeze(-1)], dim=-1), dim=-1).values
            else:
                chosen_sorted = val.unsqueeze(-1)
            picked_cols.append(pool_ids[val].unsqueeze(-1))
        return torch.cat(picked_cols, dim=-1)

    @torch.no_grad()
    def _build_fixed_seq_routing(
        self, bsz: int, seq_len: int, step_idx: int, device: torch.device, *, pos_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic causal input-independent deconfounded 1A+1D seq-op IDs + uniform gates (zero A/D lock, KV-cache exact)."""
        n_a = int(self.sequence_ops.n_attn)
        n_d = int(self.sequence_ops.n_delta)
        n_tot = int(self.sequence_ops.n_total)
        k_s = min(int(self.sequence_ops.top_k), max(1, n_tot))
        pos = torch.arange(int(pos_offset), int(pos_offset) + seq_len, device=device, dtype=torch.long)
        if n_a > 0 and n_d > 0 and k_s >= 2:
            # Independent salts for Attention vs Delta guarantee all n_a * n_d pairings (including A0+D1 & A1+D0)
            # are visited uniformly with zero A==D parity lock (P1-R3-05).
            n_pick_a = min(n_a, k_s // 2)
            n_pick_d = min(n_d, k_s - n_pick_a)
            while n_pick_a + n_pick_d < k_s:
                if n_pick_a < n_a:
                    n_pick_a += 1
                elif n_pick_d < n_d:
                    n_pick_d += 1
                else:
                    break
            a_pool = torch.arange(0, n_a, device=device, dtype=torch.long)
            d_pool = torch.arange(n_a, n_a + n_d, device=device, dtype=torch.long)
            a_sel = self._hash_uniform_k_subset(a_pool, pos, step_idx, n_pick_a, salt_base=101)
            d_sel = self._hash_uniform_k_subset(d_pool, pos, step_idx, n_pick_d, salt_base=20021)
            idx = torch.cat([a_sel, d_sel], dim=-1).unsqueeze(0).expand(bsz, -1, -1).contiguous()
        else:
            all_pool = torch.arange(0, max(1, n_tot), device=device, dtype=torch.long)
            idx = self._hash_uniform_k_subset(all_pool, pos, step_idx, k_s, salt_base=303).unsqueeze(0).expand(bsz, -1, -1).contiguous()
        gates = torch.full((bsz, seq_len, idx.shape[-1]), 1.0 / float(idx.shape[-1]), device=device, dtype=torch.float32)
        return idx, gates

    @torch.no_grad()
    def _build_fixed_unit_routing(
        self, bsz: int, seq_len: int, step_idx: int, device: torch.device, *, pos_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic causal input-independent hash-sampled unit IDs + uniform gates sharing solve_dual_pool_quota."""
        active = torch.cat([p.active_mask for p in self.unit_pool.pages], dim=0)
        writable = torch.cat([p.writable_mask for p in self.unit_pool.pages], dim=0)
        locked_ids = torch.nonzero(active & (~writable), as_tuple=False).squeeze(-1)
        writable_ids = torch.nonzero(active & writable, as_tuple=False).squeeze(-1)
        k_l, k_w = self.unit_pool.solve_dual_pool_quota(
            int(locked_ids.numel()), int(writable_ids.numel()), self.unit_pool.top_k, self.unit_pool.top_k_writable
        )
        pos = torch.arange(int(pos_offset), int(pos_offset) + seq_len, device=device, dtype=torch.long)
        parts: list[torch.Tensor] = []
        if k_l > 0:
            parts.append(self._hash_uniform_k_subset(locked_ids, pos, step_idx, k_l, salt_base=50051))
        if k_w > 0:
            parts.append(self._hash_uniform_k_subset(writable_ids, pos, step_idx, k_w, salt_base=90073))
        idx = torch.cat(parts, dim=-1).unsqueeze(0).expand(bsz, -1, -1).contiguous()
        gates = torch.full((bsz, seq_len, idx.shape[-1]), 1.0 / float(idx.shape[-1]), device=device, dtype=torch.float32)
        return idx, gates

    def _uses_exact_unit_quota_split(self) -> bool:
        """Whether active routing mode enforces an exact dual-pool quota split (P1-R6-02)."""
        return bool(
            getattr(self, "_quota_matched_unit_routing", False)
            or getattr(self, "_fixed_unit_routing", False)
            or getattr(self, "_fixed_unit_ids_only", False)
        )

    @torch.no_grad()
    def _flush_pending_ckpt_stats(self) -> None:
        raw = self._extract_pending_raw_stats()
        if raw is None:
            return
        op_rate = raw["op_counts"] / max(1.0, float(raw["op_tokens"].item()))
        self.sequence_ops.apply_balance_update(op_rate)
        self.unit_pool.apply_raw_stats(
            raw["unit_counts"],
            float(raw["unit_tokens"].item()),
            raw["var_sum"],
            raw["oja_step"],
            raw["all_keys"],
            int(raw["k_eff"]),
            exact_quota_split=self._uses_exact_unit_quota_split(),
        )

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        inputs_embeds: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        pos_coords: torch.Tensor | None = None,
        steps_override: int | None = None,
        kv_cache: dict[str, Any] | None = None,
        use_cache: bool = False,
        adaptive_halt: bool = False,
        ablate_transitions: bool = False,
        ablate_feedback: bool = False,
        record_trace: bool = False,
        update_stats: bool | None = None,
        slot_overrides: dict[int, dict[str, torch.Tensor]] | None = None,
        return_hidden: bool = False,
        return_logits: bool = True,
        target_weights: torch.Tensor | None = None,
        halt_loss_weight: float = 0.0,
        loss_scale: float = 1.0,
        aux_loss_scale: float | None = None,
        mtp_stage_scales: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Forward pass through the layerless Self-Routing Graph."""
        if (
            self.training
            and self._pending_ckpt_stats
            and not self._defer_stats_to_step
            and not torch.is_inference_mode_enabled()
        ):
            self._flush_pending_ckpt_stats()

        if inputs_embeds is not None:
            bsz, seq_len = inputs_embeds.shape[:2]
            device = inputs_embeds.device
            x = inputs_embeds
        elif input_ids is not None:
            bsz, seq_len = input_ids.shape
            device = input_ids.device
            x = self.tok_emb(input_ids)
        else:
            raise ValueError("forward requires either input_ids or inputs_embeds")

        past_len = int(kv_cache.get("past_len", 0)) if kv_cache is not None else 0
        if pos_coords is None:
            pos_coords = build_text_pos_coords(
                bsz,
                seq_len,
                offset=past_len,
                pos_ndims=self.config.pos_ndims,
                device=device,
            )

        if doc_ids is None:
            if input_ids is not None:
                prev_last_doc = kv_cache.get("last_doc_id") if kv_cache is not None else None
                doc_ids = self.infer_doc_ids(input_ids, prev_last_doc=prev_last_doc)
            else:
                prev_last_doc = kv_cache.get("last_doc_id") if kv_cache is not None else None
                base_doc = (
                    prev_last_doc.to(device).unsqueeze(1)
                    if prev_last_doc is not None
                    else torch.zeros((bsz, 1), device=device, dtype=torch.long)
                )
                doc_ids = base_doc.expand(bsz, seq_len).clone()
        has_doc_boundary: bool | None = (
            bool(seq_len > 1 and (doc_ids[:, 1:] != doc_ids[:, :-1]).any())
            if (doc_ids is not None and kv_cache is None)
            else None
        )

        tokens = x

        use_ckpt = (
            self.gradient_checkpointing
            and self.training
            and not use_cache
            and kv_cache is None
            and not record_trace
            and slot_overrides is None
        )
        if use_ckpt and device.type == "cuda":
            probe_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
            ensure_sdpa_backend(device, probe_dtype)

        # Optional Huginn/LOOM prelude sandwich before the recurrent SRG loop.
        next_prelude_cache: list[dict[str, Any]] = []
        if self.prelude_ops is not None:
            prev_prelude = kv_cache.get("prelude", [None] * len(self.prelude_ops)) if kv_cache is not None else [None] * len(self.prelude_ops)
            for idx_p, stage_op in enumerate(self.prelude_ops):
                p_cache = prev_prelude[idx_p] if idx_p < len(prev_prelude) else None
                if use_ckpt:
                    def _pre_fn(x_in: torch.Tensor, _op: nn.Module = stage_op) -> torch.Tensor:
                        y_out, _ = _op(x_in, pos_coords, doc_ids, None, has_doc_boundary=has_doc_boundary, need_cache=False)
                        return y_out
                    x = grad_checkpoint(_pre_fn, x, use_reentrant=False)
                else:
                    x, new_pc = stage_op(
                        x,
                        pos_coords,
                        doc_ids,
                        p_cache,
                        has_doc_boundary=has_doc_boundary,
                        need_cache=use_cache,
                    )
                    if use_cache:
                        next_prelude_cache.append(new_pc)

        x_anchor: torch.Tensor | None = x if self.input_inj_proj is not None else None
        packed_step_cache = (
            self.unit_pool.prepare_packed_step_cache(x, ablate_transitions=ablate_transitions)
            if slot_overrides is None
            else None
        )
        pre_keys: torch.Tensor | None = packed_step_cache[0] if packed_step_cache is not None else None
        packed_w: tuple[torch.Tensor, torch.Tensor] | None = (
            (packed_step_cache[1], packed_step_cache[2])
            if (packed_step_cache is not None and packed_step_cache[1] is not None and packed_step_cache[2] is not None)
            else None
        )
        pre_keys_lowp: torch.Tensor | None = packed_step_cache[3] if packed_step_cache is not None else None

        op_damping = torch.zeros((bsz, seq_len, self.sequence_ops.n_total), device=device, dtype=torch.float32)
        unit_damping = torch.zeros((bsz, seq_len, self.unit_pool.total_slots), device=device, dtype=torch.float32)

        n_steps = int(steps_override) if steps_override is not None else int(self.config.n_steps)
        n_steps = max(1, min(n_steps, int(self.config.max_steps)))
        do_stats = (
            False
            if torch.is_inference_mode_enabled()
            else (self.training if update_stats is None else bool(update_stats))
        )

        route_cache = None
        readout = x.new_zeros(())
        if self.aligned is None:
            routing_state = F.normalize(self.routing_init(x).float(), dim=-1, eps=1e-6).to(x.dtype)
        else:
            routing_state, weights, route_cache = self.aligned(
                x, doc_ids, n_steps, kv_cache.get("route") if kv_cache else None,
            )
            basis = F.normalize(self.tok_emb.weight.float(), dim=-1)

        emissions = []

        def advance(delta, accum, step, active_mask: torch.Tensor | None = None):
            if self.aligned is None:
                return delta, accum
            emission = F.normalize(delta.float(), dim=-1, eps=1e-6)
            if return_hidden and not use_ckpt:
                emissions.append(emission)
            # Component 0 abstains, leaving the ordinary residual logits alone.
            # P1-R3-10: Freeze readout accumulation and transition strictly on active_mask so already-halted
            # tokens are 100% invariant to when other tokens in the sequence/batch halt!
            cand_accum = accum + weights[..., step + 1:step + 2] * emission
            if active_mask is not None:
                m3 = active_mask.unsqueeze(-1)
                accum = torch.where(m3, cand_accum, accum)
            else:
                accum = cand_accum
            if step + 1 == n_steps:
                next_r = emission.to(delta.dtype)
            else:
                # Isolate propagation from direct readout in the causal audit.
                feedback = torch.zeros_like(emission) if ablate_feedback else emission
                next_r = self.aligned.transition(feedback, basis).to(delta.dtype)
            if active_mask is not None:
                next_r = torch.where(active_mask.unsqueeze(-1), next_r, delta)
            return next_r, accum

        prev_steps_cache: list[dict[str, Any] | None] = (
            kv_cache.get("steps", [None] * n_steps) if kv_cache is not None else [None] * n_steps
        )
        if len(prev_steps_cache) < n_steps:
            prev_steps_cache = list(prev_steps_cache) + [None] * (n_steps - len(prev_steps_cache))
        next_steps_cache: list[dict[str, Any]] = []

        trace_ops: list[torch.Tensor] = []
        trace_units: list[torch.Tensor] = []
        trace_unit_usage: list[torch.Tensor] = []
        trace_members, trace_probes = [], []
        trace_routes: list[torch.Tensor] = []
        steps_executed = 0

        train_halt = bool(self.training and targets is not None and halt_loss_weight > 0.0 and n_steps >= 3)
        min_halt_step = max(2, n_steps // 2)
        halt_states: list[tuple[torch.Tensor, torch.Tensor]] = []
        mor_active: torch.Tensor | None = None
        mor_steps: torch.Tensor | None = None

        ctx = self.contextual
        use_mor = bool(
            adaptive_halt
            and not self.training
            and ctx is None
            and ((not use_cache) or (self.config.mor_token_exit and bsz == 1))
        )
        if use_mor:
            mor_active = torch.ones((bsz, seq_len), device=device, dtype=torch.bool)
            mor_steps = torch.zeros((bsz, seq_len), device=device, dtype=torch.float32)

        use_attn_res = self.step_attn_res is not None
        ar_block_size = max(1, int(self.config.attn_res_block_size))
        ar_hist: torch.Tensor = x.unsqueeze(0) if use_attn_res else x.new_zeros(())
        ar_partial: torch.Tensor = torch.zeros_like(x) if use_attn_res else x.new_zeros(())
        ar_in_block: int = 0
        mor_halted_x: torch.Tensor | None = torch.zeros_like(x) if (use_mor and use_attn_res) else None
        mor_ever_halted: torch.Tensor | None = (
            torch.zeros((bsz, seq_len), device=device, dtype=torch.bool) if (use_mor and use_attn_res) else None
        )

        spans, energies, addresses, histories = [], [], [], []
        span_trace = [] if record_trace and self.config.span_top_k else None
        prev_ctx = kv_cache.get("route") if kv_cache and ctx is not None else None
        feedback = None
        if use_ckpt and ctx is None:
            seg = max(1, int(self.config.checkpoint_steps_per_segment))
            for start_s in range(0, n_steps, seg):
                end_s = min(n_steps, start_s + seg)
                # Bind flag & exact discrete route cache per segment so backward replay
                # never trips CheckpointError under non-deterministic GPU/HIP atomic index_add_.
                seen = [False]
                saved_routes = []
                seg_in_block = ar_in_block

                def _seg_fn(
                    x_in: torch.Tensor,
                    r_in: torch.Tensor,
                    od_in: torch.Tensor,
                    ud_in: torch.Tensor,
                    accum: torch.Tensor,
                    anc_in: torch.Tensor,
                    pk_in: torch.Tensor,
                    pkl_in: torch.Tensor,
                    ug_in: torch.Tensor,
                    ve_in: torch.Tensor,
                    hb_in: torch.Tensor,
                    part_in: torch.Tensor,
                    _start: int = start_s,
                    _end: int = end_s,
                    _seen: list[bool] = seen,
                    _routes=saved_routes,
                    _has_keys: bool = (pre_keys is not None),
                    _has_packed: bool = (packed_w is not None),
                    _init_ib: int = seg_in_block,
                ) -> tuple[torch.Tensor, ...]:
                    xc, rc, od, ud = x_in, r_in, od_in, ud_in
                    hb, part, cur_ib = hb_in, part_in, _init_ib
                    is_initial_pass = not _seen[0]
                    _seen[0] = True
                    seg_pk = pk_in if _has_keys else None
                    seg_pkl = pkl_in if _has_keys else None
                    seg_pw = (ug_in, ve_in) if _has_packed else None
                    for offset, step in enumerate(range(_start, _end)):
                        f_op, f_unit, f_member, f_valid = (None, None, None, None) if is_initial_pass else _routes[offset]
                        step_keys: list[torch.Tensor] | None = (
                            [] if (is_initial_pass and do_stats and self._pending_ckpt_keys is None) else None
                        )
                        v_tr: list[torch.Tensor] = []
                        u_tr: list[torch.Tensor] = []
                        if self.step_attn_res is not None:
                            xc = self.step_attn_res.aggregate_step(hb, part, cur_ib, step)
                        xc_next, rc_next, od, ud, _, op_ids, unit_ids, dispatch, members, _ = self._run_step(
                            xc,
                            rc,
                            od,
                            ud,
                            pos_coords,
                            doc_ids,
                            None,
                            n_steps_active=n_steps,
                            ablate_transitions=ablate_transitions,
                            update_stats=False,
                            slot_overrides=None,
                            fixed_op_ids=f_op,
                            fixed_unit_ids=f_unit,
                            fixed_unit_valid=f_valid,
                            fixed_members=f_member,
                            has_doc_boundary=has_doc_boundary,
                            need_cache=False,
                            key_cache=step_keys,
                            valid_trace=v_tr,
                            usage_trace=u_tr,
                            x_anchor=(anc_in if self.input_inj_proj is not None else None),
                            step_idx=step,
                            pos_offset=past_len,
                            precomputed_keys=seg_pk,
                            precomputed_keys_lowp=seg_pkl,
                            packed_weights=seg_pw,
                        )
                        if self.step_attn_res is not None:
                            delta_x = xc_next - xc
                            part = delta_x if cur_ib == 0 else (part + delta_x)
                            cur_ib += 1
                            if cur_ib >= ar_block_size:
                                hb = torch.cat([hb, part.unsqueeze(0)], dim=0)
                                part = torch.zeros_like(part)
                                cur_ib = 0
                        xc = xc_next
                        if step_keys:
                            self._pending_ckpt_keys = step_keys[0]
                        if is_initial_pass:
                            sel_val = v_tr[0] if v_tr else torch.ones_like(unit_ids, dtype=torch.bool)
                            eff_val = u_tr[0] if u_tr else sel_val
                            _routes.append((op_ids.detach(), unit_ids.detach(), members.detach(), sel_val))
                            if do_stats:
                                self._pending_ckpt_stats.append((dispatch.detach(), op_ids.detach(), unit_ids.detach(), eff_val))
                        rc, accum = advance(rc_next, accum, step)
                        if is_initial_pass and train_halt and (step + 1) >= min_halt_step and (step + 1) < n_steps:
                            with torch.no_grad():
                                h_eval = (
                                    self.step_attn_res.aggregate_final(hb, part, cur_ib)
                                    if self.step_attn_res is not None
                                    else xc
                                )
                                halt_states.append((h_eval.detach(), rc.detach()))
                    return xc, rc, od, ud, accum, hb, part

                anc_arg = x_anchor if x_anchor is not None else x.new_zeros(())
                dummy_t = x.new_zeros(())
                pk_arg = pre_keys if pre_keys is not None else dummy_t
                pkl_arg = pre_keys_lowp if pre_keys_lowp is not None else dummy_t
                ug_arg = packed_w[0] if packed_w is not None else dummy_t
                ve_arg = packed_w[1] if packed_w is not None else dummy_t
                x, routing_state, op_damping, unit_damping, readout, ar_hist, ar_partial = grad_checkpoint(
                    _seg_fn,
                    x,
                    routing_state,
                    op_damping,
                    unit_damping,
                    readout,
                    anc_arg,
                    pk_arg,
                    pkl_arg,
                    ug_arg,
                    ve_arg,
                    ar_hist,
                    ar_partial,
                    use_reentrant=False,
                )
                if use_attn_res:
                    ar_in_block = (ar_in_block + (end_s - start_s)) % ar_block_size
                steps_executed = end_s
            if self.step_attn_res is not None:
                x = self.step_attn_res.aggregate_final(ar_hist, ar_partial, ar_in_block)
        else:
            for s in range(n_steps):
                s_cache = prev_steps_cache[s] if prev_steps_cache[s] is not None else ({} if use_cache else None)
                x_step_in = (
                    self.step_attn_res.aggregate_step(ar_hist, ar_partial, ar_in_block, s)
                    if self.step_attn_res is not None
                    else x
                )
                if use_ckpt:
                    step_route = []

                    def _one_step(
                        x_in: torch.Tensor,
                        r_in: torch.Tensor,
                        od_in: torch.Tensor,
                        ud_in: torch.Tensor,
                        anc_in: torch.Tensor,
                        _sr=step_route,
                        _s: int = s,
                    ) -> tuple[torch.Tensor, ...]:
                        f_op, f_unit, f_member, f_valid = _sr[0][:4] if _sr else (None, None, None, None)
                        step_keys: list[torch.Tensor] | None = (
                            [] if (not _sr and do_stats and self._pending_ckpt_keys is None) else None
                        )
                        v_tr: list[torch.Tensor] = []
                        u_tr: list[torch.Tensor] = []
                        res = self._run_step(
                            x_in,
                            r_in,
                            od_in,
                            ud_in,
                            pos_coords,
                            doc_ids,
                            None,
                            n_steps_active=n_steps,
                            ablate_transitions=ablate_transitions,
                            update_stats=False,
                            slot_overrides=None,
                            fixed_op_ids=f_op,
                            fixed_unit_ids=f_unit,
                            fixed_unit_valid=f_valid,
                            fixed_members=f_member,
                            has_doc_boundary=has_doc_boundary,
                            need_cache=False,
                            key_cache=step_keys,
                            valid_trace=v_tr,
                            usage_trace=u_tr,
                            x_anchor=(anc_in if self.input_inj_proj is not None else None),
                            step_idx=_s,
                            pos_offset=past_len,
                        )
                        if step_keys:
                            self._pending_ckpt_keys = step_keys[0]
                        if not _sr:
                            sel_val = v_tr[0] if v_tr else torch.ones_like(res[6], dtype=torch.bool)
                            eff_val = u_tr[0] if u_tr else sel_val
                            _sr.append((res[5].detach(), res[6].detach(), res[8].detach(), sel_val, eff_val))
                        return res

                    anc_arg = x_anchor if x_anchor is not None else x.new_zeros(())
                    x_next, routing_state, op_damping, unit_damping, new_sc, op_ids, unit_ids, dispatch, members, probes = grad_checkpoint(
                        _one_step, x_step_in, routing_state, op_damping, unit_damping, anc_arg, use_reentrant=False
                    )
                    step_unit_usage = step_route[0][4] if step_route else None
                    if self.step_attn_res is not None:
                        delta_x = x_next - x_step_in
                        ar_partial = delta_x if ar_in_block == 0 else (ar_partial + delta_x)
                        ar_in_block += 1
                        if ar_in_block >= ar_block_size:
                            ar_hist = torch.cat([ar_hist, ar_partial.unsqueeze(0)], dim=0)
                            ar_partial = torch.zeros_like(ar_partial)
                            ar_in_block = 0
                    x = x_next
                else:
                    mor_all_active = (mor_active is None) or bool(mor_active.all().item())
                    step_keys: list[torch.Tensor] | None = (
                        [] if (do_stats and self._pending_ckpt_keys is None and pre_keys is None) else None
                    )
                    u_tr_plain: list[torch.Tensor] = []
                    x_next, r_next, next_od, next_ud, new_sc, op_ids, unit_ids, dispatch, members, probes = self._run_step(
                        x_step_in,
                        routing_state,
                        op_damping,
                        unit_damping,
                        pos_coords,
                        doc_ids,
                        s_cache,
                        n_steps_active=n_steps,
                        ablate_transitions=ablate_transitions,
                        update_stats=False,
                        slot_overrides=slot_overrides,
                        has_doc_boundary=has_doc_boundary,
                        need_cache=use_cache,
                        key_cache=step_keys,
                        usage_trace=u_tr_plain,
                        x_anchor=x_anchor,
                        step_idx=s,
                        pos_offset=past_len,
                        active_token_mask=(None if mor_all_active else mor_active),
                        precomputed_keys=pre_keys,
                        precomputed_keys_lowp=pre_keys_lowp,
                        packed_weights=packed_w,
                    )
                    step_unit_usage = u_tr_plain[0] if u_tr_plain else None
                    if do_stats and self._pending_ckpt_keys is None:
                        if pre_keys is not None:
                            self._pending_ckpt_keys = pre_keys.detach()
                        elif step_keys:
                            self._pending_ckpt_keys = step_keys[0]
                    if self.step_attn_res is not None:
                        delta_x = x_next - x_step_in
                        if mor_active is not None and not mor_all_active:
                            delta_x = torch.where(mor_active.unsqueeze(-1), delta_x, torch.zeros_like(delta_x))
                        ar_partial = delta_x if ar_in_block == 0 else (ar_partial + delta_x)
                        ar_in_block += 1
                        if ar_in_block >= ar_block_size:
                            ar_hist = torch.cat([ar_hist, ar_partial.unsqueeze(0)], dim=0)
                            ar_partial = torch.zeros_like(ar_partial)
                            ar_in_block = 0
                    if mor_active is not None and not mor_all_active:
                        mask_3d = mor_active.unsqueeze(-1)
                        x = torch.where(mask_3d, x_next, x)
                        routing_state = torch.where(mask_3d, r_next, routing_state)
                        op_damping = torch.where(mask_3d, next_od, op_damping)
                        unit_damping = torch.where(mask_3d, next_ud, unit_damping)
                    else:
                        x, routing_state, op_damping, unit_damping = x_next, r_next, next_od, next_ud
                if do_stats:
                    u_val = step_unit_usage if step_unit_usage is not None else torch.ones_like(unit_ids, dtype=torch.bool)
                    self._pending_ckpt_stats.append((dispatch.detach(), op_ids.detach(), unit_ids.detach(), u_val))
                if record_trace and return_hidden:
                    trace_routes.append(dispatch.detach().cpu())
                if ctx is None:
                    routing_state, readout = advance(routing_state, readout, s, active_mask=mor_active)
                else:
                    old = prev_ctx[0][s] if prev_ctx and s < len(prev_ctx[0]) else None
                    extra = {}
                    if self.config.span_top_k:
                        extra["dispatch"] = partial(self.unit_pool.read_spans, trace=span_trace)
                    span, energy, address, history = ctx.step(tokens, x, routing_state, doc_ids, s, old, feedback, **extra)
                    if ablate_transitions:
                        span = torch.zeros_like(span)
                    spans.append(span)
                    energies.append(energy)
                    if return_hidden:
                        addresses.append(address)
                    if use_cache:
                        histories.append(history)
                    feedback = torch.zeros_like(span) if ablate_feedback else span
                    if s + 1 < n_steps:
                        routing_state = ctx.advance(routing_state, feedback)
                steps_executed = s + 1
                if mor_active is not None and mor_steps is not None:
                    mor_steps = mor_steps + mor_active.float()
                if train_halt and steps_executed >= min_halt_step and steps_executed < n_steps:
                    h_eval = (
                        self.step_attn_res.aggregate_final(ar_hist, ar_partial, ar_in_block)
                        if self.step_attn_res is not None
                        else x
                    )
                    halt_states.append((h_eval.detach(), routing_state.detach()))
                if use_cache:
                    next_steps_cache.append(new_sc)
                if record_trace:
                    trace_ops.append(op_ids.detach().cpu())
                    trace_units.append(unit_ids.detach().cpu())
                    trace_unit_usage.append(
                        (step_unit_usage if step_unit_usage is not None else torch.ones_like(unit_ids, dtype=torch.bool)).detach().cpu()
                    )
                    trace_members.append(members.detach().cpu())
                    if probes is not None:
                        trace_probes.append(probes.cpu())

                if adaptive_halt and not self.training and steps_executed >= min_halt_step:
                    cur_x_eval = (
                        self.step_attn_res.aggregate_final(ar_hist, ar_partial, ar_in_block)
                        if self.step_attn_res is not None
                        else x
                    )
                    h_prob = torch.sigmoid(self.halt_head(torch.cat([cur_x_eval, routing_state], dim=-1)).squeeze(-1))
                    if use_mor and mor_active is not None:
                        newly_halted = mor_active & (h_prob >= float(self.config.halt_threshold))
                        if mor_halted_x is not None and mor_ever_halted is not None and bool(newly_halted.any().item()):
                            mor_halted_x = torch.where(newly_halted.unsqueeze(-1), cur_x_eval, mor_halted_x)
                            mor_ever_halted = mor_ever_halted | newly_halted
                        mor_active = mor_active & (~newly_halted)
                        if not bool(mor_active.any().item()):
                            if use_cache:
                                # Preserve prior deeper-step caches untouched (MoR selective KV skipping).
                                for rem_s in range(s + 1, n_steps):
                                    rem_c = prev_steps_cache[rem_s]
                                    next_steps_cache.append(rem_c if rem_c is not None else {})
                            break
                    elif ctx is None and (not use_cache) and bsz == 1 and seq_len == 1:
                        # Restrict mean-prob global early exit strictly to single-token non-contextual requests so
                        # future tokens, prefix lengths, or batch items never alter prefix compute depth (P1-R3-10).
                        if float(h_prob.mean().item()) >= float(self.config.halt_threshold):
                            break

            if self.step_attn_res is not None:
                final_ar_x = self.step_attn_res.aggregate_final(ar_hist, ar_partial, ar_in_block)
                if mor_halted_x is not None and mor_ever_halted is not None and bool(mor_ever_halted.any().item()):
                    x = torch.where(mor_ever_halted.unsqueeze(-1), mor_halted_x, final_ar_x)
                else:
                    x = final_ar_x

        # Optional Huginn/LOOM coda sandwich after the recurrent SRG loop.
        next_coda_cache: list[dict[str, Any]] = []
        if self.coda_ops is not None:
            prev_coda = kv_cache.get("coda", [None] * len(self.coda_ops)) if kv_cache is not None else [None] * len(self.coda_ops)
            for idx_c, stage_op in enumerate(self.coda_ops):
                c_cache = prev_coda[idx_c] if idx_c < len(prev_coda) else None
                if use_ckpt:
                    def _coda_fn(x_in: torch.Tensor, _op: nn.Module = stage_op) -> torch.Tensor:
                        y_out, _ = _op(x_in, pos_coords, doc_ids, None, has_doc_boundary=has_doc_boundary, need_cache=False)
                        return y_out
                    x = grad_checkpoint(_coda_fn, x, use_reentrant=False)
                else:
                    x, new_cc = stage_op(
                        x,
                        pos_coords,
                        doc_ids,
                        c_cache,
                        has_doc_boundary=has_doc_boundary,
                        need_cache=use_cache,
                    )
                    if use_cache:
                        next_coda_cache.append(new_cc)

        use_chunked_ce = (
            not return_logits
            and targets is not None
            and ctx is None
            and self.aligned is None
        )
        logits: torch.Tensor | None = None
        loss: torch.Tensor | None = None
        ce_loss: torch.Tensor | None = None
        z_loss: torch.Tensor | None = None
        halt_loss: torch.Tensor | None = None
        mtp_loss: torch.Tensor | None = None
        if use_chunked_ce:
            assert targets is not None
            h_normed = self.final_norm(x)
            ce_loss, z_raw, final_ce_pt = chunked_linear_ce_zloss(
                h_normed,
                self._output_weight(),
                targets,
                target_weights=target_weights,
                ignore_index=-100,
                return_per_token_ce=bool(train_halt and halt_states),
            )
            eff_aux_scale = float(loss_scale if aux_loss_scale is None else aux_loss_scale)
            loss = ce_loss * float(loss_scale)
            if self.config.z_loss_weight > 0.0:
                z_loss = z_raw
                loss = loss + float(self.config.z_loss_weight) * z_loss * eff_aux_scale
            flat_targets = targets.reshape(-1)
            if target_weights is None:
                halt_mask = (flat_targets != -100).float()
            else:
                w_flat = target_weights.reshape(-1).float() * (flat_targets != -100).float()
                halt_mask = (w_flat > 0).float()
            if train_halt and halt_states:
                halt_losses: list[torch.Tensor] = []
                for x_s, r_s in halt_states:
                    with torch.no_grad():
                        s_logits = self._compute_logits(x_s).reshape(-1, self.vocab_size).float()
                        s_pred = s_logits.argmax(dim=-1)
                        s_ce = F.cross_entropy(s_logits, flat_targets, ignore_index=-100, reduction="none")
                        s_target = ((s_pred == flat_targets) & (s_ce <= final_ce_pt + 0.1)).float()
                        del s_logits
                    h_logit = self.halt_head(torch.cat([x_s, r_s], dim=-1)).reshape(-1).float()
                    per_tok_halt = F.binary_cross_entropy_with_logits(h_logit, s_target, reduction="none")
                    halt_losses.append((per_tok_halt * halt_mask).sum() / halt_mask.sum().clamp_min(1.0))
                halt_loss = torch.stack(halt_losses).mean()
                loss = loss + float(halt_loss_weight) * halt_loss * eff_aux_scale
        else:
            logits = self._compute_logits(x)
            if ctx is not None:
                read, weights, forecast, confidence, tail = ctx.read(
                    spans, energies, x, doc_ids, prev_ctx[1] if prev_ctx else None,
                )
                logits = self._merge_span_logits(logits, read)
                route_cache = (histories, tail)
            if self.aligned is not None:
                logits = weights[..., :1].to(logits.dtype) * logits + 30 * F.linear(readout, basis).to(logits.dtype)

            if targets is not None:
                eff_aux_scale = float(loss_scale if aux_loss_scale is None else aux_loss_scale)
                flat_logits = logits.reshape(-1, self.vocab_size).float()
                flat_targets = targets.reshape(-1)
                if target_weights is None:
                    valid_mask = flat_targets != -100
                    if bool(valid_mask.any().item()):
                        ce_loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=-100)
                    else:
                        ce_loss = flat_logits.sum() * 0.0
                    loss = ce_loss * float(loss_scale)
                    if self.config.z_loss_weight > 0.0:
                        lse = torch.logsumexp(flat_logits, dim=-1)
                        z_loss = (lse.square() * valid_mask).sum() / valid_mask.sum().clamp_min(1)
                        loss = loss + float(self.config.z_loss_weight) * z_loss * eff_aux_scale
                    halt_mask = valid_mask.float()
                else:
                    per_tok = F.cross_entropy(flat_logits, flat_targets, ignore_index=-100, reduction="none")
                    w_flat = target_weights.reshape(-1).to(dtype=flat_logits.dtype) * (flat_targets != -100).to(
                        dtype=flat_logits.dtype
                    )
                    w_denom = w_flat.sum()
                    if float(w_denom.detach().item()) > 0.0:
                        ce_loss = (per_tok * w_flat).sum() / w_denom
                    else:
                        ce_loss = flat_logits.sum() * 0.0
                    loss = ce_loss * float(loss_scale)
                    if self.config.z_loss_weight > 0.0:
                        valid_mask = w_flat > 0
                        lse = torch.logsumexp(flat_logits, dim=-1)
                        z_loss = (lse.square() * valid_mask).sum() / valid_mask.sum().clamp_min(1)
                        loss = loss + float(self.config.z_loss_weight) * z_loss * eff_aux_scale
                    halt_mask = (w_flat > 0).float()

                if train_halt and halt_states:
                    with torch.no_grad():
                        final_ce = F.cross_entropy(
                            logits.detach().reshape(-1, self.vocab_size).float(),
                            flat_targets,
                            ignore_index=-100,
                            reduction="none",
                        )
                    halt_losses = []
                    for x_s, r_s in halt_states:
                        with torch.no_grad():
                            s_logits = self._compute_logits(x_s).reshape(-1, self.vocab_size).float()
                            s_pred = s_logits.argmax(dim=-1)
                            s_ce = F.cross_entropy(s_logits, flat_targets, ignore_index=-100, reduction="none")
                            s_target = ((s_pred == flat_targets) & (s_ce <= final_ce + 0.1)).float()
                            del s_logits
                        h_logit = self.halt_head(torch.cat([x_s, r_s], dim=-1)).reshape(-1).float()
                        per_tok_halt = F.binary_cross_entropy_with_logits(h_logit, s_target, reduction="none")
                        halt_losses.append((per_tok_halt * halt_mask).sum() / halt_mask.sum().clamp_min(1.0))
                    halt_loss = torch.stack(halt_losses).mean()
                    loss = loss + float(halt_loss_weight) * halt_loss * eff_aux_scale

        if targets is not None and self.mtp_head is not None and float(self.config.mtp_loss_weight) > 0.0 and seq_len > 1:
            mtp_loss = self.mtp_head.compute_loss(
                x,
                targets,
                self.tok_emb,
                self.final_norm,
                self._output_weight(),
                pos_coords=pos_coords,
                doc_ids=doc_ids,
                target_weights=target_weights,
                stage_loss_scales=mtp_stage_scales,
                use_ckpt=use_ckpt,
                vocab_size=self.vocab_size,
            )
            if mtp_loss is not None:
                if loss is None:
                    loss = mtp_loss * float(self.config.mtp_loss_weight)
                else:
                    loss = loss + float(self.config.mtp_loss_weight) * mtp_loss

        out: dict[str, Any] = {
            "logits": logits,
            "loss": loss,
            "ce_loss": ce_loss,
            "z_loss": z_loss,
            "halt_loss": halt_loss,
            "mtp_loss": mtp_loss,
            "steps_executed": steps_executed,
        }
        if mor_steps is not None:
            out["mean_token_steps"] = float(mor_steps.mean().item())
        if use_cache:
            out["kv_cache"] = {
                "past_len": past_len + seq_len,
                "last_doc_id": doc_ids[:, -1].detach(),
                "steps": next_steps_cache,
                "route": route_cache,
                "prelude": next_prelude_cache,
                "coda": next_coda_cache,
            }
        if return_hidden:
            out["hidden"] = x
            out["routing_state"] = routing_state
            if ctx is not None:
                out["addresses"] = torch.stack(addresses, 2)
                out["forecast"] = forecast
                out["depth_weights"] = weights
                out["span_weights"] = confidence
                out["span_steps"] = torch.stack(spans, 2)
            if emissions:
                out["emissions"] = torch.stack(emissions, dim=2)
                out["depth_weights"] = weights
        if record_trace:
            out["trace"] = self._summarize_trace(trace_ops, trace_units, trace_unit_usage=trace_unit_usage)
            out["trace"]["member_tensor"] = torch.stack(trace_members)
            if trace_probes:
                out["trace"]["local_probes"] = torch.stack(trace_probes)
            if span_trace:
                out["trace"]["span_unit_tensor"] = torch.stack(span_trace).cpu()
            if trace_routes:
                out["trace"]["route_tensor"] = torch.stack(trace_routes)
                if self.aligned is not None or ctx is not None:
                    out["trace"]["depth_weights"] = weights.detach().cpu()
        if do_stats and not use_ckpt and not self._defer_stats_to_step and not torch.is_inference_mode_enabled():
            self._flush_pending_ckpt_stats()
        return out

    def forward_duplex(
        self,
        user_ids: torch.Tensor,
        assistant_prev_ids: torch.Tensor,
        *,
        user_audio_codes: torch.Tensor | None = None,
        assistant_prev_audio_codes: torch.Tensor | None = None,
        user_audio_waveform: torch.Tensor | None = None,
        world_state_frames: torch.Tensor | None = None,
        target_text_ids: torch.Tensor | None = None,
        target_actions: torch.Tensor | None = None,
        target_audio_codes: torch.Tensor | None = None,
        control_loss_weight: float = 1.0,
        action_class_weights: torch.Tensor | None = None,
        audio_loss_weight: float = 1.0,
        halt_loss_weight: float = 0.0,
        doc_ids: torch.Tensor | None = None,
        steps_override: int | None = None,
        kv_cache: dict[str, Any] | None = None,
        use_cache: bool = False,
        adaptive_halt: bool = False,
        update_stats: bool | None = None,
    ) -> dict[str, Any]:
        """Simultaneous dual-stream full-duplex forward pass (text today, reserved codec/raw-PCM/WSV bridges)."""
        if self.duplex is None:
            raise RuntimeError("duplex is not enabled on this model; call model.enable_duplex() first")
        fused, activity = self.duplex.fuse_inputs(
            self.tok_emb,
            user_ids,
            assistant_prev_ids,
            user_audio_codes=user_audio_codes,
            assistant_prev_audio_codes=assistant_prev_audio_codes,
            user_audio_waveform=user_audio_waveform,
            world_state_frames=world_state_frames,
        )
        out = self.forward(
            inputs_embeds=fused,
            targets=target_text_ids,
            doc_ids=doc_ids,
            steps_override=steps_override,
            kv_cache=kv_cache,
            use_cache=use_cache,
            adaptive_halt=adaptive_halt,
            update_stats=update_stats,
            return_hidden=True,
            halt_loss_weight=halt_loss_weight,
        )
        norm_h = self.final_norm(out["hidden"])
        control_logits, audio_logits = self.duplex.predict_outputs(norm_h)

        text_loss = out["loss"]
        control_loss: torch.Tensor | None = None
        audio_loss: torch.Tensor | None = None
        total_loss: torch.Tensor | None = text_loss

        if target_actions is not None:
            flat_ctrl = control_logits.reshape(-1, control_logits.shape[-1]).float()
            flat_act = target_actions.reshape(-1)
            if bool((flat_act != -100).any().item()):
                control_loss = F.cross_entropy(flat_ctrl, flat_act, weight=action_class_weights, ignore_index=-100)
            else:
                control_loss = flat_ctrl.sum() * 0.0
            term = float(control_loss_weight) * control_loss
            total_loss = term if total_loss is None else (total_loss + term)

        if target_audio_codes is not None and audio_logits is not None:
            per_cb = []
            for c, al in enumerate(audio_logits):
                flat_al = al.reshape(-1, al.shape[-1]).float()
                flat_ac = target_audio_codes[..., c].reshape(-1)
                if bool((flat_ac != -100).any().item()):
                    per_cb.append(F.cross_entropy(flat_al, flat_ac, ignore_index=-100))
                else:
                    per_cb.append(flat_al.sum() * 0.0)
            audio_loss = torch.stack(per_cb).mean()
            term = float(audio_loss_weight) * audio_loss
            total_loss = term if total_loss is None else (total_loss + term)

        out.update(
            loss=total_loss,
            text_loss=text_loss,
            control_loss=control_loss,
            audio_loss=audio_loss,
            control_logits=control_logits,
            audio_logits=audio_logits,
            activity=activity,
        )
        return out

    @staticmethod
    def _summarize_trace(
        trace_ops: list[torch.Tensor],
        trace_units: list[torch.Tensor],
        *,
        trace_unit_usage: list[torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Compute reproducible routing topology metrics from recorded step traces (excluding zero-gate padded IDs)."""
        n_steps = len(trace_units)
        if n_steps == 0:
            return {"steps": 0, "revisit_rate": 0.0, "seq_op_paths": [], "unit_paths": []}
        unit_stack = torch.stack(trace_units, dim=0)
        op_stack = torch.stack(trace_ops, dim=0)
        usage_stack = (
            torch.stack(trace_unit_usage, dim=0)
            if (trace_unit_usage is not None and len(trace_unit_usage) == n_steps)
            else torch.ones_like(unit_stack, dtype=torch.bool)
        )
        bsz, seq_len = unit_stack.shape[1], unit_stack.shape[2]

        revisits = 0
        total_events = 0
        active_unit_ids: set[int] = set()
        for b in range(bsz):
            for t in range(seq_len):
                seen_before: set[int] = set()
                prev_step: set[int] = set()
                for s in range(n_steps):
                    row_ids = unit_stack[s, b, t].tolist()
                    row_ok = usage_stack[s, b, t].tolist()
                    cur = {int(v) for v, ok in zip(row_ids, row_ok) if ok}
                    active_unit_ids.update(cur)
                    for uid in cur:
                        total_events += 1
                        if uid in seen_before and uid not in prev_step:
                            revisits += 1
                    seen_before.update(prev_step)
                    prev_step = cur

        sample_ops = [op_stack[s, 0, -1].tolist() for s in range(n_steps)]
        sample_units = [
            [int(v) for v, ok in zip(unit_stack[s, 0, -1].tolist(), usage_stack[s, 0, -1].tolist()) if ok]
            for s in range(n_steps)
        ]
        return {
            "steps": n_steps,
            "revisit_rate": revisits / float(max(1, total_events)),
            "unique_seq_ops_used": len(set(op_stack.reshape(-1).tolist())),
            "unique_units_used": len(active_unit_ids),
            "sample_last_token_seq_op_path": sample_ops,
            "sample_last_token_unit_path": sample_units,
            "seq_op_tensor": op_stack,
            "unit_tensor": unit_stack,
            "unit_usage_mask_tensor": usage_stack,
        }

    def observe_user_turn(
        self,
        user_ids: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
        allow_write: bool = True,
        differentiable: bool = False,
        commit: bool = False,
        force_write_scale: float | None = None,
        commit_transaction: Any | None = None,
    ) -> dict[str, Any]:
        """Online single-turn observation writing user input into writable pool slots.

        Strictly excludes self-generated replies. When ``allow_write=False`` or gates stay
        below threshold, writable slot tensors remain bit-exact unchanged.
        """
        if not allow_write:
            return {
                "wrote": False,
                "touched_slots": 0,
                "max_beta": 0.0,
                "candidate": {},
                "overrides": {},
            }

        if self.episodic_memory is not None and not differentiable and not self.config.span_top_k:
            with torch.no_grad():
                out = self.forward(
                    user_ids,
                    return_hidden=True,
                    update_stats=False,
                    use_cache=False,
                )
                h_seq = out["hidden"]
                if token_mask is None:
                    token_mask = user_ids != PAD_ID
                span_ids = [int(t) for t in user_ids[0].tolist() if int(t) not in (PAD_ID, BOS_ID)]
                res = self.episodic_memory.commit_turn(
                    h_seq,
                    span_ids,
                    token_mask=token_mask,
                    allow_write=allow_write,
                    commit=commit,
                    force_write_scale=force_write_scale,
                    commit_transaction=commit_transaction,
                )
                return {
                    "wrote": bool(res.get("wrote", False)),
                    "committed": int(res.get("committed", 0)),
                    "touched_slots": 1 if res.get("wrote") else 0,
                    "max_beta": float(res.get("write_beta", 0.0)),
                    "update_beta": float(res.get("update_beta", 0.0)),
                    "slot_id": int(res.get("slot_id", -1)),
                    "overwrote": bool(res.get("overwrote", False)),
                    "candidate": {"episodic_h": h_seq.detach(), "episodic_span": span_ids, "token_mask": token_mask.detach()} if res.get("wrote") else {},
                    "overrides": {},
                }

        ctx_mgr = torch.enable_grad() if differentiable else torch.no_grad()
        with ctx_mgr:
            out = self.forward(
                user_ids,
                return_hidden=True,
                update_stats=False,
                use_cache=False,
            )
            h_seq = out["hidden"]
            r_seq = out["routing_state"]
            if token_mask is None:
                token_mask = user_ids != PAD_ID
            if self.config.span_top_k:
                key, value, score = self.write_head.span_proposal(h_seq, self.tok_emb(user_ids), token_mask)
                beta = score.sigmoid() * token_mask.any(-1)
                if force_write_scale is not None:
                    beta = (beta * float(force_write_scale)).clamp(0, 1)
                if differentiable:
                    return {"slot_betas": beta[:, None], "span_proposal": (key, value, score)}
                if len(key) != 1:
                    raise ValueError("commit one user turn at a time")
                candidate = {}
                if beta[0] >= self.config.write_gate_threshold:
                    candidate = self.unit_pool.span_candidate(key[0], value[0])
                if commit and candidate:
                    if commit_transaction is not None:
                        ok_tx, res_tx = commit_transaction(lambda: self.unit_pool.commit_slot_candidate(candidate))
                        count = int(res_tx) if ok_tx else 0
                    else:
                        count = self.unit_pool.commit_slot_candidate(candidate)
                else:
                    count = 0
                return dict(wrote=bool(candidate) and (not commit or count > 0), touched_slots=len(candidate), committed=count,
                            max_beta=float(beta[0]), candidate=candidate, overrides={})
            tokens = self.tok_emb(user_ids) if self.config.write_context_gate else None
            proposals = self.write_head(h_seq, r_seq, token_mask=token_mask, tokens=tokens)
            slot_betas = proposals["slot_betas"]
            if force_write_scale is not None:
                slot_betas = (slot_betas * float(force_write_scale)).clamp(0.0, 1.0)

            max_beta = float(slot_betas.detach().max().item()) if slot_betas.numel() > 0 else 0.0

            if differentiable:
                overrides = self.unit_pool.compute_slot_delta_differentiable(
                    proposals["slot_routes"],
                    proposals["slot_x"],
                    proposals["slot_v_targets"],
                    proposals["slot_e_targets"],
                    slot_betas,
                    top_k=self.config.write_top_k,
                    norm_cap=self.config.write_norm_cap,
                    key_shift=self.config.write_key_shift,
                )
                return {
                    "wrote": bool(overrides),
                    "touched_slots": len(overrides),
                    "max_beta": max_beta,
                    "slot_betas": slot_betas,
                    "background_mass": float(proposals["background_mass"].detach().mean().item()),
                    "overrides": overrides,
                    "candidate": {},
                }

            candidate = self.unit_pool.compute_slot_delta_candidate(
                proposals["slot_routes"],
                proposals["slot_x"],
                proposals["slot_v_targets"],
                proposals["slot_e_targets"],
                slot_betas,
                top_k=self.config.write_top_k,
                norm_cap=self.config.write_norm_cap,
                key_shift=self.config.write_key_shift,
                gate_threshold=self.config.write_gate_threshold,
            )
            if commit and candidate:
                if commit_transaction is not None:
                    ok_tx, res_tx = commit_transaction(lambda: self.unit_pool.commit_slot_candidate(candidate))
                    committed = int(res_tx) if ok_tx else 0
                else:
                    committed = self.unit_pool.commit_slot_candidate(candidate)
            else:
                committed = 0
            return {
                "wrote": bool(candidate) and (not commit or committed > 0),
                "committed": committed,
                "touched_slots": len(candidate),
                "max_beta": max_beta,
                "background_mass": float(proposals["background_mass"].detach().mean().item()),
                "candidate": candidate,
                "overrides": {},
            }

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int] | torch.Tensor,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 40,
        stop_tokens: tuple[int, ...] = (EOS_ID,),
        steps_override: int | None = None,
        use_cache: bool = True,
        adaptive_halt: bool = False,
        session_state: dict | None = None,
    ) -> list[int]:
        """Autoregressive decoding using only current prompt and model parameters (zero history)."""
        was_training = self.training
        self.eval()
        device = self.tok_emb.weight.device

        if isinstance(prompt_ids, torch.Tensor):
            ids = prompt_ids.to(device=device, dtype=torch.long)
            if ids.dim() == 1:
                ids = ids.unsqueeze(0)
        else:
            ids = torch.tensor([list(prompt_ids)], device=device, dtype=torch.long)

        generated: list[int] = []
        kv_cache: dict[str, Any] | None = None
        cur_input = ids
        if session_state is not None:
            if not use_cache:
                raise ValueError("sessions require incremental decoding")
            # Carry only recurrent matrices. The new turn starts fresh document
            # coordinates and KV caches. BOS inside a turn still resets state.
            kv_cache = {"steps": [
                {"delta_caches": [None if state is None else {"state": state} for state in step]}
                for step in session_state.get("matrices", ())
            ]}

        for _ in range(max(0, int(max_new_tokens))):
            out = self.forward(
                cur_input,
                steps_override=steps_override,
                kv_cache=kv_cache if use_cache else None,
                use_cache=use_cache,
                adaptive_halt=adaptive_halt,
                update_stats=False,
            )
            logits = out["logits"][:, -1, :].float()
            if use_cache:
                kv_cache = out["kv_cache"]

            if temperature <= 0.0:
                next_id = int(torch.argmax(logits, dim=-1).item())
            else:
                scaled = logits / float(temperature)
                if top_k > 0 and top_k < scaled.shape[-1]:
                    v, _ = torch.topk(scaled, k=top_k, dim=-1)
                    scaled = scaled.masked_fill(scaled < v[:, -1:], float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())

            if next_id in stop_tokens:
                break
            generated.append(next_id)
            next_tok = torch.tensor([[next_id]], device=device, dtype=torch.long)
            cur_input = next_tok if use_cache else torch.cat([cur_input, next_tok], dim=1)

        if session_state is not None:
            if len(generated) == max(0, int(max_new_tokens)):
                kv_cache = self(cur_input, steps_override=steps_override, kv_cache=kv_cache,
                                use_cache=True, update_stats=False)["kv_cache"]
            session_state["matrices"] = tuple(
                tuple(entry["state"].detach().clone() if entry else None for entry in sc["delta_caches"])
                for sc in kv_cache["steps"]
            )
        if was_training:
            self.train()
        return generated

    @torch.no_grad()
    def speculative_draft(
        self,
        prompt_ids: list[int] | torch.Tensor,
        *,
        draft_len: int = 3,
        steps_override: int | None = None,
        kv_cache: dict[str, Any] | None = None,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Run one main forward pass and draft `draft_len` lookahead tokens with the MTP head."""
        if self.mtp_head is None:
            raise RuntimeError("MTP head is disabled (config.mtp_steps == 0)")
        was_training = self.training
        self.eval()
        device = self.tok_emb.weight.device
        if isinstance(prompt_ids, torch.Tensor):
            ids = prompt_ids.to(device=device, dtype=torch.long)
            if ids.dim() == 1:
                ids = ids.unsqueeze(0)
        else:
            ids = torch.tensor([list(prompt_ids)], device=device, dtype=torch.long)

        past_len = int(kv_cache.get("past_len", 0)) if kv_cache is not None else 0
        out = self.forward(
            ids,
            steps_override=steps_override,
            kv_cache=kv_cache,
            use_cache=use_cache,
            return_hidden=True,
            update_stats=False,
        )
        first_token = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
        last_hidden = out["hidden"][:, -1:, :]
        draft_tokens, _ = self.mtp_head.draft(
            last_hidden,
            first_token,
            self.tok_emb,
            self._compute_logits,
            draft_len=draft_len,
            past_pos=past_len + ids.shape[1],
        )
        if was_training:
            self.train()
        return first_token, draft_tokens, out

    @torch.no_grad()
    def generate_speculative(
        self,
        prompt_ids: list[int] | torch.Tensor,
        *,
        max_new_tokens: int = 64,
        draft_len: int = 3,
        stop_tokens: tuple[int, ...] = (EOS_ID,),
        steps_override: int | None = None,
        return_stats: bool = False,
    ) -> list[int] | tuple[list[int], dict[str, float | int]]:
        """Exact lossless greedy speculative decoding powered by the native MTP head.

        Guarantees bit-identical token outputs to greedy `generate(temperature=0.0)` while
        verifying up to `draft_len + 1` tokens in one parallel backbone pass whenever drafts match.
        """
        if self.mtp_head is None or draft_len <= 0:
            gen = self.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                stop_tokens=stop_tokens,
                steps_override=steps_override,
                use_cache=True,
            )
            if return_stats:
                return gen, {"drafted": 0, "accepted": 0, "backbone_calls": len(gen), "acceptance_rate": 0.0}
            return gen

        was_training = self.training
        self.eval()
        device = self.tok_emb.weight.device
        if isinstance(prompt_ids, torch.Tensor):
            ids = prompt_ids.to(device=device, dtype=torch.long)
            if ids.dim() == 1:
                ids = ids.unsqueeze(0)
        else:
            ids = torch.tensor([list(prompt_ids)], device=device, dtype=torch.long)

        limit = max(0, int(max_new_tokens))
        generated: list[int] = []
        total_drafted = 0
        total_accepted = 0
        backbone_calls = 0

        if limit > 0:
            out = self.forward(
                ids,
                steps_override=steps_override,
                use_cache=True,
                return_hidden=True,
                update_stats=False,
            )
            backbone_calls += 1
            kv_cache = out["kv_cache"]
            cur_hidden = out["hidden"][:, -1:, :]
            cur_id = int(out["logits"][:, -1, :].argmax(dim=-1).item())
            if cur_id not in stop_tokens:
                generated.append(cur_id)
                stopped = False
                while len(generated) < limit and not stopped:
                    k_draft = min(int(draft_len), limit - len(generated))
                    cur_tok_t = torch.tensor([[cur_id]], device=device, dtype=torch.long)
                    draft_t, _ = self.mtp_head.draft(
                        cur_hidden,
                        cur_tok_t,
                        self.tok_emb,
                        self._compute_logits,
                        draft_len=k_draft,
                        past_pos=int(kv_cache["past_len"]),
                    )
                    total_drafted += k_draft
                    verify_in = torch.cat([cur_tok_t, draft_t], dim=1)  # (1, k_draft + 1)
                    snap = _clone_kv_cache(kv_cache)
                    v_out = self.forward(
                        verify_in,
                        steps_override=steps_override,
                        kv_cache=kv_cache,
                        use_cache=True,
                        return_hidden=True,
                        update_stats=False,
                    )
                    backbone_calls += 1
                    v_preds = v_out["logits"][0].argmax(dim=-1).tolist()  # length k_draft + 1
                    draft_list = draft_t[0].tolist()

                    matched = 0
                    for idx_d in range(k_draft):
                        target_tok = int(v_preds[idx_d])
                        if target_tok == int(draft_list[idx_d]):
                            matched += 1
                            if target_tok in stop_tokens:
                                stopped = True
                                break
                            generated.append(target_tok)
                            if len(generated) >= limit:
                                stopped = True
                                break
                        else:
                            if target_tok in stop_tokens:
                                stopped = True
                            else:
                                generated.append(target_tok)
                                cur_id = target_tok
                            break
                    else:
                        # All k_draft tokens matched: emit the bonus token predicted at position k_draft.
                        if len(generated) < limit:
                            bonus = int(v_preds[k_draft])
                            if bonus in stop_tokens:
                                stopped = True
                            else:
                                generated.append(bonus)
                                cur_id = bonus

                    total_accepted += matched
                    if stopped or len(generated) >= limit:
                        break
                    if matched == k_draft:
                        kv_cache = v_out["kv_cache"]
                        cur_hidden = v_out["hidden"][:, k_draft : k_draft + 1, :]
                    else:
                        # Replay only the accepted prefix from the snapshot for exact DeltaNet + KV parity.
                        replay_out = self.forward(
                            verify_in[:, : matched + 1],
                            steps_override=steps_override,
                            kv_cache=snap,
                            use_cache=True,
                            return_hidden=True,
                            update_stats=False,
                        )
                        backbone_calls += 1
                        kv_cache = replay_out["kv_cache"]
                        cur_hidden = replay_out["hidden"][:, -1:, :]

        if was_training:
            self.train()
        if return_stats:
            rate = (total_accepted / float(total_drafted)) if total_drafted > 0 else 0.0
            return generated, {
                "drafted": total_drafted,
                "accepted": total_accepted,
                "backbone_calls": backbone_calls,
                "acceptance_rate": rate,
            }
        return generated

    @torch.no_grad()
    def reply(
        self,
        tokenizer: ByteBPETokenizer,
        user_text: str,
        *,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        allow_write: bool | None = None,
        autonomous_think: bool = False,
        session_state: dict | None = None,
        steps_override: int | None = None,
    ) -> dict[str, Any]:
        """Single-turn history-free dialogue: generate with old weights, then commit user-only candidate."""
        if allow_write is None:
            allow_write = self.online_write_trained
        device = self.tok_emb.weight.device
        user_only_ids = torch.tensor(
            [[BOS_ID, *tokenizer.encode(user_text, allow_special=False)]],
            device=device,
            dtype=torch.long,
        )
        obs = self.observe_user_turn(user_only_ids, allow_write=allow_write, differentiable=False, commit=False)

        prompt_ids = tokenizer.encode_chat_turn(
            user_text,
            ai_text=None,
            add_bos=True,
            add_eos=False,
            autonomous=autonomous_think,
        )
        retrieved_spans: list[dict[str, Any]] = []
        if self.episodic_memory is not None and self.episodic_memory.occupied_count() > 0:
            q_in = torch.tensor([prompt_ids], device=device, dtype=torch.long)
            q_out = self.forward(q_in, return_hidden=True, update_stats=False, use_cache=False)
            raw_q_ids = [int(t) for t in tokenizer.encode(user_text, allow_special=False)]
            retrieved_spans = self.episodic_memory.retrieve(q_out["hidden"], query_token_ids=raw_q_ids)
            if retrieved_spans:
                mem_prefix: list[int] = [BOS_ID, MEM_ID]
                for item in retrieved_spans:
                    mem_prefix.extend(int(t) for t in item["token_ids"])
                    mem_prefix.append(SEP_ID)
                prompt_ids = mem_prefix + (prompt_ids[1:] if prompt_ids and prompt_ids[0] == BOS_ID else prompt_ids)

        gen_ids = self.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            steps_override=steps_override,
            use_cache=True, session_state=session_state,
        )

        thought_text = ""
        if autonomous_think and gen_ids and gen_ids[0] == MEM_ID:
            if AI_ID in gen_ids:
                ai_pos = gen_ids.index(AI_ID)
                thought_text = tokenizer.decode(gen_ids[1:ai_pos], skip_special=True)
                reply_text = tokenizer.decode(gen_ids[ai_pos + 1 :], skip_special=True)
            else:
                reply_text = tokenizer.decode(gen_ids[1:], skip_special=True)
        else:
            if gen_ids and gen_ids[0] == AI_ID:
                gen_ids = gen_ids[1:]
            reply_text = tokenizer.decode(gen_ids, skip_special=True)

        committed = 0
        if allow_write and obs["candidate"]:
            if self.episodic_memory is not None and "episodic_span" in obs["candidate"]:
                res_c = self.episodic_memory.commit_turn(
                    obs["candidate"]["episodic_h"],
                    obs["candidate"]["episodic_span"],
                    token_mask=obs["candidate"]["token_mask"],
                    allow_write=True,
                    commit=True,
                )
                committed = int(res_c.get("committed", 0))
            else:
                committed = self.unit_pool.commit_slot_candidate(obs["candidate"])

        return {
            "reply": reply_text,
            "thought": thought_text,
            "generated_tokens": len(gen_ids),
            "wrote_slots": committed,
            "max_beta": obs["max_beta"],
            "retrieved_episodic_slots": [int(item["slot_id"]) for item in retrieved_spans],
        }

    def parameter_report(self) -> dict[str, int | str]:
        """Allocated parameters and configured dispatch bounds at nominal depth."""
        emb_params = self.tok_emb.weight.numel() + (0 if self.lm_head is None else self.lm_head.weight.numel())
        seq_total = self.sequence_ops.parameter_count()
        seq_per_call = self.sequence_ops.avg_active_params_per_call()
        res_params = sum(p.numel() for p in self.residual_core.parameters())
        sandwich_params = (
            (sum(p.numel() for p in self.prelude_ops.parameters()) if self.prelude_ops is not None else 0)
            + (sum(p.numel() for p in self.coda_ops.parameters()) if self.coda_ops is not None else 0)
            + (sum(p.numel() for p in self.input_inj_proj.parameters()) if self.input_inj_proj is not None else 0)
            + (self.input_inj_gate.numel() if self.input_inj_gate is not None else 0)
            + (self.step_embed.numel() if self.step_embed is not None else 0)
            + (self.step_route_embed.numel() if self.step_route_embed is not None else 0)
        )
        episodic_params = (
            sum(p.numel() for p in self.episodic_memory.parameters()) if self.episodic_memory is not None else 0
        )
        attn_res_params = (
            sum(p.numel() for p in self.step_attn_res.parameters()) if self.step_attn_res is not None else 0
        )
        mtp_params = (
            sum(p.numel() for p in self.mtp_head.parameters()) if self.mtp_head is not None else 0
        )
        aux_params = (
            sum(p.numel() for p in self.routing_init.parameters())
            + (sum(p.numel() for p in self.aligned.parameters()) if self.aligned is not None else 0)
            + (sum(p.numel() for p in self.contextual.parameters()) if self.contextual is not None else 0)
            + sum(p.numel() for p in self.unit_in_norm.parameters())
            + sum(p.numel() for p in self.write_head.parameters())
            + sum(p.numel() for p in self.halt_head.parameters())
            + sum(p.numel() for p in self.final_norm.parameters())
            + (sum(p.numel() for p in self.duplex.parameters()) if self.duplex is not None else 0)
            + sandwich_params
            + episodic_params
            + attn_res_params
            + mtp_params
        )
        pool_rep = self.unit_pool.parameter_report()

        total_params = emb_params + seq_total + res_params + aux_params + pool_rep["pool_total_params"]
        infer_aux_params = aux_params - mtp_params
        active_unique = emb_params + seq_total + res_params + infer_aux_params + min(
            pool_rep["pool_total_params"], pool_rep["pool_active_all_steps"]
        )
        # Count recurrently executed shared ResidualCore & SequenceOps across all n_steps (excluding training-only MTP).
        non_emb_active_compute = (
            (seq_per_call * self.config.n_steps)
            + (res_params * self.config.n_steps)
            + infer_aux_params
            + pool_rep["pool_active_all_steps"]
        )
        active_compute = emb_params + non_emb_active_compute

        return {
            "total_params": total_params,
            "non_embedding_params": total_params - emb_params,
            "embedding_params": emb_params,
            "sequence_ops_params": seq_total,
            "residual_and_aux_params": res_params + aux_params,
            "unit_pool_params": pool_rep["pool_total_params"],
            "bifurcation_children": pool_rep["bifurcation_children"],
            "child_parameters": pool_rep["child_parameters"],
            "active_unique_params": active_unique,
            "active_unique_params_kind": "configured_upper_bound",
            "active_compute_params_kind": "nominal_step_executed_estimate",
            "active_compute_params": active_compute,
            "non_embedding_active_compute_params": non_emb_active_compute,
            "num_pages": pool_rep["num_pages"],
            "active_units": pool_rep["active_units"],
            "writable_slots": pool_rep["writable_slots"],
            "int8_frozen_pages": pool_rep["int8_frozen_pages"],
            "pool_storage_bytes": pool_rep["pool_storage_bytes"],
        }

    def save_checkpoint(self, out_dir: str | Path, tokenizer: ByteBPETokenizer) -> Path:
        """Export portable pure-weight checkpoint (model.pt + config.json + tokenizer.json only)."""
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        self.config.save(target / "config.json")
        tokenizer.save(target / "tokenizer.json")
        sd = self.state_dict()
        ep_spans = None
        ep_meta = None
        if self.episodic_memory is not None:
            # P1-R4-04: Capture episodic tensor buffers, spans, and entity/prototype metadata under one lock.
            snap = self.episodic_memory.export_atomic_snapshot()
            for k_ep, v_ep in snap["state_dict"].items():
                sd[f"episodic_memory.{k_ep}"] = v_ep
            ep_spans = snap["spans"]
            ep_meta = snap["meta"]
        payload = {
            "format": "adhara_srg_v4" if len(self.unit_pool.bifurcation_children) else "adhara_srg_v3",
            "num_children": len(self.unit_pool.bifurcation_children),
            "online_write_trained": self.online_write_trained,
            "num_pages": self.unit_pool.num_pages,
            "int8_frozen_pages": [p.is_int8_frozen for p in self.unit_pool.pages],
            "routing_overrides": self.export_routing_overrides(),
            "state_dict": sd,
        }
        if ep_spans is not None:
            payload["episodic_spans"] = ep_spans
            payload["episodic_meta"] = ep_meta
        torch.save(payload, target / "model.pt")
        return target

    @classmethod
    def load_checkpoint(
        cls,
        model_dir: str | Path,
        *,
        device: str | torch.device = "cpu",
    ) -> tuple[AdharaSRG, ByteBPETokenizer]:
        """Cold-load a portable Adhara-SRG checkpoint in a fresh process with zero history."""
        src = Path(model_dir)
        cfg = SRGConfig.load(src / "config.json")
        tok = ByteBPETokenizer.load(src / "tokenizer.json")
        payload = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
        if payload.get("format") not in ("adhara_srg_v3", "adhara_srg_v4"):
            raise ValueError(f"unsupported checkpoint format: {payload.get('format')!r}")

        target_pages = int(payload["num_pages"])
        if not cfg.init_pages <= target_pages <= cfg.max_pages:
            raise ValueError("checkpoint page count outside configured bounds")
        model = cls(cfg)
        model.online_write_trained = payload.get("online_write_trained") is True
        while model.unit_pool.num_pages < target_pages:
            model.unit_pool.pages.append(
                UnitPage(
                    cfg.page_size,
                    cfg.d_model,
                    cfg.d_routing,
                    cfg.unit_rank,
                    cfg.n_steps,
                    active_count=0,
                    writable_count=0, config=cfg,
                )
            )
        frozen_flags = list(payload.get("int8_frozen_pages", [False] * target_pages))
        for page, is_frozen in zip(model.unit_pool.pages, frozen_flags):
            if is_frozen:
                page.freeze_page_int8()

        if payload["format"] == "adhara_srg_v4":
            model.unit_pool.prepare_children(int(payload["num_children"]))
        elif payload.get("num_children", 0):
            raise ValueError("v3 checkpoints cannot contain local members")
        model.load_state_dict(payload["state_dict"], strict=True)
        model.load_routing_overrides(payload.get("routing_overrides"))
        if model.episodic_memory is not None and "episodic_spans" in payload:
            model.episodic_memory.load_spans(payload["episodic_spans"])
        if model.episodic_memory is not None and "episodic_meta" in payload:
            model.episodic_memory.load_metadata(payload["episodic_meta"])
        model.unit_pool.bifurcation_children.validate(model.unit_pool)
        model.to(device)
        return model, tok
