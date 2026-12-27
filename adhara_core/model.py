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
        self.episodic_memory: SRGEpisodicMemoryBank | None = (
            SRGEpisodicMemoryBank(config) if config.episodic_memory_enabled else None
        )

    def enable_duplex(
        self,
        *,
        tick_ms: int | None = None,
        audio_codebooks: int | None = None,
        audio_vocab_size: int | None = None,
    ) -> DuplexBridge:
        """Attach or upgrade the dual-stream full-duplex bridge on an existing AdharaSRG checkpoint."""
        self.config.duplex_enabled = True
        if tick_ms is not None:
            self.config.duplex_tick_ms = int(tick_ms)
        if audio_codebooks is not None:
            self.config.duplex_audio_codebooks = int(audio_codebooks)
        if audio_vocab_size is not None:
            self.config.duplex_audio_vocab_size = int(audio_vocab_size)
        self.config.__post_init__()
        dev = self.tok_emb.weight.device
        dtype = self.tok_emb.weight.dtype
        needs_new = self.duplex is None or (
            self.config.duplex_audio_codebooks > 0
            and (
                self.duplex.audio_bridge is None
                or self.duplex.audio_bridge.num_codebooks != self.config.duplex_audio_codebooks
                or self.duplex.audio_bridge.audio_vocab_size != self.config.duplex_audio_vocab_size
            )
        )
        if needs_new:
            self.duplex = DuplexBridge(self.config).to(device=dev, dtype=dtype)
        return self.duplex

    def _compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        h = self.final_norm(hidden)
        if self.lm_head is None:
            return F.linear(h, self.tok_emb.weight.to(h.dtype))
        return self.lm_head(h)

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
        fixed_members: torch.Tensor | None = None,
        has_doc_boundary: bool | None = None,
        need_cache: bool = True,
        key_cache: list[torch.Tensor] | None = None,
        x_anchor: torch.Tensor | None = None,
        step_idx: int = 0,
        active_token_mask: torch.Tensor | None = None,
        precomputed_keys: torch.Tensor | None = None,
        packed_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any],
               torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        scale = 1.0 / math.sqrt(max(1.0, float(n_steps_active)))

        if self.input_inj_proj is not None and self.input_inj_gate is not None and x_anchor is not None and step_idx > 0:
            inj_w = (torch.tanh(self.input_inj_gate) * float(self.config.input_injection_scale)).to(x.dtype)
            x = x + inj_w * self.input_inj_proj(x_anchor)

        dx_seq, dr_seq, next_op_damp, new_step_cache, op_ids = self.sequence_ops.forward_step(
            x,
            routing_state,
            op_damping,
            pos_coords=pos_coords,
            doc_ids=doc_ids,
            step_cache=step_cache,
            ablate_transitions=ablate_transitions,
            update_balance=update_stats,
            fixed_top_idx=fixed_op_ids,
            has_doc_boundary=has_doc_boundary,
            need_cache=need_cache,
        )

        # Direct and recurrent reads must use the same features and keys.
        source = routing_state if self.aligned is not None else x + dx_seq * scale
        if self.contextual is not None:
            routing_state = self.contextual.fuse(routing_state, source, dr_seq)
        x_for_pool = self.unit_in_norm(source)
        execution = []
        dx_pool, dr_pool, next_unit_damp, unit_ids, _ = self.unit_pool.forward_step(
            x_for_pool,
            routing_state,
            unit_damping,
            ablate_transitions=ablate_transitions,
            update_stats=update_stats,
            slot_overrides=slot_overrides,
            fixed_top_idx=fixed_unit_ids,
            fixed_members=fixed_members, member_trace=execution,
            key_cache=key_cache,
            active_token_mask=active_token_mask,
            precomputed_keys=precomputed_keys,
            packed_weights=packed_weights,
        )

        # Scale steady residual core consistently with active routing depth for clean step extrapolation
        depth_ratio = math.sqrt(float(self.config.n_steps) / max(1.0, float(n_steps_active)))
        residual_input = source if self.config.sequential_residual and self.aligned is None else x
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
    def _flush_pending_ckpt_stats(self) -> None:
        if not self._pending_ckpt_stats:
            self._pending_ckpt_keys = None
            return
        all_keys = self._pending_ckpt_keys
        if all_keys is None:
            all_keys = torch.cat(
                [F.normalize(p.k_in.float(), p=2.0, dim=-1, eps=1e-6) for p in self.unit_pool.pages], dim=0
            )
        n_active = self.unit_pool.active_unit_count()
        for r_det, op_ids, unit_ids in self._pending_ckpt_stats:
            indices = op_ids.reshape(-1)
            op_counts = torch.zeros(self.sequence_ops.n_total, device=op_ids.device)
            op_counts.scatter_add_(0, indices, torch.ones_like(indices, dtype=op_counts.dtype))
            op_rate = op_counts / float(max(1, op_ids.shape[0] * op_ids.shape[1]))
            self.sequence_ops.apply_balance_update(op_rate)
            self.unit_pool._update_balance_and_variance_axes(r_det, unit_ids, all_keys, n_active)
        self._pending_ckpt_stats.clear()
        self._pending_ckpt_keys = None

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
        target_weights: torch.Tensor | None = None,
        halt_loss_weight: float = 0.0,
    ) -> dict[str, Any]:
        """Forward pass through the layerless Self-Routing Graph."""
        if self._pending_ckpt_stats and not torch.is_inference_mode_enabled():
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
        packed_w: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = (
            (packed_step_cache[1], packed_step_cache[2], packed_step_cache[3])
            if packed_step_cache is not None
            else None
        )

        op_damping = torch.zeros((bsz, seq_len, self.sequence_ops.n_total), device=device, dtype=torch.float32)
        unit_damping = torch.zeros((bsz, seq_len, self.unit_pool.total_slots), device=device, dtype=torch.float32)

        n_steps = int(steps_override) if steps_override is not None else int(self.config.n_steps)
        n_steps = max(1, min(n_steps, int(self.config.max_steps)))
        do_stats = self.training if update_stats is None else bool(update_stats)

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

        def advance(delta, accum, step):
            if self.aligned is None:
                return delta, accum
            emission = F.normalize(delta.float(), dim=-1, eps=1e-6)
            if return_hidden and not use_ckpt:
                emissions.append(emission)
            # Component 0 abstains, leaving the ordinary residual logits alone.
            accum = accum + weights[..., step + 1:step + 2] * emission
            if step + 1 == n_steps:
                return emission.to(delta.dtype), accum
            # Isolate propagation from direct readout in the causal audit.
            feedback = torch.zeros_like(emission) if ablate_feedback else emission
            return self.aligned.transition(feedback, basis).to(delta.dtype), accum

        prev_steps_cache: list[dict[str, Any] | None] = (
            kv_cache.get("steps", [None] * n_steps) if kv_cache is not None else [None] * n_steps
        )
        if len(prev_steps_cache) < n_steps:
            prev_steps_cache = list(prev_steps_cache) + [None] * (n_steps - len(prev_steps_cache))
        next_steps_cache: list[dict[str, Any]] = []

        trace_ops: list[torch.Tensor] = []
        trace_units: list[torch.Tensor] = []
        trace_members, trace_probes = [], []
        trace_routes: list[torch.Tensor] = []
        steps_executed = 0

        train_halt = bool(self.training and targets is not None and halt_loss_weight > 0.0 and n_steps >= 3)
        min_halt_step = max(2, n_steps // 2)
        halt_states: list[tuple[torch.Tensor, torch.Tensor]] = []
        mor_active: torch.Tensor | None = None
        mor_steps: torch.Tensor | None = None

        ctx = self.contextual
        use_mor = bool(adaptive_halt and not self.training and self.config.mor_token_exit and ctx is None)
        if use_mor:
            mor_active = torch.ones((bsz, seq_len), device=device, dtype=torch.bool)
            mor_steps = torch.zeros((bsz, seq_len), device=device, dtype=torch.float32)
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

                def _seg_fn(
                    x_in: torch.Tensor,
                    r_in: torch.Tensor,
                    od_in: torch.Tensor,
                    ud_in: torch.Tensor,
                    accum: torch.Tensor,
                    anc_in: torch.Tensor,
                    pk_in: torch.Tensor,
                    ug_in: torch.Tensor,
                    v_in: torch.Tensor,
                    e_in: torch.Tensor,
                    _start: int = start_s,
                    _end: int = end_s,
                    _seen: list[bool] = seen,
                    _routes=saved_routes,
                    _has_packed: bool = (packed_w is not None),
                    _has_e: bool = (packed_w is not None and packed_w[2] is not None),
                ) -> tuple[torch.Tensor, ...]:
                    xc, rc, od, ud = x_in, r_in, od_in, ud_in
                    is_initial_pass = not _seen[0]
                    _seen[0] = True
                    seg_pk = pk_in if _has_packed else None
                    seg_pw = (ug_in, v_in, (e_in if _has_e else None)) if _has_packed else None
                    for offset, step in enumerate(range(_start, _end)):
                        f_op, f_unit, f_member = (None, None, None) if is_initial_pass else _routes[offset]
                        step_keys: list[torch.Tensor] | None = (
                            [] if (is_initial_pass and do_stats and self._pending_ckpt_keys is None) else None
                        )
                        xc, rc_next, od, ud, _, op_ids, unit_ids, dispatch, members, _ = self._run_step(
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
                            fixed_members=f_member,
                            has_doc_boundary=has_doc_boundary,
                            need_cache=False,
                            key_cache=step_keys,
                            x_anchor=(anc_in if self.input_inj_proj is not None else None),
                            step_idx=step,
                            precomputed_keys=seg_pk,
                            packed_weights=seg_pw,
                        )
                        if step_keys:
                            self._pending_ckpt_keys = step_keys[0]
                        if is_initial_pass:
                            _routes.append((op_ids.detach(), unit_ids.detach(), members.detach()))
                            if do_stats:
                                self._pending_ckpt_stats.append((dispatch.detach(), op_ids.detach(), unit_ids.detach()))
                        rc, accum = advance(rc_next, accum, step)
                        if is_initial_pass and train_halt and (step + 1) >= min_halt_step and (step + 1) < n_steps:
                            halt_states.append((xc.detach(), rc.detach()))
                    return xc, rc, od, ud, accum

                anc_arg = x_anchor if x_anchor is not None else x.new_zeros(())
                dummy_t = x.new_zeros(())
                pk_arg = pre_keys if pre_keys is not None else dummy_t
                ug_arg = packed_w[0] if packed_w is not None else dummy_t
                v_arg = packed_w[1] if packed_w is not None else dummy_t
                e_arg = packed_w[2] if (packed_w is not None and packed_w[2] is not None) else dummy_t
                x, routing_state, op_damping, unit_damping, readout = grad_checkpoint(
                    _seg_fn,
                    x,
                    routing_state,
                    op_damping,
                    unit_damping,
                    readout,
                    anc_arg,
                    pk_arg,
                    ug_arg,
                    v_arg,
                    e_arg,
                    use_reentrant=False,
                )
                steps_executed = end_s
        else:
            for s in range(n_steps):
                s_cache = prev_steps_cache[s] if prev_steps_cache[s] is not None else ({} if use_cache else None)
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
                        f_op, f_unit, f_member = _sr[0] if _sr else (None, None, None)
                        step_keys: list[torch.Tensor] | None = (
                            [] if (not _sr and do_stats and self._pending_ckpt_keys is None) else None
                        )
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
                            fixed_members=f_member,
                            has_doc_boundary=has_doc_boundary,
                            need_cache=False,
                            key_cache=step_keys,
                            x_anchor=(anc_in if self.input_inj_proj is not None else None),
                            step_idx=_s,
                        )
                        if step_keys:
                            self._pending_ckpt_keys = step_keys[0]
                        if not _sr:
                            _sr.append((res[5].detach(), res[6].detach(), res[8].detach()))
                        return res

                    anc_arg = x_anchor if x_anchor is not None else x.new_zeros(())
                    x, routing_state, op_damping, unit_damping, new_sc, op_ids, unit_ids, dispatch, members, probes = grad_checkpoint(
                        _one_step, x, routing_state, op_damping, unit_damping, anc_arg, use_reentrant=False
                    )
                else:
                    mor_all_active = (mor_active is None) or bool(mor_active.all().item())
                    x_next, r_next, next_od, next_ud, new_sc, op_ids, unit_ids, dispatch, members, probes = self._run_step(
                        x,
                        routing_state,
                        op_damping,
                        unit_damping,
                        pos_coords,
                        doc_ids,
                        s_cache,
                        n_steps_active=n_steps,
                        ablate_transitions=ablate_transitions,
                        update_stats=do_stats,
                        slot_overrides=slot_overrides,
                        has_doc_boundary=has_doc_boundary,
                        need_cache=use_cache,
                        x_anchor=x_anchor,
                        step_idx=s,
                        active_token_mask=(None if mor_all_active else mor_active),
                        precomputed_keys=pre_keys,
                        packed_weights=packed_w,
                    )
                    if mor_active is not None and not mor_all_active:
                        mask_3d = mor_active.unsqueeze(-1)
                        x = torch.where(mask_3d, x_next, x)
                        routing_state = torch.where(mask_3d, r_next, routing_state)
                        op_damping = torch.where(mask_3d, next_od, op_damping)
                        unit_damping = torch.where(mask_3d, next_ud, unit_damping)
                    else:
                        x, routing_state, op_damping, unit_damping = x_next, r_next, next_od, next_ud
                if do_stats and use_ckpt:
                    self._pending_ckpt_stats.append((dispatch.detach(), op_ids.detach(), unit_ids.detach()))
                if record_trace and return_hidden:
                    trace_routes.append(dispatch.detach().cpu())
                if ctx is None:
                    routing_state, readout = advance(routing_state, readout, s)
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
                    halt_states.append((x.detach(), routing_state.detach()))
                if use_cache:
                    next_steps_cache.append(new_sc)
                if record_trace:
                    trace_ops.append(op_ids.detach().cpu())
                    trace_units.append(unit_ids.detach().cpu())
                    trace_members.append(members.detach().cpu())
                    if probes is not None:
                        trace_probes.append(probes.cpu())

                if adaptive_halt and not self.training and steps_executed >= min_halt_step:
                    h_prob = torch.sigmoid(self.halt_head(torch.cat([x, routing_state], dim=-1)).squeeze(-1))
                    if use_mor and mor_active is not None:
                        mor_active = mor_active & (h_prob < float(self.config.halt_threshold))
                        if not bool(mor_active.any().item()):
                            if use_cache:
                                # Preserve prior deeper-step caches untouched (MoR selective KV skipping).
                                for rem_s in range(s + 1, n_steps):
                                    rem_c = prev_steps_cache[rem_s]
                                    next_steps_cache.append(rem_c if rem_c is not None else {})
                            break
                    elif not use_cache:
                        if float(h_prob.mean().item()) >= float(self.config.halt_threshold):
                            break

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

        logits = self._compute_logits(x)
        if ctx is not None:
            read, weights, forecast, confidence, tail = ctx.read(
                spans, energies, x, doc_ids, prev_ctx[1] if prev_ctx else None,
            )
            logits = self._merge_span_logits(logits, read)
            route_cache = (histories, tail)
        if self.aligned is not None:
            logits = weights[..., :1].to(logits.dtype) * logits + 30 * F.linear(readout, basis).to(logits.dtype)

        loss: torch.Tensor | None = None
        ce_loss: torch.Tensor | None = None
        z_loss: torch.Tensor | None = None
        halt_loss: torch.Tensor | None = None
        if targets is not None:
            flat_logits = logits.reshape(-1, self.vocab_size).float()
            flat_targets = targets.reshape(-1)
            if target_weights is None:
                ce_loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=-100)
                loss = ce_loss
                if self.config.z_loss_weight > 0.0:
                    valid_mask = flat_targets != -100
                    lse = torch.logsumexp(flat_logits, dim=-1)
                    z_loss = (lse.square() * valid_mask).sum() / valid_mask.sum().clamp_min(1)
                    loss = loss + float(self.config.z_loss_weight) * z_loss
                halt_mask = (flat_targets != -100).float()
            else:
                per_tok = F.cross_entropy(flat_logits, flat_targets, ignore_index=-100, reduction="none")
                w_flat = target_weights.reshape(-1).to(dtype=flat_logits.dtype) * (flat_targets != -100).to(
                    dtype=flat_logits.dtype
                )
                ce_loss = (per_tok * w_flat).sum() / w_flat.sum().clamp_min(1.0)
                loss = ce_loss
                if self.config.z_loss_weight > 0.0:
                    valid_mask = w_flat > 0
                    lse = torch.logsumexp(flat_logits, dim=-1)
                    z_loss = (lse.square() * valid_mask).sum() / valid_mask.sum().clamp_min(1)
                    loss = loss + float(self.config.z_loss_weight) * z_loss
                halt_mask = (w_flat > 0).float()

            if train_halt and halt_states:
                with torch.no_grad():
                    final_ce = F.cross_entropy(
                        logits.detach().reshape(-1, self.vocab_size).float(),
                        flat_targets,
                        ignore_index=-100,
                        reduction="none",
                    )
                halt_losses: list[torch.Tensor] = []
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
                loss = loss + float(halt_loss_weight) * halt_loss

        out: dict[str, Any] = {
            "logits": logits,
            "loss": loss,
            "ce_loss": ce_loss,
            "z_loss": z_loss,
            "halt_loss": halt_loss,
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
            out["trace"] = self._summarize_trace(trace_ops, trace_units)
            out["trace"]["member_tensor"] = torch.stack(trace_members)
            if trace_probes:
                out["trace"]["local_probes"] = torch.stack(trace_probes)
            if span_trace:
                out["trace"]["span_unit_tensor"] = torch.stack(span_trace).cpu()
            if trace_routes:
                out["trace"]["route_tensor"] = torch.stack(trace_routes)
                if self.aligned is not None or ctx is not None:
                    out["trace"]["depth_weights"] = weights.detach().cpu()
        return out

    def forward_duplex(
        self,
        user_ids: torch.Tensor,
        assistant_prev_ids: torch.Tensor,
        *,
        user_audio_codes: torch.Tensor | None = None,
        assistant_prev_audio_codes: torch.Tensor | None = None,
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
        """Simultaneous dual-stream full-duplex forward pass (text today, reserved multi-codebook audio)."""
        if self.duplex is None:
            raise RuntimeError("duplex is not enabled on this model; call model.enable_duplex() first")
        fused, activity = self.duplex.fuse_inputs(
            self.tok_emb,
            user_ids,
            assistant_prev_ids,
            user_audio_codes=user_audio_codes,
            assistant_prev_audio_codes=assistant_prev_audio_codes,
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
            control_loss = F.cross_entropy(flat_ctrl, flat_act, weight=action_class_weights, ignore_index=-100)
            term = float(control_loss_weight) * control_loss
            total_loss = term if total_loss is None else (total_loss + term)

        if target_audio_codes is not None and audio_logits is not None:
            per_cb = [
                F.cross_entropy(
                    al.reshape(-1, al.shape[-1]).float(),
                    target_audio_codes[..., c].reshape(-1),
                    ignore_index=-100,
                )
                for c, al in enumerate(audio_logits)
            ]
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
    ) -> dict[str, Any]:
        """Compute reproducible routing topology metrics from recorded step traces."""
        n_steps = len(trace_units)
        if n_steps == 0:
            return {"steps": 0, "revisit_rate": 0.0, "seq_op_paths": [], "unit_paths": []}
        unit_stack = torch.stack(trace_units, dim=0)
        op_stack = torch.stack(trace_ops, dim=0)
        bsz, seq_len = unit_stack.shape[1], unit_stack.shape[2]

        revisits = 0
        total_events = 0
        for b in range(bsz):
            for t in range(seq_len):
                seen_before: set[int] = set()
                prev_step: set[int] = set()
                for s in range(n_steps):
                    cur = set(int(v) for v in unit_stack[s, b, t].tolist())
                    for uid in cur:
                        total_events += 1
                        if uid in seen_before and uid not in prev_step:
                            revisits += 1
                    seen_before.update(prev_step)
                    prev_step = cur

        sample_ops = [op_stack[s, 0, -1].tolist() for s in range(n_steps)]
        sample_units = [unit_stack[s, 0, -1].tolist() for s in range(n_steps)]
        return {
            "steps": n_steps,
            "revisit_rate": revisits / float(max(1, total_events)),
            "unique_seq_ops_used": len(set(op_stack.reshape(-1).tolist())),
            "unique_units_used": len(set(unit_stack.reshape(-1).tolist())),
            "sample_last_token_seq_op_path": sample_ops,
            "sample_last_token_unit_path": sample_units,
            "seq_op_tensor": op_stack,
            "unit_tensor": unit_stack,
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
                count = self.unit_pool.commit_slot_candidate(candidate) if commit else 0
                return dict(wrote=bool(candidate), touched_slots=len(candidate), committed=count,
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
            committed = self.unit_pool.commit_slot_candidate(candidate) if (commit and candidate) else 0
            return {
                "wrote": bool(candidate),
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
        )
        episodic_params = (
            sum(p.numel() for p in self.episodic_memory.parameters()) if self.episodic_memory is not None else 0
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
        )
        pool_rep = self.unit_pool.parameter_report()

        total_params = emb_params + seq_total + res_params + aux_params + pool_rep["pool_total_params"]
        active_unique = emb_params + seq_total + res_params + aux_params + min(
            pool_rep["pool_total_params"], pool_rep["pool_active_all_steps"]
        )
        active_compute = emb_params + (seq_per_call * self.config.n_steps) + res_params + aux_params + pool_rep["pool_active_all_steps"]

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
            "active_compute_params_kind": "nominal_estimate",
            "active_compute_params": active_compute,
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
        payload = {
            "format": "adhara_srg_v4" if len(self.unit_pool.bifurcation_children) else "adhara_srg_v3",
            "num_children": len(self.unit_pool.bifurcation_children),
            "online_write_trained": self.online_write_trained,
            "num_pages": self.unit_pool.num_pages,
            "int8_frozen_pages": [p.is_int8_frozen for p in self.unit_pool.pages],
            "state_dict": self.state_dict(),
        }
        if self.episodic_memory is not None:
            payload["episodic_spans"] = self.episodic_memory.export_spans()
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
        if model.episodic_memory is not None and "episodic_spans" in payload:
            model.episodic_memory.load_spans(payload["episodic_spans"])
        model.unit_pool.bifurcation_children.validate(model.unit_pool)
        model.to(device)
        return model, tok
