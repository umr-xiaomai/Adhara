"""Cross-layer shared paged memory bank and user-only write head for Adhara-EM."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import EMConfig

_MEMORY_LOGIT_SCALE = 12.0


class SharedPagedMemoryBank(nn.Module):
    """Zero-output-at-init global memory pool shared across selected decoder tap layers."""

    def __init__(self, cfg: EMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.hidden_size
        self.n_slots = cfg.memory_slots
        self.n_writable = cfg.writable_slots
        self.top_k = cfg.memory_top_k
        self.key_dim = cfg.memory_key_dim
        self.value_rank = cfg.memory_value_rank
        self.max_span_tokens = cfg.max_span_tokens

        self.q_proj = nn.Linear(self.d_model, self.key_dim, bias=False)
        nn.init.normal_(self.q_proj.weight, std=0.02)
        # Full-sequence token-salience pooler for Layer-40 symmetric span retrieval (zero-init -> uniform mean pool).
        self.query_attn = nn.Linear(self.d_model, 1, bias=True)
        nn.init.zeros_(self.query_attn.weight)
        nn.init.zeros_(self.query_attn.bias)
        self.keys = nn.Parameter(F.normalize(torch.randn(self.n_slots, self.key_dim), dim=-1))
        # Zero-initialized slot values with bias-free value_up keep step-0 output exact 0.0
        # while non-zero layer_scales avoid a 0*0 gradient saddle point during write-head training.
        self.values_down = nn.Parameter(torch.zeros(self.n_slots, self.value_rank))
        self.value_up = nn.Linear(self.value_rank, self.d_model, bias=False)
        nn.init.normal_(self.value_up.weight, std=0.02)
        self.layer_scales = nn.Parameter(torch.full((len(cfg.tap_layers),), 0.1, dtype=torch.float32))
        # Learnable null-sink logit prevents unrelated queries from forcing weight=1.0 onto the sole occupied slot.
        self.null_logit = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))

        writable = torch.zeros(self.n_slots, dtype=torch.bool)
        writable[: self.n_writable] = True
        active = writable.clone()
        occupied = torch.zeros(self.n_slots, dtype=torch.bool)
        betas = torch.ones(self.n_slots, dtype=torch.float32)
        self.register_buffer("writable_mask", writable)
        self.register_buffer("active_mask", active)
        self.register_buffer("slot_occupied", occupied)
        self.register_buffer("slot_betas", betas)
        # Exact token-ID spans keyed by slot ID for lossless verbatim recall without residual hallucination.
        self.slot_spans: dict[int, list[int]] = {}

    def _bank_attention(
        self,
        h: torch.Tensor,
        *,
        top_k: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        valid_mask = self.active_mask & self.slot_occupied
        if not bool(valid_mask.any().item()):
            return None
        flat = h.reshape(-1, self.d_model)
        q_flat = F.normalize(self.q_proj(flat.to(self.q_proj.weight)).float(), dim=-1, eps=1e-6)
        k_norm = F.normalize(self.keys.float(), dim=-1, eps=1e-6)
        raw_cos = q_flat @ k_norm.T
        scores = raw_cos.masked_fill(~valid_mask, -1e9)
        k_req = self.top_k if top_k is None else int(top_k)
        k_eff = min(max(1, k_req), int(valid_mask.sum().item()))
        top_cos, top_idx = torch.topk(scores, k=k_eff, dim=-1)
        top_betas = self.slot_betas.float().index_select(0, top_idx.reshape(-1)).view(-1, k_eff).clamp(min=1e-4, max=1.0)
        scaled = top_cos * _MEMORY_LOGIT_SCALE + torch.log(top_betas)
        null_col = self.null_logit.float().expand(scaled.shape[0], 1)
        weights = F.softmax(torch.cat([scaled, null_col], dim=-1), dim=-1)[:, :-1]
        return top_idx, weights, top_cos

    def encode_query_seq(
        self,
        h_seq: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attention-pool a full query sequence (B, T, D) into a normalized (B, key_dim) retrieval vector."""
        logits = self.query_attn(h_seq.to(self.query_attn.weight)).squeeze(-1).float()
        if token_mask is not None:
            valid = token_mask.to(device=logits.device, dtype=torch.bool)
            logits = logits.masked_fill(~valid, -1e9)
        w = F.softmax(logits, dim=-1).unsqueeze(-1)
        pooled = (w * h_seq.to(device=logits.device, dtype=torch.float32)).sum(dim=1)
        return F.normalize(self.q_proj(pooled.to(self.q_proj.weight)).float(), dim=-1, eps=1e-6)

    @torch.no_grad()
    def query_slots_from_vector(
        self,
        q_vec: torch.Tensor,
        *,
        top_k: int | None = None,
    ) -> list[tuple[int, float, float]]:
        """Return [(slot_id, weight, cosine)] given a pre-normalized query vector (..., key_dim)."""
        valid_mask = self.active_mask & self.slot_occupied
        if not bool(valid_mask.any().item()):
            return []
        q_flat = F.normalize(q_vec.reshape(1, self.key_dim).to(self.keys.device, dtype=torch.float32), dim=-1, eps=1e-6)
        k_norm = F.normalize(self.keys.float(), dim=-1, eps=1e-6)
        raw_cos = q_flat @ k_norm.T
        scores = raw_cos.masked_fill(~valid_mask, -1e9)
        k_req = self.top_k if top_k is None else int(top_k)
        k_eff = min(max(1, k_req), int(valid_mask.sum().item()))
        top_cos, top_idx = torch.topk(scores, k=k_eff, dim=-1)
        top_betas = self.slot_betas.float().index_select(0, top_idx.reshape(-1)).view(1, k_eff).clamp(min=1e-4, max=1.0)
        scaled = top_cos * _MEMORY_LOGIT_SCALE + torch.log(top_betas)
        null_col = self.null_logit.float().expand(1, 1)
        weights = F.softmax(torch.cat([scaled, null_col], dim=-1), dim=-1)[:, :-1]
        return [
            (int(idx_t), float(w_t), float(c_t))
            for idx_t, w_t, c_t in zip(top_idx[0].tolist(), weights[0].tolist(), top_cos[0].tolist())
        ]

    @staticmethod
    def _token_features(token_ids: list[int]) -> set[tuple[int, ...]]:
        """Build unigram + adjacent bigram token-ID features without requiring a tokenizer."""
        feats: set[tuple[int, ...]] = {(int(t),) for t in token_ids}
        for i in range(len(token_ids) - 1):
            feats.add((int(token_ids[i]), int(token_ids[i + 1])))
        return feats

    def _lexical_overlap_scores(self, query_token_ids: list[int], candidate_sids: list[int]) -> dict[int, float]:
        """Compute IDF-weighted token/bigram overlap in [0, 1] over stored integer slot_spans."""
        if not query_token_ids or not candidate_sids or not self.slot_spans:
            return {}
        q_feats = self._token_features(query_token_ids)
        if not q_feats:
            return {}
        n_docs = len(self.slot_spans)
        df: dict[tuple[int, ...], int] = {f: 0 for f in q_feats}
        cand_feats: dict[int, set[tuple[int, ...]]] = {}
        cand_set = set(candidate_sids)
        for sid, span in self.slot_spans.items():
            s_feats = self._token_features(span)
            hit = q_feats & s_feats
            for f in hit:
                df[f] += 1
            if sid in cand_set:
                cand_feats[sid] = hit
        idf = {f: math.log(1.0 + (n_docs - c + 0.5) / (c + 0.5)) for f, c in df.items()}
        denom = sum(idf.values())
        if denom <= 1e-8:
            return {}
        return {sid: sum(idf[f] for f in cand_feats.get(sid, ())) / denom for sid in candidate_sids}

    @torch.no_grad()
    def retrieve_from_vector(
        self,
        q_vec: torch.Tensor,
        *,
        query_token_ids: list[int] | None = None,
        top_k: int | None = None,
        min_weight: float | None = None,
        min_cosine: float | None = None,
    ) -> list[dict[str, object]]:
        """Retrieve ranked verbatim spans with optional coarse-to-fine neural-gated lexical rerank."""
        k_req = self.top_k if top_k is None else int(top_k)
        w_thr = self.cfg.span_retrieve_min_weight if min_weight is None else float(min_weight)
        c_thr = self.cfg.span_retrieve_min_cosine if min_cosine is None else float(min_cosine)
        lex_alpha = float(self.cfg.span_hybrid_lexical_weight)
        k_cand = max(k_req, int(self.cfg.span_candidate_top_k))

        # Preserve exact legacy pure-neural behavior when coarse window and lexical bonus are disabled.
        if lex_alpha <= 0.0 and k_cand <= k_req:
            ranked_legacy: list[dict[str, object]] = []
            for sid, w, cos in self.query_slots_from_vector(q_vec, top_k=k_req):
                if sid not in self.slot_spans:
                    continue
                if w >= w_thr and cos >= c_thr:
                    ranked_legacy.append(
                        {
                            "slot_id": sid,
                            "weight": w,
                            "cosine": cos,
                            "token_ids": list(self.slot_spans[sid]),
                        }
                    )
            ranked_legacy.sort(key=lambda item: (float(item["weight"]), float(item["cosine"])), reverse=True)
            return ranked_legacy[: max(1, k_req)]

        # Coarse-to-fine high-density retrieval: allow a slightly softer neural pre-floor when lexical rerank
        # is active so exact entity tokens (e.g. colloquial paraphrases) are not dropped before IDF scoring,
        # while still gating the final hybrid score against c_thr and w_thr.
        pre_floor = min(c_thr, max(0.05, c_thr - 0.5 * lex_alpha)) if lex_alpha > 0.0 else c_thr
        raw_cands = [
            (sid, cos)
            for sid, _w, cos in self.query_slots_from_vector(q_vec, top_k=k_cand)
            if sid in self.slot_spans and cos >= pre_floor
        ]
        if not raw_cands:
            return []

        lex_map = (
            self._lexical_overlap_scores(query_token_ids, [sid for sid, _ in raw_cands])
            if (lex_alpha > 0.0 and query_token_ids)
            else {}
        )
        scored = []
        for sid, cos in raw_cands:
            lex = float(lex_map.get(sid, 0.0))
            eff_cos = cos + lex_alpha * lex
            if eff_cos >= c_thr:
                scored.append((eff_cos, cos, lex, sid))
        if not scored:
            return []
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        top_scored = scored[: max(1, k_req)]

        # Compute final null-sink softmax over the top-K reranked candidates (prevents high-N dilution).
        null_val = float(self.null_logit.detach().float().item())
        logits_list = []
        for eff_cos, _cos, _lex, sid in top_scored:
            beta_s = max(1e-4, min(1.0, float(self.slot_betas[sid].detach().float().item())))
            logits_list.append(eff_cos * _MEMORY_LOGIT_SCALE + math.log(beta_s))
        logits_t = torch.tensor(logits_list + [null_val], dtype=torch.float32)
        weights = F.softmax(logits_t, dim=-1)[:-1].tolist()

        results: list[dict[str, object]] = []
        for (eff_cos, cos, lex, sid), w in zip(top_scored, weights):
            if w >= w_thr:
                results.append(
                    {
                        "slot_id": sid,
                        "weight": float(w),
                        "cosine": float(cos),
                        "lexical": float(lex),
                        "hybrid_score": float(eff_cos),
                        "token_ids": list(self.slot_spans[sid]),
                    }
                )
        results.sort(key=lambda item: (float(item["weight"]), float(item["cosine"])), reverse=True)
        return results[: max(1, k_req)]

    @torch.no_grad()
    def query_slots(
        self,
        h_last: torch.Tensor,
        *,
        top_k: int | None = None,
    ) -> list[tuple[int, float, float]]:
        """Return [(slot_id, weight, cosine)] for a single query state vector (..., d_model)."""
        attn = self._bank_attention(h_last.reshape(1, self.d_model), top_k=top_k)
        if attn is None:
            return []
        top_idx, weights, top_cos = attn
        out: list[tuple[int, float, float]] = []
        for idx_t, w_t, c_t in zip(top_idx[0].tolist(), weights[0].tolist(), top_cos[0].tolist()):
            out.append((int(idx_t), float(w_t), float(c_t)))
        return out

    def read(
        self,
        h: torch.Tensor,
        tap_idx: int,
        *,
        slot_overrides: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        scale = self.layer_scales[tap_idx]
        if slot_overrides is None:
            if float(scale.detach().abs().item()) == 0.0:
                return torch.zeros_like(h)
            attn = self._bank_attention(h)
            if attn is None:
                return torch.zeros_like(h)
            top_idx, weights, _ = attn
            k_eff = top_idx.shape[-1]
            vals = self.values_down.float().index_select(0, top_idx.reshape(-1)).view(-1, k_eff, self.value_rank)
            pooled = (weights.unsqueeze(-1) * vals).sum(dim=1)
            delta = self.value_up(pooled.to(self.value_up.weight)).float() * scale.float()
            return delta.view(h.shape).to(h)

        # Differentiable training path: read exclusively from slot_overrides with exact inference parity.
        ov_keys, ov_vals, ov_betas = slot_overrides
        orig_shape = h.shape
        bsz = h.shape[0]
        flat = h.reshape(-1, self.d_model)
        q_flat = F.normalize(self.q_proj(flat.to(self.q_proj.weight)).float(), dim=-1, eps=1e-6)
        q_b = q_flat.view(bsz, -1, self.key_dim)
        ok = F.normalize(ov_keys.to(q_flat), dim=-1, eps=1e-6)
        ov = ov_vals.to(q_flat)
        ob = ov_betas.to(q_flat).clamp(min=1e-4, max=1.0)
        if ok.shape[0] == 1 and bsz > 1:
            ok = ok.expand(bsz, -1, -1)
            ov = ov.expand(bsz, -1, -1)
            ob = ob.expand(bsz, -1)
        ov_logits = torch.einsum("btk,bmk->btm", q_b, ok) * _MEMORY_LOGIT_SCALE + torch.log(ob).unsqueeze(1)
        null_col = self.null_logit.float().expand(bsz, q_b.shape[1], 1)
        ov_w = F.softmax(torch.cat([ov_logits, null_col], dim=-1), dim=-1)[..., :-1]
        eff_vals = ov * ob.unsqueeze(-1)
        ov_pooled = torch.einsum("btm,bmr->btr", ov_w, eff_vals)
        ov_delta = self.value_up(ov_pooled.to(self.value_up.weight)).float() * scale.float()
        return ov_delta.view(orig_shape).to(h)

    @torch.no_grad()
    def commit_candidate(
        self,
        candidate: dict[int, tuple[torch.Tensor, ...]],
        *,
        span_token_ids: list[int] | None = None,
    ) -> int:
        written = 0
        span = [int(t) for t in span_token_ids[: self.max_span_tokens]] if span_token_ids else None
        for slot_id, payload in candidate.items():
            sid = int(slot_id)
            if not (0 <= sid < self.n_writable):
                continue
            key, val = payload[0], payload[1]
            beta = float(payload[2]) if len(payload) >= 3 else 1.0
            self.keys[sid].copy_(F.normalize(key.float(), dim=-1, eps=1e-6).to(self.keys.dtype))
            self.values_down[sid].copy_(val.to(device=self.values_down.device, dtype=self.values_down.dtype))
            self.slot_betas[sid] = max(1e-4, min(1.0, beta))
            self.active_mask[sid] = True
            self.slot_occupied[sid] = True
            if span:
                self.slot_spans[sid] = list(span)
            written += 1
        return written

    @torch.no_grad()
    def clear_writable_slots(self) -> None:
        self.values_down[: self.n_writable].zero_()
        self.slot_occupied[: self.n_writable] = False
        self.slot_betas[: self.n_writable].fill_(1.0)
        for sid in list(self.slot_spans):
            if sid < self.n_writable:
                self.slot_spans.pop(sid, None)

    @torch.no_grad()
    def consolidate_to_locked(self) -> int:
        """Promote occupied writable slots into free locked slots and clear transient slots."""
        occ_ids = torch.nonzero(self.slot_occupied[: self.n_writable], as_tuple=False).squeeze(-1).tolist()
        if not occ_ids:
            return 0
        free_locked = torch.nonzero((~self.writable_mask) & (~self.slot_occupied), as_tuple=False).squeeze(-1).tolist()
        moved = 0
        for src_id, dst_id in zip(occ_ids, free_locked):
            self.keys[dst_id].copy_(self.keys[src_id])
            self.values_down[dst_id].copy_(self.values_down[src_id])
            self.slot_betas[dst_id] = self.slot_betas[src_id]
            self.active_mask[dst_id] = True
            self.slot_occupied[dst_id] = True
            if src_id in self.slot_spans:
                self.slot_spans[dst_id] = self.slot_spans.pop(src_id)
            self.values_down[src_id].zero_()
            self.slot_occupied[src_id] = False
            self.slot_betas[src_id] = 1.0
            moved += 1
        return moved


class EMOnlineWriteHead(nn.Module):
    """End-conditioned multi-slot write head with explicit background sink slot (m=0)."""

    def __init__(self, cfg: EMConfig) -> None:
        super().__init__()
        self.d_model = cfg.hidden_size
        self.n_slots = cfg.write_slots
        self.slot_dim = cfg.write_slot_dim
        self.key_dim = cfg.memory_key_dim
        self.value_rank = cfg.memory_value_rank

        self.in_norm = nn.LayerNorm(self.d_model)
        self.token_key = nn.Linear(self.d_model, self.slot_dim, bias=False)
        self.end_cond = nn.Linear(self.d_model, self.slot_dim, bias=True)
        self.slot_base = nn.Parameter(torch.randn(self.n_slots + 1, self.slot_dim) * 0.1)
        self.slot_mod = nn.Parameter(torch.randn(self.n_slots + 1, self.slot_dim) * 0.1)

        bottleneck = max(32, min(512, self.d_model // 4))
        self.trunk = nn.Sequential(nn.Linear(self.d_model * 2 + 1, bottleneck), nn.SiLU())
        self.key_proj = nn.Linear(bottleneck, self.key_dim, bias=False)
        self.val_proj = nn.Linear(bottleneck, self.value_rank, bias=False)
        # Direct linear skip carries fine-grained novel proper-noun identity from token-attended states.
        self.val_skip = nn.Linear(self.d_model, self.value_rank, bias=False)
        nn.init.normal_(self.val_skip.weight, std=0.02)
        self.beta_proj = nn.Linear(bottleneck, 1, bias=True)
        nn.init.constant_(self.beta_proj.bias, -1.0)
        # Dual-gate head separating explicit corrections/updates from brand-new same-topic facts.
        self.update_proj = nn.Linear(bottleneck, 1, bias=True)
        nn.init.zeros_(self.update_proj.weight)
        nn.init.constant_(self.update_proj.bias, -1.0)

    def propose(self, h_seq: torch.Tensor, token_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        bsz, seq_len, _ = h_seq.shape
        h_n = self.in_norm(h_seq.to(self.in_norm.weight))
        valid = (
            torch.ones((bsz, seq_len), device=h_n.device, dtype=torch.bool)
            if token_mask is None
            else token_mask.to(device=h_n.device, dtype=torch.bool)
        )
        lengths = valid.long().sum(dim=1).clamp(min=1) - 1
        end_idx = lengths.view(bsz, 1, 1).expand(bsz, 1, self.d_model)
        h_end = torch.gather(h_n, dim=1, index=end_idx).squeeze(1)

        a_t = self.token_key(h_n)
        c_end = torch.tanh(self.end_cond(h_end))
        q_m = self.slot_base.unsqueeze(0) + self.slot_mod.unsqueeze(0) * c_end.unsqueeze(1)
        logits = torch.einsum("bmd,btd->bmt", q_m, a_t) / math.sqrt(float(self.slot_dim))
        attn = F.softmax(logits, dim=1) * valid.unsqueeze(1).to(logits.dtype)

        attn_fg = attn[:, 1:, :]
        mass = attn_fg.sum(dim=-1)
        valid_len = valid.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        mass_ratio = (mass / valid_len).unsqueeze(-1)
        slot_x = torch.einsum("bmt,btd->bmd", attn_fg, h_n) / (mass.unsqueeze(-1) + 1e-6)
        h_end_exp = h_end.unsqueeze(1).expand(bsz, self.n_slots, self.d_model)
        feats = self.trunk(torch.cat([slot_x, h_end_exp, mass_ratio.to(slot_x.dtype)], dim=-1))

        slot_keys = F.normalize(self.key_proj(feats).float(), dim=-1, eps=1e-6)
        slot_values = (self.val_proj(feats) + self.val_skip(slot_x)).float()
        slot_betas = torch.sigmoid(self.beta_proj(feats).squeeze(-1).float()) * torch.clamp(mass.float(), max=1.0)
        slot_updates = torch.sigmoid(self.update_proj(feats).squeeze(-1).float())
        bg_mass = attn[:, 0, :].sum(dim=-1).float() / valid_len.squeeze(-1)
        return {
            "slot_keys": slot_keys,
            "slot_values": slot_values,
            "slot_betas": slot_betas,
            "slot_updates": slot_updates,
            "background_mass": bg_mass,
        }

    @torch.no_grad()
    def build_candidate(
        self,
        proposals: dict[str, torch.Tensor],
        bank: SharedPagedMemoryBank,
        *,
        threshold: float,
        overwrite_cosine: float | None = None,
        new_fact_overwrite_cosine: float | None = None,
        update_threshold: float | None = None,
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor, float]]:
        keys = proposals["slot_keys"][0]
        vals = proposals["slot_values"][0]
        betas = proposals["slot_betas"][0]
        updates = proposals["slot_updates"][0] if "slot_updates" in proposals else None
        overwrite_thr = bank.cfg.overwrite_cosine_threshold if overwrite_cosine is None else float(overwrite_cosine)
        new_fact_thr = (
            bank.cfg.new_fact_overwrite_cosine
            if new_fact_overwrite_cosine is None
            else float(new_fact_overwrite_cosine)
        )
        upd_thr = bank.cfg.update_gate_threshold if update_threshold is None else float(update_threshold)
        occ_mask = bank.slot_occupied[: bank.n_writable].clone()
        same_turn_mask = torch.zeros_like(occ_mask)
        w_keys = F.normalize(bank.keys[: bank.n_writable].float(), dim=-1, eps=1e-6)
        candidate: dict[int, tuple[torch.Tensor, torch.Tensor, float]] = {}
        for m in range(keys.shape[0]):
            beta_m = float(betas[m].item())
            if beta_m < threshold:
                continue
            upd_m = float(updates[m].item()) if updates is not None else 1.0
            eff_overwrite_thr = overwrite_thr if upd_m >= upd_thr else new_fact_thr
            k_m = keys[m].to(w_keys.device)
            chosen: int | None = None
            prior_occ = occ_mask & (~same_turn_mask)
            if bool(prior_occ.any().item()):
                cos = (w_keys @ k_m).masked_fill(~prior_occ, -2.0)
                best_idx = int(cos.argmax().item())
                if float(cos[best_idx].item()) > eff_overwrite_thr:
                    chosen = best_idx
            if chosen is None:
                free = torch.nonzero(~occ_mask, as_tuple=False).squeeze(-1)
                if free.numel() > 0:
                    chosen = int(free[0].item())
                else:
                    avail = ~same_turn_mask
                    chosen = int((w_keys @ k_m).masked_fill(~avail, 2.0).argmin().item())
            occ_mask[chosen] = True
            same_turn_mask[chosen] = True
            w_keys[chosen].copy_(k_m)
            # Store exact beta alongside scaled value for bit-consistent train/inference parity.
            candidate[chosen] = (keys[m].detach().clone(), (vals[m] * betas[m]).detach().clone(), beta_m)
        return candidate
