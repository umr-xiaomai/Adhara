"""Offline consolidation, targeted Subspace Split Expansion override, and atomic RetentionGuard.

Operates strictly inside Adhara-SRG's single unified PagedUnitPool:
1. Locates divergent locked units and touched writable slots from dialogue updates.
2. Applies targeted Subspace Split Expansion (SSE) on conflicting locked units so
   newly split children capture corrected subspaces while parents remain frozen to
   protect untouched neighboring facts.
3. Runs sparse per-unit masked consolidation (exact 0.0 gradient mask on all non-target
   units), promotes validated writable slots in place (lock_factor -> 1.0), and
   replenishes fresh writable slots.
4. Enforces an atomic RetentionGuard: rolls back all parameters and pages bit-for-bit
   if holdout retention loss regresses beyond threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .config import PAD_ID
from .model import AdharaSRG
from .unit_pool import UnitPage


@dataclass
class ConsolidationReport:
    accepted: bool
    reason: str
    pre_correction_loss: float
    post_correction_loss: float
    pre_retention_loss: float
    post_retention_loss: float
    retention_delta: float
    split_children: list[int]
    promoted_slots: list[int]
    replenished_slots: list[int]
    recycled_units: int
    num_pages_after: int
    divergence_kl: float


def _sequence_loss(
    model: AdharaSRG,
    pairs: list[tuple[list[int], list[int]]],
    device: torch.device,
) -> torch.Tensor:
    """Batched padded cross-entropy over target answer spans only (prompt & pad masked -100)."""
    valid_items: list[tuple[list[int], int, list[int]]] = []
    for prompt_ids, answer_ids in pairs:
        if not answer_ids:
            continue
        full = list(prompt_ids) + list(answer_ids)
        if len(full) < 2:
            continue
        valid_items.append((full, max(0, len(prompt_ids) - 1), list(answer_ids)))
    if not valid_items:
        return torch.zeros((), device=device, dtype=torch.float32)

    bsz = len(valid_items)
    max_in = max(len(full) - 1 for full, _, _ in valid_items)
    inp = torch.full((bsz, max_in), PAD_ID, device=device, dtype=torch.long)
    tgt = torch.full((bsz, max_in), -100, device=device, dtype=torch.long)
    for b, (full, ans_start, ans_ids) in enumerate(valid_items):
        seq_in = full[:-1]
        inp[b, : len(seq_in)] = torch.tensor(seq_in, device=device, dtype=torch.long)
        for off, tok in enumerate(ans_ids):
            pos = ans_start + off
            if 0 <= pos < max_in:
                tgt[b, pos] = int(tok)

    out = model(inp, targets=tgt, update_stats=False, use_cache=False)
    ce = out["ce_loss"]
    return ce if ce is not None else torch.zeros((), device=device, dtype=torch.float32)


@torch.no_grad()
def _eval_sequence_loss(
    model: AdharaSRG,
    pairs: list[tuple[list[int], list[int]]],
    device: torch.device,
) -> float:
    was_training = model.training
    model.eval()
    val = float(_sequence_loss(model, pairs, device).item())
    if was_training:
        model.train()
    return val


class OfflineConsolidator:
    """Atomic guarded offline consolidation inside Adhara-SRG's unified PagedUnitPool."""

    def __init__(
        self,
        *,
        lr: float = 1e-2,
        steps: int = 90,
        target_correction_loss: float = 0.05,
        retention_weight: float = 0.5,
        max_retention_degradation: float = 0.08,
        split_top_locked: int | None = None,
        child_bias_boost: float = 0.25,
        enable_recycling: bool = False,
    ) -> None:
        self.lr = float(lr)
        self.steps = int(steps)
        self.target_correction_loss = float(target_correction_loss)
        self.retention_weight = float(retention_weight)
        self.max_retention_degradation = float(max_retention_degradation)
        self.split_top_locked = None if split_top_locked is None else max(0, int(split_top_locked))
        self.child_bias_boost = float(child_bias_boost)
        self.enable_recycling = bool(enable_recycling)

    @staticmethod
    def _capture_full_snapshot(model: AdharaSRG) -> dict[str, Any]:
        return {
            "num_pages": model.unit_pool.num_pages,
            "int8_frozen_pages": [p.is_int8_frozen for p in model.unit_pool.pages],
            "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        }

    @staticmethod
    def _restore_full_snapshot(model: AdharaSRG, snap: dict[str, Any]) -> None:
        device = model.tok_emb.weight.device
        dtype = model.tok_emb.weight.dtype
        cfg = model.config
        target_pages = int(snap["num_pages"])
        while len(model.unit_pool.pages) > target_pages:
            model.unit_pool.pages.pop(-1)
        while len(model.unit_pool.pages) < target_pages:
            model.unit_pool.pages.append(
                UnitPage(
                    cfg.page_size,
                    cfg.d_model,
                    cfg.d_routing,
                    cfg.unit_rank,
                    cfg.n_steps,
                    active_count=0,
                    writable_count=0,
                ).to(device=device, dtype=dtype)
            )
        for page, is_frozen in zip(model.unit_pool.pages, snap["int8_frozen_pages"]):
            if is_frozen and not page.is_int8_frozen:
                page.freeze_page_int8()
            elif not is_frozen and page.is_int8_frozen:
                page.unfreeze_page(dtype=dtype)
        model.load_state_dict({k: v.to(device=device) for k, v in snap["state_dict"].items()}, strict=True)

    @torch.no_grad()
    def _locate_active_units_and_divergence(
        self,
        model: AdharaSRG,
        correction_pairs: list[tuple[list[int], list[int]]],
        baseline_slot_snap: dict[int, dict[str, torch.Tensor]] | None,
        device: torch.device,
    ) -> tuple[list[int], list[int], float, dict[int, torch.Tensor]]:
        was_training = model.training
        model.eval()
        pool = model.unit_pool
        total_slots = pool.total_slots
        hit_counts = torch.zeros(total_slots, dtype=torch.long)
        route_sums = torch.zeros((total_slots, model.d_routing), dtype=torch.float32)
        cur_logits_list: list[torch.Tensor] = []

        for prompt_ids, answer_ids in correction_pairs:
            if not prompt_ids:
                continue
            full_in = list(prompt_ids) + (list(answer_ids[:-1]) if len(answer_ids) > 1 else [])
            inp = torch.tensor([full_in], device=device, dtype=torch.long)
            out = model(inp, record_trace=True, return_hidden=True, update_stats=False, use_cache=False)
            ans_pos = max(0, len(prompt_ids) - 1)
            cur_logits_list.append(out["logits"][:, ans_pos, :].float())

            # Focus hit counting & per-unit steering on the answer-generation token span
            r_span = out["routing_state"][0, ans_pos:, :].detach().cpu().float()  # (T_ans, d_r)
            unit_span = out["trace"]["unit_tensor"][:, 0, ans_pos:, :]  # (S, T_ans, K)
            for s_idx in range(unit_span.shape[0]):
                for t_idx in range(unit_span.shape[1]):
                    rv = r_span[t_idx]
                    for uid in unit_span[s_idx, t_idx].tolist():
                        if 0 <= uid < total_slots:
                            hit_counts[uid] += 1
                            route_sums[uid] += rv

        per_unit_steer: dict[int, torch.Tensor] = {}
        for uid in torch.nonzero(hit_counts > 0, as_tuple=False).squeeze(-1).tolist():
            per_unit_steer[uid] = F.normalize(route_sums[uid], p=2.0, dim=-1, eps=1e-6)

        divergence_kl = 0.0
        if baseline_slot_snap is not None and cur_logits_list:
            cur_snap = pool.snapshot_writable_slots()
            pool.restore_writable_slots(baseline_slot_snap)
            kls: list[float] = []
            for idx, (prompt_ids, _) in enumerate(correction_pairs):
                if not prompt_ids or idx >= len(cur_logits_list):
                    continue
                inp = torch.tensor([prompt_ids], device=device, dtype=torch.long)
                base_logits = model(inp, update_stats=False, use_cache=False)["logits"][:, -1, :].float()
                p_cur = F.softmax(cur_logits_list[idx], dim=-1)
                log_p_cur = F.log_softmax(cur_logits_list[idx], dim=-1)
                log_p_base = F.log_softmax(base_logits, dim=-1)
                kls.append(float((p_cur * (log_p_cur - log_p_base)).sum(dim=-1).mean().item()))
            pool.restore_writable_slots(cur_snap)
            if kls:
                divergence_kl = sum(kls) / len(kls)

        writable_hits: list[tuple[int, int]] = []
        locked_hits: list[tuple[int, int]] = []
        for p_idx, page in enumerate(pool.pages):
            for l_idx in range(pool.page_size):
                gid = p_idx * pool.page_size + l_idx
                cnt = int(hit_counts[gid].item())
                if cnt <= 0 or not bool(page.active_mask[l_idx].item()):
                    continue
                if bool(page.writable_mask[l_idx].item()):
                    writable_hits.append((cnt, gid))
                else:
                    locked_hits.append((cnt, gid))

        writable_hits.sort(key=lambda t: t[0], reverse=True)
        locked_hits.sort(key=lambda t: t[0], reverse=True)

        if was_training:
            model.train()
        return [g for _, g in writable_hits], [g for _, g in locked_hits], divergence_kl, per_unit_steer

    def consolidate(
        self,
        model: AdharaSRG,
        correction_pairs: list[tuple[list[int], list[int]]],
        *,
        retention_pairs: list[tuple[list[int], list[int]]] | None = None,
        baseline_slot_snap: dict[int, dict[str, torch.Tensor]] | None = None,
        touched_slot_ids: list[int] | None = None,
        promote_slots: bool = True,
        replenish_slots: bool = True,
    ) -> ConsolidationReport:
        """Run guarded offline consolidation with targeted SSE override and in-place slot promotion."""
        device = model.tok_emb.weight.device
        retention = list(retention_pairs or [])

        pre_corr = _eval_sequence_loss(model, correction_pairs, device)
        pre_ret = _eval_sequence_loss(model, retention, device) if retention else 0.0

        if not correction_pairs:
            return ConsolidationReport(
                accepted=True,
                reason="no_correction_samples",
                pre_correction_loss=pre_corr,
                post_correction_loss=pre_corr,
                pre_retention_loss=pre_ret,
                post_retention_loss=pre_ret,
                retention_delta=0.0,
                split_children=[],
                promoted_slots=[],
                replenished_slots=[],
                recycled_units=0,
                num_pages_after=model.unit_pool.num_pages,
                divergence_kl=0.0,
            )

        full_snap = self._capture_full_snapshot(model)
        detected_writable, conflicting_locked, div_kl, target_route = self._locate_active_units_and_divergence(
            model,
            correction_pairs,
            baseline_slot_snap,
            device,
        )

        target_writable = list(dict.fromkeys([*(touched_slot_ids or []), *detected_writable]))
        if not target_writable:
            all_w = model.unit_pool.writable_slot_ids().tolist()
            target_writable = all_w[: min(4, len(all_w))]

        # Promote target writable slots INTO the locked pool BEFORE sparse optimization so they
        # compete directly against locked units during consolidation (eliminates post-promotion shift).
        promo_info: dict[str, Any] = {"promoted": [], "replenished": []}
        if promote_slots and target_writable:
            promo_info = model.unit_pool.promote_slots(target_writable, replenish=replenish_slots)

        # Temporarily mute remaining writable slots during offline consolidation so promoted & SSE
        # locked units MUST solve the corrected tasks independently (zero resurfacing when cleared).
        remaining_writable_snap = model.unit_pool.snapshot_writable_slots()
        with torch.no_grad():
            for w_gid in remaining_writable_snap:
                wp_i, wl_i = divmod(w_gid, model.unit_pool.page_size)
                w_pg = model.unit_pool.pages[wp_i]
                if not w_pg.is_int8_frozen and w_pg.V is not None and w_pg.E is not None:
                    w_pg.V.data[wl_i].zero_()
                    w_pg.E.data[wl_i].zero_()

        # Adaptive majority split coverage: split ~2/3 of active locked Top-K seats on the
        # conflicting trajectory so newly spawned children hold majority vote over overfitted
        # old memories while frozen parents continue protecting untouched neighboring knowledge.
        n_to_split = (
            max(4, (model.unit_pool.top_k * 2 + 2) // 3)
            if self.split_top_locked is None
            else int(self.split_top_locked)
        )
        split_children: list[int] = []
        if n_to_split > 0 and conflicting_locked:
            to_split = conflicting_locked[:n_to_split]
            split_pairs = model.unit_pool.split_expand(
                to_split,
                target_writable=False,
                increment_parent_lock=0.5,
                steer_direction=target_route,
            )
            split_children = [child for _, child in split_pairs]
            if self.child_bias_boost > 0.0 and split_children:
                with torch.no_grad():
                    for c_gid in split_children:
                        cp, cl = divmod(c_gid, model.unit_pool.page_size)
                        model.unit_pool.pages[cp].balance_bias[cl] += self.child_bias_boost

        editable_ids = sorted(set(target_writable + split_children))

        saved_req_grad = {name: p.requires_grad for name, p in model.named_parameters()}
        for p in model.parameters():
            p.requires_grad_(False)

        page_to_locals: dict[int, list[int]] = {}
        for gid in editable_ids:
            p_idx, l_idx = divmod(gid, model.unit_pool.page_size)
            page = model.unit_pool.pages[p_idx]
            if not page.is_int8_frozen:
                page_to_locals.setdefault(p_idx, []).append(l_idx)

        hooks: list[Any] = []
        opt_params: list[torch.nn.Parameter] = []
        for p_idx, locals_list in page_to_locals.items():
            page = model.unit_pool.pages[p_idx]
            mask_1d = torch.zeros(page.page_size, device=device, dtype=torch.float32)
            mask_1d[locals_list] = 1.0
            for pname in ("k_in", "U", "G", "V", "E"):
                param = getattr(page, pname, None)
                if param is None:
                    continue
                param.requires_grad_(True)
                opt_params.append(param)
                shape = [page.page_size] + [1] * (param.dim() - 1)
                m_view = mask_1d.view(*shape).to(dtype=param.dtype)

                def _mask_hook(grad: torch.Tensor, _m: torch.Tensor = m_view) -> torch.Tensor:
                    return grad * _m

                hooks.append(param.register_hook(_mask_hook))

        was_training = model.training
        try:
            if opt_params and self.steps > 0:
                model.train()
                optimizer = torch.optim.AdamW(opt_params, lr=self.lr, weight_decay=0.0)
                for _ in range(self.steps):
                    optimizer.zero_grad(set_to_none=True)
                    loss_corr = _sequence_loss(model, correction_pairs, device)
                    if retention and self.retention_weight > 0.0:
                        loss_ret = _sequence_loss(model, retention, device)
                        total_loss = loss_corr + self.retention_weight * loss_ret
                    else:
                        total_loss = loss_corr
                    if torch.isfinite(total_loss) and total_loss.requires_grad:
                        total_loss.backward()
                        torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                        optimizer.step()
                    if self.target_correction_loss > 0.0 and float(loss_corr.detach().item()) <= self.target_correction_loss:
                        break
        finally:
            for h in hooks:
                h.remove()
            for name, p in model.named_parameters():
                if name in saved_req_grad:
                    p.requires_grad_(saved_req_grad[name])
                else:
                    p.requires_grad_(True)
            if not was_training:
                model.eval()

        # Restore muted remaining writable slots after verifying locked-pool independence
        post_corr = _eval_sequence_loss(model, correction_pairs, device)
        post_ret = _eval_sequence_loss(model, retention, device) if retention else 0.0
        model.unit_pool.restore_writable_slots(remaining_writable_snap)
        ret_delta = post_ret - pre_ret

        if not (torch.isfinite(torch.tensor(post_corr)) and torch.isfinite(torch.tensor(post_ret))):
            self._restore_full_snapshot(model, full_snap)
            return ConsolidationReport(
                accepted=False,
                reason="non_finite_loss_rollback",
                pre_correction_loss=pre_corr,
                post_correction_loss=pre_corr,
                pre_retention_loss=pre_ret,
                post_retention_loss=pre_ret,
                retention_delta=0.0,
                split_children=[],
                promoted_slots=[],
                replenished_slots=[],
                recycled_units=0,
                num_pages_after=model.unit_pool.num_pages,
                divergence_kl=div_kl,
            )

        if retention and ret_delta > self.max_retention_degradation:
            self._restore_full_snapshot(model, full_snap)
            return ConsolidationReport(
                accepted=False,
                reason=f"retention_guard_rollback(delta={ret_delta:.4f})",
                pre_correction_loss=pre_corr,
                post_correction_loss=pre_corr,
                pre_retention_loss=pre_ret,
                post_retention_loss=pre_ret,
                retention_delta=ret_delta,
                split_children=[],
                promoted_slots=[],
                replenished_slots=[],
                recycled_units=0,
                num_pages_after=model.unit_pool.num_pages,
                divergence_kl=div_kl,
            )

        recycled = model.unit_pool.recycle_unused_units() if self.enable_recycling else 0
        return ConsolidationReport(
            accepted=True,
            reason="consolidated_and_promoted",
            pre_correction_loss=pre_corr,
            post_correction_loss=post_corr,
            pre_retention_loss=pre_ret,
            post_retention_loss=post_ret,
            retention_delta=ret_delta,
            split_children=split_children,
            promoted_slots=list(promo_info["promoted"]),
            replenished_slots=list(promo_info["replenished"]),
            recycled_units=recycled,
            num_pages_after=model.unit_pool.num_pages,
            divergence_kl=div_kl,
        )
