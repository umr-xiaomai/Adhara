"""Offline parameter updater, targeted Subspace Split Expansion override, and atomic RetentionGuard.

Operates strictly inside Adhara-SRG's single unified PagedUnitPool:
1. Locates divergent locked units and touched writable slots from dialogue updates.
2. Applies targeted Subspace Split Expansion (SSE) on conflicting locked units so
   newly split children capture corrected subspaces while parents remain frozen to
   protect untouched neighboring facts.
3. Runs sparse per-unit masked offline updates (exact 0.0 gradient mask on all
   non-target units), promotes validated writable slots in place (lock_factor -> 1.0),
   and replenishes fresh writable slots.
4. Enforces an atomic RetentionGuard: rolls back all parameters and pages bit-for-bit
   if holdout retention loss regresses beyond threshold.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .config import EOS_ID, PAD_ID
from .model import AdharaSRG
from .unit_pool import UnitPage

Pairs = list[tuple[list[int], list[int]]]


@dataclass
class UpdateReport:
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
    muted_correction_loss: float | None = None
    muted_retention_loss: float | None = None
    edited_transitions: list[int] | None = None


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
    try:
        return float(_sequence_loss(model, pairs, device).item())
    finally:
        model.train(was_training)


class OfflineUpdater:
    """Atomic guarded offline parameter updater inside Adhara-SRG's unified PagedUnitPool."""

    def __init__(
        self,
        *,
        lr: float = 1e-2,
        steps: int = 90,
        target_correction_loss: float = 0.05,
        retention_weight: float = 0.5,
        max_retention_degradation: float = 0.08,
        min_correction_improvement: float = 0.0,
        split_top_locked: int | None = None,
        child_bias_boost: float = 0.25,
        enable_recycling: bool = False,
        local_transition: bool = True,
    ) -> None:
        self.lr = float(lr)
        self.steps = int(steps)
        self.target_correction_loss = float(target_correction_loss)
        self.retention_weight = float(retention_weight)
        self.max_retention_degradation = float(max_retention_degradation)
        self.min_correction_improvement = float(min_correction_improvement)
        if not math.isfinite(self.min_correction_improvement) or self.min_correction_improvement < 0:
            raise ValueError("min_correction_improvement must be finite and nonnegative")
        if not math.isfinite(self.max_retention_degradation):
            raise ValueError("max_retention_degradation must be finite")
        self.split_top_locked = None if split_top_locked is None else max(0, int(split_top_locked))
        self.child_bias_boost = float(child_bias_boost)
        self.enable_recycling = bool(enable_recycling)
        self.local_transition = local_transition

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
        # load_state_dict copies into resident tensors without a second full
        # device-side copy of the snapshot during an out-of-memory rollback.
        model.load_state_dict(snap["state_dict"], strict=True)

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
            r_span = out["trace"]["route_tensor"][:, 0, ans_pos:, :].float()
            unit_span = out["trace"]["unit_tensor"][:, 0, ans_pos:, :]  # (S, T_ans, K)
            for s_idx in range(unit_span.shape[0]):
                for t_idx in range(unit_span.shape[1]):
                    rv = r_span[s_idx, t_idx]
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

    @torch.no_grad()
    def _edit_emission(self, model: AdharaSRG, prompt: list[int], token: int) -> list[int]:
        """Minimum-norm correction of a single aligned read, with keys and content fixed.

        For output r = sum(E_i h_i), use dE_i = (target - r) h_i^T / sum ||h_i||^2.
        Here h_i includes the actual dispatch weight. No auxiliary prompts are used.
        """
        pool = model.unit_pool
        device = model.tok_emb.weight.device
        ids = torch.tensor([prompt], device=device)
        state, _, _ = model.aligned(model.tok_emb(ids), model.infer_doc_ids(ids), model.config.n_steps, None)
        state = state[:, -1:]
        features = model.unit_in_norm(state)
        damping = torch.zeros((1, 1, pool.total_slots), device=device)
        _, emitted, _, indices, gates = pool.forward_step(features, state, damping)
        r = emitted[0, 0].float()
        target = F.normalize(model.tok_emb.weight[token].float(), dim=0) * r.norm().clamp_min(1e-5)
        rows = []
        for gid, gate in zip(indices.flatten().tolist(), gates.flatten()):
            p, i = divmod(gid, pool.page_size)
            page = pool.pages[p]
            if page.is_int8_frozen or page.writable_mask[i]:
                continue
            x = features[0, 0]
            h = F.normalize(F.silu(page.G[i] @ x) * (page.U[i] @ x), dim=0, eps=1e-6)
            rows.append((gid, page.E[i], h.float() * gate.float()))
        if rows:
            denom = sum(h.square().sum() for _, _, h in rows).clamp_min(1e-8)
            for _, matrix, h in rows:
                matrix.add_(torch.outer(target - r, h).div_(denom).to(matrix.dtype))
        return [gid for gid, _, _ in rows]

    def _optimize(
        self, model: AdharaSRG, editable_ids: list[int], corrections: Pairs,
        protection: Pairs, device: torch.device,
    ) -> None:
        """Limit each parameter's gradient to the selected rows, even on failure."""
        if self.steps <= 0 or not editable_ids:
            return
        by_page: dict[int, list[int]] = {}
        for gid in editable_ids:
            p, i = divmod(gid, model.unit_pool.page_size)
            by_page.setdefault(p, []).append(i)
        hooks = []
        params = []
        try:
            model.requires_grad_(False)
            for p, rows in by_page.items():
                page = model.unit_pool.pages[p]
                if page.is_int8_frozen:
                    continue
                mask = torch.zeros_like(page.k_in[:, 0])
                mask[rows] = 1.0
                for name in ("k_in", "U", "G", "V", "E"):
                    param = getattr(page, name)
                    param.requires_grad_(True)
                    params.append(param)
                    view = mask.view(-1, *([1] * (param.ndim - 1)))
                    hooks.append(param.register_hook(lambda grad, m=view: grad * m))
            if not params:
                return
            model.train()
            optimizer = torch.optim.AdamW(params, lr=self.lr, weight_decay=0.0)
            for _ in range(self.steps):
                optimizer.zero_grad(set_to_none=True)
                loss_corr = _sequence_loss(model, corrections, device)
                total = loss_corr
                if protection and self.retention_weight > 0.0:
                    total = total + self.retention_weight * _sequence_loss(model, protection, device)
                if not torch.isfinite(total):
                    raise FloatingPointError("non-finite update loss")
                if not total.requires_grad:
                    break
                total.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                if self.target_correction_loss > 0 and loss_corr.item() <= self.target_correction_loss:
                    break
        finally:
            for hook in hooks:
                hook.remove()

    def update(
        self,
        model: AdharaSRG,
        correction_pairs: Pairs,
        *,
        retention_train_pairs: Pairs | None = None,
        retention_val_pairs: Pairs | None = None,
        retention_pairs: Pairs | None = None,
        baseline_slot_snap: dict[int, dict[str, torch.Tensor]] | None = None,
        touched_slot_ids: list[int] | None = None,
        promote_slots: bool = True,
        replenish_slots: bool = True,
    ) -> UpdateReport:
        """Edit one isolated model. The legacy retention_pairs alias is validation-only."""
        if retention_pairs is not None and retention_val_pairs is not None:
            raise ValueError("use only one of retention_pairs and retention_val_pairs")
        validation = list(retention_val_pairs or retention_pairs or [])
        protection = list(retention_train_pairs or [])
        train_prompts = {tuple(q) for q, _ in correction_pairs + protection}
        if any(tuple(q) in train_prompts for q, _ in validation):
            raise ValueError("retention validation prompts must be disjoint from training")
        if any(not q or not a for q, a in correction_pairs + protection + validation):
            raise ValueError("empty prompt or answer in update pairs")
        if not correction_pairs:
            return UpdateReport(
                False, "no_correction_samples", 0.0, 0.0, 0.0, 0.0, 0.0,
                [], [], [], 0, model.unit_pool.num_pages, 0.0,
            )

        # Even an evaluation forward can detach diverged pairs or flush router stats.
        pool = model.unit_pool
        device = model.tok_emb.weight.device
        modes = {m: m.training for m in model.modules()}
        grad_state = {p: (p.requires_grad, p.grad) for p in model.parameters()}
        pending = list(model._pending_ckpt_stats)
        full_snap = self._capture_full_snapshot(model)
        try:
            model.eval()
            pre_corr = _eval_sequence_loss(model, correction_pairs, device)
            pre_ret = _eval_sequence_loss(model, validation, device) if validation else 0.0
            local = (self.local_transition and model.aligned is not None and not protection
                     and baseline_slot_snap is None and not touched_slot_ids
                     and len(correction_pairs) == 1 and len(correction_pairs[0][1]) == 2
                     and correction_pairs[0][1][-1] == EOS_ID and self.steps > 0)
            transitions = []
            if local:
                div_kl = 0.0
                promoted, replenished, children, targets = [], [], [], []
                remaining = pool.snapshot_writable_slots()
                self._mute(model, remaining)
                q, a = correction_pairs[0]
                transitions = self._edit_emission(model, q, a[0])
                editable = transitions
            else:
                detected, locked, div_kl, direction = self._locate_active_units_and_divergence(
                    model, correction_pairs, baseline_slot_snap, device,
                )
                writable = set(pool.writable_slot_ids().tolist())
                targets = list(dict.fromkeys(
                    gid for gid in [*(touched_slot_ids or []), *detected] if gid in writable
                ))
                promoted, replenished = [], []
                if promote_slots and targets:
                    info = pool.promote_slots(targets, replenish=replenish_slots)
                    promoted, replenished = info["promoted"], info["replenished"]

                remaining = pool.snapshot_writable_slots()
                # Keep editable rows available for tuning, then mute those too for
                # the independent check and restore their *updated* values for live use.
                if not promote_slots:
                    for gid in targets:
                        remaining.pop(gid, None)
                self._mute(model, remaining)

                limit = self.split_top_locked
                if limit is None:
                    limit = max(4, (pool.top_k * 2 + 2) // 3)
                parents = []
                for gid in locked:
                    if len(parents) == limit:
                        break
                    p, i = divmod(gid, pool.page_size)
                    page = pool.pages[p]
                    if page.active_mask[i] and not page.writable_mask[i] and page.paired_global_id[i] < 0:
                        parents.append(gid)
                pairs = pool.split_expand(
                    parents, increment_parent_lock=0.5, steer_direction=direction,
                    protected_ids=set(promoted),
                )
                children = [child for _, child in pairs]
                for gid in children:
                    p, i = divmod(gid, pool.page_size)
                    pool.pages[p].balance_bias[i] += self.child_bias_boost
                editable = (promoted if promote_slots else targets) + children
                self._optimize(model, editable, correction_pairs, protection, device)
            model.eval()
            recycled = pool.recycle_unused_units(protected=set(editable)) if self.enable_recycling else 0
            if not promote_slots:
                updated = pool.snapshot_writable_slots()
                remaining.update({gid: updated[gid] for gid in targets})
                self._mute(model, targets)

            muted_corr = _eval_sequence_loss(model, correction_pairs, device)
            muted_ret = _eval_sequence_loss(model, validation, device) if validation else 0.0
            pool.restore_writable_slots(remaining)
            live_corr = _eval_sequence_loss(model, correction_pairs, device)
            live_ret = _eval_sequence_loss(model, validation, device) if validation else 0.0

            reason = ""
            if not all(map(math.isfinite, (pre_corr, pre_ret, muted_corr, muted_ret, live_corr, live_ret))):
                reason = "non_finite_loss_rollback"
            elif local and not transitions:
                reason = "no_editable_transition_rollback"
            elif pre_corr - max(muted_corr, live_corr) <= self.min_correction_improvement:
                reason = "no_correction_improvement_rollback"
            elif validation and max(muted_ret, live_ret) - pre_ret > self.max_retention_degradation:
                reason = "retention_guard_rollback"
            if reason:
                self._restore_full_snapshot(model, full_snap)
                model._pending_ckpt_stats = pending

            return UpdateReport(
                accepted=not reason, reason=reason or ("transition_updated" if local else "updated_and_promoted"),
                pre_correction_loss=pre_corr, post_correction_loss=live_corr,
                pre_retention_loss=pre_ret, post_retention_loss=live_ret,
                retention_delta=live_ret - pre_ret, split_children=[] if reason else children,
                promoted_slots=[] if reason else promoted, replenished_slots=[] if reason else replenished,
                recycled_units=0 if reason else recycled, num_pages_after=pool.num_pages,
                edited_transitions=[] if reason else transitions,
                divergence_kl=div_kl, muted_correction_loss=muted_corr, muted_retention_loss=muted_ret,
            )
        except Exception:
            self._restore_full_snapshot(model, full_snap)
            model._pending_ckpt_stats = pending
            raise
        finally:
            for param in model.parameters():
                required, previous_grad = grad_state.get(param, (True, None))
                param.requires_grad_(required)
                param.grad = previous_grad
            model.train(modes[model])
            for module, training in modes.items():
                module.training = training

    @staticmethod
    @torch.no_grad()
    def _mute(model: AdharaSRG, ids: Iterable[int]) -> None:
        for gid in ids:
            p, i = divmod(gid, model.unit_pool.page_size)
            page = model.unit_pool.pages[p]
            page.V[i].zero_()
            page.E[i].zero_()
