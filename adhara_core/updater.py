"""Guarded parameter edits with full snapshot rollback.

Contextual models use a low-rank correction of the shared span transition.
Aligned models can edit a single emission. The paged path handles targeted
splits, masked optimization, slot promotion and replenishment. All paths
check the correction and any independent validation pairs before acceptance.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .config import AI_ID, BOS_ID, EOS_ID, PAD_ID
from .model import AdharaSRG
from .unit_pool import UnitPage
from .skill_location import SkillData, SkillOptions, SkillPlan, locate_skill
from .skill_training import SkillReport, evolve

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
    span_rank_bound: int = 0
    span_delta_norm: float = 0.0
    worst_probe_delta: float = 0.0


def _sequence_loss(
    model: AdharaSRG,
    pairs: list[tuple[list[int], list[int]]],
    device: torch.device,
    *, per_probe: bool = False,
) -> torch.Tensor:
    """Batched target loss with optional per-prompt means for independent validation."""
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
    if per_probe:
        losses = F.cross_entropy(out["logits"].float().transpose(1, 2), tgt, reduction="none")
        return losses.sum(1) / (tgt != -100).sum(1).clamp_min(1)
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


@torch.no_grad()
def _guard_losses(model, pairs, device):
    if not pairs:
        return 0.0, torch.empty(0, device=device)
    if len(pairs) == 1:
        loss = _eval_sequence_loss(model, pairs, device)
        return loss, torch.tensor([loss], device=device)
    scores = _sequence_loss(model, pairs, device, per_probe=True)
    lengths = scores.new_tensor([len(a) for _, a in pairs])
    return float((scores * lengths).sum() / lengths.sum()), scores


class OfflineUpdater:
    """Apply guarded updates to the shared transition or paged compute units."""

    def __init__(
        self,
        *,
        lr: float = 1e-2,
        steps: int = 90,
        target_correction_loss: float = 0.05,
        retention_weight: float = 0.5,
        max_retention_degradation: float = 0.08,
        max_single_probe_degradation: float = 0.25,
        min_correction_improvement: float = 0.0,
        split_top_locked: int | None = None,
        child_bias_boost: float = 0.25,
        enable_recycling: bool = False,
        local_transition: bool = True,
        span_precision: torch.Tensor | None = None,
    ) -> None:
        self.lr = float(lr)
        self.steps = int(steps)
        self.target_correction_loss = float(target_correction_loss)
        self.retention_weight = float(retention_weight)
        self.max_single_probe_degradation = float(max_single_probe_degradation)
        if not math.isfinite(self.max_single_probe_degradation) or self.max_single_probe_degradation < 0:
            raise ValueError("invalid single-probe threshold")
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
        self.span_precision = span_precision

    @staticmethod
    @torch.no_grad()
    def estimate_span_precision(
        model: AdharaSRG, prompts: Iterable[list[int]], *, damping: float = 0.03, batch_size: int = 32,
    ) -> torch.Tensor:
        """Estimate an offline inverse second moment on training prompts only.

        The optimizer keeps no individual prompts, labels or address rows.
        Paged models use rank-sized blocks. Refit when the encoder changes.
        """
        if model.contextual is None or not math.isfinite(damping) or damping <= 0 or batch_size < 1:
            raise ValueError("contextual model, positive damping and batch size required")
        if model.config.span_top_k:
            return OfflineUpdater._estimate_blocks(model, prompts, damping, batch_size)
        width = model.contextual.transition.in_features
        device = model.tok_emb.weight.device
        moment = torch.eye(width, device=device, dtype=torch.float32) * damping
        modes = {m: m.training for m in model.modules()}
        model.eval()

        def accumulate(batch):
            ids = torch.full((len(batch), max(map(len, batch))), PAD_ID, device=device, dtype=torch.long)
            for j, prompt in enumerate(batch):
                ids[j, :len(prompt)] = torch.tensor(prompt, device=device)
            last = torch.tensor([len(p) - 1 for p in batch], device=device)
            rows = torch.arange(len(batch), device=device)
            out = model(ids, return_hidden=True, update_stats=False)
            depth = out["depth_weights"][rows, last]
            keys = (depth.unsqueeze(-1) * out["addresses"][rows, last].float()).sum(1)
            moment.addmm_(keys.T, keys)

        try:
            batch, count = [], 0
            for prompt in prompts:
                if not prompt:
                    raise ValueError("empty calibration prompt")
                batch.append(prompt)
                count += 1
                if len(batch) == batch_size:
                    accumulate(batch)
                    batch.clear()
            if batch:
                accumulate(batch)
            if not count:
                raise ValueError("calibration requires training prompts")
            return torch.cholesky_inverse(torch.linalg.cholesky(moment)).mul_(damping)
        finally:
            for m, mode in modes.items():
                m.training = mode

    @staticmethod
    @torch.no_grad()
    def _estimate_blocks(model, prompts, damping, batch_size):
        """Training-only calibration. Neither prompts nor moments enter model state."""
        pool = model.unit_pool
        device = model.tok_emb.weight.device
        blocks = torch.eye(pool.unit_rank, device=device).repeat(pool.total_slots, 1, 1) * damping
        modes = {m: m.training for m in model.modules()}
        model.eval()
        count = 0

        def accumulate(batch):
            ids = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(p, device=device) for p in batch], batch_first=True, padding_value=PAD_ID)
            output = model(ids, update_stats=False, return_hidden=True)
            rows = torch.arange(len(batch), device=device)
            ends = torch.tensor([len(p) - 1 for p in batch], device=device)
            features = OfflineUpdater._block_features(model, output, rows, ends)
            blocks.add_(features.transpose(0, 1).transpose(1, 2) @ features.transpose(0, 1))

        try:
            batch = []
            for p in prompts:
                if not p:
                    raise ValueError("empty calibration prompt")
                batch.append(p)
                count += 1
                if len(batch) == batch_size:
                    accumulate(batch)
                    batch.clear()
            if batch:
                accumulate(batch)
            if not count:
                raise ValueError("empty training calibration")
            return torch.cholesky_inverse(torch.linalg.cholesky(blocks)) * damping
        finally:
            for mod, mode in modes.items():
                mod.training = mode

    @staticmethod
    def _block_features(model, output, rows, ends):
        addr = output["addresses"][rows, ends]
        depth = output["depth_weights"][rows, ends]
        pool = model.unit_pool
        ids, h = pool.span_features(addr, locked_only=True)
        weighted = h * depth.flatten()[:, None, None]
        features = h.new_zeros(len(rows), pool.total_slots, pool.unit_rank)
        indices = ids.reshape(len(rows), -1, 1).expand(-1, -1, pool.unit_rank)
        features.scatter_add_(1, indices, weighted.reshape_as(indices))
        return features

    @torch.no_grad()
    def _apply_blocks(self, model, features, change):
        """Minimum-norm update in the selected local metrics, with a small joint solve."""
        pool = model.unit_pool
        if self.span_precision is not None:
            blocks = self.span_precision
            if (blocks.ndim != 3 or blocks.size(0) > pool.total_slots
                    or blocks.shape[1:] != (pool.unit_rank, pool.unit_rank)):
                raise ValueError("span precision must consist of per-unit blocks")
            if blocks.size(0) < pool.total_slots:
                identity = torch.eye(pool.unit_rank, device=blocks.device, dtype=blocks.dtype)
                blocks = torch.cat((blocks, identity.expand(pool.total_slots - blocks.size(0), -1, -1)))
            dual = (features.transpose(0, 1) @ blocks.to(features)).transpose(0, 1)
        else:
            dual = features.clone()
        for index, page in enumerate(pool.pages):
            if page.is_int8_frozen:
                dual[:, index*pool.page_size:(index+1)*pool.page_size] = 0
        gram = dual.flatten(1) @ features.flatten(1).T
        gram.diagonal().add_(1e-5)
        residual = torch.linalg.solve(gram, change.flatten(1).float())
        if not torch.isfinite(residual).all():
            raise FloatingPointError("nonfinite local solve")
        norm = change.new_zeros(())
        for page, chunk in zip(pool.pages, dual.split(pool.page_size, 1)):
            if page.is_int8_frozen:
                continue
            index = torch.where(chunk.ne(0).any((0, 2)))[0]
            delta = chunk[:, index].permute(1, 2, 0) @ residual
            page.span.values.index_add_(0, index, delta.to(page.span.values))
            norm += delta.square().sum()
        return len(features), float(norm.sqrt())

    @staticmethod
    def _capture_full_snapshot(model: AdharaSRG) -> dict[str, Any]:
        return {
            "num_pages": model.unit_pool.num_pages,
            "num_children": len(model.unit_pool.bifurcation_children),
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
                    writable_count=0, config=cfg,
                ).to(device=device, dtype=dtype)
            )
        for page, is_frozen in zip(model.unit_pool.pages, snap["int8_frozen_pages"]):
            if is_frozen and not page.is_int8_frozen:
                page.freeze_page_int8()
            elif not is_frozen and page.is_int8_frozen:
                page.unfreeze_page(dtype=dtype)
        # load_state_dict copies into resident tensors without a second full
        # device-side copy of the snapshot during an out-of-memory rollback.
        model.unit_pool.prepare_children(snap.get("num_children", 0))
        model.load_state_dict(snap["state_dict"], strict=True)
        model.unit_pool.bifurcation_children.validate(model.unit_pool)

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

    @torch.no_grad()
    def _edit_spans(self, model: AdharaSRG, corrections: Pairs) -> tuple[int, float]:
        """Fit latent forecasts on teacher-forced prefixes, then lift with a damped right inverse.

        Each chunk contributes one address, independent of the number of
        parameter pages. The only supervised objective is token cross entropy.
        No old questions, inferred conclusions or relation IDs enter the solve.
        """
        ctx = model.contextual
        weight = model.tok_emb.weight
        keys, forecasts, labels, points = [], [], [], []
        width = ctx.width
        length = max(len(q) + len(a) - 1 for q, a in corrections)
        ids = torch.full((len(corrections), length), PAD_ID, device=weight.device, dtype=torch.long)
        for j, (prompt, answer) in enumerate(corrections):
            tokens = prompt + answer[:-1]
            ids[j, :len(tokens)] = torch.tensor(tokens, device=weight.device)
        out = model(ids, return_hidden=True, update_stats=False)
        for j, (prompt, answer) in enumerate(corrections):
            for start in range(0, len(answer), width):
                index = len(prompt) - 1 + start
                points.append((j, index))
                depth = out["depth_weights"][j, index]
                keys.append(depth @ out["addresses"][j, index].float())
                forecasts.append(out["forecast"][j, index].float())
                chunk = answer[start:start + width]
                labels.append(chunk + [-100] * (width - len(chunk)))
        k = torch.stack(keys)
        old = torch.stack(forecasts)
        y = torch.tensor(labels, device=weight.device)
        basis = F.normalize(model.tok_emb.weight.float(), dim=-1)
        if model.config.span_top_k:
            rows, ends = torch.tensor(points, device=ids.device).T
            features = self._block_features(model, out, rows, ends)
            # Negative cross entropy gradient at zero logits in the tied basis.
            target = basis[y.clamp_min(0)] - basis.mean(0)
            change = (target - old).masked_fill((y == -100).unsqueeze(-1), 0)
            return self._apply_blocks(model, features, change)
        weight = ctx.transition.weight
        scale = old.norm(dim=-1, keepdim=True).clamp_min(1e-5)
        original = old / scale
        # A local trust region keeps correct offsets and masked padding intact.
        with torch.enable_grad():
            trial = original.clone().requires_grad_()
            for _ in range(min(self.steps, 24)):
                scores = 12 * F.linear(trial, basis)
                ce = F.cross_entropy(scores.flatten(0, 1), y.flatten(), reduction="sum")
                grad, = torch.autograd.grad(ce, trial)
                with torch.no_grad():
                    trial.sub_(0.07 * grad)
                    trial.copy_(F.normalize(trial, dim=-1))
        change = (trial.detach() - original) * scale
        change.masked_fill_((y == -100).unsqueeze(-1), 0)
        dual = k
        if self.span_precision is not None:
            if self.span_precision.shape != (k.size(1), k.size(1)):
                raise ValueError("span precision does not match model address width")
            dual = k @ self.span_precision.to(device=k.device, dtype=k.dtype)
        gram = dual @ k.T
        # Scale the ridge with the induced per-key norm in the chosen metric.
        if self.span_precision is None:
            gram.diagonal().add_(1e-3)
        else:
            gram.diagonal().add_(gram.diagonal().clamp_min(1e-6) * 1e-3)
        delta = torch.linalg.solve(gram, change.flatten(1)).T @ dual
        if not torch.isfinite(delta).all():
            raise FloatingPointError("non-finite span correction")
        weight.add_(delta.to(weight.dtype))
        return len(k), float(delta.norm())

    @staticmethod
    @torch.no_grad()
    def _slot_continuation(model, anchors):
        """Greedy continuation conditioned on a neural span and an empty turn.

        Include the autoregressive residual and stop comparisons at EOS.
        There is no prompt, label or cached user data in this probe.
        """
        raw = model.unit_pool.read_spans(anchors)
        basis = F.normalize(model.tok_emb.weight.float(), dim=-1)
        forecast = 18 * F.linear(F.normalize(raw.float(), dim=-1), basis)
        prefix = torch.tensor([BOS_ID, AI_ID], device=anchors.device).expand(len(anchors), -1)
        done = torch.zeros(len(prefix), dtype=torch.bool, device=anchors.device)
        for offset in range(forecast.size(1)):
            out = model(prefix, update_stats=False, return_hidden=True)
            logits = model._compute_logits(out["hidden"][:, -1]).float() + forecast[:, offset]
            if not logits.isfinite().all():
                raise FloatingPointError("nonfinite slot continuation")
            token = logits.argmax(-1).masked_fill(done, EOS_ID)
            done |= token == EOS_ID
            prefix = torch.cat((prefix, token[:, None]), 1)
        return prefix[:, 2:]

    @torch.no_grad()
    def consolidate_slots(self, model: AdharaSRG) -> dict[str, Any]:
        """Transfer neural proposals to locked units without text, teacher or replay.

        Only use populated writable rows. A proposal must agree with the
        locked address neighborhood and improve reconstruction once muted.
        """
        pool = model.unit_pool
        if not model.online_write_trained or not model.config.span_top_k:
            return {"accepted": False, "reason": "untrained_span_writer"}
        keys, values = [], []
        for page in pool.pages:
            if page.is_int8_frozen:
                continue
            k = page.span.keys[page.writable_mask, 0]
            populated = k.norm(dim=-1) > 0
            keys.append(k[populated])
            values.append(page.span.values[page.writable_mask, 0][populated])
        if not keys or not sum(map(len, keys)):
            return {"accepted": False, "reason": "no_slot_proposals"}
        q, target = torch.cat(keys), torch.cat(values)
        ids, weights = pool.span_features(q, locked_only=True)
        offsets = torch.arange(pool.unit_rank, device=q.device)
        locked = pool._span_keys(ids[..., None] * pool.unit_rank + offsets)
        similarity = F.cosine_similarity(locked.float(), q[:, None, None].float(), dim=-1)
        # Ignore writable rows and inactive directions even on an underfilled page.
        aligned = similarity.masked_fill(weights == 0, -torch.inf).flatten(1).amax(1)
        if not torch.isfinite(target).all() or not torch.isfinite(aligned).all() or aligned.min() < 0.80:
            return {"accepted": False, "reason": "uncertain_slot_address"}
        nearest = similarity.masked_fill(weights == 0, -torch.inf).flatten(1).argmax(1)
        anchors = F.normalize(locked.flatten(1, 2)[torch.arange(len(q), device=q.device), nearest].float(), dim=-1)
        probes = torch.cat((q.float(), anchors))
        before = self._slot_continuation(model, probes)
        # Fit the proposal at the actual locked key used after publication.
        ids, weights = pool.span_features(anchors, locked_only=True)
        features = weights.new_zeros(len(q), pool.total_slots, pool.unit_rank)
        features.scatter_add_(1, ids[..., None].expand_as(weights), weights)
        snap = self._capture_full_snapshot(model)
        try:
            pool.clear_span_slots()
            initial = pool.read_spans(anchors, locked_only=True).flatten(1)
            delta = target.float() - initial.float()
            rank, norm = self._apply_blocks(model, features, delta)
            error = (pool.read_spans(anchors, locked_only=True).flatten(1) - target).float().norm(dim=1)
            if not torch.isfinite(error).all() or (error >= delta.norm(dim=1) * 0.1).any():
                self._restore_full_snapshot(model, snap)
                return {"accepted": False, "reason": "inconsistent_slot_rollback"}
            if not torch.equal(before, self._slot_continuation(model, probes)):
                self._restore_full_snapshot(model, snap)
                return {"accepted": False, "reason": "continuation_mismatch"}
            return dict(accepted=True, reason="slots_consolidated", rank=rank, norm=norm,
                        checked_continuations=len(probes),
                        min_similarity=float(aligned.min()), max_error=float(error.max()))
        except Exception:
            self._restore_full_snapshot(model, snap)
            raise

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

    def locate_skill(self, model: AdharaSRG, data: SkillData, options=SkillOptions()) -> SkillPlan:
        """Return a training-only plan shared by parameter-matched controls."""
        mode = model.training
        pending, model._pending_ckpt_stats = model._pending_ckpt_stats, []
        try:
            return locate_skill(model.eval(), data, options, self.lr)
        finally:
            model.train(mode)
            model._pending_ckpt_stats = pending

    def evolve_skill(self, model: AdharaSRG, data: SkillData, tokenizer, *,
                     base: AdharaSRG, skill_snapshot: AdharaSRG | None = None,
                     options=SkillOptions(), strategy="auto", plan=None, adapter=None,
                     freeze_e=False, match=False, guard_device="cpu") -> SkillReport:
        """Run an offline update on an isolated candidate. Commit only after cold guards."""
        if model is base or model is skill_snapshot:
            raise ValueError("the candidate must be separate from its references")
        data.validate()
        if not data.positives or not data.locate or self.steps <= 0:
            return SkillReport(False, "no_verified_training_signal", {
                "requested": options.count, "actual": 0, "strategy": strategy, "trainable": 0})
        flags = {p: (p.requires_grad, p.grad) for p in model.parameters()}
        modes = {m: m.training for m in model.modules()}
        snap = self._capture_full_snapshot(model)
        pending, model._pending_ckpt_stats = model._pending_ckpt_stats, []
        old_bank = model.unit_pool.bifurcation_children
        accepted = False
        try:
            model.eval()
            plan = plan or locate_skill(model, data, options, self.lr)
            result = evolve(self, model, data, tokenizer, base, skill_snapshot, options,
                            strategy, plan, adapter, freeze_e, match, guard_device)
            # Retry only on a Training-side recheck, never on Release Guard feedback.
            if strategy == "auto" and plan.chosen and result.reason == "reuse_training_check_failed":
                self._restore_full_snapshot(model, snap)
                reuse = result.metrics
                result = evolve(self, model, data, tokenizer, base, skill_snapshot, options,
                                "local", plan, adapter, freeze_e, match, guard_device)
                result.metrics["reuse_trial"] = reuse
            accepted = result.accepted
            return result
        finally:
            if not accepted:
                model.unit_pool.bifurcation_children = old_bank
                self._restore_full_snapshot(model, snap)
            for p in model.parameters():
                required, previous = flags.get(p, (True, None))
                p.requires_grad_(required)
                p.grad = previous
            model._pending_ckpt_stats = pending
            model.train(modes[model])
            for module, mode in modes.items():
                module.training = mode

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
            pre_ret, pre_scores = _guard_losses(model, validation, device)
            local = (self.local_transition and model.aligned is not None and not protection
                     and baseline_slot_snap is None and not touched_slot_ids
                     and len(correction_pairs) == 1 and len(correction_pairs[0][1]) == 2
                     and correction_pairs[0][1][-1] == EOS_ID and self.steps > 0)
            transitions = []
            span = (self.local_transition and model.contextual is not None and not protection
                    and baseline_slot_snap is None and not touched_slot_ids and self.steps > 0)
            rank, norm = 0, 0.0
            if span or local:
                div_kl = 0.0
                promoted, replenished, children, targets = [], [], [], []
                remaining = pool.snapshot_writable_slots()
                self._mute(model, remaining)
                if span:
                    rank, norm = self._edit_spans(model, correction_pairs)
                else:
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
            muted_ret, muted_scores = _guard_losses(model, validation, device)
            pool.restore_writable_slots(remaining)
            live_corr = _eval_sequence_loss(model, correction_pairs, device)
            live_ret, live_scores = _guard_losses(model, validation, device)
            worst = float((torch.maximum(muted_scores, live_scores) - pre_scores).max()) if validation else 0.0

            reason = ""
            if not all(map(math.isfinite, (pre_corr, pre_ret, muted_corr, muted_ret, live_corr, live_ret))):
                reason = "non_finite_loss_rollback"
            elif local and not transitions:
                reason = "no_editable_transition_rollback"
            elif pre_corr - max(muted_corr, live_corr) <= self.min_correction_improvement:
                reason = "no_correction_improvement_rollback"
            elif validation and max(muted_ret, live_ret) - pre_ret > self.max_retention_degradation:
                reason = "retention_guard_rollback"
            elif worst > self.max_single_probe_degradation:
                reason = "single_probe_guard_rollback"
            if reason:
                self._restore_full_snapshot(model, full_snap)
                model._pending_ckpt_stats = pending

            success = "span_updated" if span else ("transition_updated" if local else "updated_and_promoted")
            return UpdateReport(
                accepted=not reason, reason=reason or success, worst_probe_delta=worst,
                pre_correction_loss=pre_corr, post_correction_loss=live_corr,
                pre_retention_loss=pre_ret, post_retention_loss=live_ret,
                retention_delta=live_ret - pre_ret, split_children=[] if reason else children,
                promoted_slots=[] if reason else promoted, replenished_slots=[] if reason else replenished,
                recycled_units=0 if reason else recycled, num_pages_after=pool.num_pages,
                edited_transitions=[] if reason else transitions,
                span_rank_bound=0 if reason else rank, span_delta_norm=0.0 if reason else norm,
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
            if page.span is not None:
                page.span.keys[i].zero_()
                page.span.values[i].zero_()
