"""Commit a sleep update only after checking independent old knowledge and new learning."""

from __future__ import annotations

import hashlib
import math
import random
import time
from collections.abc import Sequence
from copy import copy
from itertools import chain
from statistics import fmean
from typing import Any

import torch
import torch.nn.functional as F

from .config import AI_ID, EOS_ID, PAD_ID, default_latent_state
from .model import AdharaNeuralBrain
from .neurogenic import OrthogonalNullSpaceProjector, consolidate_micro_expert_graph
from .sleep_replay import PreferenceReplayPair, ReplayEpisode, SleepConsolidator, _NonFiniteSleepUpdate


_TRUSTED_SOURCES = frozenset({
    "verified_lab", "human_correction", "positive_feedback", "live_feed",
    "memory_inject", "forced_memory", "human_teaching",
})
ONLINE_SOURCES = _TRUSTED_SOURCES | {"owner_input", "verified_practice"}
_TRUSTED_PREF_SOURCES = frozenset({
    "human_correction", "explicit_preference", "implicit_correction",
})
_TRUSTED_ANCHOR_SOURCES = _TRUSTED_SOURCES | {"sleep_anchor"}
_MIN_NEW_LOSS_DROP = 1e-6


def _cpu_copy(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to(device="cpu", copy=True)


class _SleepSnapshot:
    def __init__(
        self,
        model: AdharaNeuralBrain,
        *,
        trainable_only: bool = False,
        include_live_buffers: bool = True,
        ffn_layer: int | None = None,
    ) -> None:
        self.model = model
        self.trainable_only = bool(trainable_only)
        self.mode = "incremental_experts" if self.trainable_only else "full_backbone"
        self.config = copy(model.config)
        self.rope_bucket = model._rope_bucket_len
        self.all_parameters = dict(model.named_parameters())

        if self.trainable_only:
            expert_param_ids = {
                id(p)
                for block in model.blocks
                for exp in getattr(block.ffn, "micro_experts", ())
                for p in exp.parameters()
                if p.requires_grad
            }
            if ffn_layer is not None:
                expert_param_ids.add(id(model.blocks[ffn_layer].ffn.w2.weight))
                self.mode = "incremental_ffn"
            self.parameters = {
                name: param
                for name, param in self.all_parameters.items()
                if id(param) in expert_param_ids
            }
        else:
            self.parameters = self.all_parameters

        self.weights = {name: _cpu_copy(param) for name, param in self.parameters.items()}
        self.gradients = [(param, param.grad, param.requires_grad) for param in self.all_parameters.values()]
        self.expert_flags = [
            (exp, exp.frozen)
            for block in model.blocks
            for exp in getattr(block.ffn, "micro_experts", ())
        ]

        # Keep full module registrations only for full-backbone snapshots (structural depth/width undo).
        self.modules = [
            (
                module,
                None if self.trainable_only else module._modules.copy(),
                None if self.trainable_only else module._parameters.copy(),
                None if self.trainable_only else module._buffers.copy(),
                module.training,
            )
            for module in model.modules()
        ]
        # Snapshot mutable live memory buffers only when needed (skipping frozen buffers in incremental mode).
        if self.trainable_only and not include_live_buffers:
            self.buffers: list[tuple[torch.Tensor, torch.Tensor]] = []
        else:
            self.buffers = [
                (buffer, _cpu_copy(buffer)) for name, buffer in model.named_buffers()
                if name not in ("_rope_cos", "_rope_sin")
                and (not self.trainable_only or ".live_" in name)
            ]

        self.banks = []
        for block in model.blocks:
            memory = block.memory
            if memory is None:
                continue
            banks = getattr(memory, "grown_banks", [])
            entries = [(bank, bank.copy()) for bank in banks]
            self.banks.append((memory, banks, entries, getattr(memory, "top_k_banks", 2)))
            self.buffers.extend(
                (value, _cpu_copy(value)) for _, entry in entries for value in entry.values()
                if isinstance(value, torch.Tensor)
            )

        self.snapshot_bytes = sum(t.numel() * t.element_size() for t in self.weights.values()) + sum(
            v.numel() * v.element_size() for _, v in self.buffers
        )

    @torch.no_grad()
    def rollback(self) -> None:
        if not self.trainable_only:
            for module, children, parameters, buffers, _ in self.modules:
                if children is not None:
                    module._modules.clear()
                    module._modules.update(children)
                if parameters is not None:
                    module._parameters.clear()
                    module._parameters.update(parameters)
                if buffers is not None:
                    module._buffers.clear()
                    module._buffers.update(buffers)
            vars(self.model.config).update(vars(self.config))
            self.model._rope_bucket_len = self.rope_bucket

        for memory, banks, entries, top_k in self.banks:
            banks[:] = [bank for bank, _ in entries]
            memory.grown_banks = banks
            memory.top_k_banks = top_k
            for bank, entry in entries:
                bank.clear()
                bank.update(entry)

        for name, param in self.parameters.items():
            param.copy_(self.weights[name])
        for tensor, value in self.buffers:
            tensor.copy_(value)
        for exp, was_frozen in self.expert_flags:
            exp.frozen = was_frozen

    def restore_runtime(self) -> None:
        for module, _, _, _, training in self.modules:
            module.training = training
        for param, grad, req_grad in self.gradients:
            param.grad = grad
            param.requires_grad = req_grad


def _valid_episode(episode: ReplayEpisode, tokens: tuple[int, ...], vocab_size: int) -> bool:
    return (
        len(tokens) >= 2
        and any(token != PAD_ID for token in tokens[1:])
        and all(0 <= token < vocab_size for token in tokens)
        and all(math.isfinite(value) for value in episode.affect)
    )


@torch.no_grad()
def _evaluate(
    consolidator: SleepConsolidator,
    probes: Sequence[ReplayEpisode],
    new_examples: Sequence[ReplayEpisode],
    *,
    tokenizer: Any | None = None,
    pref_examples: Sequence[PreferenceReplayPair] = (),
) -> dict[str, Any]:
    model = consolidator.model
    model.eval()
    device = model.tok_emb.weight.device

    def losses(episodes: Sequence[ReplayEpisode], *, live: bool) -> list[float]:
        values = []
        for episode in episodes:
            x, y, affect = consolidator._collate((episode,), device)
            logits = model(x, affect=affect, use_live_memory=live)["logits"]
            value = float(F.cross_entropy(logits[0].float(), y[0], ignore_index=PAD_ID))
            if not math.isfinite(value):
                raise _NonFiniteSleepUpdate("non-finite evaluation loss")
            values.append(value)
            del logits
        return values

    def pref_margins() -> list[float]:
        if tokenizer is None or not pref_examples:
            return []
        aff = torch.tensor([default_latent_state(model.config.affect_dim)], dtype=torch.float32, device=device)
        margins = []
        for pair in pref_examples:
            enc = consolidator._encode_preference(tokenizer, pair, model.config.max_seq_len)
            if enc is None:
                continue
            c_ids, r_ids, p_len = enc
            c_lp = float(consolidator._response_avg_logp(c_ids, p_len, device=device, amp_dtype=None, affect=aff).item())
            r_lp = float(consolidator._response_avg_logp(r_ids, p_len, device=device, amp_dtype=None, affect=aff).item())
            m = c_lp - r_lp
            if not math.isfinite(m):
                raise _NonFiniteSleepUpdate("non-finite preference margin")
            margins.append(m)
        return margins

    # A live forward refreshes grown-bank access times. Evaluation must not affect pruning.
    access_times = [
        (bank, bank.get("last_accessed_at"))
        for block in model.blocks
        if block.memory is not None
        for bank in getattr(block.memory, "grown_banks", ())
    ]
    probe_losses = losses(probes, live=False)
    try:
        live_probe_losses = losses(probes, live=True)
    finally:
        for bank, last_accessed in access_times:
            if last_accessed is None:
                bank.pop("last_accessed_at", None)
            else:
                bank["last_accessed_at"] = last_accessed

    new_vals = losses(new_examples, live=False) if new_examples else []
    p_margins = pref_margins()
    result: dict[str, Any] = {
        "probe_loss": fmean(probe_losses),
        "probe_losses": probe_losses,
        "live_probe_loss": fmean(live_probe_losses),
        "live_probe_losses": live_probe_losses,
        "new_loss": fmean(new_vals) if new_vals else None,
    }
    if p_margins:
        result["preference_margin"] = fmean(p_margins)
    return result


@torch.no_grad()
def _finite_model(model: AdharaNeuralBrain) -> bool:
    grown_tensors = (
        value
        for block in model.blocks
        if block.memory is not None
        for bank in getattr(block.memory, "grown_banks", ())
        for value in bank.values()
        if isinstance(value, torch.Tensor)
    )
    for tensor in chain(model.parameters(), model.buffers(), grown_tensors):
        if tensor.is_floating_point() and tensor.numel():
            # Reduce to two scalars without allocating a mask the size of a parameter.
            if not bool(torch.isfinite(torch.stack(torch.aminmax(tensor))).all()):
                return False
    return True


@torch.no_grad()
def _target_loss(consolidator: SleepConsolidator, episode: ReplayEpisode) -> float:
    """Score the actual response with no live memory, dialogue history or evidence lookup."""
    model = consolidator.model
    model.eval()
    ids = episode.token_ids[-model.config.max_seq_len:]
    prefix = ids.index(AI_ID) + 1 if AI_ID in ids else 1
    device = model.tok_emb.weight.device
    affect = torch.tensor([default_latent_state(model.config.affect_dim)], device=device, dtype=torch.float32)
    loss = -float(consolidator._response_avg_logp(ids, prefix, device=device, amp_dtype=None, affect=affect))
    if not math.isfinite(loss):
        raise _NonFiniteSleepUpdate("non-finite dialogue target")
    return loss


@torch.no_grad()
def score_practice(consolidator: SleepConsolidator, items: Sequence[ReplayEpisode]) -> dict:
    """Cold scoring. A greedy exact match needs every prediction, including the stop token."""
    model = consolidator.model
    device = model.tok_emb.weight.device
    losses, correct = [], []
    was_training = model.training
    model.eval()
    try:
        for ep in items:
            x, y, affect = consolidator._collate([ep], device)
            # Only the answer is scored for questions. Owner text is scored on the
            # second half so the initial prefix and role token cannot buy a gain.
            start = ep.token_ids.index(AI_ID) if AI_ID in ep.token_ids else max(1, x.shape[1] // 2)
            logits = model(x, affect=affect, use_live_memory=False)["logits"][0, start:].float()
            target = y[0, start:]
            correct.append(bool(torch.equal(logits.argmax(-1), target)))
            loss = float(F.cross_entropy(logits, target, ignore_index=EOS_ID))
            if not math.isfinite(loss):
                raise _NonFiniteSleepUpdate("non-finite practice loss")
            losses.append(loss)
    finally:
        model.train(was_training)
    return {"count": len(items), "correct": sum(correct), "exact": correct, "loss": fmean(losses), "losses": losses}


def guarded_sleep(
    consolidator: SleepConsolidator,
    *,
    probes: Sequence[ReplayEpisode],
    steps: int,
    batch_size: int,
    relax_blend: float,
    seed: int | None = None,
    max_loss_increase: float = 0.05,
    tokenizer: Any | None = None,
    simpo_beta: float = 2.0,
    simpo_gamma: float = 0.5,
    simpo_weight: float = 0.35,
    train_experts_only: bool = False,
    generalization_probes: Sequence[ReplayEpisode] = (),
    sample_generalization_k: int = 16,
    orthogonal_nullspace: bool = False,
    nullspace_rank: int = 32,
    nullspace_ridge: float = 1e-2,
    nullspace_strength: float = 0.90,
    consolidate_graph: bool = False,
    online_example: ReplayEpisode | None = None,
    ffn_layer: int | None = None,
    probe_baselines: dict[str, float] | None = None,
    transfer_probes: Sequence[ReplayEpisode] = (),
) -> dict:
    """Try training and pruning under exclusive access to the model and replay buffer.

    ``before`` and ``after`` contain next-token losses in nats on the same data.
    Each probe is checked with both slow and live memory. The mean slow loss on
    a fixed sample of new replay must improve. Skipped or unavailable scores are None.
    The legacy training report describes the attempt; pruning and replay counters
    are committed only on acceptance. Unexpected exceptions propagate after rollback.
    """
    if not math.isfinite(max_loss_increase) or max_loss_increase < 0.0:
        raise ValueError("max_loss_increase must be finite and non-negative")
    if not math.isfinite(relax_blend) or not 0.0 <= relax_blend <= 1.0:
        raise ValueError("relax_blend must be in [0, 1]")

    report: dict[str, Any] = {
        "accepted": False,
        "reason": "missing_probes",
        "before": None,
        "after": None,
        "max_probe_loss_increase": None,
        "new_eval_count": 0,
        "pruned_memory_banks": 0,
        "steps_run": 0,
        "episodes_replayed": 0,
        "preference_pairs_replayed": 0,
        "anchor_replayed": 0,
        "expired_purged": 0,
        "loss_before": 0.0,
        "loss_after": 0.0,
        "relaxed_blend": 0.0,
        "drift_before_relax": None,
        "drift_after_relax": None,
        "elapsed_s": 0.0,
        "snapshot_mode": None,
        "snapshot_bytes": 0,
        "generalization_probes_checked": 0,
        "onsp_enabled": bool(orthogonal_nullspace),
        "onsp_layers_fitted": 0,
        "onsp_grad_removed_ratio": 0.0,
        "graph_experts_merged": 0,
        "graph_experts_pruned": 0,
    }
    if not probes:
        return report
    if steps <= 0:
        return dict(report, reason="no_steps")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    model = consolidator.model
    buffer = consolidator.buffer
    correction = online_example is not None and online_example.source == "human_correction"
    practice = online_example is not None and online_example.source == "verified_practice"
    if transfer_probes:
        if (not train_experts_only or online_example is None or correction or ffn_layer is not None
                or online_example.source not in {"owner_input", "verified_practice"}
                or any(ep.source != online_example.source for ep in buffer.episodes)
                or buffer.preference_pairs or consolidator.anchor_episodes):
            raise ValueError("transfer probes require an isolated expert update")
        reserved = {tuple(ep.token_ids) for ep in transfer_probes}
        if len(reserved) != len(transfer_probes) or any(
            len(ep.token_ids) > model.config.max_seq_len or not _valid_episode(ep, tuple(ep.token_ids), model.config.vocab_size)
            for ep in transfer_probes
        ):
            return dict(report, reason="invalid_transfer_probes")
        if any(tuple(ep.token_ids) in reserved for ep in buffer.episodes):
            return dict(report, reason="transfer_overlap")
    if ffn_layer is not None and not (
        correction and train_experts_only and max(0, len(model.blocks) - 2) <= ffn_layer < len(model.blocks)
        and model.blocks[ffn_layer].ffn.w2.weight.requires_grad
    ):
        raise ValueError("a backbone update requires an explicit correction and an eligible output projection")
    if correction and AI_ID not in online_example.token_ids[-model.config.max_seq_len:]:
        return dict(report, reason="missing_correction_target")
    probe_items = tuple(probes)
    context_len = max(2, model.config.max_seq_len)
    vocab_size = model.tok_emb.num_embeddings
    probe_tokens = {tuple(ep.token_ids[-context_len:]) for ep in probe_items}
    if any(not _valid_episode(ep, tuple(ep.token_ids[-context_len:]), vocab_size) for ep in probe_items):
        return dict(report, reason="invalid_probes")
    pending_prefs_raw = (
        [
            p for p in getattr(buffer, "preference_pairs", ())
            if not p.consolidated
            and p.source in _TRUSTED_PREF_SOURCES
            and consolidator._encode_preference(tokenizer, p, context_len) is not None
        ]
        if tokenizer is not None
        else []
    )
    if not buffer.episodes and not pending_prefs_raw:
        return dict(report, reason="empty_replay")

    def eligible(episode: ReplayEpisode, sources: frozenset[str]) -> bool:
        tokens = tuple(episode.token_ids[-context_len:])
        return (
            episode.source in sources and math.isfinite(episode.reward) and episode.reward >= 0.0
            and tokens not in probe_tokens and _valid_episode(episode, tokens, vocab_size)
        )

    sources = ONLINE_SOURCES if online_example is not None and train_experts_only else _TRUSTED_SOURCES
    pending = [ep for ep in buffer.episodes if not ep.consolidated and eligible(ep, sources)]
    if correction:
        # Unrelated prompts and preference pairs must never contribute to a supervised backbone write.
        pending = [ep for ep in pending if ep is online_example]
        pending_prefs_raw = [p for p in pending_prefs_raw if p.source == "human_correction"
                             and p.evidence_key and p.evidence_key == online_example.evidence_key]
    if online_example is not None and not any(ep is online_example for ep in pending):
        return dict(report, reason="ineligible_target")
    if not pending and not pending_prefs_raw:
        return dict(report, reason="no_new_replay")
    anchors = [ep for ep in consolidator.anchor_episodes if eligible(ep, _TRUSTED_ANCHOR_SOURCES)]
    staged = copy(buffer)
    pairs = [(ep, copy(ep)) for ep in pending]
    staged.episodes = [candidate for _, candidate in pairs]
    pref_pairs_map = [(p, copy(p)) for p in pending_prefs_raw]
    staged.preference_pairs = [candidate for _, candidate in pref_pairs_map]

    now = time.time()
    replay_seed = random.Random().getrandbits(64) if seed is None else seed

    # Hierarchical dynamic regression suite: anchor core probes + rotating generalization sample
    gen_sampled: list[ReplayEpisode] = []
    if generalization_probes and int(sample_generalization_k) > 0:
        valid_gen = [
            ep for ep in generalization_probes
            if _valid_episode(ep, tuple(ep.token_ids[-context_len:]), vocab_size)
            and tuple(ep.token_ids[-context_len:]) not in probe_tokens
        ]
        if valid_gen:
            gen_rng = random.Random(replay_seed + 17)
            k_gen = min(len(valid_gen), int(sample_generalization_k))
            gen_sampled = gen_rng.sample(valid_gen, k_gen)
    all_probes = (*probe_items, *gen_sampled)
    report["generalization_probes_checked"] = len(gen_sampled)

    # The fixed evaluation sample covers the first replay draw, including when anchors share its batch.
    new_examples = staged.sample(batch_size, now=now, rng=random.Random(replay_seed)) if staged.episodes else []
    eval_prefs = [cand for _, cand in pref_pairs_map[: min(8, len(pref_pairs_map))]]
    report["new_eval_count"] = len(new_examples)

    snapshot = _SleepSnapshot(
        model,
        trainable_only=train_experts_only,
        include_live_buffers=float(relax_blend) > 0.0,
        ffn_layer=ffn_layer,
    )
    if not snapshot.parameters:
        return dict(report, reason="no_trainable_expert")
    report["ffn_layer"] = ffn_layer
    report["backbone_updated"] = False
    report["snapshot_mode"] = snapshot.mode
    report["snapshot_bytes"] = int(snapshot.snapshot_bytes)
    updated_replay: list[tuple[ReplayEpisode, int, bool]] = []
    updated_prefs: list[tuple[PreferenceReplayPair, int, bool]] = []
    try:
        report["before"] = _evaluate(
            consolidator, all_probes, new_examples, tokenizer=tokenizer, pref_examples=eval_prefs,
        )
        if online_example is not None:
            report["before"]["target_loss"] = _target_loss(consolidator, online_example)
        if transfer_probes:
            report["before"]["transfer"] = score_practice(consolidator, transfer_probes)
        for name, param in snapshot.all_parameters.items():
            param.grad = None
            if train_experts_only:
                param.requires_grad_(name in snapshot.parameters)

        onsp_projector: OrthogonalNullSpaceProjector | None = None
        if orthogonal_nullspace:
            onsp_projector = OrthogonalNullSpaceProjector(
                max_rank=nullspace_rank, ridge=nullspace_ridge, strength=nullspace_strength,
            )
            fit_info = onsp_projector.fit_from_episodes(
                model, probe_items, consolidator._collate, model.tok_emb.weight.device,
            )
            report["onsp_layers_fitted"] = int(fit_info["layers_fitted"])

        consolidator.buffer = staged
        try:
            with torch.enable_grad():
                replay_report = consolidator.consolidate(
                    steps=steps, batch_size=batch_size, relax_blend=relax_blend, seed=replay_seed,
                    anchor_episodes=anchors, purge_expired=False, now=now, _guard_weights=snapshot.weights,
                    tokenizer=tokenizer, preference_pairs=staged.preference_pairs,
                    simpo_beta=simpo_beta, simpo_gamma=simpo_gamma, simpo_weight=simpo_weight,
                    # Snapshot membership already defines the exact trainable set for this attempt.
                    response_only=correction or practice, incremental=train_experts_only,
                    orthogonal_projector=onsp_projector,
                )
        finally:
            consolidator.buffer = buffer

        for name, value in replay_report.items():
            report[name] = None if isinstance(value, float) and not math.isfinite(value) else value
        if any(isinstance(value, float) and not math.isfinite(value) for value in replay_report.values()):
            raise _NonFiniteSleepUpdate("non-finite consolidation report")
        if not report["episodes_replayed"] and not report.get("preference_pairs_replayed", 0):
            return dict(report, reason="no_update")

        pruned_count = model.prune_memory_banks(
            idle_window_seconds=buffer.short_term_window_hours * 3600.0,
        )["banks_pruned_total"]
        if not _finite_model(model):
            raise _NonFiniteSleepUpdate("non-finite model state")

        before = report["before"]
        after = report["after"] = _evaluate(
            consolidator, all_probes, new_examples, tokenizer=tokenizer, pref_examples=eval_prefs,
        )
        if transfer_probes:
            old = before["transfer"]
            new = after["transfer"] = score_practice(consolidator, transfer_probes)
            if any(a and not b for a, b in zip(old["exact"], new["exact"])):
                return dict(report, reason="transfer_regression")
            if old["loss"] - new["loss"] <= _MIN_NEW_LOSS_DROP:
                return dict(report, reason="no_transfer_gain")
        increase = max(
            end - start for key in ("probe_losses", "live_probe_losses")
            for start, end in zip(before[key], after[key])
        )
        report["max_probe_loss_increase"] = increase
        if increase > max_loss_increase:
            return dict(report, reason="probe_regression")
        baseline_updates = {}
        if probe_baselines is not None:
            drift = []
            for ep, start, end in zip(probe_items, before["probe_losses"], after["probe_losses"]):
                if ep.source != "probe":
                    continue
                key = hashlib.sha256(str(ep.token_ids).encode("ascii")).hexdigest()
                reference = probe_baselines.get(key, start)
                if not math.isfinite(reference):
                    return dict(report, reason="invalid_probe_baseline")
                baseline_updates[key] = reference
                drift.append(end - reference)
            report["max_baseline_loss_increase"] = max(drift, default=0.0)
            if report["max_baseline_loss_increase"] > max_loss_increase:
                return dict(report, reason="cumulative_regression")
        if online_example is not None:
            after["target_loss"] = _target_loss(consolidator, online_example)
            if before["target_loss"] - after["target_loss"] <= _MIN_NEW_LOSS_DROP:
                return dict(report, reason="no_target_gain")
        if new_examples:
            if before["new_loss"] - after["new_loss"] <= _MIN_NEW_LOSS_DROP:
                return dict(report, reason="no_new_gain")
        elif eval_prefs:
            if after.get("preference_margin", 0.0) - before.get("preference_margin", 0.0) <= _MIN_NEW_LOSS_DROP:
                return dict(report, reason="no_new_gain")

        for original, candidate in pairs:
            if candidate.rehearsals == original.rehearsals:
                continue
            updated_replay.append((original, original.rehearsals, original.consolidated))
            original.rehearsals = candidate.rehearsals
            original.consolidated = candidate.consolidated
        for original_p, candidate_p in pref_pairs_map:
            if candidate_p.rehearsals == original_p.rehearsals:
                continue
            updated_prefs.append((original_p, original_p.rehearsals, original_p.consolidated))
            original_p.rehearsals = candidate_p.rehearsals
            original_p.consolidated = candidate_p.consolidated
        if ffn_layer is not None:
            name = f"blocks.{ffn_layer}.ffn.w2.weight"
            report["backbone_updated"] = not torch.equal(
                snapshot.parameters[name].detach().cpu(), snapshot.weights[name],
            )
        if probe_baselines is not None:
            probe_baselines.update(baseline_updates)
        report.update(accepted=True, reason="accepted", pruned_memory_banks=pruned_count)
        if consolidate_graph:
            g_rep = consolidate_micro_expert_graph(model)
            report["graph_experts_merged"] = int(g_rep["experts_merged"])
            report["graph_experts_pruned"] = int(g_rep["experts_pruned"])
        return report
    except _NonFiniteSleepUpdate:
        reason = "non_finite_before" if report["before"] is None else "non_finite"
        return dict(report, reason=reason)
    finally:
        try:
            if not report["accepted"]:
                for episode, rehearsals, consolidated in reversed(updated_replay):
                    episode.rehearsals = rehearsals
                    episode.consolidated = consolidated
                for pref, rehearsals, consolidated in reversed(updated_prefs):
                    pref.rehearsals = rehearsals
                    pref.consolidated = consolidated
                snapshot.rollback()
        finally:
            snapshot.restore_runtime()
