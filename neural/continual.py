"""Bounded owner-only adaptation of the inference model during conversation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .config import AI_ID, PAD_ID, default_latent_state
from .neurogenic import EventDrivenPlasticity
from .sleep_guard import ONLINE_SOURCES, guarded_sleep
from .sleep_replay import ReplayEpisode, SleepConsolidator


@torch.enable_grad()
def _select_ffn(consolidator: SleepConsolidator, sample: ReplayEpisode) -> int | None:
    """Compare response gradients on at most two existing shared FFN output projections."""
    model = consolidator.model
    candidates = {
        idx: model.blocks[idx].ffn.w2.weight
        for idx in range(max(0, len(model.blocks) - 2), len(model.blocks))
        if model.blocks[idx].ffn.w2.weight.requires_grad
    }
    if not candidates:
        return None
    ids = sample.token_ids[-model.config.max_seq_len:]
    if AI_ID not in ids or ids.index(AI_ID) + 1 >= len(ids):
        return None
    device = model.tok_emb.weight.device
    affect = torch.tensor([default_latent_state(model.config.affect_dim)], device=device, dtype=torch.float32)
    frozen = [p for p in model.parameters() if p.requires_grad and all(p is not w for w in candidates.values())]
    was_training = model.training
    try:
        model.eval()
        for p in frozen:
            p.requires_grad_(False)
        loss = -consolidator._response_avg_logp(
            ids, ids.index(AI_ID) + 1, device=device, amp_dtype=None, affect=affect,
        )
        grads = torch.autograd.grad(loss, tuple(candidates.values()))
        scores = torch.stack([grad.float().square().mean() for grad in grads])
        if not bool(torch.isfinite(scores).all()) or not bool(scores.max() > 0):
            return None
        return list(candidates)[int(scores.argmax())]
    finally:
        for p in frozen:
            p.requires_grad_(True)
        model.train(was_training)


@torch.no_grad()
def _measure(consolidator: SleepConsolidator, episode: ReplayEpisode) -> tuple[float, dict[int, torch.Tensor]]:
    """Measure prediction error and novelty in the actual input space of each expert."""
    model = consolidator.model
    x, y, affect = consolidator._collate([episode], model.tok_emb.weight.device)
    layers = list(range(len(model.blocks) // 2, len(model.blocks)))
    was_training = model.training
    model.eval()
    try:
        out = model(x, affect=affect, use_live_memory=False, capture_ffn_layers=layers)
        if episode.source in {"human_correction", "verified_practice"} and AI_ID in episode.token_ids[-model.config.max_seq_len:]:
            y.masked_fill_((x == AI_ID).cumsum(dim=1) == 0, PAD_ID)
        loss = F.cross_entropy(out["logits"][0].float(), y[0], ignore_index=PAD_ID)
        centroids = {}
        for idx, states in out["ffn_layer_inputs"].items():
            pooled = states[0, 1:] if states.shape[1] > 1 else states[0]
            center = pooled.float().mean(dim=0)
            if model.config.unified_semantic_routing and model.semantic_head is not None:
                center = model.semantic_head(center[None]).squeeze(0)
            centroids[idx] = center.detach()
        return float(loss), centroids
    finally:
        model.train(was_training)


def adapt_owner(
    consolidator: SleepConsolidator,
    *,
    probes: list[ReplayEpisode],
    tokenizer: Any,
    cycle: int,
    turns_since_growth: int,
    correction_key: str | None = None,
    allow_backbone: bool = False,
    probe_baselines: dict[str, float] | None = None,
    transfer_probes: tuple[ReplayEpisode, ...] = (),
    steps: int = 6,
    batch_size: int = 4,
    allow_growth: bool = True,
    require_growth: bool = False,
) -> dict[str, Any]:
    """Keep a new expert only if its measured gain survives replay of prior conversations."""
    model = consolidator.model
    episodes = consolidator.buffer.episodes
    pending = [e for e in episodes if not e.consolidated and e.source in ONLINE_SOURCES and e.reward >= 0]
    skipped = {"accepted": False, "experts_added": 0, "added_params": 0,
               "backbone_updated": False, "ffn_layer": None}
    if not probes or not pending:
        return dict(skipped, reason="missing_probes" if not probes else "no_new_replay")

    if correction_key is not None:
        sample = next(
            (ep for ep in reversed(pending) if ep.source == "human_correction" and ep.evidence_key == correction_key),
            None,
        )
        if sample is None or AI_ID not in sample.token_ids[-model.config.max_seq_len:]:
            return dict(skipped, reason="missing_correction_target")
    else:
        sample = next((ep for ep in reversed(pending) if ep.source != "owner_input"), pending[-1])
    loss, centers = _measure(consolidator, sample)
    groups = [block.ffn.micro_experts for block in model.blocks]
    controller = EventDrivenPlasticity()
    decision = controller.evaluate(
        surprise=loss,
        query_vec=centers[len(groups) - 1],
        existing_centroids=[exp.centroid[:exp.routing_dim] for exp in groups[-1]],
        allow_neurogenesis=(
            allow_growth and turns_since_growth >= controller.min_turns_between_growth
            and all(len(groups[idx]) < controller.max_experts_per_layer for idx in centers)
        ),
    )
    details = {
        "novelty": decision.novelty, "prediction_loss": decision.surprise,
        "decision": decision.action, "turns_since_growth": turns_since_growth,
    }
    if decision.action == "skip":
        return dict(skipped, **details, reason=decision.reason)
    if require_growth and decision.action != "neurogenesis":
        return dict(skipped, **details, reason="growth_unavailable")

    lengths = [len(group) for group in groups]
    flags = [(exp, exp.frozen) for group in groups for exp in group]
    committed = False
    added = params = 0
    try:
        if decision.action == "neurogenesis":
            growth = model.grow_micro_experts(
                label=f"dialogue_{cycle + 1}", centroid_by_layer=centers, freeze_existing=True,
            )
            added, params = growth["experts_added"], growth["added_params"]
        layer = _select_ffn(consolidator, sample) if allow_backbone and correction_key is not None else None
        if layer is None and not any(p.requires_grad for group in groups for p in group.parameters()):
            return dict(skipped, **details, reason="no_trainable_expert")

        # Rotate older accepted examples in addition to the fixed probes and recent corrections.
        held_out = {tuple(e.token_ids) for e in probes + pending}
        history = [
            ep for ep in episodes if ep.consolidated and ep.source in ONLINE_SOURCES
            and tuple(ep.token_ids) not in held_out
        ]
        report = guarded_sleep(
            consolidator, probes=probes, steps=steps, batch_size=batch_size, relax_blend=0.0,
            train_experts_only=True, tokenizer=tokenizer, generalization_probes=history,
            sample_generalization_k=8, seed=cycle + 1, online_example=sample,
            ffn_layer=layer, probe_baselines=probe_baselines, transfer_probes=transfer_probes,
        )
        committed = report["accepted"]
        return dict(report, **details, experts_added=added if committed else 0, added_params=params if committed else 0)
    finally:
        # The weight guard snapshots *after* zero-output birth. Undo the structure as well.
        if not committed:
            for group, old_len in zip(groups, lengths):
                while len(group) > old_len:
                    del group[-1]
            for expert, frozen in flags:
                expert.set_frozen(frozen)
