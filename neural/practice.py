"""Bounded, owner-only practice during sleep. No inference answers enter the lesson."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from copy import copy
from dataclasses import dataclass
from typing import Any

from .config import BOS_ID, USER_ID, default_latent_state
from .continual import adapt_owner
from .rlvr import AdaptiveCurriculumProposer, safe_eval_arithmetic
from .sleep_guard import score_practice
from .sleep_replay import ReplayEpisode, SleepConsolidator, SurpriseReplayBuffer, _NonFiniteSleepUpdate

_EXPRESSION = re.compile(r"(?<![\d./-])([0-9]{1,4})\s*([+*-])\s*([0-9]{1,4})(?![\d./-])")


@dataclass
class Lesson:
    topic: str
    examples: list[ReplayEpisode]
    validation: list[ReplayEpisode]
    origins: list[ReplayEpisode]


def _partition(text: str) -> int:
    # Stable across restarts and workers. Reserve 0 for final testing, 1 for validation.
    return hashlib.sha256(text.encode("utf-8")).digest()[0] % 5


def _key(a: int, op: str, b: int) -> str:
    if op in {"+", "*"}:
        a, b = sorted((a, b))
    return f"{a} {op} {b}"


def arithmetic_sets(tokenizer, config, op: str, seed: int, *, exclude=(), counts=(8, 4, 0)):
    """Disjoint train / validation / audit pools, including commutative duplicates."""
    proposer = AdaptiveCurriculumProposer(seed=seed)
    pools = ([], [], [])
    seen = set(exclude)
    for _ in range(512):
        if all(len(pool) >= n for pool, n in zip(pools, counts)):
            break
        task = proposer.arithmetic_task(lambda text: tokenizer.encode(text, allow_special=False), operation=op)
        expr = task.meta["expression"]
        left, _, right = expr.split()
        key = _key(int(left), op, int(right))
        if key in seen:
            continue
        seen.add(key)
        split = _partition(key)
        i = 2 if split == 0 else 1 if split == 1 else 0
        if len(pools[i]) >= counts[i]:
            continue
        # Only generated numeric operands enter the evaluator. Never run user code.
        answer = str(int(safe_eval_arithmetic(expr)))
        if not task.verifier.verify(answer, task.meta).passed:
            continue
        ids = tokenizer.encode_chat_turn(expr, answer)
        if len(ids) <= config.max_seq_len:
            pools[i].append(ReplayEpisode(ids, default_latent_state(config.affect_dim),
                                          surprise=1.0, source="verified_practice"))
    return pools


def plan_lesson(buffer: SurpriseReplayBuffer, tokenizer, config, seed: int) -> Lesson | None:
    # Only take the owner-authored key, never decode a transcript containing both roles.
    if not any(ep.practice_pending for ep in buffer.episodes):
        return None
    observed = set()
    groups: dict[str, list[ReplayEpisode]] = {}
    plain = []
    for ep in reversed(buffer.episodes):
        if ep.source not in {"live_chat", "owner_input", "human_correction"} or not ep.evidence_key:
            continue
        text = unicodedata.normalize("NFKC", ep.evidence_key).replace("×", "*").replace("−", "-")
        expressions = _EXPRESSION.findall(text)
        for left, op, right in expressions:
            observed.add(_key(int(left), op, int(right)))
            if ep.practice_pending:
                groups.setdefault(op, []).append(ep)
        if ep.practice_pending and ep.source == "live_chat" and not expressions:
            plain.append(ep)

    # Domain adaptation for free text. Do not reuse the fast online path's
    # owner_input: those messages may already have participated in gradient steps.
    train, check, origins = [], [], []
    seen = set()
    for ep in plain:
        text = ep.evidence_key
        key = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
        if key in seen:
            continue
        seen.add(key)
        pool = check if _partition(key) < 2 else train
        if len(pool) >= (4 if pool is check else 8):
            continue
        ids = [BOS_ID, USER_ID, *tokenizer.encode(text, allow_special=False)]
        if not 8 <= len(ids) <= min(256, config.max_seq_len):
            continue
        pool.append(ReplayEpisode(ids, default_latent_state(config.affect_dim),
                                  surprise=1.0, source="owner_input"))
        origins.append(ep)
        if len(train) == 8 and len(check) == 4:
            break
    # Rotate even on rejected attempts so a weak skill cannot starve other topics.
    topics = list(groups)
    if len(train) >= 4 and len(check) >= 2:
        topics.append("owner_text")
    for offset in range(len(topics)):
        op = topics[(seed - 1 + offset) % len(topics)]
        if op == "owner_text":
            return Lesson(op, train, check, origins)
        tasks, validation, _ = arithmetic_sets(tokenizer, config, op, seed, exclude=observed)
        if len(tasks) == 8 and len(validation) == 4:
            return Lesson(f"arithmetic:{op}", tasks, validation, groups[op])
    return None


def practice_sleep(
    consolidator: SleepConsolidator, *, tokenizer, probes: list[ReplayEpisode], cycle: int,
    turns_since_growth: int, probe_baselines: dict[str, float], steps: int, batch_size: int, attempt: int,
) -> dict[str, Any] | None:
    """Attempt one isolated lesson. Only accepted model changes survive."""
    if not probes or steps < 1 or batch_size < 1:
        return None
    model = consolidator.model
    lesson = plan_lesson(consolidator.buffer, tokenizer, model.config, attempt + 1)
    if lesson is None:
        return None

    scratch = copy(consolidator)
    scratch.buffer = SurpriseReplayBuffer()
    scratch.anchor_episodes = []
    try:
        diagnosis = score_practice(scratch, lesson.examples)
    except _NonFiniteSleepUpdate:
        return {"accepted": False, "reason": "non_finite_before"}
    # The last item is the adaptation target. Prefer the hardest missed example.
    missed = sorted((i for i, ok in enumerate(diagnosis["exact"]) if not ok),
                    key=diagnosis["losses"].__getitem__)
    info = {"topic": lesson.topic, "attempted": diagnosis["count"], "missed": len(missed),
            "validation_count": len(lesson.validation)}
    if not missed:
        return {"accepted": False, "reason": "already_mastered", "practice": info}
    scratch.buffer.episodes = [lesson.examples[i] for i in missed]
    # Try reusing existing capacity first. A growth attempt is still subject to
    # novelty, cooldown, capacity, transfer and regression checks.
    reuse = any(p.requires_grad for b in model.blocks for p in b.ffn.micro_experts.parameters())

    def update(grow: bool):
        return adapt_owner(
            scratch, probes=probes, tokenizer=tokenizer, cycle=cycle,
            turns_since_growth=turns_since_growth, probe_baselines=probe_baselines,
            steps=steps, batch_size=batch_size, allow_growth=grow, require_growth=grow and reuse,
            transfer_probes=tuple(lesson.validation),
        )

    report = update(not reuse)
    if reuse and report["reason"] in {"no_target_gain", "no_new_gain", "no_transfer_gain", "no_update"}:
        candidate = update(True)
        if candidate["reason"] != "growth_unavailable":
            info["reuse_failed"] = report["reason"]
            report = candidate
    if report["accepted"]:
        for ep in lesson.origins:
            ep.practice_pending = False
    return dict(report, practice=info)
