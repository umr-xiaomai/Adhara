"""Run the standalone v4.4 memory lifecycle diagnostic on a local checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Any

import torch

from .config import default_latent_state
from .device_utils import resolve_device
from .eval_recall import _WRITE_STEPS, _CaseScore, _positive_int
from .model import AdharaNeuralBrain
from .recall import RecallCase, _episodes, answer_scores, encode_recall
from .sleep_replay import SleepConsolidator, SurpriseReplayBuffer
from .tokenizer import ByteBPETokenizer


_COHORTS = ("retained", "corrected", "unwritten")
_AFTER_CORRECTION = ("after_correction", "after_sleep", "after_reload")
_REPLAY_TIME = 1.0


@dataclass(frozen=True)
class _Probe:
    query: RecallCase
    initial: tuple[str, str] | None = None
    correction: tuple[str, str] | None = None


@dataclass(frozen=True)
class _Reading:
    first_logp: float
    second_logp: float
    response: str | None

    def score(self, query: RecallCase, replacement: bool) -> _CaseScore:
        margin = self.first_logp - self.second_logp
        expected = query.foil if replacement else query.answer
        exact = None if self.response is None else self.response.strip() == expected.strip()
        return _CaseScore(-margin if replacement else margin, self.response, exact)


@dataclass(frozen=True)
class _Snapshot:
    readings: list[_Reading]
    live_updates: int


def _select_probes(pairs: int, seed: int) -> tuple[list[_Probe], list[tuple[str, str]]]:
    """Draw disjoint subjects and answer values from the held-out recall pools."""
    data = _episodes()
    rng = Random(f"lifetime:{seed}")
    default_ack = data["acknowledgment"]
    groups: list[list[_Probe]] = []
    for scenario in data["scenarios"]:
        ack = scenario.get("acknowledgment", default_ack)
        pool = scenario["eval"]
        subjects = rng.sample(scenario["subjects"], k=len(scenario["subjects"]))
        values = rng.sample(pool["values"], k=len(pool["values"]))
        group_size = len(_COHORTS)
        group_count = min(len(subjects), len(values) // 2) // group_size
        for start in range(0, group_count * group_size, group_size):
            group = []
            for index, kind in enumerate(_COHORTS, start):
                subject = subjects[index]
                first, second = values[2 * index:2 * index + 2]
                question = rng.choice(pool["questions"]).format(subject=subject)
                query = RecallCase(kind, (), question, first, second)
                initial = None
                correction = None
                if kind != "unwritten":
                    initial = (scenario["fact"].format(subject=subject, value=first), ack)
                if kind == "corrected":
                    correction = (scenario["correction"].format(subject=subject, value=second), ack)
                group.append(_Probe(query, initial, correction))
            groups.append(group)

    if not 1 <= pairs <= len(groups):
        raise ValueError(f"pairs must be between 1 and {len(groups)} for disjoint eval cohorts")
    rng.shuffle(groups)
    probes = [probe for group in groups[:pairs] for probe in group]
    questions = {probe.query.question for probe in probes}
    candidates = {value for probe in probes for value in (probe.query.answer, probe.query.foil)}
    if len(questions) != len(probes) or len(candidates) != 2 * len(probes):
        raise ValueError("the selected eval questions and candidate values must be disjoint")
    distractors = rng.sample(data["distractors"], k=len(data["distractors"]))
    return probes, [(turn, default_ack) for turn in distractors]


def _scratch_root(source: Path) -> Path:
    protected = (source, (Path(__file__).resolve().parents[1] / "souls").resolve())
    fallback = Path("/tmp")
    if os.name == "nt":
        fallback = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Temp"
    # Check the parent before tempfile has a chance to probe it with a write.
    for candidate in (os.getenv("TMPDIR"), os.getenv("TEMP"), os.getenv("TMP"), fallback):
        if candidate:
            root = Path(candidate).resolve()
            if not any(root.is_relative_to(path) for path in protected) and root.is_dir():
                return root
    raise OSError("no temporary directory outside the source checkpoint and project souls directory")


@torch.no_grad()
def _snapshot(
    model: AdharaNeuralBrain,
    tokenizer: ByteBPETokenizer,
    probes: Sequence[_Probe],
    max_new_tokens: int | None,
) -> _Snapshot:
    readings = []
    for probe in probes:
        query = probe.query
        _, inputs, targets = encode_recall(query, tokenizer, model.tok_emb.weight.device)
        logits = model(inputs, use_live_memory=True)["logits"]
        first, second = answer_scores(logits, targets).tolist()
        del logits
        if not math.isfinite(first - second):
            raise ValueError(f"non-finite candidate margin for {query.question!r}")

        response = None
        if max_new_tokens is not None:
            prompt = tokenizer.encode_conversation_prompt(query.question, autonomous=False)
            output = model.generate(
                prompt, max_new_tokens=max_new_tokens, temperature=0.0,
                repetition_penalty=1.0, use_live_memory=True,
            )
            response = tokenizer.decode(output["new_token_ids"])
        readings.append(_Reading(first, second, response))
    return _Snapshot(readings, int(model.memory_stats()["total_updates"]))


def _compare(scores: Sequence[_CaseScore], reference: Sequence[_CaseScore]) -> dict[str, Any]:
    rows = list(zip(scores, reference, strict=True))
    report: dict[str, Any] = {
        "reference_mean_margin": fmean(score.margin for score in reference),
        "mean_margin_delta": fmean(now.margin - then.margin for now, then in rows),
        "ranking_forgotten": sum(now.margin <= 0 < then.margin for now, then in rows),
        "ranking_gained": sum(then.margin <= 0 < now.margin for now, then in rows),
        "generation_forgotten": None,
        "generation_gained": None,
    }
    if scores[0].exact_match is not None:
        report["generation_forgotten"] = sum(then.exact_match is True and now.exact_match is False for now, then in rows)
        report["generation_gained"] = sum(now.exact_match is True and then.exact_match is False for now, then in rows)
    return report


def _panel_report(
    probes: list[tuple[int, _Probe]],
    snapshots: dict[str, _Snapshot],
    stage: str,
    previous: str | None,
    cohort: str,
) -> dict[str, Any]:
    replacement = cohort == "corrected" and stage in _AFTER_CORRECTION

    # Compare the same target at both stages, including across a correction.
    def scores_at(name: str) -> list[_CaseScore]:
        return [snapshots[name].readings[i].score(probe.query, replacement) for i, probe in probes]

    scores = scores_at(stage)
    exact_matches = None if scores[0].exact_match is None else sum(score.exact_match is True for score in scores)
    wins = sum(score.margin > 0 for score in scores)
    ties = sum(score.margin == 0 for score in scores)
    acquisition = None
    if stage != "baseline" and cohort != "unwritten":
        acquisition = "after_correction" if replacement else "after_write"

    examples = []
    for (i, probe), score in zip(probes, scores, strict=True):
        reading = snapshots[stage].readings[i]
        examples.append({
            "probe_id": i,
            "expected": probe.query.foil if replacement else probe.query.answer,
            "first_logp": reading.first_logp,
            "second_logp": reading.second_logp,
            **asdict(score),
        })

    report = {
        "cases": len(scores),
        "ranking_correct": wins,
        "ranking_tied": ties,
        "ranking_wrong": len(scores) - wins - ties,
        "ranking_accuracy": wins / len(scores),
        "mean_margin": fmean(score.margin for score in scores),
        "generation_exact_match_count": exact_matches,
        "generation_exact_match_rate": None if exact_matches is None else exact_matches / len(scores),
        "vs_baseline": _compare(scores, scores_at("baseline")),
        "vs_previous": None if previous is None else _compare(scores, scores_at(previous)),
        "acquisition_stage": acquisition,
        "vs_acquisition": None if acquisition is None else _compare(scores, scores_at(acquisition)),
        "scores": examples,
    }
    if replacement:
        report["ranking_stale_count"] = report["ranking_wrong"]
        report["generation_stale_count"] = None
        if exact_matches is not None:
            report["generation_stale_count"] = sum(
                score.response is not None and score.response.strip() == probe.query.answer.strip()
                for (_, probe), score in zip(probes, scores, strict=True)
            )
        report["ranking_correction_flip_count"] = sum(
            before.margin < 0 < after.margin
            for before, after in zip(scores_at("after_interference"), scores, strict=True)
        )
    return report


def _stage_reports(probes: Sequence[_Probe], snapshots: dict[str, _Snapshot]) -> dict[str, Any]:
    panels = {kind: [(i, p) for i, p in enumerate(probes) if p.query.kind == kind] for kind in _COHORTS}
    previous = None
    stages = {}
    for stage, snapshot in snapshots.items():
        stages[stage] = {
            "live_updates": snapshot.live_updates,
            "by_cohort": {
                kind: _panel_report(panel, snapshots, stage, previous, kind) for kind, panel in panels.items()
            },
        }
        previous = stage
    return stages


def _write_turns(
    model: AdharaNeuralBrain,
    tokenizer: ByteBPETokenizer,
    turns: Sequence[tuple[int, tuple[str, str]]],
    *,
    replay: SurpriseReplayBuffer | None = None,
    event: str = "",
) -> None:
    affect = default_latent_state(model.config.affect_dim)
    for index, turn in turns:
        ids = tokenizer.encode_chat_turn(*turn)
        stats = model.memorize_online(ids, steps=_WRITE_STEPS, allow_grow=False)
        if replay is not None:
            replay.add(ids, affect, surprise=stats["surprise_before"], source=f"{event}:{index}", now=_REPLAY_TIME)


def _run_lifetime(
    source: Path,
    device: torch.device,
    *,
    pairs: int,
    seed: int,
    sleep_steps: int,
    max_new_tokens: int | None,
) -> dict[str, Any]:
    probes, distractors = _select_probes(pairs, seed)
    source = source.resolve()
    scratch = _scratch_root(source)
    model, tokenizer, _ = AdharaNeuralBrain.load_soul(source, device=device)
    model.eval()
    model.sync_live_memory_from_init()
    for block in model.blocks:
        if block.memory is not None:
            block.memory.grown_banks.clear()

    initial = [(i, probe.initial) for i, probe in enumerate(probes) if probe.initial is not None]
    corrections = [(i, probe.correction) for i, probe in enumerate(probes) if probe.correction is not None]
    replay = SurpriseReplayBuffer(max_episodes=len(initial) + len(corrections))
    snapshots = {"baseline": _snapshot(model, tokenizer, probes, max_new_tokens)}
    _write_turns(model, tokenizer, initial, replay=replay, event="initial")
    snapshots["after_write"] = _snapshot(model, tokenizer, probes, max_new_tokens)
    _write_turns(model, tokenizer, list(enumerate(distractors)))
    snapshots["after_interference"] = _snapshot(model, tokenizer, probes, max_new_tokens)
    _write_turns(model, tokenizer, corrections, replay=replay, event="correction")
    snapshots["after_correction"] = _snapshot(model, tokenizer, probes, max_new_tokens)

    torch.manual_seed(seed % (1 << 64))
    sleep = SleepConsolidator(model, replay, anchor_strength=0.0).consolidate(
        steps=sleep_steps, batch_size=1, seed=seed, purge_expired=False, now=_REPLAY_TIME,
    )
    model.zero_grad(set_to_none=True)
    sleep.pop("elapsed_s")
    sleep.update({
        "mode": "standalone_raw_unprotected",
        "batch_size": 1,
        "anchor_strength": 0.0,
        "replay_source": "observed_fact_and_correction_turns",
        "episodes": [
            {
                "source": ep.source,
                "rehearsals": ep.rehearsals,
                "truncated_if_replayed": ep.token_count > model.config.max_seq_len,
            }
            for ep in replay.episodes
        ],
    })
    snapshots["after_sleep"] = _snapshot(model, tokenizer, probes, max_new_tokens)

    with TemporaryDirectory(prefix="adhara-lifetime-", dir=scratch) as tmp:
        checkpoint = Path(tmp) / "checkpoint"
        model.save_soul(checkpoint, tokenizer=tokenizer)
        del model
        model, tokenizer, _ = AdharaNeuralBrain.load_soul(checkpoint, device=device)
        model.eval()
        snapshots["after_reload"] = _snapshot(model, tokenizer, probes, max_new_tokens)

    return {
        "evaluation": "v4.4_lifetime",
        "split": "eval",
        "pairs": pairs,
        "seed": seed,
        "device": str(model.tok_emb.weight.device),
        "write_steps": _WRITE_STEPS,
        "allow_grow": False,
        "initial_memory": "reset_to_slow_prior",
        "prompt": "question_only",
        "ranking": "mean_candidate_log_probability_including_eos",
        "negative_control": "unwritten_with_nominal_targets",
        "generation": {"enabled": max_new_tokens is not None, "max_new_tokens": max_new_tokens},
        "interference_writes": len(distractors),
        "persistence": "temporary_save_soul_and_load_soul",
        "sleep": sleep,
        "probes": [
            {
                "id": i,
                "pair": i // len(_COHORTS),
                "cohort": probe.query.kind,
                "question": probe.query.question,
                "first_candidate": probe.query.answer,
                "second_candidate": probe.query.foil,
            }
            for i, probe in enumerate(probes)
        ],
        "stages": _stage_reports(probes, snapshots),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soul-dir", type=Path, required=True, help="read-only input checkpoint directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pairs", type=_positive_int, default=3, help="number of disjoint triples of probes")
    parser.add_argument("--sleep-steps", type=_positive_int, default=8)
    parser.add_argument("--max-new-tokens", type=_positive_int, default=24)
    parser.add_argument("--no-generation", action="store_true", help="only rank the two candidates")
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    if device.type == "cpu" and torch.get_num_threads() > 4:
        torch.set_num_threads(4)
    try:
        report = _run_lifetime(
            args.soul_dir, device, pairs=args.pairs, seed=args.seed, sleep_steps=args.sleep_steps,
            max_new_tokens=None if args.no_generation else args.max_new_tokens,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
