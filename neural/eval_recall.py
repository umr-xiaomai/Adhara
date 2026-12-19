"""Evaluate held-out recall with independent prompt and fast-memory ablations."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

import torch

from .device_utils import resolve_device
from .model import AdharaNeuralBrain
from .recall import RecallCase, answer_scores, encode_recall, recall_pair
from .tokenizer import ByteBPETokenizer


_CONDITIONS = {
    (False, False): "baseline",
    (False, True): "history_only",
    (True, False): "memory_only",
    (True, True): "both",
}
_WRITE_STEPS = 3


@dataclass(frozen=True)
class _CaseScore:
    margin: float
    response: str | None = None
    exact_match: bool | None = None


def _select_pairs(count: int, seed: int) -> list[tuple[RecallCase, RecallCase]]:
    if count < 1:
        raise ValueError("pairs must be positive")
    return [recall_pair(index, split="eval", seed=seed) for index in range(count)]


def _evaluate_case(
    model: AdharaNeuralBrain,
    tokenizer: ByteBPETokenizer,
    case: RecallCase,
    *,
    generate: bool,
    max_new_tokens: int,
) -> dict[str, _CaseScore]:
    device = model.tok_emb.weight.device
    writes, bare_ids, bare_targets = encode_recall(case, tokenizer, device)
    _, history_ids, history_targets = encode_recall(case, tokenizer, device, with_history=True)
    variants = ((False, bare_ids, bare_targets), (True, history_ids, history_targets))
    model.sync_live_memory_from_init()
    scores = {}
    for written in (False, True):
        if written:
            for ids in writes:
                model.memorize_online(ids, steps=_WRITE_STEPS, allow_grow=False)
        for history, input_ids, targets in variants:
            name = _CONDITIONS[written, history]
            logits = model(input_ids, use_live_memory=True)["logits"]
            correct, foil = (float(score) for score in answer_scores(logits, targets))
            del logits
            margin = correct - foil
            if not math.isfinite(margin):
                raise ValueError(f"non-finite answer margin for {case.kind} in {name}")

            if generate:
                prompt = tokenizer.encode_conversation_prompt(
                    case.question, recent_turns=case.turns if history else None, autonomous=False,
                )
                output = model.generate(
                    prompt, max_new_tokens=max_new_tokens, temperature=0.0,
                    repetition_penalty=1.0, use_live_memory=True,
                )
                response = tokenizer.decode(output["new_token_ids"])
                scores[name] = _CaseScore(margin, response, response.strip() == case.answer.strip())
            else:
                scores[name] = _CaseScore(margin)
    return scores


def _summarize_condition(pairs: Sequence[tuple[_CaseScore, _CaseScore]]) -> dict[str, Any]:
    margins = [score.margin for pair in pairs for score in pair]
    matches = [score.exact_match for pair in pairs for score in pair if score.exact_match is not None]
    correct = sum(margin > 0 for margin in margins)
    tied = sum(margin == 0 for margin in margins)
    flips = sum(a.margin > 0 and b.margin > 0 for a, b in pairs)
    generation_pairs = [
        (a.exact_match, b.exact_match)
        for a, b in pairs
        if a.exact_match is not None and b.exact_match is not None
    ]
    generation_pair_matches = sum(a is True and b is True for a, b in generation_pairs)
    return {
        "pairs": len(pairs),
        "cases": len(margins),
        "ranking_correct": correct,
        "ranking_tied": tied,
        "ranking_wrong": len(margins) - correct - tied,
        "ranking_accuracy": correct / len(margins),
        "paired_flip_count": flips,
        "paired_flip_rate": flips / len(pairs),
        "mean_margin": fmean(margins),
        "generation_exact_match_count": sum(matches) if matches else None,
        "generation_exact_match_rate": fmean(matches) if matches else None,
        "paired_generation_exact_match_count": generation_pair_matches if generation_pairs else None,
        "paired_generation_exact_match_rate": (
            generation_pair_matches / len(generation_pairs) if generation_pairs else None
        ),
    }


def _summarize(pairs: Sequence[tuple[dict[str, _CaseScore], dict[str, _CaseScore]]]) -> dict[str, Any]:
    summaries = {
        name: _summarize_condition([(a[name], b[name]) for a, b in pairs])
        for name in _CONDITIONS.values()
    }
    baseline = summaries["baseline"]["mean_margin"]
    for summary in summaries.values():
        summary["mean_margin_delta_vs_baseline"] = summary["mean_margin"] - baseline
    return summaries


@torch.no_grad()
def _evaluate_owned_model(
    model: AdharaNeuralBrain,
    tokenizer: ByteBPETokenizer,
    pairs: Sequence[tuple[RecallCase, RecallCase]],
    *,
    seed: int,
    generate: bool,
    max_new_tokens: int,
) -> dict[str, Any]:
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    model.eval()
    # Prior synchronization resets the core bank. Grown banks would still be read and routed to.
    for block in model.blocks:
        if block.memory is not None:
            block.memory.grown_banks.clear()

    scored = []
    by_kind = defaultdict(list)
    examples = []
    for index, (a, b) in enumerate(pairs):
        a_scores = _evaluate_case(model, tokenizer, a, generate=generate, max_new_tokens=max_new_tokens)
        b_scores = _evaluate_case(model, tokenizer, b, generate=generate, max_new_tokens=max_new_tokens)
        pair_scores = (a_scores, b_scores)
        scored.append(pair_scores)
        if a.kind not in by_kind:
            examples.append({
                "index": index,
                "kind": a.kind,
                "question": a.question,
                "cases": [
                    {
                        "turns": case.turns,
                        "answer": case.answer,
                        "foil": case.foil,
                        "conditions": {name: asdict(score) for name, score in scores.items()},
                    }
                    for case, scores in zip((a, b), pair_scores, strict=True)
                ],
            })
        by_kind[a.kind].append(pair_scores)

    return {
        "split": "eval",
        "seed": seed,
        "pairs": len(pairs),
        "device": str(model.tok_emb.weight.device),
        "write_steps": _WRITE_STEPS,
        "allow_grow": False,
        "generation": {"enabled": generate, "max_new_tokens": max_new_tokens if generate else None},
        "overall": _summarize(scored),
        "by_kind": {kind: _summarize(results) for kind, results in by_kind.items()},
        "examples": examples,
    }


def evaluate_recall(
    model: AdharaNeuralBrain,
    tokenizer: ByteBPETokenizer,
    *,
    pairs: int = 12,
    seed: int = 42,
    generate: bool = True,
    max_new_tokens: int = 24,
) -> dict[str, Any]:
    """Run recall evaluation on a private model copy, including live and nonpersistent state."""
    cases = _select_pairs(pairs, seed)
    return _evaluate_owned_model(
        deepcopy(model), tokenizer, cases, seed=seed, generate=generate, max_new_tokens=max_new_tokens,
    )


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soul-dir", type=Path, required=True)
    parser.add_argument("--pairs", type=_positive_int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=_positive_int, default=24)
    parser.add_argument("--no-generation", action="store_true", help="only score the answer and foil")
    args = parser.parse_args(argv)

    pairs = _select_pairs(args.pairs, args.seed)
    device = resolve_device(args.device)
    if device.type == "cpu" and torch.get_num_threads() > 4:
        torch.set_num_threads(4)
    model, tokenizer, _ = AdharaNeuralBrain.load_soul(args.soul_dir, device=device)
    report = _evaluate_owned_model(
        model, tokenizer, pairs, seed=args.seed, generate=not args.no_generation,
        max_new_tokens=args.max_new_tokens,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
