"""Measure supervised online learning on two disjoint, balanced rule tasks."""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import torch

from .learning import TeachRequest
from .practice import arithmetic_sets
from .serve import NeuralSoulSession
from .sleep_guard import score_practice


def _pairs(rule: str, held_out: bool) -> list[tuple[str, str]]:
    # Both digits and both labels are seen in training. Only combinations are held out.
    return [
        (f"{rule} {i} {j}", str((i if rule == "MIP" else j) % 2))
        for i in range(4) for j in range(4)
        if (i // 2 != j // 2) == held_out
    ]


@torch.no_grad()
def _score(session: NeuralSoulSession) -> dict:
    model, tokenizer = session.model, session.tokenizer
    model.eval()
    options = [tokenizer.encode(label, allow_special=False) for label in ("0", "1")]
    if any(len(tokens) != 1 for tokens in options) or options[0] == options[1]:
        raise ValueError("the two labels must map to distinct single tokens")
    labels = torch.tensor([tokens[0] for tokens in options], device=model.tok_emb.weight.device)
    results = {}
    seen = set()
    for rule in ("MIP", "VEK"):
        results[rule] = {}
        for split, held_out in (("examples", False), ("held_out", True)):
            correct = top1 = 0
            losses = []
            for question, answer in _pairs(rule, held_out):
                ids = tokenizer.encode_chat_turn(question)
                if tuple(ids) in seen or len(ids) > model.config.max_seq_len:
                    raise ValueError("the tokenizer or context window cannot distinguish all questions")
                seen.add(tuple(ids))
                x = torch.tensor([ids], device=labels.device)
                logits = model(x, use_live_memory=False, logits_tail=1)["logits"][0, -1].float()
                target = int(answer)
                correct += int(logits[labels].argmax().item() == target)
                top1 += int(logits.argmax().item() == labels[target].item())
                losses.append(-float(logits.log_softmax(-1)[labels[target]]))
            if not all(math.isfinite(x) for x in losses):
                raise ValueError("non-finite rule score")
            results[rule][split] = {
                "n": len(losses), "binary_correct": correct, "first_token_correct": top1,
                "mean_label_nll": sum(losses) / len(losses),
            }
    return results


def _copy_checkpoint(source: Path, scratch: Path) -> None:
    shutil.copyfile(source / "soul.pt", scratch / "soul.pt")
    for name in ("tokenizer.json", "sleep_probes.jsonl", "sleep_anchors.jsonl"):
        if (source / name).is_file():
            shutil.copyfile(source / name, scratch / name)


def chat_trial(source: Path | None, *, seed: int, device: str = "cpu") -> dict:
    """Paired cold audit. No ledger, history, online adaptation or live weights during scoring."""
    torch.manual_seed(seed)
    with tempfile.TemporaryDirectory(prefix="adhara-chat-") as directory:
        scratch = Path(directory)
        if source is not None:
            _copy_checkpoint(source, scratch)
        opts = dict(preset="adhara25_tiny", device=device, auto_save_every=0, auto_sleep_every=0)
        session = NeuralSoulSession(scratch, **opts)
        audit = []
        for op in ("+", "-", "*"):
            _, _, held_out = arithmetic_sets(session.tokenizer, session.model.config, op, seed,
                                             counts=(0, 0, 8))
            if len(held_out) != 8:
                raise ValueError("not enough distinct audit questions")
            audit.extend(held_out)

        def score():
            raw = score_practice(session.consolidator, audit)
            return {k: raw[k] for k in ("count", "correct", "loss")}

        report = {"seed": seed, "random_init": source is None, "baseline": score()}
        # Operands outside the generator's range. No answers or explicit feedback.
        report["chat_writes"] = []
        for op in ("+", "-", "*"):
            chat = session.chat(f"47 {op} 31", max_new_tokens=8, temperature=0.0,
                                think=False, use_history=False)
            report["chat_writes"].append({
                "allowed": chat["security"]["write_allowed"], "reason": chat["security"]["write_reason"],
                "weight_delta": chat["memory"]["weight_delta"],
            })
        report["chat_only"] = score()
        report["updates"] = []
        for _ in range(3):
            attempt = session.sleep(steps=6)
            report["updates"].append({
                "topic": attempt.get("practice", {}).get("topic"), "reason": attempt["reason"],
                "added_params": attempt.get("added_params", 0),
            })
        report["after_sleep"] = score()
        session.save()
        del session
        gc.collect()
        session = NeuralSoulSession(scratch, **opts)
        report["reload_matches"] = score() == report["after_sleep"]
        return report


def run_trial(source: Path | None, *, seed: int, experts_only: bool, device: str = "cpu") -> dict:
    """Run on a temporary copy without importing the owner's ledger, replay, or chat history."""
    torch.manual_seed(seed)
    opts = dict(preset="adhara25_tiny", device=device, online_update_every=1,
                online_experts_only=experts_only, auto_save_every=0)
    with tempfile.TemporaryDirectory(prefix="adhara-rules-") as directory:
        scratch = Path(directory)
        if source is not None:
            _copy_checkpoint(source, scratch)
        session = NeuralSoulSession(scratch, **opts)
        result = {
            "seed": seed, "experts_only": experts_only, "random_init": source is None,
            "preset": session.model.config.preset, "baseline": _score(session), "stages": [],
        }
        for rule in ("MIP", "VEK"):
            reports = []
            for question, answer in _pairs(rule, False):
                teaching = session.learning.run(TeachRequest(question=question, answer=answer))
                reports.append(teaching["auto_sleep"])
            scores = _score(session)
            # Even an all-rejected run must reload the same initial random model.
            session.save()
            del session
            gc.collect()
            session = NeuralSoulSession(scratch, **opts)
            restored = _score(session)
            result["stages"].append({
                "taught": rule, "outcomes": dict(Counter(r["reason"] for r in reports)),
                "added_params": sum(r["added_params"] for r in reports),
                "backbone_updates": sum(bool(r.get("backbone_updated")) for r in reports),
                "reload_matches": scores == restored, "scores_after_reload": restored,
            })
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soul-dir", type=Path, help="Source checkpoint. Omit for a random Tiny model.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[52])
    parser.add_argument("--experts-only", action="store_true")
    parser.add_argument("--chat-sleep", action="store_true", help="Run a cold before/chat/sleep arithmetic audit.")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "npu", "auto"))
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 2))
    for seed in args.seeds:
        if args.chat_sleep:
            report = chat_trial(args.soul_dir, seed=seed, device=args.device)
        else:
            report = run_trial(args.soul_dir, seed=seed, experts_only=args.experts_only, device=args.device)
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
