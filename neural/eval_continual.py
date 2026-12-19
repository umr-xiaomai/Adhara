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
from .serve import NeuralSoulSession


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


def run_trial(source: Path | None, *, seed: int, experts_only: bool, device: str = "cpu") -> dict:
    """Run on a temporary copy without importing the owner's ledger, replay, or chat history."""
    torch.manual_seed(seed)
    opts = dict(preset="adhara25_tiny", device=device, online_update_every=1,
                online_experts_only=experts_only, auto_save_every=0)
    with tempfile.TemporaryDirectory(prefix="adhara-rules-") as directory:
        scratch = Path(directory)
        if source is not None:
            shutil.copyfile(source / "soul.pt", scratch / "soul.pt")
            for name in ("tokenizer.json", "sleep_probes.jsonl", "sleep_anchors.jsonl"):
                if (source / name).is_file():
                    shutil.copyfile(source / name, scratch / name)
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
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "npu", "auto"))
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 2))
    for seed in args.seeds:
        report = run_trial(args.soul_dir, seed=seed, experts_only=args.experts_only, device=args.device)
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
