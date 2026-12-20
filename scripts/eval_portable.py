"""Test explicit lessons, greedy answers and a fresh process with three files only."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from neural.device_utils import configure_accelerator, resolve_device
from neural.eval_lifetime import _scratch_root, _select_probes
from neural.eval_recall import _positive_int
from neural.learning import TeachRequest
from neural.model import AdharaNeuralBrain
from neural.recall import _episodes
from neural.serve import NeuralSoulSession
from scripts.export_model_release import export_release


_FILES = {"soul.pt", "tokenizer.json", "config.json"}


@torch.no_grad()
def _read(model, tokenizer, questions, limit):
    model.eval()
    rows = []
    for question in questions:
        prompt = tokenizer.encode_conversation_prompt(question, autonomous=False)
        ids = torch.tensor([prompt], device=model.tok_emb.weight.device)
        scores = model(ids, use_live_memory=True)["logits"][0, -1].float().cpu().contiguous()
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite logits")
        output = model.generate(prompt, temperature=0.0, repetition_penalty=1.0,
                                max_new_tokens=limit, use_live_memory=True)
        rows.append({"logits": hashlib.sha256(scores.numpy().tobytes()).hexdigest(),
                     "answer": tokenizer.decode(output["new_token_ids"]).strip()})
    return rows


def _read_copy(path, device, questions, limit):
    if {p.name for p in path.iterdir()} != _FILES:
        raise ValueError("unexpected export contents")
    configure_accelerator(device)
    model, tokenizer, _ = AdharaNeuralBrain.load_soul(path, device=device)
    rows = _read(model, tokenizer, questions, limit)
    model.sync_live_memory_from_init()
    for block in model.blocks:
        if block.memory is not None:
            block.memory.load_grown_banks([])
    return {"reloaded": rows, "reset_fast": _read(model, tokenizer, questions, limit)}


def audit(source, *, device, pairs, seed, limit, adapt):
    torch.manual_seed(seed)
    probes, _ = _select_probes(pairs, seed)
    # One independent, explicit lesson per subject. No answer choices in the prompt.
    cases = [p.query for p in probes if p.initial is not None]
    questions = [c.question for c in cases]
    alternate = {}
    for scenario in _episodes()["scenarios"]:
        for subject in scenario["subjects"]:
            variants = [question.format(subject=subject) for question in scenario["eval"]["questions"]]
            for i, question in enumerate(variants):
                alternate[question] = variants[(i + 1) % len(variants)]
    paraphrases = [alternate[q] for q in questions]
    if set(questions).intersection(paraphrases) or len(set(paraphrases)) != len(cases):
        raise ValueError("paraphrases must be distinct and held out")
    questions.extend(paraphrases)
    results = {}
    accepted = 0
    with TemporaryDirectory(prefix="adhara-portable-", dir=_scratch_root(source.resolve())) as tmp:
        runtime, out = Path(tmp) / "session", Path(tmp) / "private"
        runtime.mkdir()
        for name in _FILES:
            shutil.copyfile(source / name, runtime / name)
        session = NeuralSoulSession(runtime, device=device, dtype="fp32", online_memory_steps=3,
                                    online_update_every=int(adapt), auto_sleep_every=0, auto_save_every=0)
        results["before"] = _read(session.model, session.tokenizer, questions, limit)
        for case in cases:
            event = session.learning.run(TeachRequest(question=case.question, answer=case.answer))
            if not event["learned"]:
                raise ValueError("lesson was not written")
            accepted += int(event.get("auto_sleep", {}).get("accepted", False))
        results["taught"] = _read(session.model, session.tokenizer, questions, limit)
        updates = session.model.memory_stats()["total_updates"]
        session.save()
        del session
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        export_release(soul_dir=runtime, out_dir=out, reset_live_memory=False)
        # Only the question strings cross the process boundary. The reader
        # receives neither answer options nor replay, probes or session state.
        read = subprocess.run(
            [sys.executable, "-m", "scripts.eval_portable", "--read-copy", "--soul-dir", str(out),
             "--device", device, "--max-new-tokens", str(limit)],
            input=json.dumps(questions), text=True, capture_output=True, timeout=1200,
        )
        if read.returncode:
            raise RuntimeError(read.stderr)
        results.update(json.loads(read.stdout))

    def changes(a, b, key):
        return sum(x[key] != y[key] for x, y in zip(results[a], results[b], strict=True))

    def matches(offset):
        return {k: sum(row["answer"] == c.answer.strip()
                       for row, c in zip(rows[offset:offset + len(cases)], cases, strict=True))
                for k, rows in results.items()}

    return {
        "seed": seed, "cases": len(cases), "device": device, "max_new_tokens": limit,
        "prompt": "question_only", "teaching": "explicit", "online_adaptation": adapt,
        "accepted_updates": accepted, "live_updates": updates, "files": sorted(_FILES),
        "questions_checked": len(questions),
        "exact_matches": matches(0), "paraphrase_matches": matches(len(cases)),
        "changed_first_logits": changes("before", "taught", "logits"),
        "changed_answers": changes("before", "taught", "answer"),
        "reload_logit_mismatches": changes("taught", "reloaded", "logits"),
        "reload_answer_mismatches": changes("taught", "reloaded", "answer"),
        "reset_logit_changes": changes("reloaded", "reset_fast", "logits"),
        "reset_answer_changes": changes("reloaded", "reset_fast", "answer"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soul-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pairs", type=_positive_int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=_positive_int, default=16)
    parser.add_argument("--adapt", action="store_true", help="try a guarded update after each lesson")
    parser.add_argument("--read-copy", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.read_copy:
        report = _read_copy(args.soul_dir, resolve_device(args.device), json.load(sys.stdin), args.max_new_tokens)
    else:
        report = audit(args.soul_dir, device=args.device, pairs=args.pairs, seed=args.seed,
                       limit=args.max_new_tokens, adapt=args.adapt)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
