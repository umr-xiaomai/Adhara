"""Identity: why is "same" learned pair by pair?

The round-three models answer "yes" to the eight equal pairs they were trained on
and "no" to every other equal pair: 6% yes-recall on held-out equal pairs. The rule
was trained with eight distinct equal pairs, each replicated fifteen times. This
experiment crosses two things that could be responsible.

    narrow / wide   8 or 24 distinct training equal pairs inside the same 120 "yes"
                    rows; the wide curriculum draws its ``same`` rows from 32 symbols
    mid / final     1500 or 4500 optimizer steps; the mid checkpoint is taken inside
                    the final run, so the two share one trajectory

Nothing else changes: 120 training "no" pairs, 8 held-out equal pairs, 120 held-out
"no" pairs, the other four rules, the batch size and the learning rate. Both
curricula get the same number of embedding rows, so the arms differ in the data only.

The reading is the yes-recall on held-out equal pairs next to the no-recall: a model
that answers "no" to everything scores 0.5 balanced accuracy and has learned nothing.

Run with ``python -B -m scripts.bench_gwt_identity``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch

from adhara_core import AdharaSRG
from scripts import gwt_abstract_common as common
from scripts import gwt_round4_common as r4
from scripts.bench_gwt_replay import digest_file, write_json

KINDS = ("narrow", "wide")
PORTABLE = ["config.json", "model.pt", "tokenizer.json"]
DISTINCT = dict(narrow=8, wide=24)
PROTOCOL = (
    "two curricula per seed from one initial model and batch-index sequence; the mid checkpoint "
    "is evaluated and saved inside the final trajectory with the RNG state restored; "
    "no test-based selection of steps, seeds or checkpoints")
GATES = dict(
    train_same_fit="train yes-recall and no-recall of the same rule >= 0.99 in every arm",
    train_learning="train macro accuracy over swap/rev/same/low >= 0.8 in every arm",
    leakage_control="combo accuracy on the arbitrary table mix <= 0.2 in every arm",
    diversity_as_planned="8 and 24 distinct training equal pairs in the narrow and wide curriculum",
    held_out_equal_unseen="no held-out equal pair occurs among the training rows, in both curricula")
LIMITS = [
    "a synthetic rule world; identity is one relation among five",
    "the wide curriculum adds sixteen symbols that occur only in same rows, and its no pairs also come from 32 symbols",
    "4500 steps triple the budget of the mid arms; step effects are read within one trajectory",
    "yes-recall on eight held-out equal pairs moves in steps of 0.125 per seed",
    "the design was fixed on development seed 101 and never tuned on these seeds",
    "eight seeds support paired descriptive statistics, not a general claim",
    "not resumable; use a new exclusive output directory after interruption",
]
METRICS = ("combo_same_yes", "combo_same_no", "combo_same_balanced", "train_same_yes", "train_same_no",
           "combo/low/accuracy", "combo/swap/accuracy", "combo/rev/accuracy", "combo/mix/accuracy",
           "combo_ruled_accuracy", "combo_open_accuracy", "symbol_same_accuracy")
CONTRASTS = (("wide_mid", "narrow_mid"), ("wide_final", "narrow_mid"), ("narrow_final", "narrow_mid"),
             ("wide_final", "wide_mid"), ("wide_mid", "narrow_final"), ("wide_final", "narrow_final"))


def cold_check(checkpoint: Path, rows_path: Path, expected: dict, output: Path, args) -> dict:
    command = [sys.executable, "-B", "-m", "scripts.bench_gwt_identity", "--cold-eval", str(checkpoint),
               "--eval-rows", str(rows_path), "--cold-output", str(output),
               "--threads", str(args.threads), "--device", args.device]
    # Inherit stdio rather than opening capture pipes on Windows.
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[1])
    actual = json.loads(output.read_text(encoding="utf-8"))
    if actual["pid"] == os.getpid():
        raise AssertionError("cold evaluation did not use an independent process")
    worst = 0.0
    for warm, cold in zip(expected["answers"], actual["evaluation"]["answers"], strict=True):
        if warm["query"] != cold["query"] or warm["reply"] != cold["reply"]:
            raise AssertionError("cold greedy generation changed")
        delta = abs(warm["answer_nll"] - cold["answer_nll"])
        if not math.isfinite(delta) or delta > 1e-6 + 1e-6 * abs(warm["answer_nll"]):
            raise AssertionError("cold answer loss exceeded the declared tolerance")
        worst = max(worst, delta)
    return dict(pid=actual["pid"], max_abs_nll=worst, replies_equal=True,
                tolerance="1e-6 + 1e-6 * abs(warm_nll)")


def trajectory(kind: str, data: dict, tok, seed_dir: Path, args) -> dict:
    """One training run; the mid checkpoint is taken inside it."""
    train_rows = data["rows"]["train"]
    width = common.pack_rows(tok, train_rows)[0].size(1)
    evals = common.eval_rows(data)
    eval_path = seed_dir / f"eval_rows_{kind}.json"
    write_json(eval_path, dict(seed=int(seed_dir.name), curriculum=kind, rows=evals))
    write_json(seed_dir / f"dataset_{kind}.json", data)
    model = common.make_model(r4.VocabView(tok, r4.MODEL_VOCAB)).to(args.device)
    mid_budget, mid = Counter(), {}

    def hook(step, model, opt, out, batch, x, y):
        if step + 1 > args.mid_steps:
            return None
        mid_budget.update(positions=int(x.numel()), supervised_tokens=int((y != -100).sum()),
                          optimizer_steps=1, examples=len(batch))
        if step + 1 == args.mid_steps:
            # Evaluating must not move the trajectory: the RNG state is put back.
            state = torch.get_rng_state()
            try:
                model.eval()
                model.save_checkpoint(seed_dir / f"{kind}_mid", tok)
                mid["evaluation"] = common.evaluate(model, tok, evals, seed=int(seed_dir.name), with_candidates=False)
            finally:
                torch.set_rng_state(state)
            mid["budget"] = dict(mid_budget)
        return None

    started = time.perf_counter()
    history = common.train(model, tok, train_rows, steps=args.steps, batch_size=args.batch_size,
                           lr=args.lr, seed=int(seed_dir.name), width=width, hook=hook)
    if "evaluation" not in mid or "budget" not in mid:
        raise AssertionError("the mid checkpoint was never taken")
    model.eval()
    final_path = seed_dir / f"{kind}_final"
    model.save_checkpoint(final_path, tok)
    final = common.evaluate(model, tok, evals, seed=int(seed_dir.name), with_candidates=False)
    seconds = time.perf_counter() - started
    parameters = model.parameter_report()
    report = {f"{kind}_final": dict(
        evaluation=final, budget=history["budget"], loss=history["loss"], parameters=parameters,
        seconds=seconds, checkpoint_sha256={name: digest_file(final_path / name) for name in PORTABLE})}
    mid_path = seed_dir / f"{kind}_mid"
    report[f"{kind}_mid"] = dict(
        evaluation=mid["evaluation"], budget=mid["budget"],
        loss=history["loss"][:args.mid_steps // 20], parameters=parameters, seconds=None,
        checkpoint_sha256={name: digest_file(mid_path / name) for name in PORTABLE})
    for name, arm in report.items():
        suffix = name.split("_")[-1]
        arm["cold"] = cold_check(seed_dir / f"{kind}_{suffix}", eval_path, arm["evaluation"],
                                 seed_dir / f"{name}_cold.json", args)
    return report


def arm_flat(evaluation: dict) -> dict:
    groups = evaluation["groups"]
    combo, train = r4.same_recalls(evaluation["answers"], "combo"), r4.same_recalls(evaluation["answers"], "train")
    ruled = statistics.mean(groups[f"combo/{rule}"]["accuracy"] for rule in r4.RULED)
    return dict(combo_same_yes=combo["yes"], combo_same_no=combo["no"], combo_same_balanced=combo["balanced"],
                train_same_yes=train["yes"], train_same_no=train["no"],
                **{f"combo/{rule}/accuracy": groups[f"combo/{rule}"]["accuracy"] for rule in common.RULES},
                combo_ruled_accuracy=ruled,
                combo_open_accuracy=statistics.mean([groups["combo/low"]["accuracy"], groups["combo/same"]["accuracy"]]),
                symbol_same_accuracy=groups["symbol/same"]["accuracy"])


def flat(report: dict) -> dict:
    return {f"{arm}/{key}": value for arm in report["arms"] for key, value in arm_flat(report["arms"][arm]["evaluation"]).items()}


def distinct_equal_pairs(data: dict) -> list[tuple]:
    return sorted({tuple(row["args"]) for row in data["rows"]["train"] if row["rule"] == "same" and row["answer"] == "yes"})


def seed_gates(arms: dict, datasets: dict) -> dict:
    out = {}
    for arm, item in arms.items():
        recall = arm_flat(item["evaluation"])
        ruled = statistics.mean(item["evaluation"]["groups"][f"train/{rule}"]["accuracy"] for rule in r4.RULED)
        out[f"train_same_fit/{arm}"] = recall["train_same_yes"] >= 0.99 and recall["train_same_no"] >= 0.99
        out[f"train_learning/{arm}"] = ruled >= 0.8
        out[f"leakage_control/{arm}"] = item["evaluation"]["groups"]["combo/mix"]["accuracy"] <= 0.2
    unseen = True
    for kind in KINDS:
        pairs = distinct_equal_pairs(datasets[kind])
        trained = {tuple(row["args"]) for row in datasets[kind]["rows"]["train"]}
        held = [tuple(row["args"]) for row in datasets[kind]["rows"]["combo"]
                if row["rule"] == "same" and row["answer"] == "yes"]
        unseen = unseen and len(held) == 8 and not any(pair in trained for pair in held)
        out["diversity_as_planned"] = out.get("diversity_as_planned", True) and len(pairs) == DISTINCT[kind]
    out["held_out_equal_unseen"] = unseen
    return out


def run_seed(seed: int, args, root: Path) -> dict:
    started = time.perf_counter()
    seed_dir = root / str(seed)
    seed_dir.mkdir()
    arms, datasets = {}, {}
    for kind in KINDS:
        torch.manual_seed(seed)
        if kind == "narrow":
            data = common.curriculum(seed)
            tok = common.train_tokenizer(data["rows"]["train"])
        else:
            data = r4.curriculum_wide(seed)
            tok = r4.wide_tokenizer(data["rows"]["train"])
        datasets[kind] = data
        arms.update(trajectory(kind, data, tok, seed_dir, args))
        print(json.dumps(dict(seed=seed, curriculum=kind, budget=arms[f"{kind}_final"]["budget"],
                              metrics={key: round(value, 4) for key, value in arm_flat(arms[f"{kind}_final"]["evaluation"]).items()
                                       if key in ("combo_same_yes", "combo_same_no", "combo/low/accuracy")})), flush=True)
    gates = seed_gates(arms, datasets)
    report = dict(seed=seed, arms=arms, datasets={kind: dict(
        distinct_equal_pairs=len(distinct_equal_pairs(datasets[kind])),
        held_out_equal=[row["args"][0] for row in datasets[kind]["rows"]["combo"]
                        if row["rule"] == "same" and row["answer"] == "yes"]) for kind in KINDS},
        gates=gates, seconds=time.perf_counter() - started)
    write_json(seed_dir / "report.json", report)
    return report


def aggregate(reports: list[dict]) -> dict:
    keys = sorted(flat(reports[0]))
    means = {key: statistics.mean(flat(r)[key] for r in reports) for key in keys}
    contrasts = {f"{first}_minus_{second}": {metric: common.summarize(
        [flat(r)[f"{first}/{metric}"] - flat(r)[f"{second}/{metric}"] for r in reports]) for metric in METRICS}
        for first, second in CONTRASTS}
    # Pre-declared reading: identity is abstracted when held-out equal pairs are
    # recognised and unequal pairs still are.
    abstracted = {arm: bool(means[f"{arm}/combo_same_yes"] >= 0.8 and means[f"{arm}/combo_same_no"] >= 0.9)
                  for arm in reports[0]["arms"]}
    return dict(
        n_seeds=len(reports), seeds=[r["seed"] for r in reports], mean_metrics=means, contrasts=contrasts,
        identity_abstracted=abstracted,
        gates={name: all(r["gates"][name] for r in reports) for name in reports[0]["gates"]},
        gates_per_seed={name: [r["gates"][name] for r in reports] for name in reports[0]["gates"]},
        independent_units="seeds, not rows or pairs", limits=LIMITS)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[111, 112, 113, 114, 115, 116, 117, 118])
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--mid-steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "xpu"), default="cpu")
    parser.add_argument("--cold-eval", type=Path)
    parser.add_argument("--eval-rows", type=Path)
    parser.add_argument("--cold-output", type=Path)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    common.device_check(parser, args.device)
    if args.cold_eval:
        if not (args.eval_rows and args.cold_output):
            parser.error("cold evaluation requires rows and output")
        model, tok = AdharaSRG.load_checkpoint(args.cold_eval, device=args.device)
        payload = json.loads(args.eval_rows.read_text(encoding="utf-8"))
        evaluation = common.evaluate(model, tok, payload["rows"], seed=payload["seed"], with_candidates=False)
        write_json(args.cold_output, dict(pid=os.getpid(), evaluation=evaluation))
        return 0
    if not args.out:
        parser.error("--out is required")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be nonempty and distinct")
    if min(args.batch_size, args.mid_steps) < 1 or not (args.lr > 0):
        parser.error("budgets must be positive")
    if not (0 < args.mid_steps < args.steps) or args.mid_steps % 20 or args.steps % 20:
        parser.error("0 < mid-steps < steps, both multiples of 20")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source_root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve(), source_root / "scripts" / "gwt_round4_common.py",
             source_root / "scripts" / "gwt_abstract_common.py",
             source_root / "scripts" / "bench_gwt_replay.py"]
    paths += sorted((source_root / "adhara_core").glob("*.py"))
    manifest = {str(path.relative_to(source_root)): digest_file(path) for path in paths}
    write_json(root / "plan.json", dict(
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        train_pid=os.getpid(), protocol=PROTOCOL, source_manifest=manifest,
        arms={f"{kind}_{point}": f"{DISTINCT[kind]} distinct training equal pairs, {steps} steps"
              for kind in KINDS for point, steps in (("mid", args.mid_steps), ("final", args.steps))},
        gates=GATES, limits=LIMITS, model_vocab=r4.MODEL_VOCAB,
        environment=dict(python=sys.version, executable=sys.executable, torch=torch.__version__,
                         device=args.device, threads=args.threads, pid=os.getpid())))
    reports = [run_seed(seed, args, root) for seed in args.seeds]
    unchanged = all(digest_file(source_root / name) == value for name, value in manifest.items())
    if not unchanged:
        raise RuntimeError("source changed during experiment; do not interpret the run")
    summary = aggregate(reports)
    summary.update(source_unchanged=unchanged, source_manifest=manifest)
    write_json(root / "summary.json", summary)
    print(json.dumps(dict(seeds=summary["seeds"], gates=summary["gates"], identity_abstracted=summary["identity_abstracted"],
                          yes={key: round(value, 4) for key, value in summary["mean_metrics"].items()
                               if key.endswith("combo_same_yes")},
                          diversity=summary["contrasts"]["wide_mid_minus_narrow_mid"]["combo_same_yes"]["mean"]),
                     ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
