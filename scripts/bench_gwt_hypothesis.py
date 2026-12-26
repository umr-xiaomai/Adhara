"""Hypothesis-then-verify: Eden's top-down prediction moved into a tiny SRG.

Eden predicts its next sensory input BEFORE that input arrives, compares the
prediction with what actually arrived, and keeps the two apart (the prediction
never changes how the input is represented). The question prefix plays the
current state and the answer plays the next input:

    ask      h_q   = final hidden state at the last prompt position
    predict  h_hat = head(h_q)                          the hypothesis
    think    the ordinary forward pass computes the answer
    verify   PE    = 1 - cos(h_hat, s),  s = mean hidden state over the realized
                   answer tokens, detached

Arms share one initial model, one initial head and the same batch sequence;
every arm runs exactly one forward per step. They form an information ladder
for the target of the top-down prediction:

    plain       CE only
    mean        CE + lam * PE against the batch-average signature (no row information)
    shuffled    CE + lam * PE against another row's answer (row structure only)
    hypothesis  CE + lam * PE against each row's own answer (full information)

If accuracy climbs the ladder, the content of the hypothesis matters. If the
shuffled arm already carries the gain, the benefit comes from the objective
itself, not from the example-specific hypothesis.

At evaluation the hypothesis becomes a verifier: among the complete candidate
set of a row, pick the candidate whose realized signature is closest to it.
That is compared with greedy decoding, with lowest-NLL selection and with the
shuffled head. Run with ``python -B -m scripts.bench_gwt_hypothesis``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from adhara_core import AdharaSRG
from scripts import gwt_abstract_common as common
from scripts.bench_gwt_replay import digest_file, write_json


# An information ladder: constant target, another row's answer, the row's own answer.
ARMS = ("plain", "mean", "shuffled", "hypothesis")
AUX = {"plain": None, "mean": "mean", "hypothesis": "hypothesis", "shuffled": "shuffled"}
RULED = ("swap", "rev", "same", "low")
# The two rules the plain arm does not saturate (development seeds 101/102).
OPEN = ("low", "same")
METRICS = ("accuracy", "answer_nll", "nll_selection", "mean_selection", "mean_cos", "chance",
           "hyp_selection", "hyp_cos", "hyp_margin")
PROTOCOL = (
    "paired arms from one initial model and batch sequence; hypothesis is a detached "
    "top-down prediction of the answer signature; shuffled pairing is the control; "
    "no test-based selection of steps, lambda, seeds or checkpoints")


def composites(groups: dict) -> dict:
    out = {}
    for split in ("combo", "symbol"):
        for metric in METRICS:
            if all(f"{split}/{rule}" in groups and metric in groups[f"{split}/{rule}"] for rule in RULED):
                out[f"{split}_ruled_{metric}"] = statistics.mean(groups[f"{split}/{rule}"][metric] for rule in RULED)
        if all(f"{split}/{rule}" in groups for rule in OPEN):
            for metric in METRICS:
                if all(metric in groups[f"{split}/{rule}"] for rule in OPEN):
                    out[f"{split}_open_{metric}"] = statistics.mean(groups[f"{split}/{rule}"][metric] for rule in OPEN)
    return out


def arm_metrics(evaluation: dict) -> dict:
    """Flat per-seed metrics: composites plus every split/rule cell."""
    groups = evaluation["groups"]
    flat = dict(composites(groups))
    for key, value in groups.items():
        if isinstance(value, dict):
            for metric in METRICS:
                if metric in value:
                    flat[f"{key}/{metric}"] = value[metric]
    return flat


def gates(report: dict) -> dict:
    """Pre-declared gates. A failed gate means the run cannot be interpreted as intended."""
    out = {}
    for arm in ARMS:
        groups = report["arms"][arm]["evaluation"]["groups"]
        out[f"train_learning/{arm}"] = statistics.mean(groups[f"train/{rule}"]["accuracy"] for rule in RULED) >= 0.8
        out[f"leakage_control/{arm}"] = groups["combo/mix"]["accuracy"] <= 0.2
    hyp = report["arms"]["hypothesis"]["evaluation"]["groups"]
    shuffled = report["arms"]["shuffled"]["evaluation"]["groups"]
    out["hypothesis_beats_mean"] = (composites(hyp)["combo_ruled_hyp_selection"]
                                    > composites(hyp)["combo_ruled_mean_selection"])
    out["hypothesis_beats_shuffled"] = (composites(hyp)["combo_ruled_hyp_selection"]
                                        > composites(shuffled)["combo_ruled_hyp_selection"])
    out["signature_consistency"] = min(
        report["arms"][arm]["evaluation"]["groups"][f"combo/{rule}"]["signature_self_cos"]
        for arm in ARMS if arm != "plain" for rule in RULED) >= 0.99
    return out


def cold_check(checkpoint, head_path, rows_path, expected, output, args):
    command = [sys.executable, "-B", "-m", "scripts.bench_gwt_hypothesis", "--cold-eval", str(checkpoint),
               "--eval-rows", str(rows_path), "--cold-output", str(output), "--threads", str(args.threads),
               "--device", args.device]
    if head_path is not None:
        command += ["--head", str(head_path)]
    # Inherit stdio rather than opening capture pipes on Windows.
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[1])
    actual = json.loads(output.read_text(encoding="utf-8"))
    if actual["pid"] == os.getpid():
        raise AssertionError("cold evaluation did not use an independent process")
    worst = 0.0
    for warm, cold in zip(expected["answers"], actual["evaluation"]["answers"], strict=True):
        if warm["query"] != cold["query"] or warm["reply"] != cold["reply"]:
            raise AssertionError("cold greedy generation changed")
        for field in ("correct_nll", "picked_nll", "picked_hyp", "correct_hyp"):
            if field in warm and warm[field] != cold[field]:
                raise AssertionError(f"cold selection changed: {field}")
        delta = abs(warm["answer_nll"] - cold["answer_nll"])
        if not math.isfinite(delta) or delta > 1e-6 + 1e-6 * abs(warm["answer_nll"]):
            raise AssertionError("cold answer loss exceeded the declared tolerance")
        worst = max(worst, delta)
    return dict(pid=actual["pid"], max_abs_nll=worst, replies_equal=True, selections_equal=True,
                tolerance="1e-6 + 1e-6 * abs(warm_nll)")


def run_seed(seed: int, args, root: Path) -> dict:
    started = time.perf_counter()
    torch.manual_seed(seed)
    data = common.curriculum(seed)
    train_rows = data["rows"]["train"]
    tok = common.train_tokenizer(train_rows)
    width = common.pack_rows(tok, train_rows)[0].size(1)
    evals = common.eval_rows(data)
    seed_dir = root / str(seed)
    seed_dir.mkdir()
    eval_path = seed_dir / "eval_rows.json"
    write_json(eval_path, dict(seed=seed, rows=evals))
    write_json(seed_dir / "dataset.json", data)
    base = common.make_model(tok)
    torch.manual_seed(seed + 800)
    head_proto = torch.nn.Linear(base.config.d_model, base.config.d_model)
    base = base.to(args.device)
    arms = {}
    for arm in ARMS:
        arm_started = time.perf_counter()
        torch.manual_seed(seed + 300)
        model = copy.deepcopy(base)
        head = None if arm == "plain" else copy.deepcopy(head_proto).to(args.device)
        history = common.train(model, tok, train_rows, steps=args.steps, batch_size=args.batch_size,
                               lr=args.lr, seed=seed, width=width, head=head, aux=AUX[arm], lam=args.lam)
        model.eval()
        path = seed_dir / arm
        model.save_checkpoint(path, tok)
        head_path = None
        if head is not None:
            head_path = seed_dir / f"{arm}_head.pt"
            torch.save(head.state_dict(), head_path)
        warm = common.evaluate(model, tok, evals, head=head, seed=seed)
        cold = cold_check(path, head_path, eval_path, warm, seed_dir / f"{arm}_cold.json", args)
        arms[arm] = dict(evaluation=warm, cold=cold, budget=history["budget"], loss=history["loss"],
                         aux_loss=history["aux_loss"], clash_rate=history["clash_rate"],
                         parameters=model.parameter_report(),
                         head_parameters=sum(p.numel() for p in head.parameters()) if head is not None else 0,
                         seconds=time.perf_counter() - arm_started,
                         checkpoint_sha256={p.name: digest_file(p) for p in sorted(path.iterdir())})
        print(json.dumps(dict(seed=seed, arm=arm, composites=composites(warm["groups"]),
                              budget=history["budget"])), flush=True)
        write_json(seed_dir / f"{arm}_report.json", arms[arm])
    budgets = {json.dumps(arms[arm]["budget"], sort_keys=True) for arm in ARMS}
    if len(budgets) != 1:
        raise AssertionError("training budgets differ between arms")
    report = dict(seed=seed, width=width, vocab_size=tok.vocab_size, arms=arms, gates=gates(dict(arms=arms)),
                  seconds=time.perf_counter() - started)
    write_json(seed_dir / "report.json", report)
    return report


def paired(reports: list[dict], arm: str, control: str) -> dict:
    out = {}
    keys = sorted(set(arm_metrics(reports[0]["arms"][arm]["evaluation"]))
                  & set(arm_metrics(reports[0]["arms"][control]["evaluation"])))
    for key in keys:
        out[key] = common.summarize([arm_metrics(r["arms"][arm]["evaluation"])[key]
                                     - arm_metrics(r["arms"][control]["evaluation"])[key] for r in reports])
    return out


def within(reports: list[dict], arm: str, field: str, baseline: str) -> dict:
    out = {}
    for key in arm_metrics(reports[0]["arms"][arm]["evaluation"]):
        if key.endswith(f"/{field}") or key in (f"combo_open_{field}", f"combo_ruled_{field}", f"symbol_ruled_{field}"):
            base_key = key[: -len(field)] + baseline
            out[key] = common.summarize([arm_metrics(r["arms"][arm]["evaluation"])[key]
                                         - arm_metrics(r["arms"][arm]["evaluation"])[base_key] for r in reports])
    return out


def aggregate(reports: list[dict]) -> dict:
    means = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for key in arm_metrics(reports[0]["arms"][arm]["evaluation"]):
            means[arm][key] = statistics.mean(arm_metrics(r["arms"][arm]["evaluation"])[key] for r in reports)
    return dict(
        n_seeds=len(reports), seeds=[r["seed"] for r in reports],
        mean_metrics=means,
        hypothesis_minus_plain=paired(reports, "hypothesis", "plain"),
        shuffled_minus_plain=paired(reports, "shuffled", "plain"),
        mean_minus_plain=paired(reports, "mean", "plain"),
        shuffled_minus_mean=paired(reports, "shuffled", "mean"),
        hypothesis_minus_shuffled=paired(reports, "hypothesis", "shuffled"),
        hypothesis_minus_mean=paired(reports, "hypothesis", "mean"),
        verification=dict(
            hypothesis_arm_selection_minus_greedy=within(reports, "hypothesis", "hyp_selection", "accuracy"),
            shuffled_arm_selection_minus_greedy=within(reports, "shuffled", "hyp_selection", "accuracy"),
            hypothesis_arm_selection_minus_nll=within(reports, "hypothesis", "hyp_selection", "nll_selection"),
            nll_selection_minus_greedy=within(reports, "plain", "nll_selection", "accuracy"),
            hypothesis_arm_selection_minus_mean=within(reports, "hypothesis", "hyp_selection", "mean_selection"),
            mean_selection_minus_chance=within(reports, "hypothesis", "mean_selection", "chance")),
        gates={name: all(r["gates"][name] for r in reports) for name in reports[0]["gates"]},
        gates_per_seed={name: [r["gates"][name] for r in reports] for name in reports[0]["gates"]},
        independent_units="seeds, not rows or rules",
        primary="combo_open_accuracy and combo_open_answer_nll: held-out combinations of the two unsaturated rules",
        cold_checks=sum(len(r["arms"]) for r in reports))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[71, 72, 73, 74, 75, 76, 77, 78])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "xpu"), default="cpu")
    parser.add_argument("--cold-eval", type=Path)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--eval-rows", type=Path)
    parser.add_argument("--cold-output", type=Path)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    common.device_check(parser, args.device)
    if args.cold_eval:
        if not args.eval_rows or not args.cold_output:
            parser.error("cold evaluation requires rows and output")
        model, tok = AdharaSRG.load_checkpoint(args.cold_eval, device=args.device)
        head = None
        if args.head:
            head = torch.nn.Linear(model.config.d_model, model.config.d_model)
            head.load_state_dict(torch.load(args.head, map_location=args.device, weights_only=True))
            head = head.to(args.device)
        payload = json.loads(args.eval_rows.read_text(encoding="utf-8"))
        evaluation = common.evaluate(model, tok, payload["rows"], head=head, seed=payload["seed"])
        write_json(args.cold_output, dict(pid=os.getpid(), evaluation=evaluation))
        return
    if not args.out:
        parser.error("--out is required")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be nonempty and distinct")
    if min(args.steps, args.batch_size) < 1:
        parser.error("budgets must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.lam) or args.lam <= 0:
        parser.error("lr and lam must be finite and positive")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source_root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve(), source_root / "scripts" / "gwt_abstract_common.py",
             source_root / "scripts" / "bench_gwt_replay.py"]
    paths += sorted((source_root / "adhara_core").glob("*.py"))
    manifest = {str(path.relative_to(source_root)): digest_file(path) for path in paths}
    write_json(root / "plan.json", dict(
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        train_pid=os.getpid(), protocol=PROTOCOL, source_manifest=manifest,
        arms=dict(plain="CE", mean="CE + lam * (1 - cos(head(h_q), s_batch_mean))",
                  shuffled="CE + lam * (1 - cos(head(h_q), s_other_row))",
                  hypothesis="CE + lam * (1 - cos(head(h_q), s_own))"),
        gates=dict(train_learning="train macro accuracy over swap/rev/same/low >= 0.8 in every arm",
                   leakage_control="combo accuracy on the arbitrary table mix <= 0.2 in every arm",
                   hypothesis_beats_mean="combo verifier accuracy of the hypothesis above the constant-signature verifier",
                   hypothesis_beats_shuffled="combo verifier accuracy of the hypothesis arm above the shuffled arm",
                   signature_consistency="teacher-forced and realized true signatures agree (cos >= 0.99)"),
        limits=["synthetic rule world of five relations; not natural language or open-domain reasoning",
                "unseen-symbol rows are byte-level and at the floor; reported, not interpreted",
                "the verifier chooses inside a complete candidate set, which real decoding does not provide",
                "lam and the step budget were fixed on development seeds 101/102 and never tuned on these seeds",
                "eight seeds support paired descriptive statistics, not a general claim about the mechanism",
                "not resumable; use a new exclusive output directory after interruption"],
        environment=dict(python=sys.version, executable=sys.executable, torch=torch.__version__,
                         device=args.device, threads=args.threads, pid=os.getpid())))
    reports = [run_seed(seed, args, root) for seed in args.seeds]
    unchanged = all(digest_file(source_root / name) == value for name, value in manifest.items())
    if not unchanged:
        raise RuntimeError("source changed during experiment; do not interpret the run")
    summary = aggregate(reports)
    summary.update(source_unchanged=unchanged, source_manifest=manifest)
    write_json(root / "summary.json", summary)
    print(json.dumps(dict(seeds=summary["seeds"], gates=summary["gates"],
                          open=[summary["hypothesis_minus_plain"].get("combo_open_accuracy"),
                                summary["hypothesis_minus_shuffled"].get("combo_open_accuracy")]),
                     ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
