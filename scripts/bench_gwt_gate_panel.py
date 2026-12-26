"""Confidence gate with a branch that has room: a same-world panel.

Round three found that a second routing step repairs almost nothing, so no gate
could be judged there. Here the expensive branch is four sibling models of the same
world voting on the reply, and the cheap draft is the ungrown ``none`` model of the
same seed. All five are the checkpoints of the round-three forging experiment; each
is reloaded here from its three portable files, so this run is itself a cold
evaluation of the source checkpoints.

For every row the draft model produces a reply and two label-free surprise readings:
the mean negative log-probability of the tokens it committed to (self prediction
error) and the entropy of the first answer distribution. Rows above a quantile of
their split consult the panel. Real and random gates escalate exactly the same
number of rows.

    draft    the ``none`` model only                panel   the plurality of the four siblings
    real     escalate the most surprised k rows      random  a seeded random set of k rows
    oracle   the better reply per row (needs labels; reference only)

The panel is a stand-in for a deliberative branch, not an internal mode of one
model: it asks whether the surprise reading of a draft picks the rows where a
costlier branch helps, better than a count-matched random choice.

Run with ``python -B -m scripts.bench_gwt_gate_panel --source-run <forge run> --out work/<new>``.
The source runs are read; nothing is written into them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import torch

from adhara_core import AdharaSRG
from scripts import bench_gwt_confidence_gate as gate
from scripts import gwt_abstract_common as common
from scripts import gwt_round4_common as r4
from scripts.bench_gwt_replay import digest_file, write_json

ARMS = ("none", *r4.PANEL)
PORTABLE = ["config.json", "model.pt", "tokenizer.json"]
SPLITS = ("train", "combo")
PROTOCOL = (
    "evaluation only: the five checkpoints of each round-three forging seed are reloaded and "
    "re-decoded; the draft is the none model, the panel is the plurality of the four grown arms; "
    "label-free surprise gates against count-matched random gates; no model is trained")
GATES = dict(
    checkpoints_intact="every source checkpoint file hashes to the value recorded by the source run",
    replies_reproduced="every reloaded model reproduces the replies the source run saved",
    source_learning="the source run passed its learning and leakage gates for the none arm",
    branch_room="a perfect gate could gain at least 0.02 on the combo macro accuracy of the four rules")
PRIMARY = (
    "the self-prediction-error gate minus the count-matched random gate on the combo macro accuracy, "
    "averaged over the three budgets (25, 50 and 75 percent)")
LIMITS = [
    "the panel is four sibling models, not an internal mode of one model; it stands in for a branch that costs more and answers differently",
    "the surprise readings are label-free; an overconfident wrong draft is invisible to any confidence gate",
    "the oracle needs labels and is a reference, not a policy",
    "the gate rate is a quantile of the split's own statistics; real and random escalate the same count",
    "the room threshold and the rates were fixed before this run; the source seeds are those of round three",
    "eight seeds support paired descriptive statistics, not a general claim",
    "not resumable; use a new exclusive output directory after interruption",
]
COST = ("a draft is one pass of the 99,342-parameter model; an escalated row adds four passes "
        "of 112,782-parameter models")


def finite(value: float):
    return float(value) if math.isfinite(value) else None


def seed_dirs(source_runs: list[Path], seeds: list[int] | None = None) -> list[Path]:
    found = [p for run in source_runs for p in run.iterdir() if p.is_dir() and (p / "report.json").exists()]
    if seeds:
        found = [p for p in found if int(p.name) in seeds]
    seeds = [int(p.name) for p in found]
    if len(set(seeds)) != len(seeds):
        raise ValueError("a seed appears in more than one source run")
    return sorted(found, key=lambda p: int(p.name))


def seed_gates(source: dict, composites: dict, reproduced: dict, intact: dict) -> dict:
    own = source["gates"]
    return dict(
        checkpoints_intact=all(intact[arm] for arm in ARMS),
        replies_reproduced=all(reproduced[arm] for arm in ARMS),
        source_learning=bool(own["train_learning/none"] and own["leakage_control/none"]),
        branch_room=composites["combo/oracle"] - composites["combo/always1"] >= 0.02)


def run_seed(seed_dir: Path, args, root: Path) -> dict:
    started = time.perf_counter()
    seed = int(seed_dir.name)
    out_dir = root / str(seed)
    out_dir.mkdir()
    source = json.loads((seed_dir / "report.json").read_text(encoding="utf-8"))
    rows = json.loads((seed_dir / "eval_rows.json").read_text(encoding="utf-8"))["rows"]
    replies, reproduced, intact, hashes = {}, {}, {}, {}
    for arm in ARMS:
        folder, saved = seed_dir / arm, source["arms"][arm]
        hashes[arm] = {name: digest_file(folder / name) for name in PORTABLE}
        intact[arm] = all(hashes[arm][name] == saved["checkpoint_sha256"].get(name) for name in PORTABLE)
        model, tok = AdharaSRG.load_checkpoint(folder, device=args.device)
        replies[arm] = common.batched_greedy(model, tok, rows)
        reproduced[arm] = replies[arm] == [row["reply"] for row in saved["evaluation"]["answers"]]
        del model
    model, tok = AdharaSRG.load_checkpoint(seed_dir / "none", device=args.device)
    again, self_pe, first_entropy = common.batched_greedy(model, tok, rows, with_stats=True)
    reproduced["none"] = reproduced["none"] and again == replies["none"]
    del model
    votes = [[replies[arm][i] for arm in r4.PANEL] for i in range(len(rows))]
    stats = r4.panel_stats(rows, replies["none"], (self_pe, first_entropy), votes)
    table = {split: r4.panel_entry(rows, stats, seed, split) for split in SPLITS}
    composites = gate.composites(table)
    gates = seed_gates(source, composites, reproduced, intact)
    print(json.dumps(dict(seed=seed, gates=gates,
                          combo={key: round(value, 4) for key, value in composites.items()
                                 if key in ("combo/always1", "combo/always2", "combo/oracle", "combo/surprise_gap",
                                            "combo/0.5/self_pe_real", "combo/0.5/self_pe_random")})), flush=True)
    return dict(
        seed=seed, source_run=str(seed_dir.parent), rows=len(rows), depths=["draft", "panel"],
        # Missing readings are stored as null; the gate functions read them as "escalate first".
        stats=[dict(item, self_pe=finite(item["self_pe"]), first_entropy=finite(item["first_entropy"]))
               for item in stats],
        table=table, composites=composites, gates=gates,
        reproduced=reproduced, intact=intact, checkpoint_sha256=hashes, source_gates=source["gates"],
        seconds=time.perf_counter() - started)


def write_report(report: dict, root: Path) -> None:
    write_json(root / str(report["seed"]) / "report.json", report)


def flat(report: dict) -> dict:
    """Every composite, plus the rule-level cells of the combo split."""
    out = dict(report["composites"])
    combo = report["table"]["combo"]
    for rule in r4.RULED:
        for field in ("always1", "always2", "oracle"):
            out[f"combo/{rule}/{field}"] = combo[rule][field]
        for rate in gate.RATES:
            by_rule = combo[f"rate_{rate}"][rule]
            for name, value in by_rule.items():
                out[f"combo/{rate}/{rule}/{name}"] = value
    return out


def contrast(reports: list[dict], first: str, second: str) -> dict:
    return common.summarize([flat(r)[first] - flat(r)[second] for r in reports])


def aggregate(reports: list[dict]) -> dict:
    keys = sorted(flat(reports[0]))
    means = {key: statistics.mean(flat(r)[key] for r in reports) for key in keys}
    secondary = {}
    for rate in gate.RATES:
        for stat in gate.STATS:
            real, random = f"combo/{rate}/{stat}_real", f"combo/{rate}/{stat}_random"
            secondary[f"combo@{rate}/{stat}"] = dict(
                real_minus_random=contrast(reports, real, random),
                real_minus_draft=contrast(reports, real, "combo/always1"),
                panel_minus_draft=contrast(reports, "combo/always2", "combo/always1"),
                low_real_minus_random=contrast(reports, f"combo/{rate}/low/{stat}_real",
                                               f"combo/{rate}/low/{stat}_random"))
    # The primary reading averages the three budgets: no rate is picked after the fact.
    per_rate = [secondary[f"combo@{rate}/self_pe"]["real_minus_random"]["per_seed"] for rate in gate.RATES]
    primary = dict(self_pe_real_minus_random_over_rates=common.summarize(
        [statistics.mean(values) for values in zip(*per_rate)]))
    return dict(
        n_seeds=len(reports), seeds=[r["seed"] for r in reports], mean_metrics=means,
        primary=primary, primary_definition=PRIMARY, secondary=secondary,
        surprise_gap=common.summarize([flat(r)["combo/surprise_gap"] for r in reports]),
        room=common.summarize([flat(r)["combo/oracle"] - flat(r)["combo/always1"] for r in reports]),
        gates={name: all(r["gates"][name] for r in reports) for name in reports[0]["gates"]},
        gates_per_seed={name: [r["gates"][name] for r in reports] for name in reports[0]["gates"]},
        independent_units="seeds, not rows or rules", cost_model=COST, limits=LIMITS)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-run", type=Path, action="append", required=True,
                        help="a round-three forging run directory (read-only); repeatable")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="*", default=None,
                        help="only these seeds of the source runs (default: every finished seed)")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "xpu"), default="cpu")
    args = parser.parse_args(argv)
    if not args.out:
        parser.error("--out is required")
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    common.device_check(parser, args.device)
    found = seed_dirs([run.resolve() for run in args.source_run], args.seeds)
    if not found:
        parser.error("no finished seed directories in the source runs")
    root = args.out.resolve()
    for run in args.source_run:
        if root == run.resolve() or root in run.resolve().parents:
            parser.error("--out must be a new directory outside the source runs")
    root.mkdir(parents=True, exist_ok=False)
    source_root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve(), source_root / "scripts" / "gwt_round4_common.py",
             source_root / "scripts" / "gwt_abstract_common.py",
             source_root / "scripts" / "bench_gwt_confidence_gate.py",
             source_root / "scripts" / "bench_gwt_replay.py"]
    paths += sorted((source_root / "adhara_core").glob("*.py"))
    manifest = {str(path.relative_to(source_root)): digest_file(path) for path in paths}
    write_json(root / "plan.json", dict(
        options={k: [str(v) if isinstance(v, Path) else v for v in vs] if isinstance(vs, list)
                 else str(vs) if isinstance(vs, Path) else vs for k, vs in vars(args).items()},
        train_pid=os.getpid(), protocol=PROTOCOL, primary=PRIMARY, source_manifest=manifest, gates=GATES,
        limits=LIMITS,
        source_runs=[dict(run=str(run), seeds=[int(p.name) for p in found if p.parent == run],
                          plan_sha256=digest_file(run / "plan.json"))
                     for run in sorted({p.parent for p in found})],
        environment=dict(python=sys.version, executable=sys.executable, torch=torch.__version__,
                         device=args.device, threads=args.threads, pid=os.getpid())))
    reports = [run_seed(seed_dir, args, root) for seed_dir in found]
    for report in reports:
        write_report(report, root)
    unchanged = all(digest_file(source_root / name) == value for name, value in manifest.items())
    if not unchanged:
        raise RuntimeError("source changed during experiment; do not interpret the run")
    summary = aggregate(reports)
    summary.update(source_unchanged=unchanged, source_manifest=manifest)
    write_json(root / "summary.json", summary)
    primary = summary["primary"]["self_pe_real_minus_random_over_rates"]
    print(json.dumps(dict(seeds=summary["seeds"], gates=summary["gates"], room=round(summary["room"]["mean"], 4),
                          real_minus_random_over_rates=dict(mean=round(primary["mean"], 4), t=primary["t"],
                                                            per_seed=[round(v, 4) for v in primary["per_seed"]])),
                     ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
