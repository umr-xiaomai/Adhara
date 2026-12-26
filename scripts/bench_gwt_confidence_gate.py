"""Confidence gate: run a second routing step only when the first one is surprised.

Eden's ConfidenceGate (models/gates.py) is control flow, not a feature
transform: when a source predicts its own input well the agent commits to what
it believes, otherwise surprise is allowed to drive it. Its decisive control is
a RANDOM gate with a matched open rate. If the real gate beats "never escalate"
but not the random gate, the benefit comes from escalating sometimes, not from
the logical condition.

The model is trained at both depths so neither is out of distribution. For
every row the depth-1 pass produces a draft and two label-free surprise
readings: the mean self prediction error along its own committed path, and the
entropy of the first answer distribution. Rows above a quantile of their own
split are escalated to depth 2. Real and random gates escalate exactly the same
number of rows.

    always1  draft only                  always2  deep pass only
    real     escalate the most surprised k rows
    random   escalate a seeded random set of k rows
    oracle   the better reply per row (needs labels; reference only)

Run with ``python -B -m scripts.bench_gwt_confidence_gate``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from adhara_core import AdharaSRG
from scripts import gwt_abstract_common as common
from scripts.bench_gwt_replay import digest_file, write_json


RULED = ("swap", "rev", "same", "low")
STATS = ("self_pe", "first_entropy")
RATES = (0.25, 0.5, 0.75)
PRIMARY = ("self_pe", 0.5)
BASE = ("always1", "always2", "oracle")
POLICIES = BASE + tuple(f"{stat}_{gate}" for stat in STATS for gate in ("real", "random"))


def _rate(indices: list[int], field: str, rows: list[dict], stats: list[dict]):
    """Exact match, or balanced accuracy for the class-imbalanced ``same`` rows."""
    if not indices:
        return None
    if rows[indices[0]]["rule"] != "same":
        return statistics.mean(float(stats[i][field]) for i in indices)
    yes = [float(stats[i][field]) for i in indices if rows[i]["answer"] == "yes"]
    no = [float(stats[i][field]) for i in indices if rows[i]["answer"] == "no"]
    return statistics.mean([statistics.mean(yes), statistics.mean(no)]) if yes and no else None


def _mean(indices: list[int], field: str, stats: list[dict]):
    values = [stats[i][field] for i in indices if math.isfinite(stats[i][field])]
    return statistics.mean(values) if values else None


def decisions_for(stats: list[dict], rate: float, seed: int, label: str) -> dict[str, set[int]]:
    """Which rows each policy escalates. Real and random gates share one count."""
    n = len(stats)
    k = min(n, int(math.ceil(rate * n - 1e-9)))
    out = dict(always1=set(), always2=set(range(n)),
               oracle={i for i in range(n) if not stats[i]["correct1"]})
    for stat in STATS:
        # An empty draft has no reading and is certainly wrong: it escalates first.
        order = sorted(range(n), key=lambda i: (-(stats[i][stat] if math.isfinite(stats[i][stat]) else math.inf), i))
        out[f"{stat}_real"] = set(order[:k])
        out[f"{stat}_random"] = set(random.Random(f"{seed}/{label}/{stat}/{rate}").sample(range(n), k))
    return out


def score_split(rows: list[dict], stats: list[dict], rate: float, seed: int, label: str) -> dict:
    """Per-rule accuracy of every policy at one escalation rate."""
    decisions = decisions_for(stats, rate, seed, label)
    # A policy's reply is the deep one where it escalated and the draft elsewhere.
    # Score that reply over the whole rule at once: averaging per-subset balanced
    # accuracies would not be the balanced accuracy of the mixed policy.
    gated = {name: [dict(s, final=(s["correct2"] if i in chosen else s["correct1"]))
                    for i, s in enumerate(stats)]
             for name, chosen in decisions.items() if name not in BASE}
    by_rule = {}
    for rule in RULED:
        indices = [i for i, row in enumerate(rows) if row["rule"] == rule]
        if not indices:
            continue
        entry = dict(total=len(indices), always1=_rate(indices, "correct1", rows, stats),
                     always2=_rate(indices, "correct2", rows, stats), oracle=_rate(indices, "oracle", rows, stats),
                     disagreement=statistics.mean(stats[i]["reply1"] != stats[i]["reply2"] for i in indices))
        for name, policy in gated.items():
            entry[name] = _rate(indices, "final", rows, policy)
            entry[f"{name}_escalated"] = sum(1 for i in indices if i in decisions[name]) / len(indices)
        by_rule[rule] = entry
    return by_rule


def depth_probe(model, tok, rows: list[dict], seed: int, depths=(1, 2)) -> tuple[list[dict], dict]:
    """Draft at the base depth, deep pass at the top depth, and every gate table.

    Field names keep the suffixes 1 and 2: ``reply1`` is the base-depth draft and
    ``reply2`` the deep reply, whatever the two depths are.
    """
    base, deep = min(depths), max(depths)
    replies1, self_pe, first_entropy = common.batched_greedy(model, tok, rows, steps=base, with_stats=True)
    replies2 = common.batched_greedy(model, tok, rows, steps=deep)
    stats = []
    for row, r1, r2, pe, ent in zip(rows, replies1, replies2, self_pe, first_entropy, strict=True):
        correct1, correct2 = r1 == row["answer"], r2 == row["answer"]
        stats.append(dict(reply1=r1, reply2=r2, correct1=correct1, correct2=correct2,
                          oracle=correct1 or correct2, self_pe=pe, first_entropy=ent))
    table = {}
    for split in common.SPLITS:
        indices = [i for i, row in enumerate(rows) if row["split"] == split]
        if not indices:
            continue
        sub_rows, sub_stats = [rows[i] for i in indices], [stats[i] for i in indices]
        entry = dict(total=len(indices))
        for rule in (*RULED, "mix"):
            ids = [i for i, row in enumerate(sub_rows) if row["rule"] == rule]
            if ids:
                entry[rule] = dict(always1=_rate(ids, "correct1", sub_rows, sub_stats),
                                   always2=_rate(ids, "correct2", sub_rows, sub_stats))
        # Signal check: does surprise separate wrong drafts from right ones?
        entry["surprise"] = {
            rule: dict(
                self_pe_wrong=_mean([i for i, s in enumerate(sub_stats) if sub_rows[i]["rule"] == rule and not s["correct1"]], "self_pe", sub_stats),
                self_pe_right=_mean([i for i, s in enumerate(sub_stats) if sub_rows[i]["rule"] == rule and s["correct1"]], "self_pe", sub_stats),
                entropy_wrong=_mean([i for i, s in enumerate(sub_stats) if sub_rows[i]["rule"] == rule and not s["correct1"]], "first_entropy", sub_stats),
                entropy_right=_mean([i for i, s in enumerate(sub_stats) if sub_rows[i]["rule"] == rule and s["correct1"]], "first_entropy", sub_stats))
            for rule in RULED}
        for rate in RATES:
            entry[f"rate_{rate}"] = score_split(sub_rows, sub_stats, rate, seed, split)
        table[split] = entry
    return stats, table


def composites(table: dict) -> dict:
    """One scalar per (split, policy) and per (split, rate, policy), macro over the ruled relations."""
    out = {}
    for split, entry in table.items():
        if all(rule in entry for rule in RULED):
            out[f"{split}/always1"] = statistics.mean(entry[rule]["always1"] for rule in RULED)
            out[f"{split}/always2"] = statistics.mean(entry[rule]["always2"] for rule in RULED)
            if all(f"rate_{RATES[0]}" in entry for _ in (0,)):
                out[f"{split}/oracle"] = statistics.mean(entry[f"rate_{RATES[0]}"][rule]["oracle"] for rule in RULED)
            gaps = [entry["surprise"][rule]["self_pe_wrong"] - entry["surprise"][rule]["self_pe_right"]
                    for rule in RULED if entry["surprise"][rule]["self_pe_wrong"] is not None
                    and entry["surprise"][rule]["self_pe_right"] is not None]
            out[f"{split}/surprise_gap"] = statistics.mean(gaps) if gaps else 0.0
        for rate in RATES:
            by_rule = entry.get(f"rate_{rate}")
            if not by_rule:
                continue
            for policy in POLICIES:
                if policy in BASE:
                    continue
                values = [by_rule[rule][policy] for rule in RULED
                          if rule in by_rule and by_rule[rule][policy] is not None]
                if len(values) == len(RULED):
                    out[f"{split}/{rate}/{policy}"] = statistics.mean(values)
            if all(rule in by_rule for rule in RULED):
                out[f"{split}/{rate}/disagreement"] = statistics.mean(by_rule[rule]["disagreement"] for rule in RULED)
                # No policy can beat taking the better reply per row. A good gate
                # may beat both fixed depths, so only the oracle bounds it.
                top = statistics.mean(by_rule[rule]["oracle"] for rule in RULED)
                for stat in STATS:
                    for kind in ("real", "random"):
                        key = f"{split}/{rate}/{stat}_{kind}"
                        if key in out and out[key] > top + 1e-9:
                            raise AssertionError("a gated policy scored above the per-row oracle")
    return out


def seed_gates(table: dict) -> dict:
    train, combo = table.get("train", {}), table.get("combo", {})
    ruled = [rule for rule in RULED if rule in combo]
    learned = all(rule in train for rule in RULED) and statistics.mean(
        train[rule]["always2"] for rule in RULED) >= 0.8
    return dict(train_learning=learned,
                leakage_control=("mix" in combo and combo["mix"]["always2"] <= 0.2),
                depth_room=(len(ruled) == len(RULED) and statistics.mean(
                    combo[f"rate_{PRIMARY[1]}"][rule]["disagreement"] for rule in RULED) >= 0.05))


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
    write_json(eval_path, dict(seed=seed, rows=evals, depths=list(args.depths)))
    write_json(seed_dir / "dataset.json", data)
    depths = [random.Random(seed + 900 + step).choice(args.depths) for step in range(args.steps)]
    write_json(seed_dir / "depths.json", depths)
    model = common.make_model(tok).to(args.device)
    history = common.train(model, tok, train_rows, steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                           seed=seed, width=width, depths=depths)
    model.eval()
    path = seed_dir / "mixed_depth"
    model.save_checkpoint(path, tok)
    initial = common.model_signature(model)
    stats, table = depth_probe(model, tok, evals, seed, args.depths)
    if common.model_signature(model) != initial:
        raise AssertionError("evaluation mutated parameters or routing buffers")
    cold_path = seed_dir / "mixed_depth_cold.json"
    command = [sys.executable, "-B", "-m", "scripts.bench_gwt_confidence_gate", "--cold-eval", str(path),
               "--eval-rows", str(eval_path), "--cold-output", str(cold_path), "--threads", str(args.threads),
               "--device", args.device]
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[1])
    actual = json.loads(cold_path.read_text(encoding="utf-8"))
    if actual["pid"] == os.getpid():
        raise AssertionError("cold evaluation did not use an independent process")
    for warm_row, cold_row in zip(stats, actual["stats"], strict=True):
        for field in ("reply1", "reply2", "correct1", "correct2"):
            if warm_row[field] != cold_row[field]:
                raise AssertionError(f"cold decoding changed: {field}")
        for field in STATS:
            if not math.isclose(warm_row[field], cold_row[field], rel_tol=1e-5, abs_tol=1e-6):
                raise AssertionError(f"cold surprise statistic changed: {field}")
    if json.dumps(table, sort_keys=True) != json.dumps(actual["table"], sort_keys=True):
        raise AssertionError("cold gate table changed")
    flat = composites(table)
    report = dict(seed=seed, width=width, vocab_size=tok.vocab_size, budget=history["budget"], loss=history["loss"],
                  depths=list(args.depths), depth_counts={str(d): depths.count(d) for d in args.depths},
                  table=table, composites=flat, stats=stats,
                  gates=seed_gates(table), cold=dict(pid=actual["pid"]), parameters=model.parameter_report(),
                  checkpoint_sha256={p.name: digest_file(p) for p in sorted(path.iterdir())},
                  seconds=time.perf_counter() - started)
    write_json(seed_dir / "report.json", report)
    view = {k: round(v, 4) for k, v in flat.items()
            if k.startswith("combo/") and (k.count("/") == 1 or k.startswith("combo/0.5/"))}
    print(json.dumps(dict(seed=seed, gates=report["gates"], combo=view)), flush=True)
    return report


def paired(reports: list[dict], key_a: str, key_b: str) -> dict:
    return common.summarize([r["composites"][key_a] - r["composites"][key_b] for r in reports])


def aggregate(reports: list[dict]) -> dict:
    keys = sorted(reports[0]["composites"])
    stat, rate = PRIMARY
    prefix = f"combo/{rate}"
    return dict(
        n_seeds=len(reports), seeds=[r["seed"] for r in reports],
        mean_metrics={k: statistics.mean(r["composites"][k] for r in reports) for k in keys},
        primary=dict(
            real_minus_random=paired(reports, f"{prefix}/{stat}_real", f"{prefix}/{stat}_random"),
            real_minus_always1=paired(reports, f"{prefix}/{stat}_real", "combo/always1"),
            real_minus_always2=paired(reports, f"{prefix}/{stat}_real", "combo/always2"),
            always2_minus_always1=paired(reports, "combo/always2", "combo/always1"),
            surprise_gap=common.summarize([r["composites"]["combo/surprise_gap"] for r in reports])),
        secondary={f"{s}@{r}/{p}_minus_random": paired(reports, f"combo/{r}/{p}_real", f"combo/{r}/{p}_random")
                   for s in ("combo",) for r in RATES for p in STATS},
        gates={name: all(r["gates"][name] for r in reports) for name in reports[0]["gates"]},
        gates_per_seed={name: [r["gates"][name] for r in reports] for name in reports[0]["gates"]},
        independent_units="seeds, not rows or rules",
        cost_model="always1 runs the base depth per token, always2 the top depth; an escalated row costs a "
                   "base-depth draft plus a top-depth pass",
        limits=["synthetic rule world of four rule-based relations; not natural language",
                "the surprise readings are label-free; an overconfident wrong draft is invisible to any confidence gate",
                "the oracle needs labels and is a reference, not a policy",
                "the gate rate is a quantile of the split's own statistics; real and random escalate the same count",
                "depth mix, step budget and rates were fixed on development seeds and never tuned on these seeds",
                "eight seeds support paired descriptive statistics, not a general claim",
                "not resumable; use a new exclusive output directory after interruption"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[81, 82, 83, 84, 85, 86, 87, 88])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2],
                        help="routing depths mixed during training; the gate runs between min and max")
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
        if not args.eval_rows or not args.cold_output:
            parser.error("cold evaluation requires rows and output")
        model, tok = AdharaSRG.load_checkpoint(args.cold_eval, device=args.device)
        payload = json.loads(args.eval_rows.read_text(encoding="utf-8"))
        stats, table = depth_probe(model, tok, payload["rows"], payload["seed"], payload.get("depths", (1, 2)))
        write_json(args.cold_output, dict(pid=os.getpid(), stats=stats, table=table))
        return
    if not args.out:
        parser.error("--out is required")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be nonempty and distinct")
    if min(args.steps, args.batch_size) < 1:
        parser.error("budgets must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    if len(set(args.depths)) < 2 or min(args.depths) < 1:
        parser.error("depths need at least two distinct values >= 1")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source_root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve(), source_root / "scripts" / "gwt_abstract_common.py",
             source_root / "scripts" / "bench_gwt_replay.py"]
    paths += sorted((source_root / "adhara_core").glob("*.py"))
    manifest = {str(path.relative_to(source_root)): digest_file(path) for path in paths}
    write_json(root / "plan.json", dict(
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        train_pid=os.getpid(),
        protocol="one mixed-depth model per seed; label-free surprise gates against count-matched random gates",
        source_manifest=manifest,
        primary=f"combo accuracy: the {PRIMARY[0]} real gate minus the random gate at rate {PRIMARY[1]}",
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
                          primary=summary["primary"]), ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
