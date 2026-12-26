"""Read-only audit of the abstract-relations transplant runs (stdlib only).

Nothing is taken from the training process on trust: the audit re-reads the
saved plan, data and per-row answers, recomputes every headline number from
the rows, and checks the properties the experiments rely on (no held-out
combination was trained for its rule, equal budgets, count-matched gates,
independent cold processes, unchanged sources). It never loads a model and
never reruns an optimizer.

    python -B -m scripts.audit_gwt_abstract work/<run> --kind hypothesis --out work/<new>.json

The output must be a new file outside the audited run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path

SPLITS = ("train", "combo", "symbol")
RULED = ("swap", "rev", "same", "low")
SYMBOLS = ("nava", "telu", "mori", "paku", "sena", "daro", "luma", "veki",
           "rima", "sori", "keto", "faro", "gida", "huno", "jale", "ypon",
           "bexi", "cuma", "dwir", "zofa")
HYPOTHESIS_ARMS = ("plain", "mean", "shuffled", "hypothesis")
FORGE_ARMS = ("none", "variance", "surprise", "surprise_axis", "random")
GATE_RATES = ("0.25", "0.5", "0.75")
GATE_POLICIES = ("self_pe_real", "self_pe_random", "first_entropy_real", "first_entropy_random")
PORTABLE = ["config.json", "model.pt", "tokenizer.json"]
LIMITATIONS = [
    "statistics are recomputed from saved rows; no model is reloaded, no reply regenerated, no optimizer rerun",
    "the curriculum rebuild repeats the generator's logic inside this file: it confirms what was saved, "
    "not what the generator ought to have done",
    "gate escalation sets are not saved; they are regenerated from the saved readings with the declared rule, "
    "which shows the rule was applied and that real and random gates escalated equal numbers of rows",
    "a passed audit shows that records and artefacts agree with each other, not that the mechanism works",
]


class Audit:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def check(self, name: str, ok, detail=None) -> bool:
        self.checks.append(dict(name=name, passed=bool(ok), **({"detail": detail} if detail is not None else {})))
        return bool(ok)

    def report(self, run: Path) -> dict:
        failures = [c for c in self.checks if not c["passed"]]
        return dict(status="passed_with_limitations" if not failures else "failed", run=str(run),
                    checks_passed=len(self.checks) - len(failures), checks_failed=len(failures),
                    failures=failures, checks=self.checks, limitations=LIMITATIONS)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b, tol: float = 1e-9) -> bool:
    return isinstance(a, (int, float)) and math.isfinite(a) and abs(a - b) <= tol


def accuracy(rows: list[dict], field: str) -> float:
    """Exact match, or balanced accuracy when every row of the group is a ``same`` row."""
    values = [float(row[field]) for row in rows]
    if rows and all(row["rule"] == "same" for row in rows):
        yes = [float(row[field]) for row in rows if row["answer"] == "yes"]
        no = [float(row[field]) for row in rows if row["answer"] == "no"]
        return statistics.mean([statistics.mean(yes), statistics.mean(no)])
    return statistics.mean(values)


def rebuild_world(seed: int) -> dict:
    """The curriculum as the generator defines it, written out again for the audit."""
    rng = random.Random(seed)
    seen, unseen = list(SYMBOLS[:16]), list(SYMBOLS[16:])
    order = list(seen)
    rng.shuffle(order)
    rank = {name: index for index, name in enumerate(order)}
    mix = {f"{a} {b}": rng.choice(seen) for a in seen for b in seen if a != b}
    rows = {split: [] for split in SPLITS}

    def add(rule, split, args, answer):
        rows[split].append(dict(rule=rule, split=split, args=list(args),
                                query=f"{rule} {' '.join(args)} ->", answer=answer))

    def pairs():
        out = [(a, b) for a in seen for b in seen if a != b]
        rng.shuffle(out)
        return out

    for rule in ("swap", "low", "mix"):
        for index, (a, b) in enumerate(pairs()):
            split = "combo" if index < 60 else "train"
            answer = {"swap": f"{b} {a}", "low": a if rank[a] < rank[b] else b, "mix": mix[f"{a} {b}"]}[rule]
            add(rule, split, (a, b), answer)
    triples = [(a, b, c) for a in seen for b in seen if b != a for c in seen if c not in (a, b)]
    rng.shuffle(triples)
    for index, (a, b, c) in enumerate(triples[:480]):
        add("rev", "combo" if index < 96 else "train", (a, b, c), f"{c} {b} {a}")
    equal = [(a, a) for a in seen]
    rng.shuffle(equal)
    for a, _ in equal[:8]:
        for _ in range(15):
            add("same", "train", (a, a), "yes")
    for a, _ in equal[8:]:
        add("same", "combo", (a, a), "yes")
    for index, (a, b) in enumerate(pairs()):
        add("same", "combo" if index < 120 else "train", (a, b), "no")
    for a in unseen:
        add("same", "symbol", (a, a), "yes")
        for b in unseen:
            if a != b:
                add("same", "symbol", (a, b), "no")
                add("swap", "symbol", (a, b), f"{b} {a}")
                for c in unseen:
                    if c not in (a, b):
                        add("rev", "symbol", (a, b, c), f"{c} {b} {a}")
    for split in SPLITS:
        rng.shuffle(rows[split])
    return dict(rows=rows, rank=rank, mix=mix, seen=seen, unseen=unseen,
                train_queries=sorted(row["query"] for row in rows["train"]))


def audit_seed_data(audit: Audit, seed_dir: Path, seed: int) -> list[dict]:
    data = load(seed_dir / "dataset.json")
    audit.check(f"{seed}/curriculum_rebuild", data == rebuild_world(seed))
    for rule, held_count in (("swap", 60), ("low", 60), ("mix", 60), ("rev", 96)):
        trained = {tuple(row["args"]) for row in data["rows"]["train"] if row["rule"] == rule}
        held = [row for row in data["rows"]["combo"] if row["rule"] == rule]
        audit.check(f"{seed}/no_held_out_{rule}_combination_trained",
                    len(held) == held_count and not any(tuple(row["args"]) in trained for row in held))
    unequal = {tuple(row["args"]) for row in data["rows"]["train"] if row["rule"] == "same"}
    audit.check(f"{seed}/no_held_out_same_pair_trained",
                all(tuple(row["args"]) not in unequal for row in data["rows"]["combo"]
                    if row["rule"] == "same" and row["answer"] == "no"))
    trained_equal = {row["args"][0] for row in data["rows"]["train"] if row["rule"] == "same" and row["answer"] == "yes"}
    audit.check(f"{seed}/held_out_equal_pairs_unseen",
                len(trained_equal) == 8 and all(row["args"][0] not in trained_equal
                                                for row in data["rows"]["combo"]
                                                if row["rule"] == "same" and row["answer"] == "yes"))
    seen_names = {name for row in data["rows"]["train"] for name in row["args"]}
    audit.check(f"{seed}/unseen_symbols_never_trained",
                seen_names == set(SYMBOLS[:16])
                and all(set(row["args"]) <= set(SYMBOLS[16:]) for row in data["rows"]["symbol"]))
    mix_held = [row for row in data["rows"]["combo"] if row["rule"] == "mix"]
    audit.check(f"{seed}/mix_answers_come_from_the_table_only",
                all(row["answer"] == data["mix"][" ".join(row["args"])] for row in mix_held))
    payload = load(seed_dir / "eval_rows.json")
    expected = [dict(row) for split in SPLITS for row in data["rows"][split]]
    audit.check(f"{seed}/eval_rows_follow_the_dataset", payload["rows"] == expected and payload["seed"] == seed)
    return expected


def audit_checkpoint(audit: Audit, label: str, folder: Path, hashes: dict) -> None:
    names = sorted(p.name for p in folder.iterdir())
    audit.check(f"{label}/three_portable_files", names == PORTABLE, str(names))
    audit.check(f"{label}/checkpoint_hashes",
                names == PORTABLE and all(sha256(folder / n) == hashes.get(n) for n in PORTABLE))


def audit_cold(audit: Audit, label: str, cold: dict, train_pid: int, pids: list) -> None:
    pid = cold.get("pid")
    audit.check(f"{label}/cold_pid_independent", isinstance(pid, int) and pid != train_pid and pid not in pids)
    pids.append(pid)


def audit_groups(audit: Audit, label: str, answers: list[dict], groups: dict, nll_tol: float = 1e-9) -> None:
    """Every split/rule cell must equal what the saved rows say."""
    for key, cell in groups.items():
        if not isinstance(cell, dict):
            continue
        subset = [row for row in answers if f"{row['split']}/{row['rule']}" == key]
        ok = len(subset) == cell["total"] and close(accuracy(subset, "correct"), cell["accuracy"])
        ok = ok and close(statistics.mean(r["answer_nll"] for r in subset), cell["answer_nll"], nll_tol)
        if "correct_hyp" in answers[0]:
            ok = ok and close(accuracy(subset, "correct_hyp"), cell["hyp_selection"])
            ok = ok and close(accuracy(subset, "correct_nll"), cell["nll_selection"])
            ok = ok and close(accuracy(subset, "correct_mean"), cell["mean_selection"])
        audit.check(f"{label}/{key}_recomputed", ok)


def seed_dirs(audit: Audit, run: Path, plan: dict, name: str) -> list[tuple[int, Path]]:
    """Every planned seed must have a finished report; anything else is a failed check."""
    out = []
    for seed in plan["options"]["seeds"]:
        seed_dir = run / str(seed)
        if not (seed_dir / "report.json").exists():
            audit.check(f"{seed}/{name}_report_complete", False, "no report.json in the seed directory")
            continue
        out.append((seed, seed_dir))
    return out


def audit_hypothesis(audit: Audit, run: Path, plan: dict, summary: dict) -> None:
    for seed, seed_dir in seed_dirs(audit, run, plan, "hypothesis"):
        audit_seed_data(audit, seed_dir, seed)
        report = load(seed_dir / "report.json")
        pids, budgets, mix = [], set(), []
        for arm in HYPOTHESIS_ARMS:
            item = report["arms"][arm]
            label = f"{seed}/{arm}"
            answers = item["evaluation"]["answers"]
            audit.check(f"{label}/rows_marked_correctly",
                        all(row["correct"] == (row["reply"] == row["answer"]) for row in answers))
            marked = all(row["correct_nll"] == (row["picked_nll"] == row["answer"])
                         and row["correct_mean"] == (row["picked_mean"] == row["answer"]) for row in answers)
            if arm == "plain":
                marked = marked and all("hyp_cos" not in row for row in answers)
            else:
                marked = marked and all("hyp_cos" in row and row["correct_hyp"] == (row["picked_hyp"] == row["answer"])
                                        for row in answers)
            audit.check(f"{label}/selections_marked_correctly", marked)
            audit_groups(audit, label, answers, item["evaluation"]["groups"])
            if arm != "plain":
                audit.check(f"{label}/realized_and_teacher_forced_signatures_agree",
                            all(row["signature_self_cos"] >= 0.99 for row in answers))
                # The saved margin and the saved pick must tell the same story:
                # the true answer is picked exactly when it leads its best rival.
                audit.check(f"{label}/hyp_margin_agrees_with_the_pick",
                            all((row["hyp_margin"] >= 0) == row["correct_hyp"] for row in answers))
            budgets.add(json.dumps(item["budget"], sort_keys=True))
            mix.append(item["evaluation"]["groups"]["combo/mix"]["accuracy"])
            audit_checkpoint(audit, label, seed_dir / arm, item["checkpoint_sha256"])
            audit_cold(audit, label, item["cold"], plan["train_pid"], pids)
        audit.check(f"{seed}/equal_training_budgets", len(budgets) == 1)
        audit.check(f"{seed}/optimizer_steps_as_planned",
                    json.loads(next(iter(budgets)))["optimizer_steps"] == plan["options"]["steps"])
        audit.check(f"{seed}/leakage_control", max(mix) <= 0.2, f"combo mix accuracy per arm {mix}")
        for name, value in report["gates"].items():
            audit.check(f"{seed}/gate_{name}", value)
        audit.check(f"{seed}/summary_lists_seed", seed in summary["seeds"] and summary["source_unchanged"] is True)


def audit_gate(audit: Audit, run: Path, plan: dict, summary: dict) -> None:
    for seed, seed_dir in seed_dirs(audit, run, plan, "gate"):
        eval_rows = audit_seed_data(audit, seed_dir, seed)
        report = load(seed_dir / "report.json")
        audit_checkpoint(audit, f"{seed}/mixed_depth", seed_dir / "mixed_depth", report["checkpoint_sha256"])
        audit_cold(audit, f"{seed}/mixed_depth", report["cold"], plan["train_pid"], [])
        stats, table = report["stats"], report["table"]
        # The row-indexed checks below only mean something when every evaluation row has a reading.
        aligned = len(stats) == len(eval_rows)
        audit.check(f"{seed}/stats_marked_correctly",
                    aligned
                    and all(s["correct1"] == (s["reply1"] == row["answer"])
                            and s["correct2"] == (s["reply2"] == row["answer"])
                            and s["oracle"] == (s["correct1"] or s["correct2"])
                            for s, row in zip(stats, eval_rows)))
        audit.check(f"{seed}/depths_as_planned", report["depths"] == plan["options"]["depths"])
        for split, entry in (table.items() if aligned else ()):
            ids = {rule: [i for i, row in enumerate(eval_rows) if row["split"] == split and row["rule"] == rule]
                   for rule in (*RULED, "mix")}
            for rule, cell in entry.items():
                if rule not in ids or not isinstance(cell, dict):
                    continue
                rows = [dict(stats[i], rule=rule, answer=eval_rows[i]["answer"]) for i in ids[rule]]
                audit.check(f"{seed}/{split}/{rule}/depths_recomputed",
                            close(accuracy(rows, "correct1"), cell["always1"])
                            and close(accuracy(rows, "correct2"), cell["always2"]))
            # Rows of one split, in probe order; decisions are positions in this list.
            sub = [i for i, row in enumerate(eval_rows) if row["split"] == split]
            n = len(sub)
            for rate in GATE_RATES:
                by_rule = entry.get(f"rate_{rate}")
                if not by_rule or not all(rule in by_rule for rule in RULED):
                    continue
                k = min(n, int(math.ceil(float(rate) * n - 1e-9)))
                # Regenerate the escalation sets with the declared rule: the k highest readings
                # against a seeded sample of the same size, both drawn over the whole split.
                regenerated = {}
                for stat in ("self_pe", "first_entropy"):
                    order = sorted(range(n), key=lambda pos: (
                        -(stats[sub[pos]][stat] if math.isfinite(stats[sub[pos]][stat]) else math.inf), pos))
                    drawn = random.Random(f"{seed}/{split}/{stat}/{rate}").sample(range(n), k)
                    regenerated[f"{stat}_real"] = {sub[pos] for pos in order[:k]}
                    regenerated[f"{stat}_random"] = {sub[pos] for pos in drawn}
                for policy, chosen in regenerated.items():
                    audit.check(f"{seed}/{split}/{rate}/{policy}_count_matched", len(chosen) == k,
                                f"{len(chosen)} escalated, k={k}")
                    audit.check(f"{seed}/{split}/{rate}/{policy}_escalation_sets_regenerated",
                                all(close(by_rule[rule][f"{policy}_escalated"],
                                          sum(1 for i in ids[rule] if i in chosen) / len(ids[rule]))
                                    for rule in RULED if ids[rule]))
                    top = statistics.mean(by_rule[rule]["oracle"] for rule in RULED)
                    audit.check(f"{seed}/{split}/{rate}/{policy}_under_oracle",
                                statistics.mean(by_rule[rule][policy] for rule in RULED) <= top + 1e-9)
                for rule in RULED:
                    rows = [dict(stats[i], rule=rule, answer=eval_rows[i]["answer"]) for i in ids[rule]]
                    wrong = [stats[i]["self_pe"] for i in ids[rule] if not stats[i]["correct1"] and math.isfinite(stats[i]["self_pe"])]
                    right = [stats[i]["self_pe"] for i in ids[rule] if stats[i]["correct1"] and math.isfinite(stats[i]["self_pe"])]
                    cell = entry["surprise"][rule]
                    expected = statistics.mean(wrong) if wrong else None
                    audit.check(f"{seed}/{split}/{rule}/surprise_gap_recomputed",
                                (expected is None and cell["self_pe_wrong"] is None)
                                or (expected is not None and cell["self_pe_wrong"] is not None
                                    and close(expected, cell["self_pe_wrong"], 1e-6)))
        mix = table["combo"]["mix"]["always2"]
        audit.check(f"{seed}/leakage_control", mix <= 0.2, f"combo mix accuracy at the top depth {mix}")
        audit.check(f"{seed}/summary_lists_seed", seed in summary["seeds"] and summary["source_unchanged"] is True)


def audit_forge(audit: Audit, run: Path, plan: dict, summary: dict) -> None:
    growing = [arm for arm in FORGE_ARMS if arm != "none"]
    for seed, seed_dir in seed_dirs(audit, run, plan, "forge"):
        audit_seed_data(audit, seed_dir, seed)
        report = load(seed_dir / "report.json")
        pids, budgets, active, events, mix = [], set(), {}, {}, []
        for arm in FORGE_ARMS:
            item = report["arms"][arm]
            label = f"{seed}/{arm}"
            answers = item["evaluation"]["answers"]
            audit.check(f"{label}/rows_marked_correctly",
                        all(row["correct"] == (row["reply"] == row["answer"]) for row in answers))
            audit_groups(audit, label, answers, item["evaluation"]["groups"])
            budgets.add(json.dumps(item["budget"], sort_keys=True))
            active[arm], events[arm] = item["active_units"], item["growth"]
            mix.append(item["evaluation"]["groups"]["combo/mix"]["accuracy"])
            audit_checkpoint(audit, label, seed_dir / arm, item["checkpoint_sha256"])
            audit_cold(audit, label, item["cold"], plan["train_pid"], pids)
        audit.check(f"{seed}/equal_training_budgets", len(budgets) == 1)
        audit.check(f"{seed}/growth_matched",
                    len({active[a] for a in growing}) == 1 and active[growing[0]] > active["none"], str(active))
        counts = {arm: [len(e["parents"]) for e in events[arm]] for arm in FORGE_ARMS}
        audit.check(f"{seed}/same_splits_per_event",
                    len({tuple(counts[a]) for a in growing}) == 1 and not any(counts["none"]))
        for index, event in enumerate(events["surprise"]):
            audit.check(f"{seed}/growth_events_align/{index}",
                        all(events[a][index]["step"] == event["step"] for a in FORGE_ARMS))
            audit.check(f"{seed}/surprise_parents_follow_the_ranking/{index}",
                        event["parents"] == event["top_surprise"][:len(event["parents"])]
                        and event["active_after"] == event["active_before"] + len(event["parents"]))
            variance = events["variance"][index]
            audit.check(f"{seed}/variance_parents_follow_the_ranking/{index}",
                        variance["parents"] == variance["top_variance"][:len(variance["parents"])])
            # Later events rank each arm's own history, so the order may differ; the order only
            # numbers the new units. What the arm claims is the same SET of parents.
            mine = events["surprise_axis"][index]["parents"]
            audit.check(f"{seed}/surprise_axis_parents_match_surprise/{index}",
                        sorted(mine) == sorted(event["parents"]),
                        "same parents in a different order" if sorted(mine) == sorted(event["parents"]) else None)
        audit.check(f"{seed}/leakage_control", max(mix) <= 0.2, f"combo mix accuracy per arm {mix}")
        for name, value in report["gates"].items():
            audit.check(f"{seed}/gate_{name}", value)
        audit.check(f"{seed}/summary_lists_seed", seed in summary["seeds"] and summary["source_unchanged"] is True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--kind", choices=("hypothesis", "gate", "forge"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path,
                        help="merged summary listing seeds from several run directories (default: the run's own)")
    args = parser.parse_args(argv)
    run, out = args.run.resolve(), args.out.resolve()
    if out.exists() or run in out.parents:
        parser.error("--out must be a new file outside the audited run")
    plan = load(run / "plan.json")
    summary = load(args.summary) if args.summary else load(run / "summary.json")
    source_root = Path(__file__).resolve().parents[1]
    audit = Audit()
    audit.check("plan/has_train_pid_and_protocol",
                isinstance(plan.get("train_pid"), int) and bool(plan.get("protocol")))
    changed = [name for name, value in plan.get("source_manifest", {}).items()
               if not (source_root / name).exists() or sha256(source_root / name) != value]
    audit.check("sources/unchanged_since_the_run", not changed, changed or "every listed source hashes to its recorded value")
    audit.check("sources/summary_flag", summary.get("source_unchanged") is True)
    audit.check("sources/manifest_lists_the_experiment",
                any(Path(name).name == f"bench_gwt_{args.kind}.py" or Path(name).name == "bench_gwt_confidence_gate.py"
                    for name in plan.get("source_manifest", {})))
    {"hypothesis": audit_hypothesis, "gate": audit_gate, "forge": audit_forge}[args.kind](audit, run, plan, summary)
    result = audit.report(run)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps(dict(status=result["status"], checks_passed=result["checks_passed"],
                          checks_failed=result["checks_failed"],
                          failures=[c["name"] for c in result["failures"]][:20]), ensure_ascii=False))
    return 0 if result["status"] == "passed_with_limitations" else 1


if __name__ == "__main__":
    sys.exit(main())
