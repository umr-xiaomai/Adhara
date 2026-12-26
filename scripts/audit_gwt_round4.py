"""Read-only audit of the fourth-round runs (stdlib only).

The audit re-reads the saved plan, data and per-row records, recomputes the headline
numbers from the rows, and checks the properties the experiments rely on. It never
loads a model and never reruns an optimizer.

    python -B -m scripts.audit_gwt_round4 work/<run> --kind {panel,symbol,identity} --out work/<new>.json

The output must be a new file outside the audited run.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

from scripts.audit_gwt_abstract import PORTABLE, RULED, SYMBOLS, Audit, accuracy, load, rebuild_world, sha256

SPLITS = ("train", "combo", "symbol")
TRANSFER = ("swap", "rev", "same")
VARIANTS = ("copy", "random_init", "random_norm", "span")
NOVEL = 8
SPECIAL_IDS = set(range(8))
EXTRA = ("kavi", "nulo", "peda", "rifo", "samo", "tave", "vuki", "zemi",
         "bora", "dila", "fuma", "gulo", "hesi", "jova", "kiru", "lomi")
WIDE = (*SYMBOLS[:16], *EXTRA)
PANEL = ("variance", "surprise", "surprise_axis", "random")
ARMS = ("none", *PANEL)
STATS = ("self_pe", "first_entropy")
RATES = (0.25, 0.5, 0.75)
POLICIES = tuple(f"{stat}_{kind}" for stat in STATS for kind in ("real", "random"))
KINDS = ("narrow", "wide")
DISTINCT = dict(narrow=8, wide=24)
LIMITATIONS = [
    "statistics are recomputed from saved rows; no model is reloaded, no reply regenerated",
    "the curriculum rebuild repeats the generator's logic inside this file: it confirms what was saved",
    "tokenisation is not repeated: the audit cannot itself confirm that a novel id is unused in training",
    "the panel audit compares the saved replies with the source run; it cannot decode the checkpoints again",
    "a passed audit shows that records and artefacts agree with each other, not that the mechanism works",
]


def same(a, b, tol: float = 1e-9) -> bool:
    """Structural equality with a numeric tolerance."""
    if isinstance(a, dict) or isinstance(b, dict):
        return (isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b)
                and all(same(a[key], b[key], tol) for key in a))
    if isinstance(a, list) or isinstance(b, list):
        return (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)
                and all(same(x, y, tol) for x, y in zip(a, b)))
    if isinstance(a, (bool, str)) or isinstance(b, (bool, str)) or a is None or b is None:
        return a is b or a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol
    return a == b


def recalls(rows: list[dict], field: str) -> dict:
    """The two class recalls of ``same`` rows and their mean."""
    yes = statistics.mean(float(row[field]) for row in rows if row["answer"] == "yes")
    no = statistics.mean(float(row[field]) for row in rows if row["answer"] == "no")
    return dict(yes=yes, no=no, balanced=statistics.mean([yes, no]))


def close(a, b, tol: float = 1e-9) -> bool:
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isfinite(a) and abs(a - b) <= tol


# -- symbol transfer ----------------------------------------------------------
def bracket_pool(rule: str, args: list[str]) -> list[str]:
    if rule == "swap":
        return [f"{args[1]},{args[0]}", f"{args[0]},{args[1]}"]
    if rule == "rev":
        a, b, c = args
        return [",".join(p) for p in ((a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a))]
    if rule == "same":
        return ["yes", "no"]
    return list(SYMBOLS[:16])


def bracket_candidates(rule: str, args: list[str], query: str, seed: int) -> list[str]:
    pool = bracket_pool(rule, args)
    random.Random(f"{seed}/{query}").shuffle(pool)
    return pool


def bracketed_world(world: dict) -> dict:
    def convert(row):
        answer = ",".join(row["answer"].split()) if row["rule"] in ("swap", "rev") else row["answer"]
        return dict(row, query=f"{row['rule']}({','.join(row['args'])})->", answer=answer)

    return dict(world, rows={split: [convert(row) for row in rows] for split, rows in world["rows"].items()})


def audit_symbol(audit: Audit, run: Path, plan: dict, summary: dict) -> None:
    options = plan["options"]
    for seed in options["seeds"]:
        seed_dir = run / str(seed)
        if not (seed_dir / "report.json").exists():
            audit.check(f"{seed}/symbol_report_complete", False, "no report.json in the seed directory")
            continue
        report = load(seed_dir / "report.json")
        data = load(seed_dir / "dataset.json")
        audit.check(f"{seed}/curriculum_rebuild", data == bracketed_world(rebuild_world(seed)))
        payload = load(seed_dir / "eval_rows.json")
        expected = [dict(row) for split in SPLITS for row in data["rows"][split]]
        audit.check(f"{seed}/eval_rows_follow_the_dataset", payload["rows"] == expected and payload["seed"] == seed)
        evaluation, seen = report["evaluation"], report["evaluation"]["seen"]
        pools = [bracket_candidates(row["rule"], row["args"], row["query"], seed) for row in expected]
        # The row-indexed checks need every evaluation row; otherwise only artefacts are checked.
        aligned = payload["rows"] == expected and len(seen) == len(expected)
        if not aligned:
            audit.check(f"{seed}/row_indexed_checks_possible", False, "saved rows are not the dataset's evaluation rows")
        audit.check(f"{seed}/seen_rows_marked_correctly", aligned and all(
            row["answer"] == ref["answer"] and row["correct"] == (row["reply"] == row["answer"])
            and row["candidate_count"] == len(pool) and 0 <= row["pick"] < len(pool)
            and row["pick_correct"] == (pool[row["pick"]] == row["answer"])
            for row, ref, pool in zip(seen, expected, pools)))
        for key, cell in evaluation["groups"].items():
            split, rule = key.split("/")
            index = [i for i, row in enumerate(seen) if row["split"] == split and row["rule"] == rule]
            rows = [dict(seen[i]) for i in index]
            ok = aligned and (len(index) == cell["total"] and close(cell["greedy_accuracy"], accuracy(rows, "correct"))
                  and close(cell["forced_accuracy"], accuracy(rows, "pick_correct"))
                  and close(cell["chance"], statistics.mean(1 / len(pools[i]) for i in index)))
            if rule == "same":
                for prefix, field in (("greedy", "correct"), ("forced", "pick_correct")):
                    got = recalls(rows, field)
                    ok = ok and all(close(cell[f"{prefix}_{name}"], got[name]) for name in ("yes", "no"))
            audit.check(f"{seed}/group/{key}_recomputed", ok)

        novel_rows = evaluation["novel_rows"]
        if aligned:
            # The transfer rows are the held-out rows of the three symbol-agnostic rules.
            wanted = [i for i, row in enumerate(expected) if row["split"] == "combo" and row["rule"] in TRANSFER]
            audit.check(f"{seed}/novel_rows_are_the_transfer_rows", len(novel_rows) == len(wanted) and all(
                (novel["query"], novel["rule"], novel["answer"]) == (expected[i]["query"], expected[i]["rule"], expected[i]["answer"])
                and novel["seen_pick"] == seen[i]["pick"] and novel["candidate_count"] == len(pools[i])
                for novel, i in zip(novel_rows, wanted)))
            setup = report["transfer_setup"]
            novel_ids, symbol_ids = setup["novel_ids"], setup["symbol_ids"]
            audit.check(f"{seed}/novel_ids_distinct_and_not_symbols",
                        len(novel_ids) == NOVEL and len(set(novel_ids)) == NOVEL
                        and all(index >= len(SPECIAL_IDS) for index in novel_ids)
                        and not (set(novel_ids) & set(symbol_ids.values()))
                        and len(symbol_ids) == 16 and len(set(symbol_ids.values())) == 16
                        and setup["unused_count"] >= NOVEL)
            for rule in TRANSFER:
                local = [i for i, row in enumerate(novel_rows) if row["rule"] == rule]
                cell = evaluation["novel"][rule]
                audit.check(f"{seed}/novel/{rule}/chance",
                            cell["total"] == len(local)
                            and close(cell["chance"], statistics.mean(1 / novel_rows[i]["candidate_count"] for i in local)))

                def scored(pick_of):
                    flags = [pools[wanted[i]][pick_of(i)] == novel_rows[i]["answer"] for i in local]
                    return [dict(rule=rule, answer=novel_rows[i]["answer"], flag=flag) for i, flag in zip(local, flags)], flags

                rows, flags = scored(lambda i: novel_rows[i]["seen_pick"])
                audit.check(f"{seed}/novel/{rule}/seen_recomputed", close(cell["seen"], accuracy(rows, "flag")))
                for variant in VARIANTS:
                    rows, flags = scored(lambda i, variant=variant: novel_rows[i]["picks"][variant])
                    ok = close(cell[variant]["accuracy"], accuracy(rows, "flag"))
                    if rule == "same":
                        got = recalls(rows, "flag")
                        ok = ok and all(close(cell[variant][name], got[name]) for name in ("yes", "no"))
                    audit.check(f"{seed}/novel/{rule}/{variant}_recomputed", ok)
        audit.check(f"{seed}/copy_control_exact",
                    all(novel["picks"]["copy"] == novel["reference_pick"] for novel in novel_rows))
        groups = evaluation["groups"]
        learned = statistics.mean(groups[f"train/{rule}"]["forced_accuracy"] for rule in RULED)
        gates = dict(
            copy_control_exact=all(novel["picks"]["copy"] == novel["reference_pick"] for novel in novel_rows),
            train_learning=learned >= 0.8,
            leakage_control=groups["combo/mix"]["forced_accuracy"] <= 0.2,
            seen_rules_learned=(groups["combo/swap"]["forced_accuracy"] >= 0.95
                                and groups["combo/rev"]["forced_accuracy"] >= 0.95))
        for name, value in gates.items():
            audit.check(f"{seed}/gate_{name}", value)
            audit.check(f"{seed}/gate_{name}_as_recorded", report["gates"][name] == value)
        check_checkpoint(audit, f"{seed}/model", seed_dir / "model", report["checkpoint_sha256"])
        cold = load(seed_dir / "model_cold.json")
        audit.check(f"{seed}/model/cold_pid_independent", isinstance(cold["pid"], int) and cold["pid"] != plan["train_pid"])
        audit.check(f"{seed}/model/cold_picks_equal",
                    [(row["reply"], row["pick"]) for row in cold["views"]["seen"]] == [(row["reply"], row["pick"]) for row in seen]
                    and [(row["seen_pick"], row["reference_pick"], row["picks"]) for row in cold["views"]["novel_rows"]]
                    == [(row["seen_pick"], row["reference_pick"], row["picks"]) for row in novel_rows])
        budget = report["budget"]
        audit.check(f"{seed}/budget_as_planned",
                    budget["optimizer_steps"] == options["steps"]
                    and budget["positions"] == options["steps"] * options["batch_size"] * report["width"]
                    and budget["examples"] == options["steps"] * options["batch_size"])
        audit.check(f"{seed}/summary_lists_seed", seed in summary["seeds"] and summary["source_unchanged"] is True)
    if "symbol_abstract" in summary:
        audit.check("summary/symbol_abstract",
                    all(summary["symbol_abstract"][rule] == bool(
                        summary["mean_metrics"][f"novel/{rule}/random_norm/accuracy"] >= 0.9
                        and summary["mean_metrics"][f"novel/{rule}/span/accuracy"] >= 0.9) for rule in TRANSFER))


def check_checkpoint(audit: Audit, label: str, folder: Path, hashes: dict) -> None:
    names = sorted(p.name for p in folder.iterdir()) if folder.exists() else []
    audit.check(f"{label}/three_portable_files", names == PORTABLE, str(names))
    audit.check(f"{label}/checkpoint_hashes",
                names == PORTABLE and all(sha256(folder / name) == hashes.get(name) for name in PORTABLE))


# -- identity -----------------------------------------------------------------
def _same_row(split: str, args: tuple, answer: str) -> dict:
    return dict(rule="same", split=split, args=list(args), query=f"same {' '.join(args)} ->", answer=answer)


def rebuild_wide(seed: int) -> dict:
    """The wide curriculum as the generator defines it, written out again for the audit."""
    data = rebuild_world(seed)
    rng = random.Random(seed + 4000)
    equal = [(name, name) for name in WIDE]
    rng.shuffle(equal)
    fresh = {"train": [], "combo": []}
    for pair in equal[:8]:
        fresh["combo"].append(_same_row("combo", pair, "yes"))
    for pair in equal[8:]:
        fresh["train"] += [_same_row("train", pair, "yes")] * 5
    pairs = [(a, b) for a in WIDE for b in WIDE if a != b]
    rng.shuffle(pairs)
    for index, pair in enumerate(pairs[:240]):
        split = "combo" if index < 120 else "train"
        fresh[split].append(_same_row(split, pair, "no"))
    rows = dict(data["rows"])
    for split in ("train", "combo"):
        merged = [row for row in data["rows"][split] if row["rule"] != "same"] + fresh[split]
        rng.shuffle(merged)
        rows[split] = merged
    return dict(data, rows=rows, wide=list(WIDE), held_out_equal=[pair[0] for pair in equal[:8]],
                train_queries=sorted(row["query"] for row in rows["train"]))


def arm_metrics(evaluation: dict) -> dict:
    groups, answers = evaluation["groups"], evaluation["answers"]
    combo = recalls([row for row in answers if row["split"] == "combo" and row["rule"] == "same"], "correct")
    train = recalls([row for row in answers if row["split"] == "train" and row["rule"] == "same"], "correct")
    return dict(combo_same_yes=combo["yes"], combo_same_no=combo["no"], combo_same_balanced=combo["balanced"],
                train_same_yes=train["yes"], train_same_no=train["no"],
                **{f"combo/{rule}/accuracy": groups[f"combo/{rule}"]["accuracy"] for rule in ("swap", "rev", "same", "low", "mix")},
                combo_ruled_accuracy=statistics.mean(groups[f"combo/{rule}"]["accuracy"] for rule in RULED),
                combo_open_accuracy=statistics.mean([groups["combo/low"]["accuracy"], groups["combo/same"]["accuracy"]]),
                symbol_same_accuracy=groups["symbol/same"]["accuracy"])


def audit_identity(audit: Audit, run: Path, plan: dict, summary: dict) -> None:
    options = plan["options"]
    per_seed = []
    for seed in options["seeds"]:
        seed_dir = run / str(seed)
        if not (seed_dir / "report.json").exists():
            audit.check(f"{seed}/identity_report_complete", False, "no report.json in the seed directory")
            continue
        report = load(seed_dir / "report.json")
        pids, flat = [], {f"{arm}/{key}": value for arm, item in report["arms"].items()
                          for key, value in arm_metrics(item["evaluation"]).items()}
        per_seed.append(flat)
        for kind in KINDS:
            data = load(seed_dir / f"dataset_{kind}.json")
            audit.check(f"{seed}/{kind}/curriculum_rebuild", data == (rebuild_world(seed) if kind == "narrow" else rebuild_wide(seed)))
            payload = load(seed_dir / f"eval_rows_{kind}.json")
            expected = [dict(row) for split in SPLITS for row in data["rows"][split]]
            audit.check(f"{seed}/{kind}/eval_rows_follow_the_dataset",
                        payload["rows"] == expected and payload["seed"] == seed and payload["curriculum"] == kind)
            trained = {tuple(row["args"]) for row in data["rows"]["train"]}
            pairs = {tuple(row["args"]) for row in data["rows"]["train"] if row["rule"] == "same" and row["answer"] == "yes"}
            held = [tuple(row["args"]) for row in data["rows"]["combo"] if row["rule"] == "same" and row["answer"] == "yes"]
            audit.check(f"{seed}/{kind}/diversity_as_planned", len(pairs) == DISTINCT[kind])
            audit.check(f"{seed}/{kind}/held_out_equal_pairs_unseen",
                        len(held) == 8 and not any(pair in trained for pair in held))
            audit.check(f"{seed}/{kind}/row_counts",
                        len(data["rows"]["train"]) == 1164 and len(data["rows"]["combo"]) == 404
                        and len(data["rows"]["symbol"]) == 52)
            for point in ("mid", "final"):
                arm = f"{kind}_{point}"
                item = report["arms"][arm]
                answers = item["evaluation"]["answers"]
                audit.check(f"{seed}/{arm}/rows_marked_correctly", len(answers) == len(expected) and all(
                    row["answer"] == ref["answer"] and row["correct"] == (row["reply"] == row["answer"])
                    for row, ref in zip(answers, expected)))
                for key, cell in item["evaluation"]["groups"].items():
                    split, rule = key.split("/")
                    if rule not in ("swap", "rev", "same", "low", "mix"):
                        continue
                    rows = [dict(row) for row in answers if row["split"] == split and row["rule"] == rule]
                    audit.check(f"{seed}/{arm}/group/{key}_recomputed",
                                len(rows) == cell["total"] and close(cell["accuracy"], accuracy(rows, "correct"))
                                and close(cell["answer_nll"], statistics.mean(row["answer_nll"] for row in rows), 1e-6))
                check_checkpoint(audit, f"{seed}/{arm}", seed_dir / arm, item["checkpoint_sha256"])
                cold = load(seed_dir / f"{arm}_cold.json")
                audit.check(f"{seed}/{arm}/cold_pid_independent",
                            isinstance(cold["pid"], int) and cold["pid"] != plan["train_pid"] and cold["pid"] not in pids)
                pids.append(cold["pid"])
                audit.check(f"{seed}/{arm}/cold_replies_equal",
                            [row["reply"] for row in cold["evaluation"]["answers"]] == [row["reply"] for row in answers])
                budget, steps = item["budget"], options["mid_steps" if point == "mid" else "steps"]
                audit.check(f"{seed}/{arm}/budget_as_planned",
                            budget["optimizer_steps"] == steps and budget["examples"] == steps * options["batch_size"])
        final = report["arms"][f"{kind}_final"]["budget"]
        mid = report["arms"][f"{kind}_mid"]["budget"]
        # Positions scale exactly with the steps (one width); supervised tokens only in expectation.
        audit.check(f"{seed}/{kind}/mid_budget_is_a_prefix_of_the_final_one",
                    final["positions"] * options["mid_steps"] == mid["positions"] * options["steps"]
                    and mid["supervised_tokens"] <= final["supervised_tokens"]
                    and abs(final["supervised_tokens"] * options["mid_steps"] - mid["supervised_tokens"] * options["steps"])
                    <= 0.02 * final["supervised_tokens"] * options["mid_steps"])
        for arm, item in report["arms"].items():
            metrics = arm_metrics(item["evaluation"])
            groups = item["evaluation"]["groups"]
            ruled = statistics.mean(groups[f"train/{rule}"]["accuracy"] for rule in RULED)
            gates = dict(
                train_same_fit=metrics["train_same_yes"] >= 0.99 and metrics["train_same_no"] >= 0.99,
                train_learning=ruled >= 0.8,
                leakage_control=metrics["combo/mix/accuracy"] <= 0.2)
            for name, value in gates.items():
                audit.check(f"{seed}/gate_{name}/{arm}", value)
                audit.check(f"{seed}/gate_{name}/{arm}_as_recorded", report["gates"][f"{name}/{arm}"] == value)
        for name in ("diversity_as_planned", "held_out_equal_unseen"):
            audit.check(f"{seed}/gate_{name}_as_recorded", bool(report["gates"][name]))
        audit.check(f"{seed}/summary_lists_seed", seed in summary["seeds"] and summary["source_unchanged"] is True)
    if not per_seed:
        return
    means = {key: statistics.mean(flat[key] for flat in per_seed) for key in per_seed[0]}
    audit.check("summary/means_recomputed", all(same(summary["mean_metrics"][key], value) for key, value in means.items()))
    for name, table in summary["contrasts"].items():
        first, second = name.split("_minus_")
        for metric, recorded in table.items():
            expected = [flat[f"{first}/{metric}"] - flat[f"{second}/{metric}"] for flat in per_seed]
            audit.check(f"summary/contrast/{name}/{metric}", same(recorded["per_seed"], expected))
    audit.check("summary/identity_abstracted",
                all(summary["identity_abstracted"][arm] == bool(means[f"{arm}/combo_same_yes"] >= 0.8
                                                                and means[f"{arm}/combo_same_no"] >= 0.9)
                    for arm in summary["identity_abstracted"]))


# -- panel --------------------------------------------------------------------
def reading(stat: dict, name: str) -> float:
    value = stat[name]
    return value if isinstance(value, (int, float)) and math.isfinite(value) else math.inf


def decisions(stats: list[dict], rate: float, seed: int, label: str) -> dict[str, set[int]]:
    n = len(stats)
    k = min(n, int(math.ceil(rate * n - 1e-9)))
    out = {name: set() for name in POLICIES}
    for stat in STATS:
        order = sorted(range(n), key=lambda i: (-reading(stats[i], stat), i))
        out[f"{stat}_real"] = set(order[:k])
        out[f"{stat}_random"] = set(random.Random(f"{seed}/{label}/{stat}/{rate}").sample(range(n), k))
    return out


def rate_of(rows: list[dict], flags: list[bool]) -> float:
    if rows and rows[0]["rule"] == "same":
        return recalls([dict(answer=row["answer"], flag=flag) for row, flag in zip(rows, flags)], "flag")["balanced"]
    return statistics.mean(float(flag) for flag in flags)


def recompute_split(rows: list[dict], stats: list[dict], seed: int, split: str) -> dict:
    """The gate table of one split, from the saved readings."""
    indices = [i for i, row in enumerate(rows) if row["split"] == split]
    sub_rows, sub = [rows[i] for i in indices], [stats[i] for i in indices]
    entry = dict(total=len(indices), surprise={})
    for rule in (*RULED, "mix"):
        ids = [i for i, row in enumerate(sub_rows) if row["rule"] == rule]
        if ids:
            entry[rule] = dict(
                always1=rate_of([sub_rows[i] for i in ids], [sub[i]["correct1"] for i in ids]),
                always2=rate_of([sub_rows[i] for i in ids], [sub[i]["correct2"] for i in ids]),
                oracle=rate_of([sub_rows[i] for i in ids], [sub[i]["oracle"] for i in ids]))
    for rule in RULED:
        wrong = [reading(sub[i], "self_pe") for i, s in enumerate(sub)
                 if sub_rows[i]["rule"] == rule and not s["correct1"] and math.isfinite(reading(sub[i], "self_pe"))]
        right = [reading(sub[i], "self_pe") for i, s in enumerate(sub)
                 if sub_rows[i]["rule"] == rule and s["correct1"] and math.isfinite(reading(sub[i], "self_pe"))]
        entry["surprise"][rule] = dict(self_pe_wrong=statistics.mean(wrong) if wrong else None,
                                       self_pe_right=statistics.mean(right) if right else None)
    for rate in RATES:
        chosen = decisions(sub, rate, seed, split)
        by_rule = {}
        for rule in RULED:
            ids = [i for i, row in enumerate(sub_rows) if row["rule"] == rule]
            if not ids:
                continue
            cell = dict(total=len(ids), always1=entry[rule]["always1"], always2=entry[rule]["always2"],
                        oracle=entry[rule]["oracle"],
                        disagreement=statistics.mean(sub[i]["reply1"] != sub[i]["reply2"] for i in ids))
            for name in POLICIES:
                cell[name] = rate_of([sub_rows[i] for i in ids], [sub[i]["correct2"] if i in chosen[name] else sub[i]["correct1"] for i in ids])
                cell[f"{name}_escalated"] = sum(1 for i in ids if i in chosen[name]) / len(ids)
            by_rule[rule] = cell
        entry[f"rate_{rate}"] = by_rule
    return entry


def composites(table: dict) -> dict:
    out = {}
    for split, entry in table.items():
        if all(rule in entry for rule in RULED):
            for name in ("always1", "always2"):
                out[f"{split}/{name}"] = statistics.mean(entry[rule][name] for rule in RULED)
            gaps = [entry["surprise"][rule]["self_pe_wrong"] - entry["surprise"][rule]["self_pe_right"] for rule in RULED
                    if entry["surprise"][rule]["self_pe_wrong"] is not None and entry["surprise"][rule]["self_pe_right"] is not None]
            out[f"{split}/surprise_gap"] = statistics.mean(gaps) if gaps else 0.0
        for rate in RATES:
            by_rule = entry.get(f"rate_{rate}")
            if not by_rule or not all(rule in by_rule for rule in RULED):
                continue
            out[f"{split}/{rate}/disagreement"] = statistics.mean(by_rule[rule]["disagreement"] for rule in RULED)
            if f"{split}/oracle" not in out:
                out[f"{split}/oracle"] = statistics.mean(by_rule[rule]["oracle"] for rule in RULED)
            for name in POLICIES:
                out[f"{split}/{rate}/{name}"] = statistics.mean(by_rule[rule][name] for rule in RULED)
    return out


def audit_panel(audit: Audit, run: Path, plan: dict, summary: dict) -> None:
    for seed in plan["options"].get("seeds") or [int(p.name) for p in sorted(run.iterdir(), key=lambda p: p.name) if p.is_dir()]:
        seed_dir = run / str(seed)
        if not (seed_dir / "report.json").exists():
            audit.check(f"{seed}/panel_report_complete", False, "no report.json in the seed directory")
            continue
        report = load(seed_dir / "report.json")
        source_dir = Path(report["source_run"]) / str(seed)
        source, rows = load(source_dir / "report.json"), load(source_dir / "eval_rows.json")["rows"]
        stats = report["stats"]
        saved = {arm: [row["reply"] for row in source["arms"][arm]["evaluation"]["answers"]] for arm in ARMS}
        ok = len(stats) == len(rows)
        for i, stat in enumerate(stats):
            if not ok:
                break
            votes = [saved[arm][i] for arm in PANEL]
            count = Counter(votes)
            best = max(count.values())
            leaders = [reply for reply, hits in count.items() if hits == best]
            second = leaders[0] if len(leaders) == 1 else saved["none"][i]
            ok = (stat["reply1"] == saved["none"][i] and stat["votes"] == votes and stat["reply2"] == second
                  and stat["correct1"] == (saved["none"][i] == rows[i]["answer"]) and stat["correct2"] == (second == rows[i]["answer"])
                  and stat["oracle"] == (stat["correct1"] or stat["correct2"]))
        audit.check(f"{seed}/records_match_the_source_run", ok)
        table = {split: recompute_split(rows, stats, seed, split) for split in ("train", "combo")}
        audit.check(f"{seed}/table_recomputed", same(table, report["table"]))
        composite = composites(table)
        audit.check(f"{seed}/composites_recomputed", same(composite, report["composites"]))
        top = statistics.mean(report["table"]["combo"]["rate_0.5"][rule]["oracle"] for rule in RULED)
        audit.check(f"{seed}/policies_under_oracle", all(
            report["composites"][f"combo/{rate}/{name}"] <= top + 1e-9 for rate in RATES for name in POLICIES))
        # The regenerated real and random sets both hold exactly k rows of the split, so a
        # table that matches them is count-matched; the count itself is recorded here.
        combo_stats = [stat for stat, row in zip(stats, rows) if row["split"] == "combo"]
        audit.check(f"{seed}/escalation_counts", all(
            len(decisions(combo_stats, rate, seed, "combo")[name]) == min(len(combo_stats), int(math.ceil(rate * len(combo_stats) - 1e-9)))
            for rate in RATES for name in POLICIES))
        intact = all(sha256(source_dir / arm / name) == report["checkpoint_sha256"][arm][name] == source["arms"][arm]["checkpoint_sha256"][name]
                     for arm in ARMS for name in PORTABLE)
        audit.check(f"{seed}/source_checkpoints_intact", intact)
        audit.check(f"{seed}/gate_replies_reproduced", all(report["reproduced"][arm] for arm in ARMS))
        audit.check(f"{seed}/gate_branch_room", report["composites"]["combo/oracle"] - report["composites"]["combo/always1"] >= 0.02)
        audit.check(f"{seed}/gate_source_learning", bool(source["gates"]["train_learning/none"] and source["gates"]["leakage_control/none"]))
        audit.check(f"{seed}/gates_as_recorded", all(report["gates"][name] == value for name, value in dict(
            checkpoints_intact=intact, replies_reproduced=all(report["reproduced"][arm] for arm in ARMS),
            source_learning=bool(source["gates"]["train_learning/none"] and source["gates"]["leakage_control/none"]),
            branch_room=report["composites"]["combo/oracle"] - report["composites"]["combo/always1"] >= 0.02).items()))
        audit.check(f"{seed}/summary_lists_seed", seed in summary["seeds"] and summary["source_unchanged"] is True)
    flat = {}
    for seed in summary["seeds"]:
        report = load(run / str(seed) / "report.json")
        flat[seed] = dict(report["composites"])
        for rate in RATES:
            for rule in RULED:
                for name, value in report["table"]["combo"][f"rate_{rate}"][rule].items():
                    flat[seed][f"combo/{rate}/{rule}/{name}"] = value
        for rule in RULED:
            for name in ("always1", "always2", "oracle"):
                flat[seed][f"combo/{rule}/{name}"] = report["table"]["combo"][rule][name]
    if flat:
        for key, value in summary["mean_metrics"].items():
            if key in flat[next(iter(flat))]:
                audit.check(f"summary/mean/{key}", close(value, statistics.mean(flat[s][key] for s in flat)))
        for name, table in summary["secondary"].items():
            rate, stat = name.split("@")[1].split("/")
            pairs = dict(
                real_minus_random=(f"combo/{rate}/{stat}_real", f"combo/{rate}/{stat}_random"),
                real_minus_draft=(f"combo/{rate}/{stat}_real", "combo/always1"),
                panel_minus_draft=("combo/always2", "combo/always1"),
                low_real_minus_random=(f"combo/{rate}/low/{stat}_real", f"combo/{rate}/low/{stat}_random"))
            for contrast, recorded in table.items():
                first, second = pairs[contrast]
                expected = [flat[seed][first] - flat[seed][second] for seed in summary["seeds"]]
                audit.check(f"summary/contrast/{name}/{contrast}", same(recorded["per_seed"], expected))
        primary = summary["primary"]["self_pe_real_minus_random_over_rates"]["per_seed"]
        expected = [statistics.mean(flat[seed][f"combo/{rate}/self_pe_real"] - flat[seed][f"combo/{rate}/self_pe_random"]
                                    for rate in RATES) for seed in summary["seeds"]]
        audit.check("summary/primary", same(primary, expected))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--kind", choices=("panel", "symbol", "identity"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    run, out = args.run.resolve(), args.out.resolve()
    if out.exists() or run in out.parents:
        parser.error("--out must be a new file outside the audited run")
    plan = load(run / "plan.json")
    summary = load(run / "summary.json")
    source_root = Path(__file__).resolve().parents[1]
    audit = Audit()
    audit.check("plan/has_train_pid_and_protocol",
                isinstance(plan.get("train_pid"), int) and bool(plan.get("protocol")))
    changed = [name for name, value in plan.get("source_manifest", {}).items()
               if not (source_root / name).exists() or sha256(source_root / name) != value]
    audit.check("sources/unchanged_since_the_run", not changed, changed or "every listed source hashes to its recorded value")
    audit.check("sources/summary_flag", summary.get("source_unchanged") is True)
    {"panel": audit_panel, "symbol": audit_symbol, "identity": audit_identity}[args.kind](audit, run, plan, summary)
    result = audit.report(run)
    result["limitations"] = LIMITATIONS
    with out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps(dict(status=result["status"], checks_passed=result["checks_passed"],
                          checks_failed=result["checks_failed"],
                          failures=[c["name"] for c in result["failures"]][:20]), ensure_ascii=False))
    return 0 if result["status"] == "passed_with_limitations" else 1


if __name__ == "__main__":
    sys.exit(main())
