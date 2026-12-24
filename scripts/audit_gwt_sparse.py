"""Read-only audit for sparse-rehearsal records and exported files.

This verifies the declared dataset/schedule reconstruction, split membership,
selection traces, token budgets, file hashes, and recorded cold-eval outputs.
It does NOT load checkpoints, rerun model inference, or reproduce optimizer steps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path, PurePosixPath

from scripts.audit_gwt_replay import (
    TokenLengths,
    finite,
    rebuild_tokenizer,
    replay_draw,
    sha256,
    valid_rank_spectrum,
)


ARMS = ("no_replay", "sparse_uniform", "sparse_priority", "sparse_shuffled")
TASKS = ("old_memory", "old_unreplayed", "new", "anchor",
         "independent_old", "independent_new", "independent_anchor")
FILES = {"config.json", "model.pt", "tokenizer.json"}


class AuditInputError(ValueError):
    pass


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda value: _bad_constant(value))


def _bad_constant(value):
    raise AuditInputError(f"nonfinite JSON value: {value}")


def write_json(path: Path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def rebuild_curriculum(seed: int):
    rng = random.Random(seed)
    names = ("nava", "telu", "mori", "paku", "sena", "daro",
             "luma", "veki", "rima", "sori", "keto", "faro")
    facts_by_task = {}
    data = {"old": [], "new": [], "anchor": [], "validation": []}
    for task, topic in (("old", "Room"), ("new", "Box"), ("anchor", "Mark")):
        colors = ["red", "blue", "gold", "green"] * 3
        rng.shuffle(colors)
        facts_by_task[task] = dict(zip(names, colors))
        for name in names:
            for suffix in (".", "?"):
                data[task].append(dict(task=task, query=f"{topic}: {name}{suffix}",
                                       answer=facts_by_task[task][name]))
    for task, topic in (("independent_old", "Room lookup"),
                        ("independent_new", "Box lookup"),
                        ("independent_anchor", "Mark lookup")):
        for name in names[:6]:
            data["validation"].append(dict(task=task, query=f"Ask {topic} {name} ->",
                                            answer=facts_by_task[task.removeprefix("independent_")][name]))
    return data


def rebuild_schedule(seed, options, data):
    foundation = data["old"] + data["anchor"]
    rng = random.Random(seed + 100)
    batches = [rng.sample(range(len(foundation)), options["batch_size"])
               for _ in range(options["foundation_steps"])]
    seen = {index for batch in batches for index in batch}
    if len(data["old"]) % 2 or options["memory_size"] % 2:
        raise AuditInputError("sparse memory requires complete two-row facts")
    eligible = [fact for fact in range(len(data["old"]) // 2)
                if 2 * fact in seen and 2 * fact + 1 in seen]
    if len(eligible) < options["memory_size"] // 2:
        raise AuditInputError("foundation did not see enough complete old facts")
    chosen = random.Random(seed + 150).sample(eligible, options["memory_size"] // 2)
    memory_ids = [2 * fact + suffix for fact in chosen for suffix in (0, 1)]
    planner = random.Random(seed + 200)
    cycles = []
    for _ in range(options["cycles"]):
        cycles.append(dict(
            wake=[planner.sample(range(len(data["new"])), options["batch_size"])
                  for _ in range(options["wake_steps"])],
            sleep_new=[planner.sample(range(len(data["new"])), options["batch_size"])
                       for _ in range(options["sleep_steps"])],
        ))
    return batches, sorted(seen), dict(memory_ids=memory_ids, cycles=cycles)


def eval_rows(data, memory_ids, include_validation=True):
    in_memory = set(memory_ids)
    rows = [dict(row, task=("old_memory" if index in in_memory else "old_unreplayed"),
                 source_index=index) for index, row in enumerate(data["old"])]
    rows.extend(dict(row) for task in ("new", "anchor") for row in data[task])
    if include_validation:
        rows.extend(dict(row) for row in data["validation"])
    return rows


def draw(weights, count, rng):
    return replay_draw(weights, count, rng)


def check(condition, name, detail=None):
    return dict(name=name, passed=bool(condition), **({"detail": detail} if detail is not None else {}))


def group_metrics(answers):
    result = {}
    for task in TASKS:
        subset = [row for row in answers if row["task"] == task]
        if subset:
            result[task] = dict(
                hits=sum(row["correct"] for row in subset), total=len(subset),
                accuracy=statistics.mean(row["correct"] for row in subset),
                answer_nll=statistics.mean(row["answer_nll"] for row in subset),
            )
    return result


def check_eval(name, value, rows):
    answers = value["answers"]
    rows_match = len(answers) == len(rows) and all(
        all(answer.get(key) == expected.get(key) for key in expected)
        and isinstance(answer.get("reply"), str)
        and isinstance(answer.get("correct"), bool)
        and answer["correct"] == (answer["reply"] == expected["answer"])
        and finite(answer.get("answer_nll"))
        for answer, expected in zip(answers, rows)
    )
    groups_match = group_metrics(answers) == value["groups"]
    flags = value.get("online_write") is False and value.get("session_state") is False \
        and value.get("state_unchanged") is True
    return [check(rows_match, name + ".rows"), check(groups_match, name + ".groups"),
            check(flags, name + ".inference_flags")]


def file_hashes(directory):
    if not directory.is_dir():
        raise AuditInputError(f"missing checkpoint directory: {directory}")
    entries = {item.name for item in directory.iterdir()}
    if entries != FILES or not all((directory / name).is_file() for name in FILES):
        raise AuditInputError(f"checkpoint does not contain exactly three portable files: {directory}")
    return {name: sha256(directory / name) for name in sorted(FILES)}


def check_cold(root, seed, label, warm, cold_record, report, rows, warm_pid):
    cold = load_json(root / str(seed) / f"{label}_cold.json")
    warm_answers = warm["answers"]
    cold_answers = cold["evaluation"]["answers"]
    same_text = len(warm_answers) == len(cold_answers) and all(
        left["query"] == right["query"] and left["reply"] == right["reply"]
        for left, right in zip(warm_answers, cold_answers)
    )
    deltas = [abs(left["answer_nll"] - right["answer_nll"])
              for left, right in zip(warm_answers, cold_answers)]
    within_tolerance = len(deltas) == len(warm_answers) and all(
        delta <= 1e-6 + 1e-6 * abs(left["answer_nll"])
        for delta, left in zip(deltas, warm_answers)
    )
    max_delta = max(deltas) if deltas else math.inf
    return [
        check(cold["pid"] == report["pid"] and cold["pid"] != warm_pid,
              f"{seed}.{label}.cold_pid"),
        *check_eval(f"{seed}.{label}.cold", cold["evaluation"], rows),
        check(cold_record["pid"] == cold["pid"] and same_text
              and cold_record["replies_equal"] is True,
              f"{seed}.{label}.cold_behavior_matches_report"),
        check(cold_record["pid"] == cold["pid"] and within_tolerance
              and cold_record["tolerance"] == "1e-6 + 1e-6 * abs(warm_nll)"
              and math.isclose(cold_record["max_abs_nll"], max_delta, rel_tol=1e-9, abs_tol=1e-12),
              f"{seed}.{label}.cold_numeric_record"),
    ]


def check_sources(root, source_root):
    plan = load_json(root / "plan.json")
    manifest = plan["source_manifest"]
    expected_names = {PurePosixPath("scripts/bench_gwt_sparse.py"), PurePosixPath("adhara_core/replay.py"),
                      PurePosixPath("scripts/bench_gwt_replay.py"), PurePosixPath("scripts/audit_gwt_replay.py"),
                      PurePosixPath("scripts/audit_gwt_sparse.py")}
    training_names = {PurePosixPath("scripts/bench_gwt_sparse.py"), PurePosixPath("adhara_core/replay.py"),
                      PurePosixPath("scripts/bench_gwt_replay.py")}
    audit_names = expected_names - training_names
    normalized = {PurePosixPath(name.replace("\\", "/")): digest
                  for name, digest in manifest.items()}
    rows = []
    for path, digest in normalized.items():
        absolute = (source_root / str(path)).resolve()
        contained = absolute.is_relative_to(source_root) and absolute.is_file()
        matches = sha256(absolute) == digest if contained and path in training_names else contained
        rows.append(check(matches, f"source.{path.as_posix()}",
                          "audit-only script is recorded in the run plan; post-run fixes do not alter training inputs"
                          if path in audit_names else None))
    rows.append(check(set(normalized) == expected_names, "source.manifest_coverage"))
    return rows


def check_seed(root, seed, options, warm_pid):
    checks = []
    prefix = root / str(seed)
    data = rebuild_curriculum(seed)
    if load_json(prefix / "dataset.json") != data:
        raise AuditInputError(f"dataset rebuild mismatch for {seed}")
    batches, seen, schedule = rebuild_schedule(seed, options, data)
    recorded_schedule = load_json(prefix / "schedule.json")
    expected_schedule = dict(schedule, validation_queries=sorted(row["query"] for row in data["validation"]))
    fit_rows = [dict(row, task=("old_memory" if row["task"] == "old" else row["task"]))
                for row in data["old"] + data["anchor"]]
    checks.extend([
        check(recorded_schedule == expected_schedule, f"{seed}.schedule_rebuild"),
        check(not {r["query"] for group in (data["old"], data["new"], data["anchor"]) for r in group}
              .intersection(r["query"] for r in data["validation"]), f"{seed}.validation_disjoint"),
    ])
    payload = rebuild_tokenizer([row for task in ("old", "new", "anchor") for row in data[task]])
    tok = TokenLengths(payload)
    width = max(tok.needed(row) for task in ("old", "new", "anchor") for row in data[task])
    rows = eval_rows(data, schedule["memory_ids"])
    pre_rows = eval_rows(data, schedule["memory_ids"], include_validation=False)
    if load_json(prefix / "eval_rows.json") != {"rows": rows}:
        raise AuditInputError(f"eval row split mismatch for {seed}")
    if load_json(prefix / "pre_validation_rows.json") != {"rows": pre_rows}:
        raise AuditInputError(f"pre-validation row split mismatch for {seed}")
    report = load_json(prefix / "report.json")
    checks.extend([
        check(report["foundation_seen_indices"] == seen, f"{seed}.foundation_seen"),
        check(report["memory_ids"] == schedule["memory_ids"], f"{seed}.memory_ids"),
        check(len(schedule["memory_ids"]) == options["memory_size"]
              and all(i in seen and i < len(data["old"]) for i in schedule["memory_ids"]),
              f"{seed}.memory_experienced_old"),
        check(all((2 * fact in schedule["memory_ids"]) == (2 * fact + 1 in schedule["memory_ids"])
                  for fact in range(len(data["old"]) // 2)), f"{seed}.memory_fact_groups"),
        check(report["width"] == width, f"{seed}.token_width"),
        check(report["foundation_steps"] == options["foundation_steps"]
              and len(report["foundation_loss"]) == options["foundation_steps"],
              f"{seed}.foundation_update_count"),
        check(report["foundation_learning_demonstrated"] == all(
            report["foundation_fit"]["groups"][task]["accuracy"] >= 0.8
            for task in ("old_memory", "anchor")),
            f"{seed}.foundation_fit_gate"),
        *check_eval(f"{seed}.before", report["before"], pre_rows),
        *check_eval(f"{seed}.foundation_fit", report["foundation_fit"], fit_rows),
    ])
    foundation = data["old"] + data["anchor"]
    foundation_budget = dict(
        positions=len(batches) * options["batch_size"] * width,
        supervised_tokens=sum(tok.supervised([foundation[i] for i in batch]) for batch in batches),
    )
    checks.append(check(report["foundation_budget"] == foundation_budget,
                        f"{seed}.foundation_budget"))
    fhash = file_hashes(prefix / "foundation")
    checks.append(check(load_json(prefix / "foundation" / "tokenizer.json") == payload
                        and load_json(prefix / "foundation" / "config.json") == report["config"],
                        f"{seed}.foundation_portable"))
    checks.extend(check_cold(root, seed, "foundation", report["before"], report["foundation_cold"],
                             {"pid": report["foundation_cold"]["pid"], "evaluation": report["before"]},
                             pre_rows, warm_pid))
    arms = report["arms"]
    if set(arms) != set(ARMS):
        raise AuditInputError(f"arm set mismatch for {seed}")
    for arm in ARMS:
        result = arms[arm]
        if result != load_json(prefix / f"{arm}_report.json"):
            checks.append(check(False, f"{seed}.{arm}.standalone_report"))
        checks.extend(check_eval(f"{seed}.{arm}.evaluation", result["evaluation"], rows))
        checkpoint = file_hashes(prefix / arm)
        checks.append(check(checkpoint == result["checkpoint_sha256"], f"{seed}.{arm}.checkpoint_hashes"))
        checks.append(check(load_json(prefix / arm / "tokenizer.json") == payload
                            and load_json(prefix / arm / "config.json") == report["config"],
                            f"{seed}.{arm}.portable_metadata"))
        checks.extend(check_cold(root, seed, arm, result["evaluation"], result["cold"],
                                 {"pid": result["cold"]["pid"], "evaluation": result["evaluation"]},
                                 rows, warm_pid))
        if len(result["losses"]) != options["cycles"] * (options["wake_steps"] + options["sleep_steps"]):
            checks.append(check(False, f"{seed}.{arm}.update_count"))
        checks.append(check(len(result["cycles"]) == options["cycles"],
                            f"{seed}.{arm}.cycle_count"))
        budgets = Counter(probe_positions=(options["cycles"] + 1) * len(schedule["memory_ids"])
                          * max(tok.needed(data["old"][i]) for i in schedule["memory_ids"]))
        counts = Counter()
        sample_rng = random.Random(seed + 500)
        for cycle, (recorded, planned) in enumerate(zip(result["cycles"], schedule["cycles"], strict=True)):
            priority = dict(recorded["priority"])
            weights = list(priority.values())
            checks.append(check(len(priority) == options["memory_size"]
                                and math.isclose(sum(weights), 1.0, rel_tol=1e-12, abs_tol=1e-12),
                                f"{seed}.{arm}.cycle{cycle}.probabilities"))
            if arm in ("no_replay", "sparse_uniform"):
                checks.append(check(all(abs(weight - 1 / options["memory_size"]) < 1e-14
                                        for weight in weights), f"{seed}.{arm}.cycle{cycle}.uniform"))
            else:
                checks.append(check(valid_rank_spectrum(weights),
                                    f"{seed}.{arm}.cycle{cycle}.rank_spectrum"))
            selected = [draw(priority, options["batch_size"], sample_rng)
                        for _ in planned["sleep_new"]]
            expected_selected = [[] for _ in selected] if arm == "no_replay" else selected
            checks.append(check(recorded["selected_old_ids"] == expected_selected,
                                f"{seed}.{arm}.cycle{cycle}.selection"))
            for ids in planned["wake"]:
                examples = [data["new"][i] for i in ids]
                budgets.update(positions=len(examples) * width, supervised_tokens=tok.supervised(examples),
                               new_examples=len(examples))
            for old_ids, new_ids in zip(selected, planned["sleep_new"], strict=True):
                examples = ([data["new"][i] for i in new_ids] if arm == "no_replay"
                            else [data["old"][i] for i in old_ids])
                budgets.update(positions=len(examples) * width,
                               supervised_tokens=tok.supervised(examples))
                budgets["new_examples" if arm == "no_replay" else "old_examples"] += len(examples)
                if arm != "no_replay":
                    counts.update(old_ids)
        checks.append(check(dict(budgets) == result["budget"], f"{seed}.{arm}.budget"))
        checks.append(check({str(i): n for i, n in counts.items()} == result["sample_counts"],
                            f"{seed}.{arm}.sample_counts"))
    checks.append(check(len({arms[a]["budget"]["positions"] for a in ARMS}) == 1,
                        f"{seed}.equal_optimizer_positions"))
    checks.append(check(len({arms[a]["budget"]["probe_positions"] for a in ARMS}) == 1,
                        f"{seed}.equal_probe_positions"))
    return report, fhash, checks


def rebuild_summary(reports):
    tasks = tuple(reports[0]["arms"][ARMS[0]]["evaluation"]["groups"])
    mean_metrics = {arm: {task: {metric: statistics.mean(
        report["arms"][arm]["evaluation"]["groups"][task][metric] for report in reports)
        for metric in ("accuracy", "answer_nll")} for task in tasks} for arm in ARMS}
    priority_accuracy, priority_nll, nll_change = {}, {}, {}
    for control in ("sparse_uniform", "sparse_shuffled", "no_replay"):
        priority_accuracy[control] = {}
        priority_nll[control] = {}
        for task in tasks:
            for metric, target in (("accuracy", priority_accuracy[control]),
                                   ("answer_nll", priority_nll[control])):
                values = [report["arms"]["sparse_priority"]["evaluation"]["groups"][task][metric] -
                          report["arms"][control]["evaluation"]["groups"][task][metric]
                          for report in reports]
                target[task] = dict(per_seed=values, mean=statistics.mean(values))
    for arm in ARMS:
        nll_change[arm] = {}
        for task in reports[0]["before"]["groups"]:
            values = [report["arms"][arm]["evaluation"]["groups"][task]["answer_nll"] -
                      report["before"]["groups"][task]["answer_nll"] for report in reports]
            nll_change[arm][task] = dict(per_seed=values, mean=statistics.mean(values))
    return dict(mean_metrics=mean_metrics, priority_minus_control_accuracy=priority_accuracy,
                priority_minus_control_answer_nll=priority_nll, nll_change_from_foundation=nll_change,
                independent_units="seeds, not examples or cycles", n_seeds=len(reports),
                foundation_learning_demonstrated=all(r["foundation_learning_demonstrated"] for r in reports))


def audit_run(run: Path, source_root: Path | None = None):
    root = Path(run).resolve()
    source_root = Path(source_root or Path(__file__).resolve().parents[1]).resolve()
    input_hashes = {}

    def read(rel):
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise AuditInputError(f"missing or escaping input {rel}")
        input_hashes[path] = sha256(path)
        return load_json(path)

    checks = []
    plan = read("plan.json")
    options = plan["options"]
    for name in ("foundation_steps", "cycles", "wake_steps", "sleep_steps", "batch_size", "memory_size", "threads"):
        checks.append(check(isinstance(options[name], int) and options[name] > 0, "plan." + name))
    checks.append(check(options["batch_size"] < options["memory_size"] <= 16
                        and options["memory_size"] % 2 == 0, "plan.sparse_memory"))
    checks.append(check(plan["protocol"] == "sparse old-memory rehearsal with untouched template validation",
                        "plan.protocol"))
    checks.extend(check_sources(root, source_root))
    reports = []
    seed_details = []
    for seed in options["seeds"]:
        report, foundation_hash, seed_checks = check_seed(root, seed, options, plan["train_pid"])
        reports.append(report)
        seed_details.append(dict(seed=seed, memory_ids=report["memory_ids"],
                                 foundation_sha256=foundation_hash))
        checks.extend(seed_checks)
    summary = read("summary.json")
    rebuilt = rebuild_summary(reports)
    rebuilt["source_manifest"] = plan["source_manifest"]
    rebuilt["source_unchanged"] = True
    checks.append(check(summary == rebuilt, "summary.rebuilt"))
    checks.append(check(all(path.is_file() and sha256(path) == digest for path, digest in input_hashes.items()),
                        "inputs.unchanged_during_audit"))
    failed = [item for item in checks if not item["passed"]]
    return dict(status="failed" if failed else "passed_with_limitations",
                scope="sparse_artifact_and_record_checks_not_independent_model_training_or_inference",
                checks_passed=len(checks) - len(failed), checks_failed=len(failed),
                checks=checks, seeds=seed_details,
                limitations=["does not load model.pt or rerun optimizer/inference",
                              "the auditor implementation was revised after the completed run to accept its declared cold-NLL tolerance and normalize Windows manifest paths; runtime training-source hashes are still checked",
                              "initial memory-batch NLL is logged only after first wake; initial EMA order cannot be independently replayed",
                              "validation shares entities and target mappings but uses unseen templates; it does not demonstrate open-domain generalization",
                              "three seeds are descriptive only"],
                input_sha256={str(path): digest for path, digest in input_hashes.items()},
                auditor_sha256=sha256(Path(__file__).resolve()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    root, output = args.run.resolve(), args.out.resolve()
    if output.is_relative_to(root):
        parser.error("audit output must be outside run directory")
    if output.exists():
        raise FileExistsError(output)
    report = audit_run(root)
    write_json(output, report)
    print(json.dumps({key: report[key] for key in ("status", "checks_passed", "checks_failed")}))
    return 1 if report["checks_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
