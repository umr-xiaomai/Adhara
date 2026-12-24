"""Read-only artifact audit, NOT an independent replay of optimizer training.

Usage: python -B -m scripts.audit_gwt_replay RUN --out NEW_JSON_OUTSIDE_RUN

Only the exclusive output file is written. No torch import, model loading,
generation, subprocess, training, network request, or run-file mutation occurs.
The supported protocol is the fixed synthetic curriculum in bench_gwt_replay.
Recorded losses and generated replies are checked for internal consistency, not
independently recomputed from model.pt. Hashes prove identity, not model quality.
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


ARMS = ("no_replay", "uniform", "priority", "shuffled")
TASKS = ("old", "new", "anchor")
CHECKPOINT_FILES = {"model.pt", "config.json", "tokenizer.json"}
SPECIALS = {name: i for i, name in enumerate(
    ("<PAD>", "<BOS>", "<EOS>", "<USER>", "<AI>", "<SYS>", "<MEM>", "<SEP>"))}
COLD_TOLERANCE = "1e-6 + 1e-6 * abs(warm_nll)"
SCOPE = "artifact_and_record_cross_checks_not_independent_optimizer_reproduction"
LIMITS = [
    "No optimizer step, gradient, model output, NLL, or greedy reply is independently rerun.",
    "Cold PID and output claims are cross-checked records, not an OS process attestation.",
    "Initial memory-batch errors were not logged; EMA rank orders are checked for joint feasibility.",
    "Foundation-fit NLL uses a different batch; its initial-EMA comparison is conditional only.",
    "Foundation checkpoint has no original reported hash; this audit only records its current hashes.",
    "Synthetic known-entity punctuation holdout is not evidence of general language ability.",
]


class AuditInputError(ValueError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AuditInputError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _bad_constant(value):
    raise AuditInputError(f"nonfinite JSON constant: {value}")


def finite(value, *, minimum=0):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value >= minimum)


def close(left, right, *, tol=1e-12):
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isfinite(left) and math.isfinite(right) and math.isclose(left, right, rel_tol=tol, abs_tol=tol)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(close(left[k], right[k], tol=tol) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(close(a, b, tol=tol) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


class Audit:
    def __init__(self, run):
        self.run = Path(run).resolve()
        self.checks = []
        self.inputs = {}
        self.notes = []

    def check(self, name, passed, detail=None):
        row = {"name": name, "passed": bool(passed)}
        if detail is not None:
            row["detail"] = detail
        self.checks.append(row)
        return bool(passed)

    def require(self, name, passed):
        if not self.check(name, passed):
            raise AuditInputError(name)

    def file(self, relative):
        path = (self.run / relative).resolve()
        if not path.is_relative_to(self.run) or not path.is_file():
            raise AuditInputError(f"missing or escaping artifact: {relative}")
        self.inputs.setdefault(path, sha256(path))
        return path

    def read(self, relative):
        return json.loads(self.file(relative).read_text(encoding="utf-8"),
                          object_pairs_hook=_object, parse_constant=_bad_constant)


def rebuild_curriculum(seed):
    rng = random.Random(seed)
    data = {task: [] for task in (*TASKS, "test")}
    for task, topic in zip(TASKS, ("Room", "Box", "Mark")):
        colors = ["red", "blue", "gold", "green"] * 2
        rng.shuffle(colors)
        for name, color in zip(("nava", "telu", "mori", "paku", "sena", "daro", "luma", "veki"), colors):
            data[task].extend({"task": task, "query": f"{topic}: {name}{end}", "answer": color}
                              for end in (".", "?"))
            data["test"].append({"task": task, "query": f"{topic}: {name}!", "answer": color})
    return data


def chunks(text):
    # This deliberately bounded scanner supports ONLY this ASCII curriculum.
    if not text.isascii() or any(c in text for c in "\r\n<>"):
        raise AuditInputError("tokenizer audit supports the ASCII synthetic curriculum only")

    def letter(value):
        return "a" <= value <= "z" or "A" <= value <= "Z" or value == "_"

    result, i = [], 0
    while i < len(text):
        start, char = i, text[i]
        i += 1
        if "0" <= char <= "9":
            pass  # v2 numeric chunks contain exactly one digit.
        elif letter(char) or (char == " " and i < len(text) and letter(text[i])):
            if char == " ":
                i += 1
            limit = min(len(text), i + 31)
            while i < limit and (letter(text[i]) or text[i] == "'"):
                i += 1
        elif char.isspace():
            while i < len(text) and text[i].isspace():
                i += 1
        result.append(text[start:i])
    return result


def merge_pair(sequence, pair, token):
    result, i = [], 0
    while i < len(sequence):
        if tuple(sequence[i:i + 2]) == pair:
            result.append(token)
            i += 2
        else:
            result.append(sequence[i])
            i += 1
    return result


def rebuild_tokenizer(rows):
    """Simple full recount, independent of the trainer's lazy-heap BPE code."""
    counts = Counter(chunk for row in rows for text in (row["query"], row["answer"])
                     for chunk in chunks(text) if len(chunk) >= 2)
    words = [(list(c.encode("ascii")), n) for c, n in counts.items()]
    words = [([value + 8 for value in ids], n) for ids, n in words]
    merges = []
    for token in range(264, 320):
        pairs = Counter()
        for ids, frequency in words:
            for pair in zip(ids, ids[1:]):
                pairs[pair] += frequency
        if not pairs:
            break
        pair = min(pairs, key=lambda p: (-pairs[p], p))
        merges.append(list(pair))
        words = [(merge_pair(ids, pair, token), n) for ids, n in words]
    return dict(version=1, regex_version="v2", base_vocab_size=264,
                special_tokens=SPECIALS, merges=merges)


class TokenLengths:
    def __init__(self, payload):
        self.merges = {tuple(pair): (rank, rank + 264) for rank, pair in enumerate(payload["merges"])}

    def encode(self, text):
        result = []
        for chunk in chunks(text):
            ids = [value + 8 for value in chunk.encode("ascii")]
            while len(ids) > 1:
                pairs = [tuple(ids[i:i + 2]) for i in range(len(ids) - 1)]
                known = [pair for pair in pairs if pair in self.merges]
                if not known:
                    break
                pair = min(known, key=lambda p: self.merges[p][0])
                ids = merge_pair(ids, pair, self.merges[pair][1])
            result.extend(ids)
        return result

    def needed(self, row):
        # <BOS><USER>query<AI> + answer<EOS>, shifted by one.
        return len(self.encode(row["query"])) + len(self.encode(row["answer"])) + 3

    def supervised(self, rows):
        return sum(len(self.encode(row["answer"])) + 1 for row in rows)


def rebuild_schedule(seed, options, data):
    foundation = data["old"] + data["anchor"]
    rng = random.Random(seed + 100)
    foundation_batches = [rng.sample(range(len(foundation)), options["batch_size"])
                          for _ in range(options["foundation_steps"])]
    seen = sorted({i for batch in foundation_batches for i in batch})
    eligible = [i for i in seen if i < len(data["old"])]
    if len(eligible) < options["capacity"]:
        raise AuditInputError("deterministic foundation lacks enough experienced old rows")
    admitted = random.Random(seed + 150).sample(eligible, options["capacity"])
    rng = random.Random(seed + 200)
    cycles = []
    for _ in range(options["cycles"]):
        cycles.append({name: [rng.sample(range(len(data["new"])), options["batch_size"])
                             for _ in range(options[count])]
                       for name, count in (("wake", "wake_steps"), ("sleep_new", "sleep_steps"))})
    return foundation_batches, seen, {"memory_ids": admitted, "cycles": cycles}


def rank_weights(errors, ids):
    ordered = sorted(ids, key=errors.__getitem__)
    ranks, start = {}, 0
    while start < len(ids):
        end = start + 1
        while end < len(ids) and errors[ordered[end]] == errors[ordered[start]]:
            end += 1
        ranks.update((item, (start + end - 1) / 2 + 1) for item in ordered[start:end])
        start = end
    total = sum(ranks.values())
    return {item: 0.2 / len(ids) + 0.8 * ranks[item] / total for item in ids}


def valid_rank_spectrum(values):
    """Permit only consecutive midrank tie groups, not arbitrary normalized weights."""
    values = sorted(values)
    n, start = len(values), 0
    while start < n:
        end = start + 1
        while end < n and math.isclose(values[end], values[start], rel_tol=0, abs_tol=1e-14):
            end += 1
        rank = (start + end - 1) / 2 + 1
        expected = 0.2 / n + 0.8 * rank / (n * (n + 1) / 2)
        if not all(math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-14)
                   for value in values[start:end]):
            return False
        start = end
    return True


def replay_draw(weights, count, rng):
    pool, picked = dict(weights), []
    for _ in range(count):
        item = rng.choices(list(pool), weights=list(pool.values()), k=1)[0]
        picked.append(item)
        del pool[item]
    return picked


def feasible_initial_errors(size, constraints):
    """Difference constraints for a shared unknown initial EMA, no training rerun.

    Each (i,j,bound) means initial[i] <= initial[j] + bound. A common additive
    shift can make every initial value nonnegative without changing any rank.
    Strict rank separations are relaxed at 1e-8 for double arithmetic.
    """
    distance = [[0.0 if i == j else math.inf for j in range(size)] for i in range(size)]
    for i, j, bound in constraints:
        distance[j][i] = min(distance[j][i], bound)
    for k in range(size):
        for i in range(size):
            for j in range(size):
                distance[i][j] = min(distance[i][j], distance[i][k] + distance[k][j])
    return all(distance[i][i] >= -1e-8 for i in range(size))


def check_evaluation(audit, name, value, rows):
    answers = value["answers"]
    audit.require(name + ".length", len(answers) == len(rows))
    valid = True
    for expected, actual in zip(rows, answers):
        valid &= all(actual.get(k) == v for k, v in expected.items())
        valid &= isinstance(actual.get("reply"), str) and finite(actual.get("answer_nll"))
        valid &= isinstance(actual.get("correct"), bool) and actual["correct"] == (actual["reply"] == expected["answer"])
    audit.require(name + ".answer_records", valid)
    groups = {}
    for task in TASKS:
        subset = [answer for answer in answers if answer["task"] == task]
        if subset:
            groups[task] = dict(hits=sum(row["correct"] for row in subset), total=len(subset),
                                accuracy=statistics.mean(row["correct"] for row in subset),
                                answer_nll=statistics.mean(row["answer_nll"] for row in subset))
    audit.check(name + ".groups", close(groups, value["groups"]))
    audit.check(name + ".recorded_inference_flags", value.get("online_write") is False
                and value.get("session_state") is False and value.get("state_unchanged") is True)


def check_cold(audit, prefix, label, warm, report, rows, warm_pid):
    name = prefix + "." + label + ".cold"
    cold = audit.read(f"{prefix}/{label}_cold.json")
    pid = cold["pid"]
    audit.check(name + ".independent_pid_record", isinstance(pid, int) and not isinstance(pid, bool)
                and pid > 0 and pid != warm_pid and report.get("pid") == pid)
    check_evaluation(audit, name, cold["evaluation"], rows)
    deviations = [abs(a["answer_nll"] - b["answer_nll"])
                  for a, b in zip(warm["answers"], cold["evaluation"]["answers"])]
    replies = all(a["query"] == b["query"] and a["reply"] == b["reply"]
                  for a, b in zip(warm["answers"], cold["evaluation"]["answers"]))
    within = all(delta <= 1e-6 + 1e-6 * abs(a["answer_nll"])
                 for delta, a in zip(deviations, warm["answers"]))
    audit.check(name + ".greedy_records_equal", replies and report.get("replies_equal") is True)
    audit.check(name + ".nll_tolerance", within and report.get("tolerance") == COLD_TOLERANCE)
    audit.check(name + ".max_delta", close(max(deviations), report.get("max_abs_nll")))


def check_checkpoint(audit, prefix, label, tokenizer, config, expected_hashes=None):
    directory = audit.run / prefix / label
    entries = {entry.name for entry in directory.iterdir()}
    name = prefix + "." + label + ".checkpoint"
    audit.check(name + ".exactly_three_files", entries == CHECKPOINT_FILES
                and all(entry.is_file() for entry in directory.iterdir()))
    hashes = {filename: sha256(audit.file(f"{prefix}/{label}/{filename}")) for filename in sorted(CHECKPOINT_FILES)}
    audit.check(name + ".tokenizer", audit.read(f"{prefix}/{label}/tokenizer.json") == tokenizer)
    audit.check(name + ".config", audit.read(f"{prefix}/{label}/config.json") == config)
    if expected_hashes is not None:
        audit.check(name + ".reported_hashes", hashes == expected_hashes)
    return hashes


def check_arm(audit, prefix, arm, result, data, schedule, options, tokenizer, initial, width, constraints):
    label = prefix + "." + arm
    ids = schedule["memory_ids"]
    audit.check(label + ".standalone_report", result == audit.read(f"{prefix}/{arm}_report.json"))
    audit.require(label + ".cycle_count", len(result["cycles"]) == options["cycles"])
    total_steps = options["cycles"] * (options["wake_steps"] + options["sleep_steps"])
    audit.check(label + ".optimizer_update_records", len(result["losses"]) == total_steps
                and all(finite(x) for x in result["losses"]))
    sample_rng, shuffle_rng = random.Random(int(prefix) + 500), random.Random(int(prefix) + 400)
    ema = {item: initial[item] for item in ids}
    offsets = [0.0] * len(ids)
    counts, budgets, conditional = Counter(), Counter(), []
    probe_width = max(tokenizer.needed(data["old"][i]) for i in ids)
    budgets["probe_positions"] = (options["cycles"] + 1) * len(ids) * probe_width
    for index, (logged, planned) in enumerate(zip(result["cycles"], schedule["cycles"])):
        name = label + f".cycle{index + 1}"
        audit.check(name + ".number", logged["cycle"] == index + 1)
        errors, pairs = logged["training_probe_nll"], logged["priority"]
        audit.require(name + ".probe_rows", len(errors) == len(ids) and all(finite(x) for x in errors))
        audit.require(name + ".priority_ids", len(pairs) == len(ids) and [p[0] for p in pairs] == ids)
        values = [pair[1] for pair in pairs]
        audit.require(name + ".probabilities", all(finite(p, minimum=1e-300) for p in values)
                      and math.isclose(sum(values), 1.0, rel_tol=1e-12, abs_tol=1e-12))
        weights = dict(pairs)
        for at, (item, error) in enumerate(zip(ids, errors)):
            ema[item] = 0.8 * ema[item] + 0.2 * error
            offsets[at] += 0.2 * error / (0.8 ** (index + 1))
        if arm in ("no_replay", "uniform"):
            audit.check(name + ".uniform_weights", all(close(p, 1 / len(ids)) for p in values))
        else:
            audit.check(name + ".rank_weight_spectrum", valid_rank_spectrum(values))
            canonical = values[:]
            if arm == "shuffled":
                permutation = list(range(len(ids)))
                shuffle_rng.shuffle(permutation)
                canonical = [0.0] * len(ids)
                for output_index, original_index in enumerate(permutation):
                    canonical[original_index] = values[output_index]
            estimated = rank_weights(ema, ids)
            error_tolerance = [0.8 ** (index + 1) * (1e-6 + 1e-6 * initial[item]) for item in ids]
            margin = min(abs(ema[ids[i]] - ema[ids[j]]) - error_tolerance[i] - error_tolerance[j]
                         for i in range(len(ids)) for j in range(i))
            matches = close(canonical, list(estimated.values()))
            conditional.append(dict(cycle=index + 1,
                                    status=("consistent_under_assumed_initial_batch_tolerance" if matches and margin > 0
                                            else "indeterminate_initial_memory_batch_not_recorded"),
                                    matches_foundation_fit_initial_estimate=matches,
                                    initial_batch_nll_tolerance="1e-6 + 1e-6 * abs(foundation_fit_nll)",
                                    minimum_pair_separation_margin=margin,
                                    robust_ordering=margin > 0))
            for i in range(len(ids)):
                for j in range(len(ids)):
                    if i != j and canonical[i] <= canonical[j] + 1e-14:
                        constraints.append((i, j, offsets[j] - offsets[i]))
        audit.check(name + ".effective_sample_size", close(logged["effective_sample_size"], 1 / sum(p * p for p in values)))
        selected = [replay_draw(weights, options["batch_size"], sample_rng) for _ in planned["sleep_new"]]
        audit.check(name + ".deterministic_selection", logged["selected_old_ids"] == ([] if arm == "no_replay" else selected))
        for new_ids in planned["wake"]:
            rows = [data["new"][i] for i in new_ids]
            budgets.update(positions=len(rows) * width, supervised_tokens=tokenizer.supervised(rows), new_examples=len(rows))
        for old_ids, new_ids in zip(selected, planned["sleep_new"]):
            rows = [data["new"][i] for i in new_ids] if arm == "no_replay" else [data["old"][i] for i in old_ids]
            budgets.update(positions=len(rows) * width, supervised_tokens=tokenizer.supervised(rows))
            budgets["new_examples" if arm == "no_replay" else "old_examples"] += len(rows)
            if arm != "no_replay":
                counts.update(old_ids)
    audit.check(label + ".fixed_shape_budget", dict(budgets) == result["budget"], dict(budgets))
    audit.check(label + ".sample_counts", {str(i): n for i, n in counts.items()} == result["sample_counts"])
    audit.check(label + ".timing_record", finite(result["training_probe_seconds"]))
    return dict(optimizer_update_records=total_steps, reconstructed_budget=dict(budgets),
                conditional_initial_ema_comparisons=conditional)


def check_seed(audit, seed, options, warm_pid):
    prefix = str(seed)
    data = rebuild_curriculum(seed)
    audit.require(prefix + ".dataset_rebuild", audit.read(f"{prefix}/dataset.json") == data)
    audit.check(prefix + ".eval_rows", audit.read(f"{prefix}/eval_rows.json") == data["test"])
    training = data["old"] + data["new"] + data["anchor"]
    audit.check(prefix + ".query_split", not {r["query"] for r in training} & {r["query"] for r in data["test"]})
    payload = rebuild_tokenizer(training)
    tokenizer = TokenLengths(payload)
    width = max(tokenizer.needed(row) for row in training)
    batches, seen, schedule = rebuild_schedule(seed, options, data)
    audit.require(prefix + ".schedule_rebuild", audit.read(f"{prefix}/schedule.json") == schedule)
    report = audit.read(f"{prefix}/report.json")
    audit.check(prefix + ".seed", report["seed"] == seed)
    audit.check(prefix + ".width", report["width"] == width)
    audit.check(prefix + ".foundation_seen", report["foundation_seen_indices"] == seen)
    audit.check(prefix + ".memory_experienced_old_only", all(i in seen and 0 <= i < len(data["old"]) for i in schedule["memory_ids"]))
    audit.check(prefix + ".foundation_updates", report["foundation_steps"] == options["foundation_steps"]
                and len(report["foundation_loss"]) == options["foundation_steps"] and all(finite(x) for x in report["foundation_loss"]))
    foundation = data["old"] + data["anchor"]
    budget = dict(positions=len(batches) * options["batch_size"] * width,
                  supervised_tokens=sum(tokenizer.supervised([foundation[i] for i in batch]) for batch in batches))
    audit.check(prefix + ".foundation_budget", report["foundation_budget"] == budget, budget)
    check_evaluation(audit, prefix + ".foundation_fit", report["foundation_fit"], foundation)
    audit.check(prefix + ".foundation_learning_flag", report["foundation_learning_demonstrated"] == all(
        group["accuracy"] >= 0.8 for group in report["foundation_fit"]["groups"].values()))
    check_evaluation(audit, prefix + ".before", report["before"], data["test"])
    check_cold(audit, prefix, "foundation", report["before"], report["foundation_cold"], data["test"], warm_pid)
    checkpoint_hashes = {"foundation": check_checkpoint(audit, prefix, "foundation", payload, report["config"])}
    initial = {i: row["answer_nll"] for i, row in enumerate(report["foundation_fit"]["answers"][:len(data["old"])])}
    constraints, arms = [], {}
    audit.require(prefix + ".arms", set(report["arms"]) == set(ARMS))
    for arm in ARMS:
        value = report["arms"][arm]
        arms[arm] = check_arm(audit, prefix, arm, value, data, schedule, options, tokenizer, initial, width, constraints)
        check_evaluation(audit, prefix + "." + arm + ".evaluation", value["evaluation"], data["test"])
        check_cold(audit, prefix, arm, value["evaluation"], value["cold"], data["test"], warm_pid)
        checkpoint_hashes[arm] = check_checkpoint(audit, prefix, arm, payload, report["config"], value["checkpoint_sha256"])
    audit.check(prefix + ".joint_unknown_initial_ema_feasibility", feasible_initial_errors(len(schedule["memory_ids"]), constraints),
                "Necessary rank-order consistency only; initial memory-batch losses were not logged; tolerance 1e-8.")
    audit.check(prefix + ".equal_optimizer_positions", len({a["budget"]["positions"] for a in report["arms"].values()}) == 1)
    audit.check(prefix + ".equal_probe_positions", len({a["budget"]["probe_positions"] for a in report["arms"].values()}) == 1)
    return report, dict(seed=seed, width=width, foundation_seen_indices=seen, memory_ids=schedule["memory_ids"],
                        checkpoint_hashes=checkpoint_hashes, arms=arms)


def rebuild_summary(reports):
    mean_metrics, paired_accuracy, paired_nll, forgetting = {}, {}, {}, {}
    for arm in ARMS:
        mean_metrics[arm] = {task: {metric: statistics.mean(r["arms"][arm]["evaluation"]["groups"][task][metric] for r in reports)
                                    for metric in ("accuracy", "answer_nll")} for task in TASKS}
        changes = [r["arms"][arm]["evaluation"]["groups"]["old"]["answer_nll"] - r["before"]["groups"]["old"]["answer_nll"] for r in reports]
        forgetting[arm] = dict(per_seed=changes, mean=statistics.mean(changes))
    for control in ("uniform", "shuffled", "no_replay"):
        for metric, destination in (("accuracy", paired_accuracy), ("answer_nll", paired_nll)):
            destination[control] = {}
            for task in TASKS:
                differences = [r["arms"]["priority"]["evaluation"]["groups"][task][metric] -
                               r["arms"][control]["evaluation"]["groups"][task][metric] for r in reports]
                destination[control][task] = dict(per_seed=differences, mean=statistics.mean(differences))
    return dict(mean_metrics=mean_metrics, priority_minus_control_accuracy=paired_accuracy,
                priority_minus_control_answer_nll=paired_nll, old_nll_forgetting=forgetting,
                foundation_learning_demonstrated=all(r["foundation_learning_demonstrated"] for r in reports),
                independent_units="seeds, not examples or cycles", n_seeds=len(reports), source_unchanged=True)


def check_sources(audit, source_root):
    manifest = audit.read("source_manifest.json")
    actual_keys = {p.relative_to(source_root).as_posix() for p in (source_root / "adhara_core").glob("*.py")}
    actual_keys.add("scripts/bench_gwt_replay.py")
    normalized = {}
    for name, expected in manifest.items():
        relative = PurePosixPath(name.replace("\\", "/"))
        audit.require("source.safe_path." + name, not relative.is_absolute() and ".." not in relative.parts)
        path = (source_root / str(relative)).resolve()
        audit.require("source.contained." + name, path.is_relative_to(source_root) and path.is_file())
        audit.require("source.unique_path." + name, str(relative) not in normalized)
        normalized[str(relative)] = expected
        audit.inputs.setdefault(path, sha256(path))
        audit.check("source.hash." + name, audit.inputs[path] == expected)
    audit.check("source.manifest_coverage", set(normalized) == actual_keys)


def audit_run(run, *, source_root=None):
    """Read only; callers decide where to write the returned JSON-serializable report."""
    audit = Audit(run)
    source_root = Path(source_root or Path(__file__).resolve().parents[1]).resolve()
    seeds = []
    try:
        plan = audit.read("plan.json")
        options = plan["options"]
        audit.require("plan.seeds", isinstance(options["seeds"], list) and bool(options["seeds"])
                      and all(isinstance(s, int) and not isinstance(s, bool) for s in options["seeds"])
                      and len(set(options["seeds"])) == len(options["seeds"]))
        for name in ("foundation_steps", "cycles", "wake_steps", "sleep_steps", "batch_size", "capacity", "threads"):
            audit.require("plan.positive." + name, isinstance(options[name], int) and not isinstance(options[name], bool) and options[name] > 0)
        audit.require("plan.priority_contrast", options["batch_size"] < options["capacity"] <= 16)
        audit.check("plan.learning_rate", finite(options["lr"], minimum=1e-300))
        audit.check("plan.device", options["device"] in ("cpu", "xpu") and plan["environment"]["device"] == options["device"])
        audit.check("plan.threads", plan["environment"]["threads"] == options["threads"])
        audit.check("plan.protocol", plan.get("protocol") == "paired offline supervised A-to-B rehearsal, fixed schedules, no test-based selection")
        audit.check("plan.optimizer_boundary", plan.get("optimizer_boundary") == "all arms reset AdamW at the same post-foundation boundary")
        audit.require("plan.training_pid", isinstance(plan["environment"]["pid"], int) and not isinstance(plan["environment"]["pid"], bool)
                      and plan["environment"]["pid"] > 0)
        summary = audit.read("summary.json")  # Completed runs only; never poll or wait.
        check_sources(audit, source_root)
        reports = []
        for seed in options["seeds"]:
            report, detail = check_seed(audit, seed, options, plan["environment"]["pid"])
            reports.append(report)
            seeds.append(detail)
        audit.check("summary.rebuilt_from_seed_records", close(rebuild_summary(reports), summary))
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        audit.check("audit.input_completeness_and_schema", False, f"{type(exc).__name__}: {exc}")
    try:
        audit.check("inputs.unchanged_during_audit", all(path.is_file() and sha256(path) == digest for path, digest in audit.inputs.items()))
    except OSError as exc:
        audit.check("inputs.unchanged_during_audit", False, str(exc))
    failed = sum(not check["passed"] for check in audit.checks)
    return dict(scope=SCOPE, status="failed" if failed else "passed_with_limitations",
                run=str(audit.run), checks=audit.checks, checks_passed=len(audit.checks) - failed,
                checks_failed=failed, seeds=seeds, limitations=LIMITS,
                no_training_or_generation_performed=True,
                auditor_sha256=sha256(Path(__file__)),
                input_sha256={str(path): digest for path, digest in audit.inputs.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    run, output = args.run.resolve(), args.out.resolve()
    if output.is_relative_to(run):
        parser.error("audit output must be outside the read-only run directory")
    if output.exists():
        raise FileExistsError(output)
    result = audit_run(run)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"status": result["status"], "checks_passed": result["checks_passed"],
                      "checks_failed": result["checks_failed"], "out": str(output)}))
    return 1 if result["checks_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
