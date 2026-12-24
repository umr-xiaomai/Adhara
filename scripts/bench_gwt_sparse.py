"""Sparse-memory rehearsal follow-up with an independent template holdout.

The experiment keeps only a fixed subset of old training rows in memory. Rows
outside that subset are scored separately after the new phase, so retention of
the replayed subset cannot be mistaken for retention of the whole old task.
Validation templates are not used to train the tokenizer, update the model,
refresh priorities, choose seeds, or stop early.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch

from adhara_core import AdharaSRG, ByteBPETokenizer, EOS_ID
from adhara_core.replay import ErrorReplayMemory
from scripts.bench_gwt_replay import (
    draw,
    make_model,
    pack,
    row_errors,
    state_signature,
    train_step,
)


ARMS = ("no_replay", "sparse_uniform", "sparse_priority", "sparse_shuffled")
EVAL_TASKS = (
    "old_memory", "old_unreplayed", "new", "anchor",
    "independent_old", "independent_new", "independent_anchor",
)


def curriculum(seed: int) -> dict[str, list[dict]]:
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
    # These words and surface forms never enter train_rows. Byte fallback keeps
    # them encodable without allowing the validation strings into BPE training.
    for task, topic in (("independent_old", "Room lookup"),
                        ("independent_new", "Box lookup"),
                        ("independent_anchor", "Mark lookup")):
        for name in names[:6]:
            data["validation"].append(dict(task=task, query=f"Ask {topic} {name} ->",
                                            answer=facts_by_task[task.removeprefix("independent_")][name]))
    return data


def build_eval_rows(data: dict[str, list[dict]], memory_ids: list[int], *, include_validation=True) -> list[dict]:
    memory = set(memory_ids)
    rows = []
    for index, row in enumerate(data["old"]):
        task = "old_memory" if index in memory else "old_unreplayed"
        rows.append(dict(row, task=task, source_index=index))
    rows.extend(dict(row) for row in data["new"])
    rows.extend(dict(row) for row in data["anchor"])
    if include_validation:
        rows.extend(dict(row) for row in data["validation"])
    return rows


def admit_old_facts(seen_indices, old_count, memory_rows, seed):
    """Keep both surface variants of each admitted fact inside one memory split."""
    if old_count % 2 or memory_rows % 2:
        raise ValueError("old rows and sparse memory must contain complete two-row facts")
    eligible = [fact for fact in range(old_count // 2)
                if 2 * fact in seen_indices and 2 * fact + 1 in seen_indices]
    needed = memory_rows // 2
    if len(eligible) < needed:
        raise ValueError("foundation did not experience enough complete old facts for sparse memory")
    chosen = random.Random(seed).sample(eligible, needed)
    return [2 * fact + suffix for fact in chosen for suffix in (0, 1)]


@torch.no_grad()
def evaluate_sparse(model, tok, rows):
    initial = state_signature(model)
    errors, _ = row_errors(model, tok, rows)
    answers = []
    for row, error in zip(rows, errors, strict=True):
        ids = model.generate(tok.encode_chat_turn(row["query"]), temperature=0,
                             max_new_tokens=8, use_cache=True)
        reply = tok.decode(ids, skip_special=True)
        answers.append(dict(**row, reply=reply, answer_nll=error,
                            correct=reply == row["answer"]))
    groups = {}
    for task in EVAL_TASKS:
        subset = [row for row in answers if row["task"] == task]
        if subset:
            groups[task] = dict(hits=sum(row["correct"] for row in subset),
                                total=len(subset),
                                accuracy=statistics.mean(row["correct"] for row in subset),
                                answer_nll=statistics.mean(row["answer_nll"] for row in subset))
    if state_signature(model) != initial:
        raise AssertionError("sparse evaluation mutated parameters or routing buffers")
    return dict(groups=groups, answers=answers, online_write=False,
                session_state=False, state_unchanged=True)


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cold_check_sparse(checkpoint, rows_path, expected, output, threads, device):
    command = [sys.executable, "-B", "-m", "scripts.bench_gwt_sparse", "--cold-eval",
               str(checkpoint), "--eval-rows", str(rows_path), "--cold-output", str(output),
               "--threads", str(threads), "--device", device]
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[1])
    actual = json.loads(output.read_text(encoding="utf-8"))
    if actual["pid"] == os.getpid():
        raise AssertionError("cold evaluation did not use an independent process")
    deviations = []
    for warm, cold in zip(expected["answers"], actual["evaluation"]["answers"], strict=True):
        if warm["query"] != cold["query"] or warm["reply"] != cold["reply"]:
            raise AssertionError("cold greedy generation changed")
        delta = abs(warm["answer_nll"] - cold["answer_nll"])
        if not math.isfinite(delta) or delta > 1e-6 + 1e-6 * abs(warm["answer_nll"]):
            raise AssertionError("cold answer loss exceeded tolerance")
        deviations.append(delta)
    return dict(pid=actual["pid"], max_abs_nll=max(deviations), replies_equal=True,
                tolerance="1e-6 + 1e-6 * abs(warm_nll)")


def _mode(arm: str) -> str:
    if arm in ("no_replay", "sparse_uniform"):
        return "uniform"
    if arm == "sparse_priority":
        return "priority"
    return "shuffled"


def run_seed(seed: int, args, root: Path) -> dict:
    started = time.perf_counter()
    torch.manual_seed(seed)
    data = curriculum(seed)
    train_rows = data["old"] + data["new"] + data["anchor"]
    validation_queries = {row["query"] for row in data["validation"]}
    if validation_queries.intersection(row["query"] for row in train_rows):
        raise AssertionError("validation query entered training rows")
    tok = ByteBPETokenizer.train_from_texts(
        [text for row in train_rows for text in (row["query"], row["answer"])],
        vocab_size=320, min_frequency=1, regex_version="v2",
    )
    width = pack(tok, train_rows)[0].size(1)
    model = make_model(tok).to(args.device)
    seed_dir = root / str(seed)
    seed_dir.mkdir()
    foundation = data["old"] + data["anchor"]
    rng = random.Random(seed + 100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    losses = []
    seen = set()
    foundation_budget = Counter()
    for _ in range(args.foundation_steps):
        indices = rng.sample(range(len(foundation)), args.batch_size)
        seen.update(indices)
        metrics = train_step(model, tok, [foundation[i] for i in indices], optimizer, width)
        losses.append(metrics.pop("loss"))
        foundation_budget.update(metrics)
    memory_ids = admit_old_facts(seen, len(data["old"]), args.memory_size, seed + 150)
    eval_rows = build_eval_rows(data, memory_ids)
    eval_path = seed_dir / "eval_rows.json"
    write_json(seed_dir / "dataset.json", data)
    write_json(eval_path, {"rows": eval_rows})
    model.zero_grad(set_to_none=True)
    foundation_path = seed_dir / "foundation"
    model.save_checkpoint(foundation_path, tok)
    before_rows = build_eval_rows(data, memory_ids, include_validation=False)
    before_path = seed_dir / "pre_validation_rows.json"
    write_json(before_path, {"rows": before_rows})
    before = evaluate_sparse(model, tok, before_rows)
    fit_rows = [dict(row, task=("old_memory" if row["task"] == "old" else row["task"]))
                for row in foundation]
    fit = evaluate_sparse(model, tok, fit_rows)
    before_cold = cold_check_sparse(foundation_path, before_path,
                                    before, seed_dir / "foundation_cold.json",
                                    args.threads, args.device)
    planner = random.Random(seed + 200)
    plan = []
    for _ in range(args.cycles):
        plan.append(dict(
            wake=[planner.sample(range(len(data["new"])), args.batch_size)
                  for _ in range(args.wake_steps)],
            sleep_new=[planner.sample(range(len(data["new"])), args.batch_size)
                       for _ in range(args.sleep_steps)],
        ))
    write_json(seed_dir / "schedule.json", dict(memory_ids=memory_ids, cycles=plan,
                                                 validation_queries=sorted(validation_queries)))
    arms = {}
    for arm in ARMS:
        arm_started = time.perf_counter()
        torch.manual_seed(seed + 300)
        branch = copy.deepcopy(model)
        opt = torch.optim.AdamW(branch.parameters(), lr=args.lr, weight_decay=0.01)
        memory = ErrorReplayMemory(args.memory_size, seed=seed + 400,
                                   decay=0.8, uniform_mix=0.2)
        initial_errors, probe_positions = row_errors(
            branch, tok, [data["old"][i] for i in memory_ids])
        for item, error in zip(memory_ids, initial_errors, strict=True):
            memory.observe(item, error)
        sample_rng = random.Random(seed + 500)
        counts = Counter()
        budget = Counter(probe_positions=probe_positions)
        branch_losses = []
        cycles = []
        for cycle, batches in enumerate(plan):
            for indices in batches["wake"]:
                metrics = train_step(branch, tok, [data["new"][i] for i in indices], opt, width)
                branch_losses.append(metrics.pop("loss"))
                budget.update(metrics)
                budget["new_examples"] += len(indices)
            errors, positions = row_errors(branch, tok, [data["old"][i] for i in memory.ids])
            budget["probe_positions"] += positions
            for item, error in zip(memory.ids, errors, strict=True):
                memory.observe(item, error)
            weights = memory.probabilities(_mode(arm))
            selected = []
            for new_ids in batches["sleep_new"]:
                sampled = draw(weights, args.batch_size, sample_rng)
                old_ids = [] if arm == "no_replay" else sampled
                selected.append(old_ids)
                rows = ([data["new"][i] for i in new_ids] if arm == "no_replay"
                        else [data["old"][i] for i in old_ids])
                counts.update(old_ids)
                metrics = train_step(branch, tok, rows, opt, width)
                branch_losses.append(metrics.pop("loss"))
                budget.update(metrics)
                budget["new_examples" if arm == "no_replay" else "old_examples"] += len(rows)
            cycles.append(dict(cycle=cycle + 1, training_probe_nll=errors,
                               priority=list(weights.items()), selected_old_ids=selected,
                               effective_sample_size=1 / sum(p * p for p in weights.values())))
        branch.zero_grad(set_to_none=True)
        branch.eval()
        path = seed_dir / arm
        branch.save_checkpoint(path, tok)
        after = evaluate_sparse(branch, tok, eval_rows)
        cold = cold_check_sparse(path, eval_path, after,
                                 seed_dir / f"{arm}_cold.json", args.threads, args.device)
        arms[arm] = dict(evaluation=after, cold=cold, budget=dict(budget), losses=branch_losses,
                         cycles=cycles, sample_counts=dict(counts),
                         training_probe_seconds=time.perf_counter() - arm_started,
                         checkpoint_sha256={p.name: digest_file(p) for p in sorted(path.iterdir())})
        print(json.dumps(dict(seed=seed, arm=arm, metrics=after["groups"], budget=dict(budget))), flush=True)
        write_json(seed_dir / f"{arm}_report.json", arms[arm])
    if len({item["budget"]["positions"] for item in arms.values()}) != 1:
        raise AssertionError("optimizer token-position budgets differ")
    if len({item["budget"]["probe_positions"] for item in arms.values()}) != 1:
        raise AssertionError("probe budgets differ")
    report = dict(seed=seed, config=model.config.to_dict(), parameters=model.parameter_report(),
                  width=width, memory_size=args.memory_size, foundation_steps=args.foundation_steps,
                  foundation_loss=losses, foundation_seen_indices=sorted(seen), memory_ids=memory_ids,
                  foundation_budget=dict(foundation_budget), foundation_fit=fit, before=before,
                  foundation_cold=before_cold, arms=arms,
                  foundation_learning_demonstrated=all(
                      fit["groups"][name]["accuracy"] >= 0.8 for name in ("old_memory", "anchor")),
                  seconds=time.perf_counter() - started)
    write_json(seed_dir / "report.json", report)
    return report


def aggregate(reports):
    summary = {}
    for arm in ARMS:
        summary[arm] = {}
        for task in EVAL_TASKS:
            values = [report["arms"][arm]["evaluation"]["groups"][task] for report in reports]
            summary[arm][task] = {metric: statistics.mean(item[metric] for item in values)
                                  for metric in ("accuracy", "answer_nll")}
    paired, paired_nll, forgetting = {}, {}, {}
    for control in ("sparse_uniform", "sparse_shuffled", "no_replay"):
        paired[control], paired_nll[control] = {}, {}
        for task in EVAL_TASKS:
            for metric, destination in (("accuracy", paired[control]),
                                        ("answer_nll", paired_nll[control])):
                values = [report["arms"]["sparse_priority"]["evaluation"]["groups"][task][metric] -
                          report["arms"][control]["evaluation"]["groups"][task][metric]
                          for report in reports]
                destination[task] = dict(per_seed=values, mean=statistics.mean(values))
    for arm in ARMS:
        forgetting[arm] = {}
        for task in reports[0]["before"]["groups"]:
            changes = [report["arms"][arm]["evaluation"]["groups"][task]["answer_nll"] -
                       report["before"]["groups"][task]["answer_nll"] for report in reports]
            forgetting[arm][task] = dict(per_seed=changes, mean=statistics.mean(changes))
    return dict(mean_metrics=summary, priority_minus_control_accuracy=paired,
                priority_minus_control_answer_nll=paired_nll,
                nll_change_from_foundation=forgetting,
                independent_units="seeds, not examples or cycles", n_seeds=len(reports),
                foundation_learning_demonstrated=all(r["foundation_learning_demonstrated"] for r in reports))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[51, 52, 53])
    parser.add_argument("--foundation-steps", type=int, default=160)
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--wake-steps", type=int, default=8)
    parser.add_argument("--sleep-steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--memory-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "xpu"), default="cpu")
    parser.add_argument("--cold-eval", type=Path)
    parser.add_argument("--eval-rows", type=Path)
    parser.add_argument("--cold-output", type=Path)
    args = parser.parse_args(argv)
    if args.cold_eval:
        if not args.eval_rows or not args.cold_output:
            parser.error("cold evaluation requires rows and output")
        model, tok = AdharaSRG.load_checkpoint(args.cold_eval, device=args.device)
        payload = json.loads(args.eval_rows.read_text(encoding="utf-8"))
        rows = payload["rows"] if isinstance(payload, dict) else payload
        write_json(args.cold_output, dict(pid=os.getpid(), evaluation=evaluate_sparse(model, tok, rows)))
        return
    if not args.out:
        parser.error("--out is required")
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        parser.error("seeds must be nonempty and distinct")
    if args.threads < 1:
        parser.error("threads must be positive")
    if not 1 <= args.batch_size < args.memory_size <= 16:
        parser.error("require 1 <= batch-size < memory-size <= 16")
    if args.memory_size % 2:
        parser.error("memory-size must be even so both paraphrases of each fact stay in one split")
    if min(args.foundation_steps, args.cycles, args.wake_steps, args.sleep_steps) < 1:
        parser.error("all budgets must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    if args.device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        parser.error("XPU was requested but is not available")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    source_root = Path(__file__).resolve().parents[1]
    manifest_paths = [Path(__file__).resolve(), source_root / "adhara_core" / "replay.py",
                      source_root / "scripts" / "bench_gwt_replay.py",
                      source_root / "scripts" / "audit_gwt_replay.py",
                      source_root / "scripts" / "audit_gwt_sparse.py"]
    manifest = {str(path.relative_to(source_root)): digest_file(path) for path in manifest_paths}
    write_json(root / "plan.json", dict(options={k: str(v) if isinstance(v, Path) else v
                                                   for k, v in vars(args).items()},
                                        train_pid=os.getpid(),
                                        protocol="sparse old-memory rehearsal with untouched template validation",
                                        source_manifest=manifest,
                                         limits=["synthetic associations, not open-domain language modeling",
                                                "validation templates never enter tokenizer or optimizer",
                                                "memory contains twelve of twenty-four rows as six complete facts",
                                                "three seeds are descriptive independent units"]))
    reports = [run_seed(seed, args, root) for seed in args.seeds]
    unchanged = all(digest_file(source_root / name) == digest for name, digest in manifest.items())
    if not unchanged:
        raise RuntimeError("source changed during sparse rehearsal")
    summary = aggregate(reports)
    summary["source_manifest"] = manifest
    summary["source_unchanged"] = unchanged
    write_json(root / "summary.json", summary)


if __name__ == "__main__":
    main()
