"""Fixed-depth, shared-trajectory skill growth comparisons and cold causal audits."""
from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import time
import torch

from adhara_core import AdharaSRG, EOS_ID, OfflineUpdater
from adhara_core.skill_eval import cold_request
from scripts.reasoning_common import (anchors, arguments, cold, config, digest, load, references,
                                      trajectory_data, write_result)
from scripts.reasoning_tasks import coverage, encode_prompt, generate, grouped_scores, score


ARMS = {
    "A1": dict(strategy="static"),
    "A2": dict(strategy="in_place"),
    "A3": dict(strategy="random"),
    "A4": dict(strategy="local"),
    "A4-global": dict(strategy="global"),
    "A5": dict(strategy="local", adapter="both"),
    "A5-matched": dict(strategy="local", adapter="both", match=True),
}


def identity_read(model, tok, ids, args):
    with tempfile.TemporaryDirectory() as path:
        model.save_checkpoint(path, tok)
        # Bound the serialized logit trace, but always decode the full question.
        result = cold_request(path, device=args.device, identity=ids[:12], answer_prompt=ids, limit=args.limit)
        result["sha256"] = digest(path)
        return result


def identical(before, after):
    result = dict(pid=after["pid"], sha256=after["sha256"])
    for mode in ("reference", "fast"):
        a, b = before[mode], after[mode]
        left, right = torch.tensor(a["logits"]), torch.tensor(b["logits"])
        routes = torch.tensor(a["routes"]) == torch.tensor(b["routes"])
        complete = a["answer"][-1:] == b["answer"][-1:] == [EOS_ID]
        same = a["answer"] == b["answer"]
        result[mode] = dict(equal=torch.equal(left, right), max_abs=float((left-right).abs().max()),
                            global_topk=float(routes.float().mean()), decoded_equal=same,
                            complete=complete, answer_consistency=float(same) if complete else None,
                            full_topk_consistency=float(routes.all(-1).float().mean()),
                            changed_member_hits=int((torch.tensor(a["members"]) != torch.tensor(b["members"])).sum()))
    return result


def identity_audit(base, tok, training_prompt, args, seed):
    # Exercise multi-level layout in an isolated copy. Core learning itself is depth one.
    model = copy.deepcopy(base)
    pool = model.unit_pool
    start = len(pool.bifurcation_children)
    model.config.max_bifurcation_children = max(start+3, model.config.max_bifurcation_children)
    model.config.max_bifurcation_depth = 3
    ids = encode_prompt(training_prompt, tok)
    before = identity_read(model, tok, ids, args)
    source = next(uid for uid in torch.tensor(before["reference"]["members"]).flatten().tolist()
                  if uid >= 0 and not pool.pages[uid//pool.page_size].writable_mask[uid%pool.page_size])
    rows = []
    rng = torch.Generator().manual_seed(seed)
    for _ in range(3):
        source = pool.split_bifurcation(source, torch.randn(model.d_routing, generator=rng), -2.)
        read = identity_read(model, tok, ids, args)
        row = identical(before, read)
        for mode in ("reference", "fast"):
            row[mode]["new_child_hits"] = int((torch.tensor(read[mode]["members"]) == source).sum())
        rows.append(row)
    pool.revert_bifurcation_children(start)
    undo = identical(before, identity_read(model, tok, ids, args))
    passed = all(r["reference"]["equal"] and r["reference"]["decoded_equal"]
                 and r["reference"]["global_topk"] == 1. for r in [*rows, undo])
    passed = passed and all(r["reference"]["new_child_hits"] > 0 for r in rows)
    passed = passed and undo["reference"]["changed_member_hits"] == 0
    return dict(passed=passed, initial_pid=before["pid"], initial_sha256=before["sha256"],
                splits=rows, reverted=undo)


def measure(model, tok, questions, args, seed, first=None, second=None):
    raw = cold(model, tok, questions, args, seed, audit=True)
    outputs = raw.pop("outputs")
    raw["summary"] = score(questions, outputs, tok)[0]
    raw["levels"] = grouped_scores(questions, outputs, tok)
    raw["lengths"] = {}
    for label, levels in (("matched", (2,3)), ("extrapolation", (4,5,6))):
        subset, draws, offset = [], [], 0
        for p in questions:
            if p.level in levels:
                subset.append(p)
                draws.extend(outputs[offset:offset+len(p.prompts)])
            offset += len(p.prompts)
        raw["lengths"][label] = score(subset, draws, tok)[0]
    if first is not None:
        raw["coverage"] = coverage(first["summary"]["outcomes"], second["summary"]["outcomes"],
                                   raw["summary"]["outcomes"])
        for section in ("levels", "lengths"):
            for key, group in raw[section].items():
                group["coverage"] = coverage(first[section][key]["outcomes"],
                                             second[section][key]["outcomes"], group["outcomes"])
    return raw


def validate_budget(arms):
    reference = arms["A4"]["metrics"]
    if not reference.get("trainable"):
        return "insufficient_signal"
    for name, arm in arms.items():
        if name == "A0":
            continue
        metrics = arm["metrics"]
        if not metrics.get("trainable"):
            return "incomplete"
        if name != "A5" and metrics["trainable"] != reference["trainable"]:
            raise RuntimeError(f"parameter budget mismatch in {name}")
        if len(metrics["history"]) != len(reference["history"]):
            raise RuntimeError(f"optimization step mismatch in {name}")
        if metrics["trajectories"] != reference["trajectories"] or (
                metrics.get("sampling_sha256") != reference.get("sampling_sha256")):
            raise RuntimeError(f"training samples differ in {name}")
        if name in ("A2", "A4-global") and metrics["parents"] != reference["parents"]:
            raise RuntimeError(f"parent mismatch in {name}")
        if name in ("A3", "A4-global", "A5", "A5-matched") and metrics["actual"] != reference["actual"]:
            raise RuntimeError(f"growth count mismatch in {name}")
    return "matched"


def run(args, seed):
    base, tok, report = load(args, seed)
    phase = "Final Blind" if args.stage == "final" else "Development"
    key = "core_"+args.stage
    if phase == "Final Blind" and (args.out_dir/f"{key}_{seed}.json").exists():
        raise FileExistsError("refusing to overwrite final evaluation")
    report["split"] = phase
    opts = config(args, seed, tok)
    updater = OfflineUpdater(steps=args.steps, lr=args.lr)
    train, locate = [[p for task in ("T1","T3") for level in (2,3)
                      for p in generate(task, level, "Training", args.train_questions, seed, partition=i)]
                     for i in range(2)]
    data, report["sampling"] = trajectory_data(base, tok, train, locate, args, anchors(args, tok))
    report["identity"] = identity_audit(base, tok, train[0].prompts[0], args, seed)
    if not report["identity"]["passed"]:
        report["status"] = "identity_failed"
        return write_result(args, key, seed, report)
    plan = updater.locate_skill(base, data, opts) if data.locate and data.positives else None
    if plan:
        report["selection"] = plan.metrics
    original, historical = references(args, base, report)
    # Fix every arm and its gate outcome before drawing a single held-out sample.
    with tempfile.TemporaryDirectory() as root:
        arms = report["arms"] = {"A0": dict(accepted=True, reason="baseline")}
        for name, settings in ARMS.items():
            torch.manual_seed(seed)
            begin = time.perf_counter()
            if torch.device(args.device).type == "cuda":
                torch.cuda.reset_peak_memory_stats(args.device)
            candidate = copy.deepcopy(base)
            result = updater.evolve_skill(candidate, data, tok, base=original, skill_snapshot=historical,
                                          options=opts, plan=plan, guard_device=args.device, **settings)
            arms[name] = vars(result)
            result.metrics.update(sampling_sha256=report["sampling"]["sha256"],
                                  update_seconds=time.perf_counter()-begin,
                                  training_peak_bytes=(torch.cuda.max_memory_allocated(args.device)
                                                       if torch.device(args.device).type == "cuda" else None))
            if result.accepted:
                candidate.save_checkpoint(Path(root)/name, tok)
            del candidate
        report["budget_status"] = validate_budget(arms)
        if args.stage == "final" and (not arms["A4"]["accepted"] or report["budget_status"] != "matched"):
            report["status"] = "blind_not_opened"
            return write_result(args, key+"_blocked", seed, report)
        questions = [p for task in ("T1", "T3") for level in (2,3,4,5,6)
                     for p in generate(task, level, phase, args.questions, seed)]
        reserved = {tuple(q) for rows in vars(data).values() for q, _ in rows}
        if any(tuple(encode_prompt(q, tok)) in reserved for p in questions for q in p.prompts):
            raise ValueError("evaluation overlap")
        first = measure(base, tok, questions, args, seed+100000)
        second = measure(base, tok, questions, args, seed+200000)
        arms["A0"].update(first=first, second=second)
        if first["sha256"] != second["sha256"]:
            raise RuntimeError("inconsistent base weights or configuration")
        def evaluate(model):
            return measure(model, tok, questions, args, seed+300000, first, second)
        for name in ARMS:
            row = arms[name]
            if not row["accepted"]:
                continue
            candidate, _ = AdharaSRG.load_checkpoint(Path(root)/name, device=args.device)
            row["evaluation"] = evaluate(candidate.eval())
            if name == "A4":
                pool = candidate.unit_pool
                start = len(base.unit_pool.bifurcation_children)
                pool.shuffle_bifurcation_directions(seed, start)
                row["shuffled"] = evaluate(candidate)
                pool.revert_bifurcation_children(start)
                row["reverted"] = evaluate(candidate)
            del candidate
    report["status"] = "evaluated" if arms["A4"]["accepted"] else arms["A4"]["reason"]
    return write_result(args, key, seed, report)


def main(argv=None):
    args = arguments(__doc__, argv, core=True)
    return [run(args, seed) for seed in args.seeds]


if __name__ == "__main__":
    main()
