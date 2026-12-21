"""Reward coverage and information transport experiments on a portable base."""
from __future__ import annotations

import copy
import torch

from adhara_core import OfflineUpdater
from scripts.reasoning_common import (anchors, arguments, cold, config, load, references,
                                      trajectory_data, write_result)
from scripts.reasoning_tasks import encode_prompt, generate, grouped_scores, score, transport


SCOPES = {"all": {}, "without_E": {"freeze_e": True},
          "attention": {"adapter": "attention"}, "delta": {"adapter": "delta"}}


def reward(model, tok, args, seed):
    problems = [p for task in ("T1", "T3") for level in range(7 if task == "T3" else 6)
                for p in generate(task, level, "Development", args.questions, seed)]
    result = cold(model, tok, problems, args, seed+1024, audit=True)
    result["levels"] = grouped_scores(problems, result.pop("outputs"), tok)
    result["cold_start"] = {
        task: any(result["levels"][f"{task}-{i}"]["valid_format"] for i in (0,1)) for task in ("T1","T3")}
    return result


def transport_matrix(model, tok, args, seed, metadata):
    updater = OfflineUpdater(steps=args.steps, lr=args.lr)
    opts = config(args, seed, tok)
    rows = {}
    original, historical = references(args, model, metadata)
    tasks = [("copy",0), *(("distance", gap) for gap in (16,64,256)), ("overwrite",0), ("swap",0)]
    for k in ((1,2) if args.carrier == "sandbox" else (model.config.top_k_seq_ops,)):
        base = copy.deepcopy(model)
        base.sequence_ops.top_k = base.config.top_k_seq_ops = k
        language = base if original is model else original
        language.sequence_ops.top_k = language.config.top_k_seq_ops = k
        # Run the unmodified baseline once per k. Share it across failed training
        # attempts, keeping failures distinct from measured post-update scores.
        dev = [transport(task, gap, "Development", args.questions, seed, tok) for task, gap in tasks]
        problems = [p for group in dev for p in group]
        raw = cold(base, tok, problems, args, seed+3000+k, audit=True)
        raw["scores"] = grouped_scores(problems, raw.pop("outputs"), tok)
        rows[k] = {"base": raw, "tasks": {}}
        other = anchors(args, tok, [encode_prompt(q,tok) for p in problems for q in p.prompts])
        for (kind, gap), held in zip(tasks, dev):
            train, locate = [transport(kind, gap, "Training", args.train_questions, seed, tok, j)
                             for j in range(2)]
            data, traj = trajectory_data(base, tok, train, locate, args, other)
            plan = updater.locate_skill(base, data, opts) if data.locate and data.positives else None
            item = dict(trajectories=traj, arms={})
            for scope, kwargs in SCOPES.items():
                torch.manual_seed(seed)
                trial = copy.deepcopy(base)
                report = updater.evolve_skill(trial, data, tok, base=language, skill_snapshot=historical,
                                              options=opts, plan=plan, strategy="local",
                                              guard_device=args.device, **kwargs)
                row = vars(report)
                if report.accepted:
                    evaluation = cold(trial, tok, held, args, seed+4000, audit=True)
                    evaluation["score"] = score(held, evaluation.pop("outputs"), tok)[0]
                    row["cold"] = evaluation
                item["arms"][scope] = row
                del trial
            rows[k]["tasks"][f"{kind}-{gap}"] = item
        del base
    return rows


def run(args, seed):
    model, tok, result = load(args, seed)
    if args.mode in ("all", "reward"):
        result["reward"] = reward(model, tok, args, seed)
    if args.mode in ("all", "transport"):
        result["transport"] = transport_matrix(model, tok, args, seed, result)
    return write_result(args, "diagnostics", seed, result)


def main(argv=None):
    args = arguments(__doc__, argv)
    return [run(args, seed) for seed in args.seeds]


if __name__ == "__main__":
    main()
