"""Clean-birth transfer gate for Adhara-SRG.

This adapts the inheritance research's prerequisite gate and birth factorial:
one shared foundation, one parent adaptation, then prelearn/full/int8/surrogate
birth conditions. It deliberately does not test parent selection or generations.
Validation templates are opened only after the parent learning gate is decided.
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
import time
from pathlib import Path

import torch

from adhara_core import AdharaSRG, ByteBPETokenizer
from scripts.bench_gwt_replay import make_model, pack, train_step
from scripts.bench_gwt_sparse import (
    build_eval_rows,
    cold_check_sparse,
    curriculum,
    evaluate_sparse,
    state_signature,
    write_json,
)
from scripts.gwt_delta import apply_delta, encode_delta, payload_bytes


CONDITIONS = ("prelearn", "full", "int8", "surrogate")


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_foundation_parent(seed, args, tok, data, width):
    train_rows = data["old"] + data["new"] + data["anchor"]
    foundation_rows = data["old"] + data["anchor"]
    model = make_model(tok).to(args.device)
    foundation_opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    foundation_losses = []
    rng = random.Random(seed + 100)
    for _ in range(args.foundation_steps):
        indices = rng.sample(range(len(foundation_rows)), args.batch_size)
        metrics = train_step(model, tok, [foundation_rows[i] for i in indices], foundation_opt, width)
        foundation_losses.append(metrics["loss"])
    model.zero_grad(set_to_none=True)
    model.eval()
    birth = copy.deepcopy(model)
    parent = copy.deepcopy(model)
    parent_opt = torch.optim.AdamW(parent.parameters(), lr=args.lr, weight_decay=0.01)
    parent_losses = []
    parent_rng = random.Random(seed + 200)
    for _ in range(args.parent_steps):
        indices = parent_rng.sample(range(len(data["new"])), args.batch_size)
        metrics = train_step(parent, tok, [data["new"][i] for i in indices], parent_opt, width)
        parent_losses.append(metrics["loss"])
    parent.zero_grad(set_to_none=True)
    parent.eval()
    return birth, parent, dict(foundation_losses=foundation_losses, parent_losses=parent_losses)


def evaluate_gate(model, tok, data):
    birth_rows = data["old"] + data["new"] + data["anchor"]
    return evaluate_sparse(model, tok, birth_rows)


def run_seed(seed: int, args, root: Path):
    started = time.perf_counter()
    torch.manual_seed(seed)
    data = curriculum(seed)
    train_rows = data["old"] + data["new"] + data["anchor"]
    tok = ByteBPETokenizer.train_from_texts(
        [text for row in train_rows for text in (row["query"], row["answer"])],
        vocab_size=320, min_frequency=1, regex_version="v2",
    )
    width = pack(tok, train_rows)[0].size(1)
    birth, parent, losses = train_foundation_parent(seed, args, tok, data, width)
    birth_new = evaluate_sparse(birth, tok, data["new"])
    parent_new = evaluate_sparse(parent, tok, data["new"])
    nll_drop = birth_new["groups"]["new"]["answer_nll"] - parent_new["groups"]["new"]["answer_nll"]
    accuracy_gain = parent_new["groups"]["new"]["accuracy"] - birth_new["groups"]["new"]["accuracy"]
    learning_gate = bool(nll_drop >= args.gate_min_nll_drop and accuracy_gain >= 0.0)
    seed_dir = root / str(seed)
    seed_dir.mkdir()
    write_json(seed_dir / "dataset.json", data)
    eval_rows = build_eval_rows(data, list(range(len(data["old"]))))
    eval_path = seed_dir / "eval_rows.json"
    write_json(eval_path, {"rows": eval_rows})
    write_json(seed_dir / "learning_gate.json", dict(
        seed=seed, gate_min_nll_drop=args.gate_min_nll_drop,
        birth_new=birth_new["groups"]["new"], parent_new=parent_new["groups"]["new"],
        nll_drop=nll_drop, accuracy_gain=accuracy_gain,
        learning_gate=learning_gate,
        interpretation="gate only; no transfer claim when false",
    ))
    birth_path = seed_dir / "birth"
    parent_path = seed_dir / "parent"
    birth.save_checkpoint(birth_path, tok)
    parent.save_checkpoint(parent_path, tok)
    base = birth
    package = encode_delta(base, parent)
    package_path = seed_dir / "delta.pt"
    torch.save(package, package_path)
    package = torch.load(package_path, weights_only=True, map_location="cpu")
    int8_model = apply_delta(base, package)
    surrogate_model = apply_delta(base, package, shuffle_seed=seed + 700)
    candidates = {
        "prelearn": birth,
        "full": parent,
        "int8": int8_model,
        "surrogate": surrogate_model,
    }
    rows = []
    for condition, candidate in candidates.items():
        path = seed_dir / condition
        candidate.save_checkpoint(path, tok)
        candidate.to(args.device)
        evaluation = evaluate_sparse(candidate, tok, eval_rows)
        cold = cold_check_sparse(path, eval_path, evaluation,
                                 seed_dir / f"{condition}_cold.json", args.threads, args.device)
        candidate.cpu()
        rows.append(dict(condition=condition, evaluation=evaluation, cold=cold,
                         checkpoint_sha256={p.name: digest_file(p) for p in sorted(path.iterdir())}))
    result = dict(
        seed=seed, width=width, config=birth.config.to_dict(), parameters=birth.parameter_report(),
        foundation_steps=args.foundation_steps, parent_steps=args.parent_steps,
        learning_gate=learning_gate, learning_gate_record=load_json(seed_dir / "learning_gate.json"),
        losses=losses, conditions={row.pop("condition"): row for row in rows},
        package_bytes=package_path.stat().st_size, logical_values_scales_bytes=payload_bytes(package),
        full_model_bytes=(seed_dir / "full" / "model.pt").stat().st_size,
        delta_sha256=digest_file(package_path),
        birth_state_sha256=state_signature(birth), parent_state_sha256=state_signature(parent),
        seconds=time.perf_counter() - started,
    )
    write_json(seed_dir / "report.json", result)
    print(json.dumps(dict(seed=seed, learning_gate=learning_gate,
                          nll_drop=nll_drop, accuracy_gain=accuracy_gain,
                          metrics={name: value["evaluation"]["groups"]
                                   for name, value in result["conditions"].items()})), flush=True)
    return result


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def aggregate(reports):
    tasks = tuple(reports[0]["conditions"][CONDITIONS[0]]["evaluation"]["groups"])
    result = {}
    for condition in CONDITIONS:
        result[condition] = {}
        for task in tasks:
            values = [report["conditions"][condition]["evaluation"]["groups"][task]
                      for report in reports]
            result[condition][task] = {
                metric: statistics.mean(item[metric] for item in values)
                for metric in ("accuracy", "answer_nll")
            }
    return dict(n_seeds=len(reports), seeds=[r["seed"] for r in reports],
                learning_gate_rate=statistics.mean(r["learning_gate"] for r in reports),
                mean_metrics=result, independent_units="seeds, not prompts",
                limitations=["synthetic current curriculum", "full is an upper bound, not a deployable genome",
                             "surrogate preserves quantized value distribution and is not a blank control",
                             "no parent selection or multi-generation inference"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[61, 62, 63])
    parser.add_argument("--foundation-steps", type=int, default=160)
    parser.add_argument("--parent-steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--gate-min-nll-drop", type=float, default=0.1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "xpu"), default="cpu")
    args = parser.parse_args(argv)
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be nonempty and distinct")
    if min(args.foundation_steps, args.parent_steps, args.batch_size, args.threads) < 1:
        parser.error("budgets must be positive")
    if args.device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        parser.error("XPU is unavailable")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    source_root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve(), source_root / "scripts" / "gwt_delta.py",
             source_root / "scripts" / "bench_gwt_sparse.py",
             source_root / "scripts" / "bench_gwt_replay.py"]
    manifest = {str(path.relative_to(source_root)): digest_file(path) for path in paths}
    write_json(root / "plan.json", dict(
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        protocol="prerequisite learning gate plus clean birth prelearn/full/int8/surrogate",
        source_manifest=manifest,
        limits=["no parent selection or lineage", "validation is current synthetic template split",
                "learning gate is a prerequisite, not evidence of inheritance by itself"]
    ))
    reports = [run_seed(seed, args, root) for seed in args.seeds]
    summary = aggregate(reports)
    summary["source_manifest"] = manifest
    summary["source_unchanged"] = all(digest_file(source_root / name) == digest
                                      for name, digest in manifest.items())
    write_json(root / "summary.json", summary)


if __name__ == "__main__":
    main()
