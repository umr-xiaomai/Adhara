"""Zero-training storage-fidelity diagnostic for every pilot foundation.

Compare a reconstructed common random base, the learned full foundation,
per-tensor int8 deltas, and a coordinate-shuffled delta control. Shared base
bytes are disclosed separately. Decoding restores FP32 parameters; this is not
an inference-memory optimization or a demonstration of biological inheritance.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch

from adhara_core import AdharaSRG
from scripts.bench_gwt_replay import cold_check, digest_file, evaluate, make_model, write_json
from scripts.gwt_delta import apply_delta, encode_delta, payload_bytes


def parameter_error(base, parent, candidate):
    old = dict(base.named_parameters())
    target = dict(parent.named_parameters())
    actual = dict(candidate.named_parameters())
    error_sq, delta_sq, maximum = 0.0, 0.0, 0.0
    for name, weight in target.items():
        reference = weight.detach().cpu().double()
        difference = actual[name].detach().cpu().double() - reference
        delta = reference - old[name].detach().cpu().double()
        error_sq += float(difference.square().sum())
        delta_sq += float(delta.square().sum())
        maximum = max(maximum, float(difference.abs().max()))
    return dict(max_abs=maximum, l2=math.sqrt(error_sq),
                relative_to_learned_delta_l2=math.sqrt(error_sq / delta_sq) if delta_sq else 0.0)


def summarize(records):
    result = {}
    for condition in ("base", "full", "int8", "shuffled"):
        result[condition] = {}
        for task in ("old", "new", "anchor"):
            groups = [row["conditions"][condition]["evaluation"]["groups"][task] for row in records]
            result[condition][task] = {name: statistics.mean(g[name] for g in groups)
                                      for name in ("accuracy", "answer_nll")}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "xpu"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("threads must be positive")
    source = args.run.resolve()
    plan = json.loads((source / "plan.json").read_text(encoding="utf-8"))
    pilot_summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    if not pilot_summary["source_unchanged"]:
        raise ValueError("input pilot reports source drift")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.device == "xpu" and not torch.xpu.is_available():
        raise ValueError("XPU is unavailable; no implicit CPU fallback")
    started = time.perf_counter()
    source_root = Path(__file__).resolve().parents[1]
    files = (Path(__file__).resolve(), source_root / "scripts" / "gwt_delta.py")
    manifest = {str(p.relative_to(source_root)): digest_file(p) for p in files}
    write_json(root / "plan.json", dict(
        input_run=str(source), input_summary_sha256=digest_file(source / "summary.json"),
        seeds=plan["options"]["seeds"], checkpoint_choice="all foundations, not best-performing arms",
        conditions=["base", "full", "int8", "shuffled"], training_steps=0,
        device=args.device, torch=torch.__version__, pid=os.getpid(), source_manifest=manifest,
        limits=["shared random base is required and is not counted as part of the delta",
                "decoded candidates use FP32 parameters, not int8 inference",
                "same weak synthetic holdout as pilot; no new generalization evidence",
                "does not measure multi-generation selection or post-birth learning speed"],
    ))
    records = []
    for seed in plan["options"]["seeds"]:
        seed_dir = root / str(seed)
        seed_dir.mkdir()
        parent_path = source / str(seed) / "foundation"
        parent, tok = AdharaSRG.load_checkpoint(parent_path)
        torch.manual_seed(seed)
        base = make_model(tok)
        if base.config.to_dict() != parent.config.to_dict():
            raise ValueError("cannot reproduce the pilot's common base architecture")
        package = encode_delta(base, parent)
        package_path = seed_dir / "delta.pt"
        torch.save(package, package_path)
        # Exercise the real on-disk, weights-only package, not just an in-memory object.
        package = torch.load(package_path, weights_only=True, map_location="cpu")
        decoded = apply_delta(base, package)
        shuffled = apply_delta(base, package, shuffle_seed=seed + 700)
        rows_path = source / str(seed) / "eval_rows.json"
        rows = json.loads(rows_path.read_text(encoding="utf-8"))
        identities = {p.name: digest_file(p) for p in parent_path.iterdir()}
        record = dict(seed=seed, parent_checkpoint_sha256=identities,
                      tokenizer_sha256=identities["tokenizer.json"],
                      config_sha256=identities["config.json"],
                      logical_values_scales_bytes=payload_bytes(package),
                      actual_package_bytes=package_path.stat().st_size,
                      package_sha256=digest_file(package_path),
                      full_parent_model_file_bytes=(parent_path / "model.pt").stat().st_size,
                      conditions={})
        for name, candidate in (("base", base), ("full", parent), ("int8", decoded), ("shuffled", shuffled)):
            error = parameter_error(base, parent, candidate)
            checkpoint = seed_dir / name
            candidate.save_checkpoint(checkpoint, tok)
            candidate.to(args.device)
            evaluation = evaluate(candidate, tok, rows)
            cold = cold_check(checkpoint, rows_path, evaluation,
                               seed_dir / f"{name}_cold.json", args.threads, args.device)
            candidate.cpu()
            record["conditions"][name] = dict(evaluation=evaluation, cold=cold,
                                              reconstruction_error=error,
                                              checkpoint_sha256={p.name: digest_file(p) for p in checkpoint.iterdir()})
        record["shared_base_checkpoint_bytes"] = sum(p.stat().st_size for p in (seed_dir / "base").iterdir())
        record["delta_to_parent_file_ratio"] = record["actual_package_bytes"] / record["full_parent_model_file_bytes"]
        full = record["conditions"]["full"]["evaluation"]["answers"]
        for name in ("int8", "shuffled"):
            other = record["conditions"][name]["evaluation"]["answers"]
            record["conditions"][name]["greedy_agreement_with_full"] = statistics.mean(
                a["reply"] == b["reply"] for a, b in zip(full, other, strict=True))
        write_json(seed_dir / "report.json", record)
        records.append(record)
        print(json.dumps(dict(seed=seed, package_bytes=record["actual_package_bytes"],
                              full_bytes=record["full_parent_model_file_bytes"],
                              metrics={name: value["evaluation"]["groups"]
                                       for name, value in record["conditions"].items()})), flush=True)
    if not all(digest_file(source_root / name) == value for name, value in manifest.items()):
        raise RuntimeError("diagnostic source changed during execution")
    write_json(root / "summary.json", dict(
        mean_metrics=summarize(records), seeds=plan["options"]["seeds"], training_steps=0,
        logical_values_scales_bytes=[r["logical_values_scales_bytes"] for r in records],
        actual_package_bytes=[r["actual_package_bytes"] for r in records],
        shared_base_checkpoint_bytes=[r["shared_base_checkpoint_bytes"] for r in records],
        full_parent_model_file_bytes=[r["full_parent_model_file_bytes"] for r in records],
        delta_to_parent_file_ratio=[r["delta_to_parent_file_ratio"] for r in records],
        int8_greedy_agreement=[r["conditions"]["int8"]["greedy_agreement_with_full"] for r in records],
        source_unchanged=True, seconds=time.perf_counter() - started,
    ))


if __name__ == "__main__":
    main()
