"""Read-only artifact audit for the clean-birth transfer gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


CONDITIONS = ("prelearn", "full", "int8", "surrogate")
FILES = {"config.json", "model.pt", "tokenizer.json"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def check(rows, name, condition, detail=None):
    item = {"name": name, "passed": bool(condition)}
    if detail is not None:
        item["detail"] = detail
    rows.append(item)


def checkpoint_hashes(path: Path):
    entries = {item.name for item in path.iterdir()}
    if entries != FILES or not all((path / name).is_file() for name in FILES):
        raise ValueError(f"portable checkpoint file set mismatch: {path}")
    return {name: sha(path / name) for name in sorted(FILES)}


def audit(run: Path, source_root: Path):
    run = run.resolve()
    plan = load(run / "plan.json")
    checks = []
    manifest = {PurePosixPath(name.replace("\\", "/")): digest
                for name, digest in plan["source_manifest"].items()}
    if "train_pid" not in plan:
        check(checks, "plan.train_pid_missing_legacy", True,
              "legacy run omitted train PID; cold PID is internally cross-checked only")
    for name, expected in manifest.items():
        path = (source_root / str(name)).resolve()
        check(checks, f"source.{name.as_posix()}",
              path.is_relative_to(source_root) and path.is_file() and sha(path) == expected)
    reports = []
    for seed in plan["options"]["seeds"]:
        folder = run / str(seed)
        report = load(folder / "report.json")
        reports.append(report)
        gate = load(folder / "learning_gate.json")
        check(checks, f"{seed}.seed", report["seed"] == seed)
        check(checks, f"{seed}.gate_record", report["learning_gate_record"] == gate)
        check(checks, f"{seed}.gate_consistency", report["learning_gate"] == gate["learning_gate"])
        check(checks, f"{seed}.gate_finite", all(abs(float(gate[key])) < float("inf")
                                                  for key in ("nll_drop", "accuracy_gain")))
        package = folder / "delta.pt"
        check(checks, f"{seed}.delta_hash", sha(package) == report["delta_sha256"])
        check(checks, f"{seed}.delta_positive", report["package_bytes"] > 0
              and report["logical_values_scales_bytes"] > 0)
        for condition in CONDITIONS:
            record = report["conditions"][condition]
            path = folder / condition
            try:
                hashes = checkpoint_hashes(path)
            except (OSError, ValueError):
                hashes = None
            check(checks, f"{seed}.{condition}.checkpoint_hashes",
                  hashes == record["checkpoint_sha256"])
            cold = load(folder / f"{condition}_cold.json")
            evaluation = record["evaluation"]
            check(checks, f"{seed}.{condition}.cold_pid",
                  cold["pid"] == record["cold"]["pid"] and
                  (cold["pid"] != plan["train_pid"] if "train_pid" in plan
                   else isinstance(cold["pid"], int) and cold["pid"] > 0))
            check(checks, f"{seed}.{condition}.cold_behavior",
                  cold["evaluation"]["answers"] == evaluation["answers"]
                  or all(a["reply"] == b["reply"] for a, b in
                         zip(cold["evaluation"]["answers"], evaluation["answers"])))
            check(checks, f"{seed}.{condition}.cold_tolerance",
                  record["cold"]["tolerance"] == "1e-6 + 1e-6 * abs(warm_nll)"
                  and record["cold"]["max_abs_nll"] <= 1e-6 + 1e-6 *
                  max(abs(row["answer_nll"]) for row in evaluation["answers"]))
            check(checks, f"{seed}.{condition}.flags",
                  evaluation["online_write"] is False and evaluation["session_state"] is False
                  and evaluation["state_unchanged"] is True)
    expected_source = plan["source_manifest"]
    summary = load(run / "summary.json")
    check(checks, "summary.seed_count", summary["n_seeds"] == len(reports))
    check(checks, "summary.seed_ids", summary["seeds"] == [r["seed"] for r in reports])
    check(checks, "summary.gate_rate", summary["learning_gate_rate"] ==
          sum(bool(r["learning_gate"]) for r in reports) / len(reports))
    check(checks, "summary.source_manifest", summary["source_manifest"] == expected_source)
    failed = [item for item in checks if not item["passed"]]
    return dict(status="failed" if failed else "passed_with_limitations",
                scope="clean_birth_artifact_and_gate_record_audit_not_optimizer_replay",
                checks_passed=len(checks) - len(failed), checks_failed=len(failed),
                checks=checks, learning_gate_rate=summary["learning_gate_rate"],
                seeds=[r["seed"] for r in reports],
                limitations=["does not load model.pt or rerun inference", "full is an upper bound",
                              "legacy run plan omitted train PID; no train-vs-cold PID proof",
                              "delta is a full-SRG parameter delta, not a policy-only whitelist",
                              "surrogate preserves quantized value distributions"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    run = args.run.resolve()
    out = args.out.resolve()
    if out.is_relative_to(run):
        parser.error("audit output must be outside run")
    if out.exists():
        raise FileExistsError(out)
    result = audit(run, Path(__file__).resolve().parents[1])
    write(out, result)
    print(json.dumps({key: result[key] for key in ("status", "checks_passed", "checks_failed")}))
    return 1 if result["checks_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
