"""Paired checkpoints and held-out comparisons. Always record failed gates."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(wiki, control, dialogue, edits, folder):
    digest = hashlib.sha256((folder / "model.pt").read_bytes()).hexdigest()
    tokenizer = hashlib.sha256((folder / "tokenizer.json").read_bytes()).hexdigest()
    if any(item["checkpoint"] != digest or item["seed"] != wiki["seed"] for item in (wiki, dialogue, edits)):
        raise ValueError("unpaired checkpoint or seed")
    artifacts = [item.get("artifact") for item in (wiki, dialogue, edits)]
    if any(artifacts):
        from scripts.bench_paged import artifact_digest
        if artifacts != [artifact_digest(folder)] * 3:
            raise ValueError("different configuration, vocabulary or model")
    if dialogue.get("calibrate") or edits.get("precision") != "identity":
        raise ValueError("expected uncalibrated paired trials")
    if tokenizer != wiki["tokenizer"] or any(
            wiki[k] != control[k] for k in ("seed", "windows", "tokenizer", "val_tokens", "seq_len")):
        raise ValueError("different evaluation data")
    if wiki["arm"] != "paged" or control["arm"] != "static":
        raise ValueError("expected paged and static arms")
    if wiki["pid"] == control["pid"] or edits["rounds"][-1]["round"] != 50:
        raise ValueError("missing independent evaluation or incomplete sequence")
    rows = dialogue["rows"]
    corr = [r for r in rows if r["kind"] == "correction"]
    if len(corr) != 12:
        raise ValueError("incomplete dialogue trials")
    pids = [dialogue["baseline"]["pid"], *(r["pid"] for r in edits["rounds"]),
            *(r[k]["pid"] for r in corr for k in ("autonomous", "confirmed"))]
    if len(set(pids)) != len(pids) or any(pid <= 0 for pid in pids):
        raise ValueError("cold reader reuse")
    attempts = edits.get("attempts", edits["rounds"])
    if len(attempts) != 50 or edits["track"] != "A" or edits["stream"] != "stream":
        raise ValueError("expected 50 Track A edits")
    stats = dict(seed=wiki["seed"], checkpoint=digest, artifact=artifacts[0], windows=wiki["windows"], cold_readers=len(pids),
                 control=control["checkpoint"], ppl=wiki["val_ppl"], static=control["val_ppl"],
                 degradation=wiki["val_ppl"]/control["val_ppl"]-1)
    key = "mean_including_all_keys"
    stats.update(active=wiki["activation"][key], static_active=control["activation"][key],
                 active_delta=wiki["activation"][key]/control["activation"][key]-1)
    for k in ("statement", "correction", "chat", "hypothetical"):
        selected = [r for r in rows if r["kind"] == k]
        if len(selected) != 12:
            raise ValueError("missing category")
        stats[k] = sum(r["writes"] > 0 for r in selected)
    for arm in ("immediate", "autonomous", "confirmed"):
        pairs = [(r[arm] if arm == "immediate" else r[arm]["replies"], r["expected"]) for r in corr]
        stats[arm] = [sum(a[j] == b[j] for a, b in pairs) for j in range(3)]
        stats[arm+"_all"] = sum(a[:3] == b[:3] for a, b in pairs)
        stats[arm+"_other_changed"] = sum(a[j] != r["before"][j] for (a, _), r in zip(pairs, corr)
                                          for j in range(3, len(a)))
    stats["rollbacks"] = sum(not r["autonomous"]["report"]["accepted"] for r in corr)
    stats["drift"] = sum(r["immediate"][:3] == r["expected"][:3] != r["autonomous"]["replies"][:3]
                         for r in corr)
    for k in ("explicit", "implicit"):
        row = edits["rounds"][-1][k]
        if row["edited_inference"]["total"] != 50:
            raise ValueError("missing edits")
        stats[k] = row["edited_inference"]["hits"]
        stats[k+"_control"] = row["control_retention"]
        stats[k+"_old"] = row["old_answer_rate"]
    return stats


def gates(rows):
    if sorted(r["seed"] for r in rows) != [42, 43, 44]:
        raise ValueError("expected three paired seeds")
    delta = sum(r["ppl"] for r in rows)/sum(r["static"] for r in rows)-1
    checks = dict(mean=delta <= 0, worst=max(r["degradation"] for r in rows) <= 0.01,
                  activation=max(abs(r["active_delta"]) for r in rows) <= 0.02,
                  immediate=sum(r["immediate_all"] for r in rows)/36 >= 0.85,
                  autonomous=sum(r["autonomous_all"] for r in rows)/36 >= 0.80)
    for k in ("explicit", "implicit"):
        checks[k] = sum(r[k] for r in rows)/150 >= 0.97
    return dict(passed=all(checks.values()), delta=delta, checks=checks, seeds=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--control-models", type=Path, help="Check the static model and tokenizer as well")
    parser.add_argument("--enforce", action="store_true")
    args = parser.parse_args()
    rows = []
    for seed in ("42", "43", "44"):
        data = args.results / seed
        control = read(args.control / seed / "wiki_static.json")
        if args.control_models:
            folder = args.control_models / seed / "control"
            if control.get("artifact"):
                from scripts.bench_paged import artifact_digest
                if control["artifact"] != artifact_digest(folder):
                    raise ValueError("mismatched static artifact")
            for key, file in (("checkpoint", "model.pt"), ("tokenizer", "tokenizer.json")):
                if hashlib.sha256((folder / file).read_bytes()).hexdigest() != control[key]:
                    raise ValueError("mismatched static checkpoint")
        rows.append(compare(read(data / "wiki_paged.json"), control,
                            read(data / "dialogue.json"), read(data / "A_stream.json"), args.models / seed / "joint"))
    result = gates(rows)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["checks"])
    if args.enforce and not result["passed"]:
        raise SystemExit(1)
