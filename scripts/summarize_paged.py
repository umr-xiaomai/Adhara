"""Check provenance and flatten the paired paged benchmark, retaining all trials."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load(path):
    data = json.loads(path.read_bytes())
    json.dumps(data, allow_nan=False)
    return data


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fraction(metric):
    return f"{metric['hits']}/{metric['total']}"


def dialogue_rows(path, phase, seed, expected):
    report = load(path / "dialogue.json")
    assert report["checkpoint"] == expected and report["seed"] == seed
    pids = [report["baseline"]["pid"]]
    result = []
    for kind in ("statement", "correction", "hypothetical", "chat"):
        rows = [r for r in report["rows"] if r["kind"] == kind]
        assert len(rows) == 12 and len({r["index"] for r in rows}) == 12
        for arm in (("live", "autonomous", "confirmed") if kind == "correction" else ("live",)):
            answers = [r["immediate"] if arm == "live" else r[arm]["replies"] for r in rows]
            before = [r["before"] for r in rows]
            targets = [r["expected"] if kind in ("correction", "statement")
                       else [r["original"]]*3 + r["expected"][3:] for r in rows]
            assert all(len(a) == len(t) == len(b) == 7 for a, t, b in zip(answers, targets, before))
            if arm != "live":
                pids.extend(r[arm]["pid"] for r in rows)
            triples = list(zip(answers, targets, before))
            correct = [sum(a[i] == t[i] for a, t, _ in triples) for i in range(3)]
            other = [(a[i], t[i], b[i]) for a, t, b in triples for i in range(3, 7)]
            result.append(dict(
                phase=phase, seed=seed, kind=kind, arm=arm, n=len(rows),
                writes=sum(bool(r["writes"]) for r in rows),
                accepted=sum(r[arm]["report"]["accepted"] for r in rows) if arm != "live" else None,
                direct=correct[0], explicit=correct[1], implicit=correct[2],
                all_three=sum(a[:3] == t[:3] for a, t, _ in triples),
                old_first_three=sum(a[:3] == b[:3] for a, _, b in triples),
                changed_first_three=sum(a[i] != b[i] for a, _, b in triples for i in range(3)),
                other_changed=sum(a != b for a, _, b in other),
                other_lost=sum(a != t == b for a, t, b in other),
                other_previously_correct=sum(b == t for _, t, b in other),
                other_correct=sum(a == t for a, t, _ in other), other_total=len(other),
                checkpoint=expected))
    assert len(pids) == len(set(pids)) == 25
    return result, pids


def transfer_row(phase, seed, track, series, row, checkpoint):
    basic = dict(phase=phase, seed=seed, track=track, series=series, step=row.get("round", 0),
                 pid=row["pid"], checkpoint=checkpoint, probes=row.get("validation"))
    if "update" in row:
        for name in ("accepted", "reason", "worst_probe_delta", "retention_delta",
                     "span_delta_norm", "num_pages_after"):
            basic[name] = row["update"][name]
    for name in ("explicit", "implicit"):
        metrics = row[name]
        for k, v in metrics.items():
            if isinstance(v, dict) and "hits" in v:
                basic[f"{name}_{k}"] = fraction(v)
        if "geometry" in metrics:
            g = metrics["geometry"]
            basic[name + "_min_cos"] = min(t["matched"] for t in g)
            basic[name + "_mean_cos"] = sum(t["matched"] for t in g)/len(g)
            basic[name + "_middle"] = sum(t["middle"] for t in g)
            for ablation in ("ablate_feedback", "ablate_transitions"):
                for metric in ("edited_inference", "inference", "direct"):
                    basic[f"{name}_{ablation}_{metric}"] = fraction(metrics[ablation][metric])
    return basic


def transfer_rows(path, phase, seed, checkpoint):
    report = load(path / "before.json")
    assert report["checkpoint"] == checkpoint and report["seed"] == seed
    assert report["calibration"] == dict(training_queries=288, held_out=0, shape=[64, 8, 8])
    rows = [transfer_row(phase, seed, "-", "before", report["before"], checkpoint)]
    for track in ("A", "B"):
        for series, count in (("repeat", 3), ("stream", 50)):
            data = load(path / f"{track}_{series}.json")
            assert data["checkpoint"] == checkpoint and data["seed"] == seed
            assert data["track"] == track and data["stream"] == series
            trials = data["rounds"]
            assert len(trials) == count
            assert len({r["index"] for r in trials}) == (count if series == "stream" else 1)
            assert len({r["value"] for r in trials}) == count
            for n, row in enumerate(trials, 1):
                assert row["round"] == n and row["validation"] == (143 if track == "B" else 0)
                assert row["explicit"]["edited_direct"]["total"] == (n if series == "stream" else 1)
                rows.append(transfer_row(phase, seed, track, series, row, checkpoint))
    assert len({r["pid"] for r in rows}) == 107
    return rows


def wiki_row(path, phase, seed, checkpoint):
    arms = ("static", "paged", "backbone") if phase == "final" else ("static", "paged")
    reports = {arm: load(path / f"wiki_{arm}.json") for arm in arms}
    assert len({(r["windows"], r["val_tokens"], r["seq_len"], r["tokenizer"]) for r in reports.values()}) == 1
    assert reports["paged"]["checkpoint"] == checkpoint
    assert all(r["seed"] == seed and r["arm"] == arm for arm, r in reports.items())
    parent = path.parent if phase == "final" else path
    ablation = load(parent / f"ablation_{phase}.json")
    assert ablation["checkpoint"] == checkpoint
    assert abs(ablation["full"] / reports["paged"]["val_ppl"] - 1) < 1e-5
    out = dict(seed=seed, phase=phase, tokens=reports["paged"]["val_tokens"],
               windows=reports["paged"]["windows"], checkpoint=checkpoint)
    for arm, r in reports.items():
        out[arm] = r["val_ppl"]
        out[arm + "_active"] = r["activation"]["mean_including_all_keys"]
        out[arm + "_peak"] = r["activation"]["peak_including_all_keys"]
    out["delta_pct"] = 100 * (out["paged"] / out["static"] - 1)
    out["active_delta_pct"] = 100 * (out["paged_active"] / out["static_active"] - 1)
    for key in ("backbone_logits", "transitions_off", "mean_gate"):
        out[key] = ablation[key]
    return out


def summarize(root, seeds):
    rounds, dialogue, wiki, growth, counts, identity = [], [], [], [], [], []
    for seed in seeds:
        for phase in ("phase2", "final"):
            path = root / str(seed)
            if phase == "final":
                path = path / "final"
            checkpoint = load(path / "writer.json")["checkpoint"]
            chat, pids = dialogue_rows(path, phase, seed, checkpoint)
            tests = transfer_rows(path, phase, seed, checkpoint)
            assert not set(pids).intersection(r["pid"] for r in tests)
            dialogue.extend(chat)
            rounds.extend(tests)
            counts.append(dict(seed=seed, phase=phase, checkpoint=checkpoint,
                               transfer_processes=len(tests), dialogue_processes=len(pids)))
            if seed in (42, 43, 44):
                wiki.append(wiki_row(path, phase, seed, checkpoint))
            if phase == "final":
                raw = load(path / "identity" / "A_stream.json")
                assert raw["checkpoint"] == checkpoint and raw["precision"] == "identity"
                assert len(raw["attempts"]) == 50
                assert load(path / "identity" / "before.json")["calibration"]["training_queries"] == 0
                assert raw["rounds"][-1]["round"] == 50
                identity.append(transfer_row(phase, seed, "A", "identity", raw["rounds"][-1], checkpoint))
                for filename, bands in (("growth", 4), ("growth_wide", 16)):
                    experiment = load(path / (filename + ".json"))
                    assert experiment["checkpoint"] == checkpoint
                    assert len({experiment[k]["pid"] for k in ("before", "expanded", "frozen")}) == 3
                    for stage in ("before", "expanded", "frozen"):
                        row = experiment[stage]
                        growth.append(dict(seed=seed, stage=stage, bands=bands, pages=row["pages"],
                                           probes=row["probes"], pid=row["pid"],
                                           direct=fraction(row["explicit"]["direct"]),
                                           explicit=fraction(row["explicit"]["inference"]),
                                           implicit=fraction(row["implicit"]["inference"])))
    milestones = [r for r in rounds if r["series"] != "stream" or r["step"] in (1, 5, 25, 50)]
    for name, rows in (("rounds", rounds), ("milestones", milestones), ("dialogue", dialogue),
                       ("wiki", wiki), ("growth", growth), ("identity", identity)):
        write_csv(root / (name + ".csv"), rows)
    data = dict(runs=counts, wiki=wiki, dialogue=dialogue, growth=growth, identity=identity, milestones=milestones)
    (root / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    print(f"{len(counts)} runs, {len(rounds)} cold transfer readings, {len(dialogue)} dialogue groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 48)))
    args = parser.parse_args()
    summarize(args.root, args.seeds)
