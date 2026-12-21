"""Cold multi-relation transfer on the same weights used for language modeling."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from dataclasses import asdict
from pathlib import Path

from adhara_core import AdharaSRG, OfflineUpdater
from scripts.bench_implicit import ImplicitLink
from scripts.multi_rel import clear_slots, families, pair_ids, revisions, measure
from scripts.transfer_eval import cold_batch


def fresh_workers():
    # The server preloads only the CPU reader, never training state. No child
    # handles two checkpoints. This also avoids forking an initialized CUDA VM.
    if "forkserver" in mp.get_all_start_methods():
        mp.set_forkserver_preload(["torch", "scripts.transfer_eval"])
        ctx = mp.get_context("forkserver")
    else:
        ctx = mp.get_context("spawn")
    return ctx.Pool(processes=1, maxtasksperchild=1)


def digest(folder):
    return hashlib.sha256((folder / "model.pt").read_bytes()).hexdigest()


def artifact_digest(folder):
    """Bind the effective configuration and vocabulary to the stored tensors."""
    h = hashlib.sha256()
    for name in ("config.json", "tokenizer.json", "model.pt"):
        h.update(hashlib.sha256((folder / name).read_bytes()).digest())
    return h.hexdigest()


def calibration(model, tok, train, held):
    queries = [q for f in train for q, _ in f.premises()]
    prompts = [tok.encode_chat_turn(q) for q in queries]
    excluded = {tuple(tok.encode_chat_turn(q)) for f in held for q, _ in f.premises()}
    if not excluded.isdisjoint(map(tuple, prompts)):
        raise ValueError("calibration overlaps the held-out split")
    return OfflineUpdater.estimate_span_precision(model, prompts)


def geometry(raw, held):
    pos = {p: j for j, p in enumerate(raw["address_order"])}
    cos = raw["address_similarity"]
    rows = []
    for f in held:
        q = f.questions()
        trace = raw["routes"][q["inference"]]
        rows.append(dict(relation=f.relation, matched=cos[pos[q["direct"]]][pos[q["inference"]]],
                         middle=trace["spans"][0] == f.attribute, depth=trace["depth"][-1]))
    return rows


def summary(raw, held, alt, versions, before, first):
    result = {"pid": raw["pid"], "answers": raw["replies"]}
    for kind, group in (("explicit", held), ("implicit", alt)):
        result[kind] = measure(group, versions, before, raw["replies"], first)
        if raw.get("routes"):
            result[kind]["geometry"] = geometry(raw, group)
            for name in ("ablate_feedback", "ablate_transitions"):
                result[kind][name] = measure(group, versions, before, raw[name], first)
    return result


def diagnose(folder, output, seed):
    """Cold geometry before path refinement. No writer or update required."""
    _, held = families(seed, 50)
    alt = [ImplicitLink(**vars(f)) for f in held]
    questions = list(dict.fromkeys(q for f in held + alt for q in f.questions().values()))
    with fresh_workers() as workers:
        raw = workers.apply_async(cold_batch, (folder, questions, True)).get(300)
    result = summary(raw, held, alt, {}, raw["replies"], None)
    result.update(seed=seed, checkpoint=digest(folder))
    output.write_text(json.dumps(result, allow_nan=False))
    for k in ("explicit", "implicit"):
        print(seed, k, result[k]["inference"]["hits"], min(g["matched"] for g in result[k]["geometry"]))


def evaluate(folder, results, seed, device, budget=50, tracks="AB", *, identity=False, calibrate=False):
    train, held = families(seed, budget)
    alt = [ImplicitLink(**vars(f)) for f in held]
    questions = list(dict.fromkeys(q for f in held + alt for q in f.questions().values()))
    repeat, stream = revisions(held, seed, budget)
    start = time.monotonic()
    results.mkdir(parents=True, exist_ok=True)
    with fresh_workers() as workers:
        def cold(path, trace):
            return workers.apply_async(cold_batch, (path, questions, trace)).get(300)

        base = folder / "joint"
        model, tok = AdharaSRG.load_checkpoint(base, device=device)
        if not model.config.span_top_k or not model.online_write_trained:
            raise ValueError("expected a joint paged checkpoint")
        blocks = calibration(model.eval(), tok, train, held) if calibrate else None
        updater = OfflineUpdater(span_precision=blocks)
        raw = cold(base, True)
        before = raw["replies"]
        data = dict(seed=seed, protocol="paged_v4", checkpoint=digest(base), artifact=artifact_digest(base),
                    calibration=dict(training_queries=0 if blocks is None else 2*len(train), held_out=0,
                                     shape=[] if blocks is None else list(blocks.shape)),
                    before=summary(raw, held, alt, {}, before, None))
        (results / "before.json").write_text(json.dumps(data, allow_nan=False))
        for track in tracks:
            trials = [("stream", stream)] if identity else [("repeat", repeat), ("stream", stream)]
            for label, sequence in trials:
                model, tok = AdharaSRG.load_checkpoint(base, device=device)
                model.eval()
                bank = dict(p for f in held for p in f.premises()) if track == "B" else {}
                versions, history, first = {}, [], None
                attempts = []
                for n, (idx, value) in enumerate(sequence, 1):
                    q = held[idx].questions()["direct"]
                    guard = [pair_ids(tok, p, a) for p, a in bank.items() if p != q] or None
                    update = updater.update(model, [pair_ids(tok, q, value)], retention_val_pairs=guard)
                    if update.accepted and bank:
                        bank[q] = value
                    versions.setdefault(idx, [held[idx].value]).append(value)
                    clear_slots(model)
                    attempts.append(asdict(update))
                    if identity and n not in (1, budget):
                        continue
                    path = folder / ("identity" if identity else "current")
                    model.save_checkpoint(path, tok)
                    raw = cold(path, n == budget and label == "stream")
                    if first is None:
                        first = raw["replies"]
                    row = summary(raw, held, alt, versions, before, None if label == "repeat" else first)
                    row.update(index=idx, question=q, value=value, validation=len(guard or []),
                               round=n, update=asdict(update))
                    history.append(row)
                    if n in (1, 3, 5, 25, budget):
                        print(seed, track, label, n, [row[k]["edited_inference"]["hits"]
                              for k in ("explicit", "implicit")], round(time.monotonic()-start, 1), flush=True)
                payload = dict(seed=seed, track=track, stream=label, checkpoint=data["checkpoint"], artifact=data["artifact"],
                               rounds=history, precision="local" if calibrate else "identity", duration=time.monotonic()-start)
                if identity:
                    payload.update(attempts=attempts, precision="identity", cold_rounds=[1, budget])
                (results / f"{track}_{label}.json").write_text(json.dumps(payload, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--edits", type=int, default=50)
    parser.add_argument("--tracks", choices=("A", "B", "AB"), default="AB")
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--calibrate", action="store_true", help="Reproduce the local inverse-moment comparison")
    choices.add_argument("--identity", action="store_true", help="Ablate calibration, cold score at 1 and N")
    parser.add_argument("--diagnose", action="store_true", help="Cold-read one model directory without updating")
    args = parser.parse_args()
    if args.diagnose:
        diagnose(args.folder, args.results, args.seed)
    else:
        evaluate(args.folder, args.results, args.seed, args.device, args.edits, args.tracks, identity=args.identity,
                 calibrate=args.calibrate)
