"""Evaluate corrections from a single utterance and independently cold-load both publication paths."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from adhara_core import AdharaSRG, BOS_ID, EpisodicMetaSample, OfflineUpdater, train_episodic_correction_meta
from adhara_core.serve import ChatRequest, Feedback, SRGRuntime, create_app
from scripts.bench_paged import calibration, digest, fresh_workers
from scripts.transfer_eval import cold_batch
from scripts.bench_implicit import ImplicitLink
from scripts.multi_rel import clear_slots, families, pair_ids, revisions
from scripts.writer_eval import utterances


def episodes(tok, train):
    samples = []
    for i, f in enumerate(train):
        for v in (0, 1, 2, 5, 6):
            value = train[(i+3*(v+1)) % len(train)].value
            for category, text in utterances(f, value, v).items():
                positive = category in ("statement", "correction")
                q, a = pair_ids(tok, f.questions()["direct"], value if positive else f.value)
                samples.append(EpisodicMetaSample(
                    [BOS_ID, *tok.encode(text, allow_special=False)], q, a,
                    None, positive, category))
    return samples


def fit_writer(folder, seed, device, steps):
    model, tok = AdharaSRG.load_checkpoint(folder / "paged", device=device)
    train, _ = families(seed, 50)
    stats = train_episodic_correction_meta(
        model, episodes(tok, train), steps=steps, batch_size=48, lr=0.002, writer_only=True,
        gate_weight=1.5, seed=seed, device_arg=device)
    model.eval()
    clear_slots(model)
    model.save_checkpoint(folder / "joint", tok)
    print("writer", seed, stats["initial_loss"], stats["final_loss"], flush=True)
    return stats


def stimuli(held, stream):
    for j, (i, value) in enumerate(stream[:12]):
        f = held[i]
        for kind, text in utterances(f, value, 3 + j % 2).items():
            yield i, value, kind, text


def questions(f, held):
    base = f.questions()
    alt = ImplicitLink(**vars(f)).questions()
    return [base["direct"], base["inference"], alt["inference"]] + [
        p for g in held if f.person == g.person and f.relation != g.relation
        for p in (g.questions()["inference"], ImplicitLink(**vars(g)).questions()["inference"])
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    if args.fit:
        stats = fit_writer(args.folder, args.seed, args.device, args.steps)
        stats.update(seed=args.seed, checkpoint=digest(args.folder / "joint"))
        args.output.write_text(json.dumps(stats, allow_nan=False))
    else:
        evaluate(args.folder, args.output, args.seed, args.device)


def evaluate(folder, output, seed, device):
    from fastapi.testclient import TestClient

    train, held = families(seed, 50)
    _, stream = revisions(held, seed, 50)
    path = folder / "joint"
    checkpoint = digest(path)
    model, tok = AdharaSRG.load_checkpoint(path, device=device)
    blocks = calibration(model.eval(), tok, train, held)
    updater = OfflineUpdater(span_precision=blocks)
    prompts = list(dict.fromkeys(q for f in held for q in questions(f, held)))
    with fresh_workers() as workers:
        def read(location, qs):
            return workers.apply_async(cold_batch, (location, qs)).get(300)

        reference = read(path, prompts)
        data = dict(seed=seed, checkpoint=checkpoint, baseline=reference, rows=[])
        for i, value, kind, text in stimuli(held, stream):
            f = held[i]
            qs = questions(f, held)
            old = [reference["replies"][q] for q in qs]
            correct = [value] * 3 + [g.value for g in held if g.person == f.person and g != f for _ in range(2)]
            row = dict(index=i, kind=kind, message=text, questions=qs, expected=correct,
                       original=f.value, before=old)
            # Independent trials. The service sees only raw input, with L2 disabled.
            # Re-create both publication arms from the same starting weights.
            for arm in (("autonomous", "confirmed") if kind == "correction" else ("live",)):
                current, _ = AdharaSRG.load_checkpoint(path, device=device)
                target = folder / "publications" / arm / str(i)
                probes = tuple(Feedback(question=q, answer=a) for g in train[:3]
                               for q, a in g.premises()) if arm == "confirmed" else ()
                rt = SRGRuntime(current, tok, checkpoint_dir=target, retention=probes, updater=updater)
                if not rt.online_write_enabled or rt.force_online_write or rt.session_capacity:
                    raise RuntimeError("unexpected online configuration")
                chat = rt.chat(ChatRequest(message=text, max_new_tokens=4))
                if arm != "confirmed":
                    row.update(writes=chat["wrote_slots"], confidence=chat["max_beta"])
                    # Fresh read-only calls. Do not concatenate the previous prompt,
                    # use an external memory or carry a recurrent state between calls.
                    row["immediate"] = [rt.reply(ChatRequest(
                        message=q, allow_write=False, max_new_tokens=8))["reply"] for q in qs]
                if arm == "live":
                    continue
                if arm == "confirmed":
                    with TestClient(create_app(rt)) as client:
                        feedback = client.post("/v1/feedback", json={"question": qs[0], "answer": value})
                        feedback.raise_for_status()
                        result = client.post("/v1/update/run").json()
                else:
                    result = rt.offline.run(autonomous=True)
                cold = read(target if result["accepted"] else path, qs)
                row[arm] = dict(report=result, pid=cold["pid"],
                                replies=[cold["replies"][q] for q in qs])
            data["rows"].append(row)
            if kind == "correction":
                print(seed, i, row["writes"], row["immediate"][:3], row["autonomous"]["report"]["reason"],
                      row["confirmed"]["report"]["reason"], flush=True)
        output.write_text(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
