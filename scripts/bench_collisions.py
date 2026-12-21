"""A paired, finite-capacity stress test on deployed multi-token weights."""
import argparse
import copy
import json
import random
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from adhara_core import OfflineUpdater
from scripts.bench_implicit import ImplicitLink
from scripts.bench_paged import calibration, digest, fresh_workers
from scripts.multi_rel import clear_slots, families, measure, pair_ids, revisions
from scripts.transfer_eval import clean_load, cold_batch


@torch.no_grad()
def compress(model, seats):
    """Cap locked span capacity independently of the ordinary residual units.

    Merge nearest directions without seeing text, labels or dataset membership.
    The keys and values of each merged pair share a single rank coordinate.
    """
    pool = model.unit_pool
    if len(pool.pages) != 1:
        raise ValueError("the stress test expects one unfrozen page")
    page = pool.pages[0]
    keys, values = (t.flatten(0, 1) for t in (page.span.keys, page.span.values))
    valid = keys.ne(0).any(-1) & ~page.writable_mask.repeat_interleave(pool.unit_rank)
    x, y = keys[valid], values[valid]
    limit = seats * pool.unit_rank
    if not 0 < limit < len(x) or page.writable_mask[:seats].any():
        raise ValueError("choose a smaller positive number of locked units")
    mass = torch.ones_like(x[:, :1])
    score = F.normalize(x, dim=-1) @ F.normalize(x, dim=-1).T
    score.fill_diagonal_(-torch.inf)
    for _ in range(len(x)-limit):
        i, j = divmod(int(score.argmax()), len(x))
        coeff = mass[j] / (mass[i] + mass[j])
        x[i].lerp_(x[j], coeff)
        y[i].lerp_(y[j], coeff)
        mass[i] += mass[j]
        mass[j] = 0
        score[i] = F.cosine_similarity(x[i], x, dim=-1).masked_fill(mass[:, 0] == 0, -torch.inf)
        score[:, i] = score[i].clone()
        score[i, i] = score[j, :] = score[:, j] = -torch.inf
    occupied = mass[:, 0] > 0
    keys.zero_()[:limit].copy_(F.normalize(x[occupied], dim=-1))
    values.zero_()[:limit].copy_(y[occupied])
    return dict(initial=len(x), effective=limit, units=seats, merged=int((mass > 1).sum()))


def schedule(held, seed):
    rng = random.Random(seed + 809)
    _, stream = revisions(held, seed, 50)
    for idx, _ in stream:
        values = [f.value for f in held if f.relation == held[idx].relation and f != held[idx]]
        rng.shuffle(values)
        yield idx, values[:4]


def evaluate(path, seed, seats, device, rounds=200):
    model, tok = clean_load(path, device)
    train, held = families(seed, 50)
    implicit = [ImplicitLink(**vars(f)) for f in held]
    questions = list(dict.fromkeys(q for f in held + implicit for q in f.questions().values()))
    tasks = list(schedule(held, seed))
    plan = [(i, values[n]) for n in range(4) for i, values in tasks][:rounds]
    data = dict(seed=seed, checkpoint=digest(path), capacity=compress(model, seats),
                calibration=dict(train=len(train)*2, held=0), edits=plan)
    blocks = calibration(model, tok, train, held)
    with tempfile.TemporaryDirectory() as tmp, fresh_workers() as workers:
        def cold(current):
            current.save_checkpoint(tmp, tok)
            return workers.apply_async(cold_batch, (tmp, questions)).get(300)
        baseline = cold(model)
        before = baseline["replies"]
        data["baseline"] = baseline
        data["initial"] = measure(held, {}, before, before)
        for label, precision in (("local", blocks), ("identity", None)):
            candidate = copy.deepcopy(model)
            updater = OfflineUpdater(span_precision=precision)
            results = dict(attempts=[], checkpoints=[])
            versions = {}
            for n, (idx, value) in enumerate(plan, 1):
                q = held[idx].questions()["direct"]
                versions.setdefault(idx, [held[idx].value]).append(value)
                report = updater.update(candidate, [pair_ids(tok, q, value)])
                clear_slots(candidate)
                results["attempts"].append(asdict(report))
                if n in (1, 50, 100, 150, rounds):
                    raw = cold(candidate)
                    now = raw["replies"]
                    row = dict(round=n, pid=raw["pid"], replies=now,
                               explicit=measure(held, versions, before, now),
                               implicit=measure(implicit, versions, before, now))
                    results["checkpoints"].append(row)
                    print(seed, label, n, row["explicit"]["edited_inference"],
                          row["explicit"]["control_retention"], flush=True)
            data[label] = results
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--seats", type=int, default=36)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.checkpoint, args.seed, args.seats, args.device),
                                      allow_nan=False))
