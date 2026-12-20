"""Check the effect of an actual page split on the same cold prompts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.bench_implicit import ImplicitLink
from scripts.bench_paged import digest, fresh_workers
from scripts.multi_rel import families, measure
from scripts.transfer_eval import clean_load, cold_batch


def evaluate(folder, seed, bands):
    base = folder / "joint"
    model, tok = clean_load(base)
    model.config.span_search_bands = bands
    pool = model.unit_pool
    _, held = families(seed, 50)
    implicit = [ImplicitLink(**vars(f)) for f in held]
    questions = list(dict.fromkeys(q for f in held + implicit for q in f.questions().values()))
    report = dict(seed=seed, bands=bands, checkpoint=digest(base))
    with fresh_workers() as workers:
        def score(path, before=None):
            raw = workers.apply_async(cold_batch, (path, questions)).get(300)
            answers = raw["replies"]
            result = dict(pid=raw["pid"], pages=pool.num_pages, active=pool.active_unit_count(),
                          probes=pool.span_probe_count, answers=answers, digest=digest(path))
            for name, group in (("explicit", held), ("implicit", implicit)):
                result[name] = measure(group, {}, before or answers, answers)
            return result

        report["before"] = score(base)
        report["growth"] = pool.grow_page(n_split=pool.page_size // 2)
        nxt = folder / "expanded"
        model.save_checkpoint(nxt, tok)
        report["expanded"] = score(nxt, report["before"]["answers"])
        report["freeze"] = pool.pages[-1].freeze_page_int8()
        model.save_checkpoint(nxt, tok)
        report["frozen"] = score(nxt, report["before"]["answers"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--bands", type=int, default=16)
    args = parser.parse_args()
    report = evaluate(args.folder, args.seed, args.bands)
    args.output.write_text(json.dumps(report, allow_nan=False))
    for stage in ("before", "expanded", "frozen"):
        print(args.seed, stage, report[stage]["explicit"]["inference"], report[stage]["implicit"]["inference"])
