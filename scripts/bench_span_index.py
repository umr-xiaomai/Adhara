"""Measure exact unit recall and the cost of scanning a compact index."""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from adhara_core import SRGConfig
from adhara_core.unit_pool import PagedUnitPool


@torch.no_grad()
def benchmark(n, seed, device, queries=96, repeats=20):
    torch.manual_seed(seed)
    cfg = SRGConfig.from_preset("tiny", init_pages=1, max_pages=2, page_size=n,
                                unit_rank=16, writable_slots=1, top_k_writable=0, span_search_bands=1,
                                contextual_routing=True, span_top_k=4, role_rank=16)
    pool = PagedUnitPool(cfg).to(device).eval()
    pool.pages[0].writable_mask.zero_()
    pool.pages[0].span.keys[-1].normal_()
    keys = F.normalize(torch.cat([page.span.keys for page in pool.pages]).flatten(0, 1), dim=-1)
    assert len(keys) == n * cfg.unit_rank

    def oracle(x):
        score = (x @ keys.T).view(len(x), n, cfg.unit_rank)
        score = score + 0.18 * pool.pages[0].writable_mask[:, None]
        ids = score.amax(-1).topk(cfg.span_top_k, 1).indices
        return ids, pool._span_weights(score.gather(1, ids[..., None].expand(-1, -1, cfg.unit_rank)), x)

    def sync():
        if keys.is_cuda:
            torch.cuda.synchronize()

    def timed(fn, x):
        result = fn(x)[0]
        sync()
        start = time.perf_counter()
        for _ in range(repeats):
            fn(x)
        sync()
        return result, (time.perf_counter() - start) * 1000 / repeats
    sync()
    start = time.perf_counter()
    idx = pool._span_order(False)
    sync()
    report = dict(units=n, dim=keys.shape[-1], rank=cfg.unit_rank, seed=seed, device=str(device),
                  build_ms=(time.perf_counter()-start)*1000, index_bytes=sum(x.nbytes for x in idx),
                  scanned=len(keys), floating_probes=pool.span_probe_count, repeats=repeats)
    noise = F.normalize(torch.randn(queries, cfg.span_dim, device=device), dim=-1)
    nearby = F.normalize(keys[torch.randperm(len(keys), device=device)[:queries]] + 0.25 * noise, dim=-1)
    for kind, x in (("novel", noise), ("nearby", nearby)):
        gold, exact_ms = timed(oracle, x)
        got, index_ms = timed(pool.span_features, x)
        report[kind] = dict(top1=int((got[:, 0] == gold[:, 0]).sum()), queries=queries,
                            topk=int((gold[..., None] == got[:, None]).any(-1).sum()), seats=gold.numel(),
                            exact_ms=exact_ms, index_ms=index_ms, exact=gold.tolist(), selected=got.tolist())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    reports = []
    for size in (1024, 10240):
        for seed in (42, 43, 44):
            row = benchmark(size, seed, args.device)
            reports.append(row)
            print(size, seed, row["novel"]["topk"], row["novel"]["index_ms"], flush=True)
            args.output.write_text(json.dumps(reports, allow_nan=False))
