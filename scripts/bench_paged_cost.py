"""Measure dispatch, segmented pooling and persistent session tensors on CUDA."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch

from adhara_core import SRGConfig
from adhara_core.contextual import prefix_pool, unit
from adhara_core.unit_pool import PagedUnitPool
from scripts.bench_paged import digest
from scripts.transfer_eval import clean_load


def cost(cfg):
    d, r, w = cfg.d_model, cfg.unit_rank, cfg.span_width
    n = cfg.page_size * cfg.init_pages
    probes = min(n * r, 128 * cfg.span_search_bands + cfg.span_top_k * r)
    return dict(units=n, rank=r, k=cfg.span_top_k, bands=cfg.span_search_bands,
                pages=cfg.init_pages, page_size=cfg.page_size,
                total=n*r*(cfg.span_dim + w*d), key_budget=probes*cfg.span_dim,
                value_budget=cfg.span_top_k*r*w*d, precision_bytes=n*r*r*4)


@torch.no_grad()
def dispatch(bands):
    options = dict(contextual_routing=True, tie_embeddings=True, span_width=5, role_rank=16, span_top_k=4,
                   span_search_bands=bands)
    cfg = SRGConfig.from_preset("scale_10b", init_pages=4, page_size=256, writable_slots=16,
                                unit_rank=16, **options)
    pool = PagedUnitPool(cfg).cuda().eval()
    q = unit(torch.randn(1, 32, cfg.span_dim, device="cuda"))
    trace, counts = [], []
    original = pool._span_keys

    def observe(ids):
        out = original(ids)
        counts.append(out.numel() // q.size(1))
        return out

    with patch.object(pool, "_span_keys", side_effect=observe):
        y = pool.read_spans(q, trace=trace)
    assert torch.isfinite(y).all()
    ids = trace[0].sort(-1).values
    distinct = 1 + (ids[:, :, 1:] != ids[:, :, :-1]).sum(-1)
    values = distinct * cfg.unit_rank * cfg.span_width * cfg.d_model
    # The index is approximate. Compare with an exhaustive oracle *outside*
    # the measured path. Test novel directions and perturbed stored directions.
    keys = torch.cat([page.span.keys for page in pool.pages])
    valid = keys.ne(0).any(-1)
    def recall(address):
        chosen, _ = pool.span_features(address)
        cos = (address @ unit(keys.flatten(0, 1)).T).view(len(address), *valid.shape)
        exact = cos.masked_fill(~valid, -torch.inf).amax(-1).topk(cfg.span_top_k, 1).indices
        overlap = (chosen[:, :, None] == exact[:, None, :]).any(1)
        return dict(top1=int(overlap[:, 0].sum()), top4=int(overlap.sum()), queries=len(address))
    near = unit(keys[:32, 0] + unit(torch.randn_like(keys[:32, 0])) * 0.25)
    recalls = dict(novel=recall(q[0]), nearby=recall(near))
    blocks = torch.eye(cfg.unit_rank, device="cuda").repeat(pool.total_slots, 1, 1)
    index_bytes = sum(t.nbytes for t in pool._span_index[False][1])
    live = dict(cost(cfg), recall=recalls, active_keys=sum(counts), probe_calls=counts,
                values_min=int(values.min()), values_max=int(values.max()),
                active_per_read=float(values.float().mean()) + sum(counts),
                parameters=sum(p.numel() for page in pool.pages for p in page.span.parameters()),
                resident_precision_bytes=blocks.nbytes, index_bytes=index_bytes, tokens=q.size(1))
    assert live["total"] == live["parameters"]
    assert live["active_keys"] == live["key_budget"] and live["values_max"] == live["value_budget"]
    assert live["resident_precision_bytes"] == live["precision_bytes"]
    dense_width = cfg.d_model * cfg.role_rank
    return dict(dense=dict(total=dense_width*cfg.d_model*cfg.span_width,
                           precision_bytes=dense_width**2*4),
                measured=live, projection=cost(SRGConfig.from_preset("scale_10b", **options)))


def scan_cost(length):
    s = torch.randn(2, length, 1, device="cuda", requires_grad=True)
    x = torch.randn(2, length, 128, device="cuda", requires_grad=True)
    docs = (torch.rand(2, length, device="cuda") < 0.006).long().cumsum(1)
    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y, cache = prefix_pool(s, x, docs)
    forward = torch.cuda.max_memory_allocated() - start
    y.sum().backward()
    training = torch.cuda.max_memory_allocated() - start
    with torch.no_grad():
        allowed = (docs[:, :, None] == docs[:, None, :]).tril()
        logits = s.transpose(1, 2).masked_fill(~allowed, -torch.inf)
        ref = unit(logits.softmax(-1) @ x)
        error = float((ref - y).abs().max())
    assert error < 1e-5
    return dict(length=length, max_error=error, forward_peak=forward,
                training_peak=training, cache_bytes=sum(t.nbytes for t in cache))


@torch.no_grad()
def session_cost(path):
    model, tok = clean_load(path, "cuda")
    prior = {k: v.clone() for k, v in model.state_dict().items()}
    ids = tok.encode_chat_turn("Hello")
    state, samples = {}, []
    for step in range(1, 1001):
        model.generate(ids, max_new_tokens=1, session_state=state, stop_tokens=())
        if step in (10, 100, 1000):
            matrices = [x for group in state["matrices"] for x in group if x is not None]
            samples.append(dict(turns=step, bytes=sum(t.nbytes for t in matrices),
                                shapes=[list(t.shape) for t in matrices]))
    assert len({x["bytes"] for x in samples}) == 1
    assert all(torch.equal(prior[k], v) for k, v in model.state_dict().items())
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--bands", type=int, default=16)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    result = dict(seed=args.seed, device=torch.cuda.get_device_name(), torch=torch.__version__,
                  pid=os.getpid(), checkpoint=digest(args.checkpoint), dispatch=dispatch(args.bands))
    scan_cost(32)
    result["pooling"] = [scan_cost(n) for n in (512, 1024, 2048, 4096)]
    print(result, flush=True)
    result["session"] = session_cost(args.checkpoint)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
