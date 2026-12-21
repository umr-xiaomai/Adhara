"""Locate mixed-precision dispatch differences on the same initial weights."""
import argparse
import json
import os
import random
from pathlib import Path

import torch

from adhara_core import AdharaSRG, ByteBPETokenizer, SRGConfig
from adhara_core.trainer import sample_packed_batch
from scripts.bench_three_arm import _parquet_rows, _stream


@torch.no_grad()
def probe(seed, stream, depth=8, batch=32, length=128):
    torch.manual_seed(seed)
    cfg = SRGConfig.from_preset("verify_0.1b", n_steps=depth, top_k_units=512//depth,
                                revisit_decay=1., revisit_damping=1024.)
    model = AdharaSRG(cfg).cuda().eval()
    x, _ = sample_packed_batch(stream, batch, length, random.Random(seed), "cuda")
    data = {}
    for dtype in (torch.float32, torch.bfloat16):
        for label, grouped, fast in (("reference", False, False), ("repeat", False, False),
                                     ("units", True, False), ("attention", False, True),
                                     ("both", True, True)):
            model.unit_pool.config = SRGConfig.from_dict(dict(cfg.to_dict(), fast_dispatch=grouped))
            model.sequence_ops.config = SRGConfig.from_dict(dict(cfg.to_dict(), fast_dispatch=fast))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                result = model(x[:1].long(), record_trace=True, update_stats=False)
            scores = result["logits"].float()
            units = result["trace"]["unit_tensor"]
            if label == "reference":
                old, seats = scores, units
            delta = (scores-old).abs()
            data[f"{dtype}_{label}"] = dict(max=float(delta.max()), mean=float(delta.mean()),
                differing_seats=(seats != units).sum((1, 2, 3)).tolist())
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--depth", type=int, choices=(8, 16), default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    tok = ByteBPETokenizer.load(args.tokenizer)
    stream = _stream(_parquet_rows(sorted(Path("work/wiki").glob("train*.parquet"))), tok, 3000)
    reports = {s: probe(s, stream, args.depth, args.batch_size, args.length) for s in (42, 43, 44)}
    args.output.write_text(json.dumps(reports, indent=2))
