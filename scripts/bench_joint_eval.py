"""One cold evaluation of a joint arm on the complete held-out split."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from scripts.bench_paged import artifact_digest, digest
from scripts.bench_three_arm import _evaluate, _measure, _parquet_rows, _stream
from scripts.transfer_eval import clean_load


def evaluate(args):
    model, tok = clean_load(args.checkpoint, args.device)
    if args.arm == "paged" and (not model.online_write_trained or not model.config.span_top_k):
        raise ValueError("use the final writer checkpoint")
    if args.arm != "paged" and model.contextual is not None:
        raise ValueError("expected baseline")
    val = _stream(_parquet_rows([args.val_parquet]), tok, 0)
    result = _evaluate(model, val, args.device, args, update_stats=False)
    sample = val[:args.batch_size * args.seq_len].view(-1, args.seq_len).long()
    result.update(seed=args.seed, arm=args.arm, checkpoint=digest(args.checkpoint), pid=os.getpid(),
                  artifact=artifact_digest(args.checkpoint),
                  tokenizer=hashlib.sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest(),
                  windows=hashlib.sha256(val.numpy().tobytes()).hexdigest(), seq_len=args.seq_len,
                  torch=torch.__version__, device=str(model.tok_emb.weight.device),
                  parameters=model.parameter_report(), activation=_measure(model, sample))
    print(result, flush=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=("paged", "static", "backbone"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--val-parquet", type=Path, default=Path("work/wiki/validation-00000-of-00001.parquet"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.set_defaults(val_batches=0)
    evaluate(parser.parse_args())
