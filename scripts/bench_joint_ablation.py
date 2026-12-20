"""Quantify readout interference separately from state transitions and the backbone."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from adhara_core import BOS_ID
from adhara_core.contextual import unit
from scripts.bench_paged import digest
from scripts.bench_three_arm import _parquet_rows, _stream
from scripts.transfer_eval import clean_load


@torch.no_grad()
def evaluate(path, val, seed):
    model, tok = clean_load(path, "cuda")
    data = _stream(_parquet_rows([val]), tok, 0)
    n, scores = 0, dict(full=0., backbone_logits=0., transitions_off=0., mean_gate=0.)
    for start in range(0, len(data) - 1, 4096):
        block = data[start:start+4097].cuda().long()
        pad = (1 - len(block)) % 128
        x = F.pad(block[:-1], (0, pad)).view(-1, 128)
        y = F.pad(block[1:], (0, pad), value=-100).view_as(x)
        y.masked_fill_(y == BOS_ID, -100)
        count = int((y != -100).sum())
        n += count
        out = model(x, targets=y, return_hidden=True, update_stats=False)
        scores["full"] += count * float(out["ce_loss"])
        scores["backbone_logits"] += float(F.cross_entropy(
            model._compute_logits(out["hidden"]).transpose(1, 2), y, reduction="sum"))
        g = model.contextual.strength(unit(out["hidden"]) * model.contextual.scale)
        scores["mean_gate"] += float(g.sigmoid().squeeze(-1)[y != -100].sum())
        # Disable feedback from the span pages only, preserving sequence/unit transitions.
        with patch.object(model.unit_pool, "read_spans", lambda addr, **kw:
                          addr.new_zeros(*addr.shape[:-1], model.config.span_width, model.d_model)):
            scores["transitions_off"] += count * float(model(x, targets=y, update_stats=False)["ce_loss"])
    scores = {k: v / n if k == "mean_gate" else math.exp(v / n) for k, v in scores.items()}
    return dict(seed=seed, checkpoint=digest(path), pid=os.getpid(), tokens=n, **scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--val-parquet", type=Path, default=Path("work/wiki/validation-00000-of-00001.parquet"))
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.val_parquet, args.seed)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result)
