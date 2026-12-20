"""Fair 3-arm benchmark: Adhara-SRG vs Dense Transformer vs Layered Sparse MoE."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch

from adhara_core.baselines import BaselineDenseTransformer, BaselineLayeredMoE
from adhara_core.config import SRGConfig
from adhara_core.device_utils import resolve_device
from adhara_core.model import AdharaSRG
from adhara_core.tokenizer import ByteBPETokenizer
from adhara_core.trainer import pack_token_stream, sample_packed_batch


def _run_arm(
    name: str,
    model: torch.nn.Module,
    stream: torch.Tensor,
    *,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    device: torch.device,
) -> dict[str, float | int | str]:
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    rng = random.Random(123)
    t0 = time.perf_counter()
    losses: list[float] = []
    for _ in range(steps):
        x, y = sample_packed_batch(stream, batch_size, seq_len, rng, device)
        opt.zero_grad(set_to_none=True)
        out = model(x, targets=y)
        loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(out["ce_loss"].detach().item()))
    dt = time.perf_counter() - t0
    params = sum(p.numel() for p in model.parameters())
    return {
        "arm": name,
        "total_params": params,
        "initial_ce": round(losses[0], 4),
        "final_ce": round(losses[-1], 4),
        "elapsed_sec": round(dt, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="3-arm matched benchmark for Adhara-SRG")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=48)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    dev = resolve_device(args.device)
    texts = [
        "Blue badge enters west gate. Yellow badge enters south gate. Lin wears blue badge.",
        "When a rule is corrected in ordinary chat, related inferences must update together.",
        "def add_numbers(a, b): return a + b",
        "Self-routing graphs let tokens choose sequence operators and compute units dynamically.",
    ] * 12
    tok = ByteBPETokenizer.train_from_texts(texts, vocab_size=384, min_frequency=2, regex_version="v2")
    stream = pack_token_stream(texts, tok)

    cfg = SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size)
    srg = AdharaSRG(cfg)
    dense = BaselineDenseTransformer(vocab_size=tok.vocab_size, d_model=128, n_layers=4, n_heads=4, ff_dim=352)
    layered_moe = BaselineLayeredMoE(
        vocab_size=tok.vocab_size,
        d_model=128,
        n_layers=4,
        n_heads=4,
        experts_per_layer=16,
        expert_rank=16,
        top_k=4,
    )

    results = [
        _run_arm("adhara_srg", srg, stream, steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len, lr=2e-3, device=dev),
        _run_arm("dense_transformer", dense, stream, steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len, lr=2e-3, device=dev),
        _run_arm("layered_sparse_moe", layered_moe, stream, steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len, lr=2e-3, device=dev),
    ]
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
