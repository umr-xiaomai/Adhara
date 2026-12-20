"""Reproducible held-out language modeling benchmark on shared token windows."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from array import array
from itertools import islice
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
from torch.utils.flop_counter import FlopCounterMode

from adhara_core.audit import measured_active_params
from adhara_core.baselines import BaselineDenseTransformer, BaselineLayeredMoE
from adhara_core.config import BOS_ID, SRGConfig
from adhara_core.device_utils import resolve_device
from adhara_core.model import AdharaSRG
from adhara_core.tokenizer import ByteBPETokenizer
from adhara_core.trainer import sample_packed_batch, sync_optimizer_after_expansion


def _parquet_rows(files: list[Path]):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Parquet input requires pyarrow") from exc
    for path in files:
        source = pq.ParquetFile(path)
        if "text" not in source.schema_arrow.names:
            raise ValueError(f"missing text column in {path}")
        for batch in source.iter_batches(batch_size=4096, columns=["text"]):
            for value in batch.column(0).to_pylist():
                if value and value.strip():
                    yield value.strip()


def _sources(args):
    if args.train_parquet or args.val_parquet:
        if not (args.train_parquet and args.val_parquet) or args.text_file:
            raise ValueError("supply separate train and validation Parquet inputs together")
        if any(a.samefile(b) for a in args.train_parquet for b in args.val_parquet):
            raise ValueError("train and validation files must differ")
        return "parquet", lambda: _parquet_rows(args.train_parquet), lambda: _parquet_rows(args.val_parquet)
    if args.text_file:
        raw = args.text_file.read_text(encoding="utf-8").strip()
        rows = [line.strip() for line in raw.splitlines() if line.strip()]
        if len(rows) < 2:
            cut = int(0.9 * len(raw))
            rows = [raw[:cut], raw[cut:]]
        split = max(1, int(len(rows) * 0.9))
        return "text_90_10", lambda: iter(rows[:split]), lambda: iter(rows[split:])
    train = ["The train crosses the valley.", "Water flows down a hill.",
             "A small boat reached the shore.", "The stone bridge crosses the river."]
    val = ["The boat crosses the river.", "A small train reached the valley."]
    return "synthetic_smoke", lambda: iter(train), lambda: iter(val)


def _stream(rows, tok, limit):
    # Keep full-size corpora in compact CPU storage, independent of model device.
    tokens = array("i")
    for row in islice(rows, limit or None):
        if row:
            tokens.extend(tok.encode(row, add_bos=True, add_eos=True, allow_special=False))
    if len(tokens) < 3:
        raise ValueError("empty or insufficient text in corpus split")
    return torch.frombuffer(tokens, dtype=torch.int32)


def _make_model(name, preset, vocab):
    tiny = preset == "tiny"
    shared = dict(vocab_size=vocab, d_model=128 if tiny else 256, n_layers=4 if tiny else 8, n_heads=4)
    if name == "dense_transformer":
        return BaselineDenseTransformer(**shared, ff_dim=352 if tiny else 704)
    if name == "layered_moe":
        return BaselineLayeredMoE(**shared, experts_per_layer=16 if tiny else 96,
                                  expert_rank=16 if tiny else 24, top_k=4 if tiny else 24)
    # Reconstruct the historical 17.66M static budget at V=4096. Thirty-two
    # writable rows leave 480 parents for the two scheduled expansion events.
    budget = {} if tiny else dict(n_attn_ops=4, n_delta_ops=2, residual_ff_dim=96, writable_slots=32)
    cfg = SRGConfig.from_preset(
        preset, vocab_size=vocab, n_steps=shared["n_layers"],
        init_pages=2 if name == "srg_growth" else 3, max_pages=4, **budget,
    )
    return AdharaSRG(cfg)


@torch.no_grad()
def _measure(model, x):
    if isinstance(model, AdharaSRG):
        return measured_active_params(model, x)
    # Layers are disjoint. Count observed seats via the actual gate outputs.
    base = sum(p.numel() for p in model.parameters())
    counts = torch.zeros(x.numel(), device=x.device, dtype=torch.long)
    hooks = []
    scores = dot_flops = 0
    if isinstance(model, BaselineLayeredMoE):
        for layer in model.layers:
            ffn = layer.mlp
            per_expert = ffn.U[0].numel() + ffn.G[0].numel() + ffn.V[0].numel()
            base -= ffn.n_experts * per_expert
            scores = ffn.n_experts
            dot_flops = 2 * ffn.gate.in_features * scores

            def observe(module, inp, output, k=ffn.top_k, size=per_expert):
                selected = output.topk(k, dim=-1).indices
                counts.add_((selected >= 0).sum(dim=-1) * size)

            hooks.append(ffn.gate.register_forward_hook(observe))
    try:
        model(x)
    finally:
        for h in hooks:
            h.remove()
    counts += base
    return {
        "tokens": x.numel(), "steps": len(model.layers),
        "mean_active_params": counts.double().mean().item(), "peak_active_params": counts.max().item(),
        "routing_scores_per_token_per_step": scores, "routing_dot_flops_per_token_per_step": dot_flops,
    }


@torch.no_grad()
def _evaluate(model, val, device, args, **kwargs):
    model.eval()
    width = args.batch_size * args.seq_len
    count = 0
    loss_sum = 0.0
    for idx, start in enumerate(range(0, len(val) - 1, width)):
        if args.val_batches and idx >= args.val_batches:
            break
        chunk = val[start:start + width + 1].to(device=device, dtype=torch.long)
        actual = len(chunk) - 1
        pad = (-actual) % args.seq_len
        x = torch.nn.functional.pad(chunk[:-1], (0, pad)).view(-1, args.seq_len)
        y = torch.nn.functional.pad(chunk[1:], (0, pad), value=-100).view_as(x)
        y = y.masked_fill(y == BOS_ID, -100)
        valid = (y != -100).sum().item()
        if valid:
            loss_sum += model(x, targets=y, **kwargs)["ce_loss"].item() * valid
            count += valid
    if not count:
        raise ValueError("no validation targets")
    ce = loss_sum / count
    return {"val_tokens": count, "val_ce": ce, "val_ppl": math.exp(ce)}


def _profile(model, x, y):
    # Separate final-layout probe so dispatch instrumentation cannot distort throughput.
    model.zero_grad(set_to_none=True)
    model.train()
    kwargs = {"update_stats": False} if isinstance(model, AdharaSRG) else {}
    with FlopCounterMode(display=False) as counter:
        loss = model(x, targets=y, **kwargs)["loss"]
        loss.backward()
    model.zero_grad(set_to_none=True)
    model.eval()
    return counter.get_total_flops()


def _sync(device):
    if device.type != "cpu":
        getattr(torch, device.type).synchronize()


def _run_arm(name, train, val, vocab, args, device):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = _make_model(name, args.preset, vocab).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    initial = sum(p.numel() for p in model.parameters())
    events = []
    training_sec = growth_sec = 0.0
    first_ce = None
    probe = val[:min(len(val) - 1, args.seq_len)].to(device=device, dtype=torch.long).unsqueeze(0)
    growth = {args.steps // 3, 2 * args.steps // 3} if name == "srg_growth" else set()
    if growth:
        # Measure the split on a fixed training probe, without touching validation.
        growth_x, growth_y = sample_packed_batch(train, 1, args.seq_len, random.Random(args.seed), device)
        growth_x, growth_y = growth_x.long(), growth_y.long()
    model.train()
    for step in range(1, args.steps + 1):
        _sync(device)
        start = time.perf_counter()
        x, y = sample_packed_batch(train, args.batch_size, args.seq_len, rng, device)
        x, y = x.long(), y.long()
        opt.zero_grad(set_to_none=True)
        result = model(x, targets=y)
        result["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        last_ce = result["ce_loss"].item()
        if first_ce is None:
            first_ce = last_ce
        _sync(device)
        training_sec += time.perf_counter() - start
        if step in growth:
            start = time.perf_counter()
            model.eval()
            with torch.no_grad():
                prev = model(growth_x, targets=growth_y)["ce_loss"].item()
                info = model.unit_pool.grow_page()
                post = model(growth_x, targets=growth_y)["ce_loss"].item()
            opt = sync_optimizer_after_expansion(opt, model, device=device, lr=args.lr, weight_decay=0.0)
            events.append({"step": step, "splits": info["split_count"], "pages": info["num_pages"],
                           "probe_ppl_delta": math.exp(post) - math.exp(prev)})
            model.train()
            _sync(device)
            growth_sec += time.perf_counter() - start

    flops = _profile(model, x, y)
    row = {
        "arm": name, "initial_params": initial, "total_params": sum(p.numel() for p in model.parameters()),
        "initial_ce": first_ce, "final_ce": last_ce, "measured_active_params": _measure(model, probe),
        "flops_per_step": flops, "ms_per_step": 1000 * training_sec / args.steps,
        "tokens_per_second": args.steps * args.batch_size * args.seq_len / training_sec,
        "training_sec": training_sec, "growth_sec": growth_sec, "growth": events,
        **_evaluate(model, val, device, args),
    }
    if isinstance(model, AdharaSRG):
        row["config"] = model.config.to_dict()
        row["active_unique_params_upper_bound"] = model.parameter_report()["active_unique_params"]
        row["all_transitions_disabled_val_ppl"] = _evaluate(
            model, val, device, args, ablate_transitions=True,
        )["val_ppl"]
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-parquet", type=Path, nargs="+")
    parser.add_argument("--val-parquet", type=Path, nargs="+")
    parser.add_argument("--text-file", type=Path)
    parser.add_argument("--include-sse-growth", action="store_true")
    parser.add_argument("--preset", choices=("tiny", "small"))
    parser.add_argument("--train-rows", type=int, default=0, help="Nonempty rows, 0 uses all")
    parser.add_argument("--tokenizer-rows", type=int, default=100000)
    parser.add_argument("--val-batches", type=int, default=0, help="0 evaluates the entire held-out split")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not args.preset:
        args.preset = "small" if args.train_parquet else "tiny"
    tiny = args.preset == "tiny"
    for key, default in (("steps", 40 if tiny else 600), ("batch_size", 4 if tiny else 8),
                         ("seq_len", 48 if tiny else 256), ("lr", 0.002 if tiny else 0.0005)):
        if getattr(args, key) is None:
            setattr(args, key, default)
    if args.steps < (3 if args.include_sse_growth else 1) or min(args.batch_size, args.seq_len, args.lr) <= 0:
        parser.error("positive settings required, live SSE requires at least 3 steps")
    if min(args.train_rows, args.tokenizer_rows, args.val_batches) < 0:
        parser.error("row and batch limits must be nonnegative")
    source, train_rows, val_rows = _sources(args)
    tok = ByteBPETokenizer.train_from_texts(
        islice(islice(train_rows(), args.train_rows or None), args.tokenizer_rows or None),
        vocab_size=384 if tiny else 4096,
    )
    train = _stream(train_rows(), tok, args.train_rows)
    val = _stream(val_rows(), tok, 0)
    device = resolve_device(args.device)
    arms = ["dense_transformer", "layered_moe", "srg_static"]
    if args.include_sse_growth:
        arms.append("srg_growth")
    report = {
        "source": source, "device": str(device), "torch": torch.__version__,
        "settings": vars(args), "vocab_size": tok.vocab_size,
        "train_stream_tokens": len(train), "validation_stream_tokens": len(val),
        "training_tokens_per_arm": args.steps * args.batch_size * args.seq_len,
        "flops_scope": "FlopCounterMode supported operators, final training batch forward + backward, no optimizer",
        "timing_scope": "mean training step including optimizer, excluding growth, profiling and validation",
        "active_scope": "logical paths on first validation window, full router key scoring separate",
        "results": [_run_arm(name, train, val, tok.vocab_size, args, device) for name in arms],
    }
    payload = json.dumps(report, indent=2, default=str, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
