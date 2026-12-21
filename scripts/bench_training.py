"""Isolated CUDA training microbenchmarks. Include backward, routing stats and AdamW."""
import argparse
import gc
import hashlib
import os
import subprocess
import sys
import tempfile
import json
import random
import time
from pathlib import Path

import torch

from adhara_core import AdharaSRG, ByteBPETokenizer, SRGConfig
from adhara_core.audit import measured_active_params
from adhara_core.sequence_ops import LatentAttnOp, build_text_pos_coords
from adhara_core.trainer import sample_packed_batch
from scripts.bench_three_arm import _evaluate, _parquet_rows, _stream


def timed(fn, count):
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(count):
        fn()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return dict(seconds=elapsed, ms=1000 * elapsed/count, peak_bytes=torch.cuda.max_memory_allocated())


@torch.no_grad()
def attention(length, window, block, repeats):
    cfg = SRGConfig.from_preset("verify_0.1b", attention_window=window, summary_block=block)
    op = LatentAttnOp(cfg, 0).cuda().half().eval()
    x = torch.randn(1, length, cfg.d_model, device="cuda", dtype=torch.float16)
    z = torch.randn(1, length, cfg.d_kv_latent, device="cuda", dtype=torch.float16)
    pos = build_text_pos_coords(1, length, device=x.device)
    docs = torch.arange(length, device=x.device)[None] // (length//2)
    return dict(length=length, window=window, summary_block=block,
                **timed(lambda: op(x, z, pos, pos, docs, docs), repeats))


def training(depth, fast, batch, args, data):
    torch.manual_seed(args.seed)
    # Keep the nominal unit seat budget constant across both depths.
    cfg = SRGConfig.from_preset("verify_0.1b", n_steps=depth, top_k_units=512//depth,
                                fast_dispatch=fast, checkpoint_steps_per_segment=args.segment, init_pages=args.pages)
    if args.paged:
        cfg = SRGConfig.from_preset(
            "verify_0.1b", n_steps=depth, top_k_units=1264//depth, balance_key_budget=True,
            unit_rank=12, contextual_routing=True,
            span_top_k=2, span_search_bands=1, span_content_dim=64, gated_context=True,
            write_context_gate=True, write_gate_threshold=0.65, fast_dispatch=fast,
            checkpoint_steps_per_segment=args.segment)
        # Match the trained growth policy, but allocate every page densely
        # for the endpoint cost test instead of simulating a split history.
        cfg.top_k_units = cfg.seats_for_pages(args.pages)
        cfg.init_pages = args.pages
        cfg.__post_init__()
    if args.diverse:
        # Use the normal revisit penalty over the full recurrent path. The
        # budget stays fixed while fewer selected rows repeat on later steps.
        cfg.revisit_decay = 1.0
        cfg.revisit_damping = 1024.
    model = AdharaSRG(cfg).cuda().train()
    model.gradient_checkpointing = args.checkpoint
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    stream, validation = data
    rng = random.Random(args.seed)
    x, y = sample_packed_batch(stream, batch, args.seq_len, rng, "cuda")
    x, y = x.long(), y.long()
    with torch.no_grad():
        active = measured_active_params(model, x[:1])
        logits = model(x[:1], update_stats=False)["logits"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            amp_logits = model(x[:1], update_stats=False)["logits"]
        amp_error = 0.
        noise = 0.
        if fast:
            cfg.fast_dispatch = False
            ref = model(x[:1], update_stats=False)["logits"]
            error = float((ref-logits).abs().max())
            repeat = model(x[:1], update_stats=False)["logits"]
            noise = float((ref-repeat).abs().max())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                amp_ref = model(x[:1], update_stats=False)["logits"]
            amp_error = float((amp_ref-amp_logits).abs().max())
            del amp_ref
            del ref, repeat
            cfg.fast_dispatch = True
        else:
            error = 0.
    del logits, amp_logits
    losses = []

    def step():
        inp, tgt = sample_packed_batch(stream, batch, args.seq_len, rng, "cuda")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(inp.long(), targets=tgt.long(), update_stats=True)["loss"]
        loss.backward()
        model._flush_pending_ckpt_stats()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.detach())

    cost = timed(step, args.repeats)
    optimizer.zero_grad(set_to_none=True)
    record = dict(paged=args.paged, diverse=args.diverse, depth=depth, k=cfg.top_k_units, fast=fast, batch=batch, seq_len=args.seq_len,
                  seed=args.seed, checkpoint=args.checkpoint, segment=args.segment, error=error, active=active,
                  parameters=model.parameter_report(), eager_repeat=noise, amp_error=amp_error, loss=torch.stack(losses).tolist(),
                  throughput=batch*args.seq_len*args.repeats/cost["seconds"], **cost)
    if args.val_batches and args.cold:
        # Release the training allocation before starting an independent CUDA context.
        del optimizer
        tok = ByteBPETokenizer.load(args.tokenizer)
        if tok.vocab_size != cfg.vocab_size:
            raise ValueError("cold validation needs a matching 32768-token vocabulary")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            model.cpu().save_checkpoint(path, tok)
            torch.cuda.empty_cache()
            payload = subprocess.check_output(
                [sys.executable, "-B", "-m", "scripts.bench_training", str(path),
                 "--reader", "--tokenizer", str(path / "tokenizer.json"), "--val-batches",
                 str(args.val_batches), "--batch-size", str(batch), "--seq-len", str(args.seq_len)],
                text=True)
            record.update(json.loads(payload))
    elif args.val_batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            record.update(_evaluate(model, validation, "cuda", args, update_stats=False))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--diverse", action="store_true")
    parser.add_argument("--paged", action="store_true", help="Budget-matched paged phrase configuration")
    parser.add_argument("--pages", type=int, default=3)
    parser.add_argument("--segment", type=int, default=4)
    parser.add_argument("--fast-only", action="store_true")
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--reader", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--depths", type=int, nargs="+", default=[16, 8])
    args = parser.parse_args()
    tok = ByteBPETokenizer.load(args.tokenizer)
    if args.reader:
        model, tok = AdharaSRG.load_checkpoint(args.output, device="cuda")
        val = _stream(_parquet_rows(sorted(Path("work/wiki").glob("validation*.parquet"))), tok, 3000)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = _evaluate(model, val, "cuda", args, update_stats=False)
        with (args.output / "model.pt").open("rb") as weights:
            result.update(pid=os.getpid(), checkpoint_sha256=hashlib.file_digest(weights, "sha256").hexdigest())
        print(json.dumps(result, allow_nan=False))
        return
    data = [_stream(_parquet_rows(sorted(Path("work/wiki").glob(split+"*.parquet"))), tok, 3000)
            for split in ("train", "validation")]
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, train=[], attention=[],
                  vocab_used=tok.vocab_size, cold=args.cold, pid=os.getpid(), repeats=args.repeats, val_batches=args.val_batches)
    for depth in args.depths:
        for fast in ((True,) if args.fast_only else (False, True)):
            gc.collect()
            torch.cuda.empty_cache()
            try:
                row = training(depth, fast, args.batch_size, args, data)
            except torch.cuda.OutOfMemoryError:
                row = dict(depth=depth, fast=fast, error="out_of_memory")
            result["train"].append(row)
            print(row, flush=True)
            args.output.write_text(json.dumps(result, allow_nan=False))
    gc.collect()
    torch.cuda.empty_cache()
    for length in (4096, 8192):
        for window, block in ((0, 0), (256, 64), (128, 128)):
            row = attention(length, window, block, args.repeats)
            result["attention"].append(row)
            print(row, flush=True)
            args.output.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
