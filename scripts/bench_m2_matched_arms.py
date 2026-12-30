#!/usr/bin/env python3
"""Matched-FLOPs 4-arm benchmark & 5-ablation runner for Paper 06 Phase 1 (M2).

Compares four arms on identical <BOS>-masked batches, tokenizer, optimizer, and LR schedule:
  1. dense_transformer : BaselineDenseTransformer (matched active params / token)
  2. layered_moe       : BaselineLayeredMoE (matched active & total params)
  3. srg_v44_static    : AdharaSRG v4.4 (4+6+4 sandwich, 2A+2D, step_cond, Block AttnRes, p-RoPE/V-Norm, MTP)
  4. srg_v44_sse       : AdharaSRG v4.4 with live mid-run SSE page growth (constant active compute)

Optional ``--include-ablations`` adds 5 single-factor ablations on top of ``srg_v44_static``:
  - ablate_attn_res, ablate_step_cond, ablate_seq_1a1d, ablate_no_sandwich, ablate_no_mtp.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn

from adhara_core import (
    BOS_ID,
    AdharaSRG,
    BaselineDenseTransformer,
    BaselineLayeredMoE,
    ByteBPETokenizer,
    SRGConfig,
    TokenShards,
    anatomy_report,
    sync_optimizer_after_expansion,
)
from adhara_core.device_utils import resolve_device


SCALE_SPECS: dict[str, dict[str, Any]] = {
    "tiny": {
        "vocab_size": 512,
        "d_model": 128,
        "d_routing": 32,
        "d_kv": 32,
        "n_heads": 4,
        "prelude_steps": 1,
        "core_steps": 4,
        "coda_steps": 1,
        "page_size": 32,
        "init_pages": 3,
        "sse_start_pages": 2,
        "max_pages": 6,
        "unit_rank": 16,
        "top_k_units": 6,
        "residual_ff_dim": 192,
        "dense_layers": 6,
        "dense_ff_dim": 256,
        "moe_layers": 6,
        "moe_experts": 16,
        "moe_rank": 16,
        "moe_top_k": 4,
    },
    "small": {
        "vocab_size": 8192,
        "d_model": 384,
        "d_routing": 64,
        "d_kv": 64,
        "n_heads": 6,
        "prelude_steps": 2,
        "core_steps": 6,
        "coda_steps": 2,
        "page_size": 64,
        "init_pages": 4,
        "sse_start_pages": 3,
        "max_pages": 8,
        "unit_rank": 64,
        "top_k_units": 8,
        "residual_ff_dim": 768,
        "dense_layers": 10,
        "dense_ff_dim": 896,
        "moe_layers": 10,
        "moe_experts": 34,
        "moe_rank": 64,
        "moe_top_k": 12,
    },
    "m2_150m": {
        "vocab_size": 49152,
        "d_model": 768,
        "d_routing": 96,
        "d_kv": 128,
        "n_heads": 12,
        "prelude_steps": 3,
        "core_steps": 6,
        "coda_steps": 3,
        "page_size": 128,
        "init_pages": 4,
        "sse_start_pages": 3,
        "max_pages": 8,
        "unit_rank": 128,
        "top_k_units": 12,
        "residual_ff_dim": 1536,
        "dense_layers": 12,
        "dense_ff_dim": 1920,
        "moe_layers": 12,
        "moe_experts": 52,
        "moe_rank": 128,
        "moe_top_k": 15,
    },
}

PRIMARY_ARMS: tuple[str, ...] = ("dense_transformer", "layered_moe", "srg_v44_static", "srg_v44_sse")
ABLATION_ARMS: tuple[str, ...] = (
    "ablate_attn_res",
    "ablate_step_cond",
    "ablate_seq_1a1d",
    "ablate_no_sandwich",
    "ablate_no_mtp",
)


def _make_srg_config(spec: dict[str, Any], arm: str, vocab_size: int) -> SRGConfig:
    prelude = int(spec["prelude_steps"])
    core = int(spec["core_steps"])
    coda = int(spec["coda_steps"])
    n_attn = 2
    n_delta = 2
    top_k_seq = 2
    attn_res = True
    step_cond = True
    mtp_steps = 1
    init_pages = int(spec["sse_start_pages"]) if arm == "srg_v44_sse" else int(spec["init_pages"])

    if arm == "ablate_attn_res":
        attn_res = False
    elif arm == "ablate_step_cond":
        step_cond = False
    elif arm == "ablate_seq_1a1d":
        n_attn, n_delta, top_k_seq = 1, 1, 1
    elif arm == "ablate_no_sandwich":
        core = prelude + core + coda
        prelude, coda = 0, 0
    elif arm == "ablate_no_mtp":
        mtp_steps = 0

    return SRGConfig(
        preset_name=f"m2_{arm}",
        vocab_size=vocab_size,
        d_model=int(spec["d_model"]),
        d_routing=int(spec["d_routing"]),
        d_kv_latent=int(spec["d_kv"]),
        unit_rank=int(spec["unit_rank"]),
        residual_ff_dim=int(spec["residual_ff_dim"]),
        n_steps=core,
        max_steps=max(core + 4, 16),
        prelude_steps=prelude,
        coda_steps=coda,
        input_injection=True,
        step_conditioning=step_cond,
        attn_res_enabled=attn_res,
        attn_res_block_size=2,
        mtp_steps=mtp_steps,
        mtp_loss_weight=0.3 if mtp_steps > 0 else 0.0,
        rope_partial_factor=0.5,
        attn_v_norm=True,
        n_attn_ops=n_attn,
        n_delta_ops=n_delta,
        attn_heads=int(spec["n_heads"]),
        delta_heads=int(spec["n_heads"]),
        top_k_seq_ops=top_k_seq,
        page_size=int(spec["page_size"]),
        init_pages=init_pages,
        max_pages=int(spec["max_pages"]),
        writable_slots=max(16, int(spec["page_size"]) // 4),
        top_k_units=int(spec["top_k_units"]),
        top_k_writable=2,
    )


def build_arm_model(arm: str, scale: str, vocab_size: int) -> tuple[nn.Module, dict[str, int]]:
    spec = SCALE_SPECS[scale]
    if arm == "dense_transformer":
        model = BaselineDenseTransformer(
            vocab_size=vocab_size,
            d_model=int(spec["d_model"]),
            n_layers=int(spec["dense_layers"]),
            n_heads=int(spec["n_heads"]),
            ff_dim=int(spec["dense_ff_dim"]),
        )
        total = model.parameter_count()
        return model, {"total_params": total, "active_params_est": total}

    if arm == "layered_moe":
        model = BaselineLayeredMoE(
            vocab_size=vocab_size,
            d_model=int(spec["d_model"]),
            n_layers=int(spec["moe_layers"]),
            n_heads=int(spec["n_heads"]),
            experts_per_layer=int(spec["moe_experts"]),
            expert_rank=int(spec["moe_rank"]),
            top_k=int(spec["moe_top_k"]),
        )
        total = model.parameter_count()
        d = int(spec["d_model"])
        inactive_experts = max(0, int(spec["moe_experts"]) - int(spec["moe_top_k"]))
        inactive_ffn = int(spec["moe_layers"]) * inactive_experts * (3 * d * int(spec["moe_rank"]))
        return model, {"total_params": total, "active_params_est": max(1, total - inactive_ffn)}

    cfg = _make_srg_config(spec, arm, vocab_size)
    model = AdharaSRG(cfg)
    rep = model.parameter_report()
    return model, {
        "total_params": int(rep["total_params"]),
        "active_params_est": int(rep["active_unique_params"]),
    }


def _make_batch_stream(
    *,
    packed_dir: Path | None,
    corpus_path: Path | None,
    vocab_size: int,
    seq_len: int,
    batch_size: int,
    n_train_batches: int,
    n_val_batches: int,
    seed: int,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
    total_batches = n_train_batches + n_val_batches
    span = seq_len + 1

    if packed_dir is not None:
        shard_paths = sorted(packed_dir.glob("*.u16.bin")) or sorted(packed_dir.glob("*.bin"))
        if not shard_paths:
            raise FileNotFoundError(f"no .u16.bin or .bin shards found in {packed_dir}")
        shards = TokenShards(shard_paths)
        all_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(total_batches):
            x_b, y_b = shards.batch(batch_size, seq_len, "cpu")
            all_batches.append((x_b, y_b))
        return all_batches[:n_train_batches], all_batches[n_train_batches:]

    if corpus_path is not None and corpus_path.is_file():
        tok = ByteBPETokenizer(regex_version="v2")
        raw = corpus_path.read_text(encoding="utf-8", errors="ignore")
        ids = [BOS_ID] + [int(t) % vocab_size for t in tok.encode(raw, allow_special=False)]
        if len(ids) < span * batch_size * 2:
            reps = (span * batch_size * 2) // max(1, len(ids)) + 2
            ids = ids * reps
        arr = torch.tensor(ids, dtype=torch.long)
    else:
        # Deterministic structured synthetic language stream with <BOS> boundaries for reproducible smoke runs.
        gen = torch.Generator().manual_seed(seed)
        n_tok = max(span * batch_size * (total_batches + 2), 16384)
        arr = torch.randint(8, vocab_size, (n_tok,), generator=gen, dtype=torch.long)
        arr[:: max(16, seq_len // 2)] = BOS_ID

    max_start = max(1, arr.numel() - span - 1)
    gen_idx = torch.Generator().manual_seed(seed + 101)
    all_batches = []
    for _ in range(total_batches):
        xs, ys = [], []
        for _b in range(batch_size):
            pos = int(torch.randint(0, max_start, (1,), generator=gen_idx).item())
            seg = arr[pos : pos + span]
            xs.append(seg[:-1])
            ys.append(seg[1:])
        all_batches.append((torch.stack(xs, dim=0), torch.stack(ys, dim=0)))
    return all_batches[:n_train_batches], all_batches[n_train_batches:]


def _wsd_lr(step: int, total_steps: int, base_lr: float) -> float:
    warmup = max(1, int(0.1 * total_steps))
    decay_start = max(warmup + 1, int(0.8 * total_steps))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    if step < decay_start:
        return base_lr
    progress = float(step - decay_start) / float(max(1, total_steps - decay_start))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


@torch.no_grad()
def evaluate_ce(
    model: nn.Module,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    use_bf16: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else nullcontext()
    for x, y in val_batches:
        x_d = x.to(device=device, dtype=torch.long)
        y_d = y.to(device=device, dtype=torch.long)
        with ctx:
            if isinstance(model, AdharaSRG):
                out = model(x_d, targets=y_d, update_stats=False, return_logits=False)
                ce = out["ce_loss"]
            else:
                out = model(x_d, targets=y_d)
                ce = out["ce_loss"]
        n_tok = int((y_d != -100).sum().item())
        total_loss += float(ce.detach().float().item()) * n_tok
        total_tokens += n_tok
    mean_ce = total_loss / float(max(1, total_tokens))
    return mean_ce, math.exp(min(20.0, mean_ce))


def run_arm(
    arm: str,
    *,
    scale: str,
    vocab_size: int,
    train_batches: list[tuple[torch.Tensor, torch.Tensor]],
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    steps: int,
    lr: float,
    device: torch.device,
    use_bf16: bool,
    grad_ckpt: bool,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    model, param_info = build_arm_model(arm, scale, vocab_size)
    model = model.to(device=device)
    if isinstance(model, AdharaSRG):
        model.gradient_checkpointing = bool(grad_ckpt)
        anatomy_ok = bool(anatomy_report(model)["passed"])
    else:
        anatomy_ok = None

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else nullcontext()

    sse_step = max(2, steps // 2) if arm == "srg_v44_sse" else -1
    sse_events: list[dict[str, Any]] = []
    tokens_seen = 0
    t0 = time.perf_counter()

    model.train()
    for step in range(steps):
        if step == sse_step and isinstance(model, AdharaSRG):
            pre_ce, pre_ppl = evaluate_ce(model, val_batches, device=device, use_bf16=use_bf16)
            split_budget = max(4, model.config.page_size // 2)
            ev = model.unit_pool.grow_page(n_split=split_budget, epsilon=model.config.split_epsilon)
            cur_lr = _wsd_lr(step, steps, lr)
            opt = sync_optimizer_after_expansion(opt, model, device=device, lr=cur_lr, weight_decay=0.1)
            post_ce, post_ppl = evaluate_ce(model, val_batches, device=device, use_bf16=use_bf16)
            sse_events.append(
                {
                    "step": step,
                    "splits": int(ev.get("split_count", 0)),
                    "pages_after": int(ev.get("num_pages", model.unit_pool.num_pages)),
                    "pre_ppl": round(pre_ppl, 4),
                    "post_ppl": round(post_ppl, 4),
                    "delta_ppl": round(post_ppl - pre_ppl, 4),
                }
            )
            model.train()

        cur_lr = _wsd_lr(step, steps, lr)
        for grp in opt.param_groups:
            grp["lr"] = cur_lr

        x, y = train_batches[step % len(train_batches)]
        x_d = x.to(device=device, dtype=torch.long)
        y_d = y.to(device=device, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        with ctx:
            if isinstance(model, AdharaSRG):
                out = model(x_d, targets=y_d, return_logits=False)
            else:
                out = model(x_d, targets=y_d)
            loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tokens_seen += int(x_d.numel())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(1e-6, time.perf_counter() - t0)
    val_ce, val_ppl = evaluate_ce(model, val_batches, device=device, use_bf16=use_bf16)
    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated(device)) / float(1024**3) if device.type == "cuda" else 0.0
    )
    final_total = (
        int(model.parameter_report()["total_params"])
        if isinstance(model, AdharaSRG)
        else int(model.parameter_count())
    )
    return {
        "arm": arm,
        "scale": scale,
        "init_total_params": param_info["total_params"],
        "final_total_params": final_total,
        "active_params_est": param_info["active_params_est"],
        "anatomy_passed": anatomy_ok,
        "steps": steps,
        "tokens_seen": tokens_seen,
        "elapsed_s": round(elapsed, 3),
        "tok_per_sec": round(tokens_seen / elapsed, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "val_ce": round(val_ce, 5),
        "val_ppl": round(val_ppl, 4),
        "sse_events": sse_events,
    }


def format_markdown_table(results: list[dict[str, Any]]) -> str:
    dense_ppl = next((r["val_ppl"] for r in results if r["arm"] == "dense_transformer"), None)
    moe_ppl = next((r["val_ppl"] for r in results if r["arm"] == "layered_moe"), None)
    lines = [
        "# M2 Matched-FLOPs 4-Arm & Ablation Report",
        "",
        "| Arm | Init -> Final Params | Active Est. | Tok/s | Peak GiB | Val CE | Val PPL | ΔPPL vs Dense | ΔPPL vs MoE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        d_gap = (
            f"{(r['val_ppl'] - dense_ppl) / max(1e-9, dense_ppl) * 100.0:+.2f}%"
            if dense_ppl is not None
            else "---"
        )
        m_gap = (
            f"{(r['val_ppl'] - moe_ppl) / max(1e-9, moe_ppl) * 100.0:+.2f}%"
            if moe_ppl is not None
            else "---"
        )
        lines.append(
            f"| `{r['arm']}` | {r['init_total_params']:,} -> {r['final_total_params']:,} "
            f"| {r['active_params_est']:,} | {r['tok_per_sec']:,.1f} | {r['peak_vram_gib']:.2f} "
            f"| {r['val_ce']:.4f} | {r['val_ppl']:.3f} | {d_gap} | {m_gap} |"
        )
    return "\n".join(lines) + "\n"


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    use_bf16 = args.dtype == "bf16" and device.type == "cuda"
    spec = SCALE_SPECS[args.scale]
    vocab_size = int(args.vocab_size) if args.vocab_size else int(spec["vocab_size"])

    arms = list(PRIMARY_ARMS)
    if args.include_ablations:
        arms.extend(ABLATION_ARMS)
    if args.arms:
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    train_batches, val_batches = _make_batch_stream(
        packed_dir=args.packed_dir,
        corpus_path=args.corpus,
        vocab_size=vocab_size,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        n_train_batches=max(args.steps, 4),
        n_val_batches=max(1, args.val_batches),
        seed=args.seed,
    )

    results: list[dict[str, Any]] = []
    for arm in arms:
        res = run_arm(
            arm,
            scale=args.scale,
            vocab_size=vocab_size,
            train_batches=train_batches,
            val_batches=val_batches,
            steps=args.steps,
            lr=args.lr,
            device=device,
            use_bf16=use_bf16,
            grad_ckpt=args.grad_ckpt,
            seed=args.seed,
        )
        results.append(res)
        print(
            f"[M2] {arm:20s} | params={res['init_total_params']:,}->{res['final_total_params']:,} "
            f"| val_ppl={res['val_ppl']:.3f} | tok/s={res['tok_per_sec']:,.1f}",
            flush=True,
        )

    dense_ppl = next((r["val_ppl"] for r in results if r["arm"] == "dense_transformer"), None)
    moe_ppl = next((r["val_ppl"] for r in results if r["arm"] == "layered_moe"), None)
    for r in results:
        r["delta_ppl_pct_vs_dense"] = (
            round((r["val_ppl"] - dense_ppl) / max(1e-9, dense_ppl) * 100.0, 3) if dense_ppl is not None else None
        )
        r["delta_ppl_pct_vs_moe"] = (
            round((r["val_ppl"] - moe_ppl) / max(1e-9, moe_ppl) * 100.0, 3) if moe_ppl is not None else None
        )

    report = {
        "scale": args.scale,
        "vocab_size": vocab_size,
        "device": str(device),
        "dtype": "bf16" if use_bf16 else "fp32",
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "seed": args.seed,
        "results": results,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "m2_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "m2_report.md").write_text(format_markdown_table(results), encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=tuple(SCALE_SPECS.keys()), default="m2_150m")
    parser.add_argument("--arms", default="", help="Comma-separated subset of arms (default: 4 primary arms)")
    parser.add_argument("--include-ablations", action="store_true", help="Also run all 5 v4.4 structural ablations")
    parser.add_argument("--packed-dir", type=Path, default=None, help="Directory of uint16 packed TokenShards")
    parser.add_argument("--corpus", type=Path, default=None, help="Optional UTF-8 text corpus (used if no packed-dir)")
    parser.add_argument("--vocab-size", type=int, default=0, help="Override preset vocab size")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("work/m2_benchmark"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
