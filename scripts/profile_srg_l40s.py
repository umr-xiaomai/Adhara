"""GPU throughput, memory, and component breakdown profiler for Adhara-SRG v4.

Benchmarks presets (verify_0.1b, srg_v4_0.5b, srg_v4_1.5b, srg_v4_8b_a1b / adhara3.1_8b_a1b)
across kernel backends (auto, triton, grouped_mm, pytorch) and projects multi-GPU schedules.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from adhara_core import AdharaSRG, SRGConfig, anatomy_report, backend_capabilities
from adhara_core.device_utils import autocast_context, make_adamw_optimizer, resolve_autocast_dtype, resolve_device
from adhara_core.kernels import KERNEL_BACKENDS


def profile_one(
    preset: str,
    *,
    backend: str,
    device_str: str,
    dtype_str: str,
    batch_size: int,
    seq_len: int,
    warmup: int,
    iters: int,
    grad_ckpt: bool,
) -> dict[str, Any]:
    device = resolve_device(device_str)
    amp_dtype = resolve_autocast_dtype(dtype_str, device)
    cfg = SRGConfig.from_preset(preset, kernel_backend=backend, fast_dispatch=True)
    model = AdharaSRG(cfg).to(device)
    model.gradient_checkpointing = bool(grad_ckpt)
    model.train()

    anat = anatomy_report(model)
    rep = anat["parameters"]
    opt = make_adamw_optimizer(model.parameters(), device=device, lr=3e-4)

    x = torch.randint(8, min(cfg.vocab_size, 1024), (batch_size, seq_len), device=device, dtype=torch.long)
    y = torch.randint(8, min(cfg.vocab_size, 1024), (batch_size, seq_len), device=device, dtype=torch.long)

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(max(1, warmup)):
        opt.zero_grad(set_to_none=True)
        with autocast_context(device, amp_dtype):
            out = model(x, targets=y, update_stats=True, use_cache=False, return_logits=False)
            loss = out["loss"]
        loss.backward()
        model._flush_pending_ckpt_stats()
        opt.step()
    _sync()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    fwd_s = 0.0
    bwd_s = 0.0
    step_s = 0.0
    t_total0 = time.perf_counter()
    for _ in range(max(1, iters)):
        opt.zero_grad(set_to_none=True)
        _sync()
        t0 = time.perf_counter()
        with autocast_context(device, amp_dtype):
            out = model(x, targets=y, update_stats=True, use_cache=False, return_logits=False)
            loss = out["loss"]
        _sync()
        t1 = time.perf_counter()
        loss.backward()
        model._flush_pending_ckpt_stats()
        _sync()
        t2 = time.perf_counter()
        opt.step()
        _sync()
        t3 = time.perf_counter()
        fwd_s += t1 - t0
        bwd_s += t2 - t1
        step_s += t3 - t2
    total_s = time.perf_counter() - t_total0

    # Optional single-pass forward component timing (handles forward_step methods directly).
    breakdown: dict[str, float] = {}
    if device.type == "cuda":
        timings: dict[str, float] = {
            "prelude": 0.0,
            "pack_cache": 0.0,
            "seq_ops": 0.0,
            "unit_pool": 0.0,
            "coda": 0.0,
            "mtp": 0.0,
        }
        orig_seq = model.sequence_ops.forward_step
        orig_unit = model.unit_pool.forward_step
        orig_pack = model.unit_pool.prepare_packed_step_cache
        orig_mtp = model.mtp_head.compute_loss if model.mtp_head is not None else None
        hooks = []

        def _timed(name: str, fn):
            def _wrapped(*a, **kw):
                torch.cuda.synchronize(device)
                t_a = time.perf_counter()
                res = fn(*a, **kw)
                torch.cuda.synchronize(device)
                timings[name] += (time.perf_counter() - t_a) * 1000.0
                return res

            return _wrapped

        def _reg_mod(name: str, mod: torch.nn.Module) -> None:
            st_t = [0.0]

            def _pre(_m, _inp):
                torch.cuda.synchronize(device)
                st_t[0] = time.perf_counter()

            def _post(_m, _inp, _out):
                torch.cuda.synchronize(device)
                timings[name] += (time.perf_counter() - st_t[0]) * 1000.0

            hooks.append(mod.register_forward_pre_hook(_pre))
            hooks.append(mod.register_forward_hook(_post))

        try:
            model.sequence_ops.forward_step = _timed("seq_ops", orig_seq)  # type: ignore[method-assign]
            model.unit_pool.forward_step = _timed("unit_pool", orig_unit)  # type: ignore[method-assign]
            model.unit_pool.prepare_packed_step_cache = _timed("pack_cache", orig_pack)  # type: ignore[method-assign]
            if model.mtp_head is not None and orig_mtp is not None:
                model.mtp_head.compute_loss = _timed("mtp", orig_mtp)  # type: ignore[method-assign]
            if model.prelude_ops is not None:
                for st in model.prelude_ops:
                    _reg_mod("prelude", st)
            if model.coda_ops is not None:
                for st in model.coda_ops:
                    _reg_mod("coda", st)
            with torch.no_grad(), autocast_context(device, amp_dtype):
                _sync()
                t_all0 = time.perf_counter()
                _ = model(x, targets=y, update_stats=False, use_cache=False, return_logits=False)
                _sync()
                total_hook_ms = (time.perf_counter() - t_all0) * 1000.0
        finally:
            model.sequence_ops.forward_step = orig_seq  # type: ignore[method-assign]
            model.unit_pool.forward_step = orig_unit  # type: ignore[method-assign]
            model.unit_pool.prepare_packed_step_cache = orig_pack  # type: ignore[method-assign]
            if model.mtp_head is not None and orig_mtp is not None:
                model.mtp_head.compute_loss = orig_mtp  # type: ignore[method-assign]
            for h in hooks:
                h.remove()
        accounted = sum(timings.values())
        breakdown = {
            "hook_fwd_ms": round(total_hook_ms, 2),
            "prelude_ms": round(timings["prelude"], 2),
            "pack_cache_ms": round(timings["pack_cache"], 2),
            "seq_ops_ms": round(timings["seq_ops"], 2),
            "unit_pool_ms": round(timings["unit_pool"], 2),
            "coda_ms": round(timings["coda"], 2),
            "mtp_ms": round(timings["mtp"], 2),
            "other_emb_lm_ms": round(max(0.0, total_hook_ms - accounted), 2),
        }

    tokens_per_iter = batch_size * seq_len
    tok_per_sec = (tokens_per_iter * max(1, iters)) / max(1e-9, total_s)
    peak_gib = (torch.cuda.max_memory_allocated(device) / float(1 << 30)) if device.type == "cuda" else 0.0

    # Conservative 22h/day effective wall time, 0.85 multi-GPU DDP efficiency
    def _days(tokens_b: float, n_gpus: int, eff: float = 0.85) -> float:
        daily_toks = tok_per_sec * n_gpus * eff * 22.0 * 3600.0
        return round((tokens_b * 1e9) / max(1.0, daily_toks), 2)

    del opt, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "preset": preset,
        "backend": backend,
        "anatomy_passed": bool(anat["passed"]),
        "total_params_m": round(int(rep["total_params"]) / 1e6, 2),
        "active_compute_params_m": round(int(rep["active_compute_params"]) / 1e6, 2),
        "batch_x_seq": f"{batch_size}x{seq_len}",
        "grad_ckpt": bool(grad_ckpt),
        "tokens_per_sec_1gpu": round(tok_per_sec, 1),
        "fwd_ms": round(1000.0 * fwd_s / max(1, iters), 2),
        "bwd_ms": round(1000.0 * bwd_s / max(1, iters), 2),
        "opt_ms": round(1000.0 * step_s / max(1, iters), 2),
        "peak_vram_gib": round(peak_gib, 2),
        "fwd_breakdown_ms": breakdown,
        "est_days_30b_2gpu": _days(30.0, 2),
        "est_days_100b_2gpu": _days(100.0, 2),
        "est_days_100b_4gpu": _days(100.0, 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Profile Adhara-SRG presets and CUDA kernel backends")
    parser.add_argument("--presets", nargs="+", default=["verify_0.1b", "srg_v4_0.5b", "srg_v4_1.5b"])
    parser.add_argument("--backends", nargs="+", default=["auto", "pytorch"], choices=list(KERNEL_BACKENDS))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    dev = resolve_device(args.device)
    caps = backend_capabilities(dev)
    results: list[dict[str, Any]] = []
    for preset in args.presets:
        for backend in args.backends:
            try:
                row = profile_one(
                    preset,
                    backend=backend,
                    device_str=args.device,
                    dtype_str=args.dtype,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    warmup=args.warmup,
                    iters=args.iters,
                    grad_ckpt=not args.no_grad_ckpt,
                )
            except Exception as exc:
                row = {"preset": preset, "backend": backend, "error": f"{type(exc).__name__}: {exc}"}
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    payload = {"capabilities": caps, "results": results}
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
