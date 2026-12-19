"""Adhara2.5 Hardware Benchmark Suite (CUDA / Ascend NPU / CPU).

Measures 4 concrete engineering claims on real hardware:
1. O(L) vs O(L^2) context-length scaling (1K -> 64K): latency & peak VRAM of
   Adhara2 (3:1 GQA + Titans) vs Adhara2.5 (7:1 Gated DeltaNet + Block-Sparse GQA).
2. Fused 3-GEMM micro-expert scaling (0 -> 32 experts): latency overhead vs old loop.
3. Incremental _SleepSnapshot RAM reduction (full_backbone vs incremental_experts).
4. Context-Dropout fast-weight awakening: synthetic associative recall with attention KV
   hard-evicted between prefix write and suffix query.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neural.config import NeuralBrainConfig
from neural.device_utils import autocast_context, resolve_device
from neural.model import AdharaNeuralBrain
from neural.sleep_guard import _SleepSnapshot


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "npu":
        torch.npu.synchronize()


def _reset_peak(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_mib(device: torch.device) -> float:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
    return 0.0


def bench_context_scaling(device: torch.device, dtype: torch.dtype, lengths: list[int]) -> list[dict[str, Any]]:
    """Compare matched-width 8-layer Adhara2 vs Adhara2.5 across long sequence lengths."""
    results: list[dict[str, Any]] = []
    # Matched 8-layer, d_model=512 configurations (~45M params each)
    cfg_v2 = NeuralBrainConfig(
        preset="mini",
        arch_version="adhara2",
        vocab_size=16384,
        d_model=512,
        n_heads=8,
        n_kv_heads=2,
        n_layers=8,
        max_seq_len=max(lengths),
        rope_theta=1000000.0,
        local_window_size=512,
        global_attn_every=4,
        memory_dim=256,
        memory_hidden=512,
        memory_chunk_size=64,
    )
    cfg_v25 = NeuralBrainConfig(
        preset="adhara25_sandbox",
        arch_version="adhara2.5",
        vocab_size=16384,
        d_model=512,
        n_heads=8,
        n_kv_heads=2,
        n_layers=8,
        max_seq_len=max(lengths),
        rope_theta=1000000.0,
        local_window_size=512,
        linear_attn_ratio=7,
        delta_n_heads=8,
        delta_head_dim=64,
        delta_chunk_size=64,
        delta_conv_kernel=4,
        sparse_attn_block_size=64,
        sparse_attn_top_k=8,
        semantic_head_dim=128,
        memory_dim=256,
        memory_hidden=512,
        memory_chunk_size=64,
    )

    for name, cfg in [("adhara2_v101", cfg_v2), ("adhara2.5_linear", cfg_v25)]:
        _reset_peak(device)
        model = AdharaNeuralBrain(cfg).to(device=device, dtype=dtype).eval()
        for seq_len in lengths:
            _reset_peak(device)
            row: dict[str, Any] = {"model": name, "seq_len": seq_len}
            try:
                x = torch.randint(8, cfg.vocab_size, (1, seq_len), device=device, dtype=torch.long)
                with torch.no_grad(), autocast_context(device, dtype if device.type == "cuda" else None):
                    # Warmup
                    _ = model(x, use_live_memory=False, isolate_documents=False)
                    _sync(device)
                    t0 = time.perf_counter()
                    iters = 3 if seq_len <= 16384 else 2
                    for _ in range(iters):
                        _ = model(x, use_live_memory=False, isolate_documents=False)
                    _sync(device)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters
                row["ms"] = round(elapsed_ms, 2)
                row["tok_per_s"] = round(seq_len / (elapsed_ms / 1000.0), 1)
                row["peak_vram_mib"] = _peak_mib(device)
                row["status"] = "ok"
            except RuntimeError as exc:
                row["status"] = f"OOM: {str(exc).splitlines()[0][:80]}"
                row["ms"] = None
                row["tok_per_s"] = None
                row["peak_vram_mib"] = _peak_mib(device)
            results.append(row)
        del model
        _reset_peak(device)
    return results


def bench_fused_experts(device: torch.device, dtype: torch.dtype) -> list[dict[str, Any]]:
    """Measure fused 3-GEMM micro-expert inference latency from 0 -> 32 experts."""
    cfg = NeuralBrainConfig.from_preset("adhara25_sandbox", vocab_size=8192, max_seq_len=512)
    model = AdharaNeuralBrain(cfg).to(device=device, dtype=dtype).eval()
    x = torch.randint(8, cfg.vocab_size, (1, 128), device=device, dtype=torch.long)
    rows: list[dict[str, Any]] = []

    for target_e in [0, 8, 16, 32]:
        while len(model.blocks[-1].ffn.micro_experts) < target_e:
            model.grow_micro_experts(rank=8, label=f"exp_{len(model.blocks[-1].ffn.micro_experts)}", freeze_existing=True)
        with torch.no_grad(), autocast_context(device, dtype if device.type == "cuda" else None):
            _ = model(x, use_live_memory=False)
            _sync(device)
            t0 = time.perf_counter()
            iters = 10
            for _ in range(iters):
                _ = model(x, use_live_memory=False)
            _sync(device)
            ms = (time.perf_counter() - t0) * 1000.0 / iters
        rows.append({"experts_per_upper_layer": target_e, "ms": round(ms, 2)})

    del model
    _reset_peak(device)
    return rows


def bench_incremental_snapshot() -> dict[str, Any]:
    """Measure RAM reduction of incremental_experts vs full_backbone snapshot on Adhara2.5-0.5B."""
    cfg = NeuralBrainConfig.from_preset("adhara25_0.5b")
    model = AdharaNeuralBrain(cfg)
    model.grow_micro_experts(rank=16, label="user_style", freeze_existing=True)
    full_snap = _SleepSnapshot(model, trainable_only=False)
    inc_snap = _SleepSnapshot(model, trainable_only=True, include_live_buffers=False)
    ratio = inc_snap.snapshot_bytes / max(1, full_snap.snapshot_bytes)
    out = {
        "preset": "adhara25_0.5b",
        "slow_params": model.parameter_summary()["slow_backbone_params"],
        "full_snapshot_mib": round(full_snap.snapshot_bytes / (1024 * 1024), 2),
        "incremental_snapshot_mib": round(inc_snap.snapshot_bytes / (1024 * 1024), 2),
        "ram_reduction_pct": round((1.0 - ratio) * 100.0, 2),
    }
    del full_snap, inc_snap, model
    gc.collect()
    return out


def bench_context_dropout_recall(device: torch.device) -> dict[str, Any]:
    """Synthetic no-context recall task: write 4 random key->val pairs in prefix, evict KV, query in suffix."""
    torch.manual_seed(42)
    vocab = 320
    key_lo, key_hi = 16, 48
    val_lo, val_hi = 48, 112
    sep_tok, qry_tok = 10, 11

    def _make_batch(bsz: int, n_pairs: int = 4) -> tuple[torch.Tensor, torch.Tensor, int]:
        xs, ys = [], []
        for _ in range(bsz):
            keys = torch.randperm(key_hi - key_lo)[:n_pairs] + key_lo
            vals = torch.randint(val_lo, val_hi, (n_pairs,))
            # Prefix: [k0, v0, sep, k1, v1, sep, ...] (length = 3 * n_pairs = 12)
            pref: list[int] = []
            for k_i, v_i in zip(keys.tolist(), vals.tolist()):
                pref.extend([k_i, v_i, sep_tok])
            # Suffix (after attention KV eviction!): [qry, k_j, v_j] for shuffled queries
            order = torch.randperm(n_pairs)
            suff: list[int] = []
            for idx in order.tolist():
                suff.extend([qry_tok, int(keys[idx]), int(vals[idx])])
            seq = pref + suff
            xs.append(seq[:-1])
            ys.append(seq[1:])
        return (
            torch.tensor(xs, dtype=torch.long, device=device),
            torch.tensor(ys, dtype=torch.long, device=device),
            3 * n_pairs,
        )

    cfg = NeuralBrainConfig.from_preset(
        "adhara25_tiny",
        vocab_size=vocab,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        n_layers=4,
        linear_attn_ratio=3,
        delta_chunk_size=16,
        affect_dim=0,
        semantic_head_dim=0,
    )
    model = AdharaNeuralBrain(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    @torch.no_grad()
    def _eval_no_ctx_acc() -> float:
        model.eval()
        x_ev, y_ev, s_idx = _make_batch(64)
        out = model.forward_context_dropout(x_ev, targets=y_ev, split_idx=s_idx)
        # Value positions inside suffix are indices 1, 4, 7, 10 (predicting v_j given [qry, k_j])
        logits = out["logits"]
        val_pos = torch.arange(1, logits.shape[1], 3, device=device)
        preds = logits[:, val_pos, :].argmax(dim=-1)
        gold = y_ev[:, s_idx:][:, val_pos]
        model.train()
        return float((preds == gold).float().mean().item())

    acc_before = _eval_no_ctx_acc()
    t0 = time.perf_counter()
    train_steps = 500
    for _ in range(train_steps):
        x_tr, y_tr, s_idx = _make_batch(64)
        opt.zero_grad(set_to_none=True)
        out = model.forward_context_dropout(x_tr, targets=y_tr, split_idx=s_idx)
        logits = out["logits"]
        val_pos = torch.arange(1, logits.shape[1], 3, device=device)
        gold = y_tr[:, s_idx:][:, val_pos]
        loss = F.cross_entropy(logits[:, val_pos, :].reshape(-1, vocab), gold.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    elapsed_s = round(time.perf_counter() - t0, 2)
    acc_after = _eval_no_ctx_acc()
    del model
    _reset_peak(device)
    return {
        "chance_acc": round(1.0 / (val_hi - val_lo), 4),
        "no_ctx_recall_before": round(acc_before, 4),
        "no_ctx_recall_after": round(acc_after, 4),
        "train_steps": train_steps,
        "elapsed_s": elapsed_s,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark Adhara2.5 linear scaling, fused experts, snapshot, and recall.")
    p.add_argument("--device", default="auto")
    p.add_argument("--lengths", nargs="+", type=int, default=[1024, 4096, 8192, 16384, 32768])
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    device = resolve_device(args.device)
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    report: dict[str, Any] = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dtype": str(dtype),
        "context_scaling": bench_context_scaling(device, dtype, args.lengths),
        "fused_micro_experts": bench_fused_experts(device, dtype),
        "incremental_snapshot": bench_incremental_snapshot(),
        "context_dropout_recall": bench_context_dropout_recall(device),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out_json:
        Path(args.out_json).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
