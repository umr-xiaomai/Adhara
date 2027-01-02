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
from torch.utils.flop_counter import FlopCounterMode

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
from adhara_core.trainer import _build_param_groups


SCALE_SPECS: dict[str, dict[str, Any]] = {
    # All Dense and LayeredMoE controls are sized via PyTorch FlopCounterMode so
    # srg_v44_static executes <= Dense and <= MoE forward FLOPs (zero unfair FLOPs advantage).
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
        "dense_layers": 12,
        "dense_ff_dim": 448,
        "moe_layers": 12,
        "moe_experts": 32,
        "moe_rank": 16,
        "moe_top_k": 28,
        "moe_sparse_experts": 16,
        "moe_sparse_rank": 224,
        "moe_sparse_top_k": 2,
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
        "dense_layers": 20,
        "dense_ff_dim": 1536,
        "moe_layers": 20,
        "moe_experts": 28,
        "moe_rank": 64,
        "moe_top_k": 24,
        "moe_sparse_experts": 16,
        "moe_sparse_rank": 768,
        "moe_sparse_top_k": 2,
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
        "dense_layers": 28,
        "dense_ff_dim": 3072,
        "moe_layers": 28,
        "moe_experts": 32,
        "moe_rank": 128,
        "moe_top_k": 24,
        "moe_sparse_experts": 16,
        "moe_sparse_rank": 1536,
        "moe_sparse_top_k": 2,
    },
}

PRIMARY_ARMS: tuple[str, ...] = ("dense_transformer", "layered_moe", "srg_v44_static", "srg_v44_sse")
ABLATION_ARMS: tuple[str, ...] = (
    "layered_moe_sparse",
    "ablate_attn_res",
    "ablate_step_cond",
    "ablate_seq_1a1d",
    "ablate_no_sandwich",
    "srg_v44_pure_matched",
    "add_mtp",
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
    # Keep primary 4-arm comparison strictly pure next-token CE (matching Dense & MoE);
    # measure MTP lookahead separately in the ``add_mtp`` ablation arm.
    mtp_steps = 0
    init_pages = int(spec["sse_start_pages"]) if arm == "srg_v44_sse" else int(spec["init_pages"])

    if arm == "srg_v44_static" or arm == "srg_v44_sse":
        pass
    elif arm == "ablate_attn_res":
        attn_res = False
    elif arm == "ablate_step_cond":
        step_cond = False
    elif arm == "ablate_seq_1a1d":
        n_attn, n_delta, top_k_seq = 1, 1, 1
    elif arm == "ablate_no_sandwich":
        core = prelude + core + coda
        prelude, coda = 0, 0
    elif arm == "srg_v44_pure_matched":
        # Strictly FLOPs-matched pure layerless SRG (0+core+half_sandwich+0 <= Dense FLOPs)
        core = core + max(1, (prelude + coda) // 2)
        prelude, coda = 0, 0
    elif arm == "add_mtp":
        mtp_steps = 1
    else:
        raise ValueError(f"unknown M2 arm: {arm!r}")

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
        z_loss_weight=0.0,
        mtp_steps=mtp_steps,
        mtp_loss_weight=0.3 if mtp_steps > 0 else 0.0,
        rope_partial_factor=0.5,
        attn_v_norm=True,
        fast_dispatch=True,
        sparse_seq_dispatch=True,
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

    if arm in ("layered_moe", "layered_moe_sparse"):
        is_sparse = arm == "layered_moe_sparse"
        n_exp = int(spec["moe_sparse_experts"] if is_sparse else spec["moe_experts"])
        e_rank = int(spec["moe_sparse_rank"] if is_sparse else spec["moe_rank"])
        e_topk = int(spec["moe_sparse_top_k"] if is_sparse else spec["moe_top_k"])
        model = BaselineLayeredMoE(
            vocab_size=vocab_size,
            d_model=int(spec["d_model"]),
            n_layers=int(spec["moe_layers"]),
            n_heads=int(spec["n_heads"]),
            experts_per_layer=n_exp,
            expert_rank=e_rank,
            top_k=e_topk,
        )
        total = model.parameter_count()
        d = int(spec["d_model"])
        inactive_experts = max(0, n_exp - e_topk)
        inactive_ffn = int(spec["moe_layers"]) * inactive_experts * (3 * d * e_rank)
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
    val_packed_dir: Path | None,
    corpus_path: Path | None,
    vocab_size: int,
    seq_len: int,
    batch_size: int,
    n_train_batches: int,
    n_val_batches: int,
    seed: int,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
    span = seq_len + 1

    if packed_dir is not None:
        shard_paths = sorted(packed_dir.glob("*.u16.bin")) or sorted(packed_dir.glob("*.bin"))
        if not shard_paths:
            raise FileNotFoundError(f"no .u16.bin or .bin shards found in {packed_dir}")
        train_shards = TokenShards(shard_paths)
        if val_packed_dir is not None:
            val_paths = sorted(val_packed_dir.glob("*.u16.bin")) or sorted(val_packed_dir.glob("*.bin"))
            if not val_paths:
                raise FileNotFoundError(f"no .u16.bin or .bin shards found in {val_packed_dir}")
            if any(a.resolve() == b.resolve() for a in shard_paths for b in val_paths):
                raise ValueError("--packed-dir and --val-packed-dir must contain disjoint shard files")
            val_shards = TokenShards(val_paths)
            train_batches = [train_shards.batch(batch_size, seq_len, "cpu") for _ in range(n_train_batches)]
            val_batches = [val_shards.batch(batch_size, seq_len, "cpu") for _ in range(n_val_batches)]
            return train_batches, val_batches

        total_tokens = sum(train_shards.sizes)
        # Reserve one full (seq_len + 1) gap between train and val when sharing one shard directory
        # so the last training target token is never shared with the first validation input token.
        gap_batches = 1
        needed_tokens = (n_train_batches + gap_batches + n_val_batches) * batch_size * seq_len + 1
        if total_tokens < needed_tokens:
            raise ValueError(
                f"packed_dir has {total_tokens:,} tokens, fewer than the {needed_tokens:,} needed for "
                f"disjoint train ({n_train_batches} batches) + val ({n_val_batches} batches) without wrap-around; "
                f"supply a separate --val-packed-dir or larger shard set"
            )
        train_batches = [train_shards.batch(batch_size, seq_len, "cpu") for _ in range(n_train_batches)]
        _ = train_shards.batch(batch_size, seq_len, "cpu")
        val_batches = [train_shards.batch(batch_size, seq_len, "cpu") for _ in range(n_val_batches)]
        return train_batches, val_batches

    if corpus_path is not None:
        if not corpus_path.is_file():
            raise FileNotFoundError(f"--corpus file not found: {corpus_path}")
        tok = ByteBPETokenizer(regex_version="v2")
        raw = corpus_path.read_text(encoding="utf-8", errors="ignore")
        ids = [BOS_ID] + [int(t) % vocab_size for t in tok.encode(raw, allow_special=False)]
        min_needed = span * batch_size * 8
        if len(ids) < min_needed:
            raise ValueError(
                f"corpus has only {len(ids)} tokens (need >= {min_needed} for a leak-free disjoint train/val split)"
            )
        arr = torch.tensor(ids, dtype=torch.long)
    else:
        # Deterministic structured synthetic language stream with <BOS> boundaries for reproducible smoke runs.
        gen = torch.Generator().manual_seed(seed)
        n_tok = max(span * batch_size * (n_train_batches + n_val_batches + 4), 16384)
        arr = torch.randint(8, vocab_size, (n_tok,), generator=gen, dtype=torch.long)
        arr[:: max(16, seq_len // 2)] = BOS_ID

    # Strict disjoint chronological split (zero train/val overlap).
    val_min = max(span + 2, int(arr.numel() * 0.15))
    split_cut = arr.numel() - val_min
    if split_cut < span + 2:
        raise ValueError("token stream too short for disjoint train/val split")
    train_arr = arr[:split_cut]
    val_arr = arr[split_cut:]

    def _sample_from(source: torch.Tensor, count: int, g_seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        max_pos = max(1, source.numel() - span)
        g = torch.Generator().manual_seed(g_seed)
        batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(count):
            xs, ys = [], []
            for _b in range(batch_size):
                pos = int(torch.randint(0, max_pos, (1,), generator=g).item())
                seg = source[pos : pos + span]
                x_s = seg[:-1]
                y_s = seg[1:].clone()
                y_s[y_s == BOS_ID] = -100
                xs.append(x_s)
                ys.append(y_s)
            batches.append((torch.stack(xs, dim=0), torch.stack(ys, dim=0)))
        return batches

    return _sample_from(train_arr, n_train_batches, seed + 101), _sample_from(val_arr, n_val_batches, seed + 202)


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
        if n_tok > 0:
            total_loss += float(ce.detach().float().item()) * n_tok
            total_tokens += n_tok
    if total_tokens == 0:
        raise ValueError("evaluate_ce: zero valid supervised tokens in validation batches")
    mean_ce = total_loss / float(total_tokens)
    return mean_ce, math.exp(min(20.0, mean_ce))


def _analytical_flops_ledger(
    model: nn.Module,
    *,
    seq_len: int,
    grad_ckpt: bool = False,
) -> dict[str, float]:
    """Explicit analytical FLOPs breakdown (bsz=1) including causal SDPA and DeltaNet state updates.

    Provides an operator-transparent ledger alongside ``FlopCounterMode`` so causal attention
    matrix multiplications (``QK^T`` + ``AV``) and recurrent state updates are never omitted.
    """
    t = int(seq_len)
    if isinstance(model, BaselineDenseTransformer):
        d = int(model.tok_emb.embedding_dim)
        v = int(model.vocab_size)
        n_layers = len(model.layers)
        ff = int(model.layers[0].mlp.up.out_features)
        lin_per_tok = 2 * (n_layers * (4 * d * d + 3 * d * ff) + d * v)
        lin_flops = t * lin_per_tok
        # Causal triangle has T*(T+1)/2 pairs; QK^T + AV = 2 matmuls * 2 FLOPs/MAC * d.
        sdpa_flops = n_layers * 2 * t * (t + 1) * d
        delta_flops = 0
    elif isinstance(model, BaselineLayeredMoE):
        d = int(model.tok_emb.embedding_dim)
        v = int(model.vocab_size)
        n_layers = len(model.layers)
        mlp0 = model.layers[0].mlp
        n_exp = int(mlp0.n_experts)
        e_rank = int(mlp0.U.shape[1])
        top_k = int(mlp0.top_k)
        lin_per_tok = 2 * (n_layers * (4 * d * d + d * n_exp + top_k * 3 * d * e_rank) + d * v)
        lin_flops = t * lin_per_tok
        sdpa_flops = n_layers * 2 * t * (t + 1) * d
        delta_flops = 0
    elif isinstance(model, AdharaSRG):
        cfg = model.config
        d = int(cfg.d_model)
        dr = int(cfg.d_routing)
        dkv = int(cfg.d_kv_latent)
        v = int(cfg.vocab_size)
        n_steps = int(cfg.n_steps)
        fixed_ops = list(model.prelude_ops or ()) + list(model.coda_ops or ())
        n_fixed_attn = sum(1 for op in fixed_ops if op.use_attn)
        n_fixed_delta = len(fixed_ops) - n_fixed_attn

        # Fixed sandwich ops: Delta includes QKV (3d^2) + g_proj (d^2) + o_proj (d^2) + beta/a (2dH) = 5d^2 + 2dH.
        fixed_lin = 0
        for op in fixed_ops:
            fixed_lin += 3 * d * int(cfg.residual_ff_dim)
            if op.use_attn:
                fixed_lin += d * dkv + d * d + 2 * dkv * d + d * d
            else:
                fixed_lin += 5 * d * d + 2 * d * int(cfg.delta_heads)

        attn_op_lin = d * d + 2 * dkv * d + d * d + d * dr
        delta_op_lin = 5 * d * d + 2 * d * int(cfg.delta_heads) + d * dr
        n_a = int(cfg.n_attn_ops)
        n_d = int(cfg.n_delta_ops)
        total_seq = max(1, n_a + n_d)
        avg_seq_lin = (n_a * attn_op_lin + n_d * delta_op_lin) / float(total_seq)
        # Executed dense-group seq-op cost when fast_dispatch runs all n_attn + n_delta ops in parallel.
        exec_seq_lin = (n_a * attn_op_lin + n_d * delta_op_lin) if cfg.fast_dispatch else (int(cfg.top_k_seq_ops) * avg_seq_lin)

        shared_per_step = (
            d * dkv
            + dr * total_seq
            + dr * model.unit_pool.total_slots
            + model.unit_pool.top_k * (3 * d * int(cfg.unit_rank) + dr * int(cfg.unit_rank))
            + 3 * d * int(cfg.residual_ff_dim)
        )
        # Input injection runs strictly on step_idx > 0 (n_steps - 1 times).
        inj_lin = max(0, n_steps - 1) * d * d if model.input_inj_proj is not None else 0
        # Training MTP head cost per stage j=1..mtp_steps uses exact shifted length max(0, T - j).
        mtp_steps = len(model.mtp_head.mtp_stages) if model.mtp_head is not None else 0
        mtp_stage_lin = 2 * d * d + 3 * d * int(cfg.residual_ff_dim) + d * dkv + d * d + 2 * dkv * d + d * d + d * v
        mtp_train_fwd_flops = 0
        for j in range(1, mtp_steps + 1):
            t_j = max(0, t - j)
            if t_j > 0:
                mtp_train_fwd_flops += t_j * (2 * mtp_stage_lin) + 2 * t_j * (t_j + 1) * d

        alg_lin_per_tok = 2 * (d * dr + fixed_lin + n_steps * (shared_per_step + int(cfg.top_k_seq_ops) * avg_seq_lin) + inj_lin + d * v)
        exec_lin_per_tok = 2 * (d * dr + fixed_lin + n_steps * (shared_per_step + exec_seq_lin) + inj_lin + d * v)
        lin_flops = t * alg_lin_per_tok
        exec_lin_flops = t * exec_lin_per_tok

        exp_attn_per_step = float(cfg.top_k_seq_ops) * float(n_a) / float(total_seq)
        exp_delta_per_step = float(cfg.top_k_seq_ops) * float(n_d) / float(total_seq)
        exec_attn_per_step = float(n_a) if cfg.fast_dispatch else exp_attn_per_step
        exec_delta_per_step = float(n_d) if cfg.fast_dispatch else exp_delta_per_step

        sdpa_flops = int(round((n_fixed_attn + n_steps * exp_attn_per_step) * 2 * t * (t + 1) * d))
        exec_sdpa_flops = int(round((n_fixed_attn + n_steps * exec_attn_per_step) * 2 * t * (t + 1) * d))
        delta_hd = max(1, d // max(1, int(cfg.delta_heads)))
        delta_flops = int(round((n_fixed_delta + n_steps * exp_delta_per_step) * t * int(cfg.delta_heads) * 6 * delta_hd * delta_hd))
        exec_delta_flops = int(round((n_fixed_delta + n_steps * exec_delta_per_step) * t * int(cfg.delta_heads) * 6 * delta_hd * delta_hd))
        total_fwd = lin_flops + sdpa_flops + delta_flops
        total_exec_fwd = exec_lin_flops + exec_sdpa_flops + exec_delta_flops
        train_mult = 4.0 if grad_ckpt else 3.0
        return {
            "linear_fwd_gflops": round(lin_flops / 1e9, 4),
            "sdpa_causal_fwd_gflops": round(sdpa_flops / 1e9, 4),
            "delta_recurrence_fwd_gflops": round(delta_flops / 1e9, 4),
            "total_analytical_fwd_gflops": round(total_fwd / 1e9, 4),
            "executed_dense_seq_fwd_gflops": round(total_exec_fwd / 1e9, 4),
            "mtp_extra_fwd_gflops": round(mtp_train_fwd_flops / 1e9, 4),
            "est_train_gflops": round(((total_exec_fwd + mtp_train_fwd_flops) * train_mult) / 1e9, 4),
        }
    else:
        lin_flops = sdpa_flops = delta_flops = 0

    total_fwd = lin_flops + sdpa_flops + delta_flops
    train_mult = 4.0 if grad_ckpt else 3.0
    return {
        "linear_fwd_gflops": round(lin_flops / 1e9, 4),
        "sdpa_causal_fwd_gflops": round(sdpa_flops / 1e9, 4),
        "delta_recurrence_fwd_gflops": round(delta_flops / 1e9, 4),
        "total_analytical_fwd_gflops": round(total_fwd / 1e9, 4),
        "est_train_gflops": round((total_fwd * train_mult) / 1e9, 4),
    }


def _profile_arm_gflops(
    model: nn.Module,
    sample_batch: tuple[torch.Tensor, torch.Tensor],
    *,
    device: torch.device,
) -> tuple[float, float]:
    """Measure exact eval-forward and train-step GFLOPs on CPU unfused PyTorch via FlopCounterMode.

    Running on CPU with unfused PyTorch prevents custom Triton/FLA kernels from hiding matmul
    FLOPs from ``FlopCounterMode`` and avoids slow FP32 kernel recompilation on CUDA.
    """
    del device
    import copy

    cpu_model = copy.deepcopy(model).to(device="cpu", dtype=torch.float32)
    if isinstance(cpu_model, AdharaSRG):
        cpu_model.gradient_checkpointing = False
    x0 = sample_batch[0][:1].to(device="cpu", dtype=torch.long)
    y0 = sample_batch[1][:1].to(device="cpu", dtype=torch.long)
    cpu_model.zero_grad(set_to_none=True)
    cpu_model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc_eval:
        if isinstance(cpu_model, AdharaSRG):
            _ = cpu_model(x0, update_stats=False, return_logits=True)
        else:
            _ = cpu_model(x0)
    eval_gflops = float(fc_eval.get_total_flops()) / 1e9

    cpu_model.train()
    with FlopCounterMode(display=False) as fc_train:
        if isinstance(cpu_model, AdharaSRG):
            out = cpu_model(x0, targets=y0, update_stats=False, return_logits=False)
        else:
            out = cpu_model(x0, targets=y0)
        out["loss"].backward()
    train_gflops = float(fc_train.get_total_flops()) / 1e9
    del cpu_model
    return round(eval_gflops, 4), round(train_gflops, 4)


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

    opt = torch.optim.AdamW(_build_param_groups(model, 0.1), lr=lr, betas=(0.9, 0.95))
    ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else nullcontext()

    sse_step = max(2, steps // 2) if arm == "srg_v44_sse" else -1
    sse_events: list[dict[str, Any]] = []
    tokens_seen = 0
    effective_supervised_tokens = 0
    sse_eval_s = 0.0
    sse_growth_s = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    model.train()
    for step in range(steps):
        if step == sse_step and isinstance(model, AdharaSRG):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_ev0 = time.perf_counter()
            pre_ce, pre_ppl = evaluate_ce(model, val_batches, device=device, use_bf16=use_bf16)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_gr0 = time.perf_counter()
            split_budget = max(4, model.config.page_size // 2)
            ev = model.unit_pool.grow_page(n_split=split_budget, epsilon=model.config.split_epsilon)
            cur_lr = _wsd_lr(step, steps, lr)
            opt = sync_optimizer_after_expansion(opt, model, device=device, lr=cur_lr, weight_decay=0.1)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_gr1 = time.perf_counter()
            post_ce, post_ppl = evaluate_ce(model, val_batches, device=device, use_bf16=use_bf16)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_ev1 = time.perf_counter()
            sse_growth_s += t_gr1 - t_gr0
            sse_eval_s += (t_gr0 - t_ev0) + (t_ev1 - t_gr1)
            sse_events.append(
                {
                    "step": step,
                    "splits": int(ev.get("split_count", 0)),
                    "pages_after": int(ev.get("num_pages", model.unit_pool.num_pages)),
                    "pre_ppl": round(pre_ppl, 4),
                    "post_ppl": round(post_ppl, 4),
                    "delta_ppl": round(post_ppl - pre_ppl, 4),
                    "growth_sec": round(t_gr1 - t_gr0, 4),
                }
            )
            model.train()

        cur_lr = _wsd_lr(step, steps, lr)
        for grp in opt.param_groups:
            grp["lr"] = cur_lr

        x, y = train_batches[step % len(train_batches)]
        x_d = x.to(device=device, dtype=torch.long)
        y_d = y.to(device=device, dtype=torch.long)
        n_sup = int((y_d != -100).sum().item())
        tokens_seen += int(x_d.numel())
        if n_sup == 0:
            continue
        effective_supervised_tokens += n_sup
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
        if isinstance(model, AdharaSRG):
            if model.gradient_checkpointing:
                model._flush_pending_ckpt_stats()
            model.unit_pool.step_pair_unbinding()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_wall_s = max(1e-6, time.perf_counter() - t0)
    # Exclude only diagnostic pre/post eval probes from net training throughput; keep real SSE growth in e2e & net.
    elapsed = max(1e-6, total_wall_s - sse_eval_s)
    # Capture training peak VRAM BEFORE deepcopy/CPU FLOP profiling so profiling clones never inflate it.
    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated(device)) / float(1024**3) if device.type == "cuda" else 0.0
    )
    val_ce, val_ppl = evaluate_ce(model, val_batches, device=device, use_bf16=use_bf16)
    val_eff_tokens = int(sum(int((yb != -100).sum().item()) for _, yb in val_batches))
    eval_gflops, train_gflops = _profile_arm_gflops(model, val_batches[0], device=device)
    analytical_flops = _analytical_flops_ledger(
        model,
        seq_len=int(val_batches[0][0].shape[1]),
        grad_ckpt=bool(grad_ckpt and isinstance(model, AdharaSRG)),
    )
    final_total = (
        int(model.parameter_report()["total_params"])
        if isinstance(model, AdharaSRG)
        else int(model.parameter_count())
    )
    return {
        "arm": arm,
        "scale": scale,
        "lr": float(lr),
        "grad_ckpt": bool(grad_ckpt and isinstance(model, AdharaSRG)),
        "z_loss_weight": float(model.config.z_loss_weight) if isinstance(model, AdharaSRG) else 0.0,
        "init_total_params": param_info["total_params"],
        "final_total_params": final_total,
        "active_params_est": param_info["active_params_est"],
        "eval_fwd_gflops": eval_gflops,
        "train_step_gflops": train_gflops,
        "analytical_flops": analytical_flops,
        "anatomy_passed": anatomy_ok,
        "steps": steps,
        "tokens_seen": tokens_seen,
        "effective_supervised_tokens": effective_supervised_tokens,
        "val_effective_tokens": val_eff_tokens,
        "elapsed_s": round(elapsed, 3),
        "total_wall_s": round(total_wall_s, 3),
        "sse_growth_s": round(sse_growth_s, 4),
        "sse_eval_s": round(sse_eval_s, 4),
        "tok_per_sec": round(tokens_seen / elapsed, 2),
        "e2e_tok_per_sec": round(tokens_seen / total_wall_s, 2),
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
        "| Arm | Init -> Final Params | Active Est. | Eval GFLOPs | Train GFLOPs | Tok/s | Peak GiB | Val CE | Val PPL | ΔPPL vs Dense | ΔPPL vs MoE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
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
            f"| {r['active_params_est']:,} | {r['eval_fwd_gflops']:.3f} | {r['train_step_gflops']:.3f} "
            f"| {r['tok_per_sec']:,.1f} | {r['peak_vram_gib']:.2f} "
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
        val_packed_dir=args.val_packed_dir,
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
    parser.add_argument("--packed-dir", type=Path, default=None, help="Directory of uint16 packed TokenShards (train)")
    parser.add_argument("--val-packed-dir", type=Path, default=None, help="Optional separate directory of validation TokenShards")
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
