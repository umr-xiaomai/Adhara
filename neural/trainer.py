"""Pure Post-Natal Scratch Trainer for Project Adhara v4.0.

Starts from 100% random scratch weights (zero pretrained base model) or seamlessly
resumes growing an existing v4.0 soul on new post-natal corpora.

Features:
- Multi-core parallel corpus tokenization with uint16/int32 numpy memmap cache
- Automatic train/validation split tracking true generalization loss
- CUDA bf16/fp16 mixed precision, TF32, Flash SDPA, gradient checkpointing, cosine LR
- Live JSON progress telemetry (train_status.json) and periodic sample generation

Usage example (RTX 3080 Ti 12GB / RTX 4090 / A100 / Pro 6000):
    python -m neural.trainer \
        --corpus /workspace/adhara_corpora \
        --soul-dir /workspace/souls/adhara_v4_base \
        --preset base \
        --steps 25000 \
        --batch-size 4 \
        --grad-accum 8 \
        --seq-len 1024 \
        --grad-checkpoint
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import uuid
import random
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from .config import AI_ID, BASE_VOCAB_SIZE, BOS_ID, EOS_ID, MEM_ID, PAD_ID, PRESETS, NeuralBrainConfig
from .corpus import CorpusSample, iter_corpus_files, iter_corpus_samples
from .device_utils import (
    autocast_context,
    cleanup_distributed,
    clear_spurious_npu_overflow,
    init_distributed,
    is_accelerator,
    make_adamw_optimizer,
    make_grad_scaler,
    max_memory_allocated_mb,
    resolve_autocast_dtype,
    resolve_device,
    seed_accelerator,
)
from .model import AdharaNeuralBrain
from .sparse_modules import update_router_bias
from .tokenizer import ByteBPETokenizer

_WORKER_TOKENIZER: ByteBPETokenizer | None = None


def _init_tok_worker(tok_dict: dict[str, Any]) -> None:
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = ByteBPETokenizer.from_dict(tok_dict)


def _encode_batch_worker(batch: list[CorpusSample]) -> list[int]:
    tok = _WORKER_TOKENIZER
    assert tok is not None
    out: list[int] = []
    for sample in batch:
        ids = sample.encode(tok)
        if ids:
            out.extend(ids)
            if ids[-1] != EOS_ID:
                out.append(EOS_ID)
    return out


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def _corpus_fingerprint(paths: Sequence[str | Path], vocab_size: int, max_samples: int | None) -> str:
    h = hashlib.sha256()
    h.update(f"v={vocab_size}|max={max_samples}".encode("utf-8"))
    for p in iter_corpus_files(paths):
        st = p.stat()
        h.update(f"|{p.resolve()}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
    return h.hexdigest()[:16]


def _encode_samples_to_array(
    samples: list[CorpusSample],
    tokenizer: ByteBPETokenizer,
    *,
    num_workers: int = 1,
) -> np.ndarray:
    dtype = np.uint16 if tokenizer.vocab_size <= 65535 else np.int32
    if num_workers <= 1 or len(samples) < 2000:
        chunks: list[int] = []
        for s in samples:
            ids = s.encode(tokenizer)
            if ids:
                chunks.extend(ids)
                if ids[-1] != EOS_ID:
                    chunks.append(EOS_ID)
        return np.asarray(chunks, dtype=dtype)

    workers = min(int(num_workers), max(1, (os.cpu_count() or 1)), 32)
    batch_size = max(256, len(samples) // (workers * 4))
    batches = [samples[i : i + batch_size] for i in range(0, len(samples), batch_size)]
    tok_dict = tokenizer.to_dict()
    parts: list[np.ndarray] = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_tok_worker, initargs=(tok_dict,)) as pool:
        for encoded in pool.map(_encode_batch_worker, batches):
            if encoded:
                parts.append(np.asarray(encoded, dtype=dtype))
    return np.concatenate(parts) if parts else np.empty((0,), dtype=dtype)


def _encode_corpus_to_memmap(
    corpus_paths: Sequence[str | Path],
    tokenizer: ByteBPETokenizer,
    cache_bin: Path,
    *,
    max_samples: int | None = None,
    num_workers: int = 1,
    seed: int = 42,
    chunk_samples: int = 65_536,
    verbose: bool = True,
) -> tuple[np.ndarray, int, int, str]:
    """Stream-encode arbitrarily large corpora (multi-billion tokens) into a flat memmap .bin file.

    Keeps RAM usage bounded (<500 MB) even on 10+ GB multi-billion-token datasets.
    """
    dtype_name = "uint16" if tokenizer.vocab_size <= 65535 else "int32"
    np_dtype = np.uint16 if dtype_name == "uint16" else np.int32
    workers = min(max(1, int(num_workers)), max(1, (os.cpu_count() or 1)), 32)
    shuf_rng = random.Random(seed)
    tmp_bin = cache_bin.with_suffix(".bin.tmp")
    total_samples = 0
    total_tokens = 0

    def _encode_chunk(buf: list[CorpusSample], pool: ProcessPoolExecutor | None) -> list[np.ndarray]:
        if not buf:
            return []
        shuf_rng.shuffle(buf)
        if pool is None or len(buf) < 1000:
            flat: list[int] = []
            for s in buf:
                ids = s.encode(tokenizer)
                if ids:
                    flat.extend(ids)
                    if ids[-1] != EOS_ID:
                        flat.append(EOS_ID)
            return [np.asarray(flat, dtype=np_dtype)] if flat else []
        sub_sz = max(256, len(buf) // (workers * 4))
        batches = [buf[i : i + sub_sz] for i in range(0, len(buf), sub_sz)]
        out_parts: list[np.ndarray] = []
        for encoded in pool.map(_encode_batch_worker, batches):
            if encoded:
                out_parts.append(np.asarray(encoded, dtype=np_dtype))
        return out_parts

    pool: ProcessPoolExecutor | None = None
    try:
        if workers > 1:
            pool = ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_tok_worker,
                initargs=(tokenizer.to_dict(),),
            )
        buf: list[CorpusSample] = []
        with tmp_bin.open("wb") as fh:
            for sample in iter_corpus_samples(corpus_paths, max_samples=max_samples):
                buf.append(sample)
                total_samples += 1
                if len(buf) >= chunk_samples:
                    for arr in _encode_chunk(buf, pool):
                        fh.write(arr.tobytes())
                        total_tokens += int(arr.shape[0])
                    buf.clear()
                    if verbose and total_samples % (chunk_samples * 4) == 0:
                        print(
                            f"[Adhara v4.2] stream-encoded {total_samples:,} samples -> "
                            f"{total_tokens:,} tokens..."
                        )
            if buf:
                for arr in _encode_chunk(buf, pool):
                    fh.write(arr.tobytes())
                    total_tokens += int(arr.shape[0])
                buf.clear()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    if total_samples == 0:
        if tmp_bin.exists():
            tmp_bin.unlink()
        raise ValueError(f"no valid training samples found in {list(corpus_paths)}")
    if total_tokens < 4:
        if tmp_bin.exists():
            tmp_bin.unlink()
        raise ValueError("encoded corpus is too small for language modeling")

    os.replace(tmp_bin, cache_bin)
    mm = np.memmap(cache_bin, dtype=np_dtype, mode="r")
    return mm, total_samples, total_tokens, dtype_name


def _sample_batch_np(
    token_stream: np.ndarray,
    *,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    rng: np.random.Generator,
    affect_dim: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    stream_len = int(token_stream.shape[0])
    if stream_len < seq_len + 1:
        reps = ((seq_len + 1) // max(1, stream_len)) + 2
        token_stream = np.tile(token_stream, reps)
        stream_len = int(token_stream.shape[0])

    max_start = stream_len - seq_len - 1
    starts = rng.integers(0, max_start + 1, size=batch_size, dtype=np.int64)
    offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]
    blocks_np = token_stream[starts[:, None] + offsets].astype(np.int64, copy=False)
    blocks = torch.from_numpy(blocks_np).to(device, non_blocking=True)
    x = blocks[:, :-1]
    y = blocks[:, 1:]

    # Well-conditioned continuous latent internal state sampling (no discrete hand-labeled emotions):
    # - Legacy 4D checkpoints: [energy, boredom, valence, social_drive]
    # - v4.3 16D unlabeled latent state: smooth zero-centered continuous features in [-0.85, +0.85]
    dim = max(0, int(affect_dim))
    if dim == 0:
        affect = torch.empty((batch_size, 0), device=device, dtype=torch.float32)
    elif dim == 4:
        energy = torch.empty((batch_size, 1), device=device).uniform_(0.35, 1.0)
        boredom = torch.empty((batch_size, 1), device=device).uniform_(0.0, 0.65)
        valence = torch.empty((batch_size, 1), device=device).uniform_(-0.65, 0.65)
        social = torch.empty((batch_size, 1), device=device).uniform_(0.20, 0.90)
        affect = torch.cat([energy, boredom, valence, social], dim=-1)
    else:
        affect = torch.empty((batch_size, dim), device=device).normal_(mean=0.0, std=0.45).clamp_(-0.95, 0.95)
    return x, y, affect


def _find_mem_anchors(token_stream: np.ndarray, *, max_anchors: int = 8_000_000) -> np.ndarray:
    """Locate <MEM> token indices across the entire corpus stream with uniform strided capping."""
    n = int(token_stream.shape[0])
    if n < 8:
        return np.empty((0,), dtype=np.int64)
    chunk = 4_000_000
    parts: list[np.ndarray] = []
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        hits = np.flatnonzero(token_stream[start:end] == MEM_ID)
        if hits.size > 0:
            parts.append(hits.astype(np.int64) + start)
    if not parts:
        return np.empty((0,), dtype=np.int64)
    all_hits = np.concatenate(parts, axis=0)
    if max_anchors > 0 and int(all_hits.size) > int(max_anchors):
        sel = np.linspace(0, int(all_hits.size) - 1, int(max_anchors), dtype=np.int64)
        return all_hits[sel]
    return all_hits
    return np.concatenate(parts) if parts else np.empty((0,), dtype=np.int64)


def _sample_affect_tensor(batch_size: int, affect_dim: int, device: torch.device) -> torch.Tensor:
    dim = max(0, int(affect_dim))
    if dim == 0:
        return torch.empty((batch_size, 0), device=device, dtype=torch.float32)
    if dim == 4:
        energy = torch.empty((batch_size, 1), device=device).uniform_(0.35, 1.0)
        boredom = torch.empty((batch_size, 1), device=device).uniform_(0.0, 0.65)
        valence = torch.empty((batch_size, 1), device=device).uniform_(-0.65, 0.65)
        social = torch.empty((batch_size, 1), device=device).uniform_(0.20, 0.90)
        return torch.cat([energy, boredom, valence, social], dim=-1)
    return torch.empty((batch_size, dim), device=device).normal_(mean=0.0, std=0.45).clamp_(-0.95, 0.95)


def _sample_coconut_batch_np(
    token_stream: np.ndarray,
    mem_anchors: np.ndarray,
    *,
    batch_size: int,
    seq_len: int,
    replace_frac: float,
    device: torch.device,
    rng: np.random.Generator,
    affect_dim: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Sample <MEM>/<AI>-aligned Coconut batches with exact t -> t+1 suffix alignment.

    When the corpus contains ``<MEM>...<AI>`` reasoning spans, each prompt ends right at ``<MEM>``,
    ``round(cot_len * replace_frac)`` discrete reasoning tokens are replaced by continuous latent
    thought steps, and the answer suffix is supervised from the exact next token up through the
    first ``<EOS>`` (masking any post-``<EOS>`` tokens to ``PAD_ID``). Corpora without ``<MEM>``
    markers seamlessly fall back to mid-sequence splits with exact next-token alignment.
    """
    stream_len = int(token_stream.shape[0])
    prompt_len = max(4, min(seq_len - 4, seq_len // 2))
    ans_len = max(2, seq_len - prompt_len)
    frac = max(0.0, min(1.0, float(replace_frac)))

    if mem_anchors.size > 0 and stream_len >= seq_len + 2:
        raw_hits: list[tuple[int, int, int, int]] = []
        max_tries = max(16, batch_size * 12)
        for _ in range(max_tries):
            if len(raw_hits) >= batch_size:
                break
            m = int(mem_anchors[int(rng.integers(0, mem_anchors.size))])
            if m < 3 or m + 2 >= stream_len:
                continue
            scan_lo = max(0, m - prompt_len + 1)
            pre = token_stream[scan_lo:m]
            bos_hits = np.flatnonzero(pre == BOS_ID)
            eos_hits = np.flatnonzero(pre == EOS_ID)
            doc_start = scan_lo
            if bos_hits.size > 0:
                doc_start = max(doc_start, scan_lo + int(bos_hits[-1]))
            if eos_hits.size > 0:
                doc_start = max(doc_start, scan_lo + int(eos_hits[-1]) + 1)
            if (m - doc_start + 1) < 4:
                continue
            win_end = min(stream_len, m + 1 + max(seq_len * 2, 128))
            tail = token_stream[m + 1 : win_end]
            ai_hits = np.flatnonzero(tail == AI_ID)
            if ai_hits.size == 0:
                continue
            ai_rel = int(ai_hits[0])
            tail_eos = np.flatnonzero(tail == EOS_ID)
            if tail_eos.size > 0 and int(tail_eos[0]) < ai_rel:
                continue
            cot_len = ai_rel
            skip_cot = min(cot_len, int(round(cot_len * frac)))
            ans_start = m + 1 + skip_cot
            if ans_start + ans_len > stream_len:
                continue
            raw_hits.append((doc_start, m, ans_start, m - doc_start + 1))

        if raw_hits:
            eff_p = max(4, min(prompt_len, min(h[3] for h in raw_hits)))
            prompts: list[np.ndarray] = []
            ans_ins: list[np.ndarray] = []
            ans_tgts: list[np.ndarray] = []
            for _ds, m, ans_start, _dl in raw_hits:
                p_row = token_stream[m - eff_p + 1 : m + 1].astype(np.int64, copy=True)
                a_row = token_stream[ans_start : ans_start + ans_len].astype(np.int64, copy=True)
                t_row = a_row.copy()
                a_eos = np.flatnonzero(t_row == EOS_ID)
                if a_eos.size > 0 and int(a_eos[0]) + 1 < ans_len:
                    t_row[int(a_eos[0]) + 1 :] = PAD_ID
                prompts.append(p_row)
                ans_ins.append(a_row[:-1])
                ans_tgts.append(t_row)
            while len(prompts) < batch_size:
                idx = int(rng.integers(0, len(prompts)))
                prompts.append(prompts[idx])
                ans_ins.append(ans_ins[idx])
                ans_tgts.append(ans_tgts[idx])
            prompt_t = torch.from_numpy(np.stack(prompts, axis=0)).to(device, non_blocking=True)
            ans_in_t = torch.from_numpy(np.stack(ans_ins, axis=0)).to(device, non_blocking=True)
            ans_tgt_t = torch.from_numpy(np.stack(ans_tgts, axis=0)).to(device, non_blocking=True)
            aff = _sample_affect_tensor(batch_size, affect_dim, device)
            return prompt_t, ans_in_t, ans_tgt_t, aff, True

    x, _, aff = _sample_batch_np(
        token_stream,
        batch_size=batch_size,
        seq_len=seq_len,
        device=device,
        rng=rng,
        affect_dim=affect_dim,
    )
    prompt_t = x[:, :prompt_len]
    ans_tgt_t = x[:, prompt_len : prompt_len + ans_len]
    ans_in_t = ans_tgt_t[:, :-1]
    return prompt_t, ans_in_t, ans_tgt_t, aff, False


@torch.no_grad()
def _evaluate_val_loss(
    model: AdharaNeuralBrain,
    val_stream: np.ndarray,
    *,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    eval_batches: int = 8,
    seed: int = 1234,
    forward_model: nn.Module | None = None,
) -> float:
    if val_stream.shape[0] < seq_len + 2:
        return 0.0
    eval_mod: nn.Module = forward_model if forward_model is not None else model
    was_training = eval_mod.training
    eval_mod.eval()
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    try:
        for _ in range(eval_batches):
            x, y, aff = _sample_batch_np(
                val_stream,
                batch_size=batch_size,
                seq_len=seq_len,
                device=device,
                rng=rng,
                affect_dim=model.config.affect_dim,
            )
            with autocast_context(device, amp_dtype):
                out = eval_mod(x, affect=aff, targets=y, use_live_memory=False)
            losses.append(float(out["loss"].float().item()))
    finally:
        if was_training:
            eval_mod.train()
    return sum(losses) / max(1, len(losses))


def _validate_recall_options(recall_every: int, recall_weight: float) -> None:
    if not isinstance(recall_every, int) or recall_every < 0:
        raise ValueError("recall_every must be a non-negative integer")
    if not math.isfinite(recall_weight) or recall_weight < 0:
        raise ValueError("recall_weight must be finite and non-negative")


def _validate_transfer_options(transfer_every: int, transfer_weight: float) -> None:
    if type(transfer_every) is not int or transfer_every < 0:
        raise ValueError("transfer_every must be a non-negative integer")
    if not math.isfinite(transfer_weight) or transfer_weight < 0:
        raise ValueError("transfer_weight must be finite and non-negative")


def _recall_pair_index(absolute_step: int, every: int, rank: int, world_size: int) -> int:
    # Pair kinds cycle by index modulo three. Give each rank a stride coprime to three.
    stride = world_size + (world_size % 3 == 0)
    return (absolute_step // every - 1) * stride + rank


def _backward_recall_pair(
    model: nn.Module,
    tokenizer: ByteBPETokenizer,
    *,
    pair_index: int,
    seed: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    scaler: Any,
    weight: float,
    transfer: bool = False,
) -> torch.Tensor:
    from .recall import answer_scores, encode_recall, recall_loss, recall_pair, transfer_pair

    pair_loss = torch.zeros((), dtype=torch.float32, device=device)
    generator = transfer_pair if transfer else recall_pair
    prior = None
    for case in generator(pair_index, seed=seed):
        writes, x, y = encode_recall(case, tokenizer, device)
        with autocast_context(device, amp_dtype):
            # The other half reverses the same two candidate rows. One
            # read-only control forward suffices for the entire pair.
            if prior is None:
                with torch.no_grad():
                    a, b = answer_scores(model(x, recall_writes=())["logits"], y)
                    prior = a - b
            out = model(x, recall_writes=writes)
            loss = recall_loss(out["logits"], y, prior_margin=prior)
            prior = -prior
        scaler.scale(loss * (0.5 * weight)).backward()
        pair_loss.add_(loss.detach().float())
        del out, loss, writes, x, y
    return pair_loss.mul_(0.5)


def _save_offline_soul(
    model: AdharaNeuralBrain,
    soul_dir: Path,
    *,
    tokenizer: ByteBPETokenizer,
    extra_meta: dict[str, Any],
    train_model: nn.Module | None = None,
    is_fsdp: bool = False,
    is_master: bool = True,
    trainer_state_id: str | None = None,
) -> Path:
    if is_fsdp and train_model is not None:
        from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, StateDictType

        offload = next(train_model.parameters()).device.type != "cpu"
        cfg = FullStateDictConfig(offload_to_cpu=offload, rank0_only=True)
        with FSDP.state_dict_type(train_model, StateDictType.FULL_STATE_DICT, cfg):
            full_sd = train_model.state_dict()
        if not is_master:
            return soul_dir / "soul.pt"
        # A state dict gathered on rank zero contains full priors, unlike the local parameters.
        for idx, block in enumerate(model.blocks):
            mem = block.memory
            if mem is None or getattr(mem, "grown_banks", ()) or int(mem.live_updates.item()):
                continue
            prefix = f"blocks.{idx}.memory."
            for key in ("S", "W1", "W2"):
                if prefix + key + "_init" in full_sd:
                    full_sd[prefix + "live_" + key] = full_sd[prefix + key + "_init"].detach().clone()
        return model.save_soul(
            soul_dir, tokenizer=tokenizer, extra_meta=extra_meta,
            state_dict_override=full_sd, trainer_state_id=trainer_state_id,
        )

    if all(
        (not getattr(block.memory, "grown_banks", ())) and int(block.memory.live_updates.item()) == 0
        for block in model.blocks
        if block.memory is not None
    ):
        model.sync_live_memory_from_init()
    return model.save_soul(soul_dir, tokenizer=tokenizer, extra_meta=extra_meta, trainer_state_id=trainer_state_id)


def _adamw_groups(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    # use_orig_params preserves the objects, but FSDP exposes flat shards after wrapping.
    params = [p for p in model.parameters() if p.requires_grad]
    return [p for p in params if p.ndim >= 2], [p for p in params if p.ndim < 2]


def _contrastive_views(x: torch.Tensor, span: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    valid = (x[:, 1 : 2 * span] != BOS_ID).all(dim=1)
    count = valid.sum()
    if dist.is_initialized():
        # Every rank must take the same branch with equal all_gather shapes.
        dist.all_reduce(count, op=dist.ReduceOp.MIN)
    n = int(count)
    if n < 2:
        return None
    subset = x[valid][:n]
    return subset[:, :span], subset[:, span : 2 * span]


def _save_trainer_state(
    soul_root: Path,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    rng: np.random.Generator,
    absolute_step: int,
    *,
    fsdp_root: nn.Module | None = None,
    is_fsdp: bool = False,
    is_master: bool = True,
    state_id: str | None = None,
    device: torch.device | None = None,
) -> None:
    """Stage paired states before publishing the model. All ranks participate."""
    local = {"numpy": rng.bit_generator.state, "torch": torch.get_rng_state(), "python": random.getstate()}
    if device is not None and is_accelerator(device):
        local["accelerator"] = getattr(torch, device.type).get_rng_state(device)
    states = [local]
    if dist.is_initialized():
        states = [None] * dist.get_world_size()
        dist.all_gather_object(states, local)

    if is_fsdp and fsdp_root is not None:
        from torch.distributed.fsdp import FullOptimStateDictConfig, FullyShardedDataParallel as FSDP, StateDictType

        cfg = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(fsdp_root, StateDictType.FULL_STATE_DICT, optim_state_dict_config=cfg):
            opt_state = FSDP.optim_state_dict(fsdp_root, optimizer)
    else:
        opt_state = optimizer.state_dict()
    if not is_master:
        return
    soul_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 2,
        "state_id": state_id,
        "absolute_step": int(absolute_step),
        "optimizer": opt_state,
        "scaler": scaler.state_dict() if getattr(scaler, "is_enabled", lambda: False)() else None,
        "rank_rng": states,
    }
    target = soul_root / ("trainer_state.pt.pending" if state_id else "trainer_state.pt")
    tmp = soul_root / "trainer_state.pt.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, target)


def _load_trainer_state(
    soul_root: Path,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    rng: np.random.Generator,
    *,
    fsdp_root: nn.Module | None = None,
    is_fsdp: bool = False,
    verbose: bool = True,
    is_master: bool = True,
    expected_step: int | None = None,
    expected_id: str | None = None,
    device: torch.device | None = None,
) -> bool:
    """Resume only the optimizer generation that produced the current weights."""
    if expected_id == "":  # model saved by serving, growth or another training stage
        return False
    path = soul_root / "trainer_state.pt"
    pending = soul_root / "trainer_state.pt.pending"
    payload = None
    for candidate in (pending, path):
        if not candidate.is_file():
            continue
        state = torch.load(candidate, map_location="cpu", weights_only=True, mmap=device is not None and device.type != "cpu")
        if state.get("state_id") == expected_id:
            payload = state
            break
        del state
    if payload is None:
        if expected_id:
            raise ValueError("missing matching trainer_state.pt for the saved model")
        return False
    if expected_step is not None and int(payload["absolute_step"]) != expected_step:
        raise ValueError("trainer_state.pt absolute_step does not match the saved weights")

    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    states = payload.get("rank_rng")
    if states is not None and len(states) != world:
        raise ValueError("resume requires the saved world size to restore per-rank RNG")
    opt_state = payload["optimizer"]
    if is_fsdp and fsdp_root is not None:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        opt_state = FSDP.optim_state_dict_to_load(fsdp_root, optimizer, opt_state)
    optimizer.load_state_dict(opt_state)
    if payload.get("scaler") is not None and getattr(scaler, "is_enabled", lambda: False)():
        scaler.load_state_dict(payload["scaler"])
    if states is not None:
        local = states[rank]
        rng.bit_generator.state = local["numpy"]
        torch.set_rng_state(local["torch"])
        random.setstate(local["python"])
        if device is not None and is_accelerator(device) and "accelerator" in local:
            getattr(torch, device.type).set_rng_state(local["accelerator"], device)
    elif rank == 0 and "rng_state" in payload:
        rng.bit_generator.state = payload["rng_state"]
        if world > 1 and verbose and is_master:
            print("[Adhara] legacy checkpoint only contains rank 0 RNG. Other streams use rank seeds.", flush=True)
    if candidate == pending:
        # Recover a crash between model publication and the final rename. Preserve
        # the matching pair even if the next checkpoint is also interrupted.
        if dist.is_initialized():
            dist.barrier()
        if is_master:
            os.replace(pending, path)
    return True


def _wrap_fsdp_model(
    model: AdharaNeuralBrain,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    local_rank: int,
) -> tuple[nn.Module, bool]:
    """Wrap model with PyTorch native FSDP (per-AdharaBlock sharding) keeping FP32 buffers intact."""
    import functools
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    from .model import AdharaBlock

    # Keep buffers in FP32 so RoPE cos/sin, router_bias, and DeltaNet live_S never lose precision!
    mp = (
        MixedPrecision(param_dtype=amp_dtype, reduce_dtype=amp_dtype, buffer_dtype=torch.float32)
        if amp_dtype in (torch.bfloat16, torch.float16)
        else None
    )
    wrap_policy = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={AdharaBlock})
    dev_id = local_rank if device.type == "cuda" else device
    wrapped = FSDP(
        model,
        auto_wrap_policy=wrap_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=mp,
        device_id=dev_id,
        use_orig_params=True,
    )
    return wrapped, True


def train_from_scratch(
    *,
    corpus_paths: Sequence[str | Path],
    soul_dir: str | Path,
    preset: str = "base",
    vocab_size: int | None = None,
    memory_chunk_size: int | None = None,
    steps: int = 2000,
    schedule_steps: int | None = None,
    batch_size: int = 8,
    grad_accum: int = 4,
    seq_len: int | None = None,
    lr: float = 3e-4,
    min_lr: float = 3e-5,
    warmup_steps: int = 100,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    device: str = "auto",
    dtype: str = "auto",
    save_every: int = 500,
    log_every: int = 50,
    max_samples: int | None = None,
    tokenizer_max_chars: int = 25_000_000,
    tokenizer_regex: str = "v2",
    num_workers: int = 0,
    val_split: float = 0.02,
    rebuild_cache: bool = False,
    eval_prompt: str | None = None,
    eval_think: bool = False,
    grad_checkpoint: bool = False,
    compile_model: bool = False,
    use_fsdp: bool = False,
    patience: int = 0,
    min_val_delta: float = 0.002,
    save_best: bool = True,
    restore_best: bool = True,
    recall_every: int = 0,
    recall_weight: float = 0.1,
    transfer_every: int = 0,
    transfer_weight: float = 0.1,
    context_dropout_prob: float | None = None,
    contrastive_weight: float = 0.05,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train Adhara v4.3 from scratch or resume across CUDA, Huawei Ascend NPU, CPU, and multi-card DDP."""
    _validate_recall_options(recall_every, recall_weight)
    _validate_transfer_options(transfer_every, transfer_weight)
    dev, rank, world_size, local_rank, is_ddp = init_distributed(device)
    is_master = rank == 0
    rank_seed = int(seed) + rank * 9973
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    seed_accelerator(rank_seed, dev)

    amp_dtype = resolve_autocast_dtype(dtype, dev)
    soul_root = Path(soul_dir)
    if is_master:
        soul_root.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()
    t0 = time.perf_counter()

    try:
        # 1. Load existing v4.0 soul OR prepare scratch config & tokenizer
        ckpt_path = soul_root / "soul.pt"
        tok_path = soul_root / "tokenizer.json"
        resuming = ckpt_path.is_file()

        if resuming:
            model, tokenizer, meta = AdharaNeuralBrain.load_soul(soul_root, device="cpu" if is_ddp and use_fsdp else dev)
            config = model.config
            prior_steps = int(meta.get("train_steps", 0))
        else:
            overrides: dict[str, Any] = {}
            if vocab_size is not None:
                overrides["vocab_size"] = max(BASE_VOCAB_SIZE, int(vocab_size))
            if memory_chunk_size is not None:
                overrides["memory_chunk_size"] = max(1, int(memory_chunk_size))
            config = NeuralBrainConfig.from_preset(preset, **overrides)
            tokenizer = ByteBPETokenizer.load(tok_path) if tok_path.is_file() else None
            model = None
            prior_steps = 0
            meta = {"created_from_scratch": True, "pretrained_base": None}

        horizon = max(prior_steps + int(steps), int(meta.get("schedule_steps", 0)))
        if schedule_steps is not None:
            if schedule_steps < prior_steps + int(steps):
                raise ValueError("schedule_steps must cover previous and requested steps")
            horizon = int(schedule_steps)
        meta["schedule_steps"] = horizon

        # 2. Rank 0 builds/validates scratch tokenizer and binary token stream cache; other ranks wait and mmap
        cache_bin = soul_root / "token_stream.bin"
        cache_npy = soul_root / "token_stream.npy"
        cache_meta = soul_root / "token_stream.json"

        if is_master:
            fingerprint = _corpus_fingerprint(
                corpus_paths,
                tokenizer.vocab_size if tokenizer is not None else config.vocab_size,
                max_samples,
            )
            use_cached_tokens = (
                not rebuild_cache
                and tokenizer is not None
                and (cache_bin.is_file() or cache_npy.is_file())
                and cache_meta.is_file()
            )
            if use_cached_tokens:
                try:
                    cm = json.loads(cache_meta.read_text(encoding="utf-8"))
                    if cm.get("fingerprint") != fingerprint:
                        use_cached_tokens = False
                except Exception:
                    use_cached_tokens = False

            if not use_cached_tokens:
                if tokenizer is None:
                    raw_texts: list[str] = []
                    char_budget = 0
                    for s in iter_corpus_samples(corpus_paths, max_samples=max_samples):
                        for t in s.raw_texts():
                            raw_texts.append(t)
                            char_budget += len(t)
                            if tokenizer_max_chars > 0 and char_budget >= tokenizer_max_chars:
                                break
                        if tokenizer_max_chars > 0 and char_budget >= tokenizer_max_chars:
                            break
                    if not raw_texts:
                        raise ValueError(f"no valid training samples found in {list(corpus_paths)}")
                    if verbose:
                        print(
                            f"[Adhara v4.3] training scratch ByteBPE (target_vocab={config.vocab_size}, "
                            f"chars={char_budget:,})..."
                        )
                    tokenizer = ByteBPETokenizer.train_from_texts(
                        raw_texts,
                        vocab_size=config.vocab_size,
                        min_frequency=2,
                        regex_version=tokenizer_regex,
                    )
                    tokenizer.save(tok_path)

                workers = num_workers if num_workers > 0 else min(8, os.cpu_count() or 1)
                if verbose:
                    print(f"[Adhara v4.3] streaming corpus into memmap cache with {workers} worker(s)...")
                _, sample_count_built, total_tokens_built, dtype_name = _encode_corpus_to_memmap(
                    corpus_paths,
                    tokenizer,
                    cache_bin,
                    max_samples=max_samples,
                    num_workers=workers,
                    seed=seed,
                    verbose=verbose,
                )
                new_fp = _corpus_fingerprint(corpus_paths, tokenizer.vocab_size, max_samples)
                cache_meta.write_text(
                    json.dumps(
                        {
                            "fingerprint": new_fp,
                            "samples": sample_count_built,
                            "tokens": total_tokens_built,
                            "vocab_size": tokenizer.vocab_size,
                            "dtype": dtype_name,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

        if is_ddp:
            dist.barrier()

        if tokenizer is None:
            tokenizer = ByteBPETokenizer.load(tok_path)

        cm = json.loads(cache_meta.read_text(encoding="utf-8"))
        sample_count = int(cm.get("samples", 0))
        if cache_bin.is_file():
            dt = np.uint16 if cm.get("dtype", "uint16") == "uint16" else np.int32
            token_stream = np.memmap(cache_bin, dtype=dt, mode="r")
        else:
            token_stream = np.load(cache_npy, mmap_mode="r")

        if model is None:
            if tokenizer.vocab_size > config.vocab_size:
                config.vocab_size = tokenizer.vocab_size
            # Guarantee identical scratch random initialization across all DDP ranks
            torch.manual_seed(int(seed))
            seed_accelerator(int(seed), dev)
            model = AdharaNeuralBrain(config).to("cpu" if is_ddp and use_fsdp else dev)
            torch.manual_seed(rank_seed)
            seed_accelerator(rank_seed, dev)

        total_tokens = int(token_stream.shape[0])
        block_len = max(8, min(config.max_seq_len, int(seq_len or config.max_seq_len)))

        # Hold out tail slice for genuine out-of-sample validation loss if corpus is large enough
        val_tokens = int(total_tokens * max(0.0, min(0.1, float(val_split))))
        if val_tokens >= block_len * max(2, batch_size) and total_tokens - val_tokens >= block_len * 4:
            train_stream = token_stream[:-val_tokens]
            val_stream = token_stream[-val_tokens:]
        else:
            train_stream = token_stream
            val_stream = np.empty((0,), dtype=token_stream.dtype)

        if verbose and is_master:
            ps = model.parameter_summary()
            print(
                f"[Adhara v4.3] device={dev} world_size={world_size} amp={amp_dtype} preset={config.preset} "
                f"ckpt={grad_checkpoint} slow_params={ps['slow_backbone_params']:,} "
                f"live_vram_mem={ps['live_fast_memory_weights']:,} "
                f"vocab={tokenizer.vocab_size}/{config.vocab_size} "
                f"samples={sample_count:,} tokens={total_tokens:,} (val={int(val_stream.shape[0]):,}) "
                f"resuming={resuming} prep={time.perf_counter() - t0:.2f}s",
                flush=True,
            )

        if grad_checkpoint:
            model.gradient_checkpointing = True

        # Keep learned memory priors bounded before FSDP sharding so deep layers stay stable
        for _blk in model.blocks:
            if _blk.memory is not None:
                _blk.memory.clamp_prior_norms()

        decay_params, no_decay_params = _adamw_groups(model)
        param_summary = model.parameter_summary()
        train_model: nn.Module = model
        fsdp_root: nn.Module | None = None
        is_fsdp = False
        if is_ddp and use_fsdp:
            train_model, is_fsdp = _wrap_fsdp_model(model, device=dev, amp_dtype=amp_dtype, local_rank=local_rank)
            if is_fsdp:
                fsdp_root = train_model
                if verbose and is_master:
                    print("[Adhara2.5] enabled native PyTorch FSDP (FULL_SHARD per-AdharaBlock).", flush=True)
        if compile_model and dev.type == "cuda" and hasattr(torch, "compile"):
            try:
                train_model = torch.compile(train_model)
            except Exception as exc:
                if verbose and is_master:
                    print(f"[Adhara v4.3] torch.compile unavailable ({exc}); falling back to eager mode.", flush=True)
        elif compile_model and dev.type == "npu" and verbose and is_master:
            print("[Adhara v4.3] skipping CUDA torch.compile on Ascend NPU (using native CANN eager mode).", flush=True)
        if is_ddp and not is_fsdp:
            # Classic Adhara2 (affect_dim != 4, no v2.5 aux heads) uses every slow param each step:
            # disabling find_unused_parameters avoids PyTorch 2.1 + NPU DDP retaining gradient-checkpointed
            # layer graphs across backward (~18 GB HBM saved on 910A). Enable automatically for Adhara2.5
            # modules (value_head, thought_proj, periodic semantic_head, soul_bus, sparse MoE).
            find_unused = (
                config.affect_dim == 4
                or model.value_head is not None
                or model.thought_proj is not None
                or model.semantic_head is not None
                or int(config.soul_bus_dim) > 0
                or int(config.moe_num_experts) > 0
            )
            if is_accelerator(dev):
                train_model = DDP(
                    train_model,
                    device_ids=[local_rank],
                    output_device=local_rank,
                    find_unused_parameters=find_unused,
                )
            else:
                train_model = DDP(train_model, find_unused_parameters=find_unused)

        # AdamW with decoupled weight decay (no decay on 1D norms/biases)
        opt_root = fsdp_root if (is_fsdp and fsdp_root is not None) else model
        no_sync_mod = fsdp_root if (is_fsdp and fsdp_root is not None) else train_model
        optimizer = make_adamw_optimizer(
            [
                {"params": decay_params, "weight_decay": weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            device=dev,
            lr=lr,
            betas=(0.9, 0.95),
        )

        use_scaler = amp_dtype == torch.float16 and is_accelerator(dev)
        scaler = make_grad_scaler(dev, enabled=use_scaler)
        consecutive_overflows = 0
        eff_ctx_drop = (
            float(context_dropout_prob)
            if context_dropout_prob is not None
            else float(getattr(config, "context_dropout_prob", 0.0))
        )
        eff_ctx_drop = max(0.0, min(1.0, eff_ctx_drop))
        eff_contrastive = max(0.0, float(contrastive_weight))
        rng = np.random.default_rng(seed + prior_steps + rank * 9973)
        if resuming:
            restored_opt = _load_trainer_state(
                soul_root,
                optimizer,
                scaler,
                rng,
                fsdp_root=fsdp_root,
                is_fsdp=is_fsdp,
                verbose=verbose,
                expected_step=prior_steps,
                expected_id=getattr(model, "_trainer_state_id", None),
                device=dev,
                is_master=is_master,
            )
            if restored_opt and verbose and is_master:
                print(f"[Adhara] restored sidecar optimizer/scaler/RNG state at step {prior_steps}.", flush=True)

        train_model.train()
        first_loss: float | None = None
        last_loss: float = 0.0
        last_val_loss: float = 0.0
        last_surprise: float = 0.0
        recall_metrics = {
            "last_recall_loss": meta.get("last_recall_loss"),
            "recall_pairs_seen": int(meta.get("recall_pairs_seen", 0)),
            "last_transfer_loss": meta.get("last_transfer_loss"),
            "transfer_pairs_seen": int(meta.get("transfer_pairs_seen", 0)),
        }
        best_val_loss: float = float("inf")
        best_val_step: int = prior_steps
        best_saved = False
        stale_evals: int = 0
        early_stopped: bool = False
        actual_steps: int = 0
        best_dir = soul_root / "best_checkpoint"
        tokens_per_step = batch_size * block_len * grad_accum * world_size
        t_train = time.perf_counter()
        status_path = soul_root / "train_status.json"
        grad_accum_n = max(1, int(grad_accum))

        def save_pair(directory: Path, metadata: dict[str, Any], saved_step: int) -> None:
            # Keep the last complete pair until soul.pt commits the next generation.
            state_id = uuid.uuid4().hex if is_master else None
            _save_trainer_state(
                directory, optimizer, scaler, rng, saved_step, fsdp_root=fsdp_root,
                is_fsdp=is_fsdp, is_master=is_master, state_id=state_id, device=dev,
            )
            if is_master or is_fsdp:
                _save_offline_soul(
                    model, directory, tokenizer=tokenizer, extra_meta=metadata,
                    train_model=fsdp_root, is_fsdp=is_fsdp, is_master=is_master, trainer_state_id=state_id,
                )
            if is_master:
                os.replace(directory / "trainer_state.pt.pending", directory / "trainer_state.pt")

        for step in range(1, int(steps) + 1):
            actual_steps = step
            absolute_step = prior_steps + step
            cur_lr = _cosine_lr(absolute_step - 1, horizon, warmup_steps, lr, min_lr)
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            pair_losses = {}
            for kind, every, weight in (
                ("recall", recall_every, recall_weight),
                ("transfer", transfer_every, transfer_weight),
            ):
                if not every or not weight or absolute_step % every:
                    continue
                sync_ctx = no_sync_mod.no_sync() if (is_ddp and hasattr(no_sync_mod, "no_sync")) else contextlib.nullcontext()
                with sync_ctx:
                    pair_losses[kind] = _backward_recall_pair(
                        train_model,
                        tokenizer,
                        pair_index=_recall_pair_index(absolute_step, every, rank, world_size),
                        seed=seed,
                        device=dev,
                        amp_dtype=amp_dtype,
                        scaler=scaler,
                        weight=weight,
                        transfer=kind == "transfer",
                    )
                if use_scaler:
                    clear_spurious_npu_overflow(dev, opt_root.parameters())

            accum_loss = 0.0
            accum_surprise = 0.0

            for micro_idx in range(grad_accum_n):
                x, y, aff = _sample_batch_np(
                    train_stream,
                    batch_size=batch_size,
                    seq_len=block_len,
                    device=dev,
                    rng=rng,
                    affect_dim=config.affect_dim,
                )
                sync_ctx = (
                    no_sync_mod.no_sync()
                    if (is_ddp and micro_idx < grad_accum_n - 1 and hasattr(no_sync_mod, "no_sync"))
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    step_rng = np.random.default_rng(seed + absolute_step * 97 + micro_idx)
                    use_ctx_drop = (
                        eff_ctx_drop > 0.0
                        and int(config.linear_attn_ratio) > 0
                        and block_len >= 16
                        and float(step_rng.random()) < eff_ctx_drop
                    )
                    s_idx: int | None = None
                    if use_ctx_drop:
                        split_lo = max(4, block_len // 4)
                        split_hi = max(split_lo + 1, (3 * block_len) // 4)
                        s_idx = int(step_rng.integers(split_lo, split_hi))
                    c_views: tuple[torch.Tensor, torch.Tensor] | None = None
                    c_weight = 0.0
                    if (
                        model.semantic_head is not None
                        and eff_contrastive > 0.0
                        and batch_size >= 2
                        and micro_idx == 0
                        and (absolute_step % 4 == 0 or absolute_step == 1)
                        and block_len >= 16
                    ):
                        span = min(64, max(8, block_len // 2))
                        if 2 * span <= block_len:
                            c_views = _contrastive_views(x, span)
                            if c_views is not None:
                                c_weight = eff_contrastive
                    with autocast_context(dev, amp_dtype):
                        out = train_model(
                            x,
                            affect=aff,
                            targets=y,
                            use_live_memory=False,
                            context_dropout_split=s_idx,
                            contrastive_views=c_views,
                            contrastive_weight=c_weight,
                        )
                        loss = out["loss"] / float(grad_accum_n)
                    step_surp = float(out["memory_surprise"].detach().float().item())
                    del out

                    if use_scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                accum_loss += float(loss.detach().float().item())
                accum_surprise += step_surp / float(grad_accum_n)

            if use_scaler:
                scale_before = float(scaler.get_scale()) if hasattr(scaler, "get_scale") else 1.0
                scaler.unscale_(optimizer)
                if is_fsdp and fsdp_root is not None and hasattr(fsdp_root, "clip_grad_norm_"):
                    fsdp_root.clip_grad_norm_(grad_clip)
                else:
                    nn.utils.clip_grad_norm_(opt_root.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                scale_after = float(scaler.get_scale()) if hasattr(scaler, "get_scale") else scale_before
                if scale_after < scale_before or scale_after < 1.0:
                    consecutive_overflows += 1
                else:
                    consecutive_overflows = 0
                if scale_after < 1.0:
                    # Prevent FP16 GradScaler from collapsing to 0.0 and silently deadlocking training
                    scale_tensor = getattr(scaler, "_scale", None)
                    if isinstance(scale_tensor, torch.Tensor):
                        scale_tensor.fill_(16.0)
                    elif hasattr(scaler, "update"):
                        scaler.update(16.0)
                if consecutive_overflows >= 50:
                    raise RuntimeError(
                        f"FP16 GradScaler overflowed {consecutive_overflows} consecutive steps "
                        f"at step {absolute_step} (scale={scale_after}); aborting to avoid wasted compute."
                    )
            else:
                if is_fsdp and fsdp_root is not None and hasattr(fsdp_root, "clip_grad_norm_"):
                    fsdp_root.clip_grad_norm_(grad_clip)
                else:
                    nn.utils.clip_grad_norm_(opt_root.parameters(), grad_clip)
                optimizer.step()
            update_router_bias(model, skipped=use_scaler and scale_after < scale_before)

            if not is_fsdp:
                for _blk in model.blocks:
                    if _blk.memory is not None:
                        _blk.memory.clamp_prior_norms()

            for kind, pair_loss in pair_losses.items():
                if is_ddp:
                    dist.all_reduce(pair_loss, op=dist.ReduceOp.SUM)
                    pair_loss.div_(world_size)
                recall_metrics[f"last_{kind}_loss"] = float(pair_loss.item())
                recall_metrics[f"{kind}_pairs_seen"] += world_size

            if is_ddp and (step == 1 or step % max(1, log_every) == 0 or step == steps):
                stats_t = torch.tensor([accum_loss, accum_surprise], dtype=torch.float32, device=dev)
                dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
                stats_t /= float(world_size)
                accum_loss = float(stats_t[0].item())
                accum_surprise = float(stats_t[1].item())

            if first_loss is None:
                first_loss = accum_loss
            last_loss = accum_loss
            last_surprise = accum_surprise

            if step == 1 or step % max(1, log_every) == 0 or step == steps:
                # Under FSDP, all ranks must participate in validation forward and FULL_STATE_DICT gather.
                val_run = val_stream.shape[0] > 0 and (is_fsdp or is_master)
                should_save_best = False
                best_meta: dict[str, Any] = {}
                if val_run:
                    last_val_loss = _evaluate_val_loss(
                        model,
                        val_stream,
                        batch_size=batch_size,
                        seq_len=block_len,
                        device=dev,
                        amp_dtype=amp_dtype,
                        eval_batches=6,
                        forward_model=train_model if is_fsdp else model,
                    )
                    train_model.train()
                    if is_master and last_val_loss > 0.0:
                        if last_val_loss < best_val_loss - max(0.0, float(min_val_delta)):
                            best_val_loss = last_val_loss
                            best_val_step = prior_steps + step
                            stale_evals = 0
                            if save_best:
                                best_meta = dict(meta)
                                best_meta.update(
                                    {
                                        "train_steps": prior_steps + step,
                                        "last_loss": last_loss,
                                        "last_val_loss": last_val_loss,
                                        "best_val_loss": best_val_loss,
                                        "best_val_step": best_val_step,
                                        "tokens_seen": int(meta.get("tokens_seen", 0)) + step * tokens_per_step,
                                        **recall_metrics,
                                    }
                                )
                                should_save_best = True
                        elif absolute_step > max(warmup_steps, 1):
                            stale_evals += 1

                if is_ddp and val_stream.shape[0] > 0:
                    flag = torch.tensor(int(should_save_best), dtype=torch.int32, device=dev)
                    dist.broadcast(flag, src=0)
                    should_save_best = bool(flag.item())
                if should_save_best:
                    save_pair(best_dir, best_meta, absolute_step)
                    if is_master:
                        best_saved = True

                if is_master:
                    elapsed = max(1e-6, time.perf_counter() - t_train)
                    tok_s = (step * tokens_per_step) / elapsed
                    eta_min = ((steps - step) / max(1e-6, step / elapsed)) / 60.0

                    preview = ""
                    preview_thought = ""
                    if eval_prompt and not is_fsdp:
                        if eval_think:
                            prompt_ids = tokenizer.encode_chat_turn(eval_prompt, ai_text=None, autonomous=True)
                            sample_out = model.generate_autonomous(
                                prompt_ids,
                                max_think_tokens=64,
                                max_reply_tokens=64,
                                think_temperature=0.65,
                                reply_temperature=0.75,
                                use_live_memory=False,
                            )
                            preview_thought = (
                                tokenizer.decode(sample_out["thought_token_ids"]).replace("\n", " ")
                                if sample_out["chose_to_think"]
                                else ""
                            )
                            preview = tokenizer.decode(sample_out["new_token_ids"]).replace("\n", " ")
                        else:
                            prompt_ids = tokenizer.encode_chat_turn(eval_prompt, ai_text=None)
                            sample_out = model.generate(
                                prompt_ids,
                                max_new_tokens=64,
                                temperature=0.8,
                                use_live_memory=False,
                            )
                            preview = tokenizer.decode(sample_out["new_token_ids"]).replace("\n", " ")
                        train_model.train()

                    vram_mb = max_memory_allocated_mb(dev)
                    status_payload = {
                        "step": prior_steps + step,
                        "target_steps": prior_steps + int(steps),
                        "world_size": world_size,
                        "backend": dev.type,
                        "train_loss": round(accum_loss, 4),
                        "val_loss": round(last_val_loss, 4) if val_stream.shape[0] > 0 else None,
                        **recall_metrics,
                        "best_val_loss": round(best_val_loss, 4) if best_val_loss < float("inf") else None,
                        "best_val_step": best_val_step if best_val_loss < float("inf") else None,
                        "stale_evals": stale_evals,
                        "memory_surprise": round(accum_surprise, 4),
                        "lr": cur_lr,
                        "tokens_per_sec": round(tok_s, 1),
                        "tokens_seen": int(meta.get("tokens_seen", 0)) + step * tokens_per_step,
                        "peak_vram_mb": vram_mb,
                        "eta_minutes": round(eta_min, 1),
                        "sample_prompt": eval_prompt,
                        "sample_thought": preview_thought,
                        "sample_reply": preview,
                        "updated_at": time.time(),
                    }
                    tmp_status = status_path.with_suffix(".json.tmp")
                    tmp_status.write_text(json.dumps(status_payload, ensure_ascii=False, indent=2), encoding="utf-8")
                    os.replace(tmp_status, status_path)

                    if verbose:
                        val_str = f" | val={last_val_loss:.4f}" if val_stream.shape[0] > 0 else ""
                        mem_str = f" | mem={vram_mb:.0f}MB" if is_accelerator(dev) else ""
                        recall_str = ""
                        if recall_metrics["last_transfer_loss"] is not None:
                            recall_str += (
                                f" | last_transfer_loss={recall_metrics['last_transfer_loss']:.4f}"
                                f" | transfer_pairs_seen={recall_metrics['transfer_pairs_seen']}"
                            )
                        if recall_metrics["last_recall_loss"] is not None:
                            recall_str += (
                                f" | last_recall_loss={recall_metrics['last_recall_loss']:.4f}"
                                f" | recall_pairs_seen={recall_metrics['recall_pairs_seen']}"
                            )
                        print(
                            f"step {prior_steps + step}/{prior_steps + steps} | "
                            f"loss={accum_loss:.4f}{val_str} | mem_surp={accum_surprise:.4f} | "
                            f"lr={cur_lr:.2e} | {tok_s:,.0f} tok/s | eta={eta_min:.1f}m{mem_str}{recall_str}",
                            flush=True,
                        )
                        if preview_thought:
                            print(f"  [thought] {preview_thought}", flush=True)
                        if preview:
                            print(f"  [sample] {eval_prompt} -> {preview}", flush=True)

                if is_ddp:
                    dist.barrier()

            if save_every > 0 and step % save_every == 0 and step < steps:
                ckpt_meta = dict(meta)
                if is_master:
                    ckpt_meta.update(
                        {
                            "train_steps": prior_steps + step,
                            "last_loss": last_loss,
                            "last_val_loss": last_val_loss,
                            "tokens_seen": int(meta.get("tokens_seen", 0)) + step * tokens_per_step,
                            **recall_metrics,
                        }
                    )
                save_pair(soul_root, ckpt_meta, absolute_step)

            stop_flag = 0
            if is_master and patience > 0 and val_stream.shape[0] > 0 and stale_evals >= int(patience):
                stop_flag = 1
                if verbose:
                    print(
                        f"[Adhara v4.3] plateau early stop at step {prior_steps + step} "
                        f"(stale_evals={stale_evals}/{patience}, best_val={best_val_loss:.4f} @ {best_val_step})",
                        flush=True,
                    )
            if is_ddp:
                stop_t = torch.tensor([stop_flag], dtype=torch.int32, device=dev)
                dist.broadcast(stop_t, src=0)
                stop_flag = int(stop_t.item())
            if stop_flag:
                early_stopped = True
                break

        if is_ddp:
            dist.barrier()

        saved_path = soul_root / "soul.pt"
        do_restore_best = bool(is_master and early_stopped and restore_best and best_saved)
        if is_ddp:
            rb_t = torch.tensor([1 if do_restore_best else 0], dtype=torch.int32, device=dev)
            dist.broadcast(rb_t, src=0)
            do_restore_best = bool(int(rb_t.item()))

        if is_master:
            meta.update(
                {
                    "train_steps": prior_steps + int(actual_steps),
                    "first_loss": float(first_loss or 0.0),
                    "last_loss": float(last_loss),
                    "last_val_loss": float(last_val_loss),
                    **recall_metrics,
                    "best_val_loss": float(best_val_loss) if best_val_loss < float("inf") else float(last_val_loss),
                    "best_val_step": int(best_val_step),
                    "early_stopped": bool(early_stopped),
                    "last_memory_surprise": float(last_surprise),
                    "corpus_tokens": total_tokens,
                    "corpus_samples": sample_count,
                    "tokens_seen": int(meta.get("tokens_seen", 0)) + int(actual_steps) * tokens_per_step,
                    "world_size": world_size,
                    "backend": dev.type,
                    "created_from_scratch": True,
                    "pretrained_base": None,
                }
            )
        if do_restore_best:
            if is_master:
                best_model, _, best_meta = AdharaNeuralBrain.load_soul(best_dir, device="cpu")
                last_val_loss = float(best_meta["last_val_loss"])
                meta.update(train_steps=best_val_step, last_val_loss=last_val_loss, last_loss=best_meta["last_loss"])
                pending = soul_root / "trainer_state.pt.pending"
                shutil.copyfile(best_dir / "trainer_state.pt", pending)
                saved_path = best_model.save_soul(
                    soul_root, tokenizer=tokenizer, extra_meta=meta, trainer_state_id=best_model._trainer_state_id,
                )
                os.replace(pending, soul_root / "trainer_state.pt")
        else:
            save_pair(soul_root, meta, prior_steps + actual_steps)

        if is_ddp:
            dist.barrier()

        return {
            "soul_path": str(saved_path),
            "preset": config.preset,
            "vocab_size": tokenizer.vocab_size,
            "steps_run": int(actual_steps),
            "total_steps": prior_steps + int(actual_steps),
            "world_size": world_size,
            "backend": dev.type,
            "first_loss": float(first_loss or 0.0),
            "last_loss": float(last_loss),
            "last_val_loss": float(last_val_loss),
            **recall_metrics,
            "best_val_loss": float(best_val_loss) if best_val_loss < float("inf") else float(last_val_loss),
            "best_val_step": int(best_val_step),
            "early_stopped": bool(early_stopped),
            "last_memory_surprise": float(last_surprise),
            "elapsed_s": round(time.perf_counter() - t_train, 3),
            "params": param_summary,
        }
    finally:
        cleanup_distributed(is_ddp)


def train_coconut_stage(
    *,
    corpus_paths: Sequence[str | Path],
    soul_dir: str | Path,
    preset: str = "adhara25_reasoner_tiny",
    steps: int = 100,
    batch_size: int = 4,
    grad_accum: int = 1,
    seq_len: int = 64,
    n_thought_steps: int = 4,
    coconut_stages: int = 1,
    latent_steps: int | None = None,
    lr: float = 2e-4,
    min_lr: float | None = None,
    warmup_steps: int = 0,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    max_samples: int | None = None,
    num_workers: int = 0,
    rebuild_cache: bool = False,
    grad_checkpoint: bool = False,
    use_fsdp: bool = False,
    save_every: int = 0,
    device: str = "auto",
    dtype: str = "auto",
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stage-2 Coconut Continuous Latent <MEM> Curriculum training on streaming memmap corpora.

    Streams arbitrarily large corpora into a disk-backed memmap cache, aligns prompts to real
    ``<MEM>...<AI>`` reasoning boundaries when present (with progressive curriculum across
    ``coconut_stages`` and exact ``t -> t+1`` suffix alignment), and runs the entire forward
    pass through unified ``train_model(...)`` so DDP, FSDP, and gradient accumulation all work
    without bypassing distributed hooks.
    """
    dev, rank, world_size, local_rank, is_ddp = init_distributed(device)
    is_master = rank == 0
    rank_seed = int(seed) + rank * 9973
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    seed_accelerator(rank_seed, dev)

    amp_dtype = resolve_autocast_dtype(dtype, dev)
    soul_root = Path(soul_dir)
    if is_master:
        soul_root.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    try:
        if (soul_root / "soul.pt").is_file():
            model, tokenizer, meta = AdharaNeuralBrain.load_soul(soul_root, device="cpu" if is_ddp and use_fsdp else dev)
        else:
            cfg = NeuralBrainConfig.from_preset(preset)
            tokenizer = ByteBPETokenizer()
            torch.manual_seed(int(seed))
            seed_accelerator(int(seed), dev)
            model = AdharaNeuralBrain(cfg).to("cpu" if is_ddp and use_fsdp else dev)
            torch.manual_seed(rank_seed)
            seed_accelerator(rank_seed, dev)
            meta = {"created_from_scratch": True, "preset": cfg.preset}

        cache_bin = soul_root / "coconut_stream.bin"
        cache_meta = soul_root / "coconut_stream.json"
        if is_master:
            fp = _corpus_fingerprint(corpus_paths, tokenizer.vocab_size, max_samples)
            use_cache = not rebuild_cache and cache_bin.is_file() and cache_meta.is_file()
            if use_cache:
                try:
                    cm = json.loads(cache_meta.read_text(encoding="utf-8"))
                    if cm.get("fingerprint") != fp:
                        use_cache = False
                except Exception:
                    use_cache = False
            if not use_cache:
                workers = num_workers if num_workers > 0 else min(8, os.cpu_count() or 1)
                _, n_samp, n_toks, dtype_name = _encode_corpus_to_memmap(
                    corpus_paths,
                    tokenizer,
                    cache_bin,
                    max_samples=max_samples,
                    num_workers=workers,
                    seed=seed,
                    verbose=verbose,
                )
                cache_meta.write_text(
                    json.dumps(
                        {
                            "fingerprint": fp,
                            "samples": n_samp,
                            "tokens": n_toks,
                            "vocab_size": tokenizer.vocab_size,
                            "dtype": dtype_name,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
        if is_ddp:
            dist.barrier()

        cm = json.loads(cache_meta.read_text(encoding="utf-8"))
        dt = np.uint16 if cm.get("dtype", "uint16") == "uint16" else np.int32
        stream = np.memmap(cache_bin, dtype=dt, mode="r")
        mem_anchors = _find_mem_anchors(stream)
        block_len = max(16, min(int(model.config.max_seq_len), int(seq_len)))

        if grad_checkpoint:
            model.gradient_checkpointing = True

        decay_params, no_decay_params = _adamw_groups(model)
        train_model: nn.Module = model
        fsdp_root: nn.Module | None = None
        is_fsdp = False
        if is_ddp and use_fsdp:
            train_model, is_fsdp = _wrap_fsdp_model(model, device=dev, amp_dtype=amp_dtype, local_rank=local_rank)
            if is_fsdp:
                fsdp_root = train_model
        if is_ddp and not is_fsdp:
            if is_accelerator(dev):
                train_model = DDP(
                    train_model,
                    device_ids=[local_rank],
                    output_device=local_rank,
                    find_unused_parameters=True,
                )
            else:
                train_model = DDP(train_model, find_unused_parameters=True)

        opt_root = fsdp_root if (is_fsdp and fsdp_root is not None) else model
        no_sync_mod = fsdp_root if (is_fsdp and fsdp_root is not None) else train_model
        opt = make_adamw_optimizer(
            [
                {"params": decay_params, "weight_decay": float(weight_decay)},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            device=dev,
            lr=float(lr),
            betas=(0.9, 0.95),
        )
        use_scaler = amp_dtype == torch.float16 and is_accelerator(dev)
        scaler = make_grad_scaler(dev, enabled=use_scaler)

        train_model.train()
        rng = np.random.default_rng(rank_seed)
        total_steps = max(1, int(steps))
        grad_accum_n = max(1, int(grad_accum))
        n_stages = max(1, int(coconut_stages))
        eff_min_lr = float(min_lr) if min_lr is not None else float(lr) * 0.1
        first_loss: float | None = None
        last_loss = 0.0
        mem_aligned_batches = 0

        for step_i in range(1, total_steps + 1):
            cur_lr = _cosine_lr(step_i - 1, total_steps, int(warmup_steps), float(lr), eff_min_lr)
            for group in opt.param_groups:
                group["lr"] = cur_lr

            stage_idx = min(n_stages, 1 + ((step_i - 1) * n_stages) // total_steps)
            replace_frac = float(stage_idx) / float(n_stages)
            if n_stages > 1 and int(n_thought_steps) > 0:
                cur_thoughts = max(1, min(int(n_thought_steps), int(round(int(n_thought_steps) * replace_frac))))
            else:
                cur_thoughts = max(0, int(n_thought_steps))

            opt.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for micro_idx in range(grad_accum_n):
                prompt, ans_in, ans_tgt, aff, used_mem = _sample_coconut_batch_np(
                    stream,
                    mem_anchors,
                    batch_size=batch_size,
                    seq_len=block_len,
                    replace_frac=replace_frac,
                    device=dev,
                    rng=rng,
                    affect_dim=model.config.affect_dim,
                )
                if used_mem:
                    mem_aligned_batches += 1
                sync_ctx = (
                    no_sync_mod.no_sync()
                    if (is_ddp and micro_idx < grad_accum_n - 1 and hasattr(no_sync_mod, "no_sync"))
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    with autocast_context(dev, amp_dtype):
                        out = train_model(
                            prompt,
                            affect=aff,
                            use_live_memory=False,
                            latent_steps=latent_steps,
                            coconut_thought_steps=cur_thoughts,
                            coconut_suffix_ids=ans_in,
                            coconut_suffix_targets=ans_tgt,
                        )
                        loss = out["loss"] / float(grad_accum_n)
                    if use_scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                accum_loss += float(loss.detach().float().item())

            scale_before = scaler.get_scale() if use_scaler else 1.0
            if use_scaler:
                scaler.unscale_(opt)
                if is_fsdp and fsdp_root is not None and hasattr(fsdp_root, "clip_grad_norm_"):
                    fsdp_root.clip_grad_norm_(grad_clip)
                else:
                    nn.utils.clip_grad_norm_(opt_root.parameters(), grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                if is_fsdp and fsdp_root is not None and hasattr(fsdp_root, "clip_grad_norm_"):
                    fsdp_root.clip_grad_norm_(grad_clip)
                else:
                    nn.utils.clip_grad_norm_(opt_root.parameters(), grad_clip)
                opt.step()
            update_router_bias(model, skipped=use_scaler and scaler.get_scale() < scale_before)

            if is_ddp:
                lv_t = torch.tensor([accum_loss], dtype=torch.float32, device=dev)
                dist.all_reduce(lv_t, op=dist.ReduceOp.SUM)
                lv = float((lv_t / float(world_size)).item())
            else:
                lv = accum_loss
            if first_loss is None:
                first_loss = lv
            last_loss = lv
            if verbose and is_master and (step_i == 1 or step_i == total_steps or step_i % max(1, total_steps // 5) == 0):
                print(
                    f"[Adhara2.5 Coconut] step {step_i}/{total_steps} | stage={stage_idx}/{n_stages} "
                    f"loss={lv:.4f} | thought_steps={cur_thoughts} | lr={cur_lr:.2e}",
                    flush=True,
                )

            if save_every > 0 and step_i % save_every == 0 and step_i < total_steps and (is_master or is_fsdp):
                ckpt_meta = dict(meta)
                if is_master:
                    ckpt_meta.update(
                        {
                            "coconut_steps": int(meta.get("coconut_steps", 0)) + step_i,
                            "coconut_thought_steps": int(n_thought_steps),
                            "coconut_last_loss": round(last_loss, 5),
                        }
                    )
                _save_offline_soul(
                    model,
                    soul_root,
                    tokenizer=tokenizer,
                    extra_meta=ckpt_meta,
                    train_model=fsdp_root if is_fsdp else train_model,
                    is_fsdp=is_fsdp,
                    is_master=is_master,
                )

        if is_ddp:
            dist.barrier()

        saved_path = soul_root / "soul.pt"
        if is_master or is_fsdp:
            if is_master:
                meta.update(
                    {
                        "coconut_steps": int(meta.get("coconut_steps", 0)) + total_steps,
                        "coconut_thought_steps": int(n_thought_steps),
                        "coconut_stages": n_stages,
                        "coconut_mem_aligned_batches": int(mem_aligned_batches),
                        "coconut_last_loss": round(last_loss, 5),
                    }
                )
            saved_path = _save_offline_soul(
                model,
                soul_root,
                tokenizer=tokenizer,
                extra_meta=meta,
                train_model=fsdp_root if is_fsdp else train_model,
                is_fsdp=is_fsdp,
                is_master=is_master,
            )
        if is_ddp:
            dist.barrier()
        return {
            "stage": "coconut",
            "soul_path": str(saved_path),
            "steps_run": total_steps,
            "n_thought_steps": int(n_thought_steps),
            "coconut_stages": n_stages,
            "mem_anchors_found": int(mem_anchors.size),
            "mem_aligned_batches": int(mem_aligned_batches),
            "world_size": world_size,
            "first_loss": round(float(first_loss or 0.0), 5),
            "last_loss": round(last_loss, 5),
        }
    finally:
        cleanup_distributed(is_ddp)


def train_grpo_stage(
    *,
    soul_dir: str | Path,
    corpus_paths: Sequence[str | Path] | None = None,
    grpo_tasks: Sequence[str | Path] | None = None,
    preset: str = "adhara25_reasoner_tiny",
    steps: int = 20,
    tasks_per_step: int = 4,
    group_size: int = 6,
    n_thought_steps: int = 2,
    latent_steps: int | None = None,
    max_new_tokens: int = 64,
    grpo_mode: str = "single",
    max_turns: int = 3,
    external_ratio: float = 1.0,
    use_continuous_thought: bool = False,
    lr: float = 1e-4,
    kl_beta: float = 0.04,
    start_level: int = 1,
    max_level: int = 5,
    use_onsp: bool = True,
    use_fsdp: bool = False,
    ref_cpu_swap: bool = False,
    save_every: int = 0,
    device: str = "auto",
    dtype: str = "auto",
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stage-3 Dreaming RLVR / GRPO Self-Play with Open JSONL Tasks, Multi-Turn Tools, DDP & FSDP."""
    import copy
    from .neurogenic import OrthogonalNullSpaceProjector
    from .rlvr import AdaptiveCurriculumProposer, DreamingGRPOTrainer, load_rlvr_tasks_from_jsonl
    from .sleep_replay import ReplayEpisode, SleepConsolidator, SurpriseReplayBuffer

    mode = str(grpo_mode).strip().lower()
    if mode not in ("single", "agentic", "mixed"):
        raise ValueError(f"unsupported grpo_mode={grpo_mode!r}; expected 'single', 'agentic', or 'mixed'")

    dev, rank, world_size, local_rank, is_ddp = init_distributed(device)
    amp_dtype = resolve_autocast_dtype(dtype, dev)
    is_master = rank == 0
    rank_seed = int(seed) + rank * 9973
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    seed_accelerator(rank_seed, dev)

    soul_root = Path(soul_dir)
    if is_master:
        soul_root.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    try:
        if (soul_root / "soul.pt").is_file():
            model, tokenizer, meta = AdharaNeuralBrain.load_soul(soul_root, device="cpu" if is_ddp and use_fsdp else dev)
        else:
            cfg = NeuralBrainConfig.from_preset(preset)
            tokenizer = ByteBPETokenizer()
            torch.manual_seed(int(seed))
            seed_accelerator(int(seed), dev)
            model = AdharaNeuralBrain(cfg).to("cpu" if is_ddp and use_fsdp else dev)
            torch.manual_seed(rank_seed)
            seed_accelerator(rank_seed, dev)
            meta = {"created_from_scratch": True, "preset": cfg.preset}

        onsp: OrthogonalNullSpaceProjector | None = None
        if use_onsp and (not (use_fsdp and is_ddp)) and corpus_paths:
            anchor_samples = list(iter_corpus_samples(corpus_paths, max_samples=16))
            if anchor_samples:
                eps = [
                    ReplayEpisode(
                        token_ids=s.encode(tokenizer)[: min(64, model.config.max_seq_len)],
                        affect=[],
                        surprise=1.0,
                        reward=1.0,
                        source="grpo_anchor",
                    )
                    for s in anchor_samples[:8]
                ]
                eps = [e for e in eps if len(e.token_ids) >= 4]
                if eps:
                    cons = SleepConsolidator(model, SurpriseReplayBuffer(max_episodes=8))
                    onsp = OrthogonalNullSpaceProjector(max_rank=16, ridge=1e-3, strength=0.9)
                    onsp.fit_from_episodes(model, eps, cons._collate, dev)

        ref_raw: AdharaNeuralBrain | None = None
        if float(kl_beta) > 0.0 and (not ref_cpu_swap or (use_fsdp and is_ddp)):
            ref_raw = copy.deepcopy(model)
            ref_raw.eval()
            for p_ref in ref_raw.parameters():
                p_ref.requires_grad_(False)

        train_model: nn.Module = model
        ref_train_model: nn.Module | None = ref_raw
        is_fsdp = False
        if use_fsdp and is_ddp:
            train_model, is_fsdp = _wrap_fsdp_model(model, device=dev, amp_dtype=amp_dtype, local_rank=local_rank)
            if ref_raw is not None:
                ref_train_model, _ = _wrap_fsdp_model(ref_raw, device=dev, amp_dtype=amp_dtype, local_rank=local_rank)

        enc_fn = lambda s: tokenizer.encode(s, allow_special=False)
        ext_dataset = load_rlvr_tasks_from_jsonl(grpo_tasks) if grpo_tasks else None
        ext_ratio = max(0.0, min(1.0, float(external_ratio)))
        proposer = AdaptiveCurriculumProposer(start_level=start_level, max_level=max_level, seed=rank_seed)
        trainer = DreamingGRPOTrainer(
            train_model,
            decode_fn=lambda ids: tokenizer.decode(ids),
            lr=float(lr),
            group_size=int(group_size),
            kl_beta=float(kl_beta),
            n_thought_steps=int(n_thought_steps),
            latent_steps=latent_steps,
            max_new_tokens=int(max_new_tokens),
            onsp=onsp,
            sync_ddp=(is_ddp and not is_fsdp),
            is_fsdp=is_fsdp,
            ref_model=ref_train_model,
            use_ref_kl=(float(kl_beta) > 0.0),
            amp_dtype=amp_dtype,
        )

        last_rep: dict[str, Any] = {}
        mean_rewards: list[float] = []
        total_steps = max(1, int(steps))
        for step_i in range(1, total_steps + 1):
            batch = []
            if ext_dataset is not None and len(ext_dataset) > 0 and ext_ratio > 0.0:
                n_ext = max(1, min(int(tasks_per_step), int(round(int(tasks_per_step) * ext_ratio))))
                level_cap = proposer.level if (ext_ratio < 1.0 and len(ext_dataset.levels) > 1) else None
                batch.extend(
                    ext_dataset.sample_batch(
                        n_ext,
                        enc_fn,
                        seed=int(seed) + step_i * 53,
                        rank=rank,
                        world_size=world_size,
                        max_level=level_cap,
                    )
                )
            rem = max(0, int(tasks_per_step) - len(batch))
            if rem > 0:
                batch.extend(proposer.sample_batch(rem, encode_fn=enc_fn))

            step_mode = mode if mode != "mixed" else ("agentic" if step_i % 2 == 1 else "single")
            if step_mode == "agentic":
                rep = trainer.agentic_dreaming_step(
                    batch,
                    encode_fn=enc_fn,
                    max_turns=max(1, int(max_turns)),
                    use_continuous_thought=bool(use_continuous_thought),
                    seed=rank_seed + step_i * 31,
                )
            else:
                rep = trainer.dreaming_step(batch, seed=rank_seed + step_i * 31)

            pass_rate_val = float(rep["pass_rate"])
            mean_reward_val = float(rep["mean_reward"])
            if is_ddp:
                stat_t = torch.tensor([pass_rate_val, mean_reward_val], dtype=torch.float32, device=dev)
                dist.all_reduce(stat_t, op=dist.ReduceOp.SUM)
                stat_t /= float(world_size)
                pass_rate_val = float(stat_t[0].item())
                mean_reward_val = float(stat_t[1].item())

            cur_rep = proposer.record_outcome(pass_rate_val)
            mean_rewards.append(mean_reward_val)
            last_rep = {**rep, "step_mode": step_mode, "curriculum": cur_rep}
            if verbose and is_master and (step_i == 1 or step_i == total_steps or step_i % max(1, total_steps // 5) == 0):
                turn_s = f" turns={rep['mean_turns']:.1f}" if "mean_turns" in rep else ""
                print(
                    f"[Adhara2.5 GRPO:{step_mode}] step {step_i}/{total_steps} | lvl={cur_rep['level']} "
                    f"pass={pass_rate_val:.2%} reward={mean_reward_val:.3f}{turn_s} updated={rep['updated']}",
                    flush=True,
                )
            if save_every > 0 and step_i % save_every == 0 and step_i < total_steps and (is_fsdp or is_master):
                ckpt_meta = dict(meta)
                ckpt_meta.update(
                    {
                        "grpo_steps": int(meta.get("grpo_steps", 0)) + step_i,
                        "grpo_final_level": proposer.level,
                        "grpo_mode": mode,
                        "grpo_mean_reward": round(sum(mean_rewards) / float(max(1, len(mean_rewards))), 4),
                        "grpo_onsp_used": bool(onsp is not None and onsp.is_fitted),
                    }
                )
                _save_offline_soul(
                    model,
                    soul_root,
                    tokenizer=tokenizer,
                    extra_meta=ckpt_meta,
                    train_model=train_model,
                    is_fsdp=is_fsdp,
                    is_master=is_master,
                )

        if is_ddp:
            dist.barrier()

        saved_path = soul_root / "soul.pt"
        if is_fsdp or is_master:
            meta.update(
                {
                    "grpo_steps": int(meta.get("grpo_steps", 0)) + total_steps,
                    "grpo_final_level": proposer.level,
                    "grpo_mode": mode,
                    "grpo_external_tasks": len(ext_dataset) if ext_dataset is not None else 0,
                    "grpo_mean_reward": round(sum(mean_rewards) / float(max(1, len(mean_rewards))), 4),
                    "grpo_onsp_used": bool(onsp is not None and onsp.is_fitted),
                }
            )
            saved_path = _save_offline_soul(
                model,
                soul_root,
                tokenizer=tokenizer,
                extra_meta=meta,
                train_model=train_model,
                is_fsdp=is_fsdp,
                is_master=is_master,
            )
        if is_ddp:
            dist.barrier()

        return {
            "stage": "grpo",
            "soul_path": str(saved_path),
            "steps_run": total_steps,
            "grpo_mode": mode,
            "external_tasks_loaded": len(ext_dataset) if ext_dataset is not None else 0,
            "world_size": world_size,
            "final_level": proposer.level,
            "promotions": proposer.promotions,
            "onsp_fitted": bool(onsp is not None and onsp.is_fitted),
            "last_step": last_rep,
        }
    finally:
        cleanup_distributed(is_ddp)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Project Adhara v4.0 / Adhara2.5 dynamic-memory neural brain.")
    p.add_argument("--stage", default="pretrain", choices=["pretrain", "coconut", "grpo"], help="Training stage.")
    p.add_argument("--corpus", nargs="+", default=None, help="Corpus files or directories (.jsonl/.json/.txt).")
    p.add_argument("--soul-dir", required=True, help="Directory to create or resume a soul.")
    p.add_argument("--preset", default="base", choices=sorted(PRESETS), help="Model size preset.")
    p.add_argument("--vocab-size", type=int, default=None, help="Override scratch ByteBPE vocabulary size.")
    p.add_argument("--memory-chunk-size", type=int, default=None, help="Override Titans memory chunk size during training.")
    p.add_argument("--steps", type=int, default=5000, help="Optimizer steps to run.")
    p.add_argument("--schedule-steps", type=int, help="Global pretraining schedule length across runs.")
    p.add_argument("--batch-size", type=int, default=8, help="Micro-batch size.")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps.")
    p.add_argument("--seq-len", type=int, default=None, help="Sequence block length.")
    p.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate.")
    p.add_argument("--min-lr", type=float, default=3e-5, help="Minimum cosine decay learning rate.")
    p.add_argument("--warmup-steps", type=int, default=100, help="Linear warmup steps.")
    p.add_argument("--weight-decay", type=float, default=0.1, help="AdamW weight decay.")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm clip.")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "npu", "cpu"], help="Execution device.")
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="Mixed precision dtype.")
    p.add_argument("--save-every", type=int, default=500, help="Checkpoint interval in steps.")
    p.add_argument("--log-every", type=int, default=50, help="Logging interval in steps.")
    p.add_argument("--max-samples", type=int, default=None, help="Optional cap on loaded corpus samples.")
    p.add_argument("--tokenizer-max-chars", type=int, default=25_000_000, help="Character budget for scratch BPE training.")
    p.add_argument("--tokenizer-version", "--tokenizer-regex", dest="tokenizer_regex", default="v2",
                   choices=["v1", "v2"], help="Unicode scanner version for new tokenizers.")
    p.add_argument("--num-workers", type=int, default=0, help="Parallel tokenization worker processes (0=auto).")
    p.add_argument("--val-split", type=float, default=0.02, help="Hold-out fraction for validation loss.")
    p.add_argument("--rebuild-cache", action="store_true", help="Force re-tokenizing corpus cache.")
    p.add_argument("--eval-prompt", default=None, help="Optional prompt to sample during training logs.")
    p.add_argument("--eval-think", action="store_true", help="Sample eval prompt using <MEM> internal thinking mode.")
    p.add_argument("--grad-checkpoint", action="store_true", help="Enable activation checkpointing (saves VRAM on 12GB GPUs).")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA.")
    p.add_argument("--fsdp", action="store_true", help="Enable PyTorch native FSDP FULL_SHARD across multi-GPU.")
    p.add_argument("--thought-steps", type=int, default=4, help="Continuous latent <MEM> thought steps for coconut/grpo stages.")
    p.add_argument("--coconut-stages", type=int, default=1, help="Progressive Coconut curriculum stages (1=full, >1=staged).")
    p.add_argument("--grpo-group-size", type=int, default=6, help="Group rollout size G for --stage grpo.")
    p.add_argument("--grpo-tasks", nargs="+", default=None, help="External RLVR JSONL task files/dirs for --stage grpo.")
    p.add_argument("--grpo-mode", default="single", choices=["single", "agentic", "mixed"], help="RLVR rollout mode.")
    p.add_argument("--grpo-max-turns", type=int, default=3, help="Max interactive tool turns in agentic/mixed GRPO.")
    p.add_argument("--grpo-max-new-tokens", type=int, default=64, help="Max generated tokens per turn in GRPO.")
    p.add_argument("--grpo-external-ratio", type=float, default=1.0, help="Fraction of external JSONL tasks per GRPO step.")
    p.add_argument("--grpo-agentic-thought", action="store_true", help="Score continuous <MEM> thoughts inside agentic GRPO.")
    p.add_argument("--grpo-kl-beta", type=float, default=0.04, help="KL anchor weight against frozen ref policy in --stage grpo.")
    p.add_argument("--onsp", action="store_true", help="Enable Sketch-ONSP orthogonal null-space protection in --stage grpo.")
    p.add_argument("--patience", type=int, default=0, help="Early-stop after N stale validation evals (0=disabled).")
    p.add_argument("--min-val-delta", type=float, default=0.002, help="Minimum validation loss improvement to reset patience.")
    p.add_argument("--no-restore-best", action="store_true", help="Do not restore best_checkpoint on early stop.")
    p.add_argument("--recall-every", type=int, default=0, help="Train a recall pair every N absolute optimizer steps (0=disabled).")
    p.add_argument("--recall-weight", type=float, default=0.1, help="Multiplier for the mean recall pair loss (0=disabled).")
    p.add_argument("--transfer-every", type=int, default=0, help="Train on a corrected rule and a fresh query every N steps.")
    p.add_argument("--transfer-weight", type=float, default=0.1, help="Weight of the transfer objective (0 disables).")
    p.add_argument("--context-dropout-prob", type=float, default=None, help="Adhara2.5 Context-Dropout fraction (None uses preset default).")
    p.add_argument("--contrastive-weight", type=float, default=0.05, help="Weight for self-supervised SemanticHead InfoNCE loss (0=disabled).")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.stage == "coconut":
        if not args.corpus:
            parser.error("--corpus is required for --stage coconut")
        report = train_coconut_stage(
            corpus_paths=args.corpus,
            soul_dir=args.soul_dir,
            preset=args.preset,
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            seq_len=args.seq_len or 64,
            n_thought_steps=args.thought_steps,
            coconut_stages=args.coconut_stages,
            lr=args.lr,
            min_lr=args.min_lr,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            max_samples=args.max_samples,
            num_workers=args.num_workers,
            rebuild_cache=args.rebuild_cache,
            grad_checkpoint=args.grad_checkpoint,
            use_fsdp=args.fsdp,
            save_every=args.save_every,
            device=args.device,
            dtype=args.dtype,
            seed=args.seed,
            verbose=True,
        )
        print("[Adhara2.5 Coconut] stage complete:", report)
        return
    if args.stage == "grpo":
        report = train_grpo_stage(
            soul_dir=args.soul_dir,
            corpus_paths=args.corpus,
            grpo_tasks=args.grpo_tasks,
            preset=args.preset,
            steps=args.steps,
            group_size=args.grpo_group_size,
            n_thought_steps=args.thought_steps,
            max_new_tokens=args.grpo_max_new_tokens,
            grpo_mode=args.grpo_mode,
            max_turns=args.grpo_max_turns,
            external_ratio=args.grpo_external_ratio,
            use_continuous_thought=bool(args.grpo_agentic_thought),
            lr=args.lr,
            kl_beta=args.grpo_kl_beta,
            use_onsp=bool(args.onsp),
            use_fsdp=bool(args.fsdp),
            save_every=args.save_every,
            device=args.device,
            dtype=args.dtype,
            seed=args.seed,
            verbose=True,
        )
        print("[Adhara2.5 GRPO] stage complete:", report)
        return

    if not args.corpus:
        parser.error("--corpus is required for --stage pretrain")
    try:
        _validate_recall_options(args.recall_every, args.recall_weight)
        _validate_transfer_options(args.transfer_every, args.transfer_weight)
    except ValueError as exc:
        parser.error(str(exc))
    report = train_from_scratch(
        corpus_paths=args.corpus,
        soul_dir=args.soul_dir,
        preset=args.preset,
        vocab_size=args.vocab_size,
        memory_chunk_size=args.memory_chunk_size,
        steps=args.steps,
        schedule_steps=args.schedule_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        device=args.device,
        dtype=args.dtype,
        save_every=args.save_every,
        log_every=args.log_every,
        max_samples=args.max_samples,
        tokenizer_max_chars=args.tokenizer_max_chars,
        tokenizer_regex=args.tokenizer_regex,
        num_workers=args.num_workers,
        val_split=args.val_split,
        rebuild_cache=args.rebuild_cache,
        eval_prompt=args.eval_prompt,
        eval_think=args.eval_think,
        grad_checkpoint=args.grad_checkpoint,
        compile_model=args.compile,
        use_fsdp=args.fsdp,
        patience=args.patience,
        min_val_delta=args.min_val_delta,
        restore_best=not args.no_restore_best,
        recall_every=args.recall_every,
        recall_weight=args.recall_weight,
        transfer_every=args.transfer_every,
        transfer_weight=args.transfer_weight,
        context_dropout_prob=args.context_dropout_prob,
        contrastive_weight=args.contrastive_weight,
        seed=args.seed,
        verbose=True,
    )
    print("[Adhara v4.0] training complete:", report)


if __name__ == "__main__":
    main()
