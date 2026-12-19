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

from .config import BASE_VOCAB_SIZE, EOS_ID, PRESETS, NeuralBrainConfig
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
) -> float:
    if val_stream.shape[0] < seq_len + 2:
        return 0.0
    was_training = model.training
    model.eval()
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
                out = model(x, affect=aff, targets=y, use_live_memory=False)
            losses.append(float(out["loss"].float().item()))
    finally:
        if was_training:
            model.train()
    return sum(losses) / max(1, len(losses))


def _validate_recall_options(recall_every: int, recall_weight: float) -> None:
    if not isinstance(recall_every, int) or recall_every < 0:
        raise ValueError("recall_every must be a non-negative integer")
    if not math.isfinite(recall_weight) or recall_weight < 0:
        raise ValueError("recall_weight must be finite and non-negative")


def _recall_pair_index(absolute_step: int, every: int, rank: int, world_size: int) -> int:
    # Pair kinds cycle by index modulo three. Give each rank a stride coprime to three.
    stride = world_size + (world_size % 3 == 0)
    return (absolute_step // every - 1) * stride + rank


def _backward_recall_pair(
    model: AdharaNeuralBrain,
    tokenizer: ByteBPETokenizer,
    *,
    pair_index: int,
    seed: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    scaler: Any,
    weight: float,
) -> torch.Tensor:
    from .recall import encode_recall, recall_loss, recall_pair

    pair_loss = torch.zeros((), dtype=torch.float32, device=device)
    for case in recall_pair(pair_index, split="train", seed=seed):
        writes, x, y = encode_recall(case, tokenizer, device)
        with autocast_context(device, amp_dtype):
            out = model(x, recall_writes=writes)
            loss = recall_loss(out["logits"], y)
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
) -> Path:
    if is_fsdp and train_model is not None:
        from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, StateDictType

        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(train_model, StateDictType.FULL_STATE_DICT, cfg):
            full_sd = train_model.state_dict()
        if not is_master:
            return soul_dir / "soul.pt"
        return model.save_soul(soul_dir, tokenizer=tokenizer, extra_meta=extra_meta, state_dict_override=full_sd)

    if all(
        (not getattr(block.memory, "grown_banks", ())) and int(block.memory.live_updates.item()) == 0
        for block in model.blocks
        if block.memory is not None
    ):
        model.sync_live_memory_from_init()
    return model.save_soul(soul_dir, tokenizer=tokenizer, extra_meta=extra_meta)


def _wrap_fsdp_model(
    model: AdharaNeuralBrain,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    local_rank: int,
) -> tuple[nn.Module, bool]:
    """Wrap model with PyTorch native FSDP (per-AdharaBlock sharding) for 10B-30B multi-GPU scaling."""
    try:
        import functools
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

        from .model import AdharaBlock

        mp = (
            MixedPrecision(param_dtype=amp_dtype, reduce_dtype=amp_dtype, buffer_dtype=amp_dtype)
            if amp_dtype in (torch.bfloat16, torch.float16)
            else None
        )
        wrap_policy = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={AdharaBlock})
        dev_id = local_rank if device.type == "cuda" else None
        wrapped = FSDP(
            model,
            auto_wrap_policy=wrap_policy,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=mp,
            device_id=dev_id,
            use_orig_params=True,
        )
        return wrapped, True
    except Exception:
        return model, False


def train_from_scratch(
    *,
    corpus_paths: Sequence[str | Path],
    soul_dir: str | Path,
    preset: str = "base",
    vocab_size: int | None = None,
    memory_chunk_size: int | None = None,
    steps: int = 2000,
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
    context_dropout_prob: float | None = None,
    contrastive_weight: float = 0.05,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train Adhara v4.3 from scratch or resume across CUDA, Huawei Ascend NPU, CPU, and multi-card DDP."""
    _validate_recall_options(recall_every, recall_weight)
    recall_enabled = recall_every > 0 and recall_weight > 0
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
            model, tokenizer, meta = AdharaNeuralBrain.load_soul(soul_root, device=dev)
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
            model = AdharaNeuralBrain(config).to(dev)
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

        train_model: nn.Module = model
        if compile_model and dev.type == "cuda" and hasattr(torch, "compile"):
            try:
                train_model = torch.compile(model)
            except Exception as exc:
                if verbose and is_master:
                    print(f"[Adhara v4.3] torch.compile unavailable ({exc}); falling back to eager mode.", flush=True)
                train_model = model
        elif compile_model and dev.type == "npu" and verbose and is_master:
            print("[Adhara v4.3] skipping CUDA torch.compile on Ascend NPU (using native CANN eager mode).", flush=True)

        is_fsdp = False
        if is_ddp and use_fsdp:
            train_model, is_fsdp = _wrap_fsdp_model(model, device=dev, amp_dtype=amp_dtype, local_rank=local_rank)
            if is_fsdp and verbose and is_master:
                print("[Adhara2.5] enabled native PyTorch FSDP (FULL_SHARD per-AdharaBlock).", flush=True)
        if is_ddp and not is_fsdp:
            # When affect_dim != 4, every slow parameter participates in each LM step.
            # Disabling find_unused_parameters avoids PyTorch 2.1 + NPU DDP retaining
            # gradient-checkpointed layer graphs across backward (~18 GB HBM saved on 910A).
            find_unused = config.affect_dim == 4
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
        opt_root = train_model if is_fsdp else model
        decay_params = [p for _, p in opt_root.named_parameters() if p.requires_grad and p.ndim >= 2]
        no_decay_params = [p for _, p in opt_root.named_parameters() if p.requires_grad and p.ndim < 2]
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
        # Keep learned memory priors bounded so deep layers cannot blow up FP16 activations/grads
        for _blk in model.blocks:
            if _blk.memory is not None:
                _blk.memory.clamp_prior_norms()
        eff_ctx_drop = (
            float(context_dropout_prob)
            if context_dropout_prob is not None
            else float(getattr(config, "context_dropout_prob", 0.0))
        )
        eff_ctx_drop = max(0.0, min(1.0, eff_ctx_drop))
        eff_contrastive = max(0.0, float(contrastive_weight))
        rng = np.random.default_rng(seed + prior_steps + rank * 9973)

        train_model.train()
        first_loss: float | None = None
        last_loss: float = 0.0
        last_val_loss: float = 0.0
        last_surprise: float = 0.0
        recall_metrics = {
            "last_recall_loss": meta.get("last_recall_loss"),
            "recall_pairs_seen": int(meta.get("recall_pairs_seen", 0)),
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

        for step in range(1, int(steps) + 1):
            actual_steps = step
            absolute_step = prior_steps + step
            cur_lr = _cosine_lr(step - 1, int(steps), warmup_steps, lr, min_lr)
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            pair_loss = None
            if recall_enabled and absolute_step % recall_every == 0:
                sync_ctx = train_model.no_sync() if is_ddp else contextlib.nullcontext()
                with sync_ctx:
                    pair_loss = _backward_recall_pair(
                        model,
                        tokenizer,
                        pair_index=_recall_pair_index(absolute_step, recall_every, rank, world_size),
                        seed=seed,
                        device=dev,
                        amp_dtype=amp_dtype,
                        scaler=scaler,
                        weight=recall_weight,
                    )
                if use_scaler:
                    clear_spurious_npu_overflow(dev, model.parameters())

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
                    train_model.no_sync()
                    if (is_ddp and micro_idx < grad_accum_n - 1 and hasattr(train_model, "no_sync"))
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
                    with autocast_context(dev, amp_dtype):
                        if use_ctx_drop:
                            split_lo = max(4, block_len // 4)
                            split_hi = max(split_lo + 1, (3 * block_len) // 4)
                            s_idx = int(step_rng.integers(split_lo, split_hi))
                            out = model.forward_context_dropout(x, affect=aff, targets=y, split_idx=s_idx)
                        else:
                            out = train_model(x, affect=aff, targets=y, use_live_memory=False)
                        loss = out["loss"] / float(grad_accum_n)
                        if (
                            model.semantic_head is not None
                            and eff_contrastive > 0.0
                            and batch_size >= 2
                            and micro_idx == 0
                            and (step % 4 == 0 or step == 1)
                            and block_len >= 16
                        ):
                            span = min(64, max(8, block_len // 2))
                            shift = max(2, span // 4)
                            view_a = x[:, :span]
                            view_b = x[:, shift : shift + span]
                            if view_b.shape[1] == span:
                                loss = loss + (eff_contrastive / float(grad_accum_n)) * model.contrastive_loss(
                                    view_a, view_b
                                )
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
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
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
                if is_fsdp and hasattr(train_model, "clip_grad_norm_"):
                    train_model.clip_grad_norm_(grad_clip)
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            for _blk in model.blocks:
                if _blk.memory is not None:
                    _blk.memory.clamp_prior_norms()

            if pair_loss is not None:
                if is_ddp:
                    dist.all_reduce(pair_loss, op=dist.ReduceOp.SUM)
                    pair_loss.div_(world_size)
                recall_metrics["last_recall_loss"] = float(pair_loss.item())
                recall_metrics["recall_pairs_seen"] += world_size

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
                if is_master:
                    elapsed = max(1e-6, time.perf_counter() - t_train)
                    tok_s = (step * tokens_per_step) / elapsed
                    eta_min = ((steps - step) / max(1e-6, step / elapsed)) / 60.0
                    if val_stream.shape[0] > 0:
                        last_val_loss = _evaluate_val_loss(
                            model,
                            val_stream,
                            batch_size=batch_size,
                            seq_len=block_len,
                            device=dev,
                            amp_dtype=amp_dtype,
                            eval_batches=6,
                        )
                        train_model.train()
                        if last_val_loss > 0.0:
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
                                    _save_offline_soul(model, best_dir, tokenizer=tokenizer, extra_meta=best_meta)
                                    best_saved = True
                            elif step > max(warmup_steps, 1):
                                stale_evals += 1

                    preview = ""
                    preview_thought = ""
                    if eval_prompt:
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
                        if recall_metrics["last_recall_loss"] is not None:
                            recall_str = (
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

            if is_master and save_every > 0 and step % save_every == 0 and step < steps:
                ckpt_meta = dict(meta)
                ckpt_meta.update(
                    {
                        "train_steps": prior_steps + step,
                        "last_loss": last_loss,
                        "last_val_loss": last_val_loss,
                        "tokens_seen": int(meta.get("tokens_seen", 0)) + step * tokens_per_step,
                        **recall_metrics,
                    }
                )
                _save_offline_soul(model, soul_root, tokenizer=tokenizer, extra_meta=ckpt_meta)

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
        if is_master:
            if early_stopped and restore_best and best_saved:
                best_model, _, best_meta = AdharaNeuralBrain.load_soul(best_dir, device=dev)
                model.load_state_dict(best_model.state_dict(), strict=True)
                last_val_loss = float(best_meta.get("last_val_loss", best_val_loss))
                if verbose:
                    print(
                        f"[Adhara v4.3] restored best checkpoint (val_loss={last_val_loss:.4f} @ step {best_val_step})",
                        flush=True,
                    )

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
            saved_path = _save_offline_soul(
                model,
                soul_root,
                tokenizer=tokenizer,
                extra_meta=meta,
                train_model=train_model,
                is_fsdp=is_fsdp,
                is_master=is_master,
            )
        elif is_fsdp:
            _save_offline_soul(
                model,
                soul_root,
                tokenizer=tokenizer,
                extra_meta=meta,
                train_model=train_model,
                is_fsdp=True,
                is_master=False,
            )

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
            "params": model.parameter_summary(),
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
    seq_len: int = 64,
    n_thought_steps: int = 4,
    latent_steps: int | None = None,
    lr: float = 2e-4,
    grad_clip: float = 1.0,
    device: str = "auto",
    dtype: str = "auto",
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stage-2 Coconut Continuous Latent <MEM> Curriculum training on real corpus sequences.

    Replaces mid-sequence bridging tokens with M differentiable continuous latent thought steps
    (``forward_with_continuous_thought``) and optimizes exact cross-entropy on the answer suffix,
    training ``thought_proj``, ``latent_core``, and backbone end-to-end.
    """
    dev = resolve_device(device)
    amp_dtype = resolve_autocast_dtype(dtype, dev)
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    soul_root = Path(soul_dir)
    soul_root.mkdir(parents=True, exist_ok=True)

    if (soul_root / "soul.pt").is_file():
        model, tokenizer, meta = AdharaNeuralBrain.load_soul(soul_root, device=dev)
    else:
        cfg = NeuralBrainConfig.from_preset(preset)
        tokenizer = ByteBPETokenizer()
        model = AdharaNeuralBrain(cfg).to(dev)
        meta = {"created_from_scratch": True, "preset": cfg.preset}

    samples = list(iter_corpus_samples(corpus_paths, max_samples=4096))
    if not samples:
        raise ValueError(f"no corpus samples found for Coconut stage in {list(corpus_paths)}")
    stream = _encode_samples_to_array(samples, tokenizer, num_workers=1)
    block_len = max(16, min(int(model.config.max_seq_len), int(seq_len)))

    model.train()
    opt = make_adamw_optimizer(
        [p for p in model.parameters() if p.requires_grad], device=dev, lr=float(lr), betas=(0.9, 0.95)
    )
    first_loss: float | None = None
    last_loss = 0.0

    for step_i in range(1, max(1, int(steps)) + 1):
        x, y, aff = _sample_batch_np(
            stream,
            batch_size=batch_size,
            seq_len=block_len,
            device=dev,
            rng=rng,
            affect_dim=model.config.affect_dim,
        )
        split = max(4, min(block_len - 4, block_len // 2))
        prompt = x[:, :split]
        ans_in = x[:, split:]
        ans_tgt = y[:, split:]

        with autocast_context(dev, amp_dtype):
            pref = model.forward_with_continuous_thought(
                prompt,
                n_thought_steps=n_thought_steps,
                affect=aff,
                use_live_memory=False,
                latent_steps=latent_steps,
            )
            first_logit = pref["logits"][:, -1:, :]
            if ans_in.shape[1] > 1:
                rest = model(
                    ans_in[:, :-1],
                    affect=aff,
                    use_live_memory=False,
                    past_kv=pref["present_kv"],
                    isolate_documents=False,
                    latent_steps=latent_steps,
                )
                logits = torch.cat([first_logit, rest["logits"]], dim=1)
            else:
                logits = first_logit
            loss = torch.nn.functional.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                ans_tgt[:, : logits.shape[1]].reshape(-1),
            )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()

        lv = float(loss.detach().item())
        if first_loss is None:
            first_loss = lv
        last_loss = lv
        if verbose and (step_i == 1 or step_i == steps or step_i % max(1, steps // 5) == 0):
            print(f"[Adhara2.5 Coconut] step {step_i}/{steps} | loss={lv:.4f} | thought_steps={n_thought_steps}", flush=True)

    meta.update(
        {
            "coconut_steps": int(meta.get("coconut_steps", 0)) + int(steps),
            "coconut_thought_steps": int(n_thought_steps),
            "coconut_last_loss": round(last_loss, 5),
        }
    )
    saved_path = _save_offline_soul(model, soul_root, tokenizer=tokenizer, extra_meta=meta)
    return {
        "stage": "coconut",
        "soul_path": str(saved_path),
        "steps_run": int(steps),
        "n_thought_steps": int(n_thought_steps),
        "first_loss": round(float(first_loss or 0.0), 5),
        "last_loss": round(last_loss, 5),
    }


def train_grpo_stage(
    *,
    soul_dir: str | Path,
    corpus_paths: Sequence[str | Path] | None = None,
    preset: str = "adhara25_reasoner_tiny",
    steps: int = 20,
    tasks_per_step: int = 4,
    group_size: int = 6,
    n_thought_steps: int = 2,
    latent_steps: int | None = None,
    max_new_tokens: int = 16,
    lr: float = 1e-4,
    start_level: int = 1,
    max_level: int = 5,
    use_onsp: bool = True,
    device: str = "auto",
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stage-3 Dreaming RLVR / GRPO Self-Play with Adaptive Curriculum & optional Sketch-ONSP."""
    from .neurogenic import OrthogonalNullSpaceProjector
    from .rlvr import AdaptiveCurriculumProposer, DreamingGRPOTrainer
    from .sleep_replay import ReplayEpisode, SleepConsolidator, SurpriseReplayBuffer

    dev = resolve_device(device)
    torch.manual_seed(int(seed))
    soul_root = Path(soul_dir)
    soul_root.mkdir(parents=True, exist_ok=True)

    if (soul_root / "soul.pt").is_file():
        model, tokenizer, meta = AdharaNeuralBrain.load_soul(soul_root, device=dev)
    else:
        cfg = NeuralBrainConfig.from_preset(preset)
        tokenizer = ByteBPETokenizer()
        model = AdharaNeuralBrain(cfg).to(dev)
        meta = {"created_from_scratch": True, "preset": cfg.preset}

    onsp: OrthogonalNullSpaceProjector | None = None
    if use_onsp and corpus_paths:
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

    proposer = AdaptiveCurriculumProposer(start_level=start_level, max_level=max_level, seed=seed)
    trainer = DreamingGRPOTrainer(
        model,
        decode_fn=lambda ids: tokenizer.decode(ids),
        lr=float(lr),
        group_size=int(group_size),
        n_thought_steps=int(n_thought_steps),
        latent_steps=latent_steps,
        max_new_tokens=int(max_new_tokens),
        onsp=onsp,
    )

    last_rep: dict[str, Any] = {}
    mean_rewards: list[float] = []
    for step_i in range(1, max(1, int(steps)) + 1):
        batch = proposer.sample_batch(tasks_per_step, encode_fn=lambda s: tokenizer.encode(s, allow_special=False))
        rep = trainer.dreaming_step(batch, seed=int(seed) + step_i * 31)
        cur_rep = proposer.record_outcome(float(rep["pass_rate"]))
        mean_rewards.append(float(rep["mean_reward"]))
        last_rep = {**rep, "curriculum": cur_rep}
        if verbose and (step_i == 1 or step_i == steps or step_i % max(1, steps // 5) == 0):
            print(
                f"[Adhara2.5 GRPO] step {step_i}/{steps} | lvl={cur_rep['level']} "
                f"pass={rep['pass_rate']:.2%} reward={rep['mean_reward']:.3f} updated={rep['updated']}",
                flush=True,
            )

    meta.update(
        {
            "grpo_steps": int(meta.get("grpo_steps", 0)) + int(steps),
            "grpo_final_level": proposer.level,
            "grpo_mean_reward": round(sum(mean_rewards) / float(max(1, len(mean_rewards))), 4),
            "grpo_onsp_used": bool(onsp is not None and onsp.is_fitted),
        }
    )
    saved_path = _save_offline_soul(model, soul_root, tokenizer=tokenizer, extra_meta=meta)
    return {
        "stage": "grpo",
        "soul_path": str(saved_path),
        "steps_run": int(steps),
        "final_level": proposer.level,
        "promotions": proposer.promotions,
        "onsp_fitted": bool(onsp is not None and onsp.is_fitted),
        "last_step": last_rep,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Project Adhara v4.0 / Adhara2.5 dynamic-memory neural brain.")
    p.add_argument("--stage", default="pretrain", choices=["pretrain", "coconut", "grpo"], help="Training stage.")
    p.add_argument("--corpus", nargs="+", default=None, help="Corpus files or directories (.jsonl/.json/.txt).")
    p.add_argument("--soul-dir", required=True, help="Directory to create or resume a soul.")
    p.add_argument("--preset", default="base", choices=sorted(PRESETS), help="Model size preset.")
    p.add_argument("--vocab-size", type=int, default=None, help="Override scratch ByteBPE vocabulary size.")
    p.add_argument("--memory-chunk-size", type=int, default=None, help="Override Titans memory chunk size during training.")
    p.add_argument("--steps", type=int, default=5000, help="Optimizer steps to run.")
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
    p.add_argument("--num-workers", type=int, default=0, help="Parallel tokenization worker processes (0=auto).")
    p.add_argument("--val-split", type=float, default=0.02, help="Hold-out fraction for validation loss.")
    p.add_argument("--rebuild-cache", action="store_true", help="Force re-tokenizing corpus cache.")
    p.add_argument("--eval-prompt", default=None, help="Optional prompt to sample during training logs.")
    p.add_argument("--eval-think", action="store_true", help="Sample eval prompt using <MEM> internal thinking mode.")
    p.add_argument("--grad-checkpoint", action="store_true", help="Enable activation checkpointing (saves VRAM on 12GB GPUs).")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA.")
    p.add_argument("--fsdp", action="store_true", help="Enable PyTorch native FSDP FULL_SHARD across multi-GPU.")
    p.add_argument("--thought-steps", type=int, default=4, help="Continuous latent <MEM> thought steps for coconut/grpo stages.")
    p.add_argument("--grpo-group-size", type=int, default=6, help="Group rollout size G for --stage grpo.")
    p.add_argument("--onsp", action="store_true", help="Enable Sketch-ONSP orthogonal null-space protection in --stage grpo.")
    p.add_argument("--patience", type=int, default=0, help="Early-stop after N stale validation evals (0=disabled).")
    p.add_argument("--min-val-delta", type=float, default=0.002, help="Minimum validation loss improvement to reset patience.")
    p.add_argument("--no-restore-best", action="store_true", help="Do not restore best_checkpoint on early stop.")
    p.add_argument("--recall-every", type=int, default=0, help="Train a recall pair every N absolute optimizer steps (0=disabled).")
    p.add_argument("--recall-weight", type=float, default=0.1, help="Multiplier for the mean recall pair loss (0=disabled).")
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
            seq_len=args.seq_len or 64,
            n_thought_steps=args.thought_steps,
            lr=args.lr,
            grad_clip=args.grad_clip,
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
            preset=args.preset,
            steps=args.steps,
            group_size=args.grpo_group_size,
            n_thought_steps=args.thought_steps,
            lr=args.lr,
            use_onsp=bool(args.onsp),
            device=args.device,
            seed=args.seed,
            verbose=True,
        )
        print("[Adhara2.5 GRPO] stage complete:", report)
        return

    if not args.corpus:
        parser.error("--corpus is required for --stage pretrain")
    try:
        _validate_recall_options(args.recall_every, args.recall_weight)
    except ValueError as exc:
        parser.error(str(exc))
    report = train_from_scratch(
        corpus_paths=args.corpus,
        soul_dir=args.soul_dir,
        preset=args.preset,
        vocab_size=args.vocab_size,
        memory_chunk_size=args.memory_chunk_size,
        steps=args.steps,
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
        context_dropout_prob=args.context_dropout_prob,
        contrastive_weight=args.contrastive_weight,
        seed=args.seed,
        verbose=True,
    )
    print("[Adhara v4.0] training complete:", report)


if __name__ == "__main__":
    main()
