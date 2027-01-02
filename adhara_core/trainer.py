"""Progressive SSE pretraining & dual-state episodic correction meta-trainer for Adhara-SRG."""

from __future__ import annotations

import math
import random
import signal
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .config import AI_ID, BOS_ID, EOS_ID, MEM_ID, PAD_ID, SEP_ID, SYS_ID, USER_ID
from .corpus import iter_corpus_samples
from .device_utils import (
    autocast_context,
    clear_spurious_npu_overflow,
    make_adamw_optimizer,
    make_grad_scaler,
    resolve_autocast_dtype,
    resolve_device,
    seed_accelerator,
)
from .model import AdharaSRG
from .streaming import TokenShards
from .training_state import (
    PARALLELISM_MODES,
    clip_grad_norm,
    is_fsdp,
    layout,
    load_training,
    restore_progress,
    save_training,
    sync_and_flush_routing_stats,
    sync_routing,
    unwrap_fsdp_model,
    wrap,
)
from .tokenizer import ByteBPETokenizer


@dataclass
class ExpansionTrainConfig:
    steps: int = 200
    batch_size: int = 4
    seq_len: int = 128
    grad_accum: int = 1
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 20
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "auto"
    dtype: str = "auto"
    gradient_checkpointing: bool = False
    expansion_steps: tuple[int, ...] = ()
    expansion_split_count: int | None = None
    freeze_oldest_after_pages: int | None = None
    randomized_steps: bool = False
    min_train_steps: int | None = None
    max_train_steps: int | None = None
    log_every: int = 20
    checkpoint_path: str | None = None
    checkpoint_every: int = 0
    resume_from: str | None = None
    stop_after: int | None = None
    tokenizer_digest: str = ""
    lr_schedule: str = "cosine"
    decay_steps: int = 0
    parallelism: str = "ddp"
    resume_weights_only: bool = False
    elastic_resume: bool = False
    max_wall_minutes: float = 0.0
    halt_loss_weight: float = 0.0


@dataclass
class SFTTrainConfig:
    steps: int = 200
    batch_size: int = 4
    seq_len: int = 256
    grad_accum: int = 1
    lr: float = 2e-5
    min_lr: float = 2e-6
    warmup_steps: int = 20
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "auto"
    dtype: str = "auto"
    gradient_checkpointing: bool = False
    randomized_steps: bool = False
    min_train_steps: int | None = None
    max_train_steps: int | None = None
    log_every: int = 20
    lr_schedule: str = "cosine"
    decay_steps: int = 0
    parallelism: str = "ddp"
    supervise_thinking: bool = True
    think_loss_weight: float = 1.0
    fallback_unmarked_prose: bool = False
    halt_loss_weight: float = 0.0


@dataclass
class SFTTrainReport:
    final_loss: float
    steps_run: int = 0
    loss_history: list[float] = field(default_factory=list)
    supervised_tokens: int = 0
    total_tokens: int = 0
    supervised_token_ratio: float = 0.0
    final_halt_loss: float | None = None
    final_params: dict[str, int | str] = field(default_factory=dict)


@dataclass
class EpisodicMetaSample:
    """One history-free episodic learning / correction meta-training item."""

    teach_ids: list[int]
    query_prompt_ids: list[int]
    answer_ids: list[int]
    distractor_answer_ids: list[int] | None = None
    should_write: bool = True
    category: str = ""
    boundary_token: int | None = None


@dataclass
class ExpansionTrainReport:
    final_loss: float
    steps_run: int = 0
    loss_history: list[float] = field(default_factory=list)
    expansion_events: list[dict[str, Any]] = field(default_factory=list)
    initial_params: dict[str, int | str] = field(default_factory=dict)
    final_params: dict[str, int | str] = field(default_factory=dict)
    stopped_early: bool = False
    stop_reason: str = ""


def _cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup: int) -> float:
    if warmup > 0 and step < warmup:
        return max_lr * float(step + 1) / float(warmup)
    denom = max(1, total_steps - warmup)
    progress = min(1.0, max(0.0, float(step - warmup) / float(denom)))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _wsd_lr(
    step: int,
    total_steps: int,
    max_lr: float,
    min_lr: float,
    warmup: int,
    decay_steps: int,
) -> float:
    if warmup > 0 and step < warmup:
        return max_lr * float(step + 1) / float(warmup)
    if decay_steps <= 0 or step < total_steps - decay_steps:
        return max_lr
    decay_start = max(warmup, total_steps - decay_steps)
    denom = max(1, total_steps - decay_start)
    progress = min(1.0, max(0.0, float(step - decay_start) / float(denom)))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _scheduled_lr(
    step: int,
    total_steps: int,
    max_lr: float,
    min_lr: float,
    warmup: int,
    schedule: str,
    decay_steps: int,
) -> float:
    if schedule == "wsd":
        return _wsd_lr(step, total_steps, max_lr, min_lr, warmup, decay_steps)
    return _cosine_lr(step, total_steps, max_lr, min_lr, warmup)


def mask_assistant_targets(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    supervise_thinking: bool = True,
    think_weight: float = 1.0,
    fallback_unmarked_prose: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask targets to assistant replies and optional <MEM> thinking spans.

    Transition tokens <MEM> and <AI> are also supervised so autonomous thinking selection is trained.
    """
    if think_weight < 0.0 or not math.isfinite(think_weight):
        raise ValueError("think_weight must be finite and nonnegative")
    seq = torch.cat([x[:, :1], y], dim=1)
    is_start_think = seq == MEM_ID
    is_start_reply = seq == AI_ID
    is_reset_here = (seq == BOS_ID) | (seq == USER_ID) | (seq == SYS_ID) | (seq == PAD_ID) | (seq == -100)
    is_reset_after = (seq == EOS_ID) | (seq == SEP_ID)
    reset_from_prev_end = F.pad(is_reset_after[:, :-1], (1, 0), value=False)
    is_event = is_start_think | is_start_reply | is_reset_here | reset_from_prev_end
    is_event[:, 0] = True

    event_state = torch.zeros_like(seq)
    event_state = torch.where(is_start_think, torch.ones_like(seq), event_state)
    event_state = torch.where(is_start_reply, torch.full_like(seq, 2), event_state)

    idx = torch.arange(seq.shape[1], device=seq.device).unsqueeze(0).expand_as(seq)
    last_idx = torch.where(is_event, idx, torch.full_like(idx, -1)).cummax(dim=1).values
    y_state = event_state.gather(1, last_idx)[:, 1:]

    valid_tok = (y != -100) & (y != PAD_ID)
    reply_mask = (y_state == 2) & valid_tok
    weights = torch.zeros(y.shape, device=y.device, dtype=torch.float32)
    weights = torch.where(reply_mask, torch.ones_like(weights), weights)
    if supervise_thinking and think_weight > 0.0:
        think_mask = (y_state == 1) & valid_tok
        weights = torch.where(think_mask, torch.full_like(weights, float(think_weight)), weights)

    if fallback_unmarked_prose:
        has_chat = ((seq == USER_ID) | (seq == AI_ID) | (seq == MEM_ID) | (seq == SYS_ID)).any(dim=1, keepdim=True)
        prose_mask = (~has_chat) & valid_tok & (y != BOS_ID)
        weights = torch.where(prose_mask, torch.ones_like(weights), weights)

    masked_y = torch.where(weights > 0, y, torch.full_like(y, -100))
    return masked_y, weights


def _canonical_param_name(name: str) -> str:
    """Strip FSDP / torch.compile wrapper segments to recover canonical parameter paths."""
    cleaned = name
    for prefix in ("_fsdp_wrapped_module.", "_orig_mod.", "module."):
        cleaned = cleaned.replace(prefix, "")
    return cleaned


def _collect_no_decay_names(model: torch.nn.Module) -> set[str]:
    """Classify no-decay parameters BEFORE FSDP wrapping while full parameter dimensions are intact."""
    no_decay: set[str] = set()
    for name, p in model.named_parameters():
        cname = _canonical_param_name(name)
        if p.dim() < 2 or "norm" in cname or "bias" in cname or "k_in" in cname or "op_keys" in cname:
            no_decay.add(cname)
    return no_decay


def _mtp_stage_valid_weights(
    model: AdharaSRG,
    x: torch.Tensor,
    targets: torch.Tensor,
    target_weights: torch.Tensor | None = None,
) -> list[float]:
    """Compute exact per-stage valid MTP weight denominators matching MultiTokenPredictor.compute_loss."""
    n_mtp = len(model.mtp_head.mtp_stages) if (model.mtp_head is not None and float(model.config.mtp_loss_weight) > 0.0) else 0
    if n_mtp == 0:
        return []
    cur_targets = targets
    cur_docs = model.infer_doc_ids(x)
    cur_weights = target_weights
    cur_valid_row: torch.Tensor | None = None
    denoms: list[float] = []
    for _ in range(n_mtp):
        if cur_targets.shape[1] <= 1:
            denoms.append(0.0)
            continue
        tok_in = cur_targets[:, :-1]
        tgt_next = cur_targets[:, 1:]
        next_docs = cur_docs[:, 1:]
        next_weights = cur_weights[:, 1:] if cur_weights is not None else None
        valid_in = (tok_in != -100) & (tok_in != PAD_ID)
        if cur_valid_row is not None:
            valid_in = valid_in & cur_valid_row[:, :-1]
        valid_pair = valid_in & (cur_docs[:, :-1] == cur_docs[:, 1:])
        eff_tgt = torch.where(valid_pair & (tgt_next != PAD_ID), tgt_next, torch.full_like(tgt_next, -100))
        if next_weights is None:
            denoms.append(float((eff_tgt != -100).sum().item()))
        else:
            denoms.append(float((next_weights.float() * (eff_tgt != -100).float()).sum().item()))
        invalid_ids = -(
            torch.arange(1, tok_in.shape[1] + 1, device=cur_docs.device, dtype=torch.long)
            .unsqueeze(0)
            .expand_as(valid_pair)
        )
        cur_docs = torch.where(valid_pair, next_docs, invalid_ids)
        cur_targets = eff_tgt
        cur_weights = next_weights
        cur_valid_row = valid_pair
    return denoms


def _build_param_groups(
    model: torch.nn.Module,
    weight_decay: float,
    *,
    no_decay_names: set[str] | None = None,
) -> list[dict[str, Any]]:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        cname = _canonical_param_name(name)
        if no_decay_names is not None:
            is_no_decay = cname in no_decay_names
        else:
            is_no_decay = p.dim() < 2 or "norm" in cname or "bias" in cname or "k_in" in cname or "op_keys" in cname
        if is_no_decay:
            no_decay.append(p)
        else:
            decay.append(p)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def pack_token_stream(
    texts: Sequence[str] | None,
    tokenizer: ByteBPETokenizer,
    *,
    corpus_paths: Sequence[str | Path] | None = None,
    max_samples: int | None = None,
) -> torch.Tensor:
    """Encode raw texts or corpus files into one packed document-delimited token stream."""
    stream: list[int] = []
    if texts:
        for text in texts:
            s = text.strip()
            if not s:
                continue
            stream.append(BOS_ID)
            stream.extend(tokenizer.encode(s, allow_special=True))
            stream.append(EOS_ID)
    if corpus_paths:
        for sample in iter_corpus_samples(corpus_paths, max_samples=max_samples):
            ids = sample.encode(tokenizer)
            if ids:
                stream.extend(ids)
    if len(stream) < 8:
        raise ValueError("token stream is too short; provide non-empty texts or corpus_paths")
    return torch.tensor(stream, dtype=torch.long)


def sample_packed_batch(
    token_stream: torch.Tensor,
    batch_size: int,
    seq_len: int,
    rng: random.Random,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random packed windows with <BOS> boundary target masking."""
    total = int(token_stream.shape[0])
    if total <= seq_len + 1:
        reps = (seq_len + 2 + total - 1) // total
        token_stream = token_stream.repeat(reps)
        total = int(token_stream.shape[0])

    max_start = total - seq_len - 1
    xs = []
    ys = []
    for _ in range(batch_size):
        start = rng.randint(0, max_start)
        chunk = token_stream[start : start + seq_len + 1]
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    x = torch.stack(xs, dim=0).to(device)
    y = torch.stack(ys, dim=0).to(device)
    y = torch.where(y == BOS_ID, torch.full_like(y, -100), y)
    return x, y


def sync_optimizer_after_expansion(
    old_optimizer: torch.optim.Optimizer,
    model: AdharaSRG,
    *,
    device: torch.device,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Rebuild optimizer after SSE page growth or INT8 freeze while preserving existing AdamW moments."""
    saved_state: dict[int, dict[str, Any]] = {}
    for p, st in old_optimizer.state.items():
        if p.requires_grad:
            saved_state[id(p)] = st

    new_opt = make_adamw_optimizer(
        _build_param_groups(model, weight_decay),
        device=device,
        lr=lr,
    )
    use_fused = bool(new_opt.defaults.get("fused", False))
    for group in new_opt.param_groups:
        for p in group["params"]:
            st = saved_state.get(id(p))
            if st is not None:
                restored: dict[str, Any] = {}
                for k, v in st.items():
                    if isinstance(v, torch.Tensor):
                        target_dev = (p.device if use_fused else torch.device("cpu")) if k == "step" else p.device
                        restored[k] = v.to(device=target_dev)
                    else:
                        restored[k] = v
                new_opt.state[p] = restored
    return new_opt


def train_with_expansion(
    model: AdharaSRG,
    token_stream: torch.Tensor | TokenShards,
    train_cfg: ExpansionTrainConfig,
) -> ExpansionTrainReport:
    """Train Adhara-SRG with scheduled non-zero Subspace Split Expansion (SSE) page growth."""
    device = resolve_device(train_cfg.device)
    amp_dtype = resolve_autocast_dtype(train_cfg.dtype, device)
    use_scaler = amp_dtype == torch.float16
    rank, world = layout()
    if world > 1 and device.type in ("cuda", "npu") and device.index is None:
        if device.type == "cuda":
            device = torch.device("cuda", torch.cuda.current_device())
        elif hasattr(torch, "npu"):
            device = torch.device("npu", torch.npu.current_device())
    if min(train_cfg.steps, train_cfg.batch_size, train_cfg.seq_len, train_cfg.grad_accum) < 1:
        raise ValueError("positive steps and batch dimensions required")
    if train_cfg.lr_schedule not in ("cosine", "wsd"):
        raise ValueError(f"unknown lr_schedule {train_cfg.lr_schedule!r}; expected 'cosine' or 'wsd'")
    if not isinstance(train_cfg.decay_steps, int) or isinstance(train_cfg.decay_steps, bool) or train_cfg.decay_steps < 0:
        raise ValueError("decay_steps must be a finite nonnegative integer")
    if train_cfg.parallelism not in PARALLELISM_MODES:
        raise ValueError(f"unknown parallelism {train_cfg.parallelism!r}; expected one of {PARALLELISM_MODES}")
    if train_cfg.expansion_steps and world > 1 and train_cfg.parallelism in ("fsdp_zero2", "fsdp_zero3"):
        raise ValueError(
            "live mid-run SSE page growth under FSDP is disabled to avoid full-FP32 OOM and optimizer moment reset; "
            "perform SSE expansion at checkpoint boundaries or under DDP"
        )
    if train_cfg.halt_loss_weight < 0.0 or not math.isfinite(train_cfg.halt_loss_weight):
        raise ValueError("halt_loss_weight must be finite and nonnegative")
    if train_cfg.grad_clip < 0.0 or not math.isfinite(train_cfg.grad_clip):
        raise ValueError("grad_clip must be finite and nonnegative")
    if train_cfg.lr <= 0.0 or not math.isfinite(train_cfg.lr):
        raise ValueError("lr must be finite and positive")
    if train_cfg.min_lr < 0.0 or not math.isfinite(train_cfg.min_lr):
        raise ValueError("min_lr must be finite and nonnegative")
    if train_cfg.weight_decay < 0.0 or not math.isfinite(train_cfg.weight_decay):
        raise ValueError("weight_decay must be finite and nonnegative")
    if not isinstance(train_cfg.warmup_steps, int) or isinstance(train_cfg.warmup_steps, bool) or train_cfg.warmup_steps < 0:
        raise ValueError("warmup_steps must be a finite nonnegative integer")
    if train_cfg.checkpoint_every < 0 or (train_cfg.checkpoint_every and not train_cfg.checkpoint_path):
        raise ValueError("invalid checkpoint interval or missing path")
    if train_cfg.stop_after is not None and not 0 < train_cfg.stop_after <= train_cfg.steps:
        raise ValueError("stop_after outside the requested schedule")
    rng = random.Random(train_cfg.seed + rank)
    random.seed(train_cfg.seed + rank)
    torch.manual_seed(train_cfg.seed)
    seed_accelerator(train_cfg.seed, device)

    model.to(device)
    model.gradient_checkpointing = bool(train_cfg.gradient_checkpointing)
    model.train()

    initial_params = model.parameter_report()
    state = load_training(train_cfg, model, token_stream) if train_cfg.resume_from else None
    sync_routing(model, complete=True)
    no_decay_names = _collect_no_decay_names(model)
    fsdp_param_dtype = amp_dtype if amp_dtype == torch.bfloat16 else None
    network = wrap(model, device, parallelism=train_cfg.parallelism, param_dtype=fsdp_param_dtype)
    opt_root = network if is_fsdp(network) else model
    optimizer = make_adamw_optimizer(
        _build_param_groups(opt_root, train_cfg.weight_decay, no_decay_names=no_decay_names),
        device=device,
        lr=train_cfg.lr,
    )
    scaler = make_grad_scaler(device, enabled=use_scaler, fsdp=is_fsdp(network))

    def batch(size):
        if isinstance(token_stream, TokenShards):
            return token_stream.batch(size, train_cfg.seq_len, device, rank, world)
        return sample_packed_batch(token_stream, size, train_cfg.seq_len, rng, device)

    exp_set = set(int(s) for s in train_cfg.expansion_steps)
    loss_history: list[float] = []
    expansion_events: list[dict[str, Any]] = []

    start = 0
    if state:
        probe_x, probe_y = restore_progress(state, optimizer, scaler, rng, device, model, network=network)
        start, loss_history, expansion_events = state["step"], state["losses"], state["events"]
        del state
    else:
        if isinstance(token_stream, TokenShards):
            cursor = token_stream.shard, token_stream.offset, token_stream.epoch
        probe_x, probe_y = batch(min(2, train_cfg.batch_size))
        if isinstance(token_stream, TokenShards):
            token_stream.shard, token_stream.offset, token_stream.epoch = cursor
            token_stream._view = None
    end = train_cfg.stop_after or train_cfg.steps
    if end < start:
        raise ValueError("stop_after precedes restored step")
    if train_cfg.max_wall_minutes < 0.0 or not math.isfinite(train_cfg.max_wall_minutes):
        raise ValueError("max_wall_minutes must be finite and nonnegative")

    # Install graceful preemption handlers (Slurm SIGUSR1 / SIGTERM) and wall-clock guard.
    signal_stop = [False]
    prev_handlers: dict[int, Any] = {}
    for sig_name in ("SIGUSR1", "SIGTERM"):
        sig_num = getattr(signal, sig_name, None)
        if sig_num is None:
            continue
        try:
            prev_handlers[sig_num] = signal.getsignal(sig_num)

            def _on_stop(_signum, _frame, _flag=signal_stop):
                _flag[0] = True

            signal.signal(sig_num, _on_stop)
        except (ValueError, OSError):
            pass

    run_start = time.monotonic()
    last_step = start
    stopped_early = False
    stop_reason = ""
    model._defer_stats_to_step = True
    try:
        for step in range(start + 1, end + 1):
            lr = _scheduled_lr(
                step - 1,
                train_cfg.steps,
                train_cfg.lr,
                train_cfg.min_lr,
                train_cfg.warmup_steps,
                train_cfg.lr_schedule,
                train_cfg.decay_steps,
            )
            if (not math.isfinite(lr)) or lr < 0.0:
                raise ValueError(f"scheduled lr must be finite and nonnegative, got {lr!r}")
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            step_loss = torch.zeros((), device=device, dtype=torch.float64)
            steps_ov: int | None = None
            if train_cfg.randomized_steps:
                lo_s = max(2, train_cfg.min_train_steps or (model.config.n_steps - 2))
                hi_s = min(model.config.max_steps, train_cfg.max_train_steps or (model.config.n_steps + 2))
                if hi_s >= lo_s:
                    steps_ov = random.Random(train_cfg.seed + step).randint(lo_s, hi_s)
            micro_batches = [batch(train_cfg.batch_size) for _ in range(train_cfg.grad_accum)]
            micro_tok_counts = [float((y_m != -100).sum().item()) for _, y_m in micro_batches]
            micro_mtp_counts = [_mtp_stage_valid_weights(model, x_m, y_m) for x_m, y_m in micro_batches]
            n_mtp_stages = len(micro_mtp_counts[0]) if micro_mtp_counts else 0
            local_sums = [sum(micro_tok_counts)] + [
                sum(mc[k] for mc in micro_mtp_counts) for k in range(n_mtp_stages)
            ]
            if world > 1:
                sums_t = torch.tensor(local_sums, device=device, dtype=torch.float64)
                torch.distributed.all_reduce(sums_t)
                mean_sums = [float(v) / float(world) for v in sums_t.tolist()]
            else:
                mean_sums = local_sums
            mean_rank_tok = mean_sums[0]
            mean_rank_mtp = mean_sums[1:]
            step_succeeded = False
            if mean_rank_tok <= 0.0:
                model._discard_pending_ckpt_stats()
                loss_history.append(0.0)
                last_step = step
            else:
                for micro, ((x, y), n_tok_m, mtp_m) in enumerate(zip(micro_batches, micro_tok_counts, micro_mtp_counts)):
                    # Weight main CE and EVERY MTP stage independently by its exact global valid token share.
                    ce_scale = n_tok_m / mean_rank_tok
                    mtp_scales = (
                        [(mtp_m[k] / mean_rank_mtp[k]) if mean_rank_mtp[k] > 0.0 else 0.0 for k in range(n_mtp_stages)]
                        if n_mtp_stages > 0
                        else None
                    )
                    defer = world > 1 and micro + 1 < train_cfg.grad_accum
                    with network.no_sync() if defer else nullcontext():
                        with autocast_context(device, amp_dtype):
                            out = network(
                                x,
                                targets=y,
                                steps_override=steps_ov,
                                update_stats=True,
                                use_cache=False,
                                return_logits=False,
                                halt_loss_weight=train_cfg.halt_loss_weight,
                                loss_scale=ce_scale,
                                aux_loss_scale=ce_scale,
                                mtp_stage_scales=mtp_scales,
                            )
                            loss = out["loss"]
                        scaler.scale(loss).backward()
                    step_loss += loss.detach().double()

                if world > 1:
                    torch.distributed.all_reduce(step_loss)
                step_loss_val = float(step_loss / world)
                if not math.isfinite(step_loss_val):
                    optimizer.zero_grad(set_to_none=True)
                    model._discard_pending_ckpt_stats()
                    raise FloatingPointError(f"nonfinite loss at step {step}")

                scaler.unscale_(optimizer)
                if device.type == "npu":
                    trainable = [p for p in (network if is_fsdp(network) else model).parameters() if p.requires_grad]
                    clear_spurious_npu_overflow(device, trainable)
                grad_norm = clip_grad_norm(network, model, train_cfg.grad_clip)
                pre_step_nonfinite = not math.isfinite(float(grad_norm))
                if world > 1:
                    nf_t = torch.tensor([1 if pre_step_nonfinite else 0], device=device, dtype=torch.int32)
                    torch.distributed.all_reduce(nf_t, op=torch.distributed.ReduceOp.MAX)
                    pre_step_nonfinite = bool(int(nf_t.item()) != 0)
                if pre_step_nonfinite:
                    optimizer.zero_grad(set_to_none=True)
                    if use_scaler:
                        scaler.update()
                    step_skipped = True
                else:
                    scale_before = scaler.get_scale() if use_scaler else None
                    scaler.step(optimizer)
                    scaler.update()
                    scale_after = scaler.get_scale() if use_scaler else None
                    step_skipped = (
                        scale_before is not None
                        and scale_after is not None
                        and scale_after < scale_before
                    )
                    if world > 1:
                        skip_t = torch.tensor([1 if step_skipped else 0], device=device, dtype=torch.int32)
                        torch.distributed.all_reduce(skip_t, op=torch.distributed.ReduceOp.MAX)
                        step_skipped = bool(int(skip_t.item()) != 0)
                if step_skipped:
                    model._discard_pending_ckpt_stats()
                else:
                    sync_and_flush_routing_stats(model, advance_pair_ttl=True)
                    step_succeeded = True

                loss_history.append(step_loss_val)
                last_step = step
                if rank == 0 and train_cfg.log_every and step % train_cfg.log_every == 0:
                    print(f"step={step} lr={lr:.8f} loss={step_loss_val:.6f}", flush=True)

            if step_succeeded and step in exp_set and model.unit_pool.num_pages < model.config.max_pages:
                was_fsdp = is_fsdp(network)
                if was_fsdp:
                    unwrap_fsdp_model(network, model, device)
                    del optimizer
                del network
                model.eval()
                with torch.no_grad():
                    pre_loss = float(model(probe_x, targets=probe_y, update_stats=False)["ce_loss"].item())
                    pre_rep = model.parameter_report()

                    grow_info: dict[str, Any] = {"split_count": 0}
                    frozen_page_idx: int | None = None
                    # Execute SSE split & oldest-page freeze strictly on rank 0, then replicate via
                    # complete routing sync so all ranks share identical pages, keys, and pairs.
                    if rank == 0:
                        grow_info = model.unit_pool.grow_page(n_split=train_cfg.expansion_split_count)
                        if (
                            train_cfg.freeze_oldest_after_pages is not None
                            and model.unit_pool.num_pages >= int(train_cfg.freeze_oldest_after_pages)
                        ):
                            for idx, page in enumerate(model.unit_pool.pages[:-1]):
                                if not page.is_int8_frozen and not bool(page.writable_mask.any().item()):
                                    page.freeze_page_int8()
                                    frozen_page_idx = idx
                                    break

                    sync_routing(model, complete=True)
                    if world > 1:
                        sync_meta = [grow_info["split_count"], frozen_page_idx]
                        torch.distributed.broadcast_object_list(sync_meta, src=0)
                        grow_info["split_count"] = int(sync_meta[0])
                        frozen_page_idx = sync_meta[1]
                    post_loss = float(model(probe_x, targets=probe_y, update_stats=False)["ce_loss"].item())
                    post_rep = model.parameter_report()

                model.train()
                no_decay_names = _collect_no_decay_names(model)
                network = wrap(model, device, parallelism=train_cfg.parallelism, param_dtype=fsdp_param_dtype)
                if was_fsdp:
                    optimizer = make_adamw_optimizer(
                        _build_param_groups(network, train_cfg.weight_decay, no_decay_names=no_decay_names),
                        device=device,
                        lr=lr,
                    )
                else:
                    optimizer = sync_optimizer_after_expansion(
                        optimizer,
                        model,
                        device=device,
                        lr=lr,
                        weight_decay=train_cfg.weight_decay,
                    )
                expansion_events.append(
                    {
                        "step": step,
                        "split_count": grow_info["split_count"],
                        "pre_loss": pre_loss,
                        "post_loss": post_loss,
                        "loss_delta": abs(post_loss - pre_loss),
                        "total_params_before": pre_rep["total_params"],
                        "total_params_after": post_rep["total_params"],
                        "active_unique_before": pre_rep["active_unique_params"],
                        "active_unique_after": post_rep["active_unique_params"],
                        "int8_frozen_page_idx": frozen_page_idx,
                    }
                )

            should_stop_now = False
            local_reason = ""
            if rank == 0:
                if signal_stop[0]:
                    should_stop_now = True
                    local_reason = "signal"
                elif train_cfg.max_wall_minutes > 0.0 and (time.monotonic() - run_start) >= train_cfg.max_wall_minutes * 60.0:
                    should_stop_now = True
                    local_reason = "wall_clock"
            if world > 1:
                stop_flag = torch.tensor([1 if should_stop_now else 0], dtype=torch.int32, device=device)
                torch.distributed.broadcast(stop_flag, src=0)
                should_stop_now = bool(int(stop_flag.item()) != 0)
                if should_stop_now and not local_reason:
                    local_reason = "rank0_stop"

            if train_cfg.checkpoint_path and (
                step == end
                or should_stop_now
                or (train_cfg.checkpoint_every and step % train_cfg.checkpoint_every == 0)
            ):
                save_training(train_cfg, model, optimizer, scaler, rng, token_stream, step,
                              loss_history, expansion_events, (probe_x, probe_y), network=network)
            if should_stop_now and step < end:
                stopped_early = True
                stop_reason = local_reason
                if rank == 0:
                    print(f"graceful_stop step={step} reason={stop_reason}", flush=True)
                break
    finally:
        model._defer_stats_to_step = False
        for sig_num, old_handler in prev_handlers.items():
            try:
                signal.signal(sig_num, old_handler)
            except (ValueError, OSError):
                pass

    if is_fsdp(network):
        unwrap_fsdp_model(network, model, device)
        del optimizer
    del network

    return ExpansionTrainReport(
        final_loss=loss_history[-1] if loss_history else 0.0,
        steps_run=last_step - start,
        loss_history=loss_history,
        expansion_events=expansion_events,
        initial_params=initial_params,
        final_params=model.parameter_report(),
        stopped_early=stopped_early,
        stop_reason=stop_reason,
    )


def train_sft(
    model: AdharaSRG,
    token_stream: torch.Tensor | TokenShards,
    sft_cfg: SFTTrainConfig,
) -> SFTTrainReport:
    """Supervised fine-tuning on assistant replies and optional <MEM> thinking spans."""
    device = resolve_device(sft_cfg.device)
    amp_dtype = resolve_autocast_dtype(sft_cfg.dtype, device)
    use_scaler = amp_dtype == torch.float16
    rank, world = layout()
    if world > 1 and device.type in ("cuda", "npu") and device.index is None:
        if device.type == "cuda":
            device = torch.device("cuda", torch.cuda.current_device())
        elif hasattr(torch, "npu"):
            device = torch.device("npu", torch.npu.current_device())
    if min(sft_cfg.steps, sft_cfg.batch_size, sft_cfg.seq_len, sft_cfg.grad_accum) < 1:
        raise ValueError("positive steps and batch dimensions required")
    if sft_cfg.lr_schedule not in ("cosine", "wsd"):
        raise ValueError(f"unknown lr_schedule {sft_cfg.lr_schedule!r}; expected 'cosine' or 'wsd'")
    if not isinstance(sft_cfg.decay_steps, int) or isinstance(sft_cfg.decay_steps, bool) or sft_cfg.decay_steps < 0:
        raise ValueError("decay_steps must be a finite nonnegative integer")
    if sft_cfg.parallelism not in PARALLELISM_MODES:
        raise ValueError(f"unknown parallelism {sft_cfg.parallelism!r}; expected one of {PARALLELISM_MODES}")
    if sft_cfg.think_loss_weight < 0.0 or not math.isfinite(sft_cfg.think_loss_weight):
        raise ValueError("think_loss_weight must be finite and nonnegative")
    if sft_cfg.halt_loss_weight < 0.0 or not math.isfinite(sft_cfg.halt_loss_weight):
        raise ValueError("halt_loss_weight must be finite and nonnegative")
    if sft_cfg.grad_clip < 0.0 or not math.isfinite(sft_cfg.grad_clip):
        raise ValueError("grad_clip must be finite and nonnegative")
    if sft_cfg.lr <= 0.0 or not math.isfinite(sft_cfg.lr):
        raise ValueError("lr must be finite and positive")
    if sft_cfg.min_lr < 0.0 or not math.isfinite(sft_cfg.min_lr):
        raise ValueError("min_lr must be finite and nonnegative")
    if sft_cfg.weight_decay < 0.0 or not math.isfinite(sft_cfg.weight_decay):
        raise ValueError("weight_decay must be finite and nonnegative")
    if not isinstance(sft_cfg.warmup_steps, int) or isinstance(sft_cfg.warmup_steps, bool) or sft_cfg.warmup_steps < 0:
        raise ValueError("warmup_steps must be a finite nonnegative integer")

    rng = random.Random(sft_cfg.seed + rank)
    random.seed(sft_cfg.seed + rank)
    torch.manual_seed(sft_cfg.seed)
    seed_accelerator(sft_cfg.seed, device)

    model.to(device)
    model.gradient_checkpointing = bool(sft_cfg.gradient_checkpointing)
    model.train()

    sync_routing(model, complete=True)
    no_decay_names = _collect_no_decay_names(model)
    fsdp_param_dtype = amp_dtype if amp_dtype == torch.bfloat16 else None
    network = wrap(model, device, parallelism=sft_cfg.parallelism, param_dtype=fsdp_param_dtype)
    opt_root = network if is_fsdp(network) else model
    optimizer = make_adamw_optimizer(
        _build_param_groups(opt_root, sft_cfg.weight_decay, no_decay_names=no_decay_names),
        device=device,
        lr=sft_cfg.lr,
    )
    scaler = make_grad_scaler(device, enabled=use_scaler, fsdp=is_fsdp(network))

    def batch(size):
        if isinstance(token_stream, TokenShards):
            return token_stream.batch(size, sft_cfg.seq_len, device, rank, world)
        return sample_packed_batch(token_stream, size, sft_cfg.seq_len, rng, device)

    loss_history: list[float] = []
    total_supervised = 0
    total_tokens = 0
    final_halt_loss: float | None = None

    model._defer_stats_to_step = True
    try:
        for step in range(1, sft_cfg.steps + 1):
            lr = _scheduled_lr(
                step - 1,
                sft_cfg.steps,
                sft_cfg.lr,
                sft_cfg.min_lr,
                sft_cfg.warmup_steps,
                sft_cfg.lr_schedule,
                sft_cfg.decay_steps,
            )
            if (not math.isfinite(lr)) or lr < 0.0:
                raise ValueError(f"scheduled lr must be finite and nonnegative, got {lr!r}")
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            step_loss = torch.zeros((), device=device, dtype=torch.float64)
            step_sup = 0
            steps_ov: int | None = None
            if sft_cfg.randomized_steps:
                lo_s = max(2, sft_cfg.min_train_steps or (model.config.n_steps - 2))
                hi_s = min(model.config.max_steps, sft_cfg.max_train_steps or (model.config.n_steps + 2))
                if hi_s >= lo_s:
                    steps_ov = random.Random(sft_cfg.seed + step).randint(lo_s, hi_s)

            micro_items = []
            local_weight_sum = 0.0
            for _ in range(sft_cfg.grad_accum):
                x_m, y_m = batch(sft_cfg.batch_size)
                masked_y, weights = mask_assistant_targets(
                    x_m,
                    y_m,
                    supervise_thinking=sft_cfg.supervise_thinking,
                    think_weight=sft_cfg.think_loss_weight,
                    fallback_unmarked_prose=sft_cfg.fallback_unmarked_prose,
                )
                sup_count = int((weights > 0).sum().item())
                w_sum = float(weights.sum().item())
                mtp_w = _mtp_stage_valid_weights(model, x_m, masked_y, weights)
                total_tokens += int(y_m.numel())
                step_sup += sup_count
                local_weight_sum += w_sum
                micro_items.append((x_m, masked_y, weights, w_sum, mtp_w))

            n_mtp_stages = len(micro_items[0][4]) if micro_items else 0
            local_pos_counts = [
                float(((it[1] != -100) & (it[2] > 0)).sum().item()) if it[2] is not None else float((it[1] != -100).sum().item())
                for it in micro_items
            ]
            local_sums = [local_weight_sum, sum(local_pos_counts)] + [
                sum(it[4][k] for it in micro_items) for k in range(n_mtp_stages)
            ]
            if world > 1:
                sums_t = torch.tensor(local_sums, device=device, dtype=torch.float64)
                torch.distributed.all_reduce(sums_t)
                mean_sums = [float(v) / float(world) for v in sums_t.tolist()]
            else:
                mean_sums = local_sums
            mean_rank_w = mean_sums[0]
            mean_rank_pos = mean_sums[1]
            mean_rank_mtp = mean_sums[2:]

            if mean_rank_w <= 0.0:
                model._discard_pending_ckpt_stats()
                loss_history.append(0.0)
            else:
                for micro, ((x, masked_y, weights, w_sum, mtp_w), n_pos_m) in enumerate(zip(micro_items, local_pos_counts)):
                    ce_scale = w_sum / mean_rank_w
                    aux_scale = (n_pos_m / mean_rank_pos) if mean_rank_pos > 0.0 else 0.0
                    mtp_scales = (
                        [(mtp_w[k] / mean_rank_mtp[k]) if mean_rank_mtp[k] > 0.0 else 0.0 for k in range(n_mtp_stages)]
                        if n_mtp_stages > 0
                        else None
                    )
                    defer = world > 1 and micro + 1 < sft_cfg.grad_accum
                    with network.no_sync() if defer else nullcontext():
                        with autocast_context(device, amp_dtype):
                            out = network(
                                x,
                                targets=masked_y,
                                target_weights=weights,
                                steps_override=steps_ov,
                                update_stats=True,
                                use_cache=False,
                                return_logits=False,
                                halt_loss_weight=sft_cfg.halt_loss_weight,
                                loss_scale=ce_scale,
                                aux_loss_scale=aux_scale,
                                mtp_stage_scales=mtp_scales,
                            )
                            loss = out["loss"]
                        scaler.scale(loss).backward()
                    step_loss += loss.detach().double()
                    if out.get("halt_loss") is not None:
                        final_halt_loss = float(out["halt_loss"].detach().item())

                total_supervised += step_sup

                if world > 1:
                    torch.distributed.all_reduce(step_loss)
                step_val = float(step_loss / world)
                if not math.isfinite(step_val):
                    optimizer.zero_grad(set_to_none=True)
                    model._discard_pending_ckpt_stats()
                    raise FloatingPointError(f"nonfinite SFT loss at step {step}")

                scaler.unscale_(optimizer)
                if device.type == "npu":
                    trainable = [p for p in (network if is_fsdp(network) else model).parameters() if p.requires_grad]
                    clear_spurious_npu_overflow(device, trainable)
                grad_norm = clip_grad_norm(network, model, sft_cfg.grad_clip)
                pre_step_nonfinite = not math.isfinite(float(grad_norm))
                if world > 1:
                    nf_t = torch.tensor([1 if pre_step_nonfinite else 0], device=device, dtype=torch.int32)
                    torch.distributed.all_reduce(nf_t, op=torch.distributed.ReduceOp.MAX)
                    pre_step_nonfinite = bool(int(nf_t.item()) != 0)
                if pre_step_nonfinite:
                    optimizer.zero_grad(set_to_none=True)
                    if use_scaler:
                        scaler.update()
                    step_skipped = True
                else:
                    scale_before = scaler.get_scale() if use_scaler else None
                    scaler.step(optimizer)
                    scaler.update()
                    scale_after = scaler.get_scale() if use_scaler else None
                    step_skipped = (
                        scale_before is not None
                        and scale_after is not None
                        and scale_after < scale_before
                    )
                    if world > 1:
                        skip_t = torch.tensor([1 if step_skipped else 0], device=device, dtype=torch.int32)
                        torch.distributed.all_reduce(skip_t, op=torch.distributed.ReduceOp.MAX)
                        step_skipped = bool(int(skip_t.item()) != 0)
                if step_skipped:
                    model._discard_pending_ckpt_stats()
                else:
                    sync_and_flush_routing_stats(model, advance_pair_ttl=True)

                loss_history.append(step_val)
                if rank == 0 and sft_cfg.log_every and step % sft_cfg.log_every == 0:
                    print(f"sft step={step} lr={lr:.8f} loss={step_val:.6f}", flush=True)
    finally:
        model._defer_stats_to_step = False

    if world > 1:
        counts = torch.tensor([total_supervised, total_tokens], device=device, dtype=torch.long)
        torch.distributed.all_reduce(counts)
        total_supervised, total_tokens = int(counts[0].item()), int(counts[1].item())

    if total_supervised == 0:
        if is_fsdp(network):
            unwrap_fsdp_model(network, model, device)
            del optimizer
        del network
        raise ValueError("SFT stream contained zero supervised assistant or thinking tokens")

    if is_fsdp(network):
        unwrap_fsdp_model(network, model, device)
        del optimizer
    del network

    return SFTTrainReport(
        final_loss=loss_history[-1] if loss_history else 0.0,
        steps_run=len(loss_history),
        loss_history=loss_history,
        supervised_tokens=total_supervised,
        total_tokens=total_tokens,
        supervised_token_ratio=total_supervised / float(max(1, total_tokens)),
        final_halt_loss=final_halt_loss,
        final_params=model.parameter_report(),
    )


def _pad_1d_batch(seqs: list[list[int]], pad_val: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(1, max(len(s) for s in seqs))
    bsz = len(seqs)
    tensor = torch.full((bsz, max_len), pad_val, device=device, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), device=device, dtype=torch.bool)
    for b, seq in enumerate(seqs):
        if seq:
            tensor[b, : len(seq)] = torch.tensor(seq, device=device, dtype=torch.long)
            mask[b, : len(seq)] = True
    return tensor, mask


def token_boundaries(tok: ByteBPETokenizer) -> list[tuple[int, int]]:
    """Single-piece pairs for training the writer at whitespace boundaries."""
    pairs = []
    for i in range(tok.vocab_size):
        text = tok.decode([i])
        if text.startswith(" ") and text.strip() and tok.encode(text) == [i]:
            tokens = tok.encode(text.lstrip())
            if len(tokens) == 1:
                pairs.append((i, tokens[0]))
    return pairs


def _train_span_writer(model, samples, steps, batch_size, lr, gate_weight, rng, device, boundary_pairs, vary_context):
    """Episodic reader distillation. Only training episodes supply target answers.

    Cache frozen activations for a single training call. The write proposal
    sees the teaching turn exclusively. Query addresses and token CE supervise
    its routing and output projections, respectively.
    """
    cfg = model.config
    teach, valid = _pad_1d_batch([s.teach_ids for s in samples], PAD_ID, device)
    query, qmask = _pad_1d_batch([s.query_prompt_ids for s in samples], PAD_ID, device)
    if not valid.any(-1).all() or not qmask.any(-1).all():
        raise ValueError("empty teaching turn or query")
    targets = torch.tensor([(list(s.answer_ids) + [-100] * cfg.span_width)[:cfg.span_width]
                            for s in samples], device=device)
    boundary = torch.tensor([s.boundary_token if s.boundary_token is not None else -1
                             for s in samples], device=device)
    positive = torch.tensor([s.should_write for s in samples], device=device)
    targets[~positive] = -100
    buckets = {}
    for i, sample in enumerate(samples):
        buckets.setdefault(sample.category, []).append(i)
    model.eval()
    hidden, addresses, forecasts = [], [], []
    with torch.no_grad():
        basis = F.normalize(model.tok_emb.weight.float(), dim=-1)
        for start in range(0, len(teach), 64):
            block = slice(start, start+64)
            hidden.append(model(teach[block], return_hidden=True, update_stats=False)["hidden"])
            out = model(query[block], return_hidden=True, update_stats=False)
            last = qmask[block].sum(-1)-1
            row = torch.arange(len(last), device=device)
            depth = out["depth_weights"][row, last]
            addresses.append(F.normalize((out["addresses"][row, last] * depth[..., None]).sum(1), dim=-1))
            forecasts.append(out["forecast"][row, last])
    h, addr, old = map(torch.cat, (hidden, addresses, forecasts))
    pairs = torch.tensor(boundary_pairs, device=device, dtype=torch.long).reshape(-1, 2)
    if vary_context and not len(pairs):
        raise ValueError("context variation requires tokenizer boundary pairs")
    if vary_context:
        # Only distinct training prompts compete. No access to held-out keys.
        representatives = {}
        for i, sample in enumerate(samples):
            if sample.should_write:
                representatives.setdefault(tuple(sample.query_prompt_ids), i)
        reference = addr[list(representatives.values())].float()
    model.write_head.train()
    params = list(model.write_head.parameters())
    opt = torch.optim.AdamW(params, lr=lr)
    log, trained = [], 0
    order = []
    for _ in range(steps):
        batch = []
        while len(batch) < batch_size:
            if not order:
                order = [rng.choice(items) for items in buckets.values()]
                rng.shuffle(order)
            batch.append(order.pop())
        ix = torch.tensor(batch, device=device)
        opt.zero_grad(set_to_none=True)
        key, value, gate, attention, content = model.write_head.span_proposal(
            h[ix], model.tok_emb(teach[ix]).detach(), valid[ix], return_content=True)
        if vary_context:
            opt.param_groups[0]["lr"] = lr * min(1., 0.1 + 2 * (1. - len(log)/steps))
        similarity = F.cosine_similarity(key.float(), addr[ix].float(), dim=-1)
        # Smooth competition between one writable row and the prior prediction.
        blend = (32 * (similarity - 0.82)).sigmoid() * gate.sigmoid()
        prediction = torch.lerp(old[ix].float(), value.float(), blend[:, None, None])
        def ce(latent):
            scores = F.linear(F.normalize(latent.float(), dim=-1), basis)
            return F.cross_entropy(14 * scores.flatten(0, 1), targets[ix].flatten(), reduction="sum")
        pos = positive[ix].float()
        count = pos.sum().clamp_min(1)
        loss = (ce(value) + ce(prediction)) / (count * cfg.span_width)
        # The first token of a continuation can have a different byte prefix
        # inside the teaching turn. Train the distinction before publication.
        wrong, right = boundary[ix], targets[ix, 0]
        valid_pair = (wrong >= 0) & (wrong != right) & positive[ix]
        diff = basis[right.clamp_min(0)] - basis[wrong.clamp_min(0)]
        margin = (value[:, 0].float() * diff).sum(-1)
        loss = loss + 2 * (F.relu(0.45 - margin) * valid_pair).sum() / count
        if len(pairs):
            # Learn whitespace normalization from single tokenizer fragments.
            # No tokenizer or mapping is needed by the deployed head.
            raw = basis[pairs[:, 0]] * math.sqrt(cfg.d_model)
            head = model.write_head
            pad = head.span_target.in_features - cfg.d_model
            projected = raw + head.span_target(F.pad(raw, (0, pad))) + head.span_offset[0]
            loss = loss + F.cross_entropy(14 * F.linear(F.normalize(projected, dim=-1), basis), pairs[:, 1])
            # Learn to resolve near-neighbor addresses, including the cases
            # where two positive turns update the same location.
            if vary_context:
                # Swap a first-token embedding while preserving its surroundings.
                # A useful projection must work across different contexts and
                # cannot infer the word from the remainder of an example.
                draw = torch.randint(len(pairs), (len(ix),), device=device)
                substitute = torch.cat((raw[draw], content[:, 0, cfg.d_model:]), -1)
                decoded = raw[draw] + head.span_target(substitute) + head.span_offset[0]
                cost = F.cross_entropy(14 * F.linear(F.normalize(decoded, dim=-1), basis),
                                       pairs[draw, 1], reduction="none")
                loss = loss + (cost * pos).sum()/count
                alignment = addr[ix].float() @ reference.T
                logits = 48 * (key.float() @ reference.T)
                costs = torch.logsumexp(logits, 1) - torch.logsumexp(
                    logits.masked_fill(alignment < 0.9999, -1e4), 1)
                loss = loss + (costs * pos).sum()/count
            scores = key.float() @ addr[ix].float().T
            competing = scores.masked_fill(~positive[ix][None], -1e4)
            matching = (addr[ix].float() @ addr[ix].float().T) > 0.9999
            nll = torch.logsumexp(60 * competing, 1) - torch.logsumexp(
                60 * competing.masked_fill(~matching, -1e4), 1)
            loss = loss + (nll * pos).sum() / count
            # Marginalize over all matching input positions in training turns.
            copy_ids = targets[ix].clone()
            copy_ids[:, 0] = torch.where(valid_pair, wrong, right)
            matches = (teach[ix, :, None] == copy_ids[:, None]) & valid[ix, :, None]
            prob = (attention * matches).sum(1)
            loss = loss - (prob.clamp_min(1e-8).log() * matches.any(1)).sum() / count
        loss = loss + 8 * ((1-similarity)*pos).sum()/count
        loss = loss + max(1.0, gate_weight) * F.binary_cross_entropy_with_logits(gate, pos)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if model.write_head.span_target.weight.grad.count_nonzero():
            trained += 1
        opt.step()
        log.append(float(loss.detach()))
    if not trained:
        raise RuntimeError("no supervised gradient reached span targets")
    model.online_write_trained = True
    model.eval()
    return dict(write_head_steps=trained, categories={k: len(v) for k,v in buckets.items()},
                writer_only=True, gate_weight=max(1., gate_weight), steps=steps,
                initial_loss=log[0], final_loss=log[-1], losses=log)


def train_episodic_correction_meta(
    model: AdharaSRG,
    samples: Sequence[EpisodicMetaSample],
    *,
    steps: int = 80,
    batch_size: int = 4,
    lr: float = 2e-3,
    margin_weight: float = 0.5,
    no_write_penalty: float = 1.0,
    gate_weight: float = 0.0,
    writer_only: bool = False,
    seed: int = 42,
    device_arg: str = "auto",
    boundary_pairs: Sequence[tuple[int, int]] = (),
    vary_context: bool = False,
) -> dict[str, Any]:
    """End-to-end dual-state meta-training: single-turn user utterance -> writable slot Delta -> cold QA."""
    if not samples:
        raise ValueError("samples must be non-empty")
    if steps < 1 or batch_size < 1 or not math.isfinite(lr) or lr <= 0.0:
        raise ValueError("meta steps, batch size and learning rate must be positive")
    if not any(s.should_write and s.teach_ids and s.query_prompt_ids and s.answer_ids for s in samples):
        raise ValueError("meta-training requires at least one supervised write")
    if not math.isfinite(gate_weight) or gate_weight < 0:
        raise ValueError("gate_weight must be finite and nonnegative")
    device = resolve_device(device_arg)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model.to(device)
    model.train()

    if model.config.span_top_k:
        return _train_span_writer(model, samples, steps, batch_size, lr, gate_weight, rng, device, boundary_pairs, vary_context)
    trainable = [p for p in (model.write_head if writer_only else model).parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    losses: list[float] = []
    sample_pool = list(samples)
    buckets: dict[str, list[EpisodicMetaSample]] = {}
    for sample in samples:
        buckets.setdefault(sample.category, []).append(sample)
    trained_steps = 0
    order: list[EpisodicMetaSample] = []
    for _ in range(steps):
        batch: list[EpisodicMetaSample] = []
        while len(batch) < batch_size:
            if not order:
                if len(buckets) == 1:
                    order = list(sample_pool)
                    rng.shuffle(order)
                else:
                    order = [rng.choice(items) for items in buckets.values()]
                    rng.shuffle(order)
            batch.append(order.pop())
        teach_ids, teach_mask = _pad_1d_batch([s.teach_ids for s in batch], PAD_ID, device)

        optimizer.zero_grad(set_to_none=True)
        obs = model.observe_user_turn(
            teach_ids,
            token_mask=teach_mask,
            allow_write=True,
            differentiable=True,
        )
        overrides = obs["overrides"]

        full_seqs: list[list[int]] = []
        ans_starts: list[int] = []
        for s in batch:
            full_seqs.append(list(s.query_prompt_ids) + list(s.answer_ids))
            ans_starts.append(max(0, len(s.query_prompt_ids) - 1))

        max_len = max(2, max(len(seq) for seq in full_seqs))
        inp = torch.full((batch_size, max_len - 1), PAD_ID, device=device, dtype=torch.long)
        tgt = torch.full((batch_size, max_len - 1), -100, device=device, dtype=torch.long)
        for b, (seq, a_start) in enumerate(zip(full_seqs, ans_starts)):
            inp[b, : len(seq) - 1] = torch.tensor(seq[:-1], device=device, dtype=torch.long)
            if batch[b].should_write:
                for off, tok in enumerate(batch[b].answer_ids):
                    pos = a_start + off
                    if 0 <= pos < max_len - 1:
                        tgt[b, pos] = int(tok)

        out = model(inp, targets=tgt, update_stats=False, use_cache=False, slot_overrides=overrides)
        loss = out["ce_loss"]
        has_targets = bool((tgt != -100).any())
        if not has_targets:
            loss = torch.zeros((), device=device, dtype=torch.float32)
        elif loss is None or not torch.isfinite(loss):
            raise FloatingPointError("non-finite supervised meta loss")

        if margin_weight > 0.0:
            margin_terms: list[torch.Tensor] = []
            logits = out["logits"].float()
            for b, s in enumerate(batch):
                if s.should_write and s.distractor_answer_ids and s.answer_ids:
                    pos = ans_starts[b]
                    if 0 <= pos < logits.shape[1]:
                        logp = F.log_softmax(logits[b, pos], dim=-1)
                        good_lp = logp[int(s.answer_ids[0])]
                        bad_lp = logp[int(s.distractor_answer_ids[0])]
                        margin_terms.append(F.softplus(1.0 - (good_lp - bad_lp)))
            if margin_terms:
                loss = loss + margin_weight * torch.stack(margin_terms).mean()

        if no_write_penalty > 0.0 and any(not s.should_write for s in batch):
            no_write_mask = torch.tensor([not s.should_write for s in batch], device=device, dtype=torch.bool)
            suppress_loss = obs["slot_betas"][no_write_mask].pow(2).mean()
            loss = loss + no_write_penalty * suppress_loss
        if gate_weight:
            target = torch.tensor([s.should_write for s in batch], device=device, dtype=torch.float32)
            peak = obs["slot_betas"].float().amax(-1).clamp(1e-7, 1 - 1e-7)
            loss = loss + gate_weight * F.binary_cross_entropy(peak, target)

        if not loss.requires_grad:
            continue
        loss.backward(inputs=trainable)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        # A mixed batch can train beta suppression alone. Require a gradient
        # through a write target, which only answer supervision can produce.
        head_gradient = has_targets and any(
            proj.weight.grad is not None and bool(proj.weight.grad.count_nonzero())
            for proj in (model.write_head.value_proj, model.write_head.transition_proj)
        )
        optimizer.step()
        if head_gradient:
            trained_steps += 1
        losses.append(float(loss.detach().item()))

    if trained_steps == 0:
        raise RuntimeError("no supervised gradient reached the online write head")
    model.online_write_trained = True
    return {
        "write_head_steps": trained_steps,
        "categories": {k: len(v) for k, v in buckets.items()},
        "writer_only": writer_only, "gate_weight": gate_weight,
        "steps": steps,
        "initial_loss": losses[0] if losses else 0.0,
        "final_loss": losses[-1] if losses else 0.0,
        "losses": losses,
    }


def save_training_checkpoint(
    path: str | Path,
    model: AdharaSRG,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save full resumable training state (weights + optimizer moments + page layout)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "adhara_srg_train_ckpt_v3",
            "online_write_trained": model.online_write_trained,
            "step": int(step),
            "config": model.config.to_dict(),
            "num_pages": model.unit_pool.num_pages,
            "num_children": len(model.unit_pool.bifurcation_children),
            "int8_frozen_pages": [p.is_int8_frozen for p in model.unit_pool.pages],
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "extra": dict(extra or {}),
        },
        out,
    )
    return out
