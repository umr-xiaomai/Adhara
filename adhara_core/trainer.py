"""Progressive SSE pretraining & dual-state episodic correction meta-trainer for Adhara-SRG."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .config import BOS_ID, EOS_ID, PAD_ID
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


@dataclass
class EpisodicMetaSample:
    """One history-free episodic learning / correction meta-training item."""

    teach_ids: list[int]
    query_prompt_ids: list[int]
    answer_ids: list[int]
    distractor_answer_ids: list[int] | None = None
    should_write: bool = True
    category: str = ""


@dataclass
class ExpansionTrainReport:
    final_loss: float
    loss_history: list[float] = field(default_factory=list)
    expansion_events: list[dict[str, Any]] = field(default_factory=list)
    initial_params: dict[str, int | str] = field(default_factory=dict)
    final_params: dict[str, int | str] = field(default_factory=dict)


def _cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup: int) -> float:
    if warmup > 0 and step < warmup:
        return max_lr * float(step + 1) / float(warmup)
    denom = max(1, total_steps - warmup)
    progress = min(1.0, max(0.0, float(step - warmup) / float(denom)))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _build_param_groups(model: AdharaSRG, weight_decay: float) -> list[dict[str, Any]]:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() < 2 or "norm" in name or "bias" in name or "k_in" in name or "op_keys" in name:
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
            saved_state[id(p)] = {
                k: (v.clone() if isinstance(v, torch.Tensor) else v)
                for k, v in st.items()
            }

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
    token_stream: torch.Tensor,
    train_cfg: ExpansionTrainConfig,
) -> ExpansionTrainReport:
    """Train Adhara-SRG with scheduled non-zero Subspace Split Expansion (SSE) page growth."""
    device = resolve_device(train_cfg.device)
    amp_dtype = resolve_autocast_dtype(train_cfg.dtype, device)
    use_scaler = amp_dtype == torch.float16
    rng = random.Random(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)
    seed_accelerator(train_cfg.seed, device)

    model.to(device)
    model.gradient_checkpointing = bool(train_cfg.gradient_checkpointing)
    model.train()

    initial_params = model.parameter_report()
    optimizer = make_adamw_optimizer(
        _build_param_groups(model, train_cfg.weight_decay),
        device=device,
        lr=train_cfg.lr,
    )
    scaler = make_grad_scaler(device, enabled=use_scaler)

    probe_x, probe_y = sample_packed_batch(token_stream, min(2, train_cfg.batch_size), train_cfg.seq_len, rng, device)

    exp_set = set(int(s) for s in train_cfg.expansion_steps)
    loss_history: list[float] = []
    expansion_events: list[dict[str, Any]] = []

    for step in range(1, train_cfg.steps + 1):
        lr = _cosine_lr(step - 1, train_cfg.steps, train_cfg.lr, train_cfg.min_lr, train_cfg.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        steps_ov: int | None = None
        if train_cfg.randomized_steps:
            lo_s = max(2, train_cfg.min_train_steps or (model.config.n_steps - 2))
            hi_s = min(model.config.max_steps, train_cfg.max_train_steps or (model.config.n_steps + 2))
            if hi_s >= lo_s:
                steps_ov = rng.randint(lo_s, hi_s)
        for _ in range(max(1, train_cfg.grad_accum)):
            x, y = sample_packed_batch(token_stream, train_cfg.batch_size, train_cfg.seq_len, rng, device)
            with autocast_context(device, amp_dtype):
                out = model(x, targets=y, steps_override=steps_ov, update_stats=True, use_cache=False)
                loss = out["loss"] / float(max(1, train_cfg.grad_accum))
            scaler.scale(loss).backward()
            model._flush_pending_ckpt_stats()
            step_loss += float(loss.detach().item())

        scaler.unscale_(optimizer)
        trainable = [p for p in model.parameters() if p.requires_grad]
        clear_spurious_npu_overflow(device, trainable)
        torch.nn.utils.clip_grad_norm_(trainable, train_cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        loss_history.append(step_loss)

        if step in exp_set and model.unit_pool.num_pages < model.config.max_pages:
            model.eval()
            with torch.no_grad():
                pre_loss = float(model(probe_x, targets=probe_y, update_stats=False)["ce_loss"].item())
                pre_rep = model.parameter_report()

                grow_info = model.unit_pool.grow_page(n_split=train_cfg.expansion_split_count)

                frozen_page_idx: int | None = None
                if (
                    train_cfg.freeze_oldest_after_pages is not None
                    and model.unit_pool.num_pages >= int(train_cfg.freeze_oldest_after_pages)
                ):
                    for idx, page in enumerate(model.unit_pool.pages[:-1]):
                        if not page.is_int8_frozen and not bool(page.writable_mask.any().item()):
                            page.freeze_page_int8()
                            frozen_page_idx = idx
                            break

                post_loss = float(model(probe_x, targets=probe_y, update_stats=False)["ce_loss"].item())
                post_rep = model.parameter_report()

            model.train()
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

    return ExpansionTrainReport(
        final_loss=loss_history[-1] if loss_history else 0.0,
        loss_history=loss_history,
        expansion_events=expansion_events,
        initial_params=initial_params,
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


def _train_span_writer(model, samples, steps, batch_size, lr, gate_weight, rng, device):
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
        key, value, gate = model.write_head.span_proposal(h[ix], model.tok_emb(teach[ix]).detach(), valid[ix])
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
        return _train_span_writer(model, samples, steps, batch_size, lr, gate_weight, rng, device)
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
            "int8_frozen_pages": [p.is_int8_frozen for p in model.unit_pool.pages],
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "extra": dict(extra or {}),
        },
        out,
    )
    return out
