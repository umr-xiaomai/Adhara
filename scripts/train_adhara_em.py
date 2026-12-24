"""CLI entrypoint for training and auditing Adhara-EM (e.g. Adhara-EM-35B-A3B on a single L40S 48GB)."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any, Iterator

import torch
import torch.nn.functional as F

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from adhara_em import (
    AdharaEMGraft,
    EMConfig,
    calibrate_joint_threshold,
    compute_conflict_score,
    find_decoder_layers,
    load_hf_base,
)


def _read_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _candidate_expert_paths(model: torch.nn.Module, tap_layers: tuple[int, ...], limit: int = 16) -> list[str]:
    """Discover individual MoE experts, falling back to layer MLP blocks for fused 3D MoEs."""
    individual: list[str] = []
    mlp_blocks: list[str] = []
    tap_set = set(tap_layers)
    for name, mod in model.named_modules():
        parts = name.split(".")
        if len(parts) >= 2 and parts[-2] == "experts" and parts[-1].isdigit():
            individual.append(name)
        elif len(parts) >= 3 and parts[-1] == "mlp" and parts[-2].isdigit():
            if int(parts[-2]) in tap_set:
                mlp_blocks.append(name)
    if individual:
        return individual[-limit:]
    if mlp_blocks:
        return mlp_blocks[-limit:]
    all_mlps = [name for name, _ in model.named_modules() if name.endswith(".mlp")]
    return all_mlps[-limit:]


def _text_nll(
    graft: AdharaEMGraft,
    tokenizer: Any,
    prompt: str,
    answer: str,
    device: torch.device,
    *,
    slot_overrides: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    distractor: str | None = None,
    first_token_hit: list[bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    p_ids = tokenizer.encode(prompt, add_special_tokens=True)
    a_ids = tokenizer.encode(answer, add_special_tokens=False)
    if not a_ids:
        raise ValueError("empty answer tokens")
    full = torch.tensor([p_ids + a_ids], device=device, dtype=torch.long)
    logits = graft(full, slot_overrides=slot_overrides).float()
    start = max(0, len(p_ids) - 1)
    pred = logits[:, start : start + len(a_ids), :]
    tgt = torch.tensor([a_ids], device=pred.device, dtype=torch.long)
    ce = F.cross_entropy(pred.reshape(-1, pred.shape[-1]), tgt.reshape(-1))
    if first_token_hit is not None:
        first_token_hit.append(int(pred[0, 0].argmax().item()) == a_ids[0])
    margin = ce.new_zeros(())
    if distractor:
        d_ids = tokenizer.encode(distractor, add_special_tokens=False)
        if d_ids and d_ids[0] != a_ids[0]:
            lp = F.log_softmax(pred[0, 0], dim=-1)
            margin = F.softplus(1.0 - (lp[a_ids[0]] - lp[d_ids[0]]))
    return ce, margin


@contextmanager
def _without_memory(graft: AdharaEMGraft) -> Iterator[None]:
    enabled = graft._enabled
    graft._enabled = False
    try:
        yield
    finally:
        graft._enabled = enabled


@torch.no_grad()
def _eval_episodes(
    graft: AdharaEMGraft,
    tokenizer: Any,
    episodes: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    memory_training = graft.memory.training
    write_head_training = graft.write_head.training
    memory_state = {name: value.detach().clone() for name, value in graft.memory.state_dict().items()}
    graft.memory.eval()
    graft.write_head.eval()
    pos_nll: list[float] = []
    baseline_nll: list[float] = []
    pos_hits: list[bool] = []
    pos_writes = 0
    pos_span_recalls = 0
    neg_false = 0
    neg_total = 0
    sep_ids = tokenizer.encode("\n", add_special_tokens=False)
    try:
        for row in episodes:
            graft.memory.load_state_dict(memory_state)
            graft.memory.clear_writable_slots()
            should_write = bool(row.get("should_write", True))
            teach_ids = torch.tensor([tokenizer.encode(row["teach"], add_special_tokens=True)], device=device)
            obs = graft.observe_user_turn(teach_ids, allow_write=True, differentiable=False, commit=True)
            if should_write:
                pos_writes += int(obs["committed"] > 0)
                if graft.config.memory_read_mode == "span":
                    p_ids = tokenizer.encode(row["query"], add_special_tokens=True)
                    a_ids = tokenizer.encode(row["answer"], add_special_tokens=False)
                    q_t = torch.tensor([p_ids], device=device, dtype=torch.long)
                    aug_q, recalled = graft.build_memory_augmented_ids(q_t, sep_ids=sep_ids)
                    pos_span_recalls += int(bool(recalled))
                    full = torch.cat([aug_q, torch.tensor([a_ids], device=device, dtype=torch.long)], dim=1)
                    logits = graft(full).float()
                    start = max(0, int(aug_q.shape[1]) - 1)
                    pred = logits[:, start : start + len(a_ids), :]
                    tgt = torch.tensor([a_ids], device=pred.device, dtype=torch.long)
                    ce = F.cross_entropy(pred.reshape(-1, pred.shape[-1]), tgt.reshape(-1))
                    pos_hits.append(int(pred[0, 0].argmax().item()) == a_ids[0])
                else:
                    ce, _ = _text_nll(graft, tokenizer, row["query"], row["answer"], device, first_token_hit=pos_hits)
                pos_nll.append(float(ce.item()))
                with _without_memory(graft):
                    base_ce, _ = _text_nll(graft, tokenizer, row["query"], row["answer"], device)
                baseline_nll.append(float(base_ce.item()))
            else:
                neg_total += 1
                neg_false += int(obs["committed"] > 0)
    finally:
        graft.memory.load_state_dict(memory_state)
        graft.memory.clear_writable_slots()
        graft.memory.train(memory_training)
        graft.write_head.train(write_head_training)

    pos_total = len(pos_nll)
    mean_nll = sum(pos_nll) / pos_total if pos_total else None
    mean_baseline_nll = sum(baseline_nll) / pos_total if pos_total else None
    return {
        "memory_read_mode": graft.config.memory_read_mode,
        "positive_total": pos_total,
        "positive_writes": pos_writes,
        "positive_write_rate": pos_writes / pos_total if pos_total else None,
        "positive_span_recalls": pos_span_recalls,
        "positive_first_token_hits": sum(pos_hits),
        "positive_mean_nll": mean_nll,
        "baseline_positive_mean_nll": mean_baseline_nll,
        "cold_recall_gain": mean_baseline_nll - mean_nll if pos_total else None,
        "negative_total": neg_total,
        "negative_false_writes": neg_false,
        "negative_false_write_rate": neg_false / neg_total if neg_total else None,
    }


def _log_step(mode: str, step: int, steps: int, started: float, loss: float, grad_nonzero: bool) -> None:
    print(
        json.dumps(
            {
                "mode": mode,
                "step": step + 1,
                "steps": steps,
                "step_seconds": round(perf_counter() - started, 6),
                "loss": loss,
                "grad_nonzero": grad_nonzero,
            }
        ),
        file=sys.stderr,
        flush=True,
    )


@torch.no_grad()
def _extract_pure_base_write_seq(
    graft: AdharaEMGraft,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Extract pure frozen-base lm_head/last-tap sequence hidden states (1, T, D) on CPU FP16."""
    graft._capture_hidden = None
    graft._should_capture = True
    try:
        with graft._pure_base_mode():
            graft._forward_logits(input_ids)
    finally:
        graft._should_capture = False
    if graft._capture_hidden is None:
        raise RuntimeError("failed to capture pure-base write sequence hidden states")
    seq = graft._capture_hidden[0].detach().to(device="cpu", dtype=torch.float16)
    graft._capture_hidden = None
    return seq


@torch.no_grad()
def _extract_pure_base_query_taps(
    graft: AdharaEMGraft,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Extract pure frozen-base last-token tap query states (n_taps, D) on CPU FP16."""
    graft._capture_tap_queries = {}
    try:
        with graft._pure_base_mode():
            graft._forward_logits(input_ids)
        captured = dict(graft._capture_tap_queries)
    finally:
        graft._capture_tap_queries = None
    n_taps = len(graft.config.tap_layers)
    if len(captured) != n_taps:
        raise RuntimeError(f"expected {n_taps} tap captures, got {len(captured)}")
    taps = [captured[t][0, -1].detach().to(device="cpu", dtype=torch.float16) for t in range(n_taps)]
    return torch.stack(taps, dim=0)


def _pad_write_batch(
    seqs: list[torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(int(s.shape[0]) for s in seqs)
    d_model = int(seqs[0].shape[-1])
    out = torch.zeros((len(seqs), max_len, d_model), device=device, dtype=torch.float32)
    mask = torch.zeros((len(seqs), max_len), device=device, dtype=torch.bool)
    for i, seq in enumerate(seqs):
        t_len = int(seq.shape[0])
        out[i, :t_len].copy_(seq.to(device=device, dtype=torch.float32))
        mask[i, :t_len] = True
    return out, mask


def _train_span_router(
    graft: AdharaEMGraft,
    tokenizer: Any,
    episodes: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    device: torch.device,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    gate_weight: float,
    seed: int,
) -> dict[str, Any]:
    """Fast no-base-backward contrastive router + pure-base write-head trainer for V3 span recall."""
    started = perf_counter()
    pos_teach_seqs: list[torch.Tensor] = []
    pos_query_taps: list[torch.Tensor] = []
    pos_query_keys: list[str] = []
    neg_teach_seqs: list[torch.Tensor] = []
    unrel_query_taps: list[torch.Tensor] = []

    for row in episodes:
        should_write = bool(row.get("should_write", True))
        t_ids = torch.tensor([tokenizer.encode(row["teach"], add_special_tokens=True)], device=device, dtype=torch.long)
        if should_write:
            q_ids = torch.tensor([tokenizer.encode(row["query"], add_special_tokens=True)], device=device, dtype=torch.long)
            pos_teach_seqs.append(_extract_pure_base_write_seq(graft, t_ids))
            pos_query_taps.append(_extract_pure_base_query_taps(graft, q_ids))
            pos_query_keys.append(str(row["query"]).strip().lower())
        else:
            neg_teach_seqs.append(_extract_pure_base_write_seq(graft, t_ids))
            if len(unrel_query_taps) < 600:
                unrel_query_taps.append(_extract_pure_base_query_taps(graft, t_ids))

    for row in anchors:
        a_ids = torch.tensor([tokenizer.encode(row["prompt"], add_special_tokens=True)], device=device, dtype=torch.long)
        neg_teach_seqs.append(_extract_pure_base_write_seq(graft, a_ids))
        unrel_query_taps.append(_extract_pure_base_query_taps(graft, a_ids))

    if not pos_teach_seqs or not neg_teach_seqs:
        raise ValueError("span-router requires both positive and negative episodes")

    cache_seconds = round(perf_counter() - started, 3)
    pos_q_all = torch.stack(pos_query_taps, dim=0)  # (N_pos, n_taps, D)
    unrel_q_all = torch.stack(unrel_query_taps, dim=0) if unrel_query_taps else None

    # Train only routing/write parameters; keep frozen storage buffers and skill bifurcations untouched.
    graft.memory.keys.requires_grad_(False)
    graft.memory.values_down.requires_grad_(False)
    graft.memory.value_up.weight.requires_grad_(False)
    train_params = [
        graft.memory.q_proj.weight,
        graft.memory.null_logit,
        graft.memory.layer_scales,
        *graft.write_head.parameters(),
    ]
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=1e-4)
    rng = random.Random(seed)
    n_pos = len(pos_teach_seqs)
    n_neg = len(neg_teach_seqs)
    n_unrel = int(unrel_q_all.shape[0]) if unrel_q_all is not None else 0
    bsz = max(2, min(int(batch_size), n_pos))
    steps_per_epoch = max(1, (n_pos + bsz - 1) // bsz)
    total_steps = max(1, int(epochs) * steps_per_epoch)
    warmup_steps = min(50, max(1, total_steps // 10))
    n_taps = len(graft.config.tap_layers)

    graft.memory.train()
    graft.write_head.train()
    loss_history: list[float] = []
    step_idx = 0
    for _ep in range(max(1, int(epochs))):
        pos_order = list(range(n_pos))
        rng.shuffle(pos_order)
        for start in range(0, n_pos, bsz):
            batch_pos = pos_order[start : start + bsz]
            if len(batch_pos) < 2:
                continue
            batch_neg = [rng.randrange(n_neg) for _ in range(len(batch_pos))]

            if step_idx < warmup_steps:
                cur_lr = lr * float(step_idx + 1) / float(warmup_steps)
            else:
                prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
                cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            pos_h, pos_mask = _pad_write_batch([pos_teach_seqs[i] for i in batch_pos], device)
            neg_h, neg_mask = _pad_write_batch([neg_teach_seqs[i] for i in batch_neg], device)

            pos_prop = graft.write_head.propose(pos_h, token_mask=pos_mask)
            neg_prop = graft.write_head.propose(neg_h, token_mask=neg_mask)

            pos_betas = pos_prop["slot_betas"]  # (B, M)
            neg_betas = neg_prop["slot_betas"]  # (B, M)
            pos_peak = pos_betas.amax(dim=-1).clamp(1e-6, 1.0 - 1e-6)
            neg_peak = neg_betas.amax(dim=-1).clamp(1e-6, 1.0 - 1e-6)
            gate_pos = F.binary_cross_entropy(pos_peak, torch.ones_like(pos_peak))
            gate_neg = F.binary_cross_entropy(neg_peak, torch.zeros_like(neg_peak)) + 0.5 * neg_betas.pow(2).mean()
            # Encourage crisp single-slot commitment so overwrites cleanly reuse 1 slot.
            slot_sparsity = (pos_betas.sum(dim=-1) - pos_peak).clamp(min=0.0).mean()
            gate_loss = gate_pos + gate_neg + 0.1 * slot_sparsity

            # Soft-dominant key per positive episode (tracks the highest-beta committed slot).
            slot_w = F.softmax(pos_betas * 10.0, dim=-1).unsqueeze(-1)
            k_batch = F.normalize((slot_w * pos_prop["slot_keys"]).sum(dim=1), dim=-1, eps=1e-6)  # (B, K)
            b_cur = k_batch.shape[0]
            log_beta = torch.log(pos_peak.clamp(min=1e-4, max=1.0))  # (B,)

            q_taps_b = pos_q_all[batch_pos].to(device=device, dtype=torch.float32)  # (B, n_taps, D)
            scales_abs = graft.memory.layer_scales.abs().float() + 1e-3
            tap_weights = scales_abs / scales_abs.sum()

            nce_loss = k_batch.new_zeros(())
            null_loss = k_batch.new_zeros(())
            unrel_q_b = None
            if unrel_q_all is not None and n_unrel > 0:
                u_idx = [rng.randrange(n_unrel) for _ in range(min(b_cur, n_unrel))]
                unrel_q_b = unrel_q_all[u_idx].to(device=device, dtype=torch.float32)

            q_labels = [pos_query_keys[i] for i in batch_pos]
            same_pairs = [
                (i, j) for i in range(b_cur) for j in range(i + 1, b_cur) if q_labels[i] == q_labels[j]
            ]
            collision_mask = torch.zeros((b_cur, b_cur), device=device, dtype=torch.bool)
            for ia, ib in same_pairs:
                collision_mask[ia, ib] = True
                collision_mask[ib, ia] = True

            targets_pos = torch.arange(b_cur, device=device, dtype=torch.long)
            null_col_pos = graft.memory.null_logit.float().expand(b_cur, 1)
            for t in range(n_taps):
                q_t = F.normalize(graft.memory.q_proj(q_taps_b[:, t, :].to(graft.memory.q_proj.weight)).float(), dim=-1, eps=1e-6)
                cos_mat = q_t @ k_batch.T  # (B, B)
                logits_pos = (cos_mat * 12.0 + log_beta.unsqueeze(0)).masked_fill(collision_mask, -1e9)
                logits_full = torch.cat([logits_pos, null_col_pos], dim=-1)  # (B, B+1)
                nce_loss = nce_loss + tap_weights[t] * F.cross_entropy(logits_full, targets_pos)
                if unrel_q_b is not None:
                    u_cur = unrel_q_b.shape[0]
                    uq_t = F.normalize(graft.memory.q_proj(unrel_q_b[:, t, :].to(graft.memory.q_proj.weight)).float(), dim=-1, eps=1e-6)
                    u_cos = uq_t @ k_batch.T  # (U, B)
                    u_logits = torch.cat(
                        [u_cos * 12.0 + log_beta.unsqueeze(0), graft.memory.null_logit.float().expand(u_cur, 1)],
                        dim=-1,
                    )
                    u_tgt = torch.full((u_cur,), b_cur, device=device, dtype=torch.long)
                    u_hinge = F.relu(u_cos - 0.08).pow(2).mean()
                    null_loss = null_loss + tap_weights[t] * (F.cross_entropy(u_logits, u_tgt) + 2.0 * u_hinge)

            # Align keys of any same-query episodes in the batch so overwrites hit the same slot.
            align_loss = k_batch.new_zeros(())
            if same_pairs:
                idx_a = torch.tensor([p[0] for p in same_pairs], device=device, dtype=torch.long)
                idx_b = torch.tensor([p[1] for p in same_pairs], device=device, dtype=torch.long)
                align_loss = (1.0 - (k_batch[idx_a] * k_batch[idx_b]).sum(dim=-1)).mean()

            loss = gate_weight * gate_loss + nce_loss + null_loss + 0.5 * align_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            loss_history.append(float(loss.detach().item()))
            step_idx += 1

    graft.memory.eval()
    graft.write_head.eval()
    return {
        "cached_pos": n_pos,
        "cached_neg": n_neg,
        "cached_unrel_queries": n_unrel,
        "cache_seconds": cache_seconds,
        "train_seconds": round(perf_counter() - started - cache_seconds, 3),
        "optimizer_steps": step_idx,
        "initial_loss": loss_history[0] if loss_history else None,
        "final_loss": loss_history[-1] if loss_history else None,
        "null_logit": round(float(graft.memory.null_logit.detach().item()), 4),
    }


def _collect_dual_grads_and_states(
    graft: AdharaEMGraft,
    tokenizer: Any,
    candidates: list[str],
    rows: list[dict[str, Any]],
    device: torch.device,
    hidden_size: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Collect feature-summed output grads (D,) and input hidden states (N, D) on frozen modules."""
    mod_map = dict(graft.base_model.named_modules())
    inputs_buf: dict[str, list[torch.Tensor]] = {p: [] for p in candidates}
    grads_acc: dict[str, torch.Tensor] = {p: torch.zeros(hidden_size, device=device, dtype=torch.float32) for p in candidates}
    step_outputs: dict[str, list[torch.Tensor]] = {p: [] for p in candidates}

    handles = []
    for path in candidates:
        mod = mod_map[path]

        def _hook(_m: torch.nn.Module, inp: Any, out: Any, _p: str = path) -> None:
            if inp and isinstance(inp[0], torch.Tensor):
                inputs_buf[_p].append(inp[0].detach().reshape(-1, hidden_size).float().cpu())
            y = out[0] if isinstance(out, tuple) else out
            if isinstance(y, torch.Tensor) and y.requires_grad:
                y.retain_grad()
                step_outputs[_p].append(y)

        handles.append(mod.register_forward_hook(_hook))

    try:
        for row in rows:
            for p in candidates:
                step_outputs[p].clear()
            loss, _ = _text_nll(graft, tokenizer, row["prompt"], row["answer"], device)
            if loss.requires_grad:
                loss.backward()
            for p in candidates:
                for y in step_outputs[p]:
                    if y.grad is not None:
                        grad = y.grad.detach().reshape(-1, hidden_size).float().sum(dim=0)
                        grads_acc[p] += grad.to(grads_acc[p].device)
    finally:
        for h in handles:
            h.remove()

    states = {p: torch.cat(vs, dim=0) for p, vs in inputs_buf.items() if vs}
    return grads_acc, states


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit and train Adhara-EM adapters on a frozen MoE backbone")
    parser.add_argument("--preset", choices=("35b_a3b", "35b_a3b_q36", "tiny_test"), default="35b_a3b")
    parser.add_argument("--base-model", type=str, default="", help="Override HuggingFace model ID or local path")
    parser.add_argument("--mode", choices=("audit", "write-head", "span-router", "skill-evolve", "eval"), required=True)
    parser.add_argument("--brain-in", type=Path, default=None)
    parser.add_argument("--brain-out", type=Path, default=None)
    parser.add_argument("--episodes", type=Path, default=None, help="JSONL with teach/query/answer/should_write")
    parser.add_argument("--eval-episodes", type=Path, default=None, help="Held-out JSONL for cold-start evaluation")
    parser.add_argument("--skills", type=Path, default=None, help="JSONL with prompt/answer")
    parser.add_argument("--anchors", type=Path, default=None, help="JSONL with prompt/answer retention anchors")
    parser.add_argument("--expert-paths", type=str, nargs="*", default=None)
    parser.add_argument("--top-experts", type=int, default=4)
    parser.add_argument("--gate-weight", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=0.5)
    parser.add_argument("--max-anchor-degradation", type=float, default=0.03)
    parser.add_argument("--max-gpu-gb", type=int, default=36)
    parser.add_argument("--max-cpu-gb", type=int, default=80)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--memory-value-rank", type=int, default=None)
    parser.add_argument("--write-slot-dim", type=int, default=None)
    parser.add_argument("--memory-read-mode", choices=("span", "latent", "hybrid"), default=None)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.mode in ("write-head", "skill-evolve") and args.steps < 1:
        parser.error("--steps must be positive for training")

    torch.manual_seed(args.seed)
    overrides: dict[str, Any] = {"load_in_4bit": not args.no_4bit}
    if args.base_model:
        overrides["base_model_id"] = args.base_model
    if args.memory_value_rank is not None:
        overrides["memory_value_rank"] = int(args.memory_value_rank)
    if args.write_slot_dim is not None:
        overrides["write_slot_dim"] = int(args.write_slot_dim)
    if args.memory_read_mode is not None:
        overrides["memory_read_mode"] = str(args.memory_read_mode)
    cfg = EMConfig.from_preset(args.preset, **overrides)
    device = torch.device(args.device)

    base_model, tokenizer = load_hf_base(
        cfg,
        device_map="auto" if device.type == "cuda" else "cpu",
        max_gpu_gb=args.max_gpu_gb,
        max_cpu_gb=args.max_cpu_gb,
    )
    graft = AdharaEMGraft(base_model, cfg)
    graft.memory.to(device)
    graft.write_head.to(device)
    if args.brain_in is not None:
        graft.load_brain_pack(args.brain_in)

    report: dict[str, Any] = {
        "em_name": cfg.em_name,
        "base_model_id": cfg.base_model_id,
        "mode": args.mode,
        "hidden_size": cfg.hidden_size,
        "num_layers": len(find_decoder_layers(base_model)),
        "tap_layers": list(cfg.tap_layers),
        "brain_params": graft.brain_param_count(),
    }

    if args.mode == "audit":
        sample = torch.tensor([tokenizer.encode("Hello Adhara", add_special_tokens=True)], device=device)
        report["zero_step_max_abs_diff"] = graft.verify_zero_step_identity(sample)
        if device.type == "cuda":
            report["allocated_vram_gb"] = round(torch.cuda.memory_allocated(device) / (1024**3), 2)
    elif args.mode == "write-head":
        episodes = _read_jsonl(args.episodes)
        if not episodes:
            raise ValueError("--episodes JSONL is required for --mode write-head")
        graft.enable_training_checkpointing()
        # Keep runtime storage slots frozen during write-head training so recall cannot cheat via static slots.
        graft.memory.keys.requires_grad_(False)
        graft.memory.values_down.requires_grad_(False)
        params = [
            p for p in graft.memory.parameters() if p.requires_grad
        ] + list(graft.write_head.parameters())
        opt = torch.optim.AdamW(params, lr=args.lr)
        warmup_steps = min(100, max(1, args.steps // 10))
        prev_slots: deque[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = deque(maxlen=2)
        losses: list[float] = []
        grad_steps = 0
        graft.memory.train()
        graft.write_head.train()
        for step in range(args.steps):
            started = perf_counter()
            if step < warmup_steps:
                cur_lr = args.lr * float(step + 1) / float(warmup_steps)
            else:
                progress = float(step - warmup_steps) / float(max(1, args.steps - warmup_steps))
                cur_lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            row = episodes[step % len(episodes)]
            opt.zero_grad(set_to_none=True)
            should_write = bool(row.get("should_write", True))
            teach_ids = torch.tensor([tokenizer.encode(row["teach"], add_special_tokens=True)], device=device)
            obs = graft.observe_user_turn(teach_ids, allow_write=True, differentiable=True)
            peak_beta = obs["slot_betas"].amax(dim=-1).clamp(1e-6, 1.0 - 1e-6)
            gate_tgt = torch.tensor([1.0 if should_write else 0.0], device=device, dtype=torch.float32)
            gate_loss = F.binary_cross_entropy(peak_beta, gate_tgt)
            if should_write:
                cur_k, cur_v, cur_b = obs["overrides"]
                if prev_slots:
                    combined_ov = (
                        torch.cat([cur_k, *(s[0] for s in prev_slots)], dim=1),
                        torch.cat([cur_v, *(s[1] for s in prev_slots)], dim=1),
                        torch.cat([cur_b, *(s[2] for s in prev_slots)], dim=1),
                    )
                else:
                    combined_ov = (cur_k, cur_v, cur_b)
                qa_loss, margin_loss = _text_nll(
                    graft,
                    tokenizer,
                    row["query"],
                    row["answer"],
                    device,
                    slot_overrides=combined_ov,
                    distractor=row.get("distractor"),
                )
                loss = qa_loss + 0.5 * margin_loss + args.gate_weight * gate_loss
                prev_slots.append((cur_k.detach(), cur_v.detach(), cur_b.detach()))
            else:
                loss = args.gate_weight * gate_loss + obs["slot_betas"].pow(2).mean()
            loss.backward()
            beta_grad = graft.write_head.beta_proj.weight.grad
            grad_nonzero = beta_grad is not None and bool(beta_grad.count_nonzero().item())
            grad_steps += int(grad_nonzero)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss.detach().item()))
            _log_step(args.mode, step, args.steps, started, losses[-1], grad_nonzero)
            if args.save_every > 0 and args.brain_out is not None and (step + 1) % args.save_every == 0 and (step + 1) < args.steps:
                graft.save_brain_pack(args.brain_out)
        report["write_head_grad_steps"] = grad_steps
        report["initial_loss"] = losses[0]
        report["final_loss"] = losses[-1]
        if args.eval_episodes is not None:
            report["eval"] = _eval_episodes(graft, tokenizer, _read_jsonl(args.eval_episodes), device)
    elif args.mode == "span-router":
        episodes = _read_jsonl(args.episodes)
        anchors = _read_jsonl(args.anchors)
        if not episodes:
            raise ValueError("--episodes JSONL is required for --mode span-router")
        graft.config.memory_read_mode = "span"
        report["span_router"] = _train_span_router(
            graft,
            tokenizer,
            episodes,
            anchors,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            gate_weight=args.gate_weight,
            seed=args.seed,
        )
        if args.eval_episodes is not None:
            report["eval"] = _eval_episodes(graft, tokenizer, _read_jsonl(args.eval_episodes), device)
    elif args.mode == "skill-evolve":
        skills = _read_jsonl(args.skills)
        anchors = _read_jsonl(args.anchors)
        if not skills or not anchors:
            raise ValueError("--skills and --anchors JSONL files are required for --mode skill-evolve")
        graft.enable_training_checkpointing()
        candidates = args.expert_paths or _candidate_expert_paths(base_model, cfg.tap_layers)
        if not candidates:
            raise ValueError("no candidate MoE experts found; pass --expert-paths explicitly")

        # Dual-backward conflict localization on candidate outputs (compatible with 4-bit frozen bases).
        probe_skills = skills[: min(16, len(skills))]
        probe_anchors = anchors[: min(16, len(anchors))]
        skill_grads, skill_states = _collect_dual_grads_and_states(
            graft, tokenizer, candidates, probe_skills, device, cfg.hidden_size
        )
        anchor_grads, anchor_states = _collect_dual_grads_and_states(
            graft, tokenizer, candidates, probe_anchors, device, cfg.hidden_size
        )

        ranked: list[tuple[float, float, str]] = []
        for path in candidates:
            if path not in skill_states or path not in anchor_states:
                continue
            conflict = compute_conflict_score(skill_grads[path], anchor_grads[path])
            demand = float(skill_grads[path].norm().item())
            ranked.append((conflict, demand, path))
        ranked.sort(reverse=True)
        chosen = ranked[: max(1, int(args.top_experts))]
        if not chosen:
            raise RuntimeError("no candidate MoE modules produced hidden states on both probe sets")

        # Record baseline anchor log-probs & NLL before attaching/training children.
        with torch.no_grad():
            base_anchor_refs: list[tuple[torch.Tensor, int, int, torch.Tensor]] = []
            pre_anchor_nlls: list[float] = []
            for row in probe_anchors:
                p_ids = tokenizer.encode(row["prompt"], add_special_tokens=True)
                a_ids = tokenizer.encode(row["answer"], add_special_tokens=False)
                if not a_ids:
                    continue
                full = torch.tensor([p_ids + a_ids], device=device, dtype=torch.long)
                logits = graft(full).float()
                start = max(0, len(p_ids) - 1)
                pred = logits[:, start : start + len(a_ids), :]
                tgt = torch.tensor([a_ids], device=pred.device, dtype=torch.long)
                pre_anchor_nlls.append(float(F.cross_entropy(pred.reshape(-1, pred.shape[-1]), tgt.reshape(-1)).item()))
                base_anchor_refs.append((full, start, len(a_ids), F.log_softmax(pred, dim=-1).detach()))
        pre_anchor_nll = sum(pre_anchor_nlls) / max(1, len(pre_anchor_nlls))

        attached: list[str] = []
        for _conflict, _demand, path in chosen:
            direction = F.normalize(skill_states[path].mean(dim=0) - anchor_states[path].mean(dim=0), dim=-1, eps=1e-6)
            thr = calibrate_joint_threshold(anchor_states[path], direction, delta=cfg.bifurcation_delta)
            graft.attach_bifurcation(path, direction, thr)
            attached.append(path)

        trainable = [p for path in attached for br in graft.bifurcations[path].branches for p in br.parameters()]
        opt = torch.optim.AdamW(trainable, lr=args.lr)
        losses = []
        grad_steps = 0
        for step in range(args.steps):
            started = perf_counter()
            row = skills[step % len(skills)]
            opt.zero_grad(set_to_none=True)
            skill_loss, _ = _text_nll(graft, tokenizer, row["prompt"], row["answer"], device)
            kl_loss = skill_loss.new_zeros(())
            if base_anchor_refs and args.kl_weight > 0.0:
                full_a, start_a, len_a, ref_lp = base_anchor_refs[step % len(base_anchor_refs)]
                cur_pred = graft(full_a).float()[:, start_a : start_a + len_a, :]
                cur_lp = F.log_softmax(cur_pred, dim=-1)
                kl_loss = F.kl_div(cur_lp, ref_lp, log_target=True, reduction="batchmean")
            loss = skill_loss + args.kl_weight * kl_loss
            loss.backward()
            grad_nonzero = any(p.grad is not None and bool(p.grad.count_nonzero().item()) for p in trainable)
            grad_steps += int(grad_nonzero)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            losses.append(float(skill_loss.detach().item()))
            _log_step(args.mode, step, args.steps, started, float(loss.detach().item()), grad_nonzero)

        with torch.no_grad():
            post_anchor_nlls = [
                float(_text_nll(graft, tokenizer, r["prompt"], r["answer"], device)[0].item()) for r in probe_anchors
            ]
        post_anchor_nll = sum(post_anchor_nlls) / max(1, len(post_anchor_nlls))
        accepted = post_anchor_nll <= pre_anchor_nll * (1.0 + args.max_anchor_degradation)
        if not accepted:
            for path in attached:
                graft.bifurcations[path].revert()

        report.update(
            attached_experts=attached,
            bifurcation_grad_steps=grad_steps,
            accepted=accepted,
            pre_anchor_nll=pre_anchor_nll,
            post_anchor_nll=post_anchor_nll,
            initial_skill_loss=losses[0],
            final_skill_loss=losses[-1],
        )
    elif args.mode == "eval":
        if args.eval_episodes is not None:
            report["episodes_eval"] = _eval_episodes(graft, tokenizer, _read_jsonl(args.eval_episodes), device)
        rows = _read_jsonl(args.skills or args.anchors)
        if rows:
            vals = [float(_text_nll(graft, tokenizer, r["prompt"], r["answer"], device)[0].item()) for r in rows]
            report["mean_nll"] = sum(vals) / max(1, len(vals))

    if args.brain_out is not None:
        graft.save_brain_pack(args.brain_out)
        report["brain_out"] = str(args.brain_out)
    graft.remove_hooks()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
