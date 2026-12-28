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
    resolve_backbone,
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
    """Delegate candidate expert / MLP discovery to the resolved backbone adapter."""
    return resolve_backbone(model).candidate_bifurcation_paths(model, tap_layers, limit=limit)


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


@torch.no_grad()
def _eval_span_router_dev(
    graft: AdharaEMGraft,
    pos_seqs: list[torch.Tensor],
    pos_q_seqs: list[torch.Tensor],
    neg_seqs: list[torch.Tensor],
    unrel_q_seqs: list[torch.Tensor],
    device: torch.device,
    seed: int,
    pos_is_update: list[bool] | None = None,
) -> dict[str, float]:
    """Evaluate write gate, update gate, single/multi-fact recall, and unrelated rejection on disjoint dev."""
    graft.memory.eval()
    graft.write_head.eval()
    w_thr = float(graft.config.span_retrieve_min_weight)
    c_thr = float(graft.config.span_retrieve_min_cosine)
    gate_thr = float(graft.config.write_gate_threshold)
    upd_thr = float(graft.config.update_gate_threshold)
    overwrite_thr = float(graft.config.overwrite_cosine_threshold)
    new_fact_thr = float(graft.config.new_fact_overwrite_cosine)
    null_val = float(graft.memory.null_logit.detach().item())

    pos_betas_list: list[float] = []
    pos_upd_list: list[float] = []
    pos_keys_list: list[torch.Tensor] = []
    pos_q_list: list[torch.Tensor] = []
    query_false = 0
    for i in range(0, len(pos_seqs), 64):
        h, mask = _pad_write_batch(pos_seqs[i : i + 64], device)
        prop = graft.write_head.propose(h, token_mask=mask)
        pb = prop["slot_betas"]
        pk, pidx = pb.max(dim=-1)
        ar = torch.arange(pb.shape[0], device=device)
        chosen_k = prop["slot_keys"][ar, pidx]
        chosen_u = prop["slot_updates"][ar, pidx]
        pos_betas_list.extend(pk.tolist())
        pos_upd_list.extend(chosen_u.tolist())
        pos_keys_list.append(F.normalize(chosen_k.float(), dim=-1, eps=1e-6))

        qh, qm = _pad_write_batch(pos_q_seqs[i : i + 64], device)
        pos_q_list.append(graft.memory.encode_query_seq(qh, token_mask=qm))
        q_prop = graft.write_head.propose(qh, token_mask=qm)
        query_false += int((q_prop["slot_betas"].amax(dim=-1) >= gate_thr).sum().item())

    neg_false = 0
    for i in range(0, len(neg_seqs), 64):
        h, mask = _pad_write_batch(neg_seqs[i : i + 64], device)
        prop = graft.write_head.propose(h, token_mask=mask)
        neg_false += int((prop["slot_betas"].amax(dim=-1) >= gate_thr).sum().item())

    k_all = torch.cat(pos_keys_list, dim=0)
    q_all = torch.cat(pos_q_list, dim=0)
    b_all = torch.tensor(pos_betas_list, device=device, dtype=torch.float32)
    u_all = torch.tensor(pos_upd_list, device=device, dtype=torch.float32)
    written_mask = b_all >= gate_thr
    pos_write_rate = float(written_mask.float().mean().item())
    neg_false_rate = float(neg_false) / float(max(1, len(neg_seqs)))
    query_false_rate = float(query_false) / float(max(1, len(pos_q_seqs)))

    update_tpr = 0.0
    update_fpr = 0.0
    false_overwrite_rate = 0.0
    has_upd = bool(pos_is_update) and any(pos_is_update) and not all(pos_is_update)
    if has_upd and pos_is_update is not None:
        upd_lbl = torch.tensor(pos_is_update, device=device, dtype=torch.bool)
        upd_pred = u_all >= upd_thr
        update_tpr = float((upd_pred & upd_lbl).float().sum().item() / upd_lbl.float().sum().clamp(min=1.0).item())
        update_fpr = float((upd_pred & (~upd_lbl)).float().sum().item() / (~upd_lbl).float().sum().clamp(min=1.0).item())
        # Measure cross-entity false overwrite collisions on streaming non-correction dev facts (up to 100).
        new_ids = [idx for idx in range(k_all.shape[0]) if (not pos_is_update[idx]) and bool(written_mask[idx].item())]
        stream_ids = new_ids[:100]
        if len(stream_ids) >= 2:
            stored_k: list[torch.Tensor] = []
            collisions = 0
            for idx in stream_ids:
                k_cur = k_all[idx]
                eff_thr = overwrite_thr if float(u_all[idx].item()) >= upd_thr else new_fact_thr
                if stored_k:
                    prev_mat = torch.stack(stored_k, dim=0)
                    max_cos = float((prev_mat @ k_cur).max().item())
                    if max_cos > eff_thr:
                        collisions += 1
                        continue
                stored_k.append(k_cur)
            false_overwrite_rate = float(collisions) / float(len(stream_ids))

    log_b = torch.log(b_all.clamp(min=1e-4, max=1.0))
    cos_1 = (q_all * k_all).sum(dim=-1)
    w_1 = torch.sigmoid(cos_1 * 12.0 + log_b - null_val)
    single_recalled = written_mask & (w_1 >= w_thr) & (cos_1 >= c_thr)
    single_recall_rate = float(single_recalled.float().mean().item())

    uq_all = None
    if unrel_q_seqs:
        uq_parts = []
        for i in range(0, len(unrel_q_seqs), 64):
            uh, um = _pad_write_batch(unrel_q_seqs[i : i + 64], device)
            uq_parts.append(graft.memory.encode_query_seq(uh, token_mask=um))
        uq_all = torch.cat(uq_parts, dim=0)

    rng = random.Random(seed)
    order = [i for i in range(k_all.shape[0]) if bool(written_mask[i].item())]
    rng.shuffle(order)
    bank_size = min(8, len(order))
    multi_hits = 0
    multi_exact_only = 0
    multi_total = 0
    unrel_false = 0
    unrel_total = 0

    if bank_size >= 2:
        for start in range(0, len(order) - bank_size + 1, bank_size):
            g_t = torch.tensor(order[start : start + bank_size], device=device, dtype=torch.long)
            kb = k_all[g_t]
            qb = q_all[g_t]
            lb = log_b[g_t]
            cm = qb @ kb.T
            null_c = torch.full((bank_size, 1), null_val, device=device)
            wm = F.softmax(torch.cat([cm * 12.0 + lb.unsqueeze(0), null_c], dim=-1), dim=-1)[:, :-1]
            top_w, top_i = wm.max(dim=-1)
            top_c = cm[torch.arange(bank_size, device=device), top_i]
            hits = (top_i == torch.arange(bank_size, device=device)) & (top_w >= w_thr) & (top_c >= c_thr)
            selected = (wm >= w_thr) & (cm >= c_thr)
            exact_only = hits & (selected.sum(dim=-1) == 1)
            multi_hits += int(hits.sum().item())
            multi_exact_only += int(exact_only.sum().item())
            multi_total += bank_size

            if uq_all is not None and unrel_total < 600:
                u_n = uq_all.shape[0]
                ucm = uq_all @ kb.T
                u_null = torch.full((u_n, 1), null_val, device=device)
                uwm = F.softmax(torch.cat([ucm * 12.0 + lb.unsqueeze(0), u_null], dim=-1), dim=-1)[:, :-1]
                u_bad = ((uwm >= w_thr) & (ucm >= c_thr)).any(dim=-1)
                unrel_false += int(u_bad.sum().item())
                unrel_total += u_n

    multi_acc = float(multi_hits) / float(max(1, multi_total))
    multi_exact_rate = float(multi_exact_only) / float(max(1, multi_total))
    unrel_false_rate = float(unrel_false) / float(max(1, unrel_total))
    score = (
        pos_write_rate
        - 2.0 * neg_false_rate
        - 2.0 * query_false_rate
        + single_recall_rate
        + 0.5 * multi_acc
        + 0.5 * multi_exact_rate
        - 2.0 * unrel_false_rate
    )
    if has_upd:
        score = score + 0.5 * update_tpr - 1.0 * update_fpr - 1.5 * false_overwrite_rate
    metrics = {
        "pos_write_rate": round(pos_write_rate, 4),
        "neg_false_write_rate": round(neg_false_rate, 4),
        "query_false_write_rate": round(query_false_rate, 4),
        "single_recall_rate": round(single_recall_rate, 4),
        "multifact_top1_acc": round(multi_acc, 4),
        "multifact_exact_single_acc": round(multi_exact_rate, 4),
        "unrel_false_recall_rate": round(unrel_false_rate, 4),
        "dev_score": round(score, 4),
    }
    if has_upd:
        metrics["update_tpr"] = round(update_tpr, 4)
        metrics["update_fpr"] = round(update_fpr, 4)
        metrics["dev_false_overwrite_rate"] = round(false_overwrite_rate, 4)
    if len(order) >= 64:
        g64 = torch.tensor(order[:64], device=device, dtype=torch.long)
        cm64 = q_all[g64] @ k_all[g64].T
        lb64 = log_b[g64]
        top4_c, top4_i = torch.topk(cm64, k=4, dim=-1)
        top4_b = lb64.index_select(0, top4_i.reshape(-1)).view(64, 4)
        wm64 = F.softmax(torch.cat([top4_c * 12.0 + top4_b, torch.full((64, 1), null_val, device=device)], dim=-1), dim=-1)[:, :-1]
        diag64 = torch.arange(64, device=device)
        t1_hit = (top4_i[:, 0] == diag64) & (wm64[:, 0] >= w_thr) & (top4_c[:, 0] >= c_thr)
        t4_hit = ((top4_i == diag64.unsqueeze(-1)) & (wm64 >= w_thr) & (top4_c >= c_thr)).any(dim=-1)
        metrics["dev_bank64_top1"] = round(float(t1_hit.float().mean().item()), 4)
        metrics["dev_bank64_top4"] = round(float(t4_hit.float().mean().item()), 4)
    return metrics


def _compute_centered_svd_basis(
    seqs: list[torch.Tensor],
    key_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compute corpus mean and mu-orthogonal top-K right singular basis for zero-bias semantic anchoring."""
    if not seqs:
        return None
    means = torch.stack([s.float().mean(dim=0) for s in seqs], dim=0)
    if means.shape[0] < 4:
        return None
    mu = means.mean(dim=0)
    mu_norm = mu.norm()
    if float(mu_norm.item()) > 1e-6:
        u_mu = mu / mu_norm
        orth = means - (means @ u_mu).unsqueeze(-1) * u_mu.unsqueeze(0)
    else:
        u_mu = None
        orth = means - mu.unsqueeze(0)
    # Use PCA on CPU float32 for deterministic, memory-light SVD regardless of VRAM cap.
    try:
        _, _, vh = torch.linalg.svd(orth.cpu(), full_matrices=False)
    except RuntimeError:
        return None
    if vh.shape[0] < key_dim:
        return None
    basis = vh[:key_dim].clone()
    if u_mu is not None:
        u_cpu = u_mu.cpu()
        basis = basis - (basis @ u_cpu).unsqueeze(-1) * u_cpu.unsqueeze(0)
        basis = F.normalize(basis, dim=-1, eps=1e-6)
    return mu.to(device=device, dtype=torch.float32), basis.to(device=device, dtype=torch.float32)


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
    repel_weight: float = 0.5,
    update_weight: float = 0.6,
    query_neg_weight: float = 0.75,
    self_align_weight: float = 0.30,
    sem_preserve_weight: float = 0.20,
    svd_init: bool = True,
    queue_size: int = 0,
    dropout: float = 0.2,
    max_null_logit: float = 2.4,
    feature_cache: Path | None = None,
    seed: int,
) -> dict[str, Any]:
    """Fast no-base-backward Layer-40 symmetric bi-encoder router + pure-base write-head trainer."""
    started = perf_counter()
    graft.config.span_query_source = "final"
    cache_loaded = False

    if feature_cache is not None and feature_cache.is_file():
        cached = torch.load(feature_cache, map_location="cpu", weights_only=True)
        if cached.get("format") == "adhara_em_final_cache_v1":
            pos_teach_seqs = list(cached["pos_teach"])
            pos_query_seqs = list(cached["pos_query"])
            pos_query_keys = list(cached["pos_qkeys"])
            pos_teach_keys = (
                list(cached["pos_tkeys"])
                if "pos_tkeys" in cached and len(cached["pos_tkeys"]) == len(pos_teach_seqs)
                else [str(i) for i in range(len(pos_teach_seqs))]
            )
            neg_teach_seqs = list(cached["neg_teach"])
            anchor_seqs = list(cached["anchor_seqs"])
            if "pos_is_update" in cached and len(cached["pos_is_update"]) == len(pos_teach_seqs):
                pos_is_update = [bool(x) for x in cached["pos_is_update"]]
            else:
                ep_pos_rows = [r for r in episodes if bool(r.get("should_write", True))]
                ep_pos_qkeys = [
                    str(r.get("group_key") or r["query"]).strip().lower() for r in ep_pos_rows
                ]
                if len(ep_pos_qkeys) == len(pos_query_keys) and ep_pos_qkeys == pos_query_keys:
                    pos_is_update = [
                        bool(r.get("is_update", r.get("topic") == "correction")) for r in ep_pos_rows
                    ]
                else:
                    pos_is_update = [False] * len(pos_teach_seqs)
            cache_loaded = True

    if not cache_loaded:
        seq_memo: dict[str, torch.Tensor] = {}

        def _get_seq(text: str) -> torch.Tensor:
            if text not in seq_memo:
                ids = torch.tensor([tokenizer.encode(text, add_special_tokens=True)], device=device, dtype=torch.long)
                seq_memo[text] = _extract_pure_base_write_seq(graft, ids)
            return seq_memo[text]

        pos_teach_seqs = []
        pos_query_seqs = []
        pos_query_keys = []
        pos_teach_keys = []
        pos_is_update = []
        neg_teach_seqs = []
        anchor_seqs = []

        for row in episodes:
            should_write = bool(row.get("should_write", True))
            if should_write:
                pos_teach_seqs.append(_get_seq(row["teach"]))
                pos_query_seqs.append(_get_seq(row["query"]))
                pos_query_keys.append(str(row.get("group_key") or row["query"]).strip().lower())
                pos_teach_keys.append(str(row["teach"]).strip().lower())
                pos_is_update.append(bool(row.get("is_update", row.get("topic") == "correction")))
            else:
                neg_teach_seqs.append(_get_seq(row["teach"]))

        for row in anchors:
            anchor_seqs.append(_get_seq(row["prompt"]))

        if feature_cache is not None:
            feature_cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "format": "adhara_em_final_cache_v1",
                    "pos_teach": pos_teach_seqs,
                    "pos_query": pos_query_seqs,
                    "pos_qkeys": pos_query_keys,
                    "pos_tkeys": pos_teach_keys,
                    "pos_is_update": pos_is_update,
                    "neg_teach": neg_teach_seqs,
                    "anchor_seqs": anchor_seqs,
                },
                feature_cache,
            )

    if not pos_teach_seqs or not (neg_teach_seqs or anchor_seqs):
        raise ValueError("span-router requires both positive and negative episodes")

    cache_seconds = round(perf_counter() - started, 3)
    rng = random.Random(seed)

    # Strictly disjoint 90/10 train/dev split grouped by query/fact group key (zero paraphrase leakage).
    q_groups: dict[str, list[int]] = {}
    for idx, qk in enumerate(pos_query_keys):
        q_groups.setdefault(qk, []).append(idx)
    group_keys = list(q_groups.keys())
    rng.shuffle(group_keys)

    use_dev = len(group_keys) >= 20 and len(neg_teach_seqs) >= 20
    if use_dev:
        dev_pos_idx: list[int] = []
        tr_pos_idx: list[int] = []
        target_dev_pos = max(10, int(len(pos_teach_seqs) * 0.1))
        for gk in group_keys:
            if len(dev_pos_idx) < target_dev_pos:
                dev_pos_idx.extend(q_groups[gk])
            else:
                tr_pos_idx.extend(q_groups[gk])

        n_idx = list(range(len(neg_teach_seqs)))
        a_idx = list(range(len(anchor_seqs)))
        rng.shuffle(n_idx)
        rng.shuffle(a_idx)
        n_cut = max(10, int(len(n_idx) * 0.1))
        a_cut = max(4, int(len(a_idx) * 0.15)) if a_idx else 0

        dev_pos_seqs = [pos_teach_seqs[i] for i in dev_pos_idx]
        dev_pos_q = [pos_query_seqs[i] for i in dev_pos_idx]
        dev_pos_upd = [pos_is_update[i] for i in dev_pos_idx]
        dev_neg_only = [neg_teach_seqs[i] for i in n_idx[:n_cut]]
        dev_anc_only = [anchor_seqs[i] for i in a_idx[:a_cut]]
        dev_neg_seqs = dev_neg_only + dev_anc_only
        dev_unrel_seqs = dev_anc_only + dev_neg_only[:120]

        tr_pos_seqs = [pos_teach_seqs[i] for i in tr_pos_idx]
        tr_pos_q = [pos_query_seqs[i] for i in tr_pos_idx]
        tr_pos_qkeys = [pos_query_keys[i] for i in tr_pos_idx]
        tr_pos_tkeys = [pos_teach_keys[i] for i in tr_pos_idx]
        tr_pos_upd = [pos_is_update[i] for i in tr_pos_idx]
        tr_neg_only = [neg_teach_seqs[i] for i in n_idx[n_cut:]]
        tr_anc_only = [anchor_seqs[i] for i in a_idx[a_cut:]]
        tr_neg_seqs = tr_neg_only + tr_anc_only
        tr_unrel_seqs = tr_anc_only + tr_neg_only[:600]
    else:
        dev_pos_seqs, dev_pos_q, dev_pos_upd, dev_neg_seqs, dev_unrel_seqs = [], [], [], [], []
        tr_pos_seqs = pos_teach_seqs
        tr_pos_q = pos_query_seqs
        tr_pos_qkeys = pos_query_keys
        tr_pos_tkeys = pos_teach_keys
        tr_pos_upd = pos_is_update
        tr_neg_seqs = neg_teach_seqs + anchor_seqs
        tr_unrel_seqs = anchor_seqs + neg_teach_seqs[:600]

    has_update_labels = any(tr_pos_upd) and not all(tr_pos_upd)

    # Compute mu-orthogonal frozen-backbone SVD basis from train split only to preserve pretrained semantics.
    svd_anchor = (
        _compute_centered_svd_basis(
            tr_pos_seqs + tr_pos_q + tr_neg_seqs[: min(len(tr_neg_seqs), 2000)],
            graft.memory.key_dim,
            device,
        )
        if (svd_init or sem_preserve_weight > 0.0)
        else None
    )
    if svd_init and svd_anchor is not None:
        with torch.no_grad():
            graft.memory.q_proj.weight.copy_(svd_anchor[1].to(graft.memory.q_proj.weight))

    # Freeze uniform positive layer_scales and storage buffers; train only Layer-40 symmetric router + write_head.
    n_taps = len(graft.config.tap_layers)
    with torch.no_grad():
        graft.memory.layer_scales.fill_(1.0 / float(n_taps))
        graft.memory.null_logit.clamp_(0.5, float(max_null_logit))
        if has_update_labels and float(graft.write_head.update_proj.weight.abs().max().item()) == 0.0:
            # Reset legacy-compat bias (+4.0) to neutral correction prior (-1.0) before supervised dual-gate training.
            graft.write_head.update_proj.bias.fill_(-1.0)
    graft.memory.keys.requires_grad_(False)
    graft.memory.values_down.requires_grad_(False)
    graft.memory.value_up.weight.requires_grad_(False)
    graft.memory.layer_scales.requires_grad_(False)
    train_params = [
        graft.memory.q_proj.weight,
        *graft.memory.query_attn.parameters(),
        graft.memory.null_logit,
        *graft.write_head.parameters(),
    ]
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=1e-2)
    n_pos = len(tr_pos_seqs)
    n_neg = len(tr_neg_seqs)
    n_unrel = len(tr_unrel_seqs)
    bsz = max(2, min(int(batch_size), n_pos))
    steps_per_epoch = max(1, (n_pos + bsz - 1) // bsz)
    total_steps = max(1, int(epochs) * steps_per_epoch)
    warmup_steps = min(50, max(1, total_steps // 10))

    loss_history: list[float] = []
    dev_history: list[dict[str, Any]] = []
    best_dev_score = -1e9
    best_epoch = 0
    best_state: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None
    step_idx = 0
    q_max = max(0, int(queue_size))
    key_queue: deque[tuple[torch.Tensor, torch.Tensor, list[str]]] = deque()
    queued_count = 0

    for ep in range(max(1, int(epochs))):
        graft.memory.train()
        graft.write_head.train()
        pos_order = list(range(n_pos))
        rng.shuffle(pos_order)
        ep_losses: list[float] = []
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
            pos_h_raw, pos_mask = _pad_write_batch([tr_pos_seqs[i] for i in batch_pos], device)
            neg_h, neg_mask = _pad_write_batch([tr_neg_seqs[i] for i in batch_neg], device)
            q_h_raw, q_mask = _pad_write_batch([tr_pos_q[i] for i in batch_pos], device)
            if dropout > 0.0:
                pos_h = F.dropout(pos_h_raw, p=dropout, training=True)
                neg_h = F.dropout(neg_h, p=dropout, training=True)
                q_h = F.dropout(q_h_raw, p=dropout, training=True)
            else:
                pos_h, q_h = pos_h_raw, q_h_raw

            pos_prop = graft.write_head.propose(pos_h, token_mask=pos_mask)
            neg_prop = graft.write_head.propose(neg_h, token_mask=neg_mask)

            pos_betas = pos_prop["slot_betas"]
            neg_betas = neg_prop["slot_betas"]
            pos_peak = pos_betas.amax(dim=-1).clamp(1e-6, 1.0 - 1e-6)
            neg_peak = neg_betas.amax(dim=-1).clamp(1e-6, 1.0 - 1e-6)
            gate_pos = F.binary_cross_entropy(pos_peak, torch.ones_like(pos_peak))
            gate_neg = F.binary_cross_entropy(neg_peak, torch.zeros_like(neg_peak)) + 0.5 * neg_betas.pow(2).mean()
            gate_q_neg = pos_betas.new_zeros(())
            if query_neg_weight > 0.0:
                q_write_prop = graft.write_head.propose(q_h, token_mask=q_mask)
                q_betas = q_write_prop["slot_betas"]
                q_peak = q_betas.amax(dim=-1).clamp(1e-6, 1.0 - 1e-6)
                gate_q_neg = F.binary_cross_entropy(q_peak, torch.zeros_like(q_peak)) + 0.5 * q_betas.pow(2).mean()
            slot_sparsity = (pos_betas.sum(dim=-1) - pos_peak).clamp(min=0.0).mean()
            gate_loss = gate_pos + gate_neg + float(query_neg_weight) * gate_q_neg + 0.1 * slot_sparsity

            slot_w = F.softmax(pos_betas * 10.0, dim=-1).unsqueeze(-1)
            k_batch = F.normalize((slot_w * pos_prop["slot_keys"]).sum(dim=1), dim=-1, eps=1e-6)
            q_batch = graft.memory.encode_query_seq(q_h, token_mask=q_mask)
            b_cur = k_batch.shape[0]
            log_beta = torch.log(pos_peak.clamp(min=1e-4, max=1.0))

            q_labels = [tr_pos_qkeys[i] for i in batch_pos]
            t_labels = [tr_pos_tkeys[i] for i in batch_pos]
            same_pairs = [
                (i, j)
                for i in range(b_cur)
                for j in range(i + 1, b_cur)
                if q_labels[i] == q_labels[j] or t_labels[i] == t_labels[j]
            ]
            collision_mask = torch.zeros((b_cur, b_cur), device=device, dtype=torch.bool)
            for ia, ib in same_pairs:
                collision_mask[ia, ib] = True
                collision_mask[ib, ia] = True

            targets_pos = torch.arange(b_cur, device=device, dtype=torch.long)
            null_col_pos = graft.memory.null_logit.float().expand(b_cur, 1)
            cos_mat = q_batch @ k_batch.T
            # Symmetric InfoNCE (q->k with optional large historical key queue + null sink, and k->q anti-hubness).
            q2k_inbatch = (cos_mat * 12.0 + log_beta.unsqueeze(0)).masked_fill(collision_mask, -1e9)
            if q_max > 0 and key_queue:
                q_keys_cat = torch.cat([item[0] for item in key_queue], dim=0)
                q_logb_cat = torch.cat([item[1] for item in key_queue], dim=0)
                q_lbls_cat = [lbl for item in key_queue for lbl in item[2]]
                q_cos_hist = q_batch @ q_keys_cat.T
                hist_coll = torch.zeros((b_cur, q_keys_cat.shape[0]), device=device, dtype=torch.bool)
                for row_i, ql in enumerate(q_labels):
                    for col_j, hl in enumerate(q_lbls_cat):
                        if ql == hl:
                            hist_coll[row_i, col_j] = True
                q2k_hist = (q_cos_hist * 12.0 + q_logb_cat.unsqueeze(0)).masked_fill(hist_coll, -1e9)
                logits_q2k = torch.cat([q2k_inbatch, q2k_hist, null_col_pos], dim=-1)
            else:
                logits_q2k = torch.cat([q2k_inbatch, null_col_pos], dim=-1)
            logits_k2q = (cos_mat.T * 12.0).masked_fill(collision_mask, -1e9)
            nce_loss = 0.65 * F.cross_entropy(logits_q2k, targets_pos) + 0.35 * F.cross_entropy(logits_k2q, targets_pos)

            null_loss = k_batch.new_zeros(())
            if n_unrel > 0:
                u_idx = [rng.randrange(n_unrel) for _ in range(min(b_cur, n_unrel))]
                uh, um = _pad_write_batch([tr_unrel_seqs[i] for i in u_idx], device)
                if dropout > 0.0:
                    uh = F.dropout(uh, p=dropout, training=True)
                uq_batch = graft.memory.encode_query_seq(uh, token_mask=um)
                u_cur = uq_batch.shape[0]
                u_cos = uq_batch @ k_batch.T
                u_logits = torch.cat(
                    [u_cos * 12.0 + log_beta.unsqueeze(0), graft.memory.null_logit.float().expand(u_cur, 1)],
                    dim=-1,
                )
                u_tgt = torch.full((u_cur,), b_cur, device=device, dtype=torch.long)
                u_hinge = F.relu(u_cos - 0.08).pow(2).mean()
                null_loss = F.cross_entropy(u_logits, u_tgt) + 2.0 * u_hinge

            align_loss = k_batch.new_zeros(())
            if same_pairs:
                idx_a = torch.tensor([p[0] for p in same_pairs], device=device, dtype=torch.long)
                idx_b = torch.tensor([p[1] for p in same_pairs], device=device, dtype=torch.long)
                align_loss = (1.0 - (k_batch[idx_a] * k_batch[idx_b]).sum(dim=-1)).mean()

            # Gentle key-key anti-crowding margin prevents distinct same-topic entities from drifting past 0.55 cosine.
            kk_cos = k_batch @ k_batch.T
            eye_mask = torch.eye(b_cur, device=device, dtype=torch.bool)
            distinct_mask = (~eye_mask) & (~collision_mask)
            kk_repel = (
                F.relu(kk_cos.masked_fill(~distinct_mask, -1.0) - 0.55).pow(2).sum()
                / distinct_mask.float().sum().clamp(min=1.0)
            )

            update_loss = k_batch.new_zeros(())
            if has_update_labels:
                upd_probs = (slot_w.squeeze(-1) * pos_prop["slot_updates"]).sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)
                upd_tgt = torch.tensor([1.0 if tr_pos_upd[i] else 0.0 for i in batch_pos], device=device, dtype=torch.float32)
                # Class-weighted BCE (2x on corrections) protects overwrite recall without relaxing new-fact separation.
                update_loss = -(2.0 * upd_tgt * torch.log(upd_probs) + (1.0 - upd_tgt) * torch.log(1.0 - upd_probs)).mean()

            # Shared-space self-alignment keeps write_head keys aligned with query_encoder representations of the same text.
            self_align_loss = k_batch.new_zeros(())
            if self_align_weight > 0.0:
                q_of_teach = graft.memory.encode_query_seq(pos_h, token_mask=pos_mask)
                self_align_loss = (1.0 - (k_batch * q_of_teach).sum(dim=-1)).mean()

            # Frozen-backbone semantic anchor preserves zero-shot hypernym/implicit geometry against InfoNCE overfitting.
            sem_preserve_loss = k_batch.new_zeros(())
            if sem_preserve_weight > 0.0 and svd_anchor is not None:
                mu_v, basis_v = svd_anchor
                pos_w = pos_mask.float().unsqueeze(-1)
                q_w = q_mask.float().unsqueeze(-1)
                pos_mean = (pos_h_raw.float() * pos_w).sum(dim=1) / pos_w.sum(dim=1).clamp(min=1.0)
                q_mean = (q_h_raw.float() * q_w).sum(dim=1) / q_w.sum(dim=1).clamp(min=1.0)
                a_t = F.normalize((pos_mean - mu_v.unsqueeze(0)) @ basis_v.T, dim=-1, eps=1e-6)
                a_q = F.normalize((q_mean - mu_v.unsqueeze(0)) @ basis_v.T, dim=-1, eps=1e-6)
                sem_preserve_loss = 0.5 * (
                    (1.0 - (k_batch * a_t).sum(dim=-1)).mean() + (1.0 - (q_batch * a_q).sum(dim=-1)).mean()
                )

            loss = (
                gate_weight * gate_loss
                + nce_loss
                + null_loss
                + 0.5 * align_loss
                + float(repel_weight) * kk_repel
                + float(update_weight) * update_loss
                + float(self_align_weight) * self_align_loss
                + float(sem_preserve_weight) * sem_preserve_loss
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            with torch.no_grad():
                graft.memory.null_logit.clamp_(0.5, float(max_null_logit))
                if q_max > 0:
                    key_queue.append((k_batch.detach().clone(), log_beta.detach().clone(), list(q_labels)))
                    queued_count += b_cur
                    while queued_count > q_max and len(key_queue) > 1:
                        popped = key_queue.popleft()
                        queued_count -= int(popped[0].shape[0])
            val = float(loss.detach().item())
            loss_history.append(val)
            ep_losses.append(val)
            step_idx += 1

        if use_dev:
            dev_metrics = _eval_span_router_dev(
                graft,
                dev_pos_seqs,
                dev_pos_q,
                dev_neg_seqs,
                dev_unrel_seqs,
                device,
                seed + ep,
                pos_is_update=dev_pos_upd,
            )
            dev_metrics["epoch"] = ep + 1
            dev_metrics["train_loss"] = round(sum(ep_losses) / max(1, len(ep_losses)), 4)
            dev_metrics["null_logit"] = round(float(graft.memory.null_logit.detach().item()), 4)
            dev_history.append(dev_metrics)
            if dev_metrics["dev_score"] > best_dev_score:
                best_dev_score = dev_metrics["dev_score"]
                best_epoch = ep + 1
                best_state = (
                    {k: v.detach().cpu().clone() for k, v in graft.memory.state_dict().items()},
                    {k: v.detach().cpu().clone() for k, v in graft.write_head.state_dict().items()},
                )

    if best_state is not None:
        graft.memory.load_state_dict(best_state[0], strict=True)
        graft.write_head.load_state_dict(best_state[1], strict=True)

    graft.memory.eval()
    graft.write_head.eval()
    return {
        "span_query_source": graft.config.span_query_source,
        "cache_loaded": cache_loaded,
        "cached_pos": len(pos_teach_seqs),
        "cached_updates": sum(1 for x in pos_is_update if x),
        "cached_neg": len(neg_teach_seqs),
        "cached_anchors": len(anchor_seqs),
        "cache_seconds": cache_seconds,
        "train_seconds": round(perf_counter() - started - cache_seconds, 3),
        "optimizer_steps": step_idx,
        "initial_loss": loss_history[0] if loss_history else None,
        "final_loss": loss_history[-1] if loss_history else None,
        "best_epoch": best_epoch if use_dev else int(epochs),
        "best_dev_score": best_dev_score if use_dev else None,
        "dev_history": dev_history,
        "layer_scales": [round(float(x), 4) for x in graft.memory.layer_scales.detach().tolist()],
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
    parser = argparse.ArgumentParser(description="Audit and train Adhara-EM adapters on a frozen MoE/CausalLM backbone")
    parser.add_argument("--config", type=Path, default=None, help="JSON EMConfig file (e.g. config/em_presets/4b_qwen3_1k_mem.json)")
    parser.add_argument("--preset", choices=("35b_a3b", "35b_a3b_q36", "4b_qwen3", "4b_qwen3_1k", "tiny_test"), default="35b_a3b")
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
    parser.add_argument("--repel-weight", type=float, default=0.5)
    parser.add_argument("--update-weight", type=float, default=0.6)
    parser.add_argument("--query-neg-weight", type=float, default=0.75)
    parser.add_argument("--self-align-weight", type=float, default=0.30)
    parser.add_argument("--sem-preserve-weight", type=float, default=0.20)
    parser.add_argument("--no-svd-init", action="store_true")
    parser.add_argument("--queue-size", type=int, default=0, help="FIFO historical key queue size for high-density InfoNCE (e.g. 1024)")
    parser.add_argument("--kl-weight", type=float, default=0.5)
    parser.add_argument("--max-anchor-degradation", type=float, default=0.03)
    parser.add_argument("--max-gpu-gb", type=int, default=36)
    parser.add_argument("--max-cpu-gb", type=int, default=80)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--router-dropout", type=float, default=0.2)
    parser.add_argument("--max-null-logit", type=float, default=2.4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--memory-value-rank", type=int, default=None)
    parser.add_argument("--write-slot-dim", type=int, default=None)
    parser.add_argument("--memory-read-mode", choices=("span", "latent", "hybrid"), default=None)
    parser.add_argument("--span-query-source", choices=("final", "taps"), default=None)
    parser.add_argument("--feature-cache", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.mode in ("write-head", "skill-evolve") and args.steps < 1:
        parser.error("--steps must be positive for training")

    torch.manual_seed(args.seed)
    if args.config is not None:
        cfg = EMConfig.load(args.config)
        if args.no_4bit:
            cfg.load_in_4bit = False
        if args.base_model:
            cfg.base_model_id = args.base_model
        if args.memory_value_rank is not None:
            cfg.memory_value_rank = int(args.memory_value_rank)
        if args.write_slot_dim is not None:
            cfg.write_slot_dim = int(args.write_slot_dim)
        if args.memory_read_mode is not None:
            cfg.memory_read_mode = str(args.memory_read_mode)
        if args.span_query_source is not None:
            cfg.span_query_source = str(args.span_query_source)
    else:
        overrides: dict[str, Any] = {"load_in_4bit": not args.no_4bit}
        if args.base_model:
            overrides["base_model_id"] = args.base_model
        if args.memory_value_rank is not None:
            overrides["memory_value_rank"] = int(args.memory_value_rank)
        if args.write_slot_dim is not None:
            overrides["write_slot_dim"] = int(args.write_slot_dim)
        if args.memory_read_mode is not None:
            overrides["memory_read_mode"] = str(args.memory_read_mode)
        if args.span_query_source is not None:
            overrides["span_query_source"] = str(args.span_query_source)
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
            repel_weight=args.repel_weight,
            update_weight=args.update_weight,
            query_neg_weight=args.query_neg_weight,
            self_align_weight=args.self_align_weight,
            sem_preserve_weight=args.sem_preserve_weight,
            svd_init=not args.no_svd_init,
            queue_size=args.queue_size,
            dropout=args.router_dropout,
            max_null_logit=args.max_null_logit,
            feature_cache=args.feature_cache,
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
