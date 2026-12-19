"""Evaluate an Adhara2.5 soul checkpoint on true long-context NIAH, no-context DeltaNet recall,
repeated-overwrite memory, and SemanticHead embedding isotropy.

All evaluation entities, codes, and distractor haystacks use held-out namespaces completely
disjoint from ``build_long_context_corpus.py`` training subjects.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neural.config import AI_ID, BOS_ID, EOS_ID, USER_ID
from neural.device_utils import autocast_context, resolve_device
from neural.model import AdharaNeuralBrain

_EVAL_SUBJECTS = [
    "Project Heliodor", "Project Obsidian", "Project Cyanite", "Project Peridot",
    "Project Amethyst", "Project Topaz", "Project Zircon", "Project Spinel",
    "苍穹观测站", "灵犀核心", "启明中继站", "青冥阵列",
]

_EVAL_FILLER_SENTENCES = [
    "Distributed storage systems balance throughput, durability, and tail latency across heterogeneous media.",
    "Numerical precision in deep sequence models depends on careful variance scaling and bounded recurrent transitions.",
    "Modern compilers lower high-level tensor graphs into fused memory-bound kernels with static buffer reuse.",
    "在长时间运行的分布式训练集群中，检查点原子落盘与梯度范数监控可以避免数小时算力白白浪费。",
    "线性状态空间与块稀疏检索的混合结构能够在保持恒定推理显存的同时提供跨段精确回忆能力。",
    "海洋观测浮标每隔十分钟记录一次表层水温、盐度与风速数据，并通过低轨卫星回传至地面站。",
]


def _make_filler_tokens(tok, target_tokens: int, rng: random.Random) -> list[int]:
    ids: list[int] = []
    while len(ids) < target_tokens:
        s = _EVAL_FILLER_SENTENCES[rng.randrange(len(_EVAL_FILLER_SENTENCES))]
        ids.extend(tok.encode(s + "\n", allow_special=False))
    return ids[:target_tokens]


@torch.no_grad()
def _score_candidate_logp(
    model: AdharaNeuralBrain,
    prompt_ids: list[int],
    cand_ids: list[int],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    past_kv: list[Any] | None = None,
    position_offset: int | None = None,
) -> float:
    """Mean log-probability of ``cand_ids`` conditioned on ``prompt_ids`` (O(1)-logit tail VRAM!)."""
    if not cand_ids:
        return -1e9
    n_cand = len(cand_ids)
    # Stream long prompts in 4096-token chunks so 64K-128K fits easily in <2GB VRAM on 12GB GPUs
    if past_kv is None and len(prompt_ids) > 4096:
        cur_kv = None
        for start in range(0, len(prompt_ids), 4096):
            chunk = prompt_ids[start : start + 4096]
            x_c = torch.tensor([chunk], dtype=torch.long, device=device)
            with autocast_context(device, amp_dtype):
                out_c = model(
                    x_c,
                    use_live_memory=False,
                    past_kv=cur_kv,
                    isolate_documents=False,
                    logits_tail=1,
                )
            cur_kv = out_c["present_kv"]
            last_logit = out_c["logits"][0, -1].float()
        # First candidate token is predicted by last prompt token; remaining by cand_ids[:-1]
        logps = [float(F.log_softmax(last_logit, dim=-1)[cand_ids[0]].item())]
        if n_cand > 1:
            x_tail = torch.tensor([cand_ids[:-1]], dtype=torch.long, device=device)
            with autocast_context(device, amp_dtype):
                tail_logits = model(
                    x_tail,
                    use_live_memory=False,
                    past_kv=cur_kv,
                    isolate_documents=False,
                )["logits"][0].float()
            lp = F.log_softmax(tail_logits, dim=-1)
            tgt = torch.tensor(cand_ids[1:], dtype=torch.long, device=device)
            logps.extend(lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).tolist())
        return sum(logps) / len(logps)

    full = prompt_ids + cand_ids
    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full[1:]], dtype=torch.long, device=device)
    with autocast_context(device, amp_dtype):
        logits = model(
            x,
            use_live_memory=False,
            past_kv=past_kv,
            isolate_documents=False,
            position_offset=position_offset,
            logits_tail=n_cand,
        )["logits"][0].float()
    lp = F.log_softmax(logits, dim=-1)
    tgt = y[0, -n_cand:]
    return float(lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean().item())


@torch.no_grad()
def eval_niah(
    model: AdharaNeuralBrain,
    tok,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    lengths: list[int],
    depths: list[float] = [0.1, 0.5, 0.9],
    seed: int = 777,
) -> list[dict[str, Any]]:
    """True Needle-in-a-Haystack benchmark across multiple context lengths and depths."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for ctx_len in lengths:
        hits = 0
        exact_gen_hits = 0
        margins: list[float] = []
        latencies_ms: list[float] = []
        peak_mib = 0.0
        status = "ok"
        for d_idx, depth in enumerate(depths):
            subj = _EVAL_SUBJECTS[(ctx_len + d_idx) % len(_EVAL_SUBJECTS)]
            gold_code = f"ZQX-{rng.randint(1000, 9999)}"
            distractor_code = f"KMV-{rng.randint(1000, 9999)}"
            needle_txt = f"\n[MEMORY RECORD] The passcode for {subj} is {gold_code}.\n"
            query_txt = f"\nBased on the records above, what is the latest passcode for {subj}?"
            needle_ids = tok.encode(needle_txt, allow_special=False)
            query_ids = tok.encode(query_txt, allow_special=False)
            cand_gold = tok.encode(f"The latest passcode for {subj} is {gold_code}.", allow_special=False)
            cand_dist = tok.encode(f"The latest passcode for {subj} is {distractor_code}.", allow_special=False)

            budget = max(64, ctx_len - len(needle_ids) - len(query_ids) - len(cand_gold) - 8)
            pre_len = int(budget * depth)
            post_len = max(16, budget - pre_len)
            prompt_ids = (
                [BOS_ID, USER_ID]
                + _make_filler_tokens(tok, pre_len, rng)
                + needle_ids
                + _make_filler_tokens(tok, post_len, rng)
                + query_ids
                + [AI_ID]
            )
            try:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                lp_g = _score_candidate_logp(model, prompt_ids, cand_gold, device, amp_dtype)
                lp_d = _score_candidate_logp(model, prompt_ids, cand_dist, device, amp_dtype)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    peak_mib = max(peak_mib, torch.cuda.max_memory_allocated(device) / (1024 * 1024))
                latencies_ms.append((time.perf_counter() - t0) * 1000.0 / 2.0)
                margins.append(lp_g - lp_d)
                if lp_g > lp_d:
                    hits += 1

                # Greedy free-generation check on first depth per length (up to 16K to stay fast)
                if d_idx == 0 and ctx_len <= 16384:
                    gen = model.generate(
                        prompt_ids,
                        max_new_tokens=28,
                        temperature=0.0,
                        use_live_memory=False,
                    )
                    gen_txt = tok.decode(gen["new_token_ids"])
                    if gold_code in gen_txt:
                        exact_gen_hits += 1
            except RuntimeError as exc:
                status = f"ERR: {str(exc).splitlines()[0][:80]}"
                break

        rows.append(
            {
                "context_len": ctx_len,
                "depths_tested": len(margins),
                "ranking_acc": round(hits / max(1, len(margins)), 4) if margins else None,
                "mean_margin": round(sum(margins) / max(1, len(margins)), 4) if margins else None,
                "greedy_exact_first_depth": exact_gen_hits if ctx_len <= 16384 else None,
                "mean_prefill_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 1) if latencies_ms else None,
                "peak_vram_mib": round(peak_mib, 1),
                "status": status,
            }
        )
        gc.collect()
    return rows


@torch.no_grad()
def eval_no_context_deltanet_and_overwrite(
    model: AdharaNeuralBrain,
    tok,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    n_cases: int = 12,
    seed: int = 888,
) -> dict[str, Any]:
    """Evaluate strictly no-context DeltaNet recall AND repeated overwrite after hard-evicting attention KV."""
    rng = random.Random(seed)
    single_hits = 0
    single_margins: list[float] = []
    overwrite_hits = 0
    overwrite_margins: list[float] = []

    for i in range(n_cases):
        subj = _EVAL_SUBJECTS[i % len(_EVAL_SUBJECTS)]
        v_old = f"OLD-{rng.randint(1000, 9999)}"
        v_new = f"NEW-{rng.randint(1000, 9999)}"
        v_dist = f"DST-{rng.randint(1000, 9999)}"

        # --- Case A: single write -> hard-evict attention KV -> no-context query ---
        pref_a = (
            [BOS_ID, USER_ID]
            + tok.encode(f"[MEMORY RECORD] The passcode for {subj} is {v_old}.\n", allow_special=False)
            + _make_filler_tokens(tok, 128, rng)
        )
        with autocast_context(device, amp_dtype):
            p_out = model(
                torch.tensor([pref_a], dtype=torch.long, device=device),
                use_live_memory=False,
                isolate_documents=False,
            )
        mem_kv_a = [
            ("delta", kv[1], None, 0, None) if (isinstance(kv, tuple) and len(kv) >= 4 and kv[0] == "delta") else None
            for kv in p_out["present_kv"]
        ]
        q_ids = [USER_ID] + tok.encode(
            f"Based on the records above, what is the latest passcode for {subj}?", allow_special=False
        ) + [AI_ID]
        c_old = tok.encode(f"The latest passcode for {subj} is {v_old}.", allow_special=False)
        c_dist = tok.encode(f"The latest passcode for {subj} is {v_dist}.", allow_special=False)
        lp_g = _score_candidate_logp(model, q_ids, c_old, device, amp_dtype, past_kv=mem_kv_a, position_offset=0)
        lp_d = _score_candidate_logp(model, q_ids, c_dist, device, amp_dtype, past_kv=mem_kv_a, position_offset=0)
        single_margins.append(lp_g - lp_d)
        if lp_g > lp_d:
            single_hits += 1

        # --- Case B: write old -> distractor -> overwrite with new -> hard-evict KV -> must prefer NEW over OLD ---
        pref_b = (
            [BOS_ID, USER_ID]
            + tok.encode(f"[MEMORY RECORD] The passcode for {subj} is {v_old}.\n", allow_special=False)
            + _make_filler_tokens(tok, 96, rng)
            + tok.encode(
                f"\n[MEMORY UPDATE] Correction: the passcode for {subj} changed from {v_old} to {v_new}.\n",
                allow_special=False,
            )
            + _make_filler_tokens(tok, 96, rng)
        )
        with autocast_context(device, amp_dtype):
            p_out_b = model(
                torch.tensor([pref_b], dtype=torch.long, device=device),
                use_live_memory=False,
                isolate_documents=False,
            )
        mem_kv_b = [
            ("delta", kv[1], None, 0, None) if (isinstance(kv, tuple) and len(kv) >= 4 and kv[0] == "delta") else None
            for kv in p_out_b["present_kv"]
        ]
        c_new = tok.encode(f"The latest passcode for {subj} is {v_new}.", allow_special=False)
        lp_new = _score_candidate_logp(model, q_ids, c_new, device, amp_dtype, past_kv=mem_kv_b, position_offset=0)
        lp_old = _score_candidate_logp(model, q_ids, c_old, device, amp_dtype, past_kv=mem_kv_b, position_offset=0)
        overwrite_margins.append(lp_new - lp_old)
        if lp_new > lp_old:
            overwrite_hits += 1

    return {
        "n_cases": n_cases,
        "no_ctx_single_acc": round(single_hits / max(1, n_cases), 4),
        "no_ctx_single_margin": round(sum(single_margins) / max(1, n_cases), 4),
        "no_ctx_overwrite_acc": round(overwrite_hits / max(1, n_cases), 4),
        "no_ctx_overwrite_margin": round(sum(overwrite_margins) / max(1, n_cases), 4),
    }


@torch.no_grad()
def eval_embedding_isotropy(model: AdharaNeuralBrain, tok) -> dict[str, Any]:
    """Compare cosine separation of native SemanticHead vs raw decoder hidden mean-pooling."""
    pairs = [
        ("What drink do I like best?", "Which beverage is my favorite?"),
        ("How do I sort a list in Python?", "Python array ordering syntax"),
        ("我最喜欢喝什么饮料？", "平时哪种饮品最合我口味？"),
        ("如何备份数据库防止数据丢失？", "服务器持久化存储容灾方案"),
    ]
    out: dict[str, Any] = {}
    for space in ("hidden", "semantic"):
        if space == "semantic" and model.semantic_head is None:
            continue
        va = [model.encode_text_embedding(tok, a, space=space) for a, _ in pairs]
        vb = [model.encode_text_embedding(tok, b, space=space) for _, b in pairs]
        pos_sims = [float(torch.dot(va[i], vb[i]).item()) for i in range(len(pairs))]
        neg_sims = [
            float(torch.dot(va[i], vb[j]).item())
            for i in range(len(pairs))
            for j in range(len(pairs))
            if i != j
        ]
        out[space] = {
            "mean_pos_cos": round(sum(pos_sims) / len(pos_sims), 4),
            "mean_neg_cos": round(sum(neg_sims) / len(neg_sims), 4),
            "separation_margin": round(sum(pos_sims) / len(pos_sims) - sum(neg_sims) / len(neg_sims), 4),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Adhara2.5 long-context NIAH, no-context DeltaNet, and isotropy.")
    p.add_argument("--soul-dir", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--lengths", nargs="+", type=int, default=[2048, 4096, 8192, 16384, 32768, 65536])
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    device = resolve_device(args.device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None
    model, tok, meta = AdharaNeuralBrain.load_soul(args.soul_dir, device=device)
    model.eval()

    report = {
        "soul_dir": str(args.soul_dir),
        "arch_version": model.config.arch_version,
        "preset": model.config.preset,
        "train_steps": meta.get("train_steps"),
        "params": model.parameter_summary(),
        "niah": eval_niah(model, tok, device, amp_dtype, lengths=args.lengths),
        "no_context_deltanet": eval_no_context_deltanet_and_overwrite(model, tok, device, amp_dtype),
        "embedding_isotropy": eval_embedding_isotropy(model, tok),
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out_json:
        Path(args.out_json).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
