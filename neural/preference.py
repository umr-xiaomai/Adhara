"""Reference-free logic & honesty preference alignment (SimPO/ORPO) for Adhara v4.3.

Zero external LLM dependencies and zero frozen second reference model in VRAM.
Directly sharpens:
  1. Honest abstention / active learning ("I haven't learned that yet—teach me") vs hallucination
  2. Premise-error & logical-fallacy catching inside <MEM> vs blind agreement
  3. Multi-turn constraint & contradiction recall vs forgetting earlier turns
  4. Natural human conversational rhythm vs robotic AI disclaimers
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from neural.config import AI_ID, EOS_ID, MEM_ID, default_latent_state
from neural.device_utils import (
    autocast_context,
    clear_spurious_npu_overflow,
    configure_accelerator,
    is_accelerator,
    make_adamw_optimizer,
    make_grad_scaler,
    resolve_autocast_dtype,
    resolve_device,
    seed_accelerator,
)
from neural.model import AdharaNeuralBrain
from neural.tokenizer import ByteBPETokenizer


def load_preference_pairs(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Load JSONL preference pairs with fields: prompt, chosen, rejected, optional recent_turns/chosen_thought."""
    pairs: list[dict[str, Any]] = []
    for raw in paths:
        p = Path(raw)
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                prompt = str(obj.get("prompt") or "").strip()
                chosen = str(obj.get("chosen") or "").strip()
                rejected = str(obj.get("rejected") or "").strip()
                if not prompt or not chosen or not rejected:
                    continue
                recent_raw = obj.get("recent_turns") or []
                recent_turns: list[tuple[str, str]] = []
                if isinstance(recent_raw, list):
                    for item in recent_raw:
                        if isinstance(item, (list, tuple)) and len(item) >= 2:
                            u_s = str(item[0] or "").strip()
                            a_s = str(item[1] or "").strip()
                            if u_s and a_s:
                                recent_turns.append((u_s, a_s))
                pairs.append(
                    {
                        "prompt": prompt,
                        "recent_turns": recent_turns,
                        "chosen": chosen,
                        "chosen_thought": str(obj.get("chosen_thought") or "").strip(),
                        "rejected": rejected,
                    }
                )
    return pairs


def _encode_pair(
    tokenizer: ByteBPETokenizer,
    pair: dict[str, Any],
    *,
    max_seq_len: int,
) -> tuple[list[int], list[int], int]:
    prefix = tokenizer.encode_conversation_prompt(
        pair["prompt"],
        recent_turns=pair.get("recent_turns") or None,
        autonomous=True,
        max_history_tokens=max(128, max_seq_len // 2),
    )

    chosen_tail: list[int] = []
    thought = pair.get("chosen_thought") or ""
    if thought:
        chosen_tail.append(MEM_ID)
        chosen_tail.extend(tokenizer.encode(thought, allow_special=False))
    chosen_tail.append(AI_ID)
    chosen_tail.extend(tokenizer.encode(pair["chosen"], allow_special=False))
    chosen_tail.append(EOS_ID)

    rejected_tail: list[int] = [AI_ID]
    rejected_tail.extend(tokenizer.encode(pair["rejected"], allow_special=False))
    rejected_tail.append(EOS_ID)

    # Fit cleanly inside max_seq_len while preserving response tokens
    max_tail = max(len(chosen_tail), len(rejected_tail))
    if len(prefix) + max_tail > max_seq_len:
        keep_prefix = max(16, max_seq_len - max_tail)
        prefix = prefix[-keep_prefix:]
    chosen_ids = (prefix + chosen_tail)[:max_seq_len]
    rejected_ids = (prefix + rejected_tail)[:max_seq_len]
    return chosen_ids, rejected_ids, len(prefix)


def _avg_response_logp(
    model: AdharaNeuralBrain,
    token_ids: Sequence[int],
    prefix_len: int,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    affect: torch.Tensor,
) -> torch.Tensor:
    """Compute length-normalized average log-probability over response tokens only."""
    ids = torch.tensor([list(token_ids)], dtype=torch.long, device=device)
    x = ids[:, :-1]
    y = ids[:, 1:]
    with autocast_context(device, amp_dtype):
        out = model(x, affect=affect, targets=None, use_live_memory=False)
        logits = out["logits"].float()

    log_probs = F.log_softmax(logits, dim=-1)
    tok_logp = log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1).squeeze(0)
    # y[t] corresponds to original token_ids[t + 1]; response starts at index prefix_len
    start_idx = max(0, min(int(prefix_len) - 1, tok_logp.numel() - 1))
    resp_logp = tok_logp[start_idx:]
    return resp_logp.mean()


def align_preferences(
    *,
    pair_paths: Sequence[str | Path],
    soul_dir: str | Path,
    epochs: int = 4,
    lr: float = 1.5e-5,
    min_lr: float = 2e-6,
    beta: float = 2.0,
    gamma: float = 0.5,
    pref_weight: float = 1.0,
    sft_weight: float = 0.6,
    grad_accum: int = 4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    device: str = "auto",
    dtype: str = "auto",
    grad_checkpoint: bool = False,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run reference-free SimPO/ORPO preference alignment on an existing v4 soul."""
    random.seed(seed)
    torch.manual_seed(seed)
    dev = resolve_device(device)
    configure_accelerator(dev)
    seed_accelerator(seed, dev)
    amp_dtype = resolve_autocast_dtype(dtype, dev)
    soul_root = Path(soul_dir)

    pairs = load_preference_pairs(pair_paths)
    if not pairs:
        raise ValueError(f"no valid preference pairs loaded from {pair_paths}")

    model, tokenizer, meta = AdharaNeuralBrain.load_soul(soul_root, device=dev)
    if grad_checkpoint:
        model.gradient_checkpointing = True

    encoded = [
        _encode_pair(tokenizer, p, max_seq_len=model.config.max_seq_len)
        for p in pairs
    ]
    encoded = [e for e in encoded if len(e[0]) > e[2] + 1 and len(e[1]) > e[2] + 1]
    if not encoded:
        raise ValueError("no encodable preference pairs after sequence-length filtering")

    decay_params = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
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

    affect = torch.tensor([default_latent_state(model.config.affect_dim)], dtype=torch.float32, device=dev)
    total_items = len(encoded) * max(1, int(epochs))
    total_opt_steps = max(1, math.ceil(total_items / max(1, int(grad_accum))))
    opt_step = 0

    def _eval_margin() -> tuple[float, float]:
        model.eval()
        margins: list[float] = []
        wins = 0
        with torch.no_grad():
            for c_ids, r_ids, p_len in encoded:
                c_lp = float(_avg_response_logp(model, c_ids, p_len, device=dev, amp_dtype=amp_dtype, affect=affect).item())
                r_lp = float(_avg_response_logp(model, r_ids, p_len, device=dev, amp_dtype=amp_dtype, affect=affect).item())
                m = c_lp - r_lp
                margins.append(m)
                if m > 0.0:
                    wins += 1
        model.train()
        return sum(margins) / max(1, len(margins)), wins / max(1, len(margins))

    t0 = time.perf_counter()
    margin_before, win_rate_before = _eval_margin()
    if verbose:
        print(
            f"[Adhara2 Pref] pairs={len(encoded)} epochs={epochs} device={dev} "
            f"margin_before={margin_before:+.4f} win_rate_before={win_rate_before:.1%}",
            flush=True,
        )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_count = 0
    last_loss = 0.0

    margin_after, win_rate_after = margin_before, win_rate_before
    n_epochs = max(1, int(epochs))
    for ep in range(1, n_epochs + 1):
        t_ep = time.perf_counter()
        order = list(range(len(encoded)))
        random.shuffle(order)
        ep_loss = 0.0
        for step_i, idx in enumerate(order, start=1):
            c_ids, r_ids, p_len = encoded[idx]
            c_lp = _avg_response_logp(model, c_ids, p_len, device=dev, amp_dtype=amp_dtype, affect=affect)
            r_lp = _avg_response_logp(model, r_ids, p_len, device=dev, amp_dtype=amp_dtype, affect=affect)
            margin = float(beta) * (c_lp - r_lp) - float(gamma)
            pref_loss = -F.logsigmoid(margin)
            sft_loss = -c_lp
            loss = (float(sft_weight) * sft_loss + float(pref_weight) * pref_loss) / float(max(1, int(grad_accum)))
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            ep_loss += float(loss.detach().item()) * float(max(1, int(grad_accum)))
            accum_count += 1

            if accum_count >= max(1, int(grad_accum)):
                progress = opt_step / max(1, total_opt_steps)
                cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))
                for group in optimizer.param_groups:
                    group["lr"] = cur_lr
                if use_scaler:
                    clear_spurious_npu_overflow(dev, model.parameters())
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                for _blk in model.blocks:
                    if _blk.memory is not None:
                        _blk.memory.clamp_prior_norms()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                opt_step += 1

            if verbose and step_i % 150 == 0 and step_i < len(order):
                print(
                    f"  pref epoch {ep}/{n_epochs} [{step_i}/{len(order)}] | avg_loss={ep_loss / step_i:.4f} | elapsed={time.perf_counter() - t_ep:.1f}s",
                    flush=True,
                )

        if accum_count > 0:
            if use_scaler:
                clear_spurious_npu_overflow(dev, model.parameters())
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            for _blk in model.blocks:
                if _blk.memory is not None:
                    _blk.memory.clamp_prior_norms()
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
            opt_step += 1

        last_loss = ep_loss / max(1, len(encoded))
        if ep == n_epochs or ep == max(1, n_epochs // 2):
            m_ep, w_ep = _eval_margin()
            margin_after, win_rate_after = m_ep, w_ep
            if verbose:
                print(
                    f"  pref epoch {ep}/{n_epochs} | loss={last_loss:.4f} | margin={m_ep:+.4f} | win_rate={w_ep:.1%} | dt={time.perf_counter() - t_ep:.1f}s",
                    flush=True,
                )
        elif verbose:
            print(
                f"  pref epoch {ep}/{n_epochs} | loss={last_loss:.4f} | dt={time.perf_counter() - t_ep:.1f}s",
                flush=True,
            )

    model.sync_live_memory_from_init()
    meta.update(
        {
            "preference_aligned": True,
            "preference_pairs": len(encoded),
            "preference_epochs": int(epochs),
            "preference_margin_before": round(margin_before, 4),
            "preference_margin_after": round(margin_after, 4),
            "preference_win_rate_after": round(win_rate_after, 4),
        }
    )
    saved_path = model.save_soul(soul_root, tokenizer=tokenizer, extra_meta=meta)
    return {
        "soul_path": str(saved_path),
        "pairs": len(encoded),
        "epochs": int(epochs),
        "last_loss": round(last_loss, 4),
        "margin_before": round(margin_before, 4),
        "margin_after": round(margin_after, 4),
        "win_rate_before": round(win_rate_before, 4),
        "win_rate_after": round(win_rate_after, 4),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Reference-free logic & honesty preference alignment for Adhara v4.3.")
    p.add_argument("--pairs", nargs="+", required=True, help="JSONL preference pair file(s).")
    p.add_argument("--soul-dir", required=True, help="Existing v4 soul directory to align.")
    p.add_argument("--epochs", type=int, default=4, help="Alignment epochs.")
    p.add_argument("--lr", type=float, default=1.5e-5, help="Peak learning rate.")
    p.add_argument("--min-lr", type=float, default=2e-6, help="Minimum cosine learning rate.")
    p.add_argument("--beta", type=float, default=2.0, help="Margin scaling beta.")
    p.add_argument("--gamma", type=float, default=0.5, help="Target preference margin gamma.")
    p.add_argument("--pref-weight", type=float, default=1.0, help="Weight on preference margin loss.")
    p.add_argument("--sft-weight", type=float, default=0.6, help="Weight on chosen SFT anchor loss.")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation pairs.")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "npu", "cpu"], help="Execution device.")
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="Mixed precision dtype.")
    p.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    report = align_preferences(
        pair_paths=args.pairs,
        soul_dir=args.soul_dir,
        epochs=args.epochs,
        lr=args.lr,
        min_lr=args.min_lr,
        beta=args.beta,
        gamma=args.gamma,
        pref_weight=args.pref_weight,
        sft_weight=args.sft_weight,
        grad_accum=args.grad_accum,
        device=args.device,
        dtype=args.dtype,
        grad_checkpoint=args.grad_checkpoint,
        seed=args.seed,
        verbose=True,
    )
    print("[Adhara2 Pref] alignment complete:", report)


if __name__ == "__main__":
    main()
