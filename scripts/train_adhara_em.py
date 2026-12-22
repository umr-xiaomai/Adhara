"""CLI entrypoint for training and auditing Adhara-EM (e.g. Adhara-EM-35B-A3B on a single L40S 48GB)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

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


def _candidate_expert_paths(model: torch.nn.Module, limit: int = 8) -> list[str]:
    paths: list[str] = []
    for name, mod in model.named_modules():
        low = name.lower()
        if "experts." in low and len(list(mod.children())) >= 2:
            if name.split(".")[-1].isdigit():
                paths.append(name)
    return paths[-limit:]


def _text_nll(graft: AdharaEMGraft, tokenizer: Any, prompt: str, answer: str, device: torch.device) -> torch.Tensor:
    p_ids = tokenizer.encode(prompt, add_special_tokens=True)
    a_ids = tokenizer.encode(answer, add_special_tokens=False)
    if not a_ids:
        raise ValueError("empty answer tokens")
    full = torch.tensor([p_ids + a_ids], device=device, dtype=torch.long)
    logits = graft(full).float()
    start = max(0, len(p_ids) - 1)
    pred = logits[:, start : start + len(a_ids), :]
    tgt = torch.tensor([a_ids], device=device, dtype=torch.long)
    return F.cross_entropy(pred.reshape(-1, pred.shape[-1]), tgt.reshape(-1))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit and train Adhara-EM adapters on a frozen MoE backbone")
    parser.add_argument("--preset", choices=("35b_a3b", "35b_a3b_q36", "tiny_test"), default="35b_a3b")
    parser.add_argument("--base-model", type=str, default="", help="Override HuggingFace model ID or local path")
    parser.add_argument("--mode", choices=("audit", "write-head", "skill-evolve", "eval"), required=True)
    parser.add_argument("--brain-in", type=Path, default=None)
    parser.add_argument("--brain-out", type=Path, default=None)
    parser.add_argument("--episodes", type=Path, default=None, help="JSONL with teach/query/answer/should_write")
    parser.add_argument("--skills", type=Path, default=None, help="JSONL with prompt/answer")
    parser.add_argument("--anchors", type=Path, default=None, help="JSONL with prompt/answer retention anchors")
    parser.add_argument("--expert-paths", type=str, nargs="*", default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    overrides: dict[str, Any] = {"load_in_4bit": not args.no_4bit}
    if args.base_model:
        overrides["base_model_id"] = args.base_model
    cfg = EMConfig.from_preset(args.preset, **overrides)
    device = torch.device(args.device)

    base_model, tokenizer = load_hf_base(cfg, device_map="auto" if device.type == "cuda" else "cpu")
    graft = AdharaEMGraft(base_model, cfg)
    graft.memory.to(device)
    graft.write_head.to(device)
    if args.brain_in is not None:
        graft.load_brain_pack(args.brain_in)

    report: dict[str, Any] = {
        "em_name": cfg.em_name,
        "base_model_id": cfg.base_model_id,
        "mode": args.mode,
        "num_layers": len(find_decoder_layers(base_model)),
        "tap_layers": list(cfg.tap_layers),
        "brain_params": graft.brain_param_count(),
    }

    if args.mode == "audit":
        sample = torch.tensor([tokenizer.encode("Hello Adhara", add_special_tokens=True)], device=device)
        diff = graft.verify_zero_step_identity(sample)
        report["zero_step_max_abs_diff"] = diff
        if device.type == "cuda":
            report["allocated_vram_gb"] = round(torch.cuda.memory_allocated(device) / (1024**3), 2)
    elif args.mode == "write-head":
        episodes = _read_jsonl(args.episodes)
        if not episodes:
            raise ValueError("--episodes JSONL is required for --mode write-head")
        params = list(graft.memory.parameters()) + list(graft.write_head.parameters())
        opt = torch.optim.AdamW(params, lr=args.lr)
        losses: list[float] = []
        graft.memory.train()
        graft.write_head.train()
        for step in range(args.steps):
            row = episodes[step % len(episodes)]
            opt.zero_grad(set_to_none=True)
            should_write = bool(row.get("should_write", True))
            teach_ids = torch.tensor([tokenizer.encode(row["teach"], add_special_tokens=True)], device=device)
            obs = graft.observe_user_turn(teach_ids, allow_write=True, commit=should_write)
            loss = _text_nll(graft, tokenizer, row["query"], row["answer"], device) if should_write else torch.tensor(
                (obs["max_beta"]) ** 2, device=device, requires_grad=True
            )
            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            losses.append(float(loss.detach().item()))
            if should_write:
                graft.memory.clear_writable_slots()
        report["initial_loss"] = losses[0]
        report["final_loss"] = losses[-1]
    elif args.mode == "skill-evolve":
        skills = _read_jsonl(args.skills)
        anchors = _read_jsonl(args.anchors)
        if not skills or not anchors:
            raise ValueError("--skills and --anchors JSONL files are required for --mode skill-evolve")
        candidates = args.expert_paths or _candidate_expert_paths(base_model)
        if not candidates:
            raise ValueError("no candidate MoE experts found; pass --expert-paths explicitly")
        captured: dict[str, list[torch.Tensor]] = {p: [] for p in candidates}
        handles = []
        for path in candidates:
            mod = dict(base_model.named_modules())[path]
            handles.append(
                mod.register_forward_hook(
                    lambda _m, inp, _o, _p=path: captured[_p].append(inp[0].detach().reshape(-1, cfg.hidden_size))
                )
            )
        try:
            with torch.no_grad():
                for row in anchors:
                    ids = torch.tensor([tokenizer.encode(row["prompt"], add_special_tokens=True)], device=device)
                    graft(ids)
        finally:
            for h in handles:
                h.remove()
        scores: list[tuple[float, str]] = []
        for path in candidates:
            if not captured[path]:
                continue
            anchor_h = torch.cat(captured[path], dim=0)
            direction = anchor_h.mean(dim=0)
            thr = calibrate_joint_threshold(anchor_h, direction, delta=cfg.bifurcation_delta)
            graft.attach_bifurcation(path, direction, thr)
            scores.append((compute_conflict_score(direction, -direction), path))
        scores.sort(reverse=True)
        trainable = [p for ad in graft.bifurcations.values() for br in ad.branches for p in br.parameters()]
        opt = torch.optim.AdamW(trainable, lr=args.lr)
        losses = []
        for step in range(args.steps):
            row = skills[step % len(skills)]
            opt.zero_grad(set_to_none=True)
            loss = _text_nll(graft, tokenizer, row["prompt"], row["answer"], device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            losses.append(float(loss.detach().item()))
        report["attached_experts"] = [p for _, p in scores]
        report["initial_skill_loss"] = losses[0]
        report["final_skill_loss"] = losses[-1]
    elif args.mode == "eval":
        rows = _read_jsonl(args.skills or args.anchors)
        vals = [float(_text_nll(graft, tokenizer, r["prompt"], r["answer"], device).item()) for r in rows]
        report["mean_nll"] = sum(vals) / max(1, len(vals))

    if args.brain_out is not None:
        graft.save_brain_pack(args.brain_out)
        report["brain_out"] = str(args.brain_out)
    graft.remove_hooks()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
