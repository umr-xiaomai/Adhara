"""Shared runners for independent seed jobs and portable checkpoint evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch

from adhara_core import AdharaSRG, BOS_ID, EOS_ID, ByteBPETokenizer, SRGConfig, SkillData, SkillOptions
from adhara_core.skill_eval import cold_request, sample
from adhara_core.skill_location import balanced
from scripts.reasoning_tasks import encode_prompt, generate, grouped_scores, score


def arguments(description, argv, core=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--carrier", choices=["sandbox", "303m"], default="sandbox")
    parser.add_argument("--language-file", type=Path, help="UTF-8 bilingual text, one independent record per line")
    parser.add_argument("--old-skills", type=Path, help="Verified JSONL with question, answer, verified and split")
    parser.add_argument("--skill-snapshot", type=Path, help="Last accepted old-skill checkpoint")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42,43,44])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true", help="Random miniature carrier, pipeline checks only")
    parser.add_argument("--questions", type=int, default=16)
    parser.add_argument("--train-questions", type=int, default=12)
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--train-draws", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=.8)
    parser.add_argument("--anchor-count", type=int, default=12)
    parser.add_argument("--anchor-length", type=int, default=96)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--warmup-steps", type=int, help="Default: 8 if L0/L1 format fails, 0 to disable")
    parser.add_argument("--margin", choices=["0", "0.25", "0.5", "only"], default="0.25")
    parser.add_argument("--delta", type=float, default=.05)
    if core:
        parser.add_argument("--stage", choices=["development", "final"], default="development")
    else:
        parser.add_argument("--mode", choices=["all", "reward", "transport"], default="all")
    args = parser.parse_args(argv)
    if args.smoke:
        if args.skill_snapshot or args.old_skills:
            parser.error("smoke uses an isolated miniature carrier")
        args.questions = args.train_questions = args.limit = args.steps = args.count = 1
        args.draws = args.train_draws = args.anchor_count = 2
        args.seeds = [args.seeds[0]]
    elif (not args.model_dir or not args.language_file or args.draws < 32 or args.anchor_count < 2):
        parser.error("supply --model-dir, --language-file, at least two anchors and 32 evaluation draws")
    if min(args.draws, args.train_draws, args.limit, args.steps, args.count, args.questions, args.anchor_count,
           args.train_questions, args.batch_size, args.anchor_length, args.temperature, args.lr) <= 0:
        parser.error("expected positive budgets")
    if bool(args.old_skills) != bool(args.skill_snapshot):
        parser.error("supply --old-skills with --skill-snapshot")
    if len(set(args.seeds)) != len(args.seeds) or (args.warmup_steps or 0) < 0:
        parser.error("duplicate seeds or invalid warmup")
    if getattr(args, "stage", "") == "final" and (args.delta != .05 or args.smoke):
        parser.error("alternate quantiles and smoke runs are development-only")
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if args.device == "cuda":
        args.device = "cuda:" + os.environ.get("LOCAL_RANK", "0")
        torch.cuda.set_device(torch.device(args.device))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.seeds = args.seeds[rank::world]
    return args


def digest(folder):
    result = {}
    for name in ("model.pt", "config.json", "tokenizer.json"):
        h = hashlib.sha256()
        with (Path(folder)/name).open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        result[name] = h.hexdigest()
    return result


def load(args, seed):
    torch.manual_seed(seed)
    if args.smoke:
        tok = ByteBPETokenizer(regex_version="v2")
        model = AdharaSRG(SRGConfig.from_preset(
            "tiny", vocab_size=tok.vocab_size, d_model=16, d_routing=8, d_kv_latent=8, n_steps=2,
            unit_rank=4, residual_ff_dim=16, top_k_units=4, page_size=8, init_pages=1,
            n_attn_ops=1, n_delta_ops=1, writable_slots=1, top_k_writable=0, max_seq_len=768))
        source = None
    else:
        source = digest(args.model_dir)
        model, tok = AdharaSRG.load_checkpoint(args.model_dir)
    cfg = model.config
    report = model.parameter_report()
    source_config = cfg.to_dict()
    if tok.vocab_size != cfg.vocab_size:
        raise ValueError("checkpoint and tokenizer vocabularies differ")
    if cfg.span_top_k or cfg.contextual_routing or cfg.aligned_routing:
        raise ValueError("expected base SRG")
    if not args.smoke and args.carrier == "303m":
        if (cfg.d_model, cfg.n_steps, cfg.n_attn_ops, cfg.n_delta_ops, report["num_pages"], cfg.vocab_size,
                cfg.d_routing, cfg.unit_rank, cfg.page_size) != (512,8,4,2,11,16384,64,32,512):
            raise ValueError("unexpected carrier configuration")
    if not args.smoke and args.carrier == "sandbox" and not 20e6 <= report["total_params"] <= 45e6:
        raise ValueError("expected a sandbox checkpoint of approximately 30M parameters")
    cfg.max_bifurcation_children = max(cfg.max_bifurcation_children, len(model.unit_pool.bifurcation_children)+args.count)
    cfg.max_bifurcation_depth = 1
    cfg.fast_dispatch = True
    # Reserve global capacity only for the original SSE control. This does not allocate pages.
    cfg.max_pages = max(cfg.max_pages, report["num_pages"]+(args.count+cfg.page_size-1)//cfg.page_size)
    model.unit_pool.max_pages = cfg.max_pages
    if cfg.balance_key_budget:
        # Fix the current number of dispatches even if SSE needs a new page.
        cfg.top_k_units = model.unit_pool.top_k
        cfg.balance_key_budget = False
    model.to(args.device).eval()
    warmup, probe = args.warmup_steps, None
    if warmup is None and not args.smoke:
        # Training-only format probe. Never select settings from a release or blind score.
        problems = [p for task in ("T1","T3") for level in (0,1)
                    for p in generate(task, level, "Training", 2, seed)]
        probe = cold(model, tok, problems, args, seed+900)
        probe["levels"] = grouped_scores(problems, probe.pop("outputs"), tok)
        warmup = 8 if any(not any(probe["levels"][f"{task}-{i}"]["valid_format"] for i in (0,1))
                          for task in ("T1","T3")) else 0
    if warmup:
        format_warmup(model, tok, args, warmup)
    meta = dict(source_sha256=source, source_config=source_config, config=cfg.to_dict(),
                parameters=report, seed=seed,
                smoke=args.smoke, warmup_steps=warmup or 0, format_probe=probe, device=args.device,
                options={k:v for k,v in vars(args).items() if not isinstance(v, Path) and k != "seeds"})
    return model, tok, meta


def references(args, model, report):
    """Keep the original language reference distinct even after a shared warmup."""
    original, historical = model, None
    if report["warmup_steps"] and not args.smoke:
        if digest(args.model_dir) != report["source_sha256"]:
            raise ValueError("base checkpoint changed during evaluation")
        original, _ = AdharaSRG.load_checkpoint(args.model_dir, device=args.device)
        original.eval()
    if args.skill_snapshot:
        hashes = digest(args.skill_snapshot)
        if hashes["tokenizer.json"] != report["source_sha256"]["tokenizer.json"]:
            raise ValueError("history and base must use the same tokenizer")
        report["skill_snapshot_sha256"] = hashes
        historical, _ = AdharaSRG.load_checkpoint(args.skill_snapshot, device=args.device)
        historical.eval()
    return original, historical


def format_warmup(model, tok, args, steps):
    # Only supervise separators and termination. No exercise inputs or numeric labels.
    rows = [(encode_prompt("Format three comma-separated integers.", tok), tok.encode(s)+[EOS_ID])
            for s in ("15,8,4","7,94,310","405,33,2")]
    output = model.tok_emb.weight if model.lm_head is None else model.lm_head.weight
    # Freeze all except two output rows. No numeric answer is a target.
    comma, = tok.encode(",")
    mask = torch.zeros(len(output), device=output.device, dtype=torch.bool)
    mask[[EOS_ID, comma]] = True
    opt = torch.optim.AdamW([output], lr=args.lr, weight_decay=0.)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        for q, a in rows:
            ids = torch.tensor([q+a[:-1]], device=output.device)
            with torch.no_grad():
                hidden = model(ids, return_hidden=True, update_stats=False)["hidden"]
                h = model.final_norm(hidden[0,-len(a):])
            target = torch.tensor(a, device=output.device)
            valid = mask[target]
            logits = torch.nn.functional.linear(h[valid], output)
            (torch.nn.functional.cross_entropy(logits, target[valid])/len(rows)).backward()
        output.grad[~mask] = 0
        torch.nn.utils.clip_grad_norm_([output], 1.)
        opt.step()
    opt.zero_grad(set_to_none=True)


def anchors(args, tok, excluded=()):
    parts = [[], [], [], []]
    old = {"Training": [], "Release Guard": []}
    if args.old_skills:
        for line in args.old_skills.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("verified") is not True:
                raise ValueError("expected verified old skills")
            old[row["split"]].append((encode_prompt(row["question"], tok),
                                      tok.encode(row["answer"], allow_special=False)+[EOS_ID]))
        if not all(old.values()):
            raise ValueError("history needs separate Training and Release Guard prompts")
    seen = set(map(tuple, excluded))
    for rows in old.values():
        for q, _ in rows:
            if tuple(q) in seen:
                raise ValueError("reserved prompt in old skills")
            seen.add(tuple(q))
    def add(seq, part):
        k = min(len(seq)-1, max(2, len(seq)//4))
        prefix = tuple(seq[:k])
        if prefix in seen:
            return False
        seen.add(prefix)
        parts[part].append((seq[:k], seq[k:]))
        return True

    if args.smoke:
        for i in range(args.anchor_count*4):
            add([BOS_ID, 30+i, 80+i, 90+i, EOS_ID], i%4)
    else:
        counts = [0, 0]
        quotas = [4*(args.anchor_count//2), 4*(args.anchor_count-args.anchor_count//2)]
        with args.language_file.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                seq = tok.encode(line.strip(), allow_special=False)[:args.anchor_length]
                text = tok.decode(seq)
                lang = int(any(0x4e00 <= ord(ch) <= 0x9fff for ch in text))
                if not lang and not any(ch.isascii() and ch.isalpha() for ch in text):
                    continue
                if len(seq) < 2 or counts[lang] == quotas[lang]:
                    continue
                # Do not train a fictitious EOS at a clipped line boundary.
                seq = [BOS_ID, *seq] + ([EOS_ID] if len(seq) < args.anchor_length else [])
                if add(seq, counts[lang]%4):
                    counts[lang] += 1
                if counts == quotas:
                    break
        if counts != quotas:
            raise ValueError(f"insufficient independent English/Chinese prefixes: {counts} of {quotas}")
    return dict(language=parts[0], calibration=parts[1], check=parts[2], guard_language=parts[3],
                old_skills=old["Training"], guard_skills=old["Release Guard"])


def config(args, seed, tok):
    return SkillOptions(count=args.count, delta=args.delta, seed=seed, batch_size=args.batch_size,
                        format_token_ids=tuple(sorted(set(tok.encode(",")+tok.encode(" ")+tok.encode("\n")))),
                        margin_weight="only" if args.margin == "only" else float(args.margin))


def collect(model, tok, problems, args):
    predictions = []
    for p in problems:
        if p.split != "Training":
            raise ValueError("non-training prompt in collection")
        for prompt in p.prompts:
            rows = []
            for j in range(0, args.train_draws, args.batch_size):
                rows.extend(sample(model, encode_prompt(prompt, tok), min(args.batch_size, args.train_draws-j),
                                   args.limit, args.temperature, args.device))
            predictions.append(rows)
    metrics, positive, negative = score(problems, predictions, tok, collect=True)
    metrics["levels"] = grouped_scores(problems, predictions, tok)
    return metrics, positive, negative


def trajectory_data(model, tok, train, locate, args, other):
    fit, positive, _ = collect(model, tok, train, args)
    stats, direction, negative = collect(model, tok, locate, args)
    data = SkillData(positive, direction, negative, **other)
    data.validate()
    return data, dict(fit=fit, location=stats, kept=len(balanced(positive)),
                      sha256=hashlib.sha256(json.dumps([positive, direction, negative]).encode()).hexdigest())


def cold(model, tok, problems, args, seed, *, audit=False):
    prompts = [encode_prompt(q, tok) for p in problems for q in p.prompts]
    with tempfile.TemporaryDirectory() as folder:
        model.save_checkpoint(folder, tok)
        hashes = digest(folder)
        result = cold_request(folder, prompts=prompts, limit=args.limit, draws=args.draws, seed=seed,
                              device=args.device, batch=args.batch_size, temperature=args.temperature,
                              audit=prompts[0] if audit else None)
        result["sha256"] = hashes
        return result


def write_result(args, key, seed, result):
    path = args.out_dir/f"{key}_{seed}.json"
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    temp.replace(path)
    print(path, flush=True)
    return result
