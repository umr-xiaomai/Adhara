"""Pretrain an Adhara-SRG model and train its online writer on separate episodes."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import time
import json
import sys
from itertools import islice
from pathlib import Path

import torch

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from adhara_core.audit import anatomy_report
from adhara_core.config import BOS_ID, EOS_ID, SRGConfig
from adhara_core.corpus import iter_corpus_samples
from adhara_core.model import AdharaSRG
from adhara_core.streaming import TokenShards
from adhara_core.device_utils import configure_accelerator, distributed_backend, resolve_device
from adhara_core.tokenizer import ByteBPETokenizer
from adhara_core.trainer import (
    ExpansionTrainConfig,
    EpisodicMetaSample,
    SFTTrainConfig,
    pack_token_stream,
    token_boundaries,
    train_episodic_correction_meta,
    train_sft,
    train_with_expansion,
)


def _parse_int_tuple(raw: str) -> tuple[int, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return tuple(int(x) for x in items)


def _episodes(args: argparse.Namespace, tok: ByteBPETokenizer, length: int) -> list[EpisodicMetaSample]:
    """Prefer explicit episodes. Otherwise form bounded reconstruction examples."""
    def records():
        if args.meta_file:
            with args.meta_file.open(encoding="utf-8") as source:
                for line in source:
                    if line.strip():
                        yield json.loads(line)
            return
        for sample in iter_corpus_samples(args.corpus, max_samples=args.max_samples or None):
            for turn in sample.turns:
                q, a = turn[0], turn[-1]
                yield dict(teach=q + "\n" + a, query=q, answer=a)
            text = sample.text.strip()
            if len(text) > 1:
                text = text[:length]
                mid = len(text) // 2
                yield dict(teach=text, query=text[:mid], answer=text[mid:])

    def encode(text):
        return tok.encode(text, allow_special=False)

    episodes = []
    for row in islice(records(), args.meta_steps * args.batch_size):
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("teach", "query", "answer")):
            raise ValueError("meta episodes require nonempty teach, query and answer strings")
        if not isinstance(row.get("category", ""), str):
            raise ValueError("category must be a string")
        if not isinstance(row.get("should_write", True), bool):
            raise ValueError("should_write must be boolean")
        teach = [BOS_ID, *encode(row["teach"])[-(length - 1):]]
        query = tok.encode_chat_turn(row["query"], ai_text=None)
        if len(query) > length // 2:
            query = query[:2] + query[-(length // 2 - 2):]
        answer = encode(row["answer"])[:length - len(query)] + [EOS_ID]
        distractor = encode(row["distractor"]) if row.get("distractor") else None
        episodes.append(EpisodicMetaSample(teach, query, answer, distractor, row.get("should_write", True),
                                           row.get("category", ""),
                                           encode(" " + row["answer"])[0] if args.align_writer else None))
    return episodes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Adhara-SRG from scratch with SSE page expansion")
    parser.add_argument("--preset", type=str, default="verify_0.1b", help="tiny | small | verify_0.1b | scale_10b")
    parser.add_argument("--shards", type=Path, nargs="+", help="Ordered packed int32 files")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--deterministic", action="store_true", help="Require deterministic PyTorch kernels")
    parser.add_argument("--training-state", type=Path)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--attention-window", type=int, default=0)
    parser.add_argument("--summary-block", type=int, default=0)
    parser.add_argument("--fast-dispatch", action="store_true")
    parser.add_argument("--balance-key-budget", action="store_true",
                        help="Reduce nominal unit seats to account for each added page of keys")
    parser.add_argument("--sequential-residual", action="store_true")
    parser.add_argument("--attention-decay", action="store_true")
    parser.add_argument("--residual-shift", action="store_true")
    parser.add_argument("--span-content-dim", type=int, default=128)
    parser.add_argument("--routing-steps", type=int)
    parser.add_argument("--top-k-units", type=int)
    parser.add_argument("--unit-rank", type=int)
    parser.add_argument("--span-search-bands", type=int)
    parser.add_argument("--checkpoint-segment", type=int)
    parser.add_argument("--diverse", action="store_true", help="Increase penalties for repeating a unit")
    parser.add_argument("--corpus", type=str, nargs="+", help="Corpus files or directories")
    parser.add_argument("--stage", choices=("all", "pretrain", "sft", "meta"), default="all")
    parser.add_argument("--model-dir", type=Path, help="Pretrained input checkpoint for --stage sft or meta")
    parser.add_argument("--meta-file", type=Path, help="JSONL training episodes with teach/query/answer")
    parser.add_argument("--meta-steps", type=int, default=8)
    parser.add_argument("--meta-lr", type=float, default=1e-4)
    parser.add_argument("--lr-schedule", choices=("cosine", "wsd"), default="cosine")
    parser.add_argument("--decay-steps", type=int, default=0)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--parallelism", choices=("ddp", "fsdp_zero2", "fsdp_zero3"), default="ddp")
    parser.add_argument("--resume-weights-only", action="store_true")
    parser.add_argument("--halt-loss-weight", type=float, default=0.0)
    parser.add_argument("--think-loss-weight", type=float, default=1.0)
    parser.add_argument("--no-supervise-thinking", action="store_true")
    parser.add_argument("--fallback-unmarked-prose", action="store_true")
    parser.add_argument("--contextual-routing", action="store_true")
    parser.add_argument("--span-top-k", type=int, default=0, help="Positive selects paged span transitions")
    parser.add_argument("--span-interaction", type=float, default=0.0)
    parser.add_argument("--gated-context", action="store_true")
    parser.add_argument("--competitive-read", action="store_true")
    parser.add_argument("--gate-weight", type=float, default=0.0)
    parser.add_argument("--writer-only", action="store_true")
    parser.add_argument("--vary-context", action="store_true", help="Vary writer token contexts during alignment")
    parser.add_argument("--align-writer", action="store_true", help="Train token-boundary alignment for paged writes")
    parser.add_argument("--write-context-gate", action="store_true")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for portable checkpoint")
    parser.add_argument("--meta-seq-len", type=int, default=128, help="Maximum episode sequence length")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--expansion-steps", type=str, default="", help="Comma-separated steps to attempt SSE growth")
    parser.add_argument("--freeze-after", type=int, default=0, help="INT8-freeze oldest page once num_pages >= N")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--randomized-steps", action="store_true", help="Sample routing depth dynamically during training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args(argv)

    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    if args.vary_context:
        args.align_writer = True
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and args.stage == "meta":
        parser.error("run the separate meta stage in a single process")
    if args.shards and args.stage == "sft" and (args.tokenizer or args.corpus):
        parser.error("--stage sft inherits tokenizer from --model-dir and cannot mix --shards with --corpus")
    if args.shards and args.stage != "sft" and (not args.tokenizer or args.corpus or args.stage == "meta"):
        parser.error("use --shards with --tokenizer for pretraining")
    if args.shards and args.stage == "all" and not args.meta_file:
        parser.error("use --stage pretrain or supply explicit --meta-file with packed shards")
    if args.stage in ("meta", "sft") and (args.resume or args.training_state or args.save_every):
        parser.error("training state is for pretraining only")
    if args.stop_after is not None and (not args.training_state or args.stage != "pretrain"):
        parser.error("use --training-state and --stage pretrain for a planned interruption")
    if args.stage in ("meta", "sft"):
        if args.span_top_k or args.contextual_routing or args.span_interaction or args.gated_context or args.write_context_gate or args.competitive_read:
            parser.error("meta and sft training inherit routing and writer architecture from --model-dir")
    if args.stage == "meta":
        if not args.model_dir or not (args.corpus or args.meta_file):
            parser.error("--stage meta requires --model-dir and either --meta-file or --corpus")
    elif args.stage == "sft":
        if not args.model_dir or not (args.corpus or args.shards):
            parser.error("--stage sft requires --model-dir and either --corpus or --shards")
    elif not (args.corpus or args.shards) or args.model_dir:
        parser.error("pretraining requires --corpus and starts without --model-dir")
    if args.stage in ("all", "meta") and args.meta_steps < 1:
        parser.error("use --stage pretrain to skip meta-training")
    if min(args.batch_size, args.grad_accum, args.seq_len, args.steps) < 1 or args.max_samples < 0 or args.meta_seq_len < 8:
        parser.error("invalid training dimensions")
    if world > 1:
        device = resolve_device(args.device, int(os.environ["LOCAL_RANK"]))
        if device.type in ("cuda", "npu"):
            if device.index != int(os.environ["LOCAL_RANK"]):
                parser.error(f"use --device {device.type} so each process uses its own accelerator")
            configure_accelerator(device)
        args.device = str(device)
        torch.distributed.init_process_group(distributed_backend(device))
    torch.manual_seed(args.seed)
    summary = {"stage": args.stage, "seed": args.seed,
               "deterministic": torch.are_deterministic_algorithms_enabled()}
    if args.stage == "meta":
        model, tokenizer = AdharaSRG.load_checkpoint(args.model_dir)
        cfg = model.config
    elif args.stage == "sft":
        model, tokenizer = AdharaSRG.load_checkpoint(args.model_dir)
        cfg = model.config
        max_s = args.max_samples or None
        stream = (TokenShards(args.shards) if args.shards else
                  pack_token_stream(None, tokenizer, corpus_paths=args.corpus, max_samples=max_s))
        sft_cfg = SFTTrainConfig(
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            grad_accum=args.grad_accum,
            lr=args.lr,
            min_lr=args.lr * 0.1 if args.min_lr is None else args.min_lr,
            warmup_steps=20 if args.warmup_steps is None else args.warmup_steps,
            device=args.device,
            dtype=args.dtype,
            gradient_checkpointing=args.grad_ckpt,
            randomized_steps=args.randomized_steps,
            seed=args.seed,
            lr_schedule=args.lr_schedule,
            decay_steps=args.decay_steps,
            parallelism=args.parallelism,
            supervise_thinking=not args.no_supervise_thinking,
            think_loss_weight=args.think_loss_weight,
            fallback_unmarked_prose=args.fallback_unmarked_prose,
            halt_loss_weight=args.halt_loss_weight,
        )
        device = resolve_device(args.device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        if world > 1:
            torch.distributed.barrier()
        start = time.monotonic()
        report = train_sft(model, stream, sft_cfg)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            summary["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(device)
        if world > 1:
            if device.type == "cuda":
                peak = torch.tensor(summary["peak_cuda_bytes"], dtype=torch.long, device=device)
                torch.distributed.all_reduce(peak, op=torch.distributed.ReduceOp.MAX)
                summary["peak_cuda_bytes"] = int(peak)
            torch.distributed.barrier()
            rank = torch.distributed.get_rank()
            torch.distributed.destroy_process_group()
            if rank:
                return 0
        elapsed = time.monotonic() - start
        summary.update(
            seconds=elapsed,
            world_size=world,
            losses=report.loss_history,
            steps_run=report.steps_run,
            final_loss=report.final_loss,
            supervised_tokens=report.supervised_tokens,
            total_tokens=report.total_tokens,
            supervised_token_ratio=report.supervised_token_ratio,
            final_halt_loss=report.final_halt_loss,
        )
        del stream
    else:
        if args.span_top_k:
            args.contextual_routing = True
        if args.span_interaction and not args.contextual_routing:
            parser.error("--span-interaction requires --contextual-routing")
        options = dict(tie_embeddings=True, write_gate_threshold=0.65) if args.span_top_k else {}
        if args.diverse:
            options.update(revisit_decay=1., revisit_damping=1024.)
        for name, value in (("n_steps", args.routing_steps), ("top_k_units", args.top_k_units),
                            ("unit_rank", args.unit_rank), ("span_search_bands", args.span_search_bands),
                            ("checkpoint_steps_per_segment", args.checkpoint_segment)):
            if value is not None:
                if value < 1:
                    parser.error(f"{name} must be positive")
                options[name] = value
        cfg = SRGConfig.from_preset(
            args.preset, contextual_routing=args.contextual_routing, span_top_k=args.span_top_k,
            span_interaction=args.span_interaction, write_context_gate=args.write_context_gate,
            gated_context=args.gated_context or bool(args.span_top_k), competitive_read=args.competitive_read,
            attention_window=args.attention_window,
            summary_block=args.summary_block, fast_dispatch=args.fast_dispatch,
            balance_key_budget=args.balance_key_budget,
            sequential_residual=args.sequential_residual, attention_decay=args.attention_decay,
            residual_shift=args.residual_shift, span_content_dim=args.span_content_dim, **options,
        )
        max_s = args.max_samples or None
        raw_texts = (
            text for sample in iter_corpus_samples(args.corpus or (), max_samples=max_s)
            for text in sample.raw_texts()
        )
        tokenizer = (ByteBPETokenizer.load(args.tokenizer) if args.tokenizer else
                     ByteBPETokenizer.train_from_texts(raw_texts, vocab_size=cfg.vocab_size, regex_version="v2"))
        cfg.vocab_size = tokenizer.vocab_size
        stream = (TokenShards(args.shards) if args.shards else
                  pack_token_stream(None, tokenizer, corpus_paths=args.corpus, max_samples=max_s))
        model = AdharaSRG(cfg)
        train_cfg = ExpansionTrainConfig(
            steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len, grad_accum=args.grad_accum,
            lr=args.lr,
            min_lr=args.lr * 0.1 if args.min_lr is None else args.min_lr,
            warmup_steps=20 if args.warmup_steps is None else args.warmup_steps,
            device=args.device, dtype=args.dtype, gradient_checkpointing=args.grad_ckpt,
            expansion_steps=_parse_int_tuple(args.expansion_steps),
            freeze_oldest_after_pages=args.freeze_after or None,
            randomized_steps=args.randomized_steps, seed=args.seed,
            resume_from=args.resume, checkpoint_path=args.training_state,
            checkpoint_every=args.save_every, stop_after=args.stop_after,
            tokenizer_digest=hashlib.sha256(json.dumps(tokenizer.to_dict(), sort_keys=True).encode()).hexdigest(),
            lr_schedule=args.lr_schedule,
            decay_steps=args.decay_steps,
            parallelism=args.parallelism,
            resume_weights_only=args.resume_weights_only,
            halt_loss_weight=args.halt_loss_weight,
        )
        device = resolve_device(args.device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        if world > 1:
            torch.distributed.barrier()
        start = time.monotonic()
        report = train_with_expansion(model, stream, train_cfg)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            summary["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(device)
        if world > 1:
            if device.type == "cuda":
                peak = torch.tensor(summary["peak_cuda_bytes"], dtype=torch.long, device=device)
                torch.distributed.all_reduce(peak, op=torch.distributed.ReduceOp.MAX)
                summary["peak_cuda_bytes"] = int(peak)
            torch.distributed.barrier()
            rank = torch.distributed.get_rank()
            torch.distributed.destroy_process_group()
            if rank:
                return 0
        elapsed = time.monotonic() - start
        tokens = report.steps_run * args.batch_size * args.grad_accum * args.seq_len * world
        summary.update(seconds=elapsed, world_size=world, losses=report.loss_history,
                       steps_run=report.steps_run, tokens_this_run=tokens, tokens_per_second=tokens/elapsed)
        summary.update(final_loss=report.final_loss, initial_params=report.initial_params,
                       expansion_events=report.expansion_events)
        del stream

    if args.stage in ("all", "meta"):
        if args.align_writer and not cfg.span_top_k:
            parser.error("--align-writer needs paged span routing")
        samples = _episodes(args, tokenizer, min(args.meta_seq_len, cfg.max_seq_len))
        summary["meta"] = train_episodic_correction_meta(
            model, samples, steps=args.meta_steps, batch_size=args.batch_size, lr=args.meta_lr,
            gate_weight=args.gate_weight, writer_only=args.writer_only,
            seed=args.seed, device_arg=args.device,
            boundary_pairs=token_boundaries(tokenizer) if args.align_writer else (), vary_context=args.vary_context,
        )
        summary["meta_source"] = "explicit_episodes" if args.meta_file else "corpus_reconstruction"

    out_path = Path(args.out_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_path.parent) as tmp:
        staged = model.save_checkpoint(Path(tmp) / "model", tokenizer)
        if out_path.exists() and any(out_path.iterdir()):
            if (SRGConfig.load(out_path / "config.json") != cfg or
                    ByteBPETokenizer.load(out_path / "tokenizer.json").to_dict() != tokenizer.to_dict()):
                raise ValueError("destination belongs to another model or tokenizer")
            os.replace(staged / "model.pt", out_path / "model.pt")
        else:
            os.replace(staged, out_path)
    summary.update(
        preset=cfg.preset_name, out_dir=str(out_path.resolve()), final_params=model.parameter_report(),
        online_write_trained=model.online_write_trained, anatomy=anatomy_report(model),
    )
    payload = json.dumps(summary, indent=2, allow_nan=False)
    # Keep training reports separate from the three-file portable directory.
    (out_path.parent / (out_path.name + ".train_summary.json")).write_text(payload, encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
