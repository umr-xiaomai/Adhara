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
from adhara_core.duplex import DuplexSample, DuplexTrainConfig, train_duplex
from adhara_core.episodic_memory import EpisodicTrainSample, train_srg_episodic_router
from adhara_core.kernels import KERNEL_BACKENDS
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
    parser.add_argument("--preset", type=str, default="verify_0.1b",
                        help="tiny | small | verify_0.1b | adhara3_0.5b | adhara3.1_0.5b | srg_v4_0.5b | srg_v4_1.5b | adhara3.1_8b_a1b | srg_v4_8b_a1b | assistant_1.5b_128k | scale_10b")
    parser.add_argument("--shards", type=Path, nargs="+", help="Ordered packed int32/uint16 files")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--elastic-resume", action="store_true",
                        help="Allow resuming across different GPU counts (e.g. 2<->3<->4) with identical global batch size")
    parser.add_argument("--max-wall-minutes", type=float, default=0.0,
                        help="Gracefully save training state and exit cleanly before Slurm wall-clock preemption (e.g. 1380 for 23h)")
    parser.add_argument("--deterministic", action="store_true", help="Require deterministic PyTorch kernels")
    parser.add_argument("--training-state", type=Path)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--attention-window", type=int, default=0)
    parser.add_argument("--summary-block", type=int, default=0)
    parser.add_argument("--fast-dispatch", action="store_true")
    parser.add_argument("--kernel-backend", choices=KERNEL_BACKENDS, default=None,
                        help="Grouped-unit / DeltaNet backend override (auto | pytorch | triton | grouped_mm)")
    parser.add_argument("--packed-step-cache-max-mb", type=int, default=None,
                        help="Max MiB for once-per-forward UG/VE weight packing (0 disables full-pool copies; default 3072)")
    parser.add_argument("--sparse-seq-dispatch", action="store_true")
    parser.add_argument("--prelude-steps", type=int, default=None)
    parser.add_argument("--coda-steps", type=int, default=None)
    parser.add_argument("--input-injection", action="store_true")
    parser.add_argument("--step-conditioning", dest="step_conditioning", action="store_true", default=None,
                        help="Enable zero-init per-step phase embeddings for shared core operators")
    parser.add_argument("--no-step-conditioning", dest="step_conditioning", action="store_false")
    parser.add_argument("--attn-res", dest="attn_res", action="store_true", default=None,
                        help="Enable depth-wise Block Attention Residuals across SRG routing steps")
    parser.add_argument("--no-attn-res", dest="attn_res", action="store_false")
    parser.add_argument("--attn-res-block-size", type=int, default=None)
    parser.add_argument("--rope-partial-factor", type=float, default=None,
                        help="Proportional M-RoPE rotary fraction in (0, 1] (trailing dims remain NoPE)")
    parser.add_argument("--attn-v-norm", dest="attn_v_norm", action="store_true", default=None,
                        help="Enable scale-free RMSNorm on attention Value vectors")
    parser.add_argument("--no-attn-v-norm", dest="attn_v_norm", action="store_false")
    parser.add_argument("--mtp-steps", type=int, default=None,
                        help="Number of lightweight Multi-Token Prediction lookahead stages (0 disables MTP)")
    parser.add_argument("--mtp-loss-weight", type=float, default=None)
    parser.add_argument("--mor-token-exit", action="store_true")
    parser.add_argument("--episodic-memory", action="store_true")
    parser.add_argument("--episodic-file", type=Path, help="JSONL episodes for --stage episodic (teach, query, should_write, is_update)")
    parser.add_argument("--episodic-epochs", type=int, default=8)
    parser.add_argument("--episodic-lr", type=float, default=1e-3)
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
    parser.add_argument("--stage", choices=("all", "pretrain", "sft", "meta", "duplex", "episodic"), default="all")
    parser.add_argument("--model-dir", type=Path, help="Pretrained input checkpoint for --stage sft, meta, or duplex")
    parser.add_argument("--duplex-file", type=Path, help="JSONL full-duplex episodes (user_text, assistant_text, optional interrupt/backchannel)")
    parser.add_argument("--duplex-tick-ms", type=int, default=80)
    parser.add_argument("--duplex-audio-codebooks", type=int, default=0)
    parser.add_argument("--duplex-audio-vocab-size", type=int, default=0)
    parser.add_argument("--duplex-raw-audio-frame-samples", type=int, default=0)
    parser.add_argument("--duplex-raw-audio-hop-samples", type=int, default=0)
    parser.add_argument("--duplex-freeze-backbone", action="store_true")
    parser.add_argument("--duplex-control-weight", type=float, default=1.0)
    parser.add_argument("--duplex-yield-weight", type=float, default=2.0)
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
    if world > 1 and args.stage in ("meta", "duplex", "episodic"):
        parser.error("run the separate meta/duplex/episodic stage in a single process")
    if args.shards and args.stage == "sft" and (args.tokenizer or args.corpus):
        parser.error("--stage sft inherits tokenizer from --model-dir and cannot mix --shards with --corpus")
    if args.shards and args.stage != "sft" and (not args.tokenizer or args.corpus or args.stage in ("meta", "duplex", "episodic")):
        parser.error("use --shards with --tokenizer for pretraining")
    if args.shards and args.stage == "all" and not args.meta_file:
        parser.error("use --stage pretrain or supply explicit --meta-file with packed shards")
    if args.stage in ("meta", "sft", "duplex", "episodic") and (args.resume or args.training_state or args.save_every):
        parser.error("training state is for pretraining only")
    if args.stop_after is not None and (not args.training_state or args.stage != "pretrain"):
        parser.error("use --training-state and --stage pretrain for a planned interruption")
    if args.stage in ("meta", "sft", "duplex", "episodic"):
        if args.span_top_k or args.contextual_routing or args.span_interaction or args.gated_context or args.write_context_gate or args.competitive_read:
            parser.error("meta, sft, duplex, and episodic training inherit routing and writer architecture from --model-dir")
    if args.stage == "meta":
        if not args.model_dir or not (args.corpus or args.meta_file):
            parser.error("--stage meta requires --model-dir and either --meta-file or --corpus")
    elif args.stage == "episodic":
        if not args.model_dir or not args.episodic_file:
            parser.error("--stage episodic requires --model-dir and --episodic-file")
    elif args.stage == "duplex":
        if not args.model_dir or not args.duplex_file:
            parser.error("--stage duplex requires --model-dir and --duplex-file")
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
    elif args.stage == "episodic":
        device = resolve_device(args.device)
        model, tokenizer = AdharaSRG.load_checkpoint(args.model_dir, device=device)
        cfg = model.config
        if model.episodic_memory is None:
            cfg.episodic_memory_enabled = True
            from adhara_core.episodic_memory import SRGEpisodicMemoryBank
            model.episodic_memory = SRGEpisodicMemoryBank(cfg).to(device)
        ep_samples: list[EpisodicTrainSample] = []
        with args.episodic_file.open(encoding="utf-8") as src:
            for line in src:
                if not line.strip():
                    continue
                row = json.loads(line)
                t_ids = [BOS_ID, *tokenizer.encode(str(row["teach"]), allow_special=False)[: cfg.episodic_max_span_tokens]]
                q_ids = tokenizer.encode_chat_turn(str(row["query"]), ai_text=None)
                ep_samples.append(
                    EpisodicTrainSample(
                        teach_ids=t_ids,
                        query_ids=q_ids,
                        should_write=bool(row.get("should_write", True)),
                        is_update=bool(row.get("is_update", row.get("category") == "correction")),
                    )
                )
        start = time.monotonic()
        ep_rep = train_srg_episodic_router(
            model,
            ep_samples,
            epochs=args.episodic_epochs,
            batch_size=args.batch_size,
            lr=args.episodic_lr,
            seed=args.seed,
        )
        ep_rep["seconds"] = round(time.monotonic() - start, 3)
        summary["episodic"] = ep_rep
    elif args.stage == "duplex":
        model, tokenizer = AdharaSRG.load_checkpoint(args.model_dir)
        model.enable_duplex(
            tick_ms=args.duplex_tick_ms,
            audio_codebooks=args.duplex_audio_codebooks if args.duplex_audio_codebooks > 0 else None,
            audio_vocab_size=args.duplex_audio_vocab_size if args.duplex_audio_vocab_size > 0 else None,
            raw_audio_frame_samples=args.duplex_raw_audio_frame_samples if args.duplex_raw_audio_frame_samples > 0 else None,
            raw_audio_hop_samples=args.duplex_raw_audio_hop_samples if args.duplex_raw_audio_hop_samples > 0 else None,
        )
        cfg = model.config
        duplex_samples: list[DuplexSample] = []
        with args.duplex_file.open(encoding="utf-8") as src:
            for line in src:
                if line.strip():
                    row = json.loads(line)
                    duplex_samples.append(
                        DuplexSample(
                            user_text=str(row["user_text"]),
                            assistant_text=str(row["assistant_text"]),
                            interrupt_text=str(row.get("interrupt_text", "")),
                            interrupt_after_tokens=int(row.get("interrupt_after_tokens", 0)),
                            post_interrupt_text=str(row.get("post_interrupt_text", "")),
                            backchannel_text=str(row.get("backchannel_text", "")),
                            backchannel_at_user_token=int(row.get("backchannel_at_user_token", 0)),
                            lead_silence=int(row.get("lead_silence", 1)),
                            tail_silence=int(row.get("tail_silence", 1)),
                        )
                    )
        start = time.monotonic()
        d_report = train_duplex(
            model,
            tokenizer,
            duplex_samples,
            DuplexTrainConfig(
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                control_loss_weight=args.duplex_control_weight,
                yield_class_weight=args.duplex_yield_weight,
                halt_loss_weight=args.halt_loss_weight,
                freeze_backbone=args.duplex_freeze_backbone,
                device=args.device,
                seed=args.seed,
            ),
        )
        summary["duplex"] = {
            "seconds": round(time.monotonic() - start, 3),
            "steps_run": d_report.steps_run,
            "initial_loss": d_report.initial_loss,
            "final_loss": d_report.final_loss,
            "final_text_loss": d_report.final_text_loss,
            "final_control_loss": d_report.final_control_loss,
            "control_accuracy": d_report.control_accuracy,
            "yield_accuracy": d_report.yield_accuracy,
        }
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
                            ("checkpoint_steps_per_segment", args.checkpoint_segment),
                            ("prelude_steps", args.prelude_steps), ("coda_steps", args.coda_steps),
                            ("kernel_backend", args.kernel_backend),
                            ("packed_step_cache_max_mb", args.packed_step_cache_max_mb),
                            ("attn_res_enabled", args.attn_res), ("attn_res_block_size", args.attn_res_block_size),
                            ("step_conditioning", args.step_conditioning),
                            ("rope_partial_factor", args.rope_partial_factor), ("attn_v_norm", args.attn_v_norm),
                            ("mtp_steps", args.mtp_steps), ("mtp_loss_weight", args.mtp_loss_weight)):
            if value is not None:
                if isinstance(value, int) and not isinstance(value, bool) and name not in ("prelude_steps", "coda_steps", "mtp_steps", "packed_step_cache_max_mb") and value < 1:
                    parser.error(f"{name} must be positive")
                options[name] = value
        if args.fast_dispatch:
            options["fast_dispatch"] = True
        if args.sparse_seq_dispatch:
            options["sparse_seq_dispatch"] = True
        if args.input_injection:
            options["input_injection"] = True
        if args.mor_token_exit:
            options["mor_token_exit"] = True
        if args.episodic_memory:
            options["episodic_memory_enabled"] = True
        if args.attention_window:
            options["attention_window"] = args.attention_window
        if args.summary_block:
            options["summary_block"] = args.summary_block
        cfg = SRGConfig.from_preset(
            args.preset, contextual_routing=args.contextual_routing, span_top_k=args.span_top_k,
            span_interaction=args.span_interaction, write_context_gate=args.write_context_gate,
            gated_context=args.gated_context or bool(args.span_top_k), competitive_read=args.competitive_read,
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
            elastic_resume=args.elastic_resume,
            max_wall_minutes=args.max_wall_minutes,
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
                       expansion_events=report.expansion_events,
                       stopped_early=report.stopped_early, stop_reason=report.stop_reason)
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
