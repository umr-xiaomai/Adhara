"""Pretrain an Adhara-SRG model and train its online writer on separate episodes."""

from __future__ import annotations

import argparse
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
from adhara_core.tokenizer import ByteBPETokenizer
from adhara_core.trainer import (
    ExpansionTrainConfig,
    EpisodicMetaSample,
    pack_token_stream,
    train_episodic_correction_meta,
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
                                           row.get("category", "")))
    return episodes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Adhara-SRG from scratch with SSE page expansion")
    parser.add_argument("--preset", type=str, default="verify_0.1b", help="tiny | small | verify_0.1b | scale_10b")
    parser.add_argument("--corpus", type=str, nargs="+", help="Corpus files or directories")
    parser.add_argument("--stage", choices=("all", "pretrain", "meta"), default="all")
    parser.add_argument("--model-dir", type=Path, help="Pretrained input checkpoint for --stage meta")
    parser.add_argument("--meta-file", type=Path, help="JSONL training episodes with teach/query/answer")
    parser.add_argument("--meta-steps", type=int, default=8)
    parser.add_argument("--meta-lr", type=float, default=1e-4)
    parser.add_argument("--contextual-routing", action="store_true")
    parser.add_argument("--span-top-k", type=int, default=0, help="Positive selects paged span transitions")
    parser.add_argument("--span-interaction", type=float, default=0.0)
    parser.add_argument("--gated-context", action="store_true")
    parser.add_argument("--gate-weight", type=float, default=0.0)
    parser.add_argument("--writer-only", action="store_true")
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

    if args.stage == "meta":
        if args.span_top_k or args.contextual_routing or args.span_interaction or args.gated_context or args.write_context_gate:
            parser.error("meta training inherits routing and writer architecture from --model-dir")
        if not args.model_dir or not (args.corpus or args.meta_file):
            parser.error("--stage meta requires --model-dir and either --meta-file or --corpus")
    elif not args.corpus or args.model_dir:
        parser.error("pretraining requires --corpus and starts without --model-dir")
    if args.stage != "pretrain" and args.meta_steps < 1:
        parser.error("use --stage pretrain to skip meta-training")
    if min(args.batch_size, args.grad_accum, args.seq_len, args.steps) < 1 or args.max_samples < 0 or args.meta_seq_len < 8:
        parser.error("invalid training dimensions")
    torch.manual_seed(args.seed)
    summary = {"stage": args.stage, "seed": args.seed}
    if args.stage == "meta":
        model, tokenizer = AdharaSRG.load_checkpoint(args.model_dir)
        cfg = model.config
    else:
        if args.span_top_k:
            args.contextual_routing = True
        if args.span_interaction and not args.contextual_routing:
            parser.error("--span-interaction requires --contextual-routing")
        options = dict(tie_embeddings=True, write_gate_threshold=0.65) if args.span_top_k else {}
        cfg = SRGConfig.from_preset(
            args.preset, contextual_routing=args.contextual_routing, span_top_k=args.span_top_k,
            span_interaction=args.span_interaction, write_context_gate=args.write_context_gate,
            gated_context=args.gated_context, **options,
        )
        max_s = args.max_samples or None
        raw_texts = (
            text for sample in iter_corpus_samples(args.corpus, max_samples=max_s)
            for text in sample.raw_texts()
        )
        tokenizer = ByteBPETokenizer.train_from_texts(raw_texts, vocab_size=cfg.vocab_size, regex_version="v2")
        cfg.vocab_size = tokenizer.vocab_size
        stream = pack_token_stream(None, tokenizer, corpus_paths=args.corpus, max_samples=max_s)
        model = AdharaSRG(cfg)
        train_cfg = ExpansionTrainConfig(
            steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len, grad_accum=args.grad_accum,
            lr=args.lr, device=args.device, dtype=args.dtype, gradient_checkpointing=args.grad_ckpt,
            expansion_steps=_parse_int_tuple(args.expansion_steps),
            freeze_oldest_after_pages=args.freeze_after or None,
            randomized_steps=args.randomized_steps, seed=args.seed,
        )
        report = train_with_expansion(model, stream, train_cfg)
        summary.update(final_loss=report.final_loss, initial_params=report.initial_params,
                       expansion_events=report.expansion_events)
        del stream

    if args.stage != "pretrain":
        samples = _episodes(args, tokenizer, min(args.meta_seq_len, cfg.max_seq_len))
        summary["meta"] = train_episodic_correction_meta(
            model, samples, steps=args.meta_steps, batch_size=args.batch_size, lr=args.meta_lr,
            gate_weight=args.gate_weight, writer_only=args.writer_only,
            seed=args.seed, device_arg=args.device,
        )
        summary["meta_source"] = "explicit_episodes" if args.meta_file else "corpus_reconstruction"

    out_path = model.save_checkpoint(args.out_dir, tokenizer)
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
