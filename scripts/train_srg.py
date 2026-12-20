"""Progressive expansion training entrypoint for Adhara-SRG (Self-Routing Graph).

Trains ByteBPETokenizer from scratch, runs pretraining with scheduled non-zero
Subspace Split Expansion (SSE) page growth (e.g., 102.58M -> 312.56M max,
50.09M active unique at constant active compute), and exports a portable pure-weight checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from adhara_core.audit import anatomy_report
from adhara_core.config import SRGConfig
from adhara_core.corpus import iter_corpus_samples
from adhara_core.model import AdharaSRG
from adhara_core.tokenizer import ByteBPETokenizer
from adhara_core.trainer import (
    ExpansionTrainConfig,
    pack_token_stream,
    train_with_expansion,
)


def _parse_int_tuple(raw: str) -> tuple[int, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return tuple(int(x) for x in items)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Adhara-SRG from scratch with SSE page expansion")
    parser.add_argument("--preset", type=str, default="verify_0.1b", help="tiny | small | verify_0.1b | scale_10b")
    parser.add_argument("--corpus", type=str, nargs="+", required=True, help="Corpus files or directories")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for portable checkpoint")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--expansion-steps", type=str, default="", help="Comma-separated steps to grow +1 page via SSE")
    parser.add_argument("--freeze-after", type=int, default=0, help="INT8-freeze oldest page once num_pages >= N")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--randomized-steps", action="store_true", help="Sample routing depth dynamically during training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args(argv)

    cfg = SRGConfig.from_preset(args.preset)
    max_s = args.max_samples if args.max_samples > 0 else None

    raw_texts: list[str] = []
    for sample in iter_corpus_samples(args.corpus, max_samples=max_s):
        raw_texts.extend(sample.raw_texts())
    tokenizer = ByteBPETokenizer.train_from_texts(raw_texts, vocab_size=cfg.vocab_size, regex_version="v2")
    cfg.vocab_size = max(cfg.vocab_size, tokenizer.vocab_size)

    stream = pack_token_stream(None, tokenizer, corpus_paths=args.corpus, max_samples=max_s)
    model = AdharaSRG(cfg)

    train_cfg = ExpansionTrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        grad_accum=args.grad_accum,
        lr=args.lr,
        device=args.device,
        dtype=args.dtype,
        gradient_checkpointing=args.grad_ckpt,
        expansion_steps=_parse_int_tuple(args.expansion_steps),
        freeze_oldest_after_pages=(args.freeze_after if args.freeze_after > 0 else None),
        randomized_steps=args.randomized_steps,
        seed=args.seed,
    )

    report = train_with_expansion(model, stream, train_cfg)
    out_path = model.save_checkpoint(args.out_dir, tokenizer)

    summary = {
        "preset": args.preset,
        "out_dir": str(out_path.resolve()),
        "final_loss": report.final_loss,
        "initial_params": report.initial_params,
        "final_params": report.final_params,
        "expansion_events": report.expansion_events,
        "anatomy": anatomy_report(model),
    }
    (Path(args.out_dir) / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
