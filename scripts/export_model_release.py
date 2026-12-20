"""Export a private weights-only copy or prepare a public training checkpoint.

Clearing fast weights cannot remove personal information from slow parameters.
Only publish a reviewed non-personal training source and reviewed reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from neural.model import AdharaNeuralBrain

DTYPE_MAP = {
    "keep": None,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}

FORBIDDEN_ARTIFACTS = (
    "users",
    "learning_lab",
    "replay_buffer.json",
    "homeostasis.json",
    "profile.json",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def export_release(
    *,
    soul_dir: Path,
    out_dir: Path,
    dtype_name: str = "keep",
    reset_live_memory: bool = True,
    model_card: Path | None = None,
    license_file: Path | None = None,
    eval_recall: Path | None = None,
    eval_lifetime: Path | None = None,
    hf_repo: str = "hoilai-ltd/Adhara2-0.3B",
) -> Path:
    if not (soul_dir / "soul.pt").is_file():
        raise FileNotFoundError(f"Missing required checkpoint: {soul_dir / 'soul.pt'}")

    if not (soul_dir / "tokenizer.json").is_file():
        raise FileNotFoundError("source tokenizer required")
    if soul_dir.resolve() == out_dir.resolve() or (out_dir.exists() and any(out_dir.iterdir())):
        raise ValueError("export requires a fresh output directory")
    if reset_live_memory and any((soul_dir / name).exists() for name in FORBIDDEN_ARTIFACTS):
        raise ValueError("personal runtime files found, use --personal")
    if not reset_live_memory and dtype_name != "keep":
        raise ValueError("personal exports require --dtype keep")

    model, tokenizer, source_meta = AdharaNeuralBrain.load_soul(
        soul_dir, device="cpu", dtype=DTYPE_MAP[dtype_name]
    )
    for block in model.blocks:
        for expert in block.ffn.micro_experts:
            expert.label = ""
        if block.soul_bus is not None:
            for expert in block.soul_bus.bus_experts:
                expert.label = ""
    if not reset_live_memory:
        model.save_soul(out_dir, tokenizer=tokenizer, extra_meta={"personal": True}, write_meta_file=False)
        return out_dir

    if any(key in source_meta for key in ("personal", "live_turns", "owner_turns", "teaching_turns",
                                         "sleep_cycles", "last_sleep")):
        raise ValueError("personal training state found, use --personal")
    model.sync_live_memory_from_init()
    for block in model.blocks:
        if block.memory is not None:
            block.memory.load_grown_banks([])
    meta = {k: source_meta[k] for k in ("train_steps", "tokens_seen", "preference_pairs",
                                        "created_from_scratch", "memory_tuning_steps")
            if type(source_meta.get(k)) in (int, bool)}
    meta.update(release_exported_dtype=dtype_name, release_live_memory_reset=True,
                parameter_summary=model.parameter_summary())
    model.save_soul(out_dir, tokenizer=tokenizer, extra_meta=meta)

    card_src = model_card if model_card is not None else ROOT / "MODEL_CARD.md"
    if card_src.is_file():
        shutil.copy2(card_src, out_dir / "README.md")

    lic_src = license_file if license_file is not None else ROOT / "LICENSE"
    if lic_src.is_file():
        shutil.copy2(lic_src, out_dir / "LICENSE")

    if eval_recall is not None and eval_recall.is_file():
        shutil.copy2(eval_recall, out_dir / "eval_recall.json")
    if eval_lifetime is not None and eval_lifetime.is_file():
        shutil.copy2(eval_lifetime, out_dir / "eval_lifetime.json")

    for forbidden in FORBIDDEN_ARTIFACTS:
        bad = out_dir / forbidden
        if bad.exists():
            raise RuntimeError(f"Refusing release export: private artifact present: {bad}")

    manifest_lines: list[str] = []
    for item in sorted(out_dir.iterdir()):
        if item.is_file() and item.name != "SHA256SUMS.txt":
            manifest_lines.append(f"{sha256_file(item)}  {item.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    total_mb = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file()) / (1024 * 1024)
    print(f"[EXPORTED] {out_dir} ({total_mb:.1f} MB, {len(manifest_lines)} files)")
    print(json.dumps(meta["parameter_summary"], indent=2))
    print("\nNext steps to publish:")
    print(f"  # Hugging Face: hf upload {hf_repo} {out_dir} . --repo-type model")
    print(f"  # ModelScope:   modelscope upload {hf_repo} {out_dir}")
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description="Export a clean Adhara checkpoint bundle for public release.")
    p.add_argument("--soul-dir", required=True, help="Source trained soul directory.")
    p.add_argument("--out-dir", required=True, help="Destination clean release directory.")
    p.add_argument("--dtype", default="keep", choices=sorted(DTYPE_MAP), help="Public export precision (default: keep).")
    p.add_argument(
        "--personal", "--keep-live-memory", dest="personal",
        action="store_true",
        help="Save private weights, tokenizer and configuration only. Do not publish this directory.",
    )
    p.add_argument("--model-card", default=None, help="Path to MODEL_CARD.md (defaults to repo MODEL_CARD.md).")
    p.add_argument("--license-file", default=None, help="Path to LICENSE (defaults to repo LICENSE).")
    p.add_argument("--eval-recall", default=None, help="Optional eval_recall JSON report to bundle.")
    p.add_argument("--eval-lifetime", default=None, help="Optional eval_lifetime JSON report to bundle.")
    p.add_argument("--hf-repo", default="hoilai-ltd/Adhara2-0.3B", help="Target repo id for printed upload commands.")
    args = p.parse_args()

    export_release(
        soul_dir=Path(args.soul_dir),
        out_dir=Path(args.out_dir),
        dtype_name=args.dtype,
        reset_live_memory=not args.personal,
        model_card=Path(args.model_card) if args.model_card else None,
        license_file=Path(args.license_file) if args.license_file else None,
        eval_recall=Path(args.eval_recall) if args.eval_recall else None,
        eval_lifetime=Path(args.eval_lifetime) if args.eval_lifetime else None,
        hf_repo=args.hf_repo,
    )


if __name__ == "__main__":
    main()
