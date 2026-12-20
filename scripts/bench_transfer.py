"""Blind composition after a single premise edit, or five sequential edits."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch

from adhara_core.audit import cold_subprocess_eval
from adhara_core.config import EOS_ID, SRGConfig
from adhara_core.model import AdharaSRG
from adhara_core.tokenizer import ByteBPETokenizer
from adhara_core.trainer import ExpansionTrainConfig, train_with_expansion
from adhara_core.updater import OfflineUpdater


@dataclass(frozen=True)
class Family:
    person: str
    badge: str
    gate: str
    new_gate: str | None

    def premises(self) -> list[tuple[str, str]]:
        return [
            (f"Which pass does {self.person} hold?", self.badge),
            (f"Which gate accepts a {self.badge} pass?", self.gate),
        ]

    def edit(self) -> tuple[str, str]:
        if self.new_gate is None:
            raise ValueError("control families cannot be edited")
        return self.premises()[1][0], self.new_gate

    def probes(self) -> dict[str, str]:
        return {
            "binding": self.premises()[0][0],
            "direct": self.premises()[1][0],
            "inference": f"Which gate should {self.person} use?",
            "paraphrase": f"Where should {self.person} enter?",
        }


def make_families(seed: int, mode: str) -> list[Family]:
    rng = random.Random(seed)
    names = "Lin Zhou Ben Mara Jules Tao Rosa Ned Eva Anya".split()
    badges = "blue yellow red green pink brown gray orange purple white".split()
    gates = "east west north south lake river garden forest hill stone".split()
    for values in (names, badges, gates):
        rng.shuffle(values)
    n = 1 if mode == "single-edit" else 5
    return [
        Family(name, badge, gate, gates[(i + 1) % 5] if i < n else None)
        for i, (name, badge, gate) in enumerate(zip(names, badges, gates))
    ]


def _cold(model: AdharaSRG, tok: ByteBPETokenizer, directory: Path, prompts: list[str]) -> dict[str, str]:
    # The scored copy never feeds back into the edit stream.
    clean = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        for page in clean.unit_pool.pages:
            if page.writable_mask.any():
                for param in (page.k_in, page.U, page.G, page.V, page.E):
                    param[page.writable_mask] = 0
    clean.save_checkpoint(directory, tok)
    rows = cold_subprocess_eval(directory, prompts, max_new_tokens=10)
    return {row["prompt"]: row["reply"] for row in rows}


def _rate(values: list[bool]) -> dict[str, int | float | None]:
    return {"hits": sum(values), "total": len(values), "rate": sum(values) / len(values) if values else None}


def score(families: list[Family], before: dict[str, str], after: dict[str, str]) -> dict:
    rows = []
    for f in families:
        for kind, prompt in f.probes().items():
            old = f.badge if kind == "binding" else f.gate
            target = f.badge if kind == "binding" else (f.new_gate or f.gate)
            rows.append({
                "family": f.person, "edited": f.new_gate is not None, "kind": kind, "prompt": prompt,
                "old": old, "target": target, "before": before[prompt], "after": after[prompt],
                "correct_before": before[prompt] == old, "correct_after": after[prompt] == target,
            })
    edited = [r for r in rows if r["edited"] and r["kind"] != "binding"]
    control = [r for r in rows if not r["edited"] and r["kind"] != "binding"]
    metrics = {}
    for group, subset in (("edited", edited), ("control", control)):
        for kind in ("direct", "inference", "paraphrase"):
            selected = [r for r in subset if r["kind"] == kind]
            for phase in ("before", "after"):
                metrics[f"{group}_{kind}_{phase}"] = _rate([r[f"correct_{phase}"] for r in selected])
    for phase in ("before", "after"):
        metrics[f"binding_{phase}"] = _rate([r[f"correct_{phase}"] for r in rows if r["kind"] == "binding"])
    metrics["old_answer_rate"] = _rate([r["after"] == r["old"] for r in edited])
    metrics["control_accuracy"] = _rate([r["correct_after"] for r in control])
    metrics["control_retention"] = _rate([r["correct_after"] for r in control if r["correct_before"]])
    metrics["control_retention_primary"] = _rate([
        r["correct_after"] for r in control if r["correct_before"] and r["kind"] != "paraphrase"
    ])
    return {"metrics": metrics, "predictions": rows}


def run(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    families = make_families(args.seed, args.mode)
    premises = [pair for f in families for pair in f.premises()]
    edits = [f.edit() for f in families if f.new_gate is not None]
    # Only the two atomic premise types reach BPE and pretraining.
    tok = ByteBPETokenizer.train_from_texts(
        [s for pair in premises for s in pair], vocab_size=384, min_frequency=1,
    )
    cfg = SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size, n_steps=4, max_pages=12)
    model = AdharaSRG(cfg)
    stream = torch.tensor([t for q, a in premises for t in tok.encode_chat_turn(q, a)], dtype=torch.long)
    rep = train_with_expansion(
        model, stream, ExpansionTrainConfig(
            steps=args.steps, seq_len=48, batch_size=4, lr=0.004, warmup_steps=10,
            dtype="fp32", device=args.device, seed=args.seed,
        ),
    )
    model.eval()
    prompts = [q for f in families for q in f.probes().values()]
    before = _cold(model, tok, args.out_dir / "before", prompts)
    updater = OfflineUpdater(steps=args.edit_steps)
    updates = []
    for question, answer in edits:
        # One premise target. No validation feedback, replay, inference prompts or retries.
        pair = (tok.encode_chat_turn(question, ai_text=None), tok.encode(answer, allow_special=False) + [EOS_ID])
        result = updater.update(model, [pair])
        updates.append({"question": question, "answer": answer, "update": asdict(result)})
    after = _cold(model, tok, args.out_dir / "after", prompts)
    return {
        "protocol": "premises_only_v1", "mode": args.mode, "seed": args.seed,
        "device": str(model.tok_emb.weight.device), "torch": torch.__version__, "threads": args.threads,
        "steps": args.steps, "edit_steps": args.edit_steps, "config": cfg.to_dict(),
        "initial_params": rep.final_params, "final_params": model.parameter_report(),
        "premises": premises, "updates": updates,
        "accepted": sum(row["update"]["accepted"] for row in updates),
        "evaluation": "exact decoded string, greedy, 10 tokens, zero writable rows, independent CPU processes",
        **score(families, before, after),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["single-edit", "multi-edit"], default="single-edit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--edit-steps", type=int, default=60)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    if min(args.steps, args.edit_steps, args.threads) < 1:
        parser.error("step and thread counts must be positive")
    torch.set_num_threads(args.threads)
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(args.threads)
    args.out_dir = args.out_dir or Path("work/transfer") / f"{args.mode}-{args.seed}"
    report = run(args)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (args.out_dir / "report.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
