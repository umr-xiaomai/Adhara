"""Symbol transfer: are the learned rules tied to the training symbols?

In the round-three format a symbol is one token in the prompt (" nava") and another
token in the answer ("nava"). The answer form of a novel symbol cannot be known, so
the ``symbol`` split could only fail there. The bracketed format gives a symbol one
token form everywhere:

    swap(rima,jale)->jale,rima        same(rima,jale)->no

A novel symbol is an unused token id. Its embedding is constructed, never trained:

    copy         the row's own argument embeddings. This is the instrument check:
                 renaming through unused ids must reproduce the seen-symbol pick, or
                 an id is being read somewhere besides the embedding table.
    random_init  the initialisation distribution (std 0.02)
    random_norm  a random direction at the mean norm of the trained symbol embeddings
    span         the mean of four trained symbol embeddings, rescaled to that norm

Every argument of a row is renamed to a novel symbol, and the lowest-NLL member of
the row's complete candidate set is picked. A rule that still holds under
``random_norm`` or ``span`` embeddings is computed from the relation between the
arguments, not from what the training symbols look like. ``low`` and ``mix`` are not
tested: their answers need knowledge about the symbols themselves.

Run with ``python -B -m scripts.bench_gwt_symbol_transfer``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from adhara_core import AdharaSRG
from scripts import gwt_abstract_common as common
from scripts import gwt_round4_common as r4
from scripts.bench_gwt_replay import digest_file, write_json

PORTABLE = ["config.json", "model.pt", "tokenizer.json"]
SEEN_FIELDS = ("greedy_accuracy", "forced_accuracy", "forced_yes", "forced_no", "chance")
PROTOCOL = (
    "one plain model per seed on the bracketed curriculum; forced choice among the complete "
    "candidate set; every argument renamed to novel ids carrying constructed embeddings; "
    "copy control through unused ids; no test-based selection of steps, seeds or checkpoints")
GATES = dict(
    copy_control_exact="renaming a row's arguments to unused ids with their own embeddings reproduces every pick of the same table without renaming",
    train_learning="train forced-choice macro accuracy over swap/rev/same/low >= 0.8",
    leakage_control="combo forced-choice accuracy on the arbitrary table mix <= 0.2",
    seen_rules_learned="combo forced-choice accuracy of swap and rev >= 0.95: the rule is in place before transfer is asked")
LIMITS = [
    "a bracketed curriculum, not the round-three format: symbols have one token form in prompt and answer",
    "constructed embeddings are off the training distribution by construction; span embeddings are the closest",
    "low and mix are not tested: their answers need knowledge about the symbols",
    "the choice is among the complete candidate set, which real decoding does not provide",
    "the step budget and the variants were fixed on development seed 71 and never tuned on these seeds",
    "eight seeds support paired descriptive statistics, not a general claim",
    "not resumable; use a new exclusive output directory after interruption",
]


@torch.no_grad()
def views(model, tok, evals: list[dict], seed: int, symbol_ids: dict, novel_ids: list[int]) -> dict:
    """Seen-symbol decoding and forced choice, then the novel-symbol transfer."""
    replies = common.batched_greedy(model, tok, evals)
    picks, _ = r4.forced_choice(model, tok, evals, seed)
    seen = []
    for row, reply, pick in zip(evals, replies, picks, strict=True):
        pool = r4.bracket_candidates(row, seed)
        seen.append(dict(rule=row["rule"], split=row["split"], answer=row["answer"], reply=reply,
                         correct=reply == row["answer"], pick=pick,
                         pick_correct=pool[pick] == row["answer"], candidate_count=len(pool)))
    groups = {}
    for split in common.SPLITS:
        for rule in common.RULES:
            index = [i for i, row in enumerate(evals) if row["split"] == split and row["rule"] == rule]
            if not index:
                continue
            rows = [evals[i] for i in index]
            entry = dict(total=len(index), chance=statistics.mean(1 / seen[i]["candidate_count"] for i in index))
            entry.update({f"greedy_{k}": v for k, v in r4.rule_rate(rows, [seen[i]["correct"] for i in index]).items()})
            entry.update({f"forced_{k}": v for k, v in r4.rule_rate(rows, [seen[i]["pick_correct"] for i in index]).items()})
            groups[f"{split}/{rule}"] = entry
    index = [i for i, row in enumerate(evals) if row["split"] == "combo" and row["rule"] in r4.TRANSFER]
    rows = [evals[i] for i in index]
    result = r4.transfer(model, tok, rows, seed, symbol_ids, novel_ids)
    novel_rows = [dict(query=row["query"], rule=row["rule"], answer=row["answer"], seen_pick=result["seen"][i],
                       reference_pick=result["reference"][i],
                       picks={variant: result["picks"][variant][i] for variant in r4.VARIANTS},
                       candidate_count=len(result["candidates"][i]))
                  for i, row in enumerate(rows)]
    novel = {}
    for rule in r4.TRANSFER:
        local = [i for i, row in enumerate(rows) if row["rule"] == rule]
        sub = [rows[i] for i in local]
        cell = dict(total=len(local), chance=statistics.mean(1 / len(result["candidates"][i]) for i in local))
        cell["seen"] = r4.rule_rate(sub, [result["candidates"][i].index(rows[i]["answer"]) == result["seen"][i]
                                         for i in local])["accuracy"]
        for variant in r4.VARIANTS:
            flags = [result["candidates"][i].index(rows[i]["answer"]) == result["picks"][variant][i] for i in local]
            cell[variant] = r4.rule_rate(sub, flags)
        novel[rule] = cell
    return dict(seen=seen, groups=groups, novel_rows=novel_rows, novel=novel)


def cold_check(checkpoint: Path, rows_path: Path, setup_path: Path, expected: dict, output: Path, args) -> dict:
    command = [sys.executable, "-B", "-m", "scripts.bench_gwt_symbol_transfer", "--cold-eval", str(checkpoint),
               "--eval-rows", str(rows_path), "--setup", str(setup_path), "--cold-output", str(output),
               "--threads", str(args.threads), "--device", args.device]
    # Inherit stdio rather than opening capture pipes on Windows.
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[1])
    actual = json.loads(output.read_text(encoding="utf-8"))
    if actual["pid"] == os.getpid():
        raise AssertionError("cold evaluation did not use an independent process")
    cold = actual["views"]
    for warm_row, cold_row in zip(expected["seen"], cold["seen"], strict=True):
        if (warm_row["reply"], warm_row["pick"]) != (cold_row["reply"], cold_row["pick"]):
            raise AssertionError("cold decoding or seen forced choice changed")
    for warm_row, cold_row in zip(expected["novel_rows"], cold["novel_rows"], strict=True):
        if ((warm_row["seen_pick"], warm_row["reference_pick"], warm_row["picks"])
                != (cold_row["seen_pick"], cold_row["reference_pick"], cold_row["picks"])):
            raise AssertionError("cold transfer pick changed")
    return dict(pid=actual["pid"], replies_equal=True, picks_equal=True, transfer_picks_equal=True)


def seed_gates(evaluation: dict) -> dict:
    groups = evaluation["groups"]
    learned = statistics.mean(groups[f"train/{rule}"]["forced_accuracy"] for rule in r4.RULED)
    return dict(
        copy_control_exact=all(item["picks"]["copy"] == item["reference_pick"] for item in evaluation["novel_rows"]),
        train_learning=learned >= 0.8,
        leakage_control=groups["combo/mix"]["forced_accuracy"] <= 0.2,
        seen_rules_learned=(groups["combo/swap"]["forced_accuracy"] >= 0.95
                            and groups["combo/rev"]["forced_accuracy"] >= 0.95))


def run_seed(seed: int, args, root: Path) -> dict:
    started = time.perf_counter()
    torch.manual_seed(seed)
    data = r4.bracketed(common.curriculum(seed))
    train_rows = data["rows"]["train"]
    tok = r4.bracket_tokenizer(train_rows)
    width = common.pack_rows(tok, train_rows)[0].size(1)
    evals = common.eval_rows(data)
    symbol_ids = r4.single_tokens(tok, list(common.SYMBOLS[:16]))
    unused = r4.unused_ids(tok, train_rows)
    novel_ids = unused[:r4.NOVEL]
    if len(novel_ids) < r4.NOVEL:
        raise ValueError("not enough unused token ids for the novel symbols")
    seed_dir = root / str(seed)
    seed_dir.mkdir()
    eval_path, setup_path = seed_dir / "eval_rows.json", seed_dir / "transfer_setup.json"
    write_json(eval_path, dict(seed=seed, rows=evals))
    write_json(seed_dir / "dataset.json", data)
    write_json(setup_path, dict(symbol_ids=symbol_ids, novel_ids=novel_ids, unused_count=len(unused),
                                variants=list(r4.VARIANTS)))
    model = common.make_model(tok).to(args.device)
    history = common.train(model, tok, train_rows, steps=args.steps, batch_size=args.batch_size,
                           lr=args.lr, seed=seed, width=width)
    model.eval()
    path = seed_dir / "model"
    model.save_checkpoint(path, tok)
    warm = views(model, tok, evals, seed, symbol_ids, novel_ids)
    cold = cold_check(path, eval_path, setup_path, warm, seed_dir / "model_cold.json", args)
    report = dict(seed=seed, width=width, vocab_size=tok.vocab_size, evaluation=warm, cold=cold,
                  budget=history["budget"], loss=history["loss"], parameters=model.parameter_report(),
                  transfer_setup=dict(symbol_ids=symbol_ids, novel_ids=novel_ids, unused_count=len(unused)),
                  gates=seed_gates(warm), seconds=time.perf_counter() - started,
                  checkpoint_sha256={name: digest_file(path / name) for name in PORTABLE})
    write_json(seed_dir / "report.json", report)
    print(json.dumps(dict(seed=seed, gates=report["gates"], budget=history["budget"],
                          seen={rule: round(warm["groups"][f"combo/{rule}"]["forced_accuracy"], 4)
                                for rule in r4.RULED},
                          novel={rule: {variant: round(warm["novel"][rule][variant]["accuracy"], 4)
                                        for variant in r4.VARIANTS} for rule in r4.TRANSFER})),
          flush=True)
    return report


def flat(report: dict) -> dict:
    out = {}
    for key, cell in report["evaluation"]["groups"].items():
        for field in SEEN_FIELDS:
            if field in cell:
                out[f"{key}/{field}"] = cell[field]
    for rule, cell in report["evaluation"]["novel"].items():
        out[f"novel/{rule}/seen"] = cell["seen"]
        out[f"novel/{rule}/chance"] = cell["chance"]
        for variant in r4.VARIANTS:
            for field, value in cell[variant].items():
                out[f"novel/{rule}/{variant}/{field}"] = value
    return out


def aggregate(reports: list[dict]) -> dict:
    means = {key: statistics.mean(flat(r)[key] for r in reports) for key in sorted(flat(reports[0]))}
    gaps = {}
    for rule in r4.TRANSFER:
        for variant in r4.VARIANTS[1:]:
            gaps[f"{rule}/{variant}"] = common.summarize(
                [flat(r)[f"novel/{rule}/{variant}/accuracy"] - flat(r)[f"novel/{rule}/seen"] for r in reports])
    # Pre-declared reading: a rule is symbol-abstract when it still holds under both
    # constructed embeddings; symbol-specific when it falls to chance under both.
    abstract = {rule: bool(means[f"novel/{rule}/random_norm/accuracy"] >= 0.9
                           and means[f"novel/{rule}/span/accuracy"] >= 0.9) for rule in r4.TRANSFER}
    return dict(
        n_seeds=len(reports), seeds=[r["seed"] for r in reports], mean_metrics=means,
        novel_minus_seen=gaps, symbol_abstract=abstract,
        gates={name: all(r["gates"][name] for r in reports) for name in reports[0]["gates"]},
        gates_per_seed={name: [r["gates"][name] for r in reports] for name in reports[0]["gates"]},
        independent_units="seeds, not rows or rules", limits=LIMITS)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[121, 122, 123, 124, 125, 126, 127, 128])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "xpu"), default="cpu")
    parser.add_argument("--cold-eval", type=Path)
    parser.add_argument("--eval-rows", type=Path)
    parser.add_argument("--setup", type=Path)
    parser.add_argument("--cold-output", type=Path)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    common.device_check(parser, args.device)
    if args.cold_eval:
        if not (args.eval_rows and args.setup and args.cold_output):
            parser.error("cold evaluation requires rows, setup and output")
        model, tok = AdharaSRG.load_checkpoint(args.cold_eval, device=args.device)
        payload = json.loads(args.eval_rows.read_text(encoding="utf-8"))
        setup = json.loads(args.setup.read_text(encoding="utf-8"))
        result = views(model, tok, payload["rows"], payload["seed"], setup["symbol_ids"], setup["novel_ids"])
        write_json(args.cold_output, dict(pid=os.getpid(), views=result))
        return 0
    if not args.out:
        parser.error("--out is required")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be nonempty and distinct")
    if min(args.steps, args.batch_size) < 1 or not (args.lr > 0):
        parser.error("budgets must be positive")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source_root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve(), source_root / "scripts" / "gwt_round4_common.py",
             source_root / "scripts" / "gwt_abstract_common.py",
             source_root / "scripts" / "bench_gwt_replay.py"]
    paths += sorted((source_root / "adhara_core").glob("*.py"))
    manifest = {str(path.relative_to(source_root)): digest_file(path) for path in paths}
    write_json(root / "plan.json", dict(
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        train_pid=os.getpid(), protocol=PROTOCOL, source_manifest=manifest,
        arms=dict(model="CE on the bracketed curriculum"),
        novel=dict(copy="the row's own argument embeddings", random_init="N(0, 0.02^2)",
                   random_norm="random direction at the trained norm",
                   span="mean of four trained embeddings at the trained norm"),
        gates=GATES, limits=LIMITS,
        environment=dict(python=sys.version, executable=sys.executable, torch=torch.__version__,
                         device=args.device, threads=args.threads, pid=os.getpid())))
    reports = [run_seed(seed, args, root) for seed in args.seeds]
    unchanged = all(digest_file(source_root / name) == value for name, value in manifest.items())
    if not unchanged:
        raise RuntimeError("source changed during experiment; do not interpret the run")
    summary = aggregate(reports)
    summary.update(source_unchanged=unchanged, source_manifest=manifest)
    write_json(root / "summary.json", summary)
    print(json.dumps(dict(seeds=summary["seeds"], gates=summary["gates"], symbol_abstract=summary["symbol_abstract"],
                          novel={rule: {variant: round(summary["mean_metrics"][f"novel/{rule}/{variant}/accuracy"], 4)
                                        for variant in r4.VARIANTS} for rule in r4.TRANSFER}),
                     ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
