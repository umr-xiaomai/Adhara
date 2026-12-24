"""Small paired SRG rehearsal experiment inspired by Eden/GWT.

Supervised synthetic associations, not natural-language pretraining or an RL
trajectory replay. Holdout prompts never cross the optimizer or priority boundary.
Run with ``python -B -m scripts.bench_gwt_replay --out work/gwt_trial``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from adhara_core import AdharaSRG, ByteBPETokenizer, EOS_ID, SRGConfig
from adhara_core.replay import ErrorReplayMemory


ARMS = ("no_replay", "uniform", "priority", "shuffled")


def curriculum(seed: int) -> dict[str, list[dict]]:
    """Same known entities; final punctuation is the weak held-out paraphrase.

    This deliberately easy diagnostic tests retention, not novel-entity reasoning.
    All labels are confined to the supervised trainer and external scorer.
    """
    rng = random.Random(seed)
    names = ("nava", "telu", "mori", "paku", "sena", "daro", "luma", "veki")
    colors = ("red", "blue", "gold", "green")
    result = {"old": [], "new": [], "anchor": [], "test": []}
    for task, topic in (("old", "Room"), ("new", "Box"), ("anchor", "Mark")):
        labels = list(colors) * 2
        rng.shuffle(labels)
        for name, answer in zip(names, labels):
            for suffix in (".", "?"):
                result[task].append(dict(task=task, query=f"{topic}: {name}{suffix}", answer=answer))
            result["test"].append(dict(task=task, query=f"{topic}: {name}!", answer=answer))
    training = {row["query"] for task in ("old", "new", "anchor") for row in result[task]}
    assert not training.intersection(row["query"] for row in result["test"])
    return result


def pack(tok, rows: list[dict], width: int | None = None):
    encoded = [(tok.encode_chat_turn(row["query"]),
                tok.encode(row["answer"], allow_special=False) + [EOS_ID]) for row in rows]
    needed = max(len(q) + len(a) - 1 for q, a in encoded)
    width = needed if width is None else width
    if needed > width:
        raise ValueError("training example exceeds the predeclared padded width")
    x = torch.zeros((len(rows), width), dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, (q, a) in enumerate(encoded):
        x[i, :len(q) + len(a) - 1] = torch.tensor(q + a[:-1])
        y[i, len(q) - 1:len(q) + len(a) - 1] = torch.tensor(a)
    return x, y


def make_model(tok):
    cfg = SRGConfig.from_preset(
        "tiny", vocab_size=tok.vocab_size, d_model=48, d_routing=16, d_kv_latent=16,
        unit_rank=4, residual_ff_dim=32, n_steps=2, max_steps=2,
        n_attn_ops=1, n_delta_ops=1, attn_heads=2, delta_heads=2,
        delta_chunk_size=8, top_k_seq_ops=2, page_size=16, init_pages=1,
        max_pages=1, writable_slots=2, top_k_units=3, top_k_writable=0,
        write_slots=2, write_slot_dim=8, write_top_k=1, max_seq_len=64,
        z_loss_weight=0.0,
    )
    model = AdharaSRG(cfg)
    # No online write, session state, label lookup or historical text in inference.
    with torch.no_grad():
        for page in model.unit_pool.pages:
            for weight in (page.k_in, page.U, page.G, page.V, page.E):
                weight[page.writable_mask] = 0
    return model


def state_signature(model):
    signature = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        signature.update(name.encode())
        signature.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return signature.hexdigest()


@torch.no_grad()
def row_errors(model, tok, rows):
    model.eval()
    x, y = pack(tok, rows)
    device = model.tok_emb.weight.device
    x, y = x.to(device), y.to(device)
    logits = model(x, update_stats=False)["logits"].float()
    loss = F.cross_entropy(logits.transpose(1, 2), y, ignore_index=-100, reduction="none")
    errors = loss.sum(1) / (y != -100).sum(1)
    if not torch.isfinite(errors).all():
        raise FloatingPointError("nonfinite training-probe or evaluation loss")
    return errors.tolist(), int(x.numel())


@torch.no_grad()
def evaluate(model, tok, rows):
    """History-free greedy generation; labels only enter this external scorer."""
    initial_state = state_signature(model)
    errors, _ = row_errors(model, tok, rows)
    answers = []
    for row, error in zip(rows, errors):
        ids = model.generate(tok.encode_chat_turn(row["query"]), temperature=0,
                             max_new_tokens=8,
                             use_cache=True)
        reply = tok.decode(ids, skip_special=True)
        answers.append(dict(**row, reply=reply, answer_nll=error,
                            correct=reply == row["answer"]))
    groups = {}
    for task in ("old", "new", "anchor"):
        subset = [row for row in answers if row["task"] == task]
        if subset:
            groups[task] = dict(hits=sum(row["correct"] for row in subset), total=len(subset),
                                accuracy=statistics.mean(row["correct"] for row in subset),
                                answer_nll=statistics.mean(row["answer_nll"] for row in subset))
    if initial_state != state_signature(model):
        raise AssertionError("evaluation mutated parameters or routing buffers")
    return dict(groups=groups, answers=answers, online_write=False, session_state=False,
                state_unchanged=True)


def train_step(model, tok, rows, opt, width):
    model.train()
    x, y = pack(tok, rows, width)
    device = model.tok_emb.weight.device
    x, y = x.to(device), y.to(device)
    opt.zero_grad(set_to_none=True)
    loss = model(x, targets=y, update_stats=False)["ce_loss"]
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return dict(loss=float(loss.detach()), positions=int(x.numel()),
                supervised_tokens=int((y != -100).sum()))


def draw(weights, count, rng):
    """Use a fixed cycle-level priority permutation, sampling without replacement."""
    pool = dict(weights)
    selected = []
    for _ in range(count):
        item = rng.choices(list(pool), weights=list(pool.values()), k=1)[0]
        selected.append(item)
        del pool[item]
    return selected


def admit_seen_old(seen_indices, old_count, capacity, seed):
    eligible = sorted(index for index in seen_indices if index < old_count)
    if len(eligible) < capacity:
        raise ValueError("foundation did not experience enough old rows for the requested memory")
    return random.Random(seed).sample(eligible, capacity)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cold_check(checkpoint, rows_path, expected, output, threads, device):
    command = [sys.executable, "-B", "-m", "scripts.bench_gwt_replay", "--cold-eval",
               str(checkpoint), "--eval-rows", str(rows_path), "--cold-output", str(output),
               "--threads", str(threads), "--device", device]
    # Inherit stdio rather than opening capture pipes on Windows.
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[1])
    actual = json.loads(output.read_text(encoding="utf-8"))
    if actual["pid"] == os.getpid():
        raise AssertionError("cold evaluation did not use an independent process")
    deviations = []
    for warm, cold in zip(expected["answers"], actual["evaluation"]["answers"], strict=True):
        if warm["query"] != cold["query"] or warm["reply"] != cold["reply"]:
            raise AssertionError("cold greedy generation changed")
        delta = abs(warm["answer_nll"] - cold["answer_nll"])
        deviations.append(delta)
        if not math.isfinite(delta) or delta > 1e-6 + 1e-6 * abs(warm["answer_nll"]):
            raise AssertionError("cold answer loss exceeded the declared numerical tolerance")
    return dict(pid=actual["pid"], max_abs_nll=max(deviations),
                replies_equal=True, tolerance="1e-6 + 1e-6 * abs(warm_nll)")


def run_seed(seed, args, root):
    started = time.perf_counter()
    torch.manual_seed(seed)
    data = curriculum(seed)
    train_rows = data["old"] + data["new"] + data["anchor"]
    tok = ByteBPETokenizer.train_from_texts(
        [text for row in train_rows for text in (row["query"], row["answer"])],
        vocab_size=320, min_frequency=1, regex_version="v2",
    )
    # Train-only length calibration, fixed across arms, never truncate silently.
    width = pack(tok, train_rows)[0].size(1)
    model = make_model(tok).to(args.device)
    seed_dir = root / str(seed)
    seed_dir.mkdir()
    write_json(seed_dir / "dataset.json", data)
    eval_path = seed_dir / "eval_rows.json"
    write_json(eval_path, data["test"])
    foundation = data["old"] + data["anchor"]
    rng = random.Random(seed + 100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    fit_history = []
    foundation_budget = Counter()
    seen_indices = set()
    for _ in range(args.foundation_steps):
        indices = rng.sample(range(len(foundation)), args.batch_size)
        seen_indices.update(indices)
        selected = [foundation[index] for index in indices]
        metrics = train_step(model, tok, selected, optimizer, width)
        fit_history.append(metrics.pop("loss"))
        foundation_budget.update(metrics)
    memory_ids = admit_seen_old(seen_indices, len(data["old"]), args.capacity, seed + 150)
    model.zero_grad(set_to_none=True)
    model.eval()
    foundation_path = seed_dir / "foundation"
    model.save_checkpoint(foundation_path, tok)
    before = evaluate(model, tok, data["test"])
    fit = evaluate(model, tok, foundation)
    before_cold = cold_check(foundation_path, eval_path, before,
                             seed_dir / "foundation_cold.json", args.threads, args.device)
    # Fixed FIFO subset admitted in a seeded train-only random order. Never
    # rewrite membership based on priority; all four arms share these exact IDs.
    plan = []
    planner = random.Random(seed + 200)
    for _ in range(args.cycles):
        wake = [planner.sample(range(len(data["new"])), args.batch_size)
                for _ in range(args.wake_steps)]
        sleep_new = [planner.sample(range(len(data["new"])), args.batch_size)
                     for _ in range(args.sleep_steps)]
        plan.append(dict(wake=wake, sleep_new=sleep_new))
    write_json(seed_dir / "schedule.json", dict(memory_ids=memory_ids, cycles=plan))
    results = {}
    for arm in ARMS:
        arm_started = time.perf_counter()
        torch.manual_seed(seed + 300)
        branch = copy.deepcopy(model)
        opt = torch.optim.AdamW(branch.parameters(), lr=args.lr, weight_decay=0.01)
        memory = ErrorReplayMemory(args.capacity, seed=seed + 400, decay=0.8, uniform_mix=0.2)
        initial_errors, initial_probe_positions = row_errors(branch, tok, [data["old"][i] for i in memory_ids])
        for item, error in zip(memory_ids, initial_errors):
            memory.observe(item, error)
        sample_rng = random.Random(seed + 500)
        counts = Counter()
        budget = Counter(probe_positions=initial_probe_positions)
        cycle_logs = []
        losses = []
        for cycle, batches in enumerate(plan):
            for ids in batches["wake"]:
                metrics = train_step(branch, tok, [data["new"][i] for i in ids], opt, width)
                losses.append(metrics.pop("loss"))
                budget.update(metrics)
                budget["new_examples"] += len(ids)
            errors, positions = row_errors(branch, tok, [data["old"][i] for i in memory.ids])
            budget["probe_positions"] += positions
            for item, error in zip(memory.ids, errors):
                memory.observe(item, error)
            weights = memory.probabilities("uniform" if arm == "no_replay" else arm)
            chosen = []
            for new_ids in batches["sleep_new"]:
                # Also draw (and discard) in no_replay, keeping sampler call counts.
                ids = draw(weights, args.batch_size, sample_rng)
                chosen.append(ids)
                rows = [data["new"][i] for i in new_ids] if arm == "no_replay" else [data["old"][i] for i in ids]
                counts.update([] if arm == "no_replay" else ids)
                metrics = train_step(branch, tok, rows, opt, width)
                losses.append(metrics.pop("loss"))
                budget.update(metrics)
                budget["new_examples" if arm == "no_replay" else "old_examples"] += len(rows)
            cycle_logs.append(dict(cycle=cycle + 1, training_probe_nll=errors,
                                   priority=list(weights.items()), selected_old_ids=chosen if arm != "no_replay" else [],
                                   effective_sample_size=1 / sum(p * p for p in weights.values())))
        branch.zero_grad(set_to_none=True)
        branch.eval()
        training_probe_seconds = time.perf_counter() - arm_started
        path = seed_dir / arm
        branch.save_checkpoint(path, tok)
        after = evaluate(branch, tok, data["test"])
        cold = cold_check(path, eval_path, after, seed_dir / f"{arm}_cold.json", args.threads, args.device)
        results[arm] = dict(evaluation=after, cold=cold, budget=dict(budget),
                            training_probe_seconds=training_probe_seconds,
                            losses=losses, cycles=cycle_logs, sample_counts=dict(counts),
                            checkpoint_sha256={p.name: digest_file(p) for p in sorted(path.iterdir())})
        print(json.dumps(dict(seed=seed, arm=arm, metrics=after["groups"], budget=dict(budget))), flush=True)
        write_json(seed_dir / f"{arm}_report.json", results[arm])
    if len({r["budget"]["positions"] for r in results.values()}) != 1:
        raise AssertionError("optimizer token-position budgets differ")
    if len({r["budget"]["probe_positions"] for r in results.values()}) != 1:
        raise AssertionError("training-probe budgets differ")
    result = dict(seed=seed, config=model.config.to_dict(), parameters=model.parameter_report(),
                  width=width, foundation_steps=args.foundation_steps, foundation_loss=fit_history,
                  foundation_seen_indices=sorted(seen_indices),
                  foundation_learning_demonstrated=all(g["accuracy"] >= 0.8 for g in fit["groups"].values()),
                  foundation_budget=dict(foundation_budget), foundation_fit=fit, before=before,
                  foundation_cold=before_cold, arms=results,
                  seconds=time.perf_counter() - started)
    write_json(seed_dir / "report.json", result)
    return result


def aggregate(results):
    summary = {}
    for arm in ARMS:
        tasks = {}
        for task in ("old", "new", "anchor"):
            values = [r["arms"][arm]["evaluation"]["groups"][task] for r in results]
            tasks[task] = {metric: statistics.mean(v[metric] for v in values)
                           for metric in ("accuracy", "answer_nll")}
        summary[arm] = tasks
    paired = {}
    for control in ("uniform", "shuffled", "no_replay"):
        paired[control] = {}
        for task in ("old", "new", "anchor"):
            differences = [r["arms"]["priority"]["evaluation"]["groups"][task]["accuracy"] -
                           r["arms"][control]["evaluation"]["groups"][task]["accuracy"] for r in results]
            paired[control][task] = dict(per_seed=differences, mean=statistics.mean(differences))
    paired_nll = {}
    for control in ("uniform", "shuffled", "no_replay"):
        paired_nll[control] = {}
        for task in ("old", "new", "anchor"):
            differences = [r["arms"]["priority"]["evaluation"]["groups"][task]["answer_nll"] -
                           r["arms"][control]["evaluation"]["groups"][task]["answer_nll"] for r in results]
            paired_nll[control][task] = dict(per_seed=differences, mean=statistics.mean(differences))
    forgetting = {}
    for arm in ARMS:
        differences = [r["arms"][arm]["evaluation"]["groups"]["old"]["answer_nll"] -
                       r["before"]["groups"]["old"]["answer_nll"] for r in results]
        forgetting[arm] = dict(per_seed=differences, mean=statistics.mean(differences))
    return dict(mean_metrics=summary, priority_minus_control_accuracy=paired,
                priority_minus_control_answer_nll=paired_nll, old_nll_forgetting=forgetting,
                foundation_learning_demonstrated=all(r["foundation_learning_demonstrated"] for r in results),
                independent_units="seeds, not examples or cycles", n_seeds=len(results))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    parser.add_argument("--foundation-steps", type=int, default=160)
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--wake-steps", type=int, default=8)
    parser.add_argument("--sleep-steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--capacity", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "xpu"), default="cpu")
    parser.add_argument("--cold-eval", type=Path)
    parser.add_argument("--eval-rows", type=Path)
    parser.add_argument("--cold-output", type=Path)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        parser.error("XPU was requested but is not available in this Python environment")
    if args.cold_eval:
        if not args.eval_rows or not args.cold_output:
            parser.error("cold evaluation requires rows and output")
        model, tok = AdharaSRG.load_checkpoint(args.cold_eval, device=args.device)
        rows = json.loads(args.eval_rows.read_text(encoding="utf-8"))
        write_json(args.cold_output, dict(pid=os.getpid(), evaluation=evaluate(model, tok, rows)))
        return
    if not args.out:
        parser.error("--out is required")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be nonempty and distinct")
    if min(args.foundation_steps, args.cycles, args.wake_steps, args.sleep_steps) < 1:
        parser.error("all training budgets must be positive")
    if not 1 <= args.batch_size < args.capacity <= 16:
        parser.error("require 1 <= batch-size < capacity <= 16; full-memory batches erase the priority contrast")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source_root = Path(__file__).resolve().parents[1]
    paths = sorted((source_root / "adhara_core").glob("*.py"))
    paths += [Path(__file__).resolve()]
    manifest = {str(path.relative_to(source_root)): digest_file(path) for path in paths}
    write_json(root / "source_manifest.json", manifest)
    write_json(root / "plan.json", dict(
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        protocol="paired offline supervised A-to-B rehearsal, fixed schedules, no test-based selection",
        optimizer_boundary="all arms reset AdamW at the same post-foundation boundary",
        limits=["synthetic known-entity punctuation holdout only; not general language capability",
                "three small seeds support descriptive results, not statistical significance",
                "no_replay has equal optimizer positions but more new-task exposure",
                "error probes read memory training rows only; all arms pay the same probe cost",
                "priority uses rank competition, not a transplanted workspace or causal error attribution",
                "not resumable; use a new exclusive output directory after interruption"],
        environment=dict(python=sys.version, executable=sys.executable, torch=torch.__version__,
                         device=args.device, threads=args.threads, pid=os.getpid()),
    ))
    results = [run_seed(seed, args, root) for seed in args.seeds]
    report = aggregate(results)
    report["source_unchanged"] = all(digest_file(source_root / name) == value for name, value in manifest.items())
    if not report["source_unchanged"]:
        raise RuntimeError("source changed during experiment; do not interpret the run")
    write_json(root / "summary.json", report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
