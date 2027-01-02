"""Surprise-forged units: Eden's concept forging applied to Adhara split expansion.

Eden forges a concept only from SURPRISING experience -- an unremarkable
transition is already explained and gives no reason to become structure -- and
anchors the new key on the signature of the surprising situation (doc section
15, models/concepts.py). Adhara grows its unit pool by Subspace Split
Expansion: a busy parent is cloned and its routing key is bisected along its
input-variance axis.

Here the same split is driven by three parent-selection rules at a fixed,
identical growth schedule:

    none          no growth
    variance      Adhara's own rule: parents by 10 * variance_ema + usage_ema,
                  split along the Oja variance axis
    surprise      Eden's rule: parents by accumulated surprise of the answer
                  tokens they routed, split toward the surprise-weighted
                  routing state (the signature of the surprising situation)
    surprise_axis the same parents, split along Adhara's variance axis: this
                  separates WHICH unit is split from ALONG WHICH direction
    random        a seeded random parent set of the same size (matched control)

Surprise is continuous and relative, as Eden learned to make it: the token
loss divided by a running mean of itself (seeded from the first batch), minus
one, floored at zero. It is accumulated per unit with decay. Every arm pays
for the trace, the statistics and the optimizer rebuild, so the arms differ
only in which units are split and along which direction.
Run with ``python -B -m scripts.bench_gwt_forge``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from adhara_core import AdharaSRG
from scripts import gwt_abstract_common as common
from scripts.bench_gwt_replay import digest_file, write_json


ARMS = ("none", "variance", "surprise", "surprise_axis", "random")
RULED = ("swap", "rev", "same", "low")
OPEN = ("low", "same")
GROWING = ("variance", "surprise", "surprise_axis", "random")
PARENT_LOCK = 0.35  # the default of grow_page
POOL = dict(page_size=8, init_pages=1, max_pages=8, top_k_units=3, unit_rank=8)
METRICS = ("accuracy", "answer_nll")


class SurpriseTracker:
    """Per-unit decayed surprise mass, hit mass and surprise-weighted routing signature."""

    def __init__(self, model, *, rho=0.98, beta=0.1, alpha=0.05):
        pool = model.unit_pool
        self.rho, self.beta, self.alpha = rho, beta, alpha
        self.acc = torch.zeros(pool.total_slots)
        self.hits = torch.zeros(pool.total_slots)
        self.sig = torch.zeros(pool.total_slots, pool.d_routing)
        self.ema: float | None = None

    def _resize(self, total: int) -> None:
        extra = total - self.acc.numel()
        if extra > 0:
            self.acc = torch.cat([self.acc, torch.zeros(extra)])
            self.hits = torch.cat([self.hits, torch.zeros(extra)])
            self.sig = torch.cat([self.sig, torch.zeros(extra, self.sig.shape[1])])

    @torch.no_grad()
    def observe(self, out: dict, y: torch.Tensor) -> None:
        targets = y.cpu()
        mask = targets != -100
        ce = F.cross_entropy(out["logits"].detach().float().transpose(1, 2), y, ignore_index=-100,
                             reduction="none").cpu()
        mean_ce = float(ce[mask].mean())
        self.ema = mean_ce if self.ema is None else (1 - self.alpha) * self.ema + self.alpha * mean_ce
        surprise = ((ce / self.ema - 1.0).clamp(min=0.0) * mask).reshape(-1)
        ids = out["trace"]["unit_tensor"]            # (n_steps, B, T, k), on CPU
        n_steps, k = ids.shape[0], ids.shape[-1]
        self._resize(int(ids.max()) + 1)
        flat = ids.permute(1, 2, 0, 3).reshape(-1, n_steps * k)
        weight = (surprise[:, None] / (n_steps * k)).expand(-1, n_steps * k).reshape(-1)
        ones = (mask.reshape(-1)[:, None].float() / (n_steps * k)).expand(-1, n_steps * k).reshape(-1)
        index = flat.reshape(-1)
        self.acc = self.rho * self.acc + torch.zeros_like(self.acc).index_add_(0, index, weight)
        self.hits = self.rho * self.hits + torch.zeros_like(self.hits).index_add_(0, index, ones)
        route = out["routing_state"].detach().float().cpu().reshape(-1, self.sig.shape[1])
        last = ids[-1].reshape(-1, k)
        w = (surprise[:, None] / k).expand(-1, k).reshape(-1)
        mass = torch.zeros_like(self.hits).index_add_(0, last.reshape(-1), w)
        vec = torch.zeros_like(self.sig).index_add_(
            0, last.reshape(-1), route.repeat_interleave(k, dim=0) * w[:, None])
        live = mass > 0
        self.sig[live] = (1 - self.beta) * self.sig[live] + self.beta * (vec[live] / mass[live][:, None])


def eligible_parents(model) -> list[int]:
    """The same parents grow_page may split: active, locked against writes, unpaired."""
    pool = model.unit_pool
    out = []
    for p_idx, page in enumerate(pool.pages):
        if page.is_int8_frozen:
            continue
        for l_idx in range(pool.page_size):
            if not bool(page.active_mask[l_idx].item()):
                continue
            if bool(page.writable_mask[l_idx].item()):
                continue
            if int(page.paired_global_id[l_idx].item()) >= 0:
                continue
            out.append(p_idx * pool.page_size + l_idx)
    return out


def rankings(model, tracker: SurpriseTracker, parents: list[int]) -> dict[str, list[int]]:
    pool = model.unit_pool
    variance, surprise = [], []
    for gid in parents:
        page = pool.pages[gid // pool.page_size]
        local = gid % pool.page_size
        variance.append((10.0 * float(page.variance_ema[local]) + float(page.usage_ema[local]), gid))
        surprise.append((float(tracker.acc[gid]), gid))
    return dict(variance=[gid for _, gid in sorted(variance, key=lambda item: (-item[0], item[1]))],
                surprise=[gid for _, gid in sorted(surprise, key=lambda item: (-item[0], item[1]))])


def grow(arm, model, opt, tracker, args, seed, step) -> tuple[dict, object]:
    pool = model.unit_pool
    parents = eligible_parents(model)
    ranked = rankings(model, tracker, parents)
    count = min(args.n_split, len(parents))
    event = dict(step=step, arm=arm, eligible=len(parents), active_before=pool.active_unit_count(),
                 top_variance=ranked["variance"][:count], top_surprise=ranked["surprise"][:count],
                 surprise_mass={str(g): float(tracker.acc[g]) for g in parents})
    if arm == "none" or count == 0:
        pairs = []
    elif arm == "variance":
        pairs = pool.grow_page(n_split=args.n_split, increment_parent_lock=PARENT_LOCK)["pairs"]
    elif arm in ("surprise", "surprise_axis"):
        chosen = ranked["surprise"][:count]
        steer = (
            {g: tracker.sig[g] for g in chosen if float(tracker.sig[g].norm().item()) > 1e-5}
            if arm == "surprise"
            else None
        )
        pairs = pool.split_expand(chosen, steer_direction=(steer or None), increment_parent_lock=PARENT_LOCK)
    else:
        chosen = random.Random(f"{seed}/{step}").sample(parents, count)
        pairs = pool.split_expand(chosen, increment_parent_lock=PARENT_LOCK)
    event.update(parents=[parent for parent, _ in pairs], children=[child for _, child in pairs],
                 active_after=pool.active_unit_count(), num_pages=pool.num_pages,
                 total_params=model.parameter_report()["total_params"])
    rebuilt = common.sync_optimizer_after_expansion(opt, model, device=model.tok_emb.weight.device,
                                                    lr=args.lr, weight_decay=args.weight_decay)
    return event, rebuilt


def make_hook(arm, tracker, args, seed, events: list[dict]):
    schedule = set(args.growth_steps)

    def hook(step, model, opt, out, batch, x, y):
        tracker.observe(out, y)
        if step + 1 in schedule:
            event, rebuilt = grow(arm, model, opt, tracker, args, seed, step + 1)
            events.append(event)
            return rebuilt
        return None
    return hook


def flat_metrics(evaluation: dict) -> dict:
    """One scalar per split/rule cell plus the composites, from an evaluation report."""
    groups = evaluation["groups"]
    flat = {}
    for key, value in groups.items():
        if isinstance(value, dict):
            for metric in METRICS:
                if metric in value:
                    flat[f"{key}/{metric}"] = value[metric]
    for split in common.SPLITS:
        for metric in METRICS:
            if all(f"{split}/{rule}" in groups for rule in RULED):
                flat[f"{split}_ruled_{metric}"] = statistics.mean(groups[f"{split}/{rule}"][metric] for rule in RULED)
            if all(f"{split}/{rule}" in groups for rule in OPEN):
                flat[f"{split}_open_{metric}"] = statistics.mean(groups[f"{split}/{rule}"][metric] for rule in OPEN)
    return flat


def cold_check(checkpoint, rows_path, expected, output, args):
    command = [sys.executable, "-B", "-m", "scripts.bench_gwt_forge", "--cold-eval", str(checkpoint),
               "--eval-rows", str(rows_path), "--cold-output", str(output), "--threads", str(args.threads),
               "--device", args.device]
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[1])
    actual = json.loads(output.read_text(encoding="utf-8"))
    if actual["pid"] == os.getpid():
        raise AssertionError("cold evaluation did not use an independent process")
    worst = 0.0
    for warm, cold in zip(expected["answers"], actual["evaluation"]["answers"], strict=True):
        if warm["query"] != cold["query"] or warm["reply"] != cold["reply"] or warm["correct"] != cold["correct"]:
            raise AssertionError("cold greedy generation changed")
        delta = abs(warm["answer_nll"] - cold["answer_nll"])
        if not math.isfinite(delta) or delta > 1e-6 + 1e-6 * abs(warm["answer_nll"]):
            raise AssertionError("cold answer loss exceeded the declared tolerance")
        worst = max(worst, delta)
    return dict(pid=actual["pid"], max_abs_nll=worst, replies_equal=True, tolerance="1e-6 + 1e-6 * abs(warm_nll)")


def run_seed(seed: int, args, root: Path) -> dict:
    started = time.perf_counter()
    torch.manual_seed(seed)
    data = common.curriculum(seed)
    train_rows = data["rows"]["train"]
    tok = common.train_tokenizer(train_rows)
    width = common.pack_rows(tok, train_rows)[0].size(1)
    evals = common.eval_rows(data)
    seed_dir = root / str(seed)
    seed_dir.mkdir()
    eval_path = seed_dir / "eval_rows.json"
    write_json(eval_path, dict(seed=seed, rows=evals))
    write_json(seed_dir / "dataset.json", data)
    base = common.make_model(tok, **POOL).to(args.device)
    arms, trackers, growth = {}, {}, {}
    for arm in ARMS:
        arm_started = time.perf_counter()
        torch.manual_seed(seed + 300)
        model = copy.deepcopy(base)
        tracker = SurpriseTracker(model, rho=args.rho, beta=args.beta, alpha=args.alpha)
        events: list[dict] = []
        history = common.train(model, tok, train_rows, steps=args.steps, batch_size=args.batch_size,
                               lr=args.lr, seed=seed, width=width, hook=make_hook(arm, tracker, args, seed, events),
                               trace=True, update_stats=True, trainer_optimizer=True, weight_decay=args.weight_decay)
        model.eval()
        path = seed_dir / arm
        model.save_checkpoint(path, tok)
        warm = common.evaluate(model, tok, evals, seed=seed, with_candidates=False)
        cold = cold_check(path, eval_path, warm, seed_dir / f"{arm}_cold.json", args)
        hits = tracker.hits / tracker.hits.sum().clamp_min(1e-12)
        mass = tracker.acc / tracker.acc.sum().clamp_min(1e-12)
        top = args.n_split
        arms[arm] = dict(evaluation=warm, cold=cold, budget=history["budget"], loss=history["loss"],
                         growth=events, active_units=model.unit_pool.active_unit_count(),
                         parameters=model.parameter_report(), seconds=time.perf_counter() - arm_started,
                         surprise=dict(baseline_ema=tracker.ema,
                                       top_mass_share=float(mass.sort(descending=True).values[:top].sum()),
                                       top_hit_share=float(hits.sort(descending=True).values[:top].sum()),
                                       corr_mass_hits=_correlation(mass.tolist(), hits.tolist())),
                         checkpoint_sha256={p.name: digest_file(p) for p in sorted(path.iterdir())})
        trackers[arm], growth[arm] = tracker, events
        print(json.dumps(dict(seed=seed, arm=arm, open=flat_metrics(warm).get("combo_open_accuracy"),
                              mix_train=flat_metrics(warm).get("train/mix/accuracy"),
                              active=arms[arm]["active_units"])), flush=True)
        write_json(seed_dir / f"{arm}_report.json", arms[arm])
    budgets = {json.dumps(arms[arm]["budget"], sort_keys=True) for arm in ARMS}
    if len(budgets) != 1:
        raise AssertionError("training budgets differ between arms")
    report = dict(seed=seed, width=width, vocab_size=tok.vocab_size, arms=arms, gates=seed_gates(arms, args),
                  seconds=time.perf_counter() - started)
    write_json(seed_dir / "report.json", report)
    return report


def _correlation(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    ma, mb = statistics.mean(a), statistics.mean(b)
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((x - mb) ** 2 for x in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa > 0 and sb > 0 else None


def seed_gates(arms: dict, args) -> dict:
    out = {}
    for arm in ARMS:
        flat = flat_metrics(arms[arm]["evaluation"])
        out[f"train_learning/{arm}"] = flat["train_ruled_accuracy"] >= 0.8
        out[f"leakage_control/{arm}"] = flat["combo/mix/accuracy"] <= 0.2
    # A fresh child is paired with its parent and cannot be split again until
    # their keys diverge, so later events may find fewer parents than requested.
    # What must hold is that every growing arm added the same number of units.
    active = [arms[arm]["active_units"] for arm in GROWING]
    out["growth_matched"] = len(set(active)) == 1 and active[0] > arms["none"]["active_units"]
    differing = any(sorted(event["top_surprise"]) != sorted(event["top_variance"])
                    for event in arms["surprise"]["growth"])
    out["criteria_differ"] = differing
    return out


def paired(reports: list[dict], arm: str, control: str) -> dict:
    out = {}
    for key in sorted(flat_metrics(reports[0]["arms"][arm]["evaluation"])):
        out[key] = common.summarize([flat_metrics(r["arms"][arm]["evaluation"])[key]
                                     - flat_metrics(r["arms"][control]["evaluation"])[key] for r in reports])
    return out


def aggregate(reports: list[dict]) -> dict:
    means = {arm: {key: statistics.mean(flat_metrics(r["arms"][arm]["evaluation"])[key] for r in reports)
                   for key in flat_metrics(reports[0]["arms"][arm]["evaluation"])} for arm in ARMS}
    keys = ("combo_open_accuracy", "combo_open_answer_nll", "train/mix/accuracy", "train_ruled_accuracy",
            "combo_ruled_accuracy", "combo_ruled_answer_nll")
    return dict(
        n_seeds=len(reports), seeds=[r["seed"] for r in reports], mean_metrics=means,
        primary=dict(surprise_minus_random={k: paired(reports, "surprise", "random")[k] for k in keys},
                     surprise_minus_variance={k: paired(reports, "surprise", "variance")[k] for k in keys},
                     surprise_minus_surprise_axis={k: paired(reports, "surprise", "surprise_axis")[k] for k in keys},
                     surprise_axis_minus_random={k: paired(reports, "surprise_axis", "random")[k] for k in keys},
                     variance_minus_none={k: paired(reports, "variance", "none")[k] for k in keys},
                     random_minus_none={k: paired(reports, "random", "none")[k] for k in keys}),
        full=dict(surprise_minus_random=paired(reports, "surprise", "random"),
                  surprise_minus_variance=paired(reports, "surprise", "variance"),
                  surprise_minus_surprise_axis=paired(reports, "surprise", "surprise_axis"),
                  surprise_axis_minus_random=paired(reports, "surprise_axis", "random"),
                  surprise_axis_minus_variance=paired(reports, "surprise_axis", "variance"),
                  variance_minus_none=paired(reports, "variance", "none"),
                  random_minus_none=paired(reports, "random", "none")),
        surprise_signal={arm: dict(top_mass_share=statistics.mean(r["arms"][arm]["surprise"]["top_mass_share"] for r in reports),
                                   top_hit_share=statistics.mean(r["arms"][arm]["surprise"]["top_hit_share"] for r in reports),
                                   corr_mass_hits=statistics.mean(r["arms"][arm]["surprise"]["corr_mass_hits"] or 0.0 for r in reports))
                         for arm in ARMS},
        gates={name: all(r["gates"][name] for r in reports) for name in reports[0]["gates"]},
        gates_per_seed={name: [r["gates"][name] for r in reports] for name in reports[0]["gates"]},
        independent_units="seeds, not rows or rules",
        limits=["synthetic rule world; the unit pool is eight rank-8 units of a 100k-parameter model",
                "growth adds parameters, so growing arms have more capacity than 'none' by design; "
                "surprise, variance and random are matched in count at every event",
                "surprise is attributed uniformly to the units routed to a token; gates carry no credit",
                "the growth schedule, decay rates and step budget were fixed on development seeds",
                "eight seeds support paired descriptive statistics, not a general claim",
                "not resumable; use a new exclusive output directory after interruption"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[91, 92, 93, 94, 95, 96, 97, 98])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--growth-steps", type=int, nargs="+", default=[500, 1000])
    parser.add_argument("--n-split", type=int, default=4)
    parser.add_argument("--rho", type=float, default=0.98)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=0.05)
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
    common.device_check(parser, args.device)
    if args.cold_eval:
        if not args.eval_rows or not args.cold_output:
            parser.error("cold evaluation requires rows and output")
        model, tok = AdharaSRG.load_checkpoint(args.cold_eval, device=args.device)
        payload = json.loads(args.eval_rows.read_text(encoding="utf-8"))
        write_json(args.cold_output, dict(
            pid=os.getpid(),
            evaluation=common.evaluate(model, tok, payload["rows"], seed=payload["seed"], with_candidates=False)))
        return
    if not args.out:
        parser.error("--out is required")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be nonempty and distinct")
    if min(args.steps, args.batch_size, args.n_split) < 1 or not args.growth_steps:
        parser.error("budgets must be positive")
    if sorted(args.growth_steps) != args.growth_steps or args.growth_steps[-1] >= args.steps:
        parser.error("growth steps must be increasing and strictly inside the step budget")
    if not (0 <= args.rho < 1 and 0 < args.beta <= 1 and 0 < args.alpha <= 1):
        parser.error("require 0 <= rho < 1 and 0 < beta, alpha <= 1")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source_root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve(), source_root / "scripts" / "gwt_abstract_common.py",
             source_root / "scripts" / "bench_gwt_replay.py"]
    paths += sorted((source_root / "adhara_core").glob("*.py"))
    manifest = {str(path.relative_to(source_root)): digest_file(path) for path in paths}
    write_json(root / "plan.json", dict(
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        train_pid=os.getpid(),
        protocol="one initial model per seed; identical growth schedule; parent rule is the only difference",
        source_manifest=manifest, pool=POOL,
        primary="combo accuracy on the unsaturated rules: surprise minus random, then surprise minus variance; "
                "surprise_axis splits the effect into parent choice and split direction",
        environment=dict(python=sys.version, executable=sys.executable, torch=torch.__version__,
                         device=args.device, threads=args.threads, pid=os.getpid())))
    reports = [run_seed(seed, args, root) for seed in args.seeds]
    unchanged = all(digest_file(source_root / name) == value for name, value in manifest.items())
    if not unchanged:
        raise RuntimeError("source changed during experiment; do not interpret the run")
    summary = aggregate(reports)
    summary.update(source_unchanged=unchanged, source_manifest=manifest)
    write_json(root / "summary.json", summary)
    print(json.dumps(dict(seeds=summary["seeds"], gates=summary["gates"],
                          surprise_minus_random=summary["primary"]["surprise_minus_random"]["combo_open_accuracy"]),
                     ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
