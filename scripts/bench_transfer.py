"""Cold, sequential premise edits on disjoint composition families."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch

from adhara_core.audit import cold_subprocess_eval
from adhara_core.config import EOS_ID, SRGConfig
from adhara_core.device_utils import resolve_device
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
    zero_writable(clean)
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


def compositional_families(seed: int, edits: int) -> tuple[list[Family], list[Family]]:
    """Independent opaque names, random bindings and a fixed counterfactual cycle."""
    if not 1 <= edits <= 100:
        raise ValueError("edits must be between 1 and 100")
    rng = random.Random(seed)
    count = 48 + max(35, edits + 10)
    names = []
    seen = set()
    while len(names) < 3 * count:
        word = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=6))
        if word not in seen and "use" not in word and "enter" not in word:
            seen.add(word)
            names.append(word)
    people = names[:count]
    badges = names[count:2 * count]
    gates = names[2 * count:]
    rng.shuffle(badges)
    rng.shuffle(gates)
    families = [Family(x, b, g, None) for x, b, g in zip(people, badges, gates)]
    training, held = families[:48], families[48:]
    order = list(range(len(held)))
    rng.shuffle(order)
    successor = dict(zip(order, order[1:] + order[:1]))
    return training, [
        Family(f.person, f.badge, f.gate, held[successor[i]].gate if i < edits else None)
        for i, f in enumerate(held)
    ]


def pretraining_pairs(training: list[Family], held: list[Family]) -> tuple[list, list]:
    atoms, compositions = [], []
    for f in training + held:
        atoms.extend(f.premises())
        atoms.extend([
            (f"What pass does {f.person} have?", f.badge),
            (f"Which gate takes a {f.badge} pass?", f.gate),
        ])
    for f in training:
        compositions.extend([
            (f.probes()["inference"], f.gate),
            (f"Where can {f.person} enter?", f.gate),
            (f"Which gate should {f.person} enter?", f.gate),
            (f"Where can {f.person} go?", f.gate),
        ])
    return atoms, compositions


def encode_pair(tok, pair):
    question, answer = pair
    return tok.encode_chat_turn(question), tok.encode(answer, allow_special=False) + [EOS_ID]


def zero_writable(model):
    with torch.no_grad():
        for page in model.unit_pool.pages:
            if not page.writable_mask.any():
                continue
            for param in (page.k_in, page.U, page.G, page.V, page.E):
                param[page.writable_mask] = 0


def align_sources(model, x, y, atom_count, steps):
    """Distinguish examples within each task by contrast over answer-equivalent paraphrases."""
    optimizer = torch.optim.AdamW([model.tok_emb.weight, *model.aligned.salience.parameters()], lr=0.004)
    rows = torch.arange(len(y), device=x.device)
    ends = (y != -100).long().argmax(-1)
    labels = y[rows, ends]
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        tokens = torch.nn.functional.normalize(model.tok_emb(x), dim=-1)
        scores = model.aligned.salience(tokens * model.d_model ** 0.5).squeeze(-1)
        scores = scores.masked_fill(torch.arange(x.shape[1], device=x.device) > ends[:, None], -torch.inf)
        source = torch.nn.functional.normalize((scores.softmax(-1).unsqueeze(-1) * tokens).sum(1), dim=-1)
        loss = 0
        for sl in (slice(None, atom_count), slice(atom_count, None)):
            pos = labels[sl, None] == labels[None, sl]
            sim = source[sl] @ source[sl].T
            loss = loss + (1 - sim[pos]).mean() + sim[~pos].square().mean()
        loss = loss - (0.2 if step > steps // 2 else 0.01) * scores.log_softmax(-1).amax(-1).mean()
        loss.backward()
        optimizer.step()
    model.tok_emb.requires_grad_(False)
    model.aligned.salience.requires_grad_(False)


def fit(args, training, held):
    atoms, compositions = pretraining_pairs(training, held)
    pairs = atoms + compositions
    # v1 scanner keeps spaces separate, so a word has the same encoding in
    # questions and answers. BPE sees neither blind prompts nor corrections.
    tok = ByteBPETokenizer.train_from_texts(
        [s for pair in pairs for s in pair], vocab_size=4096, min_frequency=1, regex_version="v1",
    )
    torch.manual_seed(args.seed)
    aligned = args.variant == "aligned"
    overrides = dict(aligned_routing=True, d_routing=128, page_size=64, n_steps=2,
                     revisit_damping=0.0, top_k_units=6) if aligned else dict(n_steps=4)
    cfg = SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size, max_pages=12, **overrides)
    device = resolve_device(args.device)
    model = AdharaSRG(cfg).to(device)
    zero_writable(model)
    prompts, labels = zip(*(encode_pair(tok, pair) for pair in pairs))
    width = max(len(q) + len(a) - 1 for q, a in zip(prompts, labels))
    x = torch.zeros(len(pairs), width, dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, (q, a) in enumerate(zip(prompts, labels)):
        x[i, :len(q) + len(a) - 1] = torch.tensor(q + a[:-1])
        y[i, len(q) - 1:len(q) - 1 + len(a)] = torch.tensor(a)
    x, y = x.to(device), y.to(device)
    if aligned:
        align_sources(model, x, y, len(atoms), min(80, args.steps // 5))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002 if aligned else 0.003, weight_decay=0.01)
    rng = torch.Generator().manual_seed(args.seed)
    log = []
    for step in range(args.steps):
        warmup = step < args.steps // 2
        if aligned and step == args.steps // 2:
            model.requires_grad_(False)
            model.aligned.depth.requires_grad_(True)
            model.aligned.read.requires_grad_(True)
            opt = torch.optim.AdamW([*model.aligned.depth.parameters(), *model.aligned.read.parameters()], lr=0.01)
        count = len(atoms) if warmup else len(pairs)
        idx = torch.randint(count, (16,), generator=rng).to(x.device)
        opt.zero_grad(set_to_none=True)
        out = model(x[idx], targets=y[idx], update_stats=False, return_hidden=aligned)
        loss = out["loss"]
        if aligned and warmup:
            end = (y[idx] != -100).long().argmax(-1)
            rows = torch.arange(len(idx), device=x.device)
            emitted = out["emissions"][rows, end, 0]
            target = model.tok_emb(y[idx][rows, end])
            eos = y[idx] == EOS_ID
            residual = model._compute_logits(out["hidden"][eos]).float()
            loss = torch.nn.functional.cross_entropy(residual, y[idx][eos])
            loss = loss + 4 * (1 - torch.nn.functional.cosine_similarity(emitted, target)).mean()
        if aligned:
            # Only examples with supervision receive depth labels. A training
            # composition uses two applications of the learned atomic map.
            pos = y[idx] != -100
            depth = 1 + (idx >= len(atoms)).long()
            best = depth[:, None].expand_as(pos)[pos].masked_fill(y[idx][pos] == EOS_ID, 0)
            loss = loss + 4 * torch.nn.functional.nll_loss(out["depth_weights"][pos].clamp_min(1e-8).log(), best)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0 or step + 1 == args.steps:
            log.append([step + 1, float(loss.detach())])
            print(args.seed, log[-1], file=sys.stderr, flush=True)
    model.zero_grad(set_to_none=True)
    zero_writable(model)
    return model.requires_grad_(True).eval(), tok, log


def cold_read(directory, prompts, trace):
    # No training process state, feedback files, probe answers or data module.
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "from scripts.transfer_eval import main; main()")
    cmd = [sys.executable, "-I", "-B", "-X", "utf8", "-c", code, _ROOT]
    if trace:
        cmd.append("--trace")
    result = subprocess.run(cmd, input=json.dumps(prompts), cwd=directory,
                            capture_output=True, encoding="utf-8", timeout=300)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def geometry(routes, held, key="inference"):
    """Direct (rows) vs indirect (columns), with a cyclic mismatch control."""
    def stack(kind, field):
        return torch.tensor([routes[f.probes()[kind]][field] for f in held])

    def comparisons(a, b, u, v, locked):
        cos = (a @ b.transpose(-1, -2)).mean(0)
        shared = (u[:, :, None, :, None] == v[:, None, :, None, :]).any(-1)
        # Writable rows may all have the same zero key in a cold checkpoint.
        # Their overlap cannot demonstrate that the two reads share a fact.
        return {
            "cosine": cos.tolist(),
            "shared_fraction": shared.float().mean((0, 3)).tolist(),
            "locked_hits": (shared & locked[:, :, None, :]).sum((0, 3)).tolist(),
            "locked_total_per_direct_step": locked.sum((0, 2)).tolist(),
        }

    a, u = stack("direct", "states"), stack("direct", "units")
    b, v = stack(key, "states"), stack(key, "units")
    locked = stack("direct", "locked")
    return {
        "matched": comparisons(a, b, u, v, locked),
        "mismatched": comparisons(a, b.roll(1, 0), u, v.roll(1, 0), locked),
        "identical_direct_paths": len({tuple(row.flatten().tolist()) for row in u}) == 1,
        "distinct_direct_paths": len({tuple(row.flatten().tolist()) for row in u}),
    }


def accuracy_before(families, replies):
    return {kind: _rate([replies[f.probes()[kind]] == (f.badge if kind == "binding" else f.gate)
                         for f in families]) for kind in families[0].probes()}


def diagnostic(raw, held):
    full, ablated = raw["routes"], raw["zero_E"]["routes"]
    intermediate = {}
    if "emitted" in next(iter(full.values())):
        for key in ("inference", "paraphrase"):
            intermediate[key] = _rate([full[f.probes()[key]]["emitted"][0] == f.badge for f in held])
    return {
        "intermediate_binding": intermediate,
        "zero_feedback": accuracy_before(held, raw["zero_feedback"]) if "zero_feedback" in raw else None,
        "normal": accuracy_before(held, raw["replies"]),
        "zero_E": accuracy_before(held, raw["zero_E"]["replies"]),
        "geometry": {kind: geometry(full, held, kind) for kind in ("inference", "paraphrase", "binding")},
        "geometry_zero_E": geometry(ablated, held),
        "changed_seats": _rate([
            a != b for f in held for q in f.probes().values()
            for step, other in zip(full[q]["units"], ablated[q]["units"]) for a, b in zip(step, other)
        ]),
    }


def active_families(held, n):
    return [f if i < n else Family(f.person, f.badge, f.gate, None) for i, f in enumerate(held)]


def score_round(held, n, before, after, first):
    result = score(active_families(held, n), before, after)
    metrics = result["metrics"]
    for kind in ("direct", "inference", "paraphrase"):
        metrics[f"edited_{kind}"] = metrics[f"edited_{kind}_after"]
    initial = held[0]
    probes = initial.probes()
    kinds = ("direct", "inference", "paraphrase")
    right = {key: after[probes[key]] == initial.new_gate for key in kinds}
    metrics["first_edit_correct"] = right
    metrics["first_edit_retention"] = _rate([
        right[key] for key in kinds[:2] if first[probes[key]] == initial.new_gate
    ])
    metrics["first_edit_both"] = right["direct"] and right["inference"]
    metrics["fixed_control_retention"] = _rate([
        after[q] == f.gate for f in held[-10:] for k, q in f.probes().items()
        if k != "binding" and before[q] == f.gate
    ])
    return result


def execute_track(args, track, model, tok, held, before):
    # This bank only lives in the parent. Include all remaining original
    # premises and past *accepted* edits. Never replay a superseded target.
    bank = {q: a for f in held for q, a in f.premises()} if track == "B" else {}
    updater = OfflineUpdater(steps=args.edit_steps, local_transition=args.update_rule == "local")
    prompts = list(before)
    rounds, first = [], None
    for n, f in enumerate(held[:args.edits], 1):
        q, a = f.edit()
        validation = ([encode_pair(tok, pair) for pair in bank.items() if pair[0] != q]
                      if track == "B" else None)
        report = updater.update(model, [encode_pair(tok, (q, a))], retention_val_pairs=validation)
        if track == "B" and report.accepted:
            bank[q] = a
        zero_writable(model)
        directory = args.out_dir / track / f"round-{n:03}"
        model.save_checkpoint(directory, tok)
        trace = n in (1, 5, 25, args.edits)
        raw = cold_read(directory, prompts, trace)
        answers = raw["replies"]
        if first is None:
            first = answers
        result = score_round(held, n, before, answers, first)
        result.update(round=n, correction=[q, a], update=asdict(report), validation_size=len(validation or []))
        if trace:
            result["geometry"] = geometry(raw["routes"], held)
            if "zero_feedback" in raw:
                result["zero_feedback_metrics"] = score(
                    active_families(held, n), before, raw["zero_feedback"],
                )["metrics"]
            result["zero_E_metrics"] = score(active_families(held, n), before, raw["zero_E"]["replies"])["metrics"]
            result["trace"] = raw
        rounds.append(result)
        print(args.seed, track, n, report.reason,
              [result["metrics"][key]["hits"] for key in ("edited_direct", "edited_inference",
                                                          "edited_paraphrase", "control_retention")],
              file=sys.stderr, flush=True)
    return {"track": track, "rounds": rounds, "accepted": sum(r["update"]["accepted"] for r in rounds),
            "final_params": model.parameter_report()}


def compositional_run(args):
    training, held = compositional_families(args.seed, args.edits)
    model, tok, log = fit(args, training, held)
    directory = args.out_dir / "before"
    model.save_checkpoint(directory, tok)
    prompts = [q for f in held for q in f.probes().values()]
    raw = cold_read(directory, prompts, True)
    diag = diagnostic(raw, held)
    metrics = {f"heldout_{k}_before": v for k, v in diag["normal"].items()}
    passed = all(diag["normal"][key]["rate"] >= 0.8 for key in ("inference", "paraphrase"))
    result = {
        "protocol": args.protocol, "variant": args.variant, "update_rule": args.update_rule,
        "seed": args.seed, "steps": args.steps, "edit_steps": args.edit_steps, "edits": args.edits,
        "config": model.config.to_dict(), "device": str(model.tok_emb.weight.device),
        "torch": torch.__version__, "threads": args.threads,
        "alignment_steps": min(80, args.steps // 5) if model.aligned is not None else 0,
        "initial_params": model.parameter_report(),
        "evaluation": "fresh CPU process each round, zero writable rows, exact greedy strings, max 10 tokens",
        "training": [asdict(f) for f in training], "heldout": [asdict(f) for f in held],
        "loss_log": log, "before": raw, "diagnostic": diag, "metrics": metrics,
        "gate": {"threshold": 0.8, "passed": passed}, "tracks": {},
    }
    print(args.seed, metrics, "gate", passed, file=sys.stderr, flush=True)
    if passed:
        rules = ["local", "sse"] if args.update_rule == "both" else [args.update_rule]
        for rule in rules:
            options = copy.copy(args)
            options.update_rule = rule
            reference = rule == "sse" and len(rules) > 1
            if reference:
                options.out_dir = args.out_dir / "sse"
                result["sse_cpu"] = {}
            for track in (["A", "B"] if args.track == "both" else [args.track]):
                torch.manual_seed(args.seed)
                initial = copy.deepcopy(model)
                if reference:
                    initial.cpu()
                tracks = result["sse_cpu" if reference else "tracks"]
                tracks[track] = execute_track(options, track, initial, tok, held, raw["replies"])
    return result


def run(args: argparse.Namespace) -> dict:
    if getattr(args, "protocol", None) == "multi_rel_v3":
        from scripts.multi_rel import run_multi
        return run_multi(args, cold_read)
    if getattr(args, "protocol", "premises_only_v1") == "compositional_v2":
        return compositional_run(args)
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
    parser.add_argument("--protocol", choices=["premises_only_v1", "compositional_v2", "multi_rel_v3"],
                        help="Defaults to multi_rel_v3 unless a legacy --mode is given")
    parser.add_argument("--meta-steps", type=int, default=100)
    parser.add_argument("--precondition", nargs="?", const="all", choices=("all", "disjoint"),
                        help="Estimate using only training families (legacy all spelling also excludes held-out prompts)")
    parser.add_argument("--reuse-fit", type=Path, help="Reuse a multi_rel_v3 writer checkpoint and its training manifest")
    parser.add_argument("--skip-service", action="store_true", help="Skip duplicate writer checks when replaying a second track")
    parser.add_argument("--edits", type=int, default=25)
    parser.add_argument("--track", choices=["A", "B", "both"], default="both")
    parser.add_argument("--variant", choices=["baseline", "aligned"], help="v2 only, defaults to aligned")
    parser.add_argument("--update-rule", choices=["local", "sse", "both"], default="local",
                        help="both adds a CPU SSE reference from the exact same starting weights")
    parser.add_argument("--mode", choices=["single-edit", "multi-edit"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--edit-steps", type=int, default=60)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    args.protocol = args.protocol or ("premises_only_v1" if args.mode else "multi_rel_v3")
    v2 = args.protocol == "compositional_v2"
    v3 = args.protocol == "multi_rel_v3"
    if args.precondition and not v3:
        parser.error("--precondition is for multi_rel_v3")
    if args.mode and (v2 or v3):
        parser.error("--mode is for premises_only_v1, use --edits for later protocols")
    if v3 and (args.variant is not None or args.update_rule != "local" or args.meta_steps < 1):
        parser.error("multi_rel_v3 uses contextual routing, local updates and positive --meta-steps")
    if v2 and args.variant is None:
        args.variant = "aligned"
    args.mode = args.mode or "single-edit"
    if args.steps is None:
        args.steps = 360 if v3 else (800 if v2 else 180)
    if not 1 <= args.edits <= 100:
        parser.error("--edits must be between 1 and 100")
    if min(args.steps, args.edit_steps, args.threads) < 1:
        parser.error("step and thread counts must be positive")
    torch.set_num_threads(args.threads)
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(args.threads)
    name = (f"{args.protocol}-{args.variant}-{args.update_rule}-{args.seed}-{args.edits}-{args.track}"
            if v2 else f"{args.mode}-{args.seed}")
    if v3:
        name = f"{args.protocol}-{args.seed}-{args.edits}-{args.track}" + ("-metric" if args.precondition else "")
        if args.precondition == "disjoint":
            name += "-disjoint"
    args.out_dir = args.out_dir or Path("work/transfer") / name
    if args.reuse_fit is not None and args.out_dir.resolve() == args.reuse_fit.resolve():
        parser.error("--reuse-fit needs a separate output directory to preserve the original report")
    report = run(args)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (args.out_dir / "report.json").write_text(payload + "\n", encoding="utf-8")
    if v3:
        print(json.dumps({"path": str(args.out_dir / "report.json"), "before": report["metrics"],
                          "final": {t: x["stream"][-1]["metrics"] for t, x in report["tracks"].items()}}))
    elif v2:
        summary = {"metrics": report["metrics"], "gate": report["gate"], "path": str(args.out_dir / "report.json")}
        for group in ("tracks", "sse_cpu"):
            if group in report:
                summary[group] = {k: v["rounds"][-1]["metrics"] for k, v in report[group].items()}
        print(json.dumps(summary, allow_nan=False))
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
