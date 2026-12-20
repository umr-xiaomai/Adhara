"""Multi-relation, multi-token benchmark. All labels stay in the training/scoring process."""

from __future__ import annotations

import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from adhara_core import AdharaSRG, ByteBPETokenizer, SRGConfig, EOS_ID, OfflineUpdater
from adhara_core.device_utils import resolve_device

NAMES = "Maya Luis Anton Leo Tara Nina Ivan Ravi Elise Julia Simon Clara Andre Mina Lara Paul".split()
SURNAMES = "Lin Wells Roy Clark Bell Grant Hale Reed Khan Moon Page Hart Singh Cruz Webb Chen".split()
COLORS = "cobalt blue gold red silver green amber violet white black coral jade copper pink ivory bronze".split()
SYMBOLS = "hawk cedar pine iris eagle lion maple fox palm wolf oak star rose lake hill brook".split()
TIMES = "morning midday late early evening night day noon twilight dawn afternoon dusk weekend summer spring winter".split()
GROUPS = "network storage design product systems testing research platform data service support engineering security finance audit planning".split()
PLACES = "North South East West Central Garden Market River Harbor Forest Summit Valley Lakeside Bay Hillside Park".split()
WINGS = "Tower Hall Wing Plaza Pavilion Annex Station Court Block Lodge Center House Office Arcade Atrium Building".split()
LEADS = "Ada Omar Bruce Sofia Noor Lucas Sara Luca Stella Dan Hana Tom Sam Jane Liam Irina".split()
FAMILIES = "Wu Wood Gomez King Law Abbott Black Ford Quinn Stone Perez Young Liu Moore Scott Price".split()


@dataclass(frozen=True)
class Link:
    person: str
    relation: str
    attribute: str
    result: str
    value: str

    def questions(self):
        return {
            "binding": f"{self.person} has which {self.relation}?",
            "direct": f"{self.attribute} has which {self.result}?",
            "inference": f"{self.person} has which {self.result} through their {self.relation}?",
            "paraphrase": f"{self.person} is assigned what {self.result} through their {self.relation}?",
        }

    def premises(self):
        qs = self.questions()
        return [(qs["binding"], self.attribute), (qs["direct"], self.value)]


def families(seed, edits):
    if not 1 <= edits <= 100:
        raise ValueError("edits outside [1,100]")
    rng = random.Random(seed)
    count = 48 + max(24, (edits + 2) // 3 + 6)

    def paired(first, second, fmt="{} {}"):
        # Draw unique phrases, deliberately reusing each constituent.
        phrases = [fmt.format(a, b) for a in first for b in second]
        return rng.sample(phrases, count)

    persons = paired(NAMES, SURNAMES)
    cols = [
        ("badge", "entrance", paired(COLORS, SYMBOLS, "{} {} badge"), paired(PLACES, WINGS, "{} {} Gate")),
        ("team", "floor", paired(SYMBOLS, GROUPS, "{} {} team"), paired(WINGS, "A B C D E F G H I J K L M N O P".split(), "{} Level {}")),
        ("shift", "supervisor", paired(COLORS, TIMES, "{} {} shift"), paired(LEADS, FAMILIES)),
    ]
    links = [Link(person, rel, attributes[i], key, targets[i])
             for i, person in enumerate(persons) for rel, key, attributes, targets in cols]
    return links[:48 * 3], links[48 * 3:]


def supervision(train, held):
    atomic, composed = [], []
    for item in train + held:
        atomic.extend(item.premises())
        atomic.extend([
            (f"{item.person} is assigned what {item.relation}?", item.attribute),
            (f"{item.attribute} is assigned what {item.result}?", item.value),
        ])
    for item in train:
        composed.extend([
            (item.questions()["inference"], item.value),
            (f"{item.person} is assigned which {item.result} through their {item.relation}?", item.value),
            (f"{item.person} has what {item.result} through their {item.relation}?", item.value),
        ])
    return atomic, composed


def revisions(held, seed, edits):
    rng = random.Random(seed + 501)
    order = list(range(3, len(held), 3))
    rng.shuffle(order)
    subjects = [0] + order
    # Visit a different person on consecutive edits, cycling through roles.
    indices = [p + (j + i) % 3 for j in range(3) for i, p in enumerate(subjects)]
    targets = {}
    for k in range(3):
        group = [i for i in indices if i % 3 == k]
        rng.shuffle(group)
        for i, other in zip(group, group[1:] + group[:1]):
            targets[i] = held[other].value
    # Three distinct replacements for the first key. Keep the final one in
    # the distinct-edit permutation, so the two experiments can be compared.
    alt = [v.value for v in held if v.relation == held[0].relation and v.value not in (targets[0], held[0].value)]
    repeat = [(0, a) for a in rng.sample(alt, 2) + [targets[0]]]
    return repeat, [(i, targets[i]) for i in indices[:edits]]


def pair_ids(tok, q, a):
    return tok.encode_chat_turn(q), tok.encode(a, allow_special=False) + [EOS_ID]


def pack(tok, pairs, device):
    packed = [pair_ids(tok, *p) for p in pairs]
    length = max(len(q) + len(a) - 1 for q, a in packed)
    x = torch.zeros((len(packed), length), dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, (q, a) in enumerate(packed):
        x[i, :len(q) + len(a) - 1] = torch.tensor(q + a[:-1])
        y[i, len(q) - 1:len(q) + len(a) - 1] = torch.tensor(a)
    return x.to(device), y.to(device)


def fit_support(model, tok, pairs, device):
    """Fit a temporary transition with CE on this batch's atomic examples.

    Backpropagating the query CE through the solve trains the address encoder.
    Positions and span targets come only from the ordinary answer mask.
    """
    x, y = pack(tok, pairs, device)
    o = model(x, return_hidden=True, update_stats=False)
    rows = torch.arange(len(x), device=device)
    pos = (y != -100).long().argmax(-1)
    depth = o["depth_weights"][rows, pos]
    address = (o["addresses"][rows, pos] * depth.unsqueeze(-1)).sum(1)
    width = model.contextual.width
    labels = F.pad(y, (0, width), value=-100)[rows[:, None], pos[:, None] + torch.arange(width, device=device)]
    # Differentiable multi-token prediction updates on support examples.
    latent = 0.05 * F.normalize(o["forecast"][rows, pos], dim=-1)
    basis = F.normalize(model.tok_emb.weight, dim=-1)
    for _ in range(3):
        scores = 8 * F.linear(latent, basis)
        ce = F.cross_entropy(scores.flatten(0, 1), labels.flatten(), reduction="sum")
        grad, = torch.autograd.grad(ce, latent, create_graph=True)
        latent = latent - 0.05 * grad
    gram = address @ address.T
    gram.diagonal().add_(0.0005)
    return torch.linalg.solve(gram, latent.flatten(1)).T @ address


def sample_world(train, held, compositions, shuffle, step, steps):
    """Resample both links on training people only, varying the number of simultaneous facts."""
    n = min(len(train), 36 if step < steps * 0.52 else (72 if step < steps * 0.8 else len(train)))
    chosen = shuffle.sample(range(len(train)), n)
    perm = [shuffle.sample(range(k, len(train), 3), len(train) // 3) for k in range(3)]
    world = [(i, perm[i % 3][i // 3], shuffle.choice(train[i % 3::3]).value) for i in chosen]
    support = [(train[j].questions()["direct"], a) for _, j, a in world]
    support += [(train[i].questions()["binding"], train[j].attribute) for i, j, _ in world]
    queries = [(compositions[3 * i + shuffle.randrange(3)][0], a) for i, _, a in world]
    if step >= steps * 0.8:
        support.extend(p for family in held for p in family.premises())
    if len(queries) > 48:
        queries = shuffle.sample(queries, 48)
    return support, queries


def fit(args, train, held):
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    atoms, comps = supervision(train, held)
    pairs = atoms + comps
    tok = ByteBPETokenizer.train_from_texts(
        (s for pair in pairs for s in pair), vocab_size=2048, min_frequency=1, regex_version="v2",
    )
    lengths = [len(tok.encode(v)) for f in train + held for v in (f.person, f.attribute, f.value)]
    if min(lengths) < 2:
        raise ValueError("a phrase was collapsed to a single token")
    cfg = SRGConfig.from_preset(
        "tiny", vocab_size=tok.vocab_size, contextual_routing=True, n_steps=2, d_routing=64,
        top_k_units=6, top_k_seq_ops=2, span_width=4, role_rank=16,
        span_interaction=1.5, z_loss_weight=0, write_gate_threshold=0.5,
    )
    model = AdharaSRG(cfg).to(device)
    # Shared prior on earlier reads, independent of the example.
    with torch.no_grad():
        model.contextual.energy.bias.copy_(-5.0 * torch.arange(cfg.max_steps, device=device))
        # The live slot delta snapshot covers k/V/E only. Blind evaluation
        # mutes U/G as well, so keep their initial features for writer training.
        slots = [(w, page.writable_mask, w[page.writable_mask].clone())
                 for page in model.unit_pool.pages for w in (page.k_in, page.U, page.G, page.V, page.E)]
        clear_slots(model)
    x, y = pack(tok, pairs, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    log = []
    rng = torch.Generator().manual_seed(args.seed)
    shuffle = random.Random(args.seed)
    for step in range(args.steps):
        model.contextual.gain = min(cfg.span_interaction, max(0.0, (step / args.steps - 0.32) * 5))
        idx = torch.randint(len(atoms), (48,), generator=rng).to(device)
        inp, labels = x[idx], y[idx]
        base = None
        if step >= args.steps // 7:
            support, queries = sample_world(train, held, comps, shuffle, step, args.steps)
            base = fit_support(model, tok, support, device)
            inp, labels = pack(tok, queries + shuffle.sample(support, min(24, len(support))), device)
        optimizer.zero_grad(set_to_none=True)
        weights = {"contextual.transition.weight": base} if base is not None else {}
        out = torch.func.functional_call(
            model, weights, (inp,), dict(targets=labels, return_hidden=True, update_stats=False),
        )
        # Auxiliary multi-token prediction at start of each target span.
        positions = (labels != -100).long().argmax(-1)
        batch = torch.arange(len(inp), device=device)
        forecast = out["forecast"][batch, positions]
        future = F.pad(labels, (0, cfg.span_width), value=-100)
        target = future[batch[:, None], positions[:, None] + torch.arange(cfg.span_width, device=device)]
        scores = F.linear(F.normalize(forecast, dim=-1), F.normalize(model.tok_emb.weight, dim=-1))
        aux = F.cross_entropy(5 * scores.flatten(0, 1), target.flatten())
        loss = out["ce_loss"] + aux
        loss.backward()
        if base is not None:
            for group in optimizer.param_groups:
                group["lr"] = 0.0009
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0 or step + 1 == args.steps:
            log.append([step + 1, out["ce_loss"].item(), aux.item()])
            print(args.seed, log[-1], file=sys.stderr, flush=True)
    model.zero_grad(set_to_none=True)
    model.contextual.gain = cfg.span_interaction
    w = fit_support(model, tok, [p for f in train + held for p in f.premises()], device)
    with torch.no_grad():
        model.contextual.transition.weight.copy_(w)
        for param, mask, original in slots:
            param[mask] = original
    return model.eval(), tok, {"losses": log, "phrase_tokens": [min(lengths), max(lengths)],
                               "atomic": len(atoms), "compositions": len(comps)}


def rate(items):
    values = list(items)
    hits = sum(bool(x) for x in values)
    return dict(hits=hits, total=len(values), rate=hits / len(values) if values else None)


@torch.no_grad()
def clear_slots(model):
    model.unit_pool.clear_span_slots()
    for page in model.unit_pool.pages:
        if page.is_int8_frozen:
            continue
        for tensor in (page.k_in, page.U, page.G, page.V, page.E):
            tensor[page.writable_mask] = 0


def measure(held, versions, before, now, first=None):
    """Score requested versions, even on a rejected write. Never count an old miss as retention."""
    questions = [f.questions() for f in held]
    kinds = ("direct", "inference", "paraphrase")
    touched = {held[i].person for i in versions}
    others = [i for i, f in enumerate(held) if f.person in touched and i not in versions]
    edits = list(versions)
    new = {i: history[-1] for i, history in versions.items()}

    def correct(i, k, replies=now):
        target = held[i].attribute if k == "binding" else new.get(i, held[i].value)
        return replies[questions[i][k]] == target

    def historical(probes):
        return rate(now[questions[i][k]] in versions[i][:-1] for i in edits for k in probes)

    controls = [(i, k) for i in range(len(held)) for k in questions[i]
                if (i not in versions or k == "binding") and correct(i, k, before)]
    metrics = {k: rate(correct(i, k) for i in range(len(held))) for k in questions[0]}
    for k in kinds:
        metrics["edited_" + k] = rate(correct(i, k) for i in edits)
        metrics["old_" + k] = historical([k])
        metrics["same_person_" + k] = rate(correct(i, k) for i in others)
    metrics["control_retention"] = rate(correct(i, k) for i, k in controls)
    metrics["control_inference_retention"] = rate(correct(i, k) for i, k in controls if k == "inference")
    metrics["relation_breakdown"] = {
        rel: {k: rate(correct(i, k) for i in edits if held[i].relation == rel) for k in kinds}
        for rel in sorted({f.relation for f in held})
    }
    metrics["same_person_change"] = rate(
        before[questions[i][k]] != now[questions[i][k]] for i in others for k in kinds[1:]
    )
    metrics["crosstalk"] = rate(not correct(i, k) for i in others for k in kinds[1:] if correct(i, k, before))
    metrics["old_answer_rate"] = historical(kinds)
    metrics["by_version"] = [
        rate(now[questions[i][k]] == versions[i][n] for i in edits
             if n < len(versions[i]) - 1 for k in kinds)
        for n in range(max((len(v) - 1 for v in versions.values()), default=0))
    ]
    for k in kinds[1:]:
        metrics["transfer_" + k] = rate(
            correct(i, k) for i in edits if correct(i, "direct") and before[questions[i][k]] == held[i].value
        )
    if edits:
        i = edits[0]
        metrics["first_edit_correct"] = {k: correct(i, k) for k in kinds}
        metrics["first_edit_retention"] = rate(
            correct(i, k) for k in kinds[:2] if first and correct(i, k, first)
        )
    return metrics


def score_cold(raw, held, versions, before, first=None):
    result = dict(answers=raw["replies"], metrics=measure(held, versions, before, raw["replies"], first))
    if raw.get("routes"):
        trace = raw["routes"]
        result["trace"] = trace
        order = {q: j for j, q in enumerate(raw["address_order"])}
        sim = raw["address_similarity"]
        result["alignment"] = {}
        for kind in ("inference", "paraphrase"):
            rows = [order[f.questions()["direct"]] for f in held]
            cols = [order[f.questions()[kind]] for f in held]
            result["alignment"][kind] = {
                "matched": sum(sim[r][c] for r, c in zip(rows, cols)) / len(rows),
                "different_person_same_relation": sum(sim[rows[i - 3]][c] for i, c in enumerate(cols)) / len(rows),
                "nearest_direct": rate(max(rows, key=lambda j: sim[j][c]) == r for r, c in zip(rows, cols)),
                "intermediate": rate(trace[f.questions()[kind]]["spans"][0] == f.attribute for f in held),
            }
        result["mean_final_read"] = {
            k: sum(trace[f.questions()[k]]["depth"][-1] for f in held) / len(held)
            for k in held[0].questions()
        }
        for ablation in ("ablate_feedback", "ablate_transitions"):
            result[ablation] = measure(held, versions, before, raw[ablation], first)
            result[ablation + "_answers"] = raw[ablation]
    return result


def edit_track(model, tok, held, track, plan, before, directory, cold, steps, repeated=False, precision=None):
    bank = {q: a for f in held for q, a in f.premises()} if track == "B" else {}
    updater = OfflineUpdater(steps=steps, span_precision=precision)
    versions, rounds, first = {}, [], None
    for n, (i, value) in enumerate(plan, 1):
        q = held[i].questions()["direct"]
        probes = [pair_ids(tok, p, a) for p, a in bank.items() if p != q] if bank else None
        report = updater.update(model, [pair_ids(tok, q, value)], retention_val_pairs=probes)
        if track == "B" and report.accepted:
            bank[q] = value
        versions.setdefault(i, [held[i].value]).append(value)
        clear_slots(model)
        trace = repeated or n in (1, 5, 25, 50, 100, len(plan))
        path = directory / (f"round-{n:03}" if trace else "current")
        model.save_checkpoint(path, tok)
        raw = cold(path, list(before), trace)
        if first is None:
            first = raw["replies"]
        row = score_cold(raw, held, versions, before, None if repeated else first)
        row.update(round=n, index=i, correction=[q, value], validation_size=len(probes or []), update=asdict(report))
        rounds.append(row)
        counts = [row["metrics"]["edited_" + k]["hits"] for k in ("direct", "inference", "paraphrase")]
        print(track, directory.name, n, report.reason, counts, file=sys.stderr, flush=True)
    return rounds


def run_multi(args, cold):
    from scripts.writer_eval import boundary, publication, train_writer

    train, held = families(args.seed, args.edits)
    repeat, stream = revisions(held, args.seed, max(args.edits, 12))
    directory = args.out_dir
    device = resolve_device(args.device)
    if args.reuse_fit is None:
        model, tok, training = fit(args, train, held)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        training["meta"] = train_writer(model, tok, train, args)
        training["seed"] = args.seed
        training["steps"] = args.steps
        training["people"] = len(held) // 3
        training["device"] = str(model.tok_emb.weight.device)
        model.eval()
        model.save_checkpoint(directory / "writer", tok)
        (directory / "training.json").write_text(json.dumps(training, allow_nan=False), encoding="utf-8")
    else:
        training = json.loads((args.reuse_fit / "training.json").read_text(encoding="utf-8"))
        if (training["seed"], training["people"], training["steps"], training["meta"]["steps"]) != (
                args.seed, len(held) // 3, args.steps, args.meta_steps):
            raise ValueError("pretraining run settings differ")
        model, tok = AdharaSRG.load_checkpoint(args.reuse_fit / "writer", device=device)
        if not model.online_write_trained or not model.config.contextual_routing or tok.regex_version != "v2":
            raise ValueError("incompatible training checkpoint")
        if args.reuse_fit.resolve() != directory.resolve():
            model.save_checkpoint(directory / "writer", tok)
            (directory / "training.json").write_text(json.dumps(training, allow_nan=False), encoding="utf-8")
    prompts = [q for f in held for q in f.questions().values()]
    clear_slots(model)
    precision = None
    if args.precondition:
        # The disjoint comparison excludes even the held-out atomic prompts.
        calibration = train
        precision = OfflineUpdater.estimate_span_precision(
            model, (tok.encode_chat_turn(q) for f in calibration for q, _ in f.premises()),
        )
    model.save_checkpoint(directory / "before", tok)
    raw = cold(directory / "before", prompts, True)
    before = raw["replies"]
    report = dict(protocol=args.protocol, seed=args.seed, device=str(device), torch=torch.__version__,
                  training=training, edits=args.edits, config=model.config.to_dict(), tokenizer=tok.regex_version,
                  parameters=model.parameter_report(), train=[asdict(f) for f in train], held=[asdict(f) for f in held],
                  before=score_cold(raw, held, {}, before), tracks={})
    report["preconditioning"] = (
        {"training_prompts": 2 * len(calibration), "damping": 0.03, "elements": precision.numel()}
        if precision is not None else None
    )
    report["edit_steps"] = args.edit_steps
    report["metrics"] = report["before"]["metrics"]
    report["passes_v2_threshold"] = all(report["metrics"][k]["rate"] >= 0.8 for k in ("inference", "paraphrase"))
    print("cold before", args.seed, {k: report["metrics"][k] for k in held[0].questions()},
          file=sys.stderr, flush=True)
    # Evaluate failed baselines as diagnostics too. Do not select checkpoints on blind scores.
    if not args.skip_service:
        report["boundary"] = boundary(directory / "writer", held, stream, device)
        live = publication(directory, held, stream, device)
        live["metrics"] = measure(held, {0: [held[0].value, stream[0][1]]}, live["before"], live["answers"])
        report["service"] = live
    (directory / "pre.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    for t in ("AB" if args.track == "both" else args.track):
        report["tracks"][t] = {}
        for name, plan in (("repeat", repeat), ("stream", stream[:args.edits])):
            current, _ = AdharaSRG.load_checkpoint(directory / "before", device=device)
            report["tracks"][t][name] = edit_track(
                current.eval(), tok, held, t, plan, before, directory / t / name, cold, args.edit_steps,
                repeated=name == "repeat", precision=precision,
            )
    return report
