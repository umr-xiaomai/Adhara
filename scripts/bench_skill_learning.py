"""Cold transfer between disjoint permutation or conditional rule families.

Only the dataset generator and scorer know the permutations. The learner sees
natural language demonstrations and performs ordinary offline CE updates.
"""
import argparse
import copy
import itertools
import json
import random
import tempfile
from pathlib import Path

import torch

from adhara_core import AdharaSRG, ByteBPETokenizer, SRGConfig
from scripts.bench_paged import digest, fresh_workers
from scripts.multi_rel import clear_slots, pack
from scripts.transfer_eval import cold_batch


def cycles(perm):
    seen, lengths = set(), []
    for i in range(len(perm)):
        if i in seen:
            continue
        start = len(seen)
        while i not in seen:
            seen.add(i)
            i = perm[i]
        lengths.append(len(seen) - start)
    return tuple(sorted(lengths))


def conditional_curriculum(seed):
    """Separate conditional extrema, conditional selection and two-comparison programs.

    Draw six distinct digits for each input so comparisons never tie. Rule
    identifiers, inputs and programs are sampled without replacement.
    """
    rng = random.Random(seed)
    names = rng.sample(range(100), 88)
    used = set()

    def sample():
        while True:
            digits = "".join(rng.sample("0123456789", 6))
            if digits not in used:
                used.add(digits)
                return digits

    def rule(stage, order):
        name = names.pop()
        rows = []
        for _ in range(48):
            x = sample()
            a, b, c, d, e, f = (x[i] for i in order)
            if stage == "extreme":
                y = max(a, b) if c < d else min(a, b)
            elif stage == "select":
                y = c if a > b else d
            else:
                y = e if (a > b) == (c > d) else f
            prompt = f"Which digit does rule {name:02d} return for {' '.join(x)}?"
            rows.append((prompt, y))
        return dict(name=name, permutation=order, examples=rows)

    def distinct(stage, count):
        # Deduplicate functions, including swapped conditions and outputs.
        programs = list(itertools.permutations(range(6)))
        rng.shuffle(programs)
        seen = set()
        out = []
        for p in programs:
            a, b, c, d, e, f = p
            if stage == "extreme":
                key = (min(a,b), max(a,b), c, d)
            elif stage == "select":
                key = min((a,b,c,d), (b,a,d,c))
            else:
                key = (tuple(sorted((tuple(sorted((a,b))), tuple(sorted((c,d)))))),
                       (e,f) if (a < b) == (c < d) else (f,e))
            if key not in seen:
                seen.add(key)
                out.append(rule(stage, p))
            if len(out) == count:
                return out
        raise RuntimeError("insufficient distinct programs")

    return distinct("extreme", 30), distinct("select", 50), distinct("compare", 8)


def curriculum(seed, mode="sequence"):
    if mode == "conditional":
        return conditional_curriculum(seed)
    rng = random.Random(seed)
    transforms = list(itertools.permutations(range(5)))
    rng.shuffle(transforms)
    train = [p for p in transforms if cycles(p) in {(1, 1, 1, 2), (1, 1, 3)}]
    history = [p for p in transforms if cycles(p) in {(5,), (1, 4)}][:50]
    blind = [next(p for p in transforms if cycles(p) == shape)
             for shape in ((1, 2, 2), (2, 3))]
    names = rng.sample(range(100), len(train) + len(history) + len(blind))
    # No held-out digit string is even an input in the pretraining set.
    inputs = rng.sample(range(100000), len(names) * 48)
    def examples(p):
        name = names.pop()
        rows = []
        for index in range(48):
            x = f"{inputs.pop():05d}"
            if mode == "position":
                position = index % len(p)
                rows.append((f"Under rule {name:02d}, return digit {position+1} of the result for {x}.", x[p[position]]))
            else:
                rows.append((f"Apply rule {name:02d} to {x}. What is the result?", "".join(x[j] for j in p)))
        return dict(name=name, permutation=p, examples=rows)
    return tuple([examples(p) for p in group] for group in (train, history, blind))


def learn(model, tok, examples, steps, rng, lr):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    history = []
    for _ in range(steps):
        x, y = pack(tok, rng.sample(examples, min(32, len(examples))), model.tok_emb.weight.device)
        opt.zero_grad(set_to_none=True)
        loss = model(x, targets=y, update_stats=False)["ce_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        history.append(float(loss.detach()))
    model.zero_grad(set_to_none=True)
    clear_slots(model)
    model.eval()
    return history


def run(seed, device, steps=500, updates=12, milestones=(0, 10, 25, 50), shots=(1, 2, 4, 8),
        test_size=32, output=None, mode="sequence", paged=False):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    train, history, blind = curriculum(seed, mode)
    pre = [p for rule in train for p in rule["examples"][:32]]
    tok = ByteBPETokenizer.train_from_texts([s for p in pre for s in p], vocab_size=320, regex_version="v2")
    cfg = SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size, d_model=64, n_steps=2,
                                n_attn_ops=1, n_delta_ops=1, top_k_seq_ops=2, unit_rank=8,
                                top_k_units=3, top_k_writable=0, init_pages=1, writable_slots=4,
                                contextual_routing=paged, span_top_k=2 if paged else 0,
                                gated_context=paged, write_context_gate=paged)
    model = AdharaSRG(cfg).to(device)
    clear_slots(model)
    data = dict(seed=seed, mode=mode, device=device, paged=paged, config=cfg.to_dict(),
                pretraining=learn(model, tok, pre, steps, rng, 0.003),
                updates=updates, trajectory=[], milestones=[], splits=[
                    [(r["name"], r["permutation"]) for r in g] for g in (train, history, blind)])
    with tempfile.TemporaryDirectory() as tmp, fresh_workers() as workers:
        path = Path(tmp) / "weights"

        def evaluate(candidate, rows):
            candidate.save_checkpoint(path, tok)
            raw = workers.apply_async(cold_batch, (path, [q for q, _ in rows])).get(300)
            answers = [(q, a, raw["replies"][q]) for q, a in rows]
            return dict(pid=raw["pid"], sha256=digest(path), hits=sum(a == b for _, a, b in answers),
                        total=len(rows), digits=sum(sum(x == y for x, y in zip(a, b)) for _, a, b in answers),
                        answers=answers)

        data["seen_rules_new_inputs"] = evaluate(model, [r["examples"][-1] for r in train])
        for age in range(max(milestones) + 1):
            if age:
                demonstrations = history[age - 1]["examples"][:8]
                data["trajectory"].append(learn(model, tok, demonstrations, updates, rng, 0.001))
            if age == 1:
                data['first_rule'] = dict(fit=evaluate(model, demonstrations),
                                          retention=evaluate(model, history[0]['examples'][8:8+test_size]))
            if age not in milestones:
                continue
            item = dict(age=age, trials=[])
            if age:
                item["retention"] = evaluate(model, history[0]["examples"][8:8+test_size])
                item["early_fit"] = evaluate(model, history[0]["examples"][:8])
            pick = 2 * milestones.index(age)
            for rule in (blind[pick:pick+2] if mode == 'conditional' else blind):
                rows = rule["examples"]
                for n in (0, *shots):
                    # Each branch starts from the unmodified trajectory. No query,
                    # update or RNG state from a blind trial flows back into it.
                    branch = copy.deepcopy(model)
                    losses = learn(branch, tok, rows[:n], updates, random.Random(seed+n), 0.001) if n else []
                    test = evaluate(branch, rows[8:8+test_size])
                    fit = evaluate(branch, rows[:n]) if n else None
                    item["trials"].append(dict(rule=rule["name"], shots=n, loss=losses, blind=test, fit=fit))
                    del branch
            data["milestones"].append(item)
            print(seed, age, [t["blind"]["hits"] for t in item["trials"]], flush=True)
            if output:
                output.write_text(json.dumps(data, allow_nan=False))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=("sequence", "position", "conditional"), default="sequence")
    parser.add_argument("--paged", action="store_true")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--updates", type=int, default=12)
    args = parser.parse_args()
    run(args.seed, args.device, args.steps, args.updates, output=args.output, mode=args.mode, paged=args.paged)
