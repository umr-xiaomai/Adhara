"""Offline-only problem construction and scoring. No model access."""
from dataclasses import dataclass
import random
from collections import defaultdict

from adhara_core import AI_ID, BYTE_OFFSET, EOS_ID, MEM_ID


SPLITS = ("Training", "Development", "Release Guard", "Final Blind")
GUESS = 1 / (100*99*98)


@dataclass(frozen=True)
class Problem:
    task: str
    level: int
    split: str
    prompts: tuple[str, ...]
    answers: tuple[str, ...]
    guess: float = GUESS


def triple(values):
    return ",".join(str(v) for v in values)


def program(task, level, rng):
    """Return instructions and their state transitions, without solution traces."""
    ops = []
    if task == "T3":
        if not level:
            return ops
        ops.append(("If flag=1 then swap x,y.", "flag", 0, 1, 2, 0))
    while len(ops) < level:
        i, j, k = rng.sample(range(3), 3)
        a, b, c = ("xyz"[idx] for idx in (i,j,k))
        if task == "T1":
            coef = rng.choice((1, 2, 3, -1))
            text, op = f"{a} = {a} + ({coef}) * {b}.", "add"
        else:
            coef = 1
            text, op = {
                1: (f"{a} = {a} + {b}.", "add"),
                2: (f"Swap {b},{c}.", "swap"),
                3: (f"If {b} < {c} then {a} = {a} + {b}.", "branch"),
                4: (f"Simultaneously set {a},{b},{c} to {b},{c},{a}.", "rotate"),
                5: (f"If {a} is odd then if {a} < 500 swap {b},{c} else add 1 to {c}.", "nested"),
            }[len(ops)]
        ops.append((text, op, i, j, k, coef))
    return ops


def execute(initial, ops, flag):
    s = list(initial)
    for _, op, i, j, k, coef in ops:
        if op == "flag" and flag:
            s[i], s[j] = s[j], s[i]
        elif op == "add" or (op == "branch" and s[j] < s[k]):
            s[i] = (s[i]+coef*s[j]) % 1000
        elif op == "swap":
            s[j], s[k] = s[k], s[j]
        elif op == "rotate":
            s[i], s[j], s[k] = s[j], s[k], s[i]
        elif op == "nested" and s[i] % 2:
            if s[i] < 500:
                s[j], s[k] = s[k], s[j]
            else:
                s[k] = (s[k]+1) % 1000
    return triple(s)


def generate(task, level, split, count, seed, *, partition=0):
    """Disjoint operands across splits. All transforms on triples are bijective."""
    if (task not in ("T1", "T3") or level not in range(7) or partition not in (0, 1)
            or not 0 < count <= 100*99*98):
        raise ValueError("invalid problem family")
    offset = SPLITS.index(split)*200 + 100*partition
    rng = random.Random(f"{seed}/{task}/{level}/{split}/{partition}")
    used, rows = set(), []
    while len(rows) < count:
        initial = tuple(rng.sample(range(offset, offset+100), 3))
        if initial in used:
            continue
        used.add(initial)
        operations = program(task, level, rng)
        text = f"x,y,z={triple(initial)}. Use assignments in order modulo 1000. "
        body = "".join(op[0]+" " for op in operations)
        question = "Return x,y,z as three comma-separated integers only."
        prompts, answers = [], []
        for flag in ((0, 1) if task == "T3" else (0,)):
            prefix = f"flag={flag}. " if task == "T3" else ""
            if task == "T3" and not level:
                prompts.append(text+prefix+"Return flag,x,y as three comma-separated integers only.")
                answers.append(triple((flag, *initial[:2])))
            else:
                prompts.append(text+prefix+body+question)
                answers.append(execute(initial, operations, flag))
        if len(set(answers)) != len(answers):
            raise AssertionError("ineffective intervention")
        # Conservative joint guess: a perfect intervention mapping given one guessed triple.
        guess = 1/(100*99) if task == "T3" and not level else GUESS
        rows.append(Problem(task, level, split, tuple(prompts), tuple(answers), guess))
    return rows


def spaced_read(head, gap, tok):
    """Exactly gap tokenizer IDs between the assignment and the query."""
    tail = " What is v?"
    left, right = tok.encode(head), tok.encode(tail)
    for pattern in (" !", " a", " 0", " ."):
        filler = tok.decode(tok.encode(pattern*(gap+2))[:gap])
        q = head + filler + tail
        ids = tok.encode(q)
        if ids[:len(left)] == left and ids[-len(right):] == right and len(ids)-len(left)-len(right) == gap:
            return q
    raise ValueError("cannot represent requested gap with this vocabulary")


def transport(kind, gap, split, n, seed, tok, partition=0):
    """Measure gaps in tokenizer IDs, including the boundary of the filler."""
    rng = random.Random(f"{kind}/{gap}/{split}/{partition}/{seed}")
    offset = SPLITS.index(split)*200 + partition*100
    if partition not in (0, 1):
        raise ValueError("invalid partition")
    rows, values = [], list(range(offset, offset+100))
    rng.shuffle(values)
    for i in range(n):
        a, b, c = rng.sample(range(offset, offset+100), 3)
        if kind == "copy":
            j = i % 3
            q, ans = f"Values: {a},{b},{c}. Copy value number {j+1}.", (a,b,c)[j]
        elif kind == "distance":
            ans = values[i % len(values)]
            q = spaced_read(f"Keep v={ans}.", gap, tok)
            if i >= len(values):
                q = f"Record {i}. " + q
        elif kind == "overwrite":
            q, ans = f"Set v={a}. Set w={b}. Now set v={c}. What is v?", c
        elif kind == "swap":
            q = f"x={a},y={b},z={c}. If x<y swap y,z. Return x,y,z as comma-separated integers."
            ans = triple((a,c,b) if a < b else (a,b,c))
        else:
            raise ValueError(kind)
        rows.append(Problem(kind, gap, split, (q,), (str(ans),), GUESS if kind == "swap" else .01))
    return rows


def answer_text(tokens, tokenizer):
    """Only score complete outputs. Never extract a correct substring from prose."""
    if not tokens or tokens[-1] != EOS_ID:
        return None
    ids = tokens[:-1]
    if ids and ids[0] == MEM_ID and AI_ID in ids:
        ids = ids[ids.index(AI_ID)+1:]
    elif ids and ids[0] == AI_ID:
        ids = ids[1:]
    if not ids or any(t < BYTE_OFFSET for t in ids):
        return None
    return tokenizer.decode(ids).strip()


def verify(tokens, expected, tokenizer):
    return answer_text(tokens, tokenizer) == expected


def encode_prompt(q, tokenizer):
    return tokenizer.encode_chat_turn(q, add_eos=False)


def score(problems, predictions, tokenizer, collect=False):
    """Counterfactual pairs count only at matching draw indices. No teacher solutions."""
    pos, neg, trials, legal = [], [], [], 0
    predictions = iter(predictions)
    for problem in problems:
        if collect and problem.split != "Training":
            raise ValueError("only training trajectories may be collected")
        group = [next(predictions) for _ in problem.prompts]
        flags = []
        for draw in zip(*group, strict=True):
            text = [answer_text(y, tokenizer) for y in draw]
            valid = [s is not None and len(s.split(",")) == len(a.split(",")) and
                     all(t.isascii() and t.isdecimal() for t in s.split(","))
                     for s, a in zip(text, problem.answers)]
            legal += int(all(valid))
            correct = [s == a for s, a in zip(text, problem.answers)]
            flags.append(all(correct))
            if collect:
                for q, y, ok in zip(problem.prompts, draw, correct):
                    if all(correct):
                        pos.append((encode_prompt(q, tokenizer), y))
                    elif not ok and y and y[-1] == EOS_ID:
                        neg.append((encode_prompt(q, tokenizer), y))
        trials.append(flags)
    if next(predictions, None) is not None:
        raise ValueError("unexpected predictions")
    draws = sum(map(len, trials))
    guess = sum(p.guess for p in problems) / len(problems)
    result = dict(total=len(trials), draws=draws, valid_format=legal/draws,
                  mixed_fraction=sum(any(t) and not all(t) for t in trials)/len(trials),
                  uniform_guess=guess, outcomes=trials)
    for k in (1, 8, 32):
        result[f"pass@{k}"] = (sum(any(t[:k]) for t in trials)/len(trials)
                                if all(len(t) >= k for t in trials) else None)
        result[f"net_pass@{k}"] = (result[f"pass@{k}"] - sum(1-(1-p.guess)**k for p in problems)/len(problems)
                                    if result[f"pass@{k}"] is not None else None)
    return result, pos, neg


def coverage(first, second, evolved):
    rows = list(zip(first, second, evolved, strict=True))
    for a, b, c in rows:
        if not len(a) == len(b) == len(c) or not a:
            raise ValueError("different sampling budgets")
    missed = [(b, c) for a, b, c in rows if not any(a)]
    regained = sum(any(c) for _, c in missed)
    baseline = sum(any(b) for b, _ in missed)
    return dict(total=len(rows), previously_unsolved=len(missed), base2=baseline, evolved=regained,
                net_count=regained-baseline, delta_coverage=(regained-baseline)/len(missed) if missed else None,
                lost=sum(any(a) and not any(c) for a, _, c in rows),
                resample_lost=sum(any(a) and not any(b) for a, b, _ in rows))


def grouped_scores(problems, outputs, tok):
    groups = defaultdict(list)
    i = 0
    for p in problems:
        groups[(p.task, p.level)].append((p, outputs[i:i+len(p.prompts)]))
        i += len(p.prompts)
    return {f"{task}-{level}": score([p for p, _ in rows], [r for _, a in rows for r in a], tok)[0]
            for (task, level), rows in groups.items()}
