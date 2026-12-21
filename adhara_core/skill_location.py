"""Offline selection of local compute rows from training-only observations."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .config import BYTE_OFFSET, EOS_ID, PAD_ID

Pairs = list[tuple[list[int], list[int]]]


@dataclass
class SkillData:
    # Positives must be externally verified, complete sampled trajectories.
    positives: Pairs
    locate: Pairs
    failures: Pairs
    language: Pairs
    calibration: Pairs
    check: Pairs
    guard_language: Pairs
    old_skills: Pairs = field(default_factory=list)
    guard_skills: Pairs = field(default_factory=list)

    def validate(self, *, training_only=False):
        used = set()
        parts = [self.positives, self.locate + self.failures, self.language, self.calibration,
                 self.check, self.old_skills]
        if not training_only:
            parts.extend((self.guard_language, self.guard_skills))
        for part in parts:
            if any(not q or not a for q, a in part):
                raise ValueError("empty sequence")
            prompts = {tuple(q) for q, _ in part}
            if used & prompts:
                raise ValueError("overlap between skill, anchor or holdout partitions")
            used.update(prompts)
        if not all((self.language, self.calibration, self.check)) or (not training_only and not self.guard_language):
            raise ValueError("missing independent language samples")
        if not training_only and self.old_skills and not self.guard_skills:
            raise ValueError("missing historical skill guard")
        if any(a[-1] != EOS_ID for _, a in self.positives + self.locate):
            raise ValueError("incomplete success")
        if {(tuple(q), tuple(a)) for q, a in self.locate} & {
                (tuple(q), tuple(a)) for q, a in self.failures}:
            raise ValueError("inconsistent rewards")


@dataclass(frozen=True)
class SkillOptions:
    count: int = 4
    margin_weight: float | str = 0.25
    margin: float = 1.
    delta: float = .05
    min_coverage: float = .25
    min_demand: float = 1e-9
    min_conflict: float = 0.
    betas: tuple[float, float, float] = (.05, .1, .1)
    retention_drop: float = .02
    seed: int = 42
    rank: int = 4
    batch_size: int = 4
    format_token_ids: tuple[int, ...] = ()

    def __post_init__(self):
        if self.margin_weight not in (0, .25, .5, "only"):
            raise ValueError("invalid margin mode")
        if not 0 <= self.delta <= .1 or not 0 <= self.min_coverage <= 1:
            raise ValueError("invalid local routing budget")
        if min(self.count, self.batch_size, self.rank) < 1 or not 0 <= self.retention_drop <= 1:
            raise ValueError("invalid update budget")
        if len(self.betas) != 3 or not all(math.isfinite(x) and x >= 0 for x in self.betas):
            raise ValueError("invalid KL weights")
        if not all(math.isfinite(x) and x >= 0 for x in (self.margin, self.min_conflict, self.min_demand)):
            raise ValueError("invalid selection threshold")


@dataclass
class Cut:
    source: int
    root: int
    direction: list[float]
    threshold: float
    risk: float
    demand: float
    hits: int
    leakage: float
    decisions: set = field(repr=False)
    formatting: set = field(repr=False)


@dataclass
class SkillPlan:
    chosen: list[Cut]
    random: list[Cut]
    reuse: list[int]
    metrics: dict


def balanced(pairs):
    examples = defaultdict(list)
    for q, a in pairs:
        ys = examples[tuple(q)]
        if len(ys) < 2 and a not in ys:
            ys.append(a)
    return [(list(q), y, 1. / (len(examples)*len(ys))) for q, ys in examples.items() for y in ys]


def batch_logits(model, pairs, trace=False):
    dev = model.tok_emb.weight.device
    width = max(len(q)+len(a)-1 for q, a in pairs)
    x = torch.full((len(pairs), width), PAD_ID, dtype=torch.long, device=dev)
    y = torch.full_like(x, -100)
    for i, (q, a) in enumerate(pairs):
        x[i, :len(q)+len(a)-1] = torch.tensor(q+a[:-1], device=dev)
        y[i, len(q)-1:len(q)+len(a)-1] = torch.tensor(a, device=dev)
    out = model(x, record_trace=trace, return_hidden=trace, update_stats=False)
    return out["logits"].float(), y, out.get("trace")


def row_nll(logits, targets):
    losses = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
    return losses.sum(1) / targets.ne(-100).sum(1)


def divergence_actions(positives, negatives):
    """Select the best-supported first divergent action per positive rollout."""
    by_prompt = defaultdict(list)
    for outcome, rows in enumerate((negatives, positives)):
        for q, a in rows:
            by_prompt[tuple(q)].append((outcome, a))
    result = []
    for q, a, _ in balanced(positives):
        options = []
        rows = by_prompt[tuple(q)]
        for reward, neg in rows:
            if reward:
                continue
            pos = next((i for i, (u, v) in enumerate(zip(a, neg)) if u != v), None)
            if pos is None:
                continue
            def outcomes(value):
                return [r for r, z in rows if z[:pos+1] == value[:pos+1]]
            pos_r, neg_r = outcomes(a), outcomes(neg)
            gap = sum(pos_r)/len(pos_r) - sum(neg_r)/len(neg_r)
            if gap > 0 and (min(len(pos_r), len(neg_r)) >= 2 or
                            (len(pos_r) == len(neg_r) == 1 and a[-1] == neg[-1] == EOS_ID)):
                options.append((min(len(pos_r), len(neg_r)), gap, pos, neg[pos]))
        best = max(options, default=None)
        result.append((len(q)-1+best[2], best[3]) if best else None)
    return result


def _events(trace, targets, actions=None, offset=0, prompts=None, formatting=()):
    # Index per execution. The same decision may hit many units and steps.
    actual = trace["member_tensor"]
    states = trace["route_tensor"].float()
    events = defaultdict(list)
    for i, row in enumerate(targets.cpu()):
        pivot = actions[i][0] if actions and actions[i] is not None else None
        positions = (range(len(prompts[i][0])+len(prompts[i][1])-1) if prompts is not None
                     else torch.where(row != -100)[0].tolist())
        for t in positions:
            token = int(row[t])
            # A non-pivot content position is neither a verified decision nor formatting.
            if actions is not None and (token < BYTE_OFFSET or token in formatting):
                critical = False
            elif pivot is not None and t != pivot:
                critical = None
            else:
                critical = True
            for step in range(actual.size(0)):
                event = ((i+offset, t), critical, states[step, i, t])
                for uid in actual[step, i, t].tolist():
                    events[uid].append(event)
    return events


def _training_pass(model, rows, options, actions=None):
    """Accumulate one weighted gradient without retaining the full corpus graph."""
    events = defaultdict(list)
    only = actions is not None and options.margin_weight == "only"
    weight = sum(row[2] for row, action in zip(rows, actions or ()) if action is not None)
    if only and not weight:
        raise ValueError("no verified divergent actions")
    for start in range(0, len(rows), options.batch_size):
        part = rows[start:start+options.batch_size]
        pivots = actions[start:start+len(part)] if actions is not None else None
        pairs = [(q, a) for q, a, _ in part]
        logits, y, trace = batch_logits(model, pairs, True)
        weights = logits.new_tensor([w for _, _, w in part])
        loss = (row_nll(logits, y) * weights).sum()
        if weight and options.margin_weight:
            margins = [weights[i]*F.softplus(options.margin - logits[i, at, y[i, at]] + logits[i, at, other])
                       for i, item in enumerate(pivots) if item is not None for at, other in [item]]
            if margins:
                margin = torch.stack(margins).sum()/weight
                loss = margin if only else loss + options.margin_weight * margin
            elif only:
                continue
        if loss.requires_grad:
            loss.backward()
        hits_by_uid = _events(trace, y, pivots, start, pairs if actions is None else None, options.format_token_ids)
        for uid, hits in hits_by_uid.items():
            events[uid].extend(hits)
        del logits, trace, loss
    return events


@torch.no_grad()
def observe(model, pairs, batch_size):
    events = defaultdict(list)
    for start in range(0, len(pairs), batch_size):
        part = pairs[start:start+batch_size]
        _, targets, trace = batch_logits(model, part, True)
        for uid, rows in _events(trace, targets, offset=start, prompts=part).items():
            events[uid].extend(rows)
    return events


def _bank_rows(model):
    pool = model.unit_pool
    for p, page in enumerate(pool.pages):
        if not page.is_int8_frozen:
            yield page, lambda i, p=p: p*pool.page_size+i
    if len(pool.bifurcation_children):
        yield pool.bifurcation_children, lambda i: -1-i


def _gradients(model, skill, anchors, opts, lr, actions):
    # Frozen INT8 pages are explicitly excluded from gradient selection.
    banks = list(_bank_rows(model))
    previous = [(p, p.requires_grad, p.grad) for p in model.parameters()]
    params = [getattr(b, name) for b, _ in banks for name in ("U", "G", "V", "E")]
    try:
        model.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
            p.grad = None
        if not params:
            raise ValueError("all compute rows are quantized")
        skill_events = _training_pass(model, skill, opts, actions)
        grad = {p: p.grad for p in params}
        for p in params:
            p.grad = None
        anchor_events = _training_pass(model, anchors, opts)
        scores = {}
        # First AdamW step with fresh moments and zero weight decay.
        for bank, uid in banks:
            count = bank.U.size(0)
            stats = torch.zeros((count, 3), device=bank.U.device)
            for name in ("U", "G", "V", "E"):
                p = getattr(bank, name)
                a, s = p.grad, grad[p]
                if a is not None:
                    stats[:, 0] += a.float().flatten(1).square().sum(-1)
                if s is not None:
                    v = s.float().flatten(1)
                    stats[:, 1] += v.square().sum(-1)
                    if a is not None:
                        stats[:, 2] += (a.float().flatten(1) * (-lr*v/(v.abs()+1e-8))).sum(-1)
            for i, (a, s, conflict) in enumerate(stats.tolist()):
                if not all(map(math.isfinite, (a, s, conflict))):
                    raise FloatingPointError("non-finite gradient")
                scores[uid(i)] = math.sqrt(a), math.sqrt(s), max(0., conflict)
        return scores, skill_events, anchor_events
    finally:
        for p, flag, grad_value in previous:
            p.requires_grad_(flag)
            p.grad = grad_value


def _root_events(bank, events, root):
    rows = list(events.get(root, ()))
    for j, group in enumerate(bank.root_group_id.tolist()):
        if group == root:
            rows.extend(events.get(-1-j, ()))
    return rows


def _cut(model, uid, root, risk, demand, hits, anchors, calib, opts):
    pool = model.unit_pool
    bank = pool.bifurcation_children
    critical = [r for _, key, r in hits if key]
    if not critical or not anchors or not calib:
        return None
    p, j = divmod(root, pool.page_size)
    positive = torch.stack(critical).mean(0)
    background = torch.stack([r for _, _, r in anchors]).mean(0)
    try:
        d = bank.tangent(positive-background, pool.pages[p].k_in[j].detach().cpu())
    except ValueError:
        return None
    r = torch.stack([z for _, _, z in calib])
    scores = r @ d
    existing = (bank.root_group_id == root) & bank.active_mask
    taken = torch.zeros(len(calib), dtype=torch.bool)
    if existing.any():
        taken = ((r @ bank.direction[existing].cpu().T) > bank.threshold[existing].cpu()).any(1)
    remaining = math.floor(opts.delta*len(r)) - int(taken.sum())
    if remaining < 0 or taken.all():
        return None
    free = scores[~taken].sort(descending=True).values
    boundary = float(free[remaining]) if remaining < len(free) else -math.inf
    # Keep strict '>' stable when reprojecting the saved plane on another device.
    b = max(boundary + 2e-6, float((positive + background) @ d) / 2)
    decisions, formatting = set(), set()
    active = 0
    for tag, key, state in hits:
        if key is not None and float(state @ d) > b:
            (decisions if key else formatting).add(tag)
            active += int(key)
    if not decisions or active/len(critical) < opts.min_coverage:
        return None
    return Cut(uid, root, d.tolist(), b, risk, demand, len(hits),
               float((taken | (scores > b)).double().mean()), decisions, formatting)


def choose(candidates, count):
    covered, chosen = set(), []
    remaining = list(candidates)
    while remaining and len(chosen) < count:
        best = max(remaining, key=lambda c: (len(c.decisions-covered), c.risk, c.demand))
        if not best.decisions-covered:
            break
        chosen.append(best)
        covered.update(best.decisions)
        remaining = [c for c in remaining if c.root != best.root]
    return chosen


def locate_skill(model, data, options, lr):
    data.validate(training_only=True)
    skill = balanced(data.locate)
    if not skill:
        raise ValueError("no verified localization sample")
    actions = divergence_actions(data.locate, data.failures)
    if options.margin_weight == "only" and not any(actions):
        return SkillPlan([], [], [], {"reason": "no_verified_divergence", "margin_positions": 0})
    if not any(_bank_rows(model)):
        return SkillPlan([], [], [], {"reason": "no_float_rows", "isolated_int8_pages": model.unit_pool.num_pages})
    anchors = [(q, a, 1./len(data.language)) for q, a in data.language] + balanced(data.old_skills)
    scores, hits, background = _gradients(model, skill, anchors, options, lr, actions)
    calib = observe(model, data.calibration, options.batch_size)
    pool = model.unit_pool
    bank = pool.bifurcation_children
    eligible, reuse, split = [], [], []
    classes = Counter()
    for uid, (_, demand, risk) in scores.items():
        root, depth = bank.ancestry(uid) if uid >= 0 or bank.active_mask[-1-uid] else (None, None)
        if root is None:
            continue
        p, j = divmod(root, pool.page_size)
        page = pool.pages[p]
        if (demand <= options.min_demand or not page.active_mask[j] or page.writable_mask[j]
                or page.paired_global_id[j] >= 0):
            classes["idle"] += 1
            continue
        high = risk > options.min_conflict
        classes["split" if high else "reuse"] += 1
        if not high:
            reuse.append(uid)
        if depth >= pool.config.max_bifurcation_depth:
            continue
        cut = _cut(model, uid, root, risk, demand, hits[uid], background[uid],
                   _root_events(bank, calib, root), options)
        if cut is not None:
            eligible.append(cut)
            if high:
                split.append(cut)
    capacity = max(0, pool.config.max_bifurcation_children-len(bank))
    chosen = choose(split, min(options.count, capacity))
    # Pick controls from all feasible strata, independent of risk.
    rng = random.Random(options.seed)
    controls, used = [], set()
    for i, cut in enumerate(chosen):
        reserved = {other.root for other in chosen[i+1:] if other.hits.bit_length() != cut.hits.bit_length()}
        group = [c for c in eligible if c.hits.bit_length() == cut.hits.bit_length()
                 and c.root not in used and c.root not in reserved]
        item = rng.choice(group)
        controls.append(item)
        used.add(item.root)
    norms = torch.tensor([a for a, _, _ in scores.values()])
    metrics = dict(classes=dict(classes), isolated_int8_pages=sum(p.is_int8_frozen for p in pool.pages),
                   anchor_norm_quantiles=norms.quantile(torch.tensor([0., .5, .95, 1.])).tolist(),
                   margin_positions=sum(a is not None for a in actions), feasible=len(eligible),
                   content_fallback_rows=sum(a is None for a in actions),
                   skipped_fraction=1-len(split)/classes["split"] if classes["split"] else 0.,
                   decision_positions=len(set().union(*(c.decisions for c in chosen))),
                   format_positions=len(set().union(*(c.formatting for c in chosen))),
                   calibrated_group_rates=[c.leakage for c in chosen], capacity_remaining=capacity,
                   selected_risks=[c.risk for c in chosen], selected_demand=[c.demand for c in chosen],
                   hit_counts=[c.hits for c in chosen], random_hit_counts=[c.hits for c in controls],
                   parents=[c.source for c in chosen], random_parents=[c.source for c in controls])
    return SkillPlan(chosen, controls, sorted(reuse, key=lambda u: -scores[u][1])[:options.count], metrics)
