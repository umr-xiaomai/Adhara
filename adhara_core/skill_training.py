"""Isolated skill updates. All optimization inputs are verified training rows."""
from __future__ import annotations

import math
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from .skill_eval import cold_guard
from .skill_location import balanced, batch_logits, row_nll, observe


@dataclass
class SkillReport:
    accepted: bool
    reason: str
    metrics: dict


class LowRank(nn.Module):
    """Exact scalar budget, with a fixed input basis on an incomplete last rank."""
    def __init__(self, weight, budget):
        super().__init__()
        out, width = weight.shape
        n, remainder = divmod(budget, width+out)
        self.out, self.width, self.rank = out, width, n
        self.left = nn.Parameter(weight.new_zeros(out, n))
        self.right = nn.Parameter(weight.new_empty(n, width).normal_(std=width**-.5))
        # Partial ranks train only output coefficients. Every counted scalar
        # participates in the projection, including non-divisible budgets.
        extra = (remainder+out-1)//out
        self.register_buffer("basis", weight.new_empty(extra, width).normal_(std=width**-.5))
        self.extra = nn.Parameter(weight.new_zeros(remainder))

    def forward(self, original):
        change = self.left @ self.right
        if self.extra.numel():
            pad = self.out*len(self.basis) - self.extra.numel()
            change = change + F.pad(self.extra, (0, pad)).view(-1, self.out).T @ self.basis
        return original + change


def projections(model, family):
    seq = model.sequence_ops
    result = []
    if family in ("both", "attention", "static"):
        result.extend(layer for op in seq.attn_ops for layer in (op.q_proj, op.k_up))
    if family in ("both", "delta", "static"):
        result.extend(layer for op in seq.delta_ops for layer in (op.qkv_proj, op.decay_write_proj))
    if family == "static":
        result.extend([model.residual_core.gate_proj, model.residual_core.up_proj,
                       model.residual_core.down_proj, *(op.o_proj for op in seq.attn_ops),
                       *(op.o_proj for op in seq.delta_ops)])
    return result


@contextmanager
def trainable(model, members, family, options, budget, *, freeze_e=False, match=False):
    """Masked local rows use fresh moments and no decay. Fold adapters on export."""
    previous = [(p, p.requires_grad) for p in model.parameters()]
    handles, adapters, params = [], [], []
    pool = model.unit_pool
    groups = defaultdict(list)
    total = 0
    for uid in members:
        if uid < 0:
            groups[pool.bifurcation_children].append(-1-uid)
        else:
            p, j = divmod(uid, pool.page_size)
            groups[pool.pages[p]].append(j)
    try:
        model.requires_grad_(False)
        layers = projections(model, family)
        if family and not layers:
            raise ValueError("no matching projection")
        sizes = [sum(layer.weight.shape) for layer in layers]
        adapter_budget = (budget if family == "static" else options.rank * sum(sizes))
        if match:
            adapter_budget = min(adapter_budget, budget//2)
        remaining = adapter_budget
        for i, layer in enumerate(layers):
            size = remaining if i == len(layers)-1 else adapter_budget*sizes[i]//sum(sizes)
            if size:
                mod = LowRank(layer.weight.detach(), size)
                order = tuple(layer._parameters)
                parametrize.register_parametrization(layer, "weight", mod)
                adapters.append((layer, order))
                params.extend(mod.parameters())
                total += size
                remaining -= size
        # Spread the matched reduction across matrices, retaining all active cuts.
        rows = [(getattr(bank, name), idx) for bank, idx in groups.items()
                for name in (("U", "G", "V") if freeze_e else ("U", "G", "V", "E"))]
        available = sum(p[0].numel()*len(idx) for p, idx in rows)
        left = (budget-total if match else available)
        for param, indices in rows:
            width = param[0].numel()
            count = len(indices)*width
            take = left*count//available
            if take:
                param.requires_grad_(True)
                params.append(param)
                mask = torch.zeros_like(param, dtype=torch.bool).view(len(param), -1)
                for j, row in enumerate(indices):
                    mask[row, :take//len(indices)+int(j < take%len(indices))] = True
                handles.append(param.register_hook(lambda grad, m=mask: grad.masked_fill(~m.view_as(grad), 0.)))
            total += take
            left -= take
            available -= count
        if not params or (match and total != budget):
            raise ValueError("infeasible update budget")
        yield params, total, adapter_budget
    finally:
        for h in handles:
            h.remove()
        for layer, order in adapters:
            parametrize.remove_parametrizations(layer, "weight", leave_parametrized=True)
            # Re-registration appends weight after bias. Preserve optimizer order.
            layer._parameters = {name: layer._parameters[name] for name in order}
        for p, flag in previous:
            p.requires_grad_(flag)


@torch.no_grad()
def reference_logits(model, rows, size):
    logits = []
    for start in range(0, len(rows), size):
        batch = rows[start:start+size]
        out, target, _ = batch_logits(model, batch)
        logits.append(out[target != -100].log_softmax(-1).cpu())
    return logits


def kl_values(logits, target, reference):
    logp = logits[target != -100].log_softmax(-1)
    return (logp.exp() * (logp-reference.to(logp))).sum(-1)


def optimize(model, data, refs, params, options, lr, steps):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.)
    traj = balanced(data.positives)
    size = options.batch_size
    chunks = [[(q, a) for q, a, _ in traj], data.language, data.old_skills]
    history = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        losses = [0.]*4
        for group, pairs in enumerate(chunks):
            count = sum(len(a) for _, a in pairs)
            for j in range(0, len(pairs), size):
                logits, target, _ = batch_logits(model, pairs[j:j+size])
                divergence = kl_values(logits, target, refs[group][j//size])
                if group == 0:
                    weights = logits.new_tensor([w for _, _, w in traj[j:j+size]])
                    lengths = target.ne(-100).sum(1)
                    kl = (divergence * (weights/lengths).repeat_interleave(lengths)).sum()
                else:
                    kl = divergence.sum()/count
                losses[group+1] += float(kl.detach())
                term = options.betas[group]*kl
                if group == 0:
                    positive = (row_nll(logits, target)*weights).sum()
                    losses[0] += float(positive.detach())
                    term = term + positive
                if not torch.isfinite(term):
                    raise FloatingPointError("non-finite training objective")
                if term.requires_grad:
                    term.backward()
        norm = nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        history.append(dict(positive=losses[0], step_kl=losses[1], language_kl=losses[2],
                            history_kl=losses[3], grad_norm=float(norm)))
        opt.step()
    opt.zero_grad(set_to_none=True)
    return history


@torch.no_grad()
def training_nll(model, data, size):
    """Recheck a reuse proposal using only the optimization split."""
    result = {}
    for name, pairs in (("skill", data.positives), ("language", data.language), ("history", data.old_skills)):
        rows = balanced(pairs)
        loss = 0.
        for j in range(0, len(rows), size):
            part = rows[j:j+size]
            logits, y, _ = batch_logits(model, [(q, a) for q,a,_ in part])
            loss += float((row_nll(logits, y)*logits.new_tensor([w for _,_,w in part])).sum())
        result[name] = loss
    return result


@torch.no_grad()
def leakage(model, pairs, start, size):
    bank = model.unit_pool.bifurcation_children
    events = observe(model, pairs, size)
    by_group = defaultdict(lambda: [0, 0, 0])
    per_child = defaultdict(int)
    queries, all_queries = set(), set()
    for uid, rows in events.items():
        root, _ = bank.ancestry(uid)
        by_group[root][1] += len(rows)
        if uid < 0:
            by_group[root][2] += len(rows)
            all_queries.update(tag[0] for tag, _, _ in rows)
        if uid < -start:
            by_group[root][0] += len(rows)
            per_child[uid] += len(rows)
            queries.update(tag[0] for tag, _, _ in rows)
    groups = set(bank.root_group_id.tolist())
    return dict(route_rate=sum(per_child.values())/max(1, sum(v[1] for v in by_group.values())),
                member_rates={-1-i: per_child[-1-i]/max(1, by_group[int(bank.root_group_id[i])][1])
                              for i in range(start, len(bank))},
                group_rates={g: by_group[g][2]/by_group[g][1] if by_group[g][1] else None for g in groups},
                group_hits={g: by_group[g][1] for g in groups},
                query_rate=len(queries)/len(pairs), all_query_rate=len(all_queries)/len(pairs))


def old_metrics(before, after, old):
    # Only compare distributions conditioned on identical prefixes, including
    # the first differing action. Both greedy continuations are independently decoded.
    divergence = []
    changed = correct = lost = 0
    for i, (_, answer) in enumerate(old):
        x, y = before["outputs"][i][0], after["outputs"][i][0]
        changed += int(x != y)
        correct += int(x == answer)
        lost += int(x == answer and y != answer)
        n = next((j+1 for j, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))
        p = after["logp"][i][:n].double()
        q = before["logp"][i][:n].double()
        divergence.extend((p.exp()*(p-q)).sum(-1).tolist())
    return dict(old_kl=sum(divergence)/len(divergence) if divergence else None,
                old_kl_prefixes=len(divergence), old_changed=changed, old_total=len(old),
                old_change_rate=changed/len(old) if old else None,
                old_correct=correct, old_lost=lost, old_retention=1-lost/correct if correct else None)


def gate(before, after, base, old, drop):
    values = [v["nll"] for v in (before, after, base)]
    if not all(map(math.isfinite, values)):
        return "non_finite_guard"
    if values[1] > values[0]+math.log1p(.01):
        return "round_ppl_rollback"
    if values[1] > values[2]+math.log1p(.03):
        return "cumulative_ppl_rollback"
    correct = [i for i, (_, a) in enumerate(old) if before["outputs"][i][0] == a]
    if sum(after["outputs"][i][0] != old[i][1] for i in correct) > len(correct)*drop:
        return "old_skill_rollback"
    return ""


def _allocate(pool, cuts, strategy, plan):
    if strategy == "static":
        return []
    if strategy == "reuse":
        return plan.reuse
    if strategy == "in_place":
        return [cut.source for cut in cuts]
    if strategy == "global":
        if any(c.source < 0 for c in cuts):
            raise ValueError("global SSE requires root parents")
        parents = [c.root for c in cuts]
        pairs = pool.split_expand(parents, steer_direction={c.root: torch.tensor(c.direction) for c in cuts},
                                  protected_ids=set(range(pool.total_slots)))
        if len(pairs) != len(cuts):
            raise ValueError("insufficient global capacity")
        return [new for _, new in pairs]
    return [pool.split_bifurcation(c.source, c.direction, c.threshold) for c in cuts]


def evolve(updater, model, data, tokenizer, base, skill_snapshot, options, strategy, plan,
           adapter, freeze_e, match, guard_device):
    if strategy not in ("static", "reuse", "in_place", "global", "random", "local", "auto"):
        raise ValueError("unknown skill strategy")
    if data.old_skills and skill_snapshot is None:
        raise ValueError("missing historical skill reference")
    params_before = model.parameter_report()
    pool = model.unit_pool
    start = len(pool.bifurcation_children)
    size = options.batch_size
    cuts = plan.random if strategy == "random" else plan.chosen
    automatic = strategy == "auto"
    if automatic:
        strategy = "reuse" if plan.reuse else "local"
    metrics = dict(location=plan.metrics, requested=options.count, strategy=strategy, actual=0,
                   parents=([c.source for c in cuts] if strategy not in ("static", "reuse") else []),
                   trajectories=len(balanced(data.positives)))
    if not (plan.reuse if strategy == "reuse" else cuts):
        return SkillReport(False, plan.metrics.get("reason", "no_eligible_rows"), metrics)
    if strategy == "static":
        adapter = "static"
    per_row = (3*model.d_model+model.d_routing)*model.config.unit_rank
    budget = per_row * (len(plan.reuse) if strategy == "reuse" else len(cuts))
    before = cold_guard(model, tokenizer, data.guard_language, data.guard_skills, guard_device)
    original = cold_guard(base, tokenizer, data.guard_language, [], guard_device)
    train = [(q, a) for q, a, _ in balanced(data.positives)]
    if automatic and strategy == "reuse":
        prior = training_nll(model, data, size)
    refs = (reference_logits(model, train, size), reference_logits(base, data.language, size),
            reference_logits(skill_snapshot, data.old_skills, size))
    members = _allocate(pool, cuts, strategy, plan)
    if strategy in ("local", "random", "global"):
        metrics["actual"] = len(members)
    with trainable(model, members, adapter, options, budget, freeze_e=freeze_e, match=match) as trainable_set:
        params, count, adapter_count = trainable_set
        metrics.update(trainable=count, adapter_parameters=adapter_count, members=members)
        metrics["history"] = optimize(model, data, refs, params, options, updater.lr, updater.steps)
    if automatic and strategy == "reuse":
        estimated = training_nll(model, data, size)
        metrics.update(reuse_before=prior, reuse_after=estimated)
        if (estimated["skill"] >= prior["skill"] or any(
                estimated[k]-prior[k] > math.log1p(.01) for k in ("language", "history"))):
            return SkillReport(False, "reuse_training_check_failed", metrics)
    if not any(step["grad_norm"] > 0 for step in metrics["history"]):
        return SkillReport(False, "no_update_gradient", metrics)
    metrics["leakage"] = leakage(model, data.check, start, size)
    after = cold_guard(model, tokenizer, data.guard_language, data.guard_skills, guard_device)
    params_after = model.parameter_report()
    metrics.update(old_metrics(before, after, data.guard_skills))
    metrics.update(guard_pids=[v["pid"] for v in (original, before, after)],
                   added_parameters=params_after["total_params"]-params_before["total_params"],
                   added_bytes=params_after["pool_storage_bytes"]-params_before["pool_storage_bytes"],
                   logical_growth=per_row*metrics["actual"] + (model.d_routing*len(cuts) if strategy == "global" else 0),
                   base_nll=original["nll"], before_nll=before["nll"], after_nll=after["nll"],
                   round_ppl_delta=math.expm1(after["nll"]-before["nll"]),
                   cumulative_ppl_delta=math.expm1(after["nll"]-original["nll"]))
    reason = gate(before, after, original, data.guard_skills, options.retention_drop)
    return SkillReport(not reason, reason or "accepted", metrics)
