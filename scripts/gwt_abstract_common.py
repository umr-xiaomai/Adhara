"""Abstract-relations curriculum and shared primitives for the Eden transplant round.

Every relation is a RULE over a symbol vocabulary, so abstraction is tested on
argument combinations that never occur in training (``combo``) and, for the
symbol-agnostic rules, on symbols that never occur at all (``symbol``).

``mix`` is an arbitrary table. Its held-out combinations are unlearnable by
construction and work as a leakage control: if they score above chance the
split is broken, whatever the mechanism under test did.

Labels stay in the external scorer. Nothing here writes slots, keeps session
state or reads history at inference. The experiments run with
``python -B -m scripts.bench_gwt_<name>``.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from adhara_core import EOS_ID, AdharaSRG, ByteBPETokenizer, SRGConfig
from adhara_core.device_utils import make_adamw_optimizer
from adhara_core.trainer import _build_param_groups, sync_optimizer_after_expansion
from scripts.bench_gwt_replay import digest_file, state_signature, write_json


RULES = ("swap", "rev", "same", "low", "mix")
SPLITS = ("train", "combo", "symbol")
SYMBOLS = ("nava", "telu", "mori", "paku", "sena", "daro", "luma", "veki",
           "rima", "sori", "keto", "faro", "gida", "huno", "jale", "ypon",
           "bexi", "cuma", "dwir", "zofa")
# Rules whose output depends only on the identity-blind structure of the input.
SYMBOL_AGNOSTIC = ("swap", "rev", "same")
VOCAB_SIZE = 420


# -- world -------------------------------------------------------------------
def curriculum(seed: int) -> dict:
    """One symbolic world: a hidden linear order (``low``) and an arbitrary table (``mix``)."""
    rng = random.Random(seed)
    seen, unseen = list(SYMBOLS[:16]), list(SYMBOLS[16:])
    order = list(seen)
    rng.shuffle(order)
    rank = {name: index for index, name in enumerate(order)}
    mix = {f"{a} {b}": rng.choice(seen) for a in seen for b in seen if a != b}
    rows = {split: [] for split in SPLITS}

    def add(rule, split, args, answer):
        rows[split].append(dict(rule=rule, split=split, args=list(args),
                                query=f"{rule} {' '.join(args)} ->", answer=answer))

    def unequal_pairs(names):
        pairs = [(a, b) for a in names for b in names if a != b]
        rng.shuffle(pairs)
        return pairs

    # Independent combination splits per rule, 180 train / 60 held out.
    for rule in ("swap", "low", "mix"):
        for index, (a, b) in enumerate(unequal_pairs(seen)):
            split = "combo" if index < 60 else "train"
            if rule == "swap":
                add(rule, split, (a, b), f"{b} {a}")
            elif rule == "low":
                add(rule, split, (a, b), a if rank[a] < rank[b] else b)
            else:
                add(rule, split, (a, b), mix[f"{a} {b}"])
    triples = [(a, b, c) for a in seen for b in seen if b != a
               for c in seen if c not in (a, b)]
    rng.shuffle(triples)
    for index, triple in enumerate(triples[:480]):
        add("rev", "combo" if index < 96 else "train", triple, " ".join(reversed(triple)))
    # ``same`` is class balanced in training by replicating the eight training
    # equal pairs; it is scored with balanced accuracy so "always no" earns 0.5.
    equal = [(a, a) for a in seen]
    rng.shuffle(equal)
    for a, _ in equal[:8]:
        for _ in range(15):
            add("same", "train", (a, a), "yes")
    for a, _ in equal[8:]:
        add("same", "combo", (a, a), "yes")
    for index, (a, b) in enumerate(unequal_pairs(seen)):
        add("same", "combo" if index < 120 else "train", (a, b), "no")
    for a in unseen:
        add("same", "symbol", (a, a), "yes")
        for b in unseen:
            if a != b:
                add("same", "symbol", (a, b), "no")
                add("swap", "symbol", (a, b), f"{b} {a}")
                for c in unseen:
                    if c not in (a, b):
                        add("rev", "symbol", (a, b, c), f"{c} {b} {a}")
    for split in SPLITS:
        rng.shuffle(rows[split])
    return dict(rows=rows, rank=rank, mix=mix, seen=seen, unseen=unseen,
                train_queries=sorted(row["query"] for row in rows["train"]))


def eval_rows(data: dict) -> list[dict]:
    return [dict(row) for split in SPLITS for row in data["rows"][split]]


def train_tokenizer(rows: list[dict]) -> ByteBPETokenizer:
    """BPE on training text only; every seen symbol and keyword must be one token."""
    tok = ByteBPETokenizer.train_from_texts(
        [text for row in rows for text in (row["query"], row["answer"])],
        vocab_size=VOCAB_SIZE, min_frequency=1, regex_version="v2")
    # The arrow is three pre-tokens under the byte regex (space, dash, gt) by design.
    words = [f" {name}" for name in SYMBOLS[:16]] + list(SYMBOLS[:16]) + list(RULES) + ["yes", "no"]
    multi = [word for word in words if len(tok.encode(word, allow_special=False)) != 1]
    if multi:
        raise ValueError(f"tokenizer leaves words multi-token; raise VOCAB_SIZE: {multi}")
    return tok


# -- tensors -----------------------------------------------------------------
def pack_rows(tok, rows: list[dict], width: int | None = None):
    """Prompt + answer, teacher forced. Returns x, y, prompt lengths, answer lengths."""
    encoded = [(tok.encode_chat_turn(row["query"]),
                tok.encode(row["answer"], allow_special=False) + [EOS_ID]) for row in rows]
    needed = max(len(q) + len(a) - 1 for q, a in encoded)
    width = needed if width is None else width
    if needed > width:
        raise ValueError("example exceeds the predeclared padded width")
    x = torch.zeros((len(rows), width), dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, (q, a) in enumerate(encoded):
        x[i, :len(q) + len(a) - 1] = torch.tensor(q + a[:-1])
        y[i, len(q) - 1:len(q) + len(a) - 1] = torch.tensor(a)
    return x, y, [len(q) for q, _ in encoded], [len(a) for _, a in encoded]


def answer_signature(hidden: torch.Tensor, q_len: list[int], a_len: list[int]) -> torch.Tensor:
    """Mean final hidden state over the realized answer tokens (the last is never in x)."""
    parts = []
    for i in range(hidden.shape[0]):
        parts.append(hidden[i, q_len[i]:q_len[i] + a_len[i] - 1].mean(dim=0))
    return torch.stack(parts)


# -- model -------------------------------------------------------------------
def make_model(tok, **overrides) -> AdharaSRG:
    values = dict(
        d_model=64, d_routing=16, d_kv_latent=16, unit_rank=4, residual_ff_dim=64,
        n_steps=2, max_steps=4, n_attn_ops=1, n_delta_ops=1, attn_heads=2, delta_heads=2,
        delta_chunk_size=8, top_k_seq_ops=2, page_size=16, init_pages=1, max_pages=4,
        writable_slots=2, top_k_units=4, top_k_writable=0, write_slots=2, write_slot_dim=8,
        write_top_k=1, max_seq_len=48, z_loss_weight=0.0)
    values.update(overrides)
    model = AdharaSRG(SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size, **values))
    # No online write: writable rows stay inert for the whole experiment.
    with torch.no_grad():
        for page in model.unit_pool.pages:
            for weight in (page.k_in, page.U, page.G, page.V, page.E):
                weight[page.writable_mask] = 0
    return model


def model_signature(model, head=None) -> str:
    signature = state_signature(model)
    if head is not None:
        digest = hashlib.sha256()
        for name, tensor in head.state_dict().items():
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        signature += digest.hexdigest()
    return signature


# -- training ----------------------------------------------------------------
def mismatched_permutation(answers: list[str], rng: random.Random) -> list[int]:
    """Pair every row with a row of a different answer: row i takes row order[i].

    Constructive, not sampled: each answer group is paired with the next group,
    so the pairing is clash-free whenever the batch holds two different answers.
    It need not be a bijection when group sizes differ; it is a control, and a
    repeated target costs the control nothing.
    """
    groups: dict[str, list[int]] = {}
    for i, answer in enumerate(answers):
        groups.setdefault(answer, []).append(i)
    if len(groups) < 2:
        raise ValueError("a mismatched pairing needs two different answers in the batch")
    keys = sorted(groups)
    for key in keys:
        rng.shuffle(groups[key])
    order = list(range(len(answers)))
    for g, key in enumerate(keys):
        targets = groups[keys[(g + 1) % len(keys)]]
        for j, i in enumerate(groups[key]):
            order[i] = targets[j % len(targets)]
    return order


def train(model, tok, rows, *, steps, batch_size, lr, seed, width, head=None, aux=None,
          lam=0.0, update_stats=False, depths=None, hook=None, chunk=20, trace=False,
          trainer_optimizer=False, weight_decay=0.01):
    """Plain CE over sampled rows, optionally plus a hypothesis (top-down) loss.

    ``aux="hypothesis"`` predicts each row's own answer signature from the last
    prompt position; ``aux="shuffled"`` predicts another row's signature and
    ``aux="mean"`` the batch-average signature. Both are capacity-matched
    controls. The target is detached: the prediction never alters how the
    answer itself is represented.

    ``hook(step, model, opt, out, batch, x, y)`` runs after the optimizer step
    and may return a replacement optimizer (unit growth adds parameters).
    ``trainer_optimizer`` builds AdamW the way the official trainer does, so a
    rebuilt optimizer is the same kind as the original one.
    """
    if aux is not None and head is None:
        raise ValueError("an auxiliary loss needs a hypothesis head")
    if aux not in (None, "hypothesis", "shuffled", "mean"):
        raise ValueError(f"unknown auxiliary loss {aux!r}")
    rng = random.Random(seed + 100)
    pair_rng = random.Random(seed + 700)
    device = model.tok_emb.weight.device
    head_params = list(head.parameters()) if head is not None else []

    def build():
        if trainer_optimizer:
            groups = _build_param_groups(model, weight_decay)
            if head_params:
                groups.append({"params": head_params, "weight_decay": weight_decay})
            return make_adamw_optimizer(groups, device=device, lr=lr)
        return torch.optim.AdamW(list(model.parameters()) + head_params, lr=lr, weight_decay=weight_decay)

    opt = build()
    params = [p for group in opt.param_groups for p in group["params"]]
    budget = Counter()
    losses, aux_losses, clashes = [], [], []
    for step in range(steps):
        indices = rng.sample(range(len(rows)), batch_size)
        batch = [rows[i] for i in indices]
        x, y, q_len, a_len = pack_rows(tok, batch, width)
        x, y = x.to(device), y.to(device)
        model.train()
        opt.zero_grad(set_to_none=True)
        depth = None if depths is None else depths[step]
        out = model(x, targets=y, update_stats=update_stats, steps_override=depth,
                    return_hidden=head is not None or hook is not None, record_trace=trace)
        loss = out["ce_loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite training loss at step {step}")
        if head is not None:
            hyp = head(out["hidden"][torch.arange(len(batch)), [n - 1 for n in q_len]])
            target = answer_signature(out["hidden"], q_len, a_len).detach()
            if aux == "shuffled":
                order = mismatched_permutation([row["answer"] for row in batch], pair_rng)
                target = target[order]
                clashes.append(sum(1 for i, j in enumerate(order) if batch[i]["answer"] == batch[j]["answer"]))
            elif aux == "mean":
                target = target.mean(dim=0, keepdim=True).expand_as(target)
            aux_loss = (1 - F.cosine_similarity(hyp.float(), target.float(), dim=-1)).mean()
            loss = loss + lam * aux_loss
            aux_losses.append(float(aux_loss.detach()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if step % chunk == 0:
            losses.append(float(out["ce_loss"].detach()))
        budget.update(positions=int(x.numel()), supervised_tokens=int((y != -100).sum()),
                      optimizer_steps=1, examples=len(batch))
        if hook is not None:
            replacement = hook(step, model, opt, out, batch, x, y)
            if replacement is not None:
                opt = replacement
                params = [p for group in opt.param_groups for p in group["params"]]
    model.zero_grad(set_to_none=True)
    return dict(loss=losses, aux_loss=aux_losses, clash_rate=(statistics.mean(clashes) / batch_size
                                                             if clashes else 0.0),
                budget=dict(budget))


# -- evaluation --------------------------------------------------------------
@torch.no_grad()
def batched_greedy(model, tok, rows: list[dict], *, steps=None, max_new_tokens=8, with_stats=False):
    """History-free greedy decoding, batched over rows with equal prompt length.

    ``with_stats`` also returns two label-free surprise readings of the model's
    own path: the mean negative log-probability of the tokens it committed to
    (self prediction error) and the entropy of the first answer distribution.
    """
    model.eval()
    device = model.tok_emb.weight.device
    groups: dict[int, list[tuple[int, list[int]]]] = {}
    for i, row in enumerate(rows):
        ids = tok.encode_chat_turn(row["query"])
        groups.setdefault(len(ids), []).append((i, ids))
    replies: list[str | None] = [None] * len(rows)
    self_pe = [math.nan] * len(rows)
    first_entropy = [math.nan] * len(rows)
    for _, items in sorted(groups.items()):
        x = torch.tensor([ids for _, ids in items], dtype=torch.long, device=device)
        cache = None
        done = [False] * len(items)
        generated = [[] for _ in items]
        pe_sum = [0.0] * len(items)
        pe_count = [0] * len(items)
        for _ in range(max_new_tokens):
            out = model(x, steps_override=steps, kv_cache=cache, use_cache=True, update_stats=False)
            cache = out["kv_cache"]
            logits = out["logits"][:, -1, :].float()
            probs = torch.softmax(logits, dim=-1)
            nxt = logits.argmax(dim=-1).tolist()
            picked = probs[torch.arange(len(items)), nxt].tolist()
            if with_stats:
                entropy = (-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)).tolist()
            for j, token in enumerate(nxt):
                if not done[j]:
                    if token == EOS_ID:
                        done[j] = True
                    else:
                        generated[j].append(token)
                        pe_sum[j] += -math.log(max(picked[j], 1e-12))
                        pe_count[j] += 1
                        if pe_count[j] == 1:
                            first_entropy[items[j][0]] = entropy[j] if with_stats else math.nan
            if all(done):
                break
            x = torch.tensor([[nxt[j]] for j in range(len(items))], dtype=torch.long, device=device)
        for j, (i, _) in enumerate(items):
            replies[i] = tok.decode(generated[j], skip_special=True)
            if pe_count[j]:
                self_pe[i] = pe_sum[j] / pe_count[j]
    if with_stats:
        return replies, self_pe, first_entropy
    return replies


def candidates(row: dict, seed: int) -> list[str]:
    """The complete output set for a row, in a seeded order (tie-breaks are unbiased)."""
    args = row["args"]
    if row["rule"] == "swap":
        pool = [f"{args[1]} {args[0]}", f"{args[0]} {args[1]}"]
    elif row["rule"] == "rev":
        a, b, c = args
        pool = [f"{p[0]} {p[1]} {p[2]}" for p in ((a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a))]
    elif row["rule"] == "same":
        pool = ["yes", "no"]
    else:
        pool = list(SYMBOLS[:16]) if row["split"] != "symbol" else list(SYMBOLS[16:])
    rng = random.Random(f"{seed}/{row['query']}")
    rng.shuffle(pool)
    if row["answer"] not in pool:
        raise ValueError("the true answer must be a candidate")
    return pool


@torch.no_grad()
def _sequence_scores(model, tok, sequences: list[tuple[list[int], int, int]], *, steps=None, chunk=256):
    """Signature and mean NLL of each (prompt, answer) sequence; second element is answer length."""
    model.eval()
    device = model.tok_emb.weight.device
    order = sorted(range(len(sequences)), key=lambda i: (len(sequences[i][0]), sequences[i][1]))
    signatures = [None] * len(sequences)
    nlls = [math.nan] * len(sequences)
    for start in range(0, len(order), chunk):
        picked = order[start:start + chunk]
        width = max(len(sequences[i][0]) for i in picked)
        x = torch.zeros((len(picked), width), dtype=torch.long)
        y = torch.full_like(x, -100)
        for j, i in enumerate(picked):
            ids, answer_len = sequences[i][0], sequences[i][1]
            x[j, :len(ids)] = torch.tensor(ids)
            y[j, len(ids) - answer_len - 1:len(ids) - 1] = torch.tensor(ids[len(ids) - answer_len:])
        x, y = x.to(device), y.to(device)
        out = model(x, update_stats=False, steps_override=steps, return_hidden=True)
        hidden = out["hidden"]
        ce = F.cross_entropy(out["logits"].float().transpose(1, 2), y, ignore_index=-100, reduction="none")
        for j, i in enumerate(picked):
            ids, answer_len = sequences[i][0], sequences[i][1]
            begin = len(ids) - answer_len
            # The final token (EOS) carries no content and is never in the
            # teacher-forced input; the realized signature covers the content only.
            signatures[i] = hidden[j, begin:len(ids) - 1].mean(dim=0)
            nlls[i] = float(ce[j, begin - 1:len(ids) - 1].mean())
    return torch.stack(signatures), torch.tensor(nlls)


@torch.no_grad()
def evaluate(model, tok, rows: list[dict], *, head=None, steps=None, seed=0, with_candidates=True) -> dict:
    """Greedy accuracy, answer NLL, hypothesis agreement and set-constrained selection.

    Selection picks one member of each row's complete candidate set by three
    rules: lowest answer NLL (the plain likelihood reranker), highest cosine to
    the predicted answer signature (the top-down verifier), or uniformly at
    random (chance). Labels only enter the external comparison afterwards.
    """
    initial = model_signature(model, head)
    if head is not None:
        head.eval()
    with_candidates = with_candidates or head is not None
    replies = batched_greedy(model, tok, rows, steps=steps)
    x, y, q_len, a_len = pack_rows(tok, rows)
    device = model.tok_emb.weight.device
    x = x.to(device)
    hyp = [None] * len(rows)
    true_signature = [None] * len(rows)
    nll = [math.nan] * len(rows)
    for start in range(0, len(rows), 256):
        stop = min(len(rows), start + 256)
        out = model(x[start:stop], update_stats=False, steps_override=steps, return_hidden=True)
        hidden = out["hidden"]
        ce = F.cross_entropy(out["logits"].float().transpose(1, 2), y[start:stop].to(device),
                             ignore_index=-100, reduction="none")
        for j in range(start, stop):
            i = j - start
            nll[j] = float(ce[i, q_len[j] - 1:q_len[j] + a_len[j] - 1].mean())
            signature = hidden[i, q_len[j]:q_len[j] + a_len[j] - 1].mean(dim=0)
            true_signature[j] = signature
            if head is not None:
                hyp[j] = head(hidden[i, q_len[j] - 1])
    if not with_candidates:
        answers = [dict(**row, reply=reply, answer_nll=error, correct=reply == row["answer"])
                   for row, reply, error in zip(rows, replies, nll, strict=True)]
        return dict(groups=group_metrics(answers), answers=answers, state_unchanged=True,
                    online_write=False, session_state=False)
    cand = [candidates(row, seed) for row in rows]
    flat = []
    for i, row in enumerate(rows):
        prompt = tok.encode_chat_turn(row["query"])
        for text in cand[i]:
            ids = tok.encode(text, allow_special=False) + [EOS_ID]
            flat.append((prompt + ids, len(ids)))
    signatures, cand_nll = _sequence_scores(model, tok, flat, steps=steps)
    if not torch.isfinite(cand_nll).all():
        raise FloatingPointError("nonfinite candidate loss")
    # Mean predictor: the best constant signature over training rows. A hypothesis
    # that cannot beat this verifier has learned nothing example-specific.
    training = [i for i, row in enumerate(rows) if row["split"] == "train"]
    mean_signature = torch.stack([true_signature[i] for i in training]).mean(dim=0) if training else None
    answers = []
    offset = 0
    for i, row in enumerate(rows):
        count = len(cand[i])
        sig = signatures[offset:offset + count]
        truth = true_signature[i]
        nlls_i = cand_nll[offset:offset + count].float()
        by_nll = int(torch.argmin(nlls_i))
        truth_index = cand[i].index(row["answer"])
        item = dict(**row, reply=replies[i], answer_nll=nll[i], correct=replies[i] == row["answer"],
                    candidate_count=count, picked_nll=cand[i][by_nll],
                    correct_nll=cand[i][by_nll] == row["answer"], true_nll=float(nlls_i[truth_index]))
        if mean_signature is not None:
            cos_mean = F.cosine_similarity(sig.float(), mean_signature.float()[None], dim=-1)
            by_mean = int(torch.argmax(cos_mean))
            item.update(picked_mean=cand[i][by_mean], correct_mean=cand[i][by_mean] == row["answer"],
                        mean_cos=float(cos_mean[truth_index]))
        if hyp[i] is not None:
            # Realized true signature vs. the teacher-forced one: both must agree.
            item["signature_self_cos"] = float(F.cosine_similarity(truth.float(), sig[truth_index].float(), dim=0))
            cos = F.cosine_similarity(sig.float(), hyp[i].float()[None], dim=-1)
            by_hyp = int(torch.argmax(cos))
            rivals = [float(cos[k]) for k in range(count) if k != truth_index]
            item.update(picked_hyp=cand[i][by_hyp], correct_hyp=cand[i][by_hyp] == row["answer"],
                        hyp_cos=float(cos[truth_index]), hyp_margin=float(cos[truth_index]) - max(rivals))
        answers.append(item)
        offset += count
    if model_signature(model, head) != initial:
        raise AssertionError("evaluation mutated parameters, routing buffers or the head")
    return dict(groups=group_metrics(answers), answers=answers, state_unchanged=True,
                online_write=False, session_state=False)


def group_metrics(answers: list[dict]) -> dict:
    """Macro view per split and rule. ``same`` uses balanced accuracy, the rest exact match."""
    groups = {}
    keys = sorted({(row["split"], row["rule"]) for row in answers})
    for split, rule in keys:
        subset = [row for row in answers if row["split"] == split and row["rule"] == rule]

        def rate(field):
            if rule != "same":
                return statistics.mean(float(row[field]) for row in subset)
            yes = [float(row[field]) for row in subset if row["answer"] == "yes"]
            no = [float(row[field]) for row in subset if row["answer"] == "no"]
            if not yes or not no:
                raise ValueError("balanced accuracy needs both classes")
            return statistics.mean([statistics.mean(yes), statistics.mean(no)])

        entry = dict(total=len(subset), accuracy=rate("correct"),
                     answer_nll=statistics.mean(row["answer_nll"] for row in subset))
        if all("correct_nll" in row for row in subset):
            entry.update(nll_selection=rate("correct_nll"),
                         chance=statistics.mean(1 / row["candidate_count"] for row in subset))
        if all("correct_mean" in row for row in subset):
            entry.update(mean_selection=rate("correct_mean"),
                         mean_cos=statistics.mean(row["mean_cos"] for row in subset))
        if all("correct_hyp" in row for row in subset):
            entry.update(hyp_selection=rate("correct_hyp"),
                         hyp_cos=statistics.mean(row["hyp_cos"] for row in subset),
                         hyp_margin=statistics.mean(row["hyp_margin"] for row in subset),
                         signature_self_cos=statistics.mean(row["signature_self_cos"] for row in subset))
        groups[f"{split}/{rule}"] = entry
    for split in sorted({row["split"] for row in answers}):
        rules = sorted({row["rule"] for row in answers if row["split"] == split})
        for field in ("accuracy", "answer_nll"):
            groups[f"{split}/{field}_macro"] = statistics.mean(groups[f"{split}/{rule}"][field] for rule in rules)
        if split == "train":
            continue
        for field in ("accuracy", "nll_selection", "mean_selection", "chance", "hyp_selection", "hyp_cos", "hyp_margin"):
            values = [groups[f"{split}/{rule}"][field] for rule in rules if field in groups[f"{split}/{rule}"]]
            if values:
                groups[f"{split}/{field}_macro"] = statistics.mean(values)
    return groups


def macro(report: dict, split: str, field: str) -> float:
    return report["groups"][f"{split}/{field}_macro"]


def summarize(values: list[float]) -> dict:
    """Per-seed values with mean, standard deviation and a paired t statistic against zero."""
    n = len(values)
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else None
    # A spread at floating-point noise level carries no evidence either way.
    noise = sd <= 1e-9 * max(1.0, abs(mean))
    return dict(per_seed=values, mean=mean, sd=sd,
                t=(mean / se if se and not noise else None),
                positive=sum(1 for v in values if v > 0), negative=sum(1 for v in values if v < 0), n=n)


def device_check(parser, device: str) -> None:
    if device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        parser.error("XPU was requested but is not available in this Python environment")


def save_json(path: Path, value: dict) -> None:
    write_json(path, value)


__all__ = [
    "RULES", "SPLITS", "SYMBOLS", "SYMBOL_AGNOSTIC", "curriculum", "eval_rows", "train_tokenizer",
    "pack_rows", "answer_signature", "make_model", "model_signature", "mismatched_permutation", "train",
    "batched_greedy", "candidates", "evaluate", "group_metrics", "macro", "summarize", "device_check",
    "write_json", "digest_file", "save_json", "json", "Path",
]
