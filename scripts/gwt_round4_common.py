"""Shared pieces of the fourth transplant round.

Round three left three questions open. Each gets one experiment, and nothing here
edits the round-three sources.

symbol    Are the learned rules tied to the sixteen training symbols? In the round-three
          format a symbol is one token in the prompt (" nava") and another token in the
          answer ("nava"), so the answer form of a novel symbol cannot be known. The
          bracketed format gives a symbol one token form everywhere (``swap(a,b)->b,a``);
          a novel symbol is then an unused token id carrying a constructed embedding.

identity  Why is "same" learned pair by pair? The rule is trained with 8 or 24 distinct
          equal pairs, for 1500 or 4500 steps.

panel     A confidence gate needs a branch that behaves differently. Four sibling models
          of one world vote, and the label-free surprise of the draft decides which rows
          consult them.

Experiments run with ``python -B -m scripts.bench_gwt_<name>``.
"""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter

import torch

from adhara_core import EOS_ID, ByteBPETokenizer
from scripts import bench_gwt_confidence_gate as gate
from scripts import gwt_abstract_common as common

RULED = ("swap", "rev", "same", "low")
# Rules whose answer needs no knowledge about the symbols themselves.
TRANSFER = ("swap", "rev", "same")
# Structural ids: <PAD>, <BOS>, <EOS>, <USER>, <AI>, <SYS>, <MEM>, <SEP>.
SPECIAL_IDS = set(range(8))
# ``copy`` is the instrument check; the others are constructed embeddings for novel symbols.
VARIANTS = ("copy", "random_init", "random_norm", "span")
NOVEL = 8
# The same rule of the wide curriculum is trained on these as well as the sixteen symbols.
EXTRA = ("kavi", "nulo", "peda", "rifo", "samo", "tave", "vuki", "zemi",
         "bora", "dila", "fuma", "gulo", "hesi", "jova", "kiru", "lomi")
WIDE = (*common.SYMBOLS[:16], *EXTRA)
# The arms of the round-three forging experiment that grew from the same world as ``none``.
PANEL = ("variance", "surprise", "surprise_axis", "random")


# -- symbol transfer -----------------------------------------------------------
def bracketed(data: dict) -> dict:
    """The same world with one token form per symbol: ``swap(rima,jale)->jale,rima``."""

    def convert(row):
        answer = ",".join(row["answer"].split()) if row["rule"] in ("swap", "rev") else row["answer"]
        return dict(row, query=f"{row['rule']}({','.join(row['args'])})->", answer=answer)

    return dict(data, rows={split: [convert(row) for row in rows] for split, rows in data["rows"].items()})


def bracket_candidates(row: dict, seed: int) -> list[str]:
    """The complete output set of a bracketed row, in a seeded order (tie-breaks are unbiased)."""
    args = row["args"]
    if row["rule"] == "swap":
        pool = [f"{args[1]},{args[0]}", f"{args[0]},{args[1]}"]
    elif row["rule"] == "rev":
        a, b, c = args
        pool = [",".join(p) for p in ((a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a))]
    elif row["rule"] == "same":
        pool = ["yes", "no"]
    else:
        pool = list(common.SYMBOLS[:16])
    if row["answer"] not in pool:
        raise ValueError("the true answer must be a candidate")
    random.Random(f"{seed}/{row['query']}").shuffle(pool)
    return pool


def single_tokens(tok, words: list[str]) -> dict[str, int]:
    out = {}
    for word in words:
        ids = tok.encode(word, allow_special=False)
        if len(ids) != 1:
            raise ValueError(f"{word!r} is not one token: {ids}")
        out[word] = ids[0]
    return out


def bracket_tokenizer(rows: list[dict]) -> ByteBPETokenizer:
    """BPE on the bracketed training text; every symbol and keyword must be one token."""
    tok = ByteBPETokenizer.train_from_texts(
        [text for row in rows for text in (row["query"], row["answer"])],
        vocab_size=common.VOCAB_SIZE, min_frequency=1, regex_version="v2")
    single_tokens(tok, [*common.SYMBOLS[:16], *common.RULES, "yes", "no"])
    return tok


def unused_ids(tok, rows: list[dict]) -> list[int]:
    """Token ids that never occur in a training row, structural ids excluded."""
    used = set()
    for row in rows:
        used |= set(tok.encode_chat_turn(row["query"]))
        used |= set(tok.encode(row["answer"], allow_special=False))
    return [i for i in range(tok.vocab_size) if i not in used and i not in SPECIAL_IDS]


def novel_mapping(row: dict, novel_ids: list[int], seed: int) -> dict[str, int]:
    """Rename the row's distinct arguments to distinct novel ids, drawn by the row's own seed."""
    names = list(dict.fromkeys(row["args"]))
    if len(names) > len(novel_ids):
        raise ValueError("not enough novel ids for the row")
    drawn = random.Random(f"{seed}/novel/{row['query']}").sample(novel_ids, len(names))
    return dict(zip(names, drawn))


@torch.no_grad()
def forced_choice(model, tok, rows: list[dict], seed: int, tables: list[dict] | None = None
                  ) -> tuple[list[int], list[list[str]]]:
    """Index of the lowest-NLL candidate of each row, and the candidate lists.

    ``tables[i]`` renames token ids for row i (old id -> new id) before scoring.
    """
    cand = [bracket_candidates(row, seed) for row in rows]
    flat = []
    for i, row in enumerate(rows):
        table = tables[i] if tables is not None else {}
        prompt = [table.get(token, token) for token in tok.encode_chat_turn(row["query"])]
        for text in cand[i]:
            ids = [table.get(token, token) for token in tok.encode(text, allow_special=False)] + [EOS_ID]
            flat.append((prompt + ids, len(ids)))
    _, nll = common._sequence_scores(model, tok, flat)
    if not torch.isfinite(nll).all():
        raise FloatingPointError("nonfinite candidate loss")
    picks, offset = [], 0
    for pool in cand:
        picks.append(int(torch.argmin(nll[offset:offset + len(pool)])))
        offset += len(pool)
    return picks, cand


def scale_to(vector: torch.Tensor, norm: float) -> torch.Tensor:
    return vector / vector.norm() * norm


def novel_vectors(weight: torch.Tensor, symbol_ids: dict[str, int], count: int, generator
                  ) -> dict[str, list[torch.Tensor]]:
    """Constructed embeddings for novel symbols.

    random_init  the initialisation distribution (std 0.02), about a tenth of the trained norm
    random_norm  a random direction at the mean norm of the trained symbol embeddings
    span         the mean of four trained symbol embeddings, rescaled to that norm
    """
    names = sorted(symbol_ids)
    trained = weight[[symbol_ids[name] for name in names]].detach().clone()
    norm = float(trained.norm(dim=1).mean())
    dim = weight.shape[1]
    out = {}
    for variant in VARIANTS[1:]:
        vectors = []
        for _ in range(count):
            if variant == "random_init":
                vector = torch.randn(dim, generator=generator) * 0.02
            elif variant == "random_norm":
                vector = scale_to(torch.randn(dim, generator=generator), norm)
            else:
                pick = torch.randperm(len(names), generator=generator)[:4]
                vector = scale_to(trained[pick].mean(dim=0), norm)
            vectors.append(vector)
        out[variant] = vectors
    return out


@torch.no_grad()
def transfer(model, tok, rows: list[dict], seed: int, symbol_ids: dict[str, int], novel_ids: list[int]) -> dict:
    """Forced choice on every row with all its arguments renamed to novel symbols.

    ``copy`` renames each row's arguments to novel ids that carry the arguments' own
    trained embeddings. It must reproduce the pick of the same row scored with the
    same embedding table and no renaming; otherwise an id is being read somewhere
    besides the embedding table. Both calls score the row alone with identical
    tables, so the comparison is exact even where candidates nearly tie. The other
    variants carry one fixed set of constructed embeddings each; every row draws its
    novel symbols by seed. Returns the candidate lists, the seen picks (scored with
    all rows batched), the per-row reference picks and the picks per variant.
    """
    if len(novel_ids) < NOVEL or len(set(novel_ids)) != len(novel_ids):
        raise ValueError("novel ids must be distinct and at least NOVEL many")
    weight = model.tok_emb.weight
    original = weight[novel_ids].detach().clone()
    trained = {name: weight[index].detach().clone() for name, index in symbol_ids.items()}
    mappings = [novel_mapping(row, novel_ids, seed) for row in rows]

    def tables(index: int) -> dict[int, int]:
        return {symbol_ids[name]: novel for name, novel in mappings[index].items()}

    try:
        seen, cand = forced_choice(model, tok, rows, seed)
        generator = torch.Generator().manual_seed(seed + 41)
        variants = novel_vectors(weight, symbol_ids, len(novel_ids), generator)
        picks = dict(copy=[])
        for variant in VARIANTS[1:]:
            weight[novel_ids] = torch.stack(variants[variant])
            picks[variant], _ = forced_choice(model, tok, rows, seed, [tables(i) for i in range(len(rows))])
        reference = []
        for i, row in enumerate(rows):
            for name, novel in mappings[i].items():
                weight[novel] = trained[name]
            reference.append(forced_choice(model, tok, [row], seed)[0][0])
            picks["copy"].append(forced_choice(model, tok, [row], seed, [tables(i)])[0][0])
    finally:
        weight[novel_ids] = original
    if not torch.equal(weight[novel_ids], original):
        raise AssertionError("the novel ids did not give the embedding rows back")
    return dict(candidates=cand, seen=seen, reference=reference, picks=picks)


def rule_rate(rows: list[dict], flags: list[bool]) -> dict:
    """Exact-match rate; ``same`` rows also get the two class recalls."""
    out = dict(accuracy=statistics.mean(float(flag) for flag in flags))
    if rows and rows[0]["rule"] == "same":
        yes = [float(flag) for row, flag in zip(rows, flags) if row["answer"] == "yes"]
        no = [float(flag) for row, flag in zip(rows, flags) if row["answer"] == "no"]
        out.update(yes=statistics.mean(yes), no=statistics.mean(no),
                   accuracy=statistics.mean([statistics.mean(yes), statistics.mean(no)]))
    return out


# -- identity ----------------------------------------------------------------
def _same_row(split: str, args: tuple, answer: str) -> dict:
    return dict(rule="same", split=split, args=list(args), query=f"same {' '.join(args)} ->", answer=answer)


def curriculum_wide(seed: int) -> dict:
    """The round-three world, with ``same`` trained on 32 symbols: 24 distinct equal pairs, not 8.

    Row counts do not change: 120 training "yes" rows (24 pairs x 5), 120 training "no"
    rows, 8 held-out equal pairs and 120 held-out "no" pairs. Every other rule is untouched.
    """
    data = common.curriculum(seed)
    rng = random.Random(seed + 4000)
    equal = [(name, name) for name in WIDE]
    rng.shuffle(equal)
    fresh = {"train": [], "combo": []}
    for pair in equal[:8]:
        fresh["combo"].append(_same_row("combo", pair, "yes"))
    for pair in equal[8:]:
        fresh["train"] += [_same_row("train", pair, "yes")] * 5
    pairs = [(a, b) for a in WIDE for b in WIDE if a != b]
    rng.shuffle(pairs)
    for index, pair in enumerate(pairs[:240]):
        split = "combo" if index < 120 else "train"
        fresh[split].append(_same_row(split, pair, "no"))
    rows = dict(data["rows"])
    for split in ("train", "combo"):
        merged = [row for row in data["rows"][split] if row["rule"] != "same"] + fresh[split]
        rng.shuffle(merged)
        rows[split] = merged
    held = [pair[0] for pair in equal[:8]]
    return dict(data, rows=rows, wide=list(WIDE), held_out_equal=held,
                train_queries=sorted(row["query"] for row in rows["train"]))


# Both curricula of the identity experiment get this many embedding rows, so the arms
# differ in the data only. The byte BPE stops by itself once every word is one token.
MODEL_VOCAB = 512


class VocabView:
    """A tokenizer seen with a larger ``vocab_size``; everything else is unchanged."""

    def __init__(self, tok, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        self._tok = tok

    def __getattr__(self, name):
        return getattr(self._tok, name)


def wide_tokenizer(rows: list[dict]) -> ByteBPETokenizer:
    """The round-three tokenizer, with every symbol one token in every form that occurs.

    The sixteen main symbols occur after a space and at the start of an answer; the
    extra symbols occur only inside ``same`` queries, after a space.
    """
    tok = ByteBPETokenizer.train_from_texts(
        [text for row in rows for text in (row["query"], row["answer"])],
        vocab_size=MODEL_VOCAB, min_frequency=1, regex_version="v2")
    words = [f" {name}" for name in WIDE] + list(common.SYMBOLS[:16]) + list(common.RULES) + ["yes", "no"]
    multi = [word for word in words if len(tok.encode(word, allow_special=False)) != 1]
    if multi:
        raise ValueError(f"tokenizer leaves words multi-token; raise VOCAB_SIZE: {multi}")
    return tok


def same_recalls(answers: list[dict], split: str) -> dict:
    """The two class recalls of the ``same`` rows of a split; balanced accuracy is their mean."""
    rows = [row for row in answers if row["split"] == split and row["rule"] == "same"]
    yes = [float(row["correct"]) for row in rows if row["answer"] == "yes"]
    no = [float(row["correct"]) for row in rows if row["answer"] == "no"]
    if not yes or not no:
        raise ValueError("the same rule needs both classes")
    return dict(yes=statistics.mean(yes), no=statistics.mean(no),
               balanced=statistics.mean([statistics.mean(yes), statistics.mean(no)]))


# -- panel -------------------------------------------------------------------
def panel_reply(draft: str, votes: list[str]) -> str:
    """Plurality of the panel; a tie keeps the draft."""
    count = Counter(votes)
    best = max(count.values())
    leaders = [reply for reply, hits in count.items() if hits == best]
    return leaders[0] if len(leaders) == 1 else draft


def panel_stats(rows: list[dict], draft: list[str], readings: tuple[list[float], list[float]],
                votes: list[list[str]]) -> list[dict]:
    """One record per row in the shape the round-three gate functions read.

    Suffix 1 is the draft and 2 the panel reply. An empty draft has no reading: it is
    stored as infinity, which the gate functions escalate first.
    """
    self_pe, first_entropy = readings
    stats = []
    for row, reply, pe, entropy, votes_i in zip(rows, draft, self_pe, first_entropy, votes, strict=True):
        second = panel_reply(reply, votes_i)
        first_right, second_right = reply == row["answer"], second == row["answer"]
        stats.append(dict(reply1=reply, reply2=second, correct1=first_right, correct2=second_right,
                          oracle=first_right or second_right, votes=list(votes_i),
                          self_pe=pe if math.isfinite(pe) else math.inf,
                          first_entropy=entropy if math.isfinite(entropy) else math.inf))
    return stats


def panel_entry(rows: list[dict], stats: list[dict], seed: int, split: str) -> dict:
    """The gate table of one split, in the shape the round-three gate script built."""
    indices = [i for i, row in enumerate(rows) if row["split"] == split]
    sub_rows, sub_stats = [rows[i] for i in indices], [stats[i] for i in indices]
    entry = dict(total=len(indices))
    for rule in (*RULED, "mix"):
        ids = [i for i, row in enumerate(sub_rows) if row["rule"] == rule]
        if ids:
            entry[rule] = dict(always1=gate._rate(ids, "correct1", sub_rows, sub_stats),
                               always2=gate._rate(ids, "correct2", sub_rows, sub_stats),
                               oracle=gate._rate(ids, "oracle", sub_rows, sub_stats))
    entry["surprise"] = {
        rule: dict(self_pe_wrong=gate._mean([i for i, s in enumerate(sub_stats)
                                             if sub_rows[i]["rule"] == rule and not s["correct1"]], "self_pe", sub_stats),
                   self_pe_right=gate._mean([i for i, s in enumerate(sub_stats)
                                             if sub_rows[i]["rule"] == rule and s["correct1"]], "self_pe", sub_stats))
        for rule in RULED}
    for rate in gate.RATES:
        entry[f"rate_{rate}"] = gate.score_split(sub_rows, sub_stats, rate, seed, split)
    return entry


__all__ = [
    "RULED", "TRANSFER", "SPECIAL_IDS", "VARIANTS", "NOVEL", "EXTRA", "WIDE", "PANEL",
    "bracketed", "bracket_candidates", "single_tokens", "bracket_tokenizer", "unused_ids",
    "novel_mapping", "forced_choice", "scale_to", "novel_vectors", "transfer", "rule_rate",
    "MODEL_VOCAB", "VocabView", "curriculum_wide", "wide_tokenizer", "same_recalls", "panel_reply", "panel_stats", "panel_entry",
]
