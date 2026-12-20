"""Counterfactual episodes and causal answer scoring for memory recall."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import os
from random import Random
from typing import Any

import torch
import torch.nn.functional as F

from .config import EOS_ID, PAD_ID
from .tokenizer import ByteBPETokenizer


@dataclass(frozen=True)
class RecallCase:
    kind: str
    turns: tuple[tuple[str, str], ...]
    question: str
    answer: str
    foil: str


@cache
def _episodes() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "evaluation" / "recall_episodes.json"
    return json.loads(path.read_text(encoding="utf-8"))


@cache
def _training_cases(filename: str) -> list[tuple[RecallCase, RecallCase]]:
    """External JSONL. Both histories must support opposite answers to one query."""
    pairs = []
    with Path(filename).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or not isinstance(record.get("answers"), list) or (
                len(record["answers"]) != 2 or not isinstance(record.get("histories"), list)
                or len(record["histories"]) != 2 or not isinstance(record.get("kind", "direct"), str)
            ):
                raise ValueError("expected two answers and two histories")
            q = record.get("question")
            a, b = record["answers"]
            kind = record.get("kind", "direct")
            if not all(isinstance(x, str) and x.strip() for x in (q, a, b)) or a.strip() == b.strip():
                raise ValueError("invalid recall question or answer choices")
            branches = []
            for history, target, foil in zip(record["histories"], (a, b), (b, a), strict=True):
                if not isinstance(history, list) or not all(
                    isinstance(turn, list) and len(turn) == 2 for turn in history
                ):
                    raise ValueError("expected a list of user/reply pairs")
                turns = tuple((user, reply) for user, reply in history)
                if not turns or not all(isinstance(u, str) and u and isinstance(r, str) for u, r in turns):
                    raise ValueError("invalid recall history")
                branches.append(RecallCase(kind, turns, q, target, foil))
            if branches[0].turns == branches[1].turns:
                raise ValueError("counterfactual histories must differ")
            pairs.append((branches[0], branches[1]))
    if not pairs:
        raise ValueError("empty recall curriculum")
    return pairs


def recall_pair(
    index: int, *, split: str = "train", seed: int = 42
) -> tuple[RecallCase, RecallCase]:
    """Generate opposite memories for the same question and answer choices."""
    if split not in ("train", "eval"):
        raise ValueError("split must be 'train' or 'eval'")

    kind = ("direct", "distractor", "correction")[index % 3]
    rng = Random(f"{seed}:{index}")
    if split == "train":
        if filename := os.environ.get("ADHARA_RECALL_DATA"):
            pairs = _training_cases(filename)
            return pairs[index % len(pairs)]
        # Fresh arbitrary bindings, independent of the held-out language probes.
        # Reverse the answer for the same question to cancel context-free priors.
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ"
        subject = "".join(rng.choices(alphabet, k=4))
        question = subject + rng.choice(("?", chr(0xff1f)))
        a, b, noise = rng.sample(range(1000, 10000), 3)
        def lesson(value, foil):
            facts = [(subject + "=" + str(value), "")]
            if kind == "correction":
                facts.insert(0, (subject + "=" + str(foil), ""))
            if kind == "distractor":
                facts.append((subject[::-1] + "_" + "=" + str(noise), ""))
            return RecallCase(kind, tuple(facts), question, str(value), str(foil))
        return lesson(a, b), lesson(b, a)
    data = _episodes()
    scenario = rng.choice(data["scenarios"])
    subject = rng.choice(scenario["subjects"])
    pool = scenario[split]
    question = rng.choice(pool["questions"]).format(subject=subject)
    first, second = rng.sample(pool["values"], 2)
    ack = scenario.get("acknowledgment", data["acknowledgment"])
    distractor_pool = scenario.get("distractors", data["distractors"])
    distractor = ((rng.choice(distractor_pool), ack),) if kind == "distractor" else ()

    def make_case(answer: str, foil: str) -> RecallCase:
        initial = foil if kind == "correction" else answer
        fact = scenario["fact"].format(subject=subject, value=initial)
        turns = ((fact, ack),) + distractor
        if kind == "correction":
            correction = scenario["correction"].format(subject=subject, value=answer)
            turns += ((correction, ack),)
        return RecallCase(kind, turns, question, answer, foil)

    return make_case(first, second), make_case(second, first)


def transfer_pair(index: int, *, seed: int = 42) -> tuple[RecallCase, RecallCase]:
    """Same query, opposite rules. The last demonstration corrects a stale example.

    All queries use fresh inputs. Both output labels occur in both lessons, so
    copying the last value or recognizing the task name cannot solve the pair.
    """
    rng = Random(f"transfer:{seed}:{index}")
    name = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=4))
    labels = rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", 2)
    axis = rng.randrange(2)
    # Mix comparison and parity tasks and vary the order of the correct answers.

    def category(x: int, y: int) -> int:
        if index % 3 == 0:
            return int(x > y)
        if index % 3 == 1:
            return (x, y)[axis] % 2
        return int(x == y)

    groups = [[], []]
    for x in range(10):
        for y in range(10):
            groups[category(x, y)].append(f"{name} {x} {y}")
    for group in groups:
        rng.shuffle(group)
    target = rng.randrange(2)
    query = groups[target].pop()
    correction_class = rng.randrange(2)
    corrected = groups[correction_class].pop()
    examples = [(group.pop(), cls) for cls, group in enumerate(groups) for _ in range(2)]
    rng.shuffle(examples)

    def lesson(flip: int) -> RecallCase:
        answer, foil = labels[target ^ flip], labels[(1 - target) ^ flip]
        turns = [(corrected, labels[(1 - correction_class) ^ flip])]
        turns.extend((q, labels[cls ^ flip]) for q, cls in examples)
        turns.append((corrected, labels[correction_class ^ flip]))
        return RecallCase("transfer", tuple(turns), query, answer, foil)

    return lesson(0), lesson(1)


def encode_recall(
    case: RecallCase,
    tokenizer: ByteBPETokenizer,
    device: torch.device | str,
    *,
    with_history: bool = False,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
    """Encode separate writes and two answer-first, teacher-forced query rows."""
    writes = tuple(
        torch.tensor([tokenizer.encode_chat_turn(*turn)], dtype=torch.long, device=device)
        for turn in case.turns
    )
    prompt = tokenizer.encode_conversation_prompt(
        case.question,
        recent_turns=case.turns if with_history else None,
        autonomous=False,
    )
    tails = [
        tokenizer.encode(value, allow_special=False) + [EOS_ID]
        for value in (case.answer, case.foil)
    ]
    max_tail = max(map(len, tails))
    # The final prompt token predicts the first answer token.
    prompt_mask = [PAD_ID] * (len(prompt) - 1)
    inputs, labels = [], []
    for tail in tails:
        padding = [PAD_ID] * (max_tail - len(tail))
        inputs.append(prompt + tail[:-1] + padding)
        labels.append(prompt_mask + tail + padding)
    return (
        writes,
        torch.tensor(inputs, dtype=torch.long, device=device),
        torch.tensor(labels, dtype=torch.long, device=device),
    )


def answer_scores(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Return the mean target log probability of each candidate in fp32."""
    token_nll = F.cross_entropy(
        logits.float().flatten(0, 1),
        targets.reshape(-1),
        ignore_index=PAD_ID,
        reduction="none",
    ).reshape_as(targets)
    return -token_nll.sum(dim=-1) / targets.ne(PAD_ID).sum(dim=-1).clamp_min(1)


def recall_loss(logits: torch.Tensor, targets: torch.Tensor, *, prior_margin: torch.Tensor | None = None) -> torch.Tensor:
    """Combine answer cross-entropy and a contrastive loss on the score margin."""
    answer, foil = answer_scores(logits, targets)
    margin = answer - foil
    loss = -answer + F.softplus(-margin)
    if prior_margin is not None:
        # Give credit for a change in the right direction due to this
        # particular write, even when the base model already favors a label.
        gain = margin - prior_margin.detach()
        loss = loss + F.softplus(0.5 - gain)
    return loss
