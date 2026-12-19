"""Counterfactual episodes and causal answer scoring for memory recall."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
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
    path = Path(__file__).resolve().parents[1] / "config" / "recall_episodes.json"
    return json.loads(path.read_text(encoding="utf-8"))


def recall_pair(
    index: int, *, split: str = "train", seed: int = 42
) -> tuple[RecallCase, RecallCase]:
    """Generate opposite memories for the same question and answer choices."""
    if split not in ("train", "eval"):
        raise ValueError("split must be 'train' or 'eval'")

    kind = ("direct", "distractor", "correction")[index % 3]
    rng = Random(f"{seed}:{index}")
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


def recall_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Combine answer cross-entropy and a contrastive loss on the score margin."""
    answer, foil = answer_scores(logits, targets)
    return -answer + F.softplus(foil - answer)
