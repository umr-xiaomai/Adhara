"""Bounded, training-only error competition for supervised sleep rehearsal.

This is not an inference memory: it holds dataset indices and detached scalar
losses, never text, answers, tensors or model state. Quantile ranks make priority
insensitive to the absolute scale of the training objective. A uniform mixture
preserves coverage rather than letting a single surprising sample monopolize it.
"""

from __future__ import annotations

import math
import random


class ErrorReplayMemory:
    """FIFO admission with EMA error refresh and controlled sampling ablations."""

    def __init__(self, capacity: int, *, seed: int = 0, decay: float = 0.8,
                 uniform_mix: float = 0.2) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if not math.isfinite(decay) or not 0 <= decay < 1:
            raise ValueError("decay must be finite and in [0, 1)")
        if not math.isfinite(uniform_mix) or not 0 < uniform_mix <= 1:
            raise ValueError("uniform_mix must be finite and in (0, 1]")
        self.capacity = capacity
        self.decay = float(decay)
        self.uniform_mix = float(uniform_mix)
        self._errors: dict[int, float] = {}
        self._rng = random.Random(seed)

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(self._errors)

    def __len__(self) -> int:
        return len(self._errors)

    def observe(self, item: int, loss: float) -> None:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError("item must be a nonnegative dataset index")
        value = float(loss)
        if not math.isfinite(value) or value < 0:
            raise ValueError("loss must be finite and nonnegative")
        if item in self._errors:
            self._errors[item] = self.decay * self._errors[item] + (1 - self.decay) * value
            return
        if len(self._errors) == self.capacity:
            del self._errors[next(iter(self._errors))]
        self._errors[item] = value

    def probabilities(self, mode: str = "priority") -> dict[int, float]:
        if mode not in ("uniform", "priority", "shuffled"):
            raise ValueError("unknown replay mode")
        ids = self.ids
        if not ids:
            raise ValueError("cannot sample empty memory")
        n = len(ids)
        weights = {item: 1.0 / n for item in ids}
        if mode != "uniform" and n > 1:
            ordered = sorted(ids, key=self._errors.__getitem__)
            ranks: dict[int, float] = {}
            start = 0
            while start < n:
                end = start + 1
                while end < n and self._errors[ordered[end]] == self._errors[ordered[start]]:
                    end += 1
                rank = (start + end - 1) / 2 + 1
                for item in ordered[start:end]:
                    ranks[item] = rank
                start = end
            total = sum(ranks.values())
            values = [self.uniform_mix / n + (1 - self.uniform_mix) * ranks[item] / total
                      for item in ids]
            if mode == "shuffled":
                self._rng.shuffle(values)
            weights = dict(zip(ids, values))
        return weights

    def sample(self, count: int, *, mode: str = "priority") -> list[int]:
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= len(self):
            raise ValueError("count must be an integer within memory size")
        if count == 0:
            return []
        weights = self.probabilities(mode)
        result = []
        for _ in range(count):
            item = self._rng.choices(list(weights), weights=list(weights.values()), k=1)[0]
            result.append(item)
            del weights[item]
        return result
