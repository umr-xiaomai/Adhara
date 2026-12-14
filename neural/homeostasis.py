"""Standalone physiological homeostasis & temperament state for Project Adhara v4.x."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from math import exp, isfinite
from typing import Any


class ConsciousnessState(IntEnum):
    AWAKE = 0
    DROWSY = 1
    ONLINE_SLEEP = 2
    OFFLINE_HIBERNATION = 3


@dataclass(frozen=True, slots=True)
class SpeechMood:
    energy: float
    valence: float
    inhibition_threshold: float


def _bound(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return min(high, max(low, value))


@dataclass(frozen=True, slots=True)
class TemperamentGenome:
    emotional_reactivity: float = 0.5
    curiosity_gain: float = 0.5
    social_baseline: float = 0.5
    grudge_retention: float = 0.5
    impulsivity: float = 0.5
    skepticism_bias: float = 0.5

    @classmethod
    def from_profile(cls, profile: dict[str, Any]) -> TemperamentGenome:
        genome = profile.get("temperament_genome", {})
        values = {name: float(genome.get(name, 0.5)) for name in cls.__dataclass_fields__}
        if any(not isfinite(value) or not 0.0 <= value <= 1.0 for value in values.values()):
            raise ValueError("temperament values must be finite and between 0 and 1")
        return cls(**values)


class Homeostasis:
    def __init__(self, profile: dict[str, Any], *, clock=time.time, reply_timeout: float = 30.0) -> None:
        self.clock = clock
        self.genome = TemperamentGenome.from_profile(profile)
        self.time_scale = float(profile.get("time_scale", 1.0))
        if not isfinite(self.time_scale) or self.time_scale <= 0.0:
            raise ValueError("time scale must be positive and finite")
        if not isfinite(reply_timeout) or reply_timeout <= 0.0:
            raise ValueError("reply timeout must be positive and finite")
        self.reply_timeout = reply_timeout
        self.energy = 1.0
        self.boredom = 0.0
        self.valence = 0.0
        self.social_drive = 0.3 + 0.5 * self.genome.social_baseline
        self._stimuli: deque[Any] = deque(maxlen=24)
        self.reset_transient(self.clock())

    def reset_transient(self, now: float) -> None:
        self.reply_deadline: float | None = None
        self.missed_replies = 0
        self._last_tick = now
        self._background_valence = 0.0
        self._social_evidence = 0.0
        self._stimuli.clear()

    @property
    def speech_inhibition_threshold(self) -> float:
        return 0.20 + 0.55 * max(0.0, -self.valence) + 0.30 * max(0.0, 0.3 - self.energy)

    @property
    def trust_baseline(self) -> float:
        return _bound(0.7 - 0.5 * self.genome.skepticism_bias + 0.2 * self._social_evidence, 0.05, 0.95)

    @property
    def social_initiative(self) -> bool:
        limit = 0.78 - 0.18 * self.genome.impulsivity
        return self.social_drive > limit and self.valence > -0.2 and self.reply_deadline is None

    def values(self) -> tuple[float, float, float, float]:
        return self.energy, self.boredom, self.valence, self.social_drive

    def restore(self, values: tuple[float, float, float, float]) -> None:
        energy, boredom, valence, social_drive = values
        if any(not isfinite(value) for value in values):
            raise ValueError("homeostasis values must be finite")
        self.energy = _bound(energy)
        self.boredom = _bound(boredom)
        self.valence = _bound(valence, -1.0)
        self.social_drive = _bound(social_drive)

    def tick(
        self,
        now: float | None = None,
        *,
        state: ConsciousnessState = ConsciousnessState.AWAKE,
        cognitive_load: float = 0.0,
    ) -> None:
        now = self.clock() if now is None else now
        if not isfinite(now):
            raise ValueError("homeostasis time must be finite")
        elapsed = max(0.0, now - self._last_tick)
        self._last_tick = max(now, self._last_tick)
        awake = state in (ConsciousnessState.AWAKE, ConsciousnessState.DROWSY)
        step = elapsed * self.time_scale
        if awake:
            effort = 1.0 + 0.8 * _bound(cognitive_load)
            self.energy = _bound(self.energy - (effort * step) / (16.0 * 3600.0))
            curiosity_rate = (0.13 + 0.5 * self.genome.curiosity_gain) / 60.0
            self.boredom = 1.0 - (1.0 - self.boredom) * exp(-curiosity_rate * step)
            social_rate = (0.15 + 0.25 * self.genome.social_baseline) / 60.0
            self.social_drive = 1.0 - (1.0 - self.social_drive) * exp(-social_rate * step)
            self._expire_reply(now)
        else:
            self.energy = _bound(self.energy + elapsed * 0.95 / (8.0 * 3600.0))

        retention = 30.0 + 250.0 * self.genome.grudge_retention if self.valence < 0 else 100.0
        self._background_valence *= exp(-step / 1800.0)
        self.valence = self._background_valence + (self.valence - self._background_valence) * exp(-step / retention)

    def expect_reply(self, now: float | None = None) -> None:
        now = self.clock() if now is None else now
        self._expire_reply(now)
        if self.reply_deadline is None:
            self.reply_deadline = now + self.reply_timeout

    def _expire_reply(self, now: float) -> None:
        if self.reply_deadline is None or now < self.reply_deadline:
            return
        self.reply_deadline = None
        self.missed_replies += 1
        if self.missed_replies == 2:
            self.social_drive *= 0.2
            self.valence = _bound(self.valence - 0.15, -1.0)
            self.missed_replies = 0

    def react(self, reward: float, *, social: bool = False) -> None:
        if not isfinite(reward) or not -1.0 <= reward <= 1.0:
            raise ValueError("emotional feedback must be between -1 and 1")
        change = (0.16 + 0.32 * self.genome.emotional_reactivity) * reward
        self.valence = _bound(self.valence + change, -1.0)
        self._background_valence = _bound(self._background_valence * 0.94 + 0.06 * reward, -0.6, 0.6)
        if reward > 0:
            self.boredom *= 1.0 - 0.45 * reward
        if social:
            self._social_evidence = _bound(0.8 * self._social_evidence + 0.2 * reward, -1.0)

    def speech_mood(self) -> SpeechMood:
        return SpeechMood(self.energy, self.valence, self.speech_inhibition_threshold)

    def monitor(self) -> dict[str, Any]:
        return {
            "energy": self.energy,
            "boredom": self.boredom,
            "valence": self.valence,
            "social_drive": self.social_drive,
            "threshold": self.speech_inhibition_threshold,
            "trust_baseline": self.trust_baseline,
            "expect_reply": self.reply_deadline is not None,
        }
