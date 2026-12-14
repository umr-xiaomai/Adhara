"""Self-contained discovery lab benches, hypothesis inquiry, and switch planner for Adhara v4.4+."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from itertools import combinations, product
from pathlib import Path
from random import Random
from typing import Any, BinaryIO
from uuid import uuid4


class SensoryChannel(str, Enum):
    WORLD_EVENT = "WORLD_EVENT"


class NodeKind(IntEnum):
    CONCEPT = 5
    GIST_EPISODE = 7


class SourceType(IntEnum):
    DIRECT = 0
    TESTIMONY = 1
    INFERRED = 2


@dataclass(frozen=True, slots=True)
class TruthValue:
    f: float
    c: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.f <= 1.0 or not 0.0 <= self.c < 1.0:
            raise ValueError("truth requires 0 <= frequency <= 1 and 0 <= confidence < 1")

    def to_evidence(self) -> tuple[float, float]:
        weight = self.c / (1.0 - self.c)
        return self.f * weight, (1.0 - self.f) * weight

    @classmethod
    def from_evidence(cls, positive: float, negative: float) -> TruthValue:
        if min(positive, negative) < 0.0 or not all(map(math.isfinite, (positive, negative))):
            raise ValueError("evidence weights must be nonnegative and finite")
        total = positive + negative
        if not total:
            return cls(0.5, 0.0)
        confidence = min(total / (total + 1.0), math.nextafter(1.0, 0.0))
        return cls(positive / total, confidence)

    def revise(self, other: TruthValue) -> TruthValue:
        p1, n1 = self.to_evidence()
        p2, n2 = other.to_evidence()
        return self.from_evidence(p1 + p2, n1 + n2)


@dataclass(frozen=True, slots=True)
class SensoryFrame:
    timestamp: float
    channel: SensoryChannel
    source_type: SourceType
    event_roles: dict[str, str] | None = None
    attributes: tuple[str, ...] = ()
    salience_hint: float = 0.5
    truth: TruthValue | None = None
    turn_id: str | None = None


def atomic_write(
    path: Path,
    write: Callable[[BinaryIO], object],
    verify: Callable[[Path], None] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            if verify is not None:
                verify(temp)
            os.replace(temp, path)
            if os.name != "nt":
                try:
                    dir_fd = os.open(path.parent, os.O_RDONLY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
                except OSError:
                    pass
        finally:
            stream.close()
            temp.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class _GraphNode:
    node_id: int
    kind: NodeKind
    payload: str


@dataclass(frozen=True, slots=True)
class _CausalRule:
    conditions: tuple[int, ...]
    action_id: int | None
    result: int


class LabGraph:
    """Minimal in-memory causal graph used for bounded switch verification planning."""

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self._nodes: dict[int, _GraphNode] = {}
        self._index: dict[tuple[NodeKind, str], int] = {}
        self._rules: list[_CausalRule] = []
        self._next_id = 1

    def __enter__(self) -> LabGraph:
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None

    def find_node(self, kind: NodeKind, payload: str) -> int | None:
        return self._index.get((kind, payload))

    def get_node(self, node_id: int) -> _GraphNode | None:
        return self._nodes.get(node_id)

    def add_node(self, kind: NodeKind, payload: str) -> int:
        existing = self._index.get((kind, payload))
        if existing is not None:
            return existing
        node_id = self._next_id
        self._next_id += 1
        self._nodes[node_id] = _GraphNode(node_id=node_id, kind=kind, payload=payload)
        self._index[(kind, payload)] = node_id
        return node_id

    def add_rule(self, conditions: tuple[int, ...], result: int, action_id: int | None = None) -> None:
        rule = _CausalRule(conditions=conditions, action_id=action_id, result=result)
        if rule not in self._rules:
            self._rules.append(rule)

    def rules_for(self, result: int) -> list[_CausalRule]:
        return [rule for rule in self._rules if rule.result == result]


@dataclass(frozen=True, slots=True)
class DeliberationTrace:
    solved: bool
    plan_steps: tuple[dict[str, Any], ...]


class DeliberationEngine:
    """Minimal backward-chaining planner over LabGraph causal rules."""

    def deliberate(
        self,
        store: LabGraph,
        initial_facts: Iterable[tuple[int, int]],
        goal: tuple[int, int],
    ) -> DeliberationTrace:
        known = {fact[0] for fact in initial_facts}
        goal_id = goal[0]
        if goal_id in known:
            return DeliberationTrace(solved=True, plan_steps=())

        steps: list[dict[str, Any]] = []
        visiting: set[int] = set()

        def solve(target: int) -> bool:
            if target in known:
                return True
            if target in visiting:
                return False
            visiting.add(target)
            for rule in store.rules_for(target):
                saved_len = len(steps)
                saved_known = set(known)
                if all(solve(cond) for cond in rule.conditions):
                    known.add(target)
                    if rule.action_id is not None:
                        steps.append({"action_ids": (rule.action_id,), "result": (target, target)})
                    visiting.discard(target)
                    return True
                del steps[saved_len:]
                known.clear()
                known.update(saved_known)
            visiting.discard(target)
            return False

        solved = solve(goal_id)
        return DeliberationTrace(solved=solved, plan_steps=tuple(steps) if solved else ())


class _Bench:
    def __init__(self, kind: str, clock, lab_id: str | None) -> None:
        self.kind = kind
        self._clock = clock
        self._id = lab_id or uuid4().hex[:16]
        if not isinstance(self._id, str) or not self._id.isascii() or not self._id.isalnum() or len(self._id) > 32:
            raise ValueError("invalid lab identifier")
        self._sequence = 0

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "id": self._id}

    def _frame(self, action: str, subject: str, attributes: dict[str, Any], result: object, **details: Any) -> SensoryFrame:
        self._sequence += 1
        data = dict(attributes=attributes, output=result, **details)
        observation_id = f"{self._id}:{self._sequence}"
        return SensoryFrame(
            self._clock(),
            SensoryChannel.WORLD_EVENT,
            SourceType.DIRECT,
            event_roles={
                "LAB": self._id,
                "ACTION": action,
                "OBJECT": subject,
                "RESULT": str(result),
                "OBSERVATION": json.dumps(data, ensure_ascii=False, separators=(",", ":")),
            },
            attributes=tuple(f"{key}={value}" for key, value in attributes.items()),
            salience_hint=0.65,
            truth=TruthValue(1.0, 0.6),
            turn_id=observation_id,
        )


class SwitchBench(_Bench):
    def __init__(self, *, seed: int | None = None, clock=time.time, lab_id: str | None = None) -> None:
        super().__init__("switch", clock, lab_id)
        rng = Random(seed)
        self._switches = {f"sw_{index}": "OFF" for index in range(1, 6)}
        pair = sorted(rng.sample(tuple(self._switches), 2))
        self._condition = tuple((key, "ON") for key in pair)

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "goal": "lamp_LIT", "switches": self._switches.copy()}

    def _matches(self, attributes: Mapping[str, str]) -> bool:
        return all(attributes[key] == value for key, value in self._condition)

    def perform(self, action: Mapping[str, Any]) -> SensoryFrame:
        if action.get("type") != "TOGGLE":
            raise ValueError("unsupported experiment action")
        switch = action.get("switch_id")
        if switch not in self._switches:
            raise ValueError("unknown switch")
        previous = self._switches.copy()
        self._switches[switch] = "OFF" if previous[switch] == "ON" else "ON"
        return self._frame(
            "TOGGLE",
            switch,
            self._switches.copy(),
            "LIT" if self._matches(self._switches) else "DARK",
            previous=previous,
        )


class PatternBox(_Bench):
    def __init__(self, *, seed: int | None = None, clock=time.time, lab_id: str | None = None) -> None:
        super().__init__("pattern", clock, lab_id)
        rng = Random(seed)
        self._rule = rng.choice(("affine", "parity", "reverse"))
        self._coefficients = (
            rng.choice((-4, -3, -2, -1, 1, 2, 3, 4)),
            rng.randint(-4, 4),
            rng.randint(-6, 6),
        )
        self._parity_values = tuple(rng.sample(range(-6, 7), 2))

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "goal": "pattern_rule", "input_range": [-10, 10]}

    def perform(self, action: Mapping[str, Any]) -> SensoryFrame:
        inputs = action.get("inputs")
        if (
            action.get("type") != "PROBE_BOX"
            or type(inputs) not in (list, tuple)
            or len(inputs) != 2
            or any(type(value) is not int or not -10 <= value <= 10 for value in inputs)
        ):
            raise ValueError("the pattern box expects two integers between -10 and 10")
        x, y = inputs
        if self._rule == "affine":
            a, b, c = self._coefficients
            result: object = a * x + b * y + c
        elif self._rule == "parity":
            result = self._parity_values[(x + y) % 2]
        else:
            result = (y, x)
        return self._frame("PROBE_BOX", "pattern_box", {"x": x, "y": y}, result)


def make_lab(kind: str, *, seed: int | None = None, clock=time.time, lab_id: str | None = None) -> _Bench:
    if kind == "pattern":
        return PatternBox(seed=seed, clock=clock, lab_id=lab_id)
    if kind == "switch":
        return SwitchBench(seed=seed, clock=clock, lab_id=lab_id)
    raise ValueError(f"unsupported lab kind: {kind}")


@dataclass(slots=True)
class Hypothesis:
    hyp_id: str
    condition: tuple[tuple[str, str], ...]
    predicted_result: str
    support_count: int = 0
    contradict_count: int = 0
    truth: TruthValue = field(default_factory=lambda: TruthValue(0.5, 0.1))
    alternative: str = ""
    model: tuple[str | int, ...] = ()

    def predicts(self, attributes: Mapping[str, Any]) -> bool:
        return all(attributes.get(key) == value for key, value in self.condition)

    def expected(self, attributes: Mapping[str, Any]) -> object:
        if self.model:
            x, y = attributes["x"], attributes["y"]
            family, *parameters = self.model
            if family == "affine":
                a, b, c = parameters
                return a * x + b * y + c
            if family == "parity":
                return parameters[(x + y) % 2]
            return y, x
        return self.predicted_result if self.predicts(attributes) else self.alternative


def _as_output(value: object) -> object:
    return tuple(value) if type(value) is list else value


def _differs(first: Mapping[str, Any], second: Mapping[str, Any]) -> int:
    return sum(first.get(key) != second.get(key) for key in first.keys() | second.keys())


class InquiryEngine:
    """Information-gain hypothesis elimination for switch and pattern discovery labs."""

    _MAX_EXPERIMENTS = 48

    def __init__(self, store: LabGraph) -> None:
        self.store = store
        self.lab: _Bench | None = None
        self.status = "IDLE"
        self.discovery: dict[str, Any] | None = None
        self.hypotheses: list[Hypothesis] = []
        self.experiments: list[dict[str, Any]] = []
        self._public: dict[str, Any] = {}
        self._independent: set[tuple[Any, ...]] = set()
        self._verification: deque[str] = deque()
        self._reason: str | None = None

    def start(self, lab: _Bench) -> dict[str, Any]:
        public = lab.describe()
        kind = public["kind"]
        if kind not in ("switch", "pattern"):
            raise ValueError(f"unsupported inquiry kind: {kind}")
        self.lab = lab
        self._public = public
        self.status = "RUNNING"
        self.discovery = None
        self._reason = None
        self.experiments.clear()
        self._independent.clear()
        self._verification.clear()
        if kind == "switch":
            switches = sorted(public["switches"])
            self.hypotheses = [
                Hypothesis(" & ".join(part), tuple((key, "ON") for key in part), "LIT", alternative="DARK")
                for count in (1, 2)
                for part in combinations(switches, count)
            ]
        else:
            self.hypotheses = []
        return self.monitor()

    @property
    def _active(self) -> list[Hypothesis]:
        return [hyp for hyp in self.hypotheses if not hyp.contradict_count]

    @property
    def _context(self) -> str:
        return "lab_" + self._public["id"]

    @staticmethod
    def _select_next(
        candidates: list[dict[str, Any]],
        hypotheses: list[Hypothesis],
        *,
        reference: list[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        active = [hyp for hyp in hypotheses if not hyp.contradict_count]

        def rank(candidate: Mapping[str, Any]) -> tuple[int, int]:
            attributes = candidate["attributes"]
            predictions = Counter(hyp.expected(attributes) for hyp in active)
            split = (len(active) ** 2 - sum(votes ** 2 for votes in predictions.values())) // 2
            distance = min((_differs(attributes, item) for item in reference or ()), default=0)
            return split, -distance

        return max(candidates, key=rank, default=None)

    @staticmethod
    def _pattern_hypotheses(attributes: dict[str, Any], output: object) -> list[Hypothesis]:
        x, y = attributes["x"], attributes["y"]
        if type(output) is tuple:
            return [Hypothesis("reverse", (), "reverse", model=("reverse",))]
        hypotheses: list[Hypothesis] = []
        for a, b in product(range(-6, 7), repeat=2):
            c = int(output) - a * x - b * y
            hypotheses.append(Hypothesis(f"{a}x {b:+}y {c:+}", (), "affine", model=("affine", a, b, c)))
        for other in range(-10, 11):
            values = (other, int(output)) if (x + y) % 2 else (int(output), other)
            hypotheses.append(Hypothesis(f"parity {values}", (), "parity", model=("parity", *values)))
        return hypotheses

    def _candidates(self) -> list[dict[str, Any]]:
        if self._public["kind"] == "switch":
            keys = sorted(self._public["switches"])
            return [{"attributes": dict(zip(keys, states))} for states in product(("OFF", "ON"), repeat=len(keys))]
        return [
            {"attributes": {"x": x, "y": y}, "action": {"type": "PROBE_BOX", "inputs": [x, y]}}
            for x, y in product((0, 1, -1, 2, -2, 3, -3), repeat=2)
        ]

    @staticmethod
    def _key(attributes: Mapping[str, Any]) -> tuple[Any, ...]:
        return tuple(sorted(attributes.items()))

    def _next(self) -> tuple[dict[str, Any] | None, int | None]:
        assert self.lab is not None
        kind = self._public["kind"]
        previous = [entry["attributes"] for entry in self.experiments]
        if self._verification:
            return {"type": "TOGGLE", "switch_id": self._verification[0]}, 1
        available = [item for item in self._candidates() if self._key(item["attributes"]) not in self._independent]
        active = self._active
        if kind != "switch":
            item = self._select_next(available, active, reference=previous)
            if item is None:
                return None, None
            distance = min((_differs(item["attributes"], attrs) for attrs in previous), default=None)
            return item["action"], distance

        current = self.lab.describe()["switches"]
        neighbors = [item for item in available if _differs(item["attributes"], current) == 1]
        if len(active) == 1:
            outcomes = {entry["output"] for entry in self.experiments}
            confirming = [item for item in available if active[0].expected(item["attributes"]) not in outcomes]
            if confirming:
                available, neighbors = confirming, []
        local = self._select_next(neighbors, active, reference=[current])
        local_distinguishes = local is not None and len({hyp.expected(local["attributes"]) for hyp in active}) > 1
        destination = local if local_distinguishes else self._select_next(available, active, reference=[current])
        if destination is None:
            return None, None
        switch = next(key for key in current if destination["attributes"][key] != current[key])
        return {"type": "TOGGLE", "switch_id": switch}, 1

    def _observe(self, action: dict[str, Any]) -> dict[str, Any]:
        assert self.lab is not None
        frame = self.lab.perform(action)
        roles = frame.event_roles or {}
        if (
            frame.channel != SensoryChannel.WORLD_EVENT
            or frame.source_type != SourceType.DIRECT
            or roles.get("LAB") != self._public["id"]
            or roles.get("ACTION") != action["type"]
            or frame.turn_id is None
            or frame.truth is None
        ):
            raise ValueError("experiment action did not return a matching direct observation")
        return {
            **json.loads(roles["OBSERVATION"]),
            "observation_id": frame.turn_id,
            "source_type": frame.source_type.name,
            "timestamp": frame.timestamp,
            "truth": [frame.truth.f, frame.truth.c],
        }

    def _revise(self, entry: dict[str, Any]) -> None:
        attributes, output = entry["attributes"], _as_output(entry["output"])
        key = self._key(attributes)
        entry["independent"] = key not in self._independent
        if not entry["independent"]:
            return
        self._independent.add(key)
        if self._public["kind"] == "pattern" and len(self.experiments) == 1:
            self.hypotheses = self._pattern_hypotheses(attributes, output)
        for hyp in self._active:
            if hyp.expected(attributes) == output:
                hyp.support_count += 1
                hyp.truth = hyp.truth.revise(TruthValue(*entry["truth"]))
            else:
                hyp.contradict_count += 1

    def _consolidate(self, hypothesis: Hypothesis) -> None:
        kind = self._public["kind"]
        if kind == "switch":
            ctx_id = self.store.add_node(NodeKind.CONCEPT, self._context)
            goal_id = self.store.add_node(NodeKind.CONCEPT, self._public["goal"])
            cond_ids = [ctx_id]
            for switch, state in hypothesis.condition:
                cond_ids.append(self.store.add_node(NodeKind.CONCEPT, f"{switch}_{state}"))
            self.store.add_rule(tuple(cond_ids), goal_id)
            for entry in self.experiments:
                switch = entry["action"]["switch_id"]
                if entry["attributes"][switch] == "ON":
                    before_id = self.store.add_node(NodeKind.CONCEPT, f"{switch}_OFF")
                    action_id = self.store.add_node(NodeKind.CONCEPT, f"TOGGLE({switch})")
                    after_id = self.store.add_node(NodeKind.CONCEPT, f"{switch}_ON")
                    self.store.add_rule((before_id,), after_id, action_id=action_id)
        self.discovery = {
            "source_type": SourceType.DIRECT.name,
            "confidence": hypothesis.truth.c,
            "condition": hypothesis.condition,
            "model": hypothesis.model,
            "result": self._public["goal"],
        }
        self.status = "DISCOVERED"

    def step(self) -> dict[str, Any]:
        if self.status != "RUNNING":
            return self.monitor()
        action, distance = self._next()
        if action is None or len(self.experiments) >= self._MAX_EXPERIMENTS:
            self.status = "UNRESOLVED"
            self._reason = "insufficient_evidence"
            return self.monitor()
        confirming_switch = bool(self._verification)
        observation = self._observe(action)
        entry = dict(observation, action=action, controlled_changes=distance)
        self.experiments.append(entry)
        self._revise(entry)
        active = self._active
        if not active:
            self.status = "UNRESOLVED"
            self._reason = "contradicted_all_hypotheses"
            return self.monitor()
        if len(active) != 1 or active[0].support_count < 3 or active[0].truth.c < 0.8:
            return self.monitor()
        kind = self._public["kind"]
        if kind == "switch" and len({item["output"] for item in self.experiments}) < 2:
            return self.monitor()
        if kind == "switch":
            if confirming_switch:
                self._verification.popleft()
            else:
                first, second = (name for name, _ in active[0].condition)
                self._verification.extend(key for key, value in observation["attributes"].items() if value == "ON")
                self._verification.extend((first, first, second, first))
            if self._verification:
                return self.monitor()
        self._consolidate(active[0])
        return self.monitor()

    def monitor(self) -> dict[str, Any]:
        initial = [self._context] if self._public else []
        if self._public.get("kind") == "switch":
            initial.extend(f"{key}_{value}" for key, value in self._public["switches"].items())
        return {
            "kind": self._public.get("kind"),
            "puzzle_id": self._public.get("id"),
            "goal": self._public.get("goal"),
            "status": self.status,
            "initial_facts": initial,
            "remaining_hypotheses": len(self._active),
            "discovery": deepcopy(self.discovery),
            "reason": self._reason,
        }

    def snapshot(self) -> dict[str, Any] | None:
        if self.lab is None:
            return None
        return deepcopy(
            {
                "lab_id": self._public["id"],
                "status": self.status,
                "discovery": self.discovery,
                "experiments": self.experiments,
                "verification": list(self._verification),
                "reason": self._reason,
            }
        )

    def restore(self, lab: _Bench, state: dict[str, Any]) -> dict[str, Any]:
        if lab.describe()["id"] != state.get("lab_id"):
            raise ValueError("saved inquiry state does not match lab id")
        self.start(lab)
        for entry in deepcopy(state["experiments"]):
            replayed = self._observe(entry["action"])
            if any(replayed.get(key) != entry.get(key) for key in ("attributes", "output", "previous")):
                raise ValueError("saved experiment observation cannot be reproduced")
            self.experiments.append(entry)
            self._revise(entry)
        self._verification = deque(state.get("verification", ()))
        self.status = state["status"]
        self._reason = state.get("reason")
        self.discovery = deepcopy(state.get("discovery"))
        return self.monitor()
