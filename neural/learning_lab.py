"""Run one bounded, tenant-local discovery task at a time."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from secrets import randbits
from uuid import uuid4

from ._lab_runtime import (
    DeliberationEngine,
    Hypothesis,
    InquiryEngine,
    LabGraph,
    NodeKind,
    SensoryChannel,
    SourceType,
    atomic_write,
    make_lab,
)
from .tenant_memory import user_storage_key


_KINDS = ("switch", "pattern")
_QUESTIONS = {
    "switch": "Which switches must be on to light the lamp?",
    "pattern": "How does the pattern box map (x, y) to its output?",
}


def _idle() -> dict:
    return {"task_id": None, "kind": None, "status": "idle", "used": 0, "budget": 0, "steps": []}


class _ResumedInquiry(InquiryEngine):
    def __init__(self, store: LabGraph, history: list[dict], entry: dict) -> None:
        super().__init__(store)
        self._recorded = iter(history)
        self._entry = entry

    def _observe(self, action: dict) -> dict:
        # V3 restore rebuilds hypotheses from the journal without repeating sandbox actions.
        recorded = next(self._recorded, None)
        if recorded is not None:
            return recorded
        self._entry["action"] = action
        return super()._observe(action)


def _resume_scene(lab, history: list[dict], step: int) -> None:
    # The audit index stays unique even if an interrupted action emitted a frame.
    lab._sequence = step - 1
    if history and lab.describe()["kind"] == "switch":
        lab._switches = history[-1]["attributes"].copy()


def _scene(task: dict, phase: str):
    report = task["report"]
    suffix = "D" if phase == "discovery" else "V"
    scene_id = report["task_id"][:-1] + suffix
    return make_lab(report["kind"], seed=int(task["seed"], 16), lab_id=scene_id)


def _switch_checks(store: LabGraph, discovery: dict, initial: dict) -> list[dict]:
    facts = {identifier for label in discovery["initial_facts"]
             if (identifier := store.find_node(NodeKind.CONCEPT, label)) is not None}
    goal = store.find_node(NodeKind.CONCEPT, discovery["goal"])
    trace = DeliberationEngine().deliberate(store, ((node, node) for node in facts), (goal, goal))
    switches = {store.find_node(NodeKind.CONCEPT, f"TOGGLE({key})"): key for key in initial}
    order = [switches.get(identifier) for step in trace.plan_steps for identifier in step["action_ids"]]
    condition = discovery["discovery"]["condition"]
    required = {name for name, _ in condition}
    if not trace.solved or len(order) != len(required) or set(order) != required:
        raise ValueError("deliberation did not produce a plan for the inferred switch rule")

    states = initial.copy()
    rule = Hypothesis("verification", tuple(condition), "LIT", alternative="DARK")
    checks = []
    for switch in order:
        states[switch] = "OFF" if states[switch] == "ON" else "ON"
        checks.append({"action": {"type": "TOGGLE", "switch_id": switch},
                       "attributes": states.copy(), "expected": rule.expected(states)})
    if not checks or checks[-1]["expected"] != "LIT":
        raise ValueError("deliberation plan does not reach the lamp goal")
    return checks


def _pattern_checks(discovery: dict, bounds: list[int], history: list[dict]) -> list[dict]:
    low, high = bounds
    seen = {tuple(record["action"]["inputs"]) for record in history}
    # Vary each coordinate separately, preserving parity once and changing it once.
    for x, y in product(range(low, high - 1), range(high - 1, low - 1, -1)):
        probes = ((x, y), (x + 2, y), (x, y + 1))
        if all(a != b and (a, b) not in seen for a, b in probes):
            break
    else:
        raise ValueError("no unseen pattern inputs for verification")

    rule = Hypothesis("verification", (), "", model=tuple(discovery["model"]))
    checks = []
    for x, y in probes:
        attributes = {"x": x, "y": y}
        expected = rule.expected(attributes)
        checks.append({"action": {"type": "PROBE_BOX", "inputs": [x, y]}, "attributes": attributes,
                       "expected": list(expected) if isinstance(expected, tuple) else expected})
    return checks


def _answer(kind: str, discovery: dict) -> str:
    if kind == "switch":
        names = " and ".join(name for name, _ in discovery["condition"])
        return f"The lamp lights exactly when {names} are ON."
    family, *parameters = discovery["model"]
    if family == "affine":
        a, b, c = parameters
        return f"The box returns {a}*x {b:+}*y {c:+}."
    if family == "parity":
        even, odd = parameters
        return f"The box returns {even} when x + y is even and {odd} when x + y is odd."
    return "The box returns (y, x)."


class LearningLab:
    """Persist every action and return snapshots for one user's current task."""

    def __init__(self, soul_dir: Path, user_id: str) -> None:
        self._path = Path(soul_dir).resolve() / "learning_lab" / f"{user_storage_key(user_id)}.json"

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # The lock has its own inode so replacement and reset cannot bypass it.
        with self._path.with_suffix(".lock").open("a+b") as stream:
            if os.name == "nt":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            yield

    def _load(self) -> dict:
        try:
            task = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"report": _idle()}
        except ValueError:
            task = None
        report = task.get("report") if isinstance(task, dict) else None
        if (isinstance(report, dict) and task.get("version") == 1
                and isinstance(report.get("task_id"), str) and report.get("kind") in _KINDS
                and report.get("status") in ("running", "verified", "failed", "cancelled")
                and isinstance(report.get("steps"), list) and type(report.get("used")) is int
                and type(report.get("budget")) is int and len(report["steps"]) == report["used"] <= report["budget"]):
            if report["status"] == "running" and report["used"] == report["budget"]:
                report.update(status="failed", reason="budget_exhausted")
            return task
        return {"report": dict(_idle(), status="failed", reason="invalid_checkpoint")}

    def _save(self, task: dict) -> None:
        encoded = json.dumps(task, separators=(",", ":"), allow_nan=False).encode("utf-8")
        atomic_write(self._path, lambda stream: stream.write(encoded))

    def start(self, kind: str, *, seed: int | None = None, budget: int = 32) -> dict:
        """Start an allowed task, or return the existing running or verified request."""
        if type(kind) is not str or kind not in _KINDS:
            raise ValueError("kind must be switch or pattern")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer or None")
        if type(budget) is not int or budget < 1:
            raise ValueError("budget must be a positive integer")
        requested_seed = None if seed is None else hex(seed)
        with self._locked():
            task = self._load()
            report = task["report"]
            if report["status"] in ("running", "verified"):
                if (report["kind"], task.get("requested_seed"), report["budget"]) == (kind, requested_seed, budget):
                    return report
                if report["status"] == "running":
                    raise ValueError("cancel or reset the running task before starting a different one")
            report = dict(_idle(), task_id=uuid4().hex, kind=kind, status="running", phase="discovery", budget=budget)
            self._save({"version": 1, "seed": hex(randbits(64)) if requested_seed is None else requested_seed,
                        "requested_seed": requested_seed, "inquiry": None, "report": report})
            return report

    def status(self) -> dict:
        if not self._path.exists():
            return _idle()
        with self._locked():
            return self._load()["report"]

    def advance(self, steps: int = 1) -> dict:
        """Attempt up to `steps` sandbox actions, checkpointing after each attempt."""
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        report = self.status()
        task_id = report["task_id"]
        for _ in range(steps):
            if report["status"] != "running":
                break
            with self._locked():
                task = self._load()
                report = task["report"]
                if report["task_id"] != task_id or report["status"] != "running":
                    break
                self._step(task)
        return report

    def cancel(self) -> dict:
        if not self._path.exists():
            return _idle()
        with self._locked():
            task = self._load()
            report = task["report"]
            if report["status"] == "running":
                report.update(status="cancelled", reason="cancelled_by_user")
                self._save(task)
            return report

    def reset(self) -> dict:
        if self._path.exists():
            with self._locked():
                self._path.unlink(missing_ok=True)
        return _idle()

    def _step(self, task: dict) -> None:
        report = task["report"]
        report["used"] += 1
        entry = {"step": report["used"], "phase": report["phase"], "interrupted": True}
        report["steps"].append(entry)
        # Reserve the attempt before touching the bench so a crash cannot refund it.
        self._save(task)
        try:
            if report["phase"] == "discovery":
                self._discover(task, entry)
            else:
                self._verify(task, entry)
        except Exception as error:
            entry["error"] = f"{type(error).__name__}: {error}"[:300]
            report.update(status="failed", reason=f"{entry['phase']}_error")
        del entry["interrupted"]
        if report["status"] == "running" and report["used"] == report["budget"]:
            report.update(status="failed", reason="budget_exhausted")
        self._save(task)

    @staticmethod
    def _discover(task: dict, entry: dict) -> None:
        report = task["report"]
        lab = _scene(task, "discovery")
        public = lab.describe()
        entry["scene_id"] = public["id"]
        saved = task["inquiry"]
        history = [] if saved is None else saved["experiments"]
        with LabGraph() as store:
            inquiry = _ResumedInquiry(store, history, entry)
            if saved is None:
                inquiry.start(lab)
            else:
                inquiry.restore(lab, saved)
            _resume_scene(lab, history, entry["step"])
            result = inquiry.step()
            task["inquiry"] = inquiry.snapshot()
            if len(inquiry.experiments) > len(history):
                entry.update(inquiry.experiments[-1])
            entry["remaining_hypotheses"] = result["remaining_hypotheses"]
            if result["status"] == "UNRESOLVED":
                report.update(status="failed", reason="inquiry_unresolved", detail=result["reason"])
            elif result["status"] == "DISCOVERED":
                if report["kind"] == "switch":
                    checks = _switch_checks(store, result, public["switches"])
                else:
                    checks = _pattern_checks(result["discovery"], public["input_range"], inquiry.experiments)
                report.update(phase="verification", verification_plan=checks)

    @staticmethod
    def _verify(task: dict, entry: dict) -> None:
        report = task["report"]
        plan = report["verification_plan"]
        history = [step for step in report["steps"] if step.get("matched") is True]
        check = plan[len(history)]
        lab = _scene(task, "verification")
        scene_id = lab.describe()["id"]
        _resume_scene(lab, history, entry["step"])
        action = check["action"]
        entry.update(scene_id=scene_id, action=action, expected=check["expected"])
        frame = lab.perform(action)
        roles = frame.event_roles or {}
        if (frame.channel != SensoryChannel.WORLD_EVENT or frame.source_type != SourceType.DIRECT
                or roles.get("LAB") != scene_id or roles.get("ACTION") != action["type"]
                or frame.turn_id is None or frame.truth is None):
            raise ValueError("verification requires a direct observation from the independent scene")
        seen = json.loads(roles["OBSERVATION"])
        entry.update(attributes=seen["attributes"], output=seen["output"], observation_id=frame.turn_id,
                     source_type=frame.source_type.name, timestamp=frame.timestamp, truth=[frame.truth.f, frame.truth.c])
        if "previous" in seen:
            entry["previous"] = seen["previous"]
        entry["matched"] = entry["attributes"] == check["attributes"] and entry["output"] == check["expected"]
        if not entry["matched"]:
            report.update(status="failed", reason="verification_mismatch")
        elif len(history) + 1 == len(plan):
            kind = report["kind"]
            report.update(status="verified", question=_QUESTIONS[kind], answer=_answer(kind, task["inquiry"]["discovery"]))
