"""Bounded learning operations. The session lock covers all model and ledger changes."""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .config import AI_ID, MEM_ID, USER_ID
from .evidence import EvidenceCorruptionError, EvidenceLedger, normalize_question
from .learning_lab import LearningLab
from .tenant_memory import UserMemorySlot, sanitize_user_id

if TYPE_CHECKING:
    from .serve import NeuralSoulSession


@cache
def _implicit_feedback_rules() -> tuple[int, tuple[tuple[str, re.Pattern[str]], ...]]:
    path = Path(__file__).resolve().parents[1] / "config" / "implicit_feedback_rules.json"
    if not path.is_file():
        return 240, ()
    raw = json.loads(path.read_text(encoding="utf-8"))
    max_chars = int(raw.get("max_chars", 240))
    compiled = tuple(
        (str(item["kind"]), re.compile(str(item["pattern"]), re.IGNORECASE))
        for item in raw.get("rules", ())
        if isinstance(item, dict) and item.get("kind") and item.get("pattern")
    )
    return max_chars, compiled


@cache
def _correction_pattern() -> re.Pattern[str] | None:
    path = Path(__file__).resolve().parents[1] / "config" / "implicit_feedback_rules.json"
    pattern = json.loads(path.read_text(encoding="utf-8")).get("answer_correction") if path.is_file() else None
    return re.compile(pattern, re.IGNORECASE) if pattern else None


def explicit_correction(text: str) -> str | None:
    pattern = _correction_pattern()
    match = pattern.fullmatch(text.strip()) if pattern and len(text) <= 240 else None
    if not match:
        return None
    return next((value.strip() for value in match.groups() if value and value.strip()), None)


def detect_implicit_dissatisfaction(text: str) -> str | None:
    """Detect natural conversational pushback signaling the previous model reply missed the mark."""
    cleaned = str(text or "").strip()
    max_chars, rules = _implicit_feedback_rules()
    if not cleaned or len(cleaned) > max_chars:
        return None
    for kind, pattern in rules:
        if pattern.search(cleaned):
            return kind
    return None


class UserRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    user_id: str = Field(default="default", min_length=1, max_length=128)


Question = Annotated[str, StringConstraints(min_length=1, max_length=512)]


class LookupRequest(UserRequest):
    question: Question
    as_of: float | None = Field(default=None, ge=0)
    semantic: bool = False
    min_score: float = Field(default=0.78, ge=0.0, le=1.0)


class TeachRequest(UserRequest):
    question: Question
    answer: str = Field(min_length=1, max_length=2048)


class PreferRequest(UserRequest):
    prompt: Question
    chosen: str = Field(min_length=1, max_length=2048)
    rejected: str = Field(min_length=1, max_length=2048)
    chosen_thought: str | None = Field(default=None, max_length=2048)


class GrowExpertRequest(UserRequest):
    label: str = Field(min_length=1, max_length=128)
    seed_text: str | None = Field(default=None, max_length=2048)
    rank: int | None = Field(default=None, ge=4, le=256, strict=True)
    freeze_existing: bool = True


class StartRequest(UserRequest):
    kind: Literal["switch", "pattern"]
    budget: int = Field(default=32, ge=1, le=128, strict=True)
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1, strict=True)


class TaskRequest(UserRequest):
    task_id: str = Field(min_length=1, max_length=64)


class NextRequest(UserRequest):
    steps: int = Field(default=1, ge=1, le=32, strict=True)


class AdvanceRequest(TaskRequest, NextRequest):
    pass


class LearningLoop:
    def __init__(self, session: NeuralSoulSession) -> None:
        self.session = session
        self.last_sleep = session.meta.get("last_sleep")

    def ledger(self, uid: str) -> EvidenceLedger:
        return EvidenceLedger(self.session.soul_dir, uid)

    def lab(self, uid: str) -> LearningLab:
        return LearningLab(self.session.soul_dir, uid)

    def reconcile_replay(self) -> int:
        """Drop obsolete targets after a crash or an upgrade from unkeyed feedback."""
        s = self.session
        active = self.ledger("default").active_answers()
        episodes = s.replay_buffer.episodes
        previous_count = len(episodes)

        def current(ep) -> bool:
            if ep.source not in {"human_correction", "positive_feedback", "verified_lab"}:
                return True
            ids = ep.token_ids
            if USER_ID not in ids or AI_ID not in ids:
                return False
            end = ids.index(AI_ID)
            key = ep.evidence_key
            if not key:
                stop = ids.index(MEM_ID) if MEM_ID in ids else end
                key = s.tokenizer.decode(ids[ids.index(USER_ID) + 1:stop], skip_special=True).strip()
                if key not in active:
                    return True  # Pre-ledger feedback with no subsequent correction.
            target = active.get(key)
            return target is not None and s.tokenizer.decode(ids[end + 1:], skip_special=True).strip() == target

        episodes[:] = [ep for ep in episodes if current(ep)]
        prefs = getattr(s.replay_buffer, "preference_pairs", None)
        pref_removed = 0
        if isinstance(prefs, list) and prefs:
            before_p = len(prefs)
            prefs[:] = [
                p for p in prefs
                if not p.evidence_key or p.evidence_key not in active or active.get(p.evidence_key) == p.chosen
            ]
            pref_removed = before_p - len(prefs)
        return (previous_count - len(episodes)) + pref_removed

    def resolve(self, uid: str, text: str, mode: str) -> dict[str, Any]:
        if mode not in {"strict", "auto", "off"}:
            raise ValueError("invalid evidence mode")
        question = text.strip()
        info = {"status": "unknown", "question": question, "source": None, "reply_origin": "model"}
        if mode == "off" or not self.session.learning_enabled:
            info["status"] = "disabled"
            return info
        if 0 < len(question) <= 512:
            ledger = self.ledger(uid)
            result = ledger.lookup(question)
            if result["status"] == "unknown" and mode == "auto":
                sem = ledger.lookup_semantic(question, embed_fn=self.session.embed_text)
                if sem["status"] == "known":
                    result = sem
            for key in ("status", "source", "source_id", "recorded_at"):
                info[key] = result[key]
            if result.get("match_type") == "semantic":
                info["match_type"] = "semantic"
                info["similarity"] = result.get("similarity")
                info["matched_question"] = result.get("matched_question")
            if result["status"] == "known":
                info.update(reply_origin="evidence", answer=result["answer"])
                return info
        if mode == "strict" or info["status"] in {"conflict", "unverified"}:
            info.update(reply_origin="abstain", follow_up=question)
        return info

    def request_gap(self, slot: UserMemorySlot, question: str) -> str:
        if not 0 < len(question) <= 512:
            return "invalid_question"
        decision = self.session.admission_gate.evaluate(
            user_text=question, reply_text="", current_trust=slot.trust_score, surprise_estimate=0.0,
        )
        if not decision.allow_write:
            slot.blocked_writes += 1
            slot.trust_score = decision.trust_after
            return decision.reason
        try:
            self.ledger(slot.user_id).request(question)
        except OverflowError:
            return "gap_limit"
        return "pending"

    def learn(self, slot: UserMemorySlot, question: str, answer: str, *, source: str,
              source_id: str, thought: str | None = None) -> dict[str, Any]:
        s = self.session
        if not s.learning_enabled:
            raise PermissionError("learning_disabled")
        key = normalize_question(question)
        if not answer.strip() or len(answer) > 2048 or (thought and len(thought) > 2048):
            raise ValueError("invalid learning target")
        answer = answer.strip()
        ledger = self.ledger(slot.user_id)
        current = ledger.lookup(key)
        if any(p["source_id"] == source_id and p["source"] == source for p in current["provenance"]) or (
            current["status"] == "known" and current["answer"] == answer and current["source"] == source
        ):
            return {"ok": True, "learned": False, "status": current["status"], "duplicate": True}
        decision = s.admission_gate.evaluate(
            user_text="\n".join(filter(None, (key, answer, thought))), reply_text=answer,
            current_trust=slot.trust_score, surprise_estimate=0.0,
        )
        if not decision.allow_write:
            slot.trust_score = decision.trust_after
            slot.blocked_writes += 1
            raise PermissionError(decision.reason)
        ids = s.tokenizer.encode_chat_turn(key, answer, thought_text=thought, add_bos=True, add_eos=True)
        result = ledger.record(key, answer, source=source, source_id=source_id)
        slot.trust_score = decision.trust_after
        buffers = [slot.replay_buffer]
        if slot.user_id == "default":
            buffers.append(s.replay_buffer)
        # A correction or a disagreement must invalidate the old target before the next sleep.
        for buffer in buffers:
            buffer.episodes[:] = [ep for ep in buffer.episodes if ep.evidence_key != key]
        slot.short_term_stream[:] = [t for t in slot.short_term_stream if t["u"].strip() != key]
        stats = {}
        if result["status"] == "known":
            affect = s.affect_vector()
            stats = s.model.memorize_online(
                ids, affect=affect, steps=max(2, s.online_memory_steps), reward_scale=1.6 * decision.write_scale,
            )
            surprise = max(0.5, float(stats["surprise_before"]))
            for buffer in buffers:
                ep = buffer.add(ids, affect, surprise=surprise, reward=1.0, source=source, pinned=True)
                ep.evidence_key = key
                ep.practice_pending = (buffer is s.replay_buffer and source == "human_correction"
                                       and s.sleep_practice)
            slot.append_short_term_turn(key, answer, tokens=len(ids), surprise=surprise, pinned=True)
        else:
            self.request_gap(slot, key)
        s.tenant_pool.commit_active(s.homeostasis, latent_state=s._latent_state, persist_disk=slot.user_id != "default")
        if slot.user_id == "default":
            if stats and s.online_update_every and source in {"human_correction", "positive_feedback"}:
                s.replay_buffer.teaching_turns += 1
            s.replay_buffer.save(s.soul_dir / "replay_buffer.json")
        return {"ok": True, "learned": bool(stats), "status": result["status"], "question": key,
                "source": source, "source_id": source_id, "memory": stats}

    def correct_previous(self, slot: UserMemorySlot, turn_id: str | None, answer: str, now: float) -> dict:
        """Accept an explicit answer replacement only for the immediately preceding owner question."""
        if slot.user_id != "default" or not turn_id:
            return {}
        previous = self.session._turn_records.get(turn_id)
        if (not previous or previous["user_id"] != slot.user_id or previous["origin"] != "model"
                or "feedback" in previous or now - previous["created_at"] > 600):
            return {}
        question = previous["user_text"]
        current = self.ledger(slot.user_id).lookup(question)
        if any(p["recorded_at"] > previous["created_at"] for p in current["provenance"]):
            return {}
        try:
            result = self.learn(slot, question, answer, source="human_correction", source_id=turn_id)
        except (PermissionError, ValueError):
            return {"status": "rejected"}
        if result["learned"]:
            self.session._last_soft_rejected.pop(slot.user_id, None)
        return result

    def record_preference(
        self,
        slot: UserMemorySlot,
        prompt: str,
        chosen: str,
        rejected: str,
        *,
        chosen_thought: str | None = None,
        source: str = "explicit_preference",
        evidence_key: str = "",
    ) -> dict[str, Any]:
        s = self.session
        if not s.learning_enabled:
            raise PermissionError("learning_disabled")
        key = normalize_question(prompt)
        c_s = chosen.strip()
        r_s = rejected.strip()
        if not c_s or not r_s or c_s == r_s or len(c_s) > 2048 or len(r_s) > 2048:
            raise ValueError("invalid preference pair")
        decision = s.admission_gate.evaluate(
            user_text="\n".join(filter(None, (key, c_s, chosen_thought))),
            reply_text=c_s,
            current_trust=slot.trust_score,
            surprise_estimate=0.0,
        )
        if not decision.allow_write:
            slot.trust_score = decision.trust_after
            slot.blocked_writes += 1
            raise PermissionError(decision.reason)
        slot.trust_score = decision.trust_after
        slot.replay_buffer.add_preference(
            key, c_s, r_s, chosen_thought=chosen_thought or "", source=source, evidence_key=evidence_key,
        )
        if slot.user_id == "default":
            s.replay_buffer.add_preference(
                key, c_s, r_s, chosen_thought=chosen_thought or "", source=source, evidence_key=evidence_key,
            )
            s.replay_buffer.save(s.soul_dir / "replay_buffer.json")
        # Also write chosen response into live fast memory immediately for instant conversational improvement
        ids = s.tokenizer.encode_chat_turn(key, c_s, thought_text=chosen_thought, add_bos=True, add_eos=True)
        affect = s.affect_vector()
        stats = s.model.memorize_online(
            ids, affect=affect, steps=max(2, s.online_memory_steps), reward_scale=1.35 * decision.write_scale,
        )
        s.tenant_pool.commit_active(s.homeostasis, latent_state=s._latent_state, persist_disk=slot.user_id != "default")
        return {
            "ok": True,
            "prompt": key,
            "source": source,
            "pending_preferences": sum(1 for p in slot.replay_buffer.preference_pairs if not p.consolidated),
            "memory": stats,
        }

    def grow_expert(
        self,
        uid: str,
        *,
        label: str,
        seed_text: str | None = None,
        rank: int | None = None,
        freeze_existing: bool = True,
    ) -> dict[str, Any]:
        s = self.session
        if not s.learning_enabled:
            raise PermissionError("learning_disabled")
        if uid != "default":
            raise PermissionError("owner_only")
        probe_text = (seed_text or label).strip()
        if not probe_text:
            raise ValueError("label or seed_text must be nonblank")
        slot = self._slot("default")
        decision = s.admission_gate.evaluate(
            user_text=probe_text, reply_text="", current_trust=slot.trust_score, surprise_estimate=0.0,
        )
        if not decision.allow_write:
            slot.trust_score = decision.trust_after
            slot.blocked_writes += 1
            raise PermissionError(decision.reason)
        centroid = s.model.encode_text_embedding(s.tokenizer, probe_text, space="hidden")
        report = s.model.grow_micro_experts(
            rank=rank, label=label, centroid=centroid, freeze_existing=freeze_existing,
        )
        s._embed_cache.clear()
        s._save_unlocked()
        return {"ok": True, **report}

    def _slot(self, uid: str) -> UserMemorySlot:
        s = self.session
        return s.tenant_pool.activate(uid, s.homeostasis, latent_state=s._latent_state)

    @staticmethod
    def _scope(task: dict) -> dict:
        if task["status"] == "verified":
            return {**task, "question": f"[{task['task_id']}] {task['question']}"}
        return task

    def _publish(self, uid: str, report: dict) -> dict:
        task = self._scope(report)
        if task["status"] == "verified":
            result = self.learn(self._slot(uid), task["question"], task["answer"],
                                source="verified_lab", source_id=task["task_id"])
            task["learned"] = result["learned"]
        return task

    def next_unlocked(self, uid: str, steps: int = 1) -> dict:
        pending = self.ledger(uid).pending(limit=1)
        if pending:
            return {"action": "ask", "question": pending[0]["question"]}
        lab = self.lab(uid)
        previous = lab.status()
        if previous["status"] != "running":
            # Recover a completed task interrupted between verification and publication.
            if previous["status"] == "verified":
                self._publish(uid, previous)
            lab.start("pattern" if previous["kind"] == "switch" else "switch", budget=32)
        return {"action": "experiment", "task": self._publish(uid, lab.advance(steps=steps))}

    def run(self, request: UserRequest) -> dict:
        uid = sanitize_user_id(request.user_id)
        with self.session._lock:
            if not self.session.learning_enabled:
                raise PermissionError("learning_disabled")
            if isinstance(request, LookupRequest):
                if request.semantic:
                    return self.ledger(uid).lookup_semantic(
                        request.question,
                        embed_fn=self.session.embed_text,
                        min_score=request.min_score,
                        as_of=request.as_of,
                    )
                return self.ledger(uid).lookup(request.question, as_of=request.as_of)
            if isinstance(request, TeachRequest):
                result = self.learn(self._slot(uid), request.question, request.answer,
                                    source="human_correction", source_id=uuid4().hex)
                if uid == "default" and self.session.online_update_every and result["learned"]:
                    result["auto_sleep"] = self.session._adapt_unlocked(correction_key=result["question"])
                return result
            if isinstance(request, PreferRequest):
                return self.record_preference(
                    self._slot(uid), request.prompt, request.chosen, request.rejected,
                    chosen_thought=request.chosen_thought, source="explicit_preference",
                )
            if isinstance(request, GrowExpertRequest):
                return self.grow_expert(
                    uid, label=request.label, seed_text=request.seed_text,
                    rank=request.rank, freeze_existing=request.freeze_existing,
                )
            lab = self.lab(uid)
            if isinstance(request, StartRequest):
                return self._publish(uid, lab.start(request.kind, budget=request.budget, seed=request.seed))
            if isinstance(request, TaskRequest):
                if lab.status()["task_id"] != request.task_id:
                    raise LookupError("stale task_id")
                if isinstance(request, AdvanceRequest):
                    return self._publish(uid, lab.advance(steps=request.steps))
                return self._scope(lab.cancel())
            if isinstance(request, NextRequest):
                return self.next_unlocked(uid, request.steps)
            return {"pending": self.ledger(uid).pending(), "task": self._scope(lab.status()),
                    "last_sleep": self.last_sleep if uid == "default" else None}


def create_learning_router(loop: LearningLoop) -> APIRouter:
    router = APIRouter(prefix="/api/learning")

    def run(payload: UserRequest) -> dict:
        try:
            return loop.run(payload)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (OverflowError, LookupError, EvidenceCorruptionError) as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.post("/status")
    def status(payload: UserRequest):
        return run(payload)

    @router.post("/lookup")
    def lookup(payload: LookupRequest):
        return run(payload)

    @router.post("/teach")
    def teach(payload: TeachRequest):
        return run(payload)

    @router.post("/prefer")
    def prefer(payload: PreferRequest):
        return run(payload)

    @router.post("/grow_expert")
    def grow_expert(payload: GrowExpertRequest):
        return run(payload)

    @router.post("/lab/start")
    def start(payload: StartRequest):
        return run(payload)

    @router.post("/lab/advance")
    def advance(payload: AdvanceRequest):
        return run(payload)

    @router.post("/lab/cancel")
    def cancel(payload: TaskRequest):
        return run(payload)

    @router.post("/next")
    def next_action(payload: NextRequest):
        return run(payload)

    return router
