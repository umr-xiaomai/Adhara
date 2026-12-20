"""Bounded learning operations. The session lock covers all model and supervision changes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .config import AI_ID, MEM_ID, USER_ID
from .supervision import JournalError, TrainingJournal, fingerprint, normalize_question
from .learning_lab import LearningLab
from .tenant_memory import UserMemorySlot, sanitize_user_id

if TYPE_CHECKING:
    from .serve import NeuralSoulSession


class UserRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    user_id: str = Field(default="default", min_length=1, max_length=128)


Question = Annotated[str, StringConstraints(min_length=1, max_length=512)]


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

    def journal(self, uid: str) -> TrainingJournal:
        return TrainingJournal(self.session.soul_dir, uid)

    def lab(self, uid: str) -> LearningLab:
        return LearningLab(self.session.soul_dir, uid)

    def reconcile_replay(self) -> int:
        """Drop obsolete targets after a crash or an upgrade from unkeyed feedback."""
        s = self.session
        journal = self.journal("default")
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
            stamp = journal.revision(key)
            if not stamp:
                return True  # Imported replay from earlier checkpoints.
            return fingerprint(s.tokenizer.decode(ids[end + 1:], skip_special=True)) == stamp["digest"]

        episodes[:] = [ep for ep in episodes if current(ep)]
        prefs = getattr(s.replay_buffer, "preference_pairs", None)
        pref_removed = 0
        if isinstance(prefs, list) and prefs:
            before_p = len(prefs)
            prefs[:] = [
                p for p in prefs
                if not p.evidence_key or not (stamp := journal.revision(p.evidence_key))
                or stamp["digest"] == fingerprint(p.chosen)
            ]
            pref_removed = before_p - len(prefs)
        return (previous_count - len(episodes)) + pref_removed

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
            self.journal(slot.user_id).request(question)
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
        journal = self.journal(slot.user_id)
        current = journal.revision(key)
        if current and (source == "verified_lab" or
                        (source == current["source"] and
                         (source_id == current["id"] or current["digest"] == fingerprint(answer)))):
            return {"ok": True, "learned": False, "status": "duplicate", "duplicate": True}
        decision = s.admission_gate.evaluate(
            user_text="\n".join(filter(None, (key, answer, thought))), reply_text=answer,
            current_trust=slot.trust_score, surprise_estimate=0.0,
        )
        if not decision.allow_write:
            slot.trust_score = decision.trust_after
            slot.blocked_writes += 1
            raise PermissionError(decision.reason)
        ids = s.tokenizer.encode_chat_turn(key, answer, thought_text=thought, add_bos=True, add_eos=True)
        journal.check_capacity(key)
        affect = s.affect_vector()
        stats = s.model.memorize_online(
            ids, affect=affect, steps=max(2, s.online_memory_steps), reward_scale=1.6 * decision.write_scale,
        )
        surprise = max(0.5, float(stats["surprise_before"]))
        slot.trust_score = decision.trust_after
        buffers = [slot.replay_buffer]
        if slot.user_id == "default":
            buffers.append(s.replay_buffer)
        # Do not supersede the last good target until the new write succeeded.
        for buffer in buffers:
            buffer.episodes[:] = [ep for ep in buffer.episodes if ep.evidence_key != key]
            buffer.preference_pairs[:] = [p for p in buffer.preference_pairs if p.evidence_key != key]
        slot.short_term_stream[:] = [t for t in slot.short_term_stream if t["u"].strip() != key]
        for buffer in buffers:
            ep = buffer.add(ids, affect, surprise=surprise, reward=1.0, source=source, pinned=True)
            ep.evidence_key = key
            ep.practice_pending = (buffer is s.replay_buffer and source == "human_correction"
                                   and s.sleep_practice)
        s.tenant_pool.commit_active(s.homeostasis, latent_state=s._latent_state, persist_disk=slot.user_id != "default")
        if slot.user_id == "default":
            if stats and s.online_update_every and source in {"human_correction", "positive_feedback"}:
                s.replay_buffer.teaching_turns += 1
            s.replay_buffer.save(s.soul_dir / "replay_buffer.json")
        journal.record(key, answer, source=source, source_id=source_id)
        return {"ok": True, "learned": bool(stats), "status": "written", "question": key,
                "source": source, "source_id": source_id, "memory": stats}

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
        pending = self.journal(uid).pending(limit=1)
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
            return {"pending": self.journal(uid).pending(), "task": self._scope(lab.status()),
                    "last_sleep": self.last_sleep if uid == "default" else None}


def create_learning_router(loop: LearningLoop) -> APIRouter:
    router = APIRouter(prefix="/api/learning")

    def run(payload: UserRequest) -> dict:
        try:
            return loop.run(payload)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (OverflowError, LookupError, JournalError) as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.post("/status")
    def status(payload: UserRequest):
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
