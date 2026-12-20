"""Training-only version stamps. No response text and no inference API."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from uuid import uuid4

from .tenant_memory import user_storage_key


class JournalError(ValueError):
    pass


def normalize_question(question: str) -> str:
    if not isinstance(question, str) or not 0 < len(question.strip()) <= 512:
        raise ValueError("expected 1..512 question characters")
    return question.strip()


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


class TrainingJournal:
    """Bounded revision index for de-duplication, stale feedback and replay.

    Only explicit negative feedback queues a question for the teacher. The
    index holds digests of labels, never a readable question-to-answer map.
    Access under the session lock. Old inference ledgers are never imported.
    """

    def __init__(self, root: Path, uid: str):
        self.path = root / "users" / (user_storage_key(uid) + ".training.json")
        self.revisions = {}
        self.gaps = {}
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data["version"] != 1 or not isinstance(data["gaps"], dict) or not isinstance(data["revisions"], dict):
                raise ValueError
            for key, entry in data["revisions"].items():
                if len(key) != 64 or len(entry["digest"]) != 64 or not math.isfinite(entry["time"]):
                    raise ValueError
                if not isinstance(entry["source"], str) or not isinstance(entry["id"], str):
                    raise ValueError
            for key, question in data["gaps"].items():
                if fingerprint(normalize_question(question)) != key:
                    raise ValueError
            self.revisions, self.gaps = data["revisions"], data["gaps"]
        except (TypeError, ValueError, KeyError) as exc:
            raise JournalError("invalid training journal") from exc

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix("." + uuid4().hex + ".tmp")
        try:
            tmp.write_text(json.dumps(dict(version=1, revisions=self.revisions, gaps=self.gaps),
                                      allow_nan=False), encoding="utf-8")
            os.replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)

    def revision(self, question: str):
        return self.revisions.get(fingerprint(question))

    def check_capacity(self, question: str):
        key = fingerprint(normalize_question(question))
        if key not in self.revisions and len(self.revisions) >= 100_000:
            raise OverflowError("training revision limit")

    def record(self, question: str, answer: str, *, source: str, source_id: str):
        self.check_capacity(question)
        key = fingerprint(question)
        self.revisions[key] = dict(digest=fingerprint(answer), id=source_id, source=source, time=time.time())
        self.gaps.pop(key, None)
        self._save()

    def request(self, question: str):
        key = fingerprint(normalize_question(question))
        if key not in self.gaps and len(self.gaps) >= 256:
            raise OverflowError("pending feedback limit")
        self.gaps[key] = question
        self._save()

    def pending(self, limit: int = 10):
        return [{"question": q} for q in list(self.gaps.values())[:limit]]

    def reset(self):
        self.path.unlink(missing_ok=True)
        self.revisions.clear()
        self.gaps.clear()
