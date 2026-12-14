"""Per-user evidence and knowledge gaps for the v4.4 serving layer.

Use ``normalize_question`` for exact replay matching. The serving layer assigns
``verified_lab`` after internal verification, ``human_correction`` for an
explicit correction, ``positive_feedback`` after user confirmation, and
``testimony`` for an ordinary claim. The source list is closed.

Each user gets ``<soul_dir>/users/<user_storage_key>.evidence.json``. Instances
reload on each operation and serialize access within one process. Writes use
atomic replacement. A deployment with multiple writer processes must serialize
their access externally. Invalid persisted data raises ``EvidenceCorruptionError``
on access. ``reset`` also works on a corrupt ledger.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import unicodedata
from collections.abc import Callable, Sequence
from operator import itemgetter
from pathlib import Path
from tempfile import NamedTemporaryFile

from .tenant_memory import user_storage_key

__all__ = [
    "EvidenceCorruptionError",
    "EvidenceLedger",
    "canonicalize_question",
    "normalize_question",
]

_VERSION = 1
_TRUSTED = frozenset({"verified_lab", "human_correction", "positive_feedback"})
_SOURCES = _TRUSTED | {"testimony"}
_MAX_QUESTION = 512
_MAX_ANSWER = 2048
_MAX_SOURCE_ID = 256
_MAX_EVIDENCE = 512
_MAX_GAPS = 128
_MAX_REQUEST_COUNT = 2**31 - 1
_MAX_FILE_BYTES = 10 * 1024 * 1024
_LOCK = threading.Lock()


class EvidenceCorruptionError(ValueError):
    """The persisted ledger contains invalid JSON or an invalid schema."""


def _text(value: str, field: str, max_chars: int) -> str:
    if not isinstance(value, str) or len(value) > max_chars or not value.strip():
        raise ValueError(f"{field} must be nonblank and at most {max_chars} characters")
    value.encode("utf-8")
    return value


def normalize_question(question: str) -> str:
    """Trim surrounding whitespace, preserving case, punctuation and internal text."""
    return _text(question, "question", _MAX_QUESTION).strip()


_CANON_STRIP_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def canonicalize_question(question: str) -> str:
    """Fold Unicode width, case, whitespace, and punctuation for fuzzy/semantic matching."""
    folded = unicodedata.normalize("NFKC", normalize_question(question)).lower()
    return _CANON_STRIP_RE.sub("", folded)


def _char_ngrams(text: str, n: int) -> set[str]:
    if not text:
        return set()
    if len(text) <= n:
        return {text}
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def _lexical_similarity(a: str, b: str) -> float:
    """Language-agnostic CJK/ASCII lexical similarity combining char 2/3-grams and containment."""
    ca = canonicalize_question(a)
    cb = canonicalize_question(b)
    if not ca or not cb:
        return 0.0
    if ca == cb:
        return 1.0
    g2_a, g2_b = _char_ngrams(ca, 2), _char_ngrams(cb, 2)
    g3_a, g3_b = _char_ngrams(ca, 3), _char_ngrams(cb, 3)
    j2 = len(g2_a & g2_b) / max(1, len(g2_a | g2_b))
    j3 = len(g3_a & g3_b) / max(1, len(g3_a | g3_b))
    # Gentle containment boost when a core question sits verbatim inside a polite wrapper
    short, long = (ca, cb) if len(ca) <= len(cb) else (cb, ca)
    ratio = len(short) / max(1, len(long))
    contain = (0.72 + 0.24 * ratio) if (len(short) >= 6 and ratio >= 0.50 and short in long) else 0.0
    return max(0.55 * j2 + 0.45 * j3, contain)


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for xa, xb in zip(vec_a, vec_b):
        fa, fb = float(xa), float(xb)
        dot += fa * fb
        na += fa * fa
        nb += fb * fb
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / math.sqrt(na * nb)))


def _timestamp(value: float) -> float:
    if type(value) in (int, float):
        try:
            seconds = float(value)
        except OverflowError:
            seconds = math.inf
        if math.isfinite(seconds):
            return seconds
    raise ValueError("timestamp must be finite Unix seconds")


def _event(question: str, answer: str, source: str, source_id: str, recorded_at: float) -> dict:
    if not isinstance(source, str) or source not in _SOURCES:
        raise ValueError(f"unsupported evidence source: {source!r}")
    return {
        "question": normalize_question(question),
        "answer": _text(answer, "answer", _MAX_ANSWER).strip(),
        "source": source,
        "source_id": _text(source_id, "source_id", _MAX_SOURCE_ID),
        "recorded_at": _timestamp(recorded_at),
    }


_event_key = itemgetter("question", "source", "source_id")


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return result


def _validate(state: dict) -> None:
    if not isinstance(state, dict) or state.keys() != {"version", "evidence", "gaps"}:
        raise ValueError("invalid ledger envelope")
    if type(state["version"]) is not int or state["version"] != _VERSION:
        raise ValueError("unsupported ledger version")
    evidence, gaps = state["evidence"], state["gaps"]
    if not isinstance(evidence, list) or len(evidence) > _MAX_EVIDENCE:
        raise ValueError("invalid evidence collection")
    if not isinstance(gaps, dict) or len(gaps) > _MAX_GAPS:
        raise ValueError("invalid gaps collection")

    seen = set()
    for entry in evidence:
        if _event(**entry) != entry:
            raise ValueError("evidence text is not normalized")
        key = _event_key(entry)
        if key in seen:
            raise ValueError("duplicate evidence event")
        seen.add(key)

    for question, gap in gaps.items():
        if normalize_question(question) != question:
            raise ValueError("gap question is not normalized")
        if not isinstance(gap, dict) or gap.keys() != {"count", "first_requested_at", "last_requested_at"}:
            raise ValueError("invalid gap fields")
        if type(gap["count"]) is not int or not 1 <= gap["count"] <= _MAX_REQUEST_COUNT:
            raise ValueError("invalid gap count")
        if _timestamp(gap["first_requested_at"]) > _timestamp(gap["last_requested_at"]):
            raise ValueError("invalid gap time range")


def _lookup(question: str, evidence: list[dict], cutoff: float) -> dict:
    events = sorted(
        (entry for entry in evidence if entry["question"] == question and entry["recorded_at"] <= cutoff),
        key=itemgetter("recorded_at"),
    )
    # Sorting is stable: a correction supersedes earlier writes at the same time, too.
    start = 0
    for index, entry in enumerate(events):
        if entry["source"] == "human_correction":
            start = index
    active = events[start:]
    primary = None
    if not active:
        status = "unknown"
    elif len({entry["answer"] for entry in active}) > 1:
        status = "conflict"
    else:
        primary = next((entry for entry in reversed(active) if entry["source"] in _TRUSTED), None)
        status = "known" if primary else "unverified"
        primary = primary or active[-1]

    return {
        "status": status,
        "question": question,
        "normalized_question": question,
        "answer": primary["answer"] if status == "known" else None,
        "confidence": 1.0 if status == "known" else 0.0,
        "source": primary["source"] if primary else None,
        "source_id": primary["source_id"] if primary else None,
        "recorded_at": primary["recorded_at"] if primary else None,
        "provenance": [
            {
                "answer": entry["answer"],
                "source": entry["source"],
                "source_id": entry["source_id"],
                "recorded_at": entry["recorded_at"],
                "superseded": index < start,
            }
            for index, entry in enumerate(events)
        ],
    }


def _gap_view(question: str, status: str, gap: dict | None) -> dict:
    return {
        "question": question,
        "normalized_question": question,
        "status": status,
        "count": gap["count"] if gap else 0,
        "first_requested_at": gap["first_requested_at"] if gap else None,
        "last_requested_at": gap["last_requested_at"] if gap else None,
    }


class EvidenceLedger:
    """A ledger for one soul and user, with no writes on construction or reads.

    Text limits before trimming are 512 question, 2048 answer and 256 source ID
    characters. Source IDs are opaque. Each user can retain 512 evidence events
    and 128 requested questions, with a 10 MiB JSON size limit. A new entry
    beyond capacity raises ``OverflowError``. A new request can reuse a slot
    for a known question.
    """

    def __init__(self, soul_dir: Path, user_id: str) -> None:
        self._path = Path(soul_dir).absolute() / "users" / f"{user_storage_key(user_id)}.evidence.json"

    def record(self, question: str, answer: str, *, source: str, source_id: str, now: float | None = None) -> dict:
        """Store evidence and return the lookup shape at ``now`` (default: wall time).

        An identical (normalized question, source, source ID, trimmed answer)
        retry keeps its original timestamp. Reusing the same event key for a
        different answer raises ``ValueError``. Use a fresh ID for a new event
        from the same source.
        """
        entry = _event(question, answer, source, source_id, time.time() if now is None else now)
        key = _event_key(entry)
        with _LOCK:
            state = self._read()
            evidence = state["evidence"]
            for previous in evidence:
                if _event_key(previous) == key:
                    if previous["answer"] != entry["answer"]:
                        raise ValueError("evidence event key already belongs to a different answer")
                    break
            else:
                if len(evidence) >= _MAX_EVIDENCE:
                    raise OverflowError("evidence ledger is full")
                evidence.append(entry)
                self._write(state)
            return _lookup(entry["question"], evidence, entry["recorded_at"])

    def active_answers(self) -> dict[str, str | None]:
        """Single read for checking a replay batch against the current ledger."""
        with _LOCK:
            evidence = self._read()["evidence"]
            cutoff = time.time()
            keys = {entry["question"] for entry in evidence if entry["recorded_at"] <= cutoff}
            return {key: _lookup(key, evidence, cutoff)["answer"] for key in keys}

    def lookup(self, question: str, *, as_of: float | None = None) -> dict:
        """Read the inclusive snapshot at Unix seconds ``as_of`` (default: wall time).

        Status is ``unknown`` without evidence, ``conflict`` for competing active
        answers, ``unverified`` for testimony alone, or ``known`` for one answer
        with trusted support. ``answer`` is populated for ``known`` and confidence
        is a binary eligibility score. The top-level source, ID and timestamp
        identify the latest trusted support for ``known``, the latest testimony
        for ``unverified``, and are null otherwise. Both question fields contain
        the normalized key. ``provenance`` lists all visible events in time order
        with ``answer``, ``source``, ``source_id``, ``recorded_at`` and
        ``superseded``. The latest correction supersedes every earlier event,
        with write order breaking timestamp ties.
        """
        normalized = normalize_question(question)
        cutoff = _timestamp(as_of) if as_of is not None else time.time()
        with _LOCK:
            return _lookup(normalized, self._read()["evidence"], cutoff)

    def lookup_semantic(
        self,
        question: str,
        *,
        embed_fn: Callable[[str], Sequence[float]] | None = None,
        min_score: float = 0.78,
        ambiguity_margin: float = 0.04,
        as_of: float | None = None,
    ) -> dict:
        """Exact-first lookup with hybrid punctuation/lexical + Adhara self-embedding fallback.

        Never mutates the persisted ledger. Exact matches behave identically to ``lookup``
        with ``match_type='exact'`` and ``similarity=1.0``. Semantic matches require clearing
        ``min_score`` and beating any competing different-answer candidate by ``ambiguity_margin``.
        """
        normalized = normalize_question(question)
        cutoff = _timestamp(as_of) if as_of is not None else time.time()
        if not math.isfinite(min_score) or not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be in [0, 1]")
        with _LOCK:
            evidence = self._read()["evidence"]
            exact = _lookup(normalized, evidence, cutoff)
            if exact["status"] != "unknown":
                return {
                    **exact,
                    "match_type": "exact",
                    "similarity": 1.0,
                    "matched_question": normalized,
                }
            candidate_keys = sorted({entry["question"] for entry in evidence if entry["recorded_at"] <= cutoff})
            if not candidate_keys:
                return {
                    **exact,
                    "match_type": "none",
                    "similarity": 0.0,
                    "matched_question": None,
                }

            canon_q = canonicalize_question(normalized)
            query_vec = embed_fn(normalized) if embed_fn is not None else None
            scored: list[tuple[float, str, dict]] = []
            for key in candidate_keys:
                cand_res = _lookup(key, evidence, cutoff)
                if cand_res["status"] == "unknown":
                    continue
                canon_k = canonicalize_question(key)
                if canon_q and canon_q == canon_k:
                    score = 0.98
                else:
                    lex = _lexical_similarity(normalized, key)
                    if query_vec is not None and embed_fn is not None:
                        cos = max(0.0, _cosine_similarity(query_vec, embed_fn(key)))
                        # Guard against untrained/random neural embeddings falsely matching unrelated text
                        if lex < 0.20 and cos < 0.92:
                            score = lex
                        else:
                            score = 0.55 * cos + 0.45 * lex
                    else:
                        score = lex
                if score >= min_score:
                    scored.append((score, key, cand_res))

            if not scored:
                return {
                    **exact,
                    "match_type": "none",
                    "similarity": 0.0,
                    "matched_question": None,
                }

            scored.sort(key=lambda item: (-item[0], item[1]))
            best_score, best_key, best_res = scored[0]
            # Refuse ambiguous near-ties between candidates carrying different answers
            for other_score, _, other_res in scored[1:]:
                if (best_score - other_score) < ambiguity_margin and other_res.get("answer") != best_res.get("answer"):
                    return {
                        **exact,
                        "match_type": "ambiguous",
                        "similarity": round(best_score, 4),
                        "matched_question": None,
                    }

            return {
                **best_res,
                "question": normalized,
                "normalized_question": best_key,
                "match_type": "semantic",
                "similarity": round(best_score, 4),
                "matched_question": best_key,
            }

    def request(self, question: str, *, now: float | None = None) -> dict:
        """Merge a request for an unresolved question and return its gap summary.

        The summary contains the normalized ``question`` and
        ``normalized_question``, current ``status``, ``count``, and Unix times
        ``first_requested_at`` and ``last_requested_at``. A known question keeps
        its prior count and times (zero and null if never requested).
        """
        normalized = normalize_question(question)
        timestamp = _timestamp(now) if now is not None else time.time()
        with _LOCK:
            state = self._read()
            gaps = state["gaps"]
            evidence = state["evidence"]
            status = _lookup(normalized, evidence, timestamp)["status"]
            gap = gaps.get(normalized)
            if status == "known":
                return _gap_view(normalized, status, gap)
            if gap is None:
                if len(gaps) >= _MAX_GAPS:
                    resolved = next(
                        (key for key in gaps if _lookup(key, evidence, timestamp)["status"] == "known"),
                        None,
                    )
                    if resolved is None:
                        raise OverflowError("knowledge gap ledger is full")
                    del gaps[resolved]
                gap = {"count": 0, "first_requested_at": timestamp, "last_requested_at": timestamp}
            gap["count"] = min(gap["count"] + 1, _MAX_REQUEST_COUNT)
            gap["first_requested_at"] = min(gap["first_requested_at"], timestamp)
            gap["last_requested_at"] = max(gap["last_requested_at"], timestamp)
            gaps[normalized] = gap
            self._write(state)
            return _gap_view(normalized, status, gap)

    def pending(self, limit: int = 10) -> list[dict]:
        """Read gap summaries for questions unresolved at current wall time.

        Sort by descending count, earliest first request and then question key.
        """
        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        with _LOCK:
            state = self._read()
            cutoff = time.time()
            pending = []
            for question, gap in state["gaps"].items():
                status = _lookup(question, state["evidence"], cutoff)["status"]
                if status != "known":
                    pending.append(_gap_view(question, status, gap))
            pending.sort(key=lambda gap: (-gap["count"], gap["first_requested_at"], gap["normalized_question"]))
            return pending[:limit]

    def reset(self) -> None:
        """Delete this user's evidence and gap history."""
        with _LOCK:
            self._path.unlink(missing_ok=True)

    def _read(self) -> dict:
        try:
            with self._path.open("rb") as file:
                encoded = file.read(_MAX_FILE_BYTES + 1)
        except FileNotFoundError:
            return {"version": _VERSION, "evidence": [], "gaps": {}}

        try:
            if len(encoded) > _MAX_FILE_BYTES:
                raise ValueError("ledger file exceeds its size limit")
            state = json.loads(encoded.decode("utf-8"), object_pairs_hook=_unique_object)
            _validate(state)
        except (ValueError, TypeError, RecursionError) as exc:
            raise EvidenceCorruptionError(f"invalid evidence ledger at {self._path}: {exc}") from exc
        return state

    def _write(self, state: dict) -> None:
        encoded = json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > _MAX_FILE_BYTES:
            raise OverflowError("evidence ledger exceeds its size limit")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None
        try:
            with NamedTemporaryFile(dir=self._path.parent, suffix=".tmp", delete=False) as file:
                temp_path = Path(file.name)
                file.write(encoded)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_path, self._path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
