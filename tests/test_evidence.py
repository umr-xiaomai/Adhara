"""Focused serving-layer tests using temporary soul directories only."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from neural import evidence
from neural.evidence import EvidenceCorruptionError, EvidenceLedger, normalize_question
from neural.tenant_memory import user_storage_key


def _ledger_path(soul_dir: Path, user_id: str = "user") -> Path:
    return soul_dir / "users" / f"{user_storage_key(user_id)}.evidence.json"


def test_isolated_persistence_reset_and_read_only_miss(tmp_path):
    soul_dir = tmp_path / "soul"
    alice_id, bob_id = "../shared", "shared"
    alice = EvidenceLedger(soul_dir, alice_id)
    bob = EvidenceLedger(soul_dir, bob_id)
    assert alice.lookup("Label?") == {
        "status": "unknown", "question": "Label?", "normalized_question": "Label?",
        "answer": None, "confidence": 0.0, "source": None, "source_id": None,
        "recorded_at": None, "provenance": [],
    }
    assert alice.pending() == []
    assert not soul_dir.exists()

    alice.record("Label?", "Blue", source="verified_lab", source_id="lab1", now=1)
    alice.request("Location?", now=2)
    bob.record("Label?", "Red", source="positive_feedback", source_id="turn1", now=1)
    bob.request("Owner?", now=2)
    reopened = EvidenceLedger(soul_dir, alice_id)
    assert reopened.lookup("Label?")["answer"] == "Blue"
    assert reopened.pending()[0]["question"] == "Location?"
    assert set((soul_dir / "users").iterdir()) == {
        _ledger_path(soul_dir, alice_id), _ledger_path(soul_dir, bob_id),
    }

    reopened.reset()
    reopened.reset()
    assert alice.lookup("Label?")["status"] == "unknown"
    assert alice.pending() == []
    assert bob.lookup("Label?")["answer"] == "Red"
    assert bob.pending()[0]["question"] == "Owner?"


def test_question_keys_trim_only_and_reads_preserve_the_file(tmp_path):
    ledger = EvidenceLedger(tmp_path, "user")
    question = "Where is Caf\u00e9 A?"
    assert normalize_question(f" \t{question}\n") == question
    ledger.record(question, "Z\u00fcrich", source="verified_lab", source_id="run-1", now=10)
    path = _ledger_path(tmp_path)
    before = path.read_bytes(), path.stat().st_mtime_ns

    hit = ledger.lookup(f"  {question} ", as_of=10)
    assert hit["normalized_question"] == question
    assert hit["answer"] == "Z\u00fcrich"
    for other in (question.lower(), question[:-1], question.replace(" A", "  A"), "Where is Cafe\u0301 A?"):
        assert ledger.lookup(other)["status"] == "unknown"
    assert ledger.pending() == []
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


@pytest.mark.parametrize("source", ["verified_lab", "human_correction", "positive_feedback"])
def test_trusted_sources_publish_an_answer_and_provenance(tmp_path, source):
    ledger = EvidenceLedger(tmp_path, "user")
    result = ledger.record("Label?", "  Blue  ", source=source, source_id="event-1", now=10)
    assert result == ledger.lookup("Label?", as_of=10)
    assert (result["status"], result["answer"], result["confidence"]) == ("known", "Blue", 1.0)
    assert (result["source"], result["source_id"], result["recorded_at"]) == (source, "event-1", 10.0)
    assert result["provenance"] == [
        {"source": source, "source_id": "event-1", "recorded_at": 10.0, "answer": "Blue", "superseded": False},
    ]
    assert ledger.lookup("Label?", as_of=9.99)["status"] == "unknown"


def test_unverified_testimony_idempotency_and_source_admission(tmp_path):
    ledger = EvidenceLedger(tmp_path, "user")
    with pytest.raises(ValueError, match="unsupported evidence source"):
        ledger.record("Label?", "A guess", source="model_guess", source_id="turn1", now=1)
    path = _ledger_path(tmp_path)
    assert not path.exists()

    claim = ledger.record("Label?", "Blue", source="testimony", source_id="turn1", now=2)
    assert (claim["status"], claim["answer"], claim["confidence"]) == ("unverified", None, 0.0)
    assert (claim["source"], claim["source_id"], claim["recorded_at"]) == ("testimony", "turn1", 2.0)
    before = path.read_bytes()
    retry = ledger.record(" Label? ", "Blue ", source="testimony", source_id="turn1", now=20)
    assert retry == claim
    with pytest.raises(ValueError, match="event key"):
        ledger.record("Label?", "Red", source="testimony", source_id="turn1", now=21)
    assert path.read_bytes() == before

    same_claim = ledger.record("Label?", "Blue", source="testimony", source_id="turn2", now=3)
    assert same_claim["status"] == "unverified"
    ledger.record("Label?", "Blue", source="positive_feedback", source_id="turn1", now=4)
    result = ledger.record("Label?", "Blue", source="testimony", source_id="turn3", now=5)
    assert (result["status"], result["source"], result["source_id"]) == ("known", "positive_feedback", "turn1")


def test_conflict_correction_and_historical_snapshots(tmp_path):
    ledger = EvidenceLedger(tmp_path, "user")
    ledger.record("Label?", "Red", source="testimony", source_id="turn2", now=20)
    ledger.record("Label?", "Blue", source="verified_lab", source_id="lab1", now=10)
    conflict = ledger.record("Label?", "Blue", source="positive_feedback", source_id="turn3", now=30)
    assert (conflict["status"], conflict["answer"], conflict["confidence"]) == ("conflict", None, 0.0)
    assert (conflict["source"], conflict["source_id"], conflict["recorded_at"]) == (None, None, None)
    assert [event["answer"] for event in conflict["provenance"]] == ["Blue", "Red", "Blue"]
    assert ledger.lookup("Label?", as_of=19)["answer"] == "Blue"

    fixed = ledger.record("Label?", "Green", source="human_correction", source_id="turn4", now=40)
    assert (fixed["status"], fixed["answer"], fixed["source_id"]) == ("known", "Green", "turn4")
    assert [event["superseded"] for event in fixed["provenance"]] == [True, True, True, False]
    assert ledger.lookup("Label?", as_of=39) == conflict
    assert ledger.record("Label?", "Red", source="testimony", source_id="turn2", now=45) == fixed
    ledger.record("Label?", "Yellow", source="testimony", source_id="backfill", now=35)
    assert ledger.lookup("Label?", as_of=40)["answer"] == "Green"

    conflict = ledger.record("Label?", "Red", source="verified_lab", source_id="lab2", now=50)
    assert conflict["status"] == "conflict"
    fixed = ledger.record("Label?", "Blue", source="human_correction", source_id="turn5", now=50)
    assert fixed["answer"] == "Blue"
    assert ledger.lookup("Label?", as_of=49)["answer"] == "Green"


def test_pending_merges_prioritizes_resolves_and_reopens(tmp_path):
    ledger = EvidenceLedger(tmp_path, "user")
    question = "Label?"
    ledger.request("Owner?", now=1)
    ledger.request(question, now=5)
    gap = ledger.request(f" {question} ", now=3)
    assert gap == {
        "question": question, "normalized_question": question, "status": "unknown",
        "count": 2, "first_requested_at": 3.0, "last_requested_at": 5.0,
    }
    assert ledger.pending(limit=1) == [gap]
    assert ledger.pending(limit=0) == []
    ledger.record(question, "Blue", source="testimony", source_id="turn1", now=6)
    assert ledger.pending()[0]["status"] == "unverified"
    ledger.record(question, "Blue", source="verified_lab", source_id="lab1", now=7)
    assert [item["question"] for item in ledger.pending()] == ["Owner?"]
    assert ledger.request(question, now=8) == {**gap, "status": "known"}
    ledger.record(question, "Red", source="testimony", source_id="turn2", now=9)
    assert ledger.pending()[0] == {**gap, "status": "conflict"}


@pytest.mark.parametrize("payload", [
    b"{",
    b"\xff",
    b'{"version":2,"evidence":[],"gaps":{}}',
    b'{"version":1,"version":1,"evidence":[],"gaps":{}}',
    b'{"version":1,"evidence":[{}],"gaps":{}}',
    b'{"version":1,"evidence":[],"gaps":{"Label?":{"count":1,"first_requested_at":NaN,"last_requested_at":5}}}',
])
def test_corrupt_state_errors_even_on_write_and_can_be_reset(tmp_path, payload):
    path = _ledger_path(tmp_path)
    path.parent.mkdir()
    path.write_bytes(payload)
    ledger = EvidenceLedger(tmp_path, "user")
    with pytest.raises(EvidenceCorruptionError, match="invalid evidence ledger"):
        ledger.lookup("Label?")
    with pytest.raises(EvidenceCorruptionError):
        ledger.pending()
    with pytest.raises(EvidenceCorruptionError):
        ledger.record("Label?", "Blue", source="verified_lab", source_id="lab1")
    with pytest.raises(EvidenceCorruptionError):
        ledger.request("Label?")
    assert path.read_bytes() == payload
    ledger.reset()
    assert ledger.lookup("Label?")["status"] == "unknown"


def test_text_time_and_capacity_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence, "_MAX_EVIDENCE", 1)
    monkeypatch.setattr(evidence, "_MAX_GAPS", 1)
    ledger = EvidenceLedger(tmp_path, "user")
    with pytest.raises(ValueError, match="512"):
        normalize_question("x" * 513)
    with pytest.raises(ValueError, match="2048"):
        ledger.record("Label?", "x" * 2049, source="verified_lab", source_id="lab1")
    with pytest.raises(ValueError, match="256"):
        ledger.record("Label?", "Blue", source="verified_lab", source_id="x" * 257)
    with pytest.raises(ValueError, match="finite"):
        ledger.request("Label?", now=float("inf"))

    ledger.request("Label?", now=1)
    with pytest.raises(OverflowError, match="gap ledger"):
        ledger.request("Owner?", now=2)
    ledger.record("Label?", "Blue", source="verified_lab", source_id="lab1", now=3)
    ledger.request("Owner?", now=4)
    assert [item["question"] for item in ledger.pending()] == ["Owner?"]
    with pytest.raises(OverflowError, match="evidence ledger"):
        ledger.record("Owner?", "Alex", source="verified_lab", source_id="lab2", now=5)
    result = ledger.record("Label?", "Blue", source="verified_lab", source_id="lab1", now=6)
    assert (result["answer"], result["recorded_at"]) == ("Blue", 3.0)


def test_atomic_replace_failure_keeps_previous_state(tmp_path, monkeypatch):
    ledger = EvidenceLedger(tmp_path, "user")
    ledger.request("Label?", now=1)
    path = _ledger_path(tmp_path)
    before = path.read_bytes()

    def fail_replace(source, target):
        assert source.parent == target.parent == path.parent
        assert source.is_file()
        raise OSError("simulated replace failure")

    with monkeypatch.context() as patch:
        patch.setattr(evidence.os, "replace", fail_replace)
        with pytest.raises(OSError, match="simulated replace failure"):
            ledger.record("Label?", "Blue", source="verified_lab", source_id="lab1", now=2)
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]
    assert ledger.lookup("Label?")["status"] == "unknown"
    assert ledger.record("Label?", "Blue", source="verified_lab", source_id="lab1", now=2)["status"] == "known"


def test_concurrent_requests_across_instances_merge_without_lost_updates(tmp_path):
    def request(timestamp):
        return EvidenceLedger(tmp_path, "user").request("Label?", now=timestamp)["count"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sorted(pool.map(request, range(1, 9))) == list(range(1, 9))
    gap, = EvidenceLedger(tmp_path, "user").pending()
    assert (gap["count"], gap["first_requested_at"], gap["last_requested_at"]) == (8, 1.0, 8.0)
