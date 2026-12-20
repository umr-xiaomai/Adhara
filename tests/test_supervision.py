"""Teaching revision stamps never supply inference information."""

import pytest

from neural.supervision import TrainingJournal, JournalError


def test_only_digests_survive_teaching(tmp_path):
    first = TrainingJournal(tmp_path, "alpha")
    first.request("secret-question")
    assert first.pending()[0]["question"] == "secret-question"
    first.record("secret-question", "secret-label", source="human_correction", source_id="t")
    assert not first.pending()
    text = first.path.read_text(encoding="utf-8")
    assert "secret-question" not in text and "secret-label" not in text
    assert TrainingJournal(tmp_path, "alpha").revision("secret-question")["id"] == "t"
    assert TrainingJournal(tmp_path, "beta").revision("secret-question") is None


@pytest.mark.parametrize("bad", [b"{", b"null", b"{}", b'{"version":1,"gaps":42,"revisions":{}}'])
def test_broken_revisions_fail_closed(tmp_path, bad):
    state = TrainingJournal(tmp_path, "alpha")
    state.request("q")
    state.path.write_bytes(bad)
    with pytest.raises(JournalError):
        TrainingJournal(tmp_path, "alpha")
    assert state.path.read_bytes() == bad


def test_failed_update_preserves_last_version(tmp_path, monkeypatch):
    state = TrainingJournal(tmp_path, "alpha")
    state.request("q")
    def fail(*args):
        raise OSError("interrupted")
    monkeypatch.setattr("neural.supervision.os.replace", fail)
    with pytest.raises(OSError):
        state.record("q", "a", source="human_correction", source_id="id")
    assert TrainingJournal(tmp_path, "alpha").pending() == [{"question": "q"}]
    assert not list(state.path.parent.glob("*.tmp"))
