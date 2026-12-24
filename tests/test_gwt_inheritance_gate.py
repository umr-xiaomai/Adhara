"""Protocol tests for the clean-birth inheritance gate."""

import pytest

from scripts.bench_gwt_inheritance_gate import CONDITIONS, aggregate
from scripts.audit_gwt_inheritance_gate import checkpoint_hashes


def report(seed, gate=True):
    groups = {task: {"accuracy": 1.0, "answer_nll": 0.1}
              for task in ("old_memory", "new", "anchor", "independent_old",
                           "independent_new", "independent_anchor")}
    return dict(seed=seed, learning_gate=gate,
                conditions={condition: {"evaluation": {"groups": groups}}
                            for condition in CONDITIONS})


def test_aggregate_uses_seeds_as_units():
    result = aggregate([report(61), report(62, False), report(63)])
    assert result["n_seeds"] == 3
    assert result["learning_gate_rate"] == pytest.approx(2 / 3)
    assert set(result["mean_metrics"]) == set(CONDITIONS)
    assert result["independent_units"] == "seeds, not prompts"


def test_full_and_surrogate_are_explicit_conditions():
    assert CONDITIONS == ("prelearn", "full", "int8", "surrogate")


def test_checkpoint_hash_helper_rejects_extra_files(tmp_path):
    for name in ("config.json", "model.pt", "tokenizer.json"):
        (tmp_path / name).write_bytes(b"x")
    assert set(checkpoint_hashes(tmp_path)) == {"config.json", "model.pt", "tokenizer.json"}
    (tmp_path / "extra.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        checkpoint_hashes(tmp_path)
