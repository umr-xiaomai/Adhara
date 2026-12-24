"""Protocol tests for sparse replay and independent validation separation."""

import pytest

from scripts.audit_gwt_sparse import check_eval, rebuild_schedule
from scripts.bench_gwt_sparse import EVAL_TASKS, admit_old_facts, build_eval_rows, curriculum


def test_sparse_curriculum_is_deterministic_and_validation_is_disjoint():
    data = curriculum(51)
    assert data == curriculum(51)
    train_queries = {row["query"] for task in ("old", "new", "anchor") for row in data[task]}
    validation_queries = {row["query"] for row in data["validation"]}
    assert len(data["old"]) == len(data["new"]) == len(data["anchor"]) == 24
    assert len(data["validation"]) == 18
    assert not train_queries.intersection(validation_queries)
    mappings = {task: {row["query"].split(": ")[1].rstrip(".?"): row["answer"]
                       for row in data[task] if row["query"].endswith(".")}
                for task in ("old", "new", "anchor")}
    assert len({tuple(sorted(mapping.items())) for mapping in mappings.values()}) == 3


def test_eval_split_marks_replayed_and_unreplayed_old_rows():
    data = curriculum(51)
    rows = build_eval_rows(data, [0, 3, 5, 7, 9, 11, 13, 15])
    groups = {task: sum(row["task"] == task for row in rows) for task in EVAL_TASKS}
    assert groups["old_memory"] == 8
    assert groups["old_unreplayed"] == 16
    assert groups["new"] == groups["anchor"] == 24
    assert groups["independent_old"] == groups["independent_new"] == groups["independent_anchor"] == 6
    assert all("source_index" in row for row in rows if row["task"].startswith("old_"))
    before = build_eval_rows(data, [0, 3, 5, 7, 9, 11, 13, 15], include_validation=False)
    assert len(before) == 72
    assert not any(row["task"].startswith("independent_") for row in before)


def test_validation_rows_never_alias_training_dicts():
    data = curriculum(52)
    rows = build_eval_rows(data, list(range(8)))
    rows[0]["answer"] = "tampered"
    assert data["old"][0]["answer"] != "tampered"


def test_memory_argument_has_non_degenerate_shape(tmp_path):
    from scripts.bench_gwt_sparse import main
    with pytest.raises(SystemExit):
        main(["--out", str(tmp_path / "bad"), "--batch-size", "8", "--memory-size", "8"])


def test_replay_batch_is_strict_subset_of_sparse_memory(tmp_path):
    from scripts.bench_gwt_sparse import main
    # This passes parser preflight and fails only later if an output root already exists.
    out = tmp_path / "occupied"
    out.mkdir()
    with pytest.raises(FileExistsError):
        main(["--out", str(out), "--batch-size", "8", "--memory-size", "12"])


def test_memory_admission_keeps_both_old_paraphrases_together():
    seen = set(range(24))
    memory = admit_old_facts(seen, old_count=24, memory_rows=12, seed=7)
    selected_facts = {row // 2 for row in memory}
    assert len(selected_facts) == 6
    assert all(2 * fact in memory and 2 * fact + 1 in memory for fact in range(12)
               if fact in selected_facts)
    assert all((2 * fact in memory) == (2 * fact + 1 in memory) for fact in range(12))
    assert memory == admit_old_facts(seen, old_count=24, memory_rows=12, seed=7)


def test_memory_admission_requires_complete_seen_facts():
    with pytest.raises(ValueError):
        admit_old_facts({*range(11), 12, 14}, old_count=24, memory_rows=12, seed=9)
    with pytest.raises(ValueError):
        admit_old_facts(set(range(24)), old_count=24, memory_rows=11, seed=9)


def test_audit_schedule_rebuild_is_deterministic_and_memory_is_sparse():
    data = curriculum(53)
    options = dict(batch_size=8, foundation_steps=32, memory_size=12,
                   cycles=2, wake_steps=2, sleep_steps=2)
    batches, seen, plan = rebuild_schedule(53, options, data)
    assert len(batches) == 32
    assert len(plan["memory_ids"]) == 12
    assert all(index in seen and index < len(data["old"]) for index in plan["memory_ids"])
    assert plan == rebuild_schedule(53, options, data)[2]


def test_audit_detects_group_summary_tampering():
    rows = [dict(task="old_memory", query="Room: nava.", answer="red")]
    result = dict(answers=[dict(rows[0], reply="red", answer_nll=0.1, correct=True)],
                  groups={"old_memory": dict(hits=1, total=1, accuracy=1.0, answer_nll=0.1)},
                  online_write=False, session_state=False, state_unchanged=True)
    assert all(item["passed"] for item in check_eval("ok", result, rows))
    result["groups"]["old_memory"]["hits"] = 0
    assert not all(item["passed"] for item in check_eval("tampered", result, rows))
