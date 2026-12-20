"""Exercise bounded discovery and independent verification through the task API."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from neural import learning_lab
from neural.learning_lab import LearningLab
from neural.tenant_memory import user_storage_key


@pytest.fixture
def actions(monkeypatch):
    performed = []
    factory = learning_lab.make_lab

    def make_lab(kind, **kwargs):
        lab = factory(kind, **kwargs)
        perform = lab.perform

        def record(action):
            frame = perform(action)
            performed.append((lab.describe()["id"], action.copy(), frame.turn_id))
            return frame

        lab.perform = record
        return lab

    monkeypatch.setattr(learning_lab, "make_lab", make_lab)
    return performed


def assert_audited(report, actions):
    assert len(actions) == report["used"] == len(report["steps"]) <= report["budget"]
    assert actions == [(step["scene_id"], step["action"], step["observation_id"]) for step in report["steps"]]
    assert [step["step"] for step in report["steps"]] == list(range(1, report["used"] + 1))
    assert len({observation_id for _, _, observation_id in actions}) == len(actions)
    assert all(step["source_type"] == "DIRECT" for step in report["steps"])
    assert json.loads(json.dumps(report)) == report


def test_switch_executes_the_deliberated_plan_after_restart(tmp_path, monkeypatch, actions):
    planned = []
    deliberate = learning_lab.DeliberationEngine.deliberate

    def track_plan(engine, store, *args, **kwargs):
        trace = deliberate(engine, store, *args, **kwargs)
        planned.extend(store.get_node(action).payload for step in trace.plan_steps for action in step["action_ids"])
        return trace

    monkeypatch.setattr(learning_lab.DeliberationEngine, "deliberate", track_plan)
    lab = LearningLab(tmp_path, "switch-user")
    start = lab.start("switch", seed=523)
    assert start["status"] == "running" and start["used"] == 0 and actions == []
    for _ in range(start["budget"]):
        lab = LearningLab(tmp_path, "switch-user")
        previous = lab.status()
        report = lab.advance()
        assert lab.status() == report
        assert report["task_id"] == start["task_id"]
        assert report["used"] == previous["used"] + 1
        if report["status"] != "running":
            break
        assert "question" not in report and "answer" not in report

    assert report["status"] == "verified", report
    discovery = [step for step in report["steps"] if step["phase"] == "discovery"]
    checks = [step for step in report["steps"] if step["phase"] == "verification"]
    assert discovery[-1]["remaining_hypotheses"] == 1
    assert {step["scene_id"] for step in discovery}.isdisjoint({step["scene_id"] for step in checks})
    assert len({step["scene_id"] for step in checks}) == 1
    assert len(planned) == 2 and planned == [f"TOGGLE({step['action']['switch_id']})" for step in checks]
    assert set(checks[0]["previous"].values()) == {"OFF"}
    assert [step["output"] for step in checks] == ["DARK", "LIT"]
    assert all(step["matched"] and step["action"]["switch_id"] in report["answer"] for step in checks)
    assert isinstance(report["question"], str) and report["question"]
    assert_audited(report, actions)


@pytest.mark.parametrize(("seed", "answer_part"), [(0, "even"), (1, "*x"), (5, "(y, x)")])
def test_pattern_uses_unseen_inputs_in_a_separate_scene(tmp_path, seed, answer_part, actions):
    lab = LearningLab(tmp_path, "pattern-user")
    lab.start("pattern", seed=seed)
    report = lab.advance(steps=32)

    assert report["status"] == "verified", report
    assert answer_part in report["answer"]
    discovery = [step for step in report["steps"] if step["phase"] == "discovery"]
    checks = [step for step in report["steps"] if step["phase"] == "verification"]
    training_inputs = {tuple(step["action"]["inputs"]) for step in discovery}
    holdout_inputs = {tuple(step["action"]["inputs"]) for step in checks}
    assert len(holdout_inputs) == len(checks) == 3
    assert training_inputs.isdisjoint(holdout_inputs)
    assert {step["scene_id"] for step in discovery}.isdisjoint({step["scene_id"] for step in checks})
    assert {(x + y) % 2 for x, y in holdout_inputs} == {0, 1}
    (x, y), *others = (step["action"]["inputs"] for step in checks)
    assert others == [[x + 2, y], [x, y + 1]]
    assert all(step["matched"] and step["expected"] == step["output"] for step in checks)
    assert "seed" not in report
    assert_audited(report, actions)


@pytest.mark.parametrize("kind", ["switch", "pattern"])
def test_budget_counts_verification_and_stops_at_the_exact_limit(tmp_path, kind, actions):
    lab = LearningLab(tmp_path, "enough")
    lab.start(kind, seed=1)
    learned = lab.advance(steps=100)
    assert learned["status"] == "verified", learned
    needed = learned["used"]

    exact = LearningLab(tmp_path, "exact")
    exact.start(kind, seed=1, budget=needed)
    complete = exact.advance(steps=100)
    assert complete["status"] == "verified" and complete["used"] == needed

    short = LearningLab(tmp_path, "short")
    short.start(kind, seed=1, budget=needed - 1)
    observed = len(actions)
    failed = short.advance(steps=100)
    assert failed["status"] == "failed" and failed["reason"] == "budget_exhausted"
    assert failed["used"] == failed["budget"] == len(actions) - observed
    assert failed["steps"][-1]["phase"] == "verification"
    assert "question" not in failed and "answer" not in failed
    assert short.advance(10) == failed and len(actions) - observed == needed - 1


def test_verification_mismatch_is_diagnostic_and_publishes_no_answer(tmp_path, monkeypatch):
    lab = LearningLab(tmp_path, "mismatch")
    report = lab.start("pattern", seed=5)
    while report["status"] == "running" and report["phase"] == "discovery":
        report = lab.advance()
    assert report["status"] == "running" and report["phase"] == "verification"
    discovery_id = report["steps"][-1]["scene_id"]
    factory = learning_lab.make_lab

    def make_lab(kind, **kwargs):
        bench = factory(kind, **kwargs)
        assert bench.describe()["id"] != discovery_id
        perform = bench.perform

        def altered(action):
            frame = perform(action)
            roles = frame.event_roles.copy()
            observation = json.loads(roles["OBSERVATION"])
            observation["output"] = 999
            roles["OBSERVATION"] = json.dumps(observation)
            return replace(frame, event_roles=roles)

        bench.perform = altered
        return bench

    monkeypatch.setattr(learning_lab, "make_lab", make_lab)
    failed = lab.advance(steps=100)
    assert failed["status"] == "failed" and failed["reason"] == "verification_mismatch"
    check = failed["steps"][-1]
    assert check["expected"] != check["output"] == 999 and check["matched"] is False
    assert "question" not in failed and "answer" not in failed
    assert LearningLab(tmp_path, "mismatch").status() == failed


@pytest.mark.parametrize("budget", [1, 32])
def test_interrupted_sandbox_attempt_stays_charged_after_resume(tmp_path, monkeypatch, actions, budget):
    lab = LearningLab(tmp_path, "interrupted")
    report = lab.start("pattern", seed=1, budget=budget)
    if budget > 1:
        while report["phase"] == "discovery" and report["status"] == "running":
            report = lab.advance()
        assert report["status"] == "running"
    factory = learning_lab.make_lab

    def make_lab(kind, **kwargs):
        bench = factory(kind, **kwargs)
        perform = bench.perform

        def interrupt(action):
            perform(action)
            raise KeyboardInterrupt

        bench.perform = interrupt
        return bench

    with monkeypatch.context() as patch:
        patch.setattr(learning_lab, "make_lab", make_lab)
        with pytest.raises(KeyboardInterrupt):
            lab.advance()

    resumed = LearningLab(tmp_path, "interrupted")
    saved = resumed.status()
    assert saved["used"] == report["used"] + 1
    assert saved["steps"][-1]["interrupted"] is True
    complete = resumed.advance(steps=100)
    if budget == 1:
        assert complete == saved and saved["status"] == "failed" and saved["reason"] == "budget_exhausted"
        assert len(actions) == 1
        return

    assert saved["status"] == "running"
    assert complete["status"] == "verified", complete
    assert complete["steps"][:saved["used"]] == saved["steps"]
    assert complete["used"] == len(actions)
    assert len({observation_id for _, _, observation_id in actions}) == len(actions)


def test_cancel_reset_isolation_and_verified_retries(tmp_path, monkeypatch, actions):
    first_user, second_user = "../team", "team"
    lab = LearningLab(tmp_path, first_user)
    other = LearningLab(tmp_path, second_user)
    assert lab.status()["status"] == other.status()["status"] == "idle"
    assert lab.advance() == lab.cancel() == lab.status()
    first = lab.start("switch", seed=4)
    assert lab.start("switch", seed=4) == first
    with pytest.raises(ValueError) as caught:
        lab.start("pattern")
    assert "running task" in str(caught.value)
    lab.advance()
    second = other.start("pattern", seed=4)
    assert first["task_id"] != second["task_id"]
    assert {path.stem for path in tmp_path.rglob("*.json")} == {
        user_storage_key(first_user), user_storage_key(second_user),
    }
    cancelled = lab.cancel()
    assert cancelled["status"] == "cancelled" and cancelled["used"] == 1
    restarted = LearningLab(tmp_path, first_user)
    assert restarted.advance(steps=32) == restarted.cancel() == cancelled
    assert restarted.reset()["status"] == lab.status()["status"] == "idle"
    assert other.status() == second

    verified = other.advance(steps=32)
    assert verified["status"] == "verified", verified

    def unexpected(*args, **kwargs):
        pytest.fail("a terminal retry attempted to run or write again")

    monkeypatch.setattr(learning_lab, "make_lab", unexpected)
    monkeypatch.setattr(learning_lab, "atomic_write", unexpected)
    reopened = LearningLab(tmp_path, second_user)
    assert reopened.start("pattern", seed=4) == reopened.advance(100) == reopened.cancel() == verified


def test_concurrent_instances_share_a_single_budget(tmp_path, actions):
    lab = LearningLab(tmp_path, "same-user")
    lab.start("switch", seed=34, budget=3)

    def advance():
        return LearningLab(tmp_path, "same-user").advance(steps=2)

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert all(future.result()["used"] <= 3 for future in [executor.submit(advance) for _ in range(2)])

    report = lab.status()
    assert report["status"] == "failed" and report["used"] == 3
    assert_audited(report, actions)


def test_rejects_untrusted_task_names_and_invalid_limits(tmp_path):
    lab = LearningLab(tmp_path, "safe")
    with pytest.raises(ValueError) as caught:
        lab.start("switch; execute arbitrary text")
    assert "kind" in str(caught.value)
    with pytest.raises(ValueError) as caught:
        lab.start("pattern", seed="data")
    assert "seed" in str(caught.value)
    with pytest.raises(ValueError) as caught:
        lab.start("pattern", budget=0)
    assert "budget" in str(caught.value)
    with pytest.raises(ValueError) as caught:
        lab.advance(steps=True)
    assert "steps" in str(caught.value)
    assert lab.status()["status"] == "idle"
    assert list(tmp_path.iterdir()) == []
