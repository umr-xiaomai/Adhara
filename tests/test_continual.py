import shutil

import pytest
import torch

from neural.config import AI_ID, PAD_ID
from neural.learning import TeachRequest
from neural.serve import NeuralSoulSession


def test_owner_chat_trains_and_restores_experts_without_training_on_own_reply(tmp_path):
    torch.manual_seed(52)
    opts = dict(preset="adhara25_tiny", device="cpu", online_update_every=1, auto_save_every=0)
    session = NeuralSoulSession(tmp_path, **opts)
    session._sleep_probes = session._sleep_probes[:3]
    model = session.model
    baseline = {k: p.clone().detach() for k, p in model.named_parameters()}
    session.chat("temporary", memorize=False, max_new_tokens=1, think=False)
    session.chat("other user", user_id="guest", max_new_tokens=1, think=False)
    assert len(session.replay_buffer) == 0
    assert model.parameter_summary()["micro_experts_total"] == 0
    text = "The signal from our garden sensor is violet at noon."
    response = session.chat(text, max_new_tokens=2, think=False, evidence_mode="off")
    report = response["auto_sleep"]
    assert report["accepted"] and report["added_params"] > 0, report
    assert report["after"]["new_loss"] < report["before"]["new_loss"]
    assert report["snapshot_mode"] == "incremental_experts"
    episode = session.replay_buffer.episodes[0]
    assert episode.source == "owner_input"
    assert episode.token_ids[2:] == session.tokenizer.encode(text, allow_special=False)
    assert all(torch.equal(dict(model.named_parameters())[k], v) for k, v in baseline.items())
    assert any(exp.up.weight.count_nonzero() for b in model.blocks for exp in b.ffn.micro_experts)
    restored = NeuralSoulSession(tmp_path, **opts)
    assert restored.sleep_count == 1
    for k, param in model.named_parameters():
        assert torch.equal(param, dict(restored.model.named_parameters())[k])
    assert restored.user_memory_status("default")["total_layer_updates"] > 0
    result = session.feedback(response["turn_id"], -1, corrected_target="It is violet.")
    assert result["learned"] and result["auto_sleep"]["accepted"], result
    assert result["auto_sleep"]["experts_added"] == 0
    scores = result["auto_sleep"]
    assert scores["after"]["target_loss"] < scores["before"]["target_loss"]
    assert scores["backbone_updated"]


def test_rejected_growth_removes_candidate_and_restores_flags(tmp_path, monkeypatch):
    import neural.sleep_guard as guard

    session = NeuralSoulSession(tmp_path, preset="tiny", device="cpu", online_update_every=1, auto_save_every=0)
    session._sleep_probes = session._sleep_probes[:2]
    base = {k: p.detach().clone() for k, p in session.model.named_parameters()}
    evaluate = guard._evaluate
    calls = []

    def regressing(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        calls.append(True)
        if len(calls) == 2:
            result["probe_losses"][0] += 10
        return result

    monkeypatch.setattr(guard, "_evaluate", regressing)
    rep = session.chat("Orbits of the two moons are different.", max_new_tokens=1, think=False)["auto_sleep"]
    assert rep["reason"] == "probe_regression" and rep["added_params"] == 0
    assert session.sleep_count == 0
    assert not session.replay_buffer.episodes[0].consolidated
    current = dict(session.model.named_parameters())
    assert base.keys() == current.keys()
    assert all(torch.equal(current[k], v) for k, v in base.items())


def _owner(path, **kwargs):
    session = NeuralSoulSession(path, preset="adhara25_tiny", device="cpu",
                                online_update_every=4, auto_save_every=0, **kwargs)
    session._sleep_probes = session._sleep_probes[:3]
    return session


def _teach(session, q, a, uid="default"):
    return session.learning.run(TeachRequest(question=q, answer=a, user_id=uid))


def test_teaching_can_grow_again_across_reload_without_chat_or_guest_credit(tmp_path):
    torch.manual_seed(52)
    s = _owner(tmp_path)
    first = _teach(s, "Which flower marks our northern garden?", "Violet.")["auto_sleep"]
    assert first["accepted"] and first["added_params"] > 0
    assert _teach(s, "Which flower marks our northern garden?", "Violet.")["duplicate"]
    assert "auto_sleep" not in _teach(s, "Another flower?", "Lily.", "guest")
    for q, a in (("MIP 0 1", "0"), ("What do cats eat?", "Fish.")):
        report = _teach(s, q, a)["auto_sleep"]
        assert report["accepted"] and not report["added_params"], report
    assert s.replay_buffer.teaching_turns == 3 and s.turn_count == 0
    # The copied weights must carry the cooldown even without the source's private replay.
    copy_dir = tmp_path / "portable"
    copy_dir.mkdir()
    shutil.copyfile(tmp_path / "soul.pt", copy_dir / "soul.pt")
    s = _owner(copy_dir)
    report = _teach(s, "def plus(x, y):", "return x + y")["auto_sleep"]
    assert report["accepted"] and report["turns_since_growth"] == 3
    assert report["added_params"] == first["added_params"]
    assert s.turn_count == 0 and s.replay_buffer.teaching_turns == 4
    s.reset_user_memory("default")
    restored = _owner(copy_dir)
    assert restored.replay_buffer.teaching_turns == 0 and "last_growth_event" not in restored.meta


@pytest.mark.parametrize("experts_only", [True, False])
def test_correct_answer_only_changes_selected_weights_and_survives_reload(tmp_path, experts_only):
    torch.manual_seed(12)
    s = _owner(tmp_path, online_experts_only=experts_only)
    s.chat("Earlier unrelated message", max_new_tokens=1, think=False, evidence_mode="off")
    unrelated = s.replay_buffer.episodes[-1]
    before = {name: p.detach().clone() for name, p in s.model.named_parameters()}
    flags = {name: p.requires_grad for name, p in s.model.named_parameters()}
    trained = []

    def check_mask(module, args, kwargs):
        y = kwargs.get("targets")
        if y is not None:
            x = args[0][0]
            boundary = x.tolist().index(AI_ID)
            assert (y[0, :boundary] == PAD_ID).all()
            assert y[0, boundary] == s.tokenizer.encode("8")[0]
            trained.append(True)

    hook = s.model.register_forward_pre_hook(check_mask, with_kwargs=True)
    try:
        report = _teach(s, "How many corners in a cube?", "8")["auto_sleep"]
    finally:
        hook.remove()
    assert report["accepted"] and trained and not unrelated.consolidated
    assert report["backbone_updated"] is (not experts_only)
    assert report["after"]["target_loss"] < report["before"]["target_loss"]
    now = dict(s.model.named_parameters())
    changed = {name for name, p in before.items() if not torch.equal(p, now[name])}
    if experts_only:
        assert not changed and report["ffn_layer"] is None
    else:
        assert report["ffn_layer"] in (2, 3)
        assert changed == {f"blocks.{report['ffn_layer']}.ffn.w2.weight"}
    assert all(now[name].requires_grad == old for name, old in flags.items())
    saved = _owner(tmp_path)
    assert all(torch.equal(p, now[name]) for name, p in saved.model.named_parameters())
    assert len(saved.meta["probe_baselines"]) == 3


def test_small_step_crossing_original_baseline_rolls_back_weights_growth_and_replay(tmp_path, monkeypatch):
    import neural.sleep_guard as guard

    torch.manual_seed(52)
    evaluate = guard._evaluate
    # Simulate two incremental losses of 0.03 nats on one fixed probe across a restart.
    scores = iter([4.0, 4.03, 4.03, 4.06])

    def cumulative(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        result["probe_losses"][0] = next(scores)
        return result

    monkeypatch.setattr(guard, "_evaluate", cumulative)
    s = _owner(tmp_path)
    assert _teach(s, "Initial garden flower?", "Violet.")["auto_sleep"]["accepted"]
    s = _owner(tmp_path)
    baseline = dict(s.meta["probe_baselines"])
    for msg in ("Travel by rail.", "Some new notes."):
        s.chat(msg, max_new_tokens=1, think=False, evidence_mode="off")
    params = {k: p.detach().clone() for k, p in s.model.named_parameters()}
    s.model.blocks[-1].ffn.w2.weight.grad = torch.ones_like(s.model.blocks[-1].ffn.w2.weight)
    report = _teach(s, "def plus(x, y):", "return x + y")["auto_sleep"]
    assert report["decision"] == "neurogenesis" and report["ffn_layer"] is not None
    assert report["reason"] == "cumulative_regression" and not report["backbone_updated"]
    assert report["max_probe_loss_increase"] < 0.05 < report["max_baseline_loss_increase"]
    assert s.meta["probe_baselines"] == baseline and s.meta["last_growth_event"] == 1
    assert s.sleep_count == 1 and not s.replay_buffer.episodes[-1].consolidated
    assert not s.model.blocks[-1].ffn.micro_experts[-1].frozen
    assert (s.model.blocks[-1].ffn.w2.weight.grad == 1).all()
    now = dict(s.model.named_parameters())
    assert now.keys() == params.keys() and all(torch.equal(now[k], v) for k, v in params.items())
    assert _owner(tmp_path).replay_buffer.teaching_turns == 2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_incremental_optimizer_keeps_half_precision_writes_finite(tmp_path, dtype):
    torch.manual_seed(52)
    s = _owner(tmp_path)
    s.model.to(dtype=dtype)
    report = _teach(s, "Which flower marks our northern garden?", "Violet.")["auto_sleep"]
    assert report["accepted"] and report["backbone_updated"], report
    weight = s.model.blocks[report["ffn_layer"]].ffn.w2.weight
    assert weight.dtype == dtype and torch.isfinite(weight).all()


def test_rule_trial_preserves_source_and_tests_unseen_pairs_after_reload(tmp_path):
    from neural.eval_continual import _pairs, run_trial

    s = _owner(tmp_path)
    s.save()
    (tmp_path / "sleep_probes.jsonl").write_text('{"q":"Old rule?", "a":"Blue."}\n', encoding="utf-8")
    initial = (tmp_path / "soul.pt").read_bytes()
    for rule in ("MIP", "VEK"):
        taught = {q for q, _ in _pairs(rule, False)}
        held_out = {q for q, _ in _pairs(rule, True)}
        assert len(taught) == len(held_out) == 8 and taught.isdisjoint(held_out)
    trial = run_trial(tmp_path, seed=52, experts_only=False)
    assert (tmp_path / "soul.pt").read_bytes() == initial
    assert not trial["random_init"] and len(trial["stages"]) == 2
    for stage in trial["stages"]:
        assert stage["reload_matches"] and stage["backbone_updates"] > 0
        for rule in ("MIP", "VEK"):
            score = stage["scores_after_reload"][rule]["held_out"]
            assert 0 <= score["binary_correct"] <= score["n"] == 8
