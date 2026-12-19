"""Dialogue-only training contracts on a real CPU model, including rejected changes."""
import json

import pytest
import torch

from neural.config import AI_ID
from neural.practice import arithmetic_sets, plan_lesson
from neural.recall import transfer_pair
from neural.serve import NeuralSoulSession
from neural.trainer import train_from_scratch


def _session(path, **options):
    torch.manual_seed(52)
    s = NeuralSoulSession(path, preset="adhara25_tiny", device="cpu", auto_save_every=0, **options)
    s._sleep_probes = s._sleep_probes[:3]
    return s


def _chat(s, message, **kw):
    return s.chat(message, max_new_tokens=1, think=False, temperature=0.0, **kw)


def test_no_leakage_and_no_teacher_needed(tmp_path):
    s = _session(tmp_path, auto_sleep_every=1)
    _chat(s, "What is 4 + 2?", user_id="other")
    _chat(s, "What is 3 + 2?", memorize=False)
    assert not s.replay_buffer.episodes
    initial = {k: v.detach().clone() for k, v in s.model.named_parameters()}
    r = _chat(s, "How much is 23 + 15?")["auto_sleep"]
    assert r["accepted"] and r["experts_added"] > 0, r
    assert r["practice"]["topic"] == "arithmetic:+"
    assert r["after"]["transfer"]["loss"] < r["before"]["transfer"]["loss"]
    assert not r["backbone_updated"]
    assert all(torch.equal(p, initial[k]) for k, p in s.model.named_parameters() if k in initial)
    assert [ep.source for ep in s.replay_buffer.episodes] == ["live_chat"]
    restored = _session(tmp_path)
    assert restored.sleep_count == 1
    assert restored.sleep()["reason"] == "no_new_replay"
    for k, p in restored.model.named_parameters():
        assert torch.equal(p, dict(s.model.named_parameters())[k])


def test_equivalent_math_questions_do_not_cross_partitions(tmp_path):
    s = _session(tmp_path)
    seen = {}
    for seed in (1, 2, 3, 17):
        pools = arithmetic_sets(s.tokenizer, s.model.config, "*", seed, counts=(10, 8, 8))
        for i, pool in enumerate(pools):
            assert len(pool) == (10, 8, 8)[i]
            for ep in pool:
                pos = ep.token_ids.index(AI_ID)
                expr = s.tokenizer.decode(ep.token_ids[2:pos], skip_special=True)
                x, y = map(int, expr.split(" * "))
                assert s.tokenizer.decode(ep.token_ids[pos+1:], skip_special=True) == str(x*y)
                assert seen.setdefault(tuple(sorted((x, y))), i) == i


@pytest.mark.parametrize("regression", [True, False])
def test_no_transfer_means_no_new_experts_or_replay_commit(tmp_path, monkeypatch, regression):
    import neural.sleep_guard as guard

    s = _session(tmp_path)
    _chat(s, "Help me with 8 × 6?")
    before = {k: v.clone() for k, v in s.model.state_dict().items()}
    first = {"correct": 1, "exact": [True, False], "loss": 2.0}
    second = {"correct": 1, "exact": [False, True], "loss": 1.0} if regression else first
    outcomes = iter((first, second))
    monkeypatch.setattr(guard, "score_practice", lambda *_: next(outcomes))
    r = s.sleep()
    assert r["reason"] == ("transfer_regression" if regression else "no_transfer_gain")
    assert not r["accepted"] and not r["added_params"] and not s.sleep_count
    assert s.replay_buffer.episodes[0].practice_pending
    assert before.keys() == s.model.state_dict().keys()
    for key, value in s.model.state_dict().items():
        assert torch.equal(value, before[key]), key


def test_owner_text_uses_user_tokens_only_and_survives_restart(tmp_path):
    s = _session(tmp_path, auto_sleep_every=0)
    messages = {f"Sensor report {i}: the lamp is green this morning." for i in range(24)}
    for text in sorted(messages):
        _chat(s, text)
    s.save()
    s = _session(tmp_path)
    lesson = plan_lesson(s.replay_buffer, s.tokenizer, s.model.config, 1)
    assert lesson.topic == "owner_text"
    for ep in lesson.examples + lesson.validation:
        assert AI_ID not in ep.token_ids
        assert s.tokenizer.decode(ep.token_ids[2:], skip_special=True) in messages
    assert not {tuple(ep.token_ids) for ep in lesson.examples} & {tuple(ep.token_ids) for ep in lesson.validation}


def test_only_explicit_adjacent_owner_corrections_are_learned(tmp_path):
    s = _session(tmp_path, online_update_every=8)
    q = "What is the code?"
    _chat(s, q)
    _chat(s, "不对，你再想一想")
    _chat(s, "不对，正确答案是蓝色。")
    assert s.learning.ledger("default").lookup(q)["status"] == "unknown"
    _chat(s, q)
    _chat(s, "No, the correct answer is wrong", user_id="guest")
    result = _chat(s, "不对，正确答案是蓝色。")
    assert result["learning"]["correction"] == "recorded"
    assert result["auto_sleep"]["accepted"] and result["auto_sleep"]["backbone_updated"]
    assert s.learning.ledger("default").lookup(q)["answer"] == "蓝色"
    _chat(s, "What time is it?")
    _chat(s, "No, the correct answer is 5", memorize=False)
    assert s.learning.ledger("default").lookup("What time is it?")["status"] == "unknown"


def test_legacy_and_online_cadences(tmp_path):
    old = _session(tmp_path / "disabled", sleep_practice=False, auto_sleep_every=4)
    for i in range(4):
        r = _chat(old, f"Compute {i} + 7?")
    assert r["auto_sleep"]["reason"] == "no_new_replay"
    assert not any(e.practice_pending for e in old.replay_buffer.episodes)
    online = _session(tmp_path / "both", auto_sleep_every=2, online_update_every=4)
    _chat(online, "How much is 14 + 12?")
    r = _chat(online, "Please double check the calculation.")
    assert r["auto_sleep"]["practice"]["topic"] == "arithmetic:+"


def test_failed_sleep_rotates_to_another_gap_on_reload(tmp_path, monkeypatch):
    import neural.sleep_guard as guard

    s = _session(tmp_path, auto_sleep_every=0)
    _chat(s, "How much is 18 + 4?")
    _chat(s, "How much is 19 - 5?")
    monkeypatch.setattr(guard, "score_practice", lambda *_: {"exact": [False] * 4, "loss": 2.0})
    first = s.sleep()
    assert first["reason"] == "no_transfer_gain"
    s.save()
    s = _session(tmp_path)
    second = s.sleep()
    assert second["reason"] == "no_transfer_gain"
    assert first["practice"]["topic"] != second["practice"]["topic"]
    assert s.sleep_count == 0 and not s.model.parameter_summary()["micro_experts_total"]


def test_default_periodic_chat_learns_from_text_without_teach(tmp_path):
    s = _session(tmp_path)
    for i in range(64):
        report = _chat(s, f"My note for trial {i} is that the meeting is on day {i%5+1}.")["auto_sleep"]
    assert report["accepted"] and report["practice"]["topic"] == "owner_text"
    assert report["after"]["transfer"]["loss"] < report["before"]["transfer"]["loss"]
    assert s.model.parameter_summary()["micro_experts_total"] > 0


def test_transfer_curriculum_and_restart(tmp_path):
    a, b = transfer_pair(7)
    assert a.question == b.question and a.answer == b.foil and a.foil == b.answer
    assert all(q != a.question for q, _ in a.turns)
    assert a.turns[0][0] == a.turns[-1][0] and a.turns[0][1] != a.turns[-1][1]
    path = tmp_path / "corpus.jsonl"
    path.write_text("\n".join(json.dumps({"text": f"A garden with {i} flowers."}) for i in range(60)))
    opts = dict(corpus_paths=[path], preset="adhara25_tiny", device="cpu", dtype="fp32", seed=13,
                grad_accum=1, batch_size=2, seq_len=24, grad_checkpoint=True, warmup_steps=4,
                val_split=0.0, num_workers=1, vocab_size=300, lr=0.002, verbose=True,
                transfer_every=1, recall_every=2, schedule_steps=2)
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    train_from_scratch(soul_dir=full, steps=2, **opts)
    train_from_scratch(soul_dir=resumed, steps=1, **opts)
    report = train_from_scratch(soul_dir=resumed, steps=1, **opts)
    assert report["transfer_pairs_seen"] == 2 and report["last_transfer_loss"] > 0
    assert report["recall_pairs_seen"] == 1
    ref = torch.load(full / "soul.pt", weights_only=True)["state_dict"]
    actual = torch.load(resumed / "soul.pt", weights_only=True)["state_dict"]
    for key in ref:
        torch.testing.assert_close(actual[key], ref[key], rtol=0, atol=0, msg=key)
