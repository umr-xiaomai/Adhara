import torch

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
