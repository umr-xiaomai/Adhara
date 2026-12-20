"""Protect replay consolidation using synthetic token sequences and scratch models."""

from __future__ import annotations

from dataclasses import asdict

import pytest
import torch

from neural.config import BOS_ID, EOS_ID, PAD_ID, NeuralBrainConfig
from neural.model import AdharaNeuralBrain
from neural.sleep_guard import guarded_sleep
from neural.sleep_replay import ReplayEpisode, SleepConsolidator, SurpriseReplayBuffer


@pytest.fixture(scope="module", autouse=True)
def single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def consolidator():
    config = NeuralBrainConfig(
        vocab_size=264, d_model=16, n_heads=2, n_layers=1, max_seq_len=8,
        memory_dim=8, memory_hidden=16, memory_chunk_size=4,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        model = AdharaNeuralBrain(config)
        model.grow_memory_banks(2)
        memory = model.blocks[0].memory
        with torch.no_grad():
            memory.live_W1.add_(0.02)
            memory.live_W2.sub_(0.025)
            memory.live_S1.fill_(0.03)
            memory.live_S2.fill_(0.04)
            memory.live_updates.fill_(5)
    for bank in memory.grown_banks:
        bank.update(created_at=0.0, last_accessed_at=0.0)
    memory.grown_banks[1]["pinned"] = True
    model.train()
    memory.eval()
    return SleepConsolidator(model, SurpriseReplayBuffer(short_term_window_hours=7.0), lr=0.002)


def _episode(marker, *, source="verified_lab", reward=0.0):
    return ReplayEpisode([BOS_ID, marker, EOS_ID], [], surprise=0.5, reward=reward, source=source)


def _sleep(consolidator, probes, **overrides):
    options = dict(steps=2, batch_size=8, relax_blend=0.4, seed=4)
    return guarded_sleep(consolidator, probes=probes, **(options | overrides))


def _snapshot(consolidator):
    model = consolidator.model
    memory = model.blocks[0].memory
    return {
        "config": asdict(model.config),
        "state": {name: value.detach().clone() for name, value in model.state_dict().items()},
        "parameters": tuple(model.parameters()),
        "gradients": tuple(param.grad for param in model.parameters()),
        "modes": tuple((module, module.training) for module in model.modules()),
        "rope": (model._rope_cos, model._rope_sin, model._rope_bucket_len),
        "banks": memory.grown_banks,
        "bank_refs": tuple(memory.grown_banks),
        "bank_values": [
            {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in bank.items()}
            for bank in memory.grown_banks
        ],
        "top_k_banks": memory.top_k_banks,
        "buffer": consolidator.buffer,
        "episodes": consolidator.buffer.episodes,
        "episode_values": [asdict(episode) for episode in consolidator.buffer.episodes],
    }


def _assert_rolled_back(consolidator, before):
    model = consolidator.model
    memory = model.blocks[0].memory
    assert asdict(model.config) == before["config"]
    assert tuple((module, module.training) for module in model.modules()) == before["modes"]
    assert len(tuple(model.parameters())) == len(before["parameters"])
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, before["state"][name]), name
    for param, original, grad in zip(model.parameters(), before["parameters"], before["gradients"]):
        assert param is original
        assert param.grad is grad
    cos, sin, length = before["rope"]
    assert model._rope_cos is cos and model._rope_sin is sin and model._rope_bucket_len == length
    assert memory.grown_banks is before["banks"]
    assert memory.top_k_banks == before["top_k_banks"]
    assert len(memory.grown_banks) == len(before["bank_refs"])
    for bank, original, values in zip(memory.grown_banks, before["bank_refs"], before["bank_values"]):
        assert bank is original and bank.keys() == values.keys()
        for name, value in values.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(bank[name], value), name
            else:
                assert bank[name] == value, name
    assert consolidator.buffer is before["buffer"]
    assert consolidator.buffer.episodes is before["episodes"]
    assert [asdict(episode) for episode in consolidator.buffer.episodes] == before["episode_values"]


def test_guard_commits_only_new_verified_replay_and_prunes(consolidator, monkeypatch):
    model = consolidator.model
    memory = model.blocks[0].memory
    kept_bank = memory.grown_banks[1]
    buffer = consolidator.buffer
    trusted = (
        "verified_lab", "human_correction", "positive_feedback", "live_feed",
        "human_teaching",
    )
    eligible = [
        buffer.add([BOS_ID, 20 + index, EOS_ID], [], surprise=0.5, source=source)
        for index, source in enumerate(trusted)
    ]
    eligible[0].evidence_key = "question-1"
    assert ReplayEpisode(**asdict(eligible[0])).evidence_key == "question-1"
    old = _episode(99)
    old.consolidated = True
    old.rehearsals = 3
    independent_probe = _episode(98, source="held_out")
    replay_duplicate = _episode(98)
    consolidated_without_probe = _episode(91)
    consolidated_without_probe.consolidated = True
    excluded = [
        replay_duplicate, old, consolidated_without_probe,
        _episode(92, source="live_chat", reward=2.0),
        _episode(90, source="memory_inject", reward=1.0),
        _episode(89, source="forced_memory", reward=1.0),
        _episode(93, source="unverified", reward=2.0),
        _episode(94, source="human_correction", reward=-0.5),
        ReplayEpisode([BOS_ID, PAD_ID], [], surprise=0.5, source="verified_lab"),
    ]
    buffer.episodes.extend(excluded)
    original_episodes = buffer.episodes
    anchor = _episode(70, source="sleep_anchor")
    consolidator.anchor_episodes.extend([anchor, *excluded[:2], *excluded[3:6]])

    collate = consolidator._collate
    trained = []

    def record_training(episodes, device):
        if torch.is_grad_enabled():
            trained.extend(tuple(ep.token_ids) for ep in episodes)
        return collate(episodes, device)

    monkeypatch.setattr(consolidator, "_collate", record_training)
    memory_forward = memory.forward

    def touch_banks(*args, **kwargs):
        if kwargs.get("use_live_memory"):
            for bank in memory.grown_banks:
                bank["last_accessed_at"] = 1_000_000_000_000.0
        return memory_forward(*args, **kwargs)

    monkeypatch.setattr(memory, "forward", touch_banks)
    with torch.no_grad():
        report = _sleep(consolidator, (independent_probe, old))

    assert report["accepted"] is True and report["reason"] == "accepted", report
    assert report["steps_run"] == 2
    assert report["episodes_replayed"] == 2 * len(eligible)
    assert report["anchor_replayed"] == 2
    assert report["expired_purged"] == 0
    assert report["relaxed_blend"] == 0.4
    assert report["pruned_memory_banks"] == 1
    assert report["new_eval_count"] == len(eligible)
    assert report["after"]["new_loss"] < report["before"]["new_loss"]
    assert report["max_probe_loss_increase"] <= 0.05
    assert len(report["after"]["probe_losses"]) == len(report["after"]["live_probe_losses"]) == 2
    assert set(trained) == {tuple(ep.token_ids) for ep in [*eligible, anchor]}
    assert all(ep.rehearsals == 2 and ep.consolidated for ep in eligible)
    assert eligible[0].evidence_key == "question-1"
    assert old.rehearsals == 3 and old.consolidated
    assert anchor.rehearsals == 0 and not anchor.consolidated
    assert all(ep.rehearsals == 0 and not ep.consolidated for ep in excluded[3:])
    assert buffer.episodes is original_episodes and buffer.episodes == [*eligible, *excluded]
    assert consolidator.buffer is buffer
    assert memory.grown_banks[0] is kept_bank and len(memory.grown_banks) == 1
    assert kept_bank["last_accessed_at"] == 0.0
    assert model.training and not memory.training
    assert _sleep(consolidator, (independent_probe, old))["reason"] == "no_new_replay"


@pytest.mark.parametrize("live", [False, True])
def test_one_regressed_probe_rolls_back_even_when_mean_improves(consolidator, monkeypatch, live):
    model = consolidator.model
    new = _episode(20)
    worse, better = _episode(21), _episode(22)
    consolidator.buffer.episodes.append(new)
    model.tok_emb.weight.grad = torch.full_like(model.tok_emb.weight, 0.1)
    before = _snapshot(consolidator)
    prune = model.prune_memory_banks
    forward = model.forward
    pruned = False

    def checked_prune(*, idle_window_seconds):
        nonlocal pruned
        assert idle_window_seconds == 7.0 * 3600.0
        assert not torch.equal(model.tok_emb.weight, before["state"]["tok_emb.weight"])
        report = prune(idle_window_seconds=idle_window_seconds)
        assert report["banks_pruned_total"] == 1
        pruned = True
        return report

    def scored_forward(inputs, **kwargs):
        if kwargs.get("targets") is not None:
            return forward(inputs, **kwargs)
        logits = torch.zeros((*inputs.shape, 264))
        if pruned:
            marker = int(inputs[0, -1])
            if marker == 20:
                logits[0, -1, EOS_ID] = 2.0
            elif kwargs["use_live_memory"] is live:
                logits[0, -1, EOS_ID] = -1.0 if marker == 21 else 3.0
        return {"logits": logits}

    monkeypatch.setattr(model, "prune_memory_banks", checked_prune)
    monkeypatch.setattr(model, "forward", scored_forward)
    report = _sleep(consolidator, (worse, better))

    assert pruned and report["accepted"] is False and report["reason"] == "probe_regression"
    assert report["episodes_replayed"] > 0 and report["pruned_memory_banks"] == 0
    mean_key = "live_probe_loss" if live else "probe_loss"
    assert report["after"][mean_key] < report["before"][mean_key]
    assert report["after"]["new_loss"] < report["before"]["new_loss"]
    assert report["max_probe_loss_increase"] > 0.05
    _assert_rolled_back(consolidator, before)


def test_no_new_gain_rolls_back_relaxation_and_pruning(consolidator):
    consolidator.lr = 0.0
    consolidator.buffer.episodes.append(_episode(30))
    before = _snapshot(consolidator)
    report = _sleep(consolidator, (_episode(40),), max_loss_increase=1.0)
    assert report["accepted"] is False and report["reason"] == "no_new_gain"
    assert report["before"]["new_loss"] == report["after"]["new_loss"]
    assert report["pruned_memory_banks"] == 0
    _assert_rolled_back(consolidator, before)


@pytest.mark.parametrize("when", ["before", "training_loss", "training_grad", "after"])
def test_non_finite_values_restore_state(consolidator, monkeypatch, when):
    model = consolidator.model
    consolidator.buffer.episodes.append(_episode(30))
    before = _snapshot(consolidator)
    forward, prune = model.forward, model.prune_memory_banks
    training_calls = 0

    def with_non_finite(inputs, **kwargs):
        nonlocal training_calls
        output = forward(inputs, **kwargs)
        if kwargs.get("targets") is not None:
            training_calls += 1
            if when == "training_loss" and training_calls == 2:
                output["loss"] = output["loss"] * float("nan")
            if when == "training_grad" and training_calls == 2:
                output["loss"].register_hook(lambda grad: grad * float("nan"))
        elif when == "before":
            output["logits"].fill_(float("nan"))
        return output

    def corrupt_momentum_after_prune(**kwargs):
        report = prune(**kwargs)
        if when == "after":
            model.blocks[0].memory.grown_banks[0]["S2"].fill_(float("inf"))
        return report

    monkeypatch.setattr(model, "forward", with_non_finite)
    monkeypatch.setattr(model, "prune_memory_banks", corrupt_momentum_after_prune)
    report = _sleep(consolidator, (_episode(40),))

    assert report["accepted"] is False
    assert report["reason"] == ("non_finite_before" if when == "before" else "non_finite")
    assert report["after"] is None and report["pruned_memory_banks"] == 0
    _assert_rolled_back(consolidator, before)


def test_exception_restores_growth_and_original_replay(consolidator, monkeypatch):
    model = consolidator.model
    model.tok_emb.weight.grad = torch.full_like(model.tok_emb.weight, 0.2)
    consolidator.buffer.episodes.extend([_episode(30), _episode(31, source="live_chat")])
    before = _snapshot(consolidator)
    consolidate = consolidator.consolidate

    def interrupted(**kwargs):
        consolidate(**kwargs)
        consolidator.buffer.episodes.clear()
        model.prune_memory_banks()
        model.grow_memory_banks()
        model.blocks[0].memory.top_k_banks = 1
        model.grow_backbone_layers(1)
        model.widen_ffn(128)
        model.extend_context(16)
        raise RuntimeError("interrupted consolidation")

    monkeypatch.setattr(consolidator, "consolidate", interrupted)
    with pytest.raises(RuntimeError) as caught:
        _sleep(consolidator, (_episode(40),))
    assert "interrupted consolidation" in str(caught.value)
    _assert_rolled_back(consolidator, before)


@pytest.mark.parametrize("reason", ["missing_probes", "invalid_probes", "empty_replay", "no_steps", "no_new_replay"])
def test_skips_without_training_or_pruning(consolidator, monkeypatch, reason):
    probe = _episode(40)
    probes = () if reason == "missing_probes" else (probe,)
    if reason == "invalid_probes":
        probe.token_ids = [BOS_ID, PAD_ID]
    if reason != "empty_replay":
        pending = _episode(30)
        pending.consolidated = reason == "no_new_replay"
        consolidator.buffer.episodes.append(pending)
    before = _snapshot(consolidator)

    def unexpected(**kwargs):
        pytest.fail("skip must not run consolidation or pruning")

    monkeypatch.setattr(consolidator, "consolidate", unexpected)
    monkeypatch.setattr(consolidator.model, "prune_memory_banks", unexpected)
    report = _sleep(consolidator, probes, steps=0 if reason == "no_steps" else 2)

    assert report["accepted"] is False and report["reason"] == reason
    assert report["before"] is None and report["after"] is None
    assert report["steps_run"] == report["episodes_replayed"] == report["pruned_memory_banks"] == 0
    _assert_rolled_back(consolidator, before)
