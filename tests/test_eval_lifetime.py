"""Exercise the standalone lifecycle with a real CPU checkpoint and raw sleep."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from weakref import ref

import pytest
import torch

from neural import eval_lifetime as evaluator
from neural.config import BYTE_OFFSET, NeuralBrainConfig
from neural.model import AdharaNeuralBrain
from neural.recall import RecallCase, _episodes, encode_recall, recall_pair
from neural.tokenizer import ByteBPETokenizer


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original)


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    source = tmp_path / "input"
    tokenizer = ByteBPETokenizer(merges=[(BYTE_OFFSET + ord("a"), BYTE_OFFSET + ord("b"))])
    config = NeuralBrainConfig.from_preset(
        "tiny", vocab_size=tokenizer.vocab_size, d_model=16, n_heads=2, n_layers=1,
        max_seq_len=128, dropout=0.2, memory_dim=8, memory_hidden=12,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(18)
        model = AdharaNeuralBrain(config)
        memory = model.blocks[0].memory
        memory.spawn_memory_bank()
        memory.live_W1.fill_(0.5)
        memory.live_S2.fill_(0.1)
        memory.live_updates.fill_(7)
        model.save_soul(source, tokenizer=tokenizer, extra_meta={"test_input": True})
    monkeypatch.setenv("TMPDIR", str(source))
    monkeypatch.setenv("TEMP", str(tmp_path))
    return source, tokenizer


def _run_cli(capsys, source, *arguments):
    with torch.random.fork_rng(devices=[]):
        evaluator.main(["--soul-dir", str(source), "--device", "cpu", *arguments])
    captured = capsys.readouterr()
    assert captured.err == ""
    return json.loads(captured.out)


def test_probe_subjects_and_values_are_held_out_and_disjoint():
    catalog = _episodes()
    held_out = {
        template.format(subject=subject): (subject, scenario)
        for scenario in catalog["scenarios"]
        for subject in scenario["subjects"]
        for template in scenario["eval"]["questions"]
    }
    train_values = {case.answer for i in range(128) for case in recall_pair(i, split="train")}
    for seed in (0, 42, -9):
        probes, distractors = evaluator._select_probes(6, seed)
        assert (probes, distractors) == evaluator._select_probes(6, seed)
        assert probes != evaluator._select_probes(6, seed + 1)[0]
        values = {value for probe in probes for value in (probe.query.answer, probe.query.foil)}
        subjects = {held_out[probe.query.question][0] for probe in probes}
        assert len(subjects) == len(probes) == 18
        assert len(values) == 2 * len(probes)
        assert values.isdisjoint(train_values)
        for probe in probes:
            case = probe.query
            subject, scenario = held_out[case.question]
            assert {case.answer, case.foil}.issubset(scenario["eval"]["values"])
            assert case.turns == ()
            assert all(value not in case.question for value in values)
            if case.kind == "unwritten":
                assert probe.initial is probe.correction is None
                continue
            ack = scenario.get("acknowledgment", catalog["acknowledgment"])
            assert probe.initial == (
                scenario["fact"].format(subject=subject, value=case.answer), ack,
            )
            if case.kind == "corrected":
                assert probe.correction == (
                    scenario["correction"].format(subject=subject, value=case.foil), ack,
                )
            else:
                assert probe.correction is None
            for turn, value in ((probe.initial, case.answer), (probe.correction, case.foil)):
                if turn is not None:
                    assert {other for other in values if other in "".join(turn)} == {value}
        assert all(value not in text + reply for text, reply in distractors for value in values)

    max_pairs = sum(
        min(len(scenario["subjects"]), len(scenario["eval"]["values"]) // 2) // 3
        for scenario in catalog["scenarios"]
    )
    full_probes, _ = evaluator._select_probes(max_pairs, 42)
    assert len(full_probes) == 3 * max_pairs
    with pytest.raises(ValueError) as caught:
        evaluator._select_probes(max_pairs + 1, 42)
    assert f"between 1 and {max_pairs}" in str(caught.value)


def test_cli_lifecycle_replays_only_written_facts_and_reloads_from_disk(checkpoint, tmp_path, monkeypatch, capsys):
    source, tokenizer = checkpoint
    original_files = {path.name: path.read_bytes() for path in source.iterdir()}
    probes, distractors = evaluator._select_probes(3, 42)
    first_writes = [tokenizer.encode_chat_turn(*p.initial) for p in probes if p.initial is not None]
    noise_writes = [tokenizer.encode_chat_turn(*turn) for turn in distractors]
    last_writes = [tokenizer.encode_chat_turn(*p.correction) for p in probes if p.correction is not None]
    expected_writes = first_writes + noise_writes + last_writes
    replay_tokens = {tuple(ids) for ids in first_writes + last_writes}
    query_inputs = [encode_recall(p.query, tokenizer, "cpu")[1] for p in probes]

    loads, writes, reads, replays = [], [], [], []
    saved_state = {}
    initial_embedding = []
    real_load = AdharaNeuralBrain.load_soul
    real_save = AdharaNeuralBrain.save_soul
    real_write = AdharaNeuralBrain.memorize_online
    real_forward = AdharaNeuralBrain.forward

    def trace_load(cls, location, *, device):
        location = Path(location)
        if loads:
            assert loads[0][1]() is None
            assert location.parent.parent == tmp_path
            assert (location / "soul.pt").is_file()
        result = real_load(location, device=device)
        model, loaded_tokenizer, _ = result
        assert loaded_tokenizer.to_dict() == tokenizer.to_dict()
        loads.append((location, ref(model)))
        if len(loads) == 1:
            initial_embedding.append(model.tok_emb.weight.detach().clone())
        else:
            assert model.state_dict().keys() == saved_state.keys()
            assert all(torch.equal(tensor, saved_state[name]) for name, tensor in model.state_dict().items())
        return result

    def trace_save(model, location, **kwargs):
        assert model is loads[0][1]()
        assert Path(location).parent.parent == tmp_path
        assert not Path(location).is_relative_to(source)
        assert not torch.equal(model.tok_emb.weight, initial_embedding[0])
        saved_state.update({name: tensor.clone() for name, tensor in model.state_dict().items()})
        return real_save(model, location, **kwargs)

    def trace_write(model, ids, **kwargs):
        memory = model.blocks[0].memory
        assert model is loads[0][1]()
        assert memory.live_updates.item() == len(writes)
        assert kwargs == {"steps": 3, "allow_grow": False}
        writes.append(ids)
        return real_write(model, ids, **kwargs)

    def trace_forward(model, ids, **kwargs):
        memory = model.blocks[0].memory
        if kwargs["use_live_memory"]:
            assert not torch.is_grad_enabled() and not model.training
            assert kwargs == {"use_live_memory": True}
            assert torch.equal(ids, query_inputs[len(reads) % len(probes)])
            assert memory.grown_banks == []
            updates = memory.live_updates.item()
            reads.append(updates)
            if updates == 0:
                assert torch.equal(memory.live_W1, memory.W1_init)
                assert torch.equal(memory.live_W2, memory.W2_init)
                assert not memory.live_S1.any() and not memory.live_S2.any()
        else:
            assert torch.is_grad_enabled() and model.training
            assert model is loads[0][1]()
            targets = kwargs["targets"]
            assert ids.shape[0] == targets.shape[0] == 1
            tokens = tuple(ids[0].tolist() + targets[0, -1:].tolist())
            assert tokens in replay_tokens
            assert targets[0].tolist() == list(tokens[1:])
            replays.append(tokens)
        return real_forward(model, ids, **kwargs)

    def unused_generation(*args, **kwargs):
        pytest.fail("generation ran with --no-generation")

    monkeypatch.setattr(AdharaNeuralBrain, "load_soul", classmethod(trace_load))
    monkeypatch.setattr(AdharaNeuralBrain, "save_soul", trace_save)
    monkeypatch.setattr(AdharaNeuralBrain, "memorize_online", trace_write)
    monkeypatch.setattr(AdharaNeuralBrain, "forward", trace_forward)
    monkeypatch.setattr(AdharaNeuralBrain, "generate", unused_generation)
    report = _run_cli(capsys, source, "--pairs", "3", "--seed", "42", "--no-generation")

    assert writes == expected_writes
    assert len(loads) == 2 and loads[0][0] == source
    assert not loads[1][0].parent.exists()
    assert {path.name: path.read_bytes() for path in source.iterdir()} == original_files
    assert (report["split"], report["device"], report["seed"], report["pairs"]) == ("eval", "cpu", 42, 3)
    assert report["generation"] == {"enabled": False, "max_new_tokens": None}
    stages = report["stages"]
    stage_names = ("baseline", "after_write", "after_interference", "after_correction", "after_sleep", "after_reload")
    update_counts = [0, len(first_writes), len(first_writes + noise_writes)] + [len(expected_writes)] * 3
    assert tuple(stages) == stage_names
    assert [stage["live_updates"] for stage in stages.values()] == update_counts
    assert reads == [count for count in update_counts for _ in probes]
    assert report["interference_writes"] == len(noise_writes)
    sleep = report["sleep"]
    assert sleep["mode"] == "standalone_raw_unprotected"
    assert sleep["anchor_replayed"] == 0
    assert sleep["steps_run"] == sleep["episodes_replayed"] == len(replays) == 8
    replay_counts = Counter(replays)
    assert [ep["rehearsals"] for ep in sleep["episodes"]] == [
        replay_counts[tuple(ids)] for ids in first_writes + last_writes
    ]
    assert sleep["drift_before_relax"] != sleep["drift_after_relax"]
    for cohort, after in stages["after_reload"]["by_cohort"].items():
        before = stages["after_sleep"]["by_cohort"][cohort]
        assert after["scores"] == before["scores"]
        assert after["vs_previous"]["mean_margin_delta"] == 0.0
        assert after["generation_exact_match_count"] is None
        assert after["cases"] == 3
        assert all(score["response"] is None for score in after["scores"])


def test_generation_uses_bare_questions_and_run_is_reproducible(checkpoint, monkeypatch, capsys):
    source, tokenizer = checkpoint
    prompts = []
    real_generate = AdharaNeuralBrain.generate

    def trace_generate(model, prompt, **kwargs):
        assert kwargs == dict(
            max_new_tokens=2, temperature=0.0, repetition_penalty=1.0, use_live_memory=True,
        )
        prompts.append(prompt)
        return real_generate(model, prompt, **kwargs)

    monkeypatch.setattr(AdharaNeuralBrain, "generate", trace_generate)
    args = ("--pairs", "1", "--seed", "9", "--max-new-tokens", "2", "--sleep-steps", "2")
    first = _run_cli(capsys, source, *args)
    second = _run_cli(capsys, source, *args)
    assert first == second
    expected_prompts = [
        tokenizer.encode_conversation_prompt(probe["question"], autonomous=False) for probe in first["probes"]
    ]
    assert prompts == expected_prompts * (2 * len(first["stages"]))
    assert first["generation"] == {"enabled": True, "max_new_tokens": 2}
    for stage in first["stages"].values():
        for cohort in stage["by_cohort"].values():
            score, = cohort["scores"]
            assert score["exact_match"] == (score["response"].strip() == score["expected"].strip())


def test_correction_metrics_keep_the_target_fixed_across_each_comparison():
    probes = [
        (i, evaluator._Probe(RecallCase("corrected", (), f"question {i}", "old", "new"))) for i in range(3)
    ]

    def snapshot(*rows):
        return evaluator._Snapshot([evaluator._Reading(a, b, response) for a, b, response in rows], 0)

    snapshots = {
        "baseline": snapshot((-1, -2, "old"), (-3, -2, "new"), (-2, -2, "")),
        "after_interference": snapshot((-1, -2, "old"), (-1, -2, "old"), (-2, -2, "")),
        "after_correction": snapshot((-3, -2, "new"), (-1, -2, " old "), (-2, -2, "")),
        "after_sleep": snapshot((-1, -2, "old"), (-3, -2, "new"), (-2, -2, "")),
    }
    corrected = evaluator._panel_report(probes, snapshots, "after_correction", "after_interference", "corrected")
    assert corrected["ranking_correct"] == corrected["ranking_tied"] == corrected["ranking_stale_count"] == 1
    assert corrected["generation_stale_count"] == corrected["ranking_correction_flip_count"] == 1
    assert corrected["vs_baseline"]["ranking_forgotten"] == corrected["vs_baseline"]["ranking_gained"] == 1
    assert corrected["vs_previous"]["reference_mean_margin"] == pytest.approx(-2 / 3)
    assert corrected["vs_previous"]["mean_margin_delta"] == pytest.approx(2 / 3)
    assert corrected["vs_previous"]["ranking_forgotten"] == 0
    assert corrected["vs_previous"]["ranking_gained"] == 1
    assert all(score["expected"] == "new" for score in corrected["scores"])
    slept = evaluator._panel_report(probes, snapshots, "after_sleep", "after_correction", "corrected")
    for method in ("ranking", "generation"):
        assert slept["vs_acquisition"][f"{method}_forgotten"] == 1
        assert slept["vs_acquisition"][f"{method}_gained"] == 1
