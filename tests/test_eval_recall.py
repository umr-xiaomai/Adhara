"""Verify held-out recall ablations on the real fast-memory model."""

from __future__ import annotations

import json
from collections import deque
from copy import deepcopy
from pathlib import Path

import pytest
import torch

import neural.eval_recall as evaluator
from neural.config import BASE_VOCAB_SIZE, NeuralBrainConfig
from neural.eval_recall import _CaseScore, _summarize_condition, evaluate_recall
from neural.model import AdharaNeuralBrain
from neural.recall import answer_scores, encode_recall, recall_pair
from neural.tokenizer import ByteBPETokenizer


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original_threads)


@pytest.fixture
def tiny_model():
    config = NeuralBrainConfig(
        vocab_size=BASE_VOCAB_SIZE, d_model=16, n_heads=2, n_layers=1,
        max_seq_len=512, dropout=0.2, memory_dim=8, memory_hidden=12,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(18)
        model = AdharaNeuralBrain(config)
        model.blocks[0].attn.eval()
        memory = model.blocks[0].memory
        memory.spawn_memory_bank()
        memory.live_W1.fill_(0.5)
        memory.live_W2.fill_(0.5)
        memory.live_S1.fill_(0.1)
        memory.live_S2.fill_(0.1)
        memory.live_updates.fill_(7)
    return model


def test_condition_summary_requires_two_strict_wins_for_a_flip():
    scores = [
        (_CaseScore(1.0, exact_match=True), _CaseScore(2.0, exact_match=False)),
        (_CaseScore(1.0, exact_match=False), _CaseScore(-1.0, exact_match=True)),
        (_CaseScore(0.0, exact_match=True), _CaseScore(0.0, exact_match=True)),
        (_CaseScore(0.0, exact_match=False), _CaseScore(1.0, exact_match=False)),
    ]
    stats = _summarize_condition(scores)
    assert stats["ranking_correct"] == 4
    assert stats["ranking_wrong"] == 1
    assert stats["ranking_tied"] == 3
    assert stats["ranking_accuracy"] == 0.5
    assert stats["paired_flip_count"] == 1
    assert stats["paired_flip_rate"] == 0.25
    assert stats["mean_margin"] == 0.5
    assert stats["generation_exact_match_count"] == 4
    assert stats["generation_exact_match_rate"] == 0.5
    assert stats["paired_generation_exact_match_count"] == 1
    assert stats["paired_generation_exact_match_rate"] == 0.25


def test_real_recall_ablations_reset_between_cases(tiny_model, monkeypatch):
    events = deque()
    real_forward = AdharaNeuralBrain.forward
    real_write = AdharaNeuralBrain.memorize_online

    def trace_read(self, input_ids, **kwargs):
        assert kwargs["use_live_memory"] is True
        assert all(not module.training for module in self.modules())
        memory = self.blocks[0].memory
        assert memory.grown_banks == []
        updates = int(memory.live_updates.item())
        if updates == 0:
            assert torch.equal(memory.live_W1, memory.W1_init)
            assert torch.equal(memory.live_W2, memory.W2_init)
            assert not memory.live_S1.any()
            assert not memory.live_S2.any()
        else:
            assert not torch.equal(memory.live_W2, memory.W2_init)
        out = real_forward(self, input_ids, **kwargs)
        events.append(("read", updates, input_ids, out["logits"]))
        return out

    def trace_write(self, input_ids, **kwargs):
        assert kwargs == {"steps": 3, "allow_grow": False}
        updates = int(self.blocks[0].memory.live_updates.item())
        events.append(("write", updates, input_ids, None))
        result = real_write(self, input_ids, **kwargs)
        assert result["weight_delta"] > 0
        return result

    def read_margin(input_ids, targets, updates):
        action, observed_updates, observed_ids, logits = events.popleft()
        assert (action, observed_updates) == ("read", updates)
        assert torch.equal(input_ids, observed_ids)
        correct, foil = answer_scores(logits, targets).tolist()
        return correct - foil

    tokenizer = ByteBPETokenizer()
    monkeypatch.setattr(AdharaNeuralBrain, "forward", trace_read)
    monkeypatch.setattr(AdharaNeuralBrain, "memorize_online", trace_write)
    report = evaluate_recall(tiny_model, tokenizer, pairs=3, seed=71, generate=False)

    assert report["split"] == "eval"
    assert report["seed"] == 71
    assert report["pairs"] == 3
    assert report["generation"] == {"enabled": False, "max_new_tokens": None}
    assert set(report["by_kind"]) == {"direct", "distractor", "correction"}
    assert len(report["examples"]) == 3

    for index, example in enumerate(report["examples"]):
        first, second = recall_pair(index, split="eval", seed=71)
        assert (example["index"], example["kind"], example["question"]) == (index, first.kind, first.question)
        margins = []
        for case, scored in zip((first, second), example["cases"], strict=True):
            writes, bare_ids, bare_targets = encode_recall(case, tokenizer, "cpu")
            _, history_ids, history_targets = encode_recall(case, tokenizer, "cpu", with_history=True)
            expected = {
                "baseline": read_margin(bare_ids, bare_targets, 0),
                "history_only": read_margin(history_ids, history_targets, 0),
            }
            for updates, ids in enumerate(writes):
                action, observed_updates, observed_ids, _ = events.popleft()
                assert (action, observed_updates) == ("write", updates)
                assert torch.equal(ids, observed_ids)
            expected["memory_only"] = read_margin(bare_ids, bare_targets, len(writes))
            expected["both"] = read_margin(history_ids, history_targets, len(writes))
            assert scored["turns"] == case.turns
            assert (scored["answer"], scored["foil"]) == (case.answer, case.foil)
            assert {name: score["margin"] for name, score in scored["conditions"].items()} == expected
            margins.append(expected)

        assert margins[0]["baseline"] == -margins[1]["baseline"]
        for name, stats in report["by_kind"][first.kind].items():
            a, b = [margin[name] for margin in margins]
            assert stats["cases"] == 2
            assert stats["mean_margin"] == (a + b) / 2
            assert stats["mean_margin_delta_vs_baseline"] == stats["mean_margin"]
            assert stats["paired_flip_count"] == int(a > 0 and b > 0)

    assert not events
    baseline = report["overall"]["baseline"]
    assert baseline["cases"] == 6
    assert baseline["paired_flip_count"] == 0
    assert baseline["ranking_correct"] == baseline["ranking_wrong"]
    assert baseline["generation_exact_match_count"] is None
    assert baseline["paired_generation_exact_match_count"] is None


@pytest.mark.parametrize("fail", [False, True], ids=["success", "write_error"])
def test_evaluate_preserves_caller_model(tiny_model, monkeypatch, fail):
    training = [module.training for module in tiny_model.modules()]
    buffers = {name: (tensor, tensor.clone()) for name, tensor in tiny_model.named_buffers()}
    parameters = {name: tensor.detach().clone() for name, tensor in tiny_model.named_parameters()}
    banks = tiny_model.blocks[0].memory.grown_banks
    bank = banks[0]
    saved_bank = deepcopy(bank)
    rope_bucket = tiny_model._rope_bucket_len

    if fail:
        real_write = AdharaNeuralBrain.memorize_online

        def interrupt_write(self, *args, **kwargs):
            real_write(self, *args, **kwargs)
            self.blocks[0].memory.spawn_memory_bank()
            self._get_rope(self.config.max_seq_len + 1, 0, self.tok_emb.weight.device)
            raise RuntimeError("injected write error")

        monkeypatch.setattr(AdharaNeuralBrain, "memorize_online", interrupt_write)
        with pytest.raises(RuntimeError) as caught:
            evaluate_recall(tiny_model, ByteBPETokenizer(), pairs=1, generate=False)
        assert "injected write error" in str(caught.value)
    else:
        evaluate_recall(tiny_model, ByteBPETokenizer(), pairs=1, generate=False)

    assert [module.training for module in tiny_model.modules()] == training
    assert tiny_model._rope_bucket_len == rope_bucket
    for name, tensor in tiny_model.named_buffers():
        original, saved = buffers[name]
        assert tensor is original
        assert torch.equal(tensor, saved)
    for name, tensor in tiny_model.named_parameters():
        assert torch.equal(tensor, parameters[name])
    assert tiny_model.blocks[0].memory.grown_banks is banks
    assert len(banks) == 1 and banks[0] is bank
    assert bank.keys() == saved_bank.keys()
    for key, saved in saved_bank.items():
        if isinstance(saved, torch.Tensor):
            assert torch.equal(bank[key], saved)
        else:
            assert bank[key] == saved


def test_greedy_generation_uses_the_uncued_conversation_prompt(tiny_model, monkeypatch):
    calls = deque()
    real_generate = AdharaNeuralBrain.generate

    def trace_generate(self, prompt, **kwargs):
        output = real_generate(self, prompt, **kwargs)
        calls.append((prompt, kwargs, output["new_token_ids"]))
        return output

    monkeypatch.setattr(AdharaNeuralBrain, "generate", trace_generate)
    tokenizer = ByteBPETokenizer()
    report = evaluate_recall(tiny_model, tokenizer, pairs=1, seed=9, max_new_tokens=2)
    cases = recall_pair(0, split="eval", seed=9)
    case_examples = report["examples"][0]["cases"]
    conditions = (("baseline", False), ("history_only", True), ("memory_only", False), ("both", True))
    for case, example in zip(cases, case_examples, strict=True):
        for name, history in conditions:
            prompt, kwargs, new_ids = calls.popleft()
            assert prompt == tokenizer.encode_conversation_prompt(
                case.question, recent_turns=case.turns if history else None, autonomous=False,
            )
            assert kwargs == dict(
                max_new_tokens=2, temperature=0.0, repetition_penalty=1.0, use_live_memory=True,
            )
            assert len(new_ids) <= 2
            response = tokenizer.decode(new_ids)
            score = example["conditions"][name]
            assert score["response"] == response
            assert score["exact_match"] == (response.strip() == case.answer.strip())
    for name, _ in conditions:
        pair_match = all(example["conditions"][name]["exact_match"] for example in case_examples)
        overall = report["overall"][name]
        assert overall["paired_generation_exact_match_count"] == int(pair_match)
        assert report["by_kind"][cases[0].kind][name]["paired_generation_exact_match_count"] == int(pair_match)
    assert not calls


def test_cli_evaluates_its_loaded_model_without_copying(tiny_model, monkeypatch, capsys):
    def load_soul(soul_dir, *, device):
        assert soul_dir == Path("test-soul")
        assert device == torch.device("cpu")
        return tiny_model, ByteBPETokenizer(), {}

    def fail_copy(_model):
        pytest.fail("the CLI should evaluate the model it owns directly")

    monkeypatch.setattr(AdharaNeuralBrain, "load_soul", staticmethod(load_soul))
    monkeypatch.setattr(evaluator, "deepcopy", fail_copy)
    evaluator.main(["--soul-dir", "test-soul", "--device", "cpu", "--pairs", "1", "--seed", "9", "--no-generation"])
    report = json.loads(capsys.readouterr().out)
    assert (report["device"], report["pairs"], report["seed"]) == ("cpu", 1, 9)
    assert report["generation"]["enabled"] is False
    assert tiny_model.blocks[0].memory.grown_banks == []
