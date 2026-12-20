"""CPU tests for v4.3 counterfactual recall episodes and answer scoring."""

from dataclasses import FrozenInstanceError

import pytest
import torch

from neural.config import AI_ID, EOS_ID, PAD_ID
from neural.recall import RecallCase, answer_scores, encode_recall, recall_loss, recall_pair
from neural.tokenizer import ByteBPETokenizer


def test_recall_splits_are_disjoint_and_balanced():
    questions = {"train": set(), "eval": set()}
    values = {"train": set(), "eval": set()}
    for split in questions:
        for seed in (0, 42, 712):
            pairs = [recall_pair(i, split=split, seed=seed) for i in range(72)]
            assert [case.kind for case, _ in pairs] == ["direct", "distractor", "correction"] * 24
            questions[split].update(case.question for case, _ in pairs)
            values[split].update(value for case, _ in pairs for value in (case.answer, case.foil))
    assert questions["train"].isdisjoint(questions["eval"])
    assert values["train"].isdisjoint(values["eval"])
    # Both scanners must cover ASCII and non-ASCII punctuation.
    for split in ("train", "eval"):
        assert any(q.isascii() for q in questions[split])
        assert any(not q.isascii() for q in questions[split])


def test_recall_pairs_are_deterministic_and_frozen():
    expected = [recall_pair(i) for i in range(12)]
    assert expected != [recall_pair(i, seed=27) for i in range(12)]
    assert expected == [recall_pair(i, split="train", seed=42) for i in range(12)]
    with pytest.raises(FrozenInstanceError):
        expected[0][0].answer = "新答案"
    with pytest.raises(ValueError) as caught:
        recall_pair(0, split="other")
    assert "split" in str(caught.value)


@pytest.mark.parametrize("split", ["train", "eval"])
def test_recall_pair_changes_only_facts_and_keeps_candidates_out_of_prompts(split):
    for i in range(72):
        case, opposite = recall_pair(i, split=split)
        assert case.kind == opposite.kind
        assert case.question == opposite.question
        assert (case.answer, case.foil) == (opposite.foil, opposite.answer)
        assert case.answer != case.foil
        assert len(case.turns) == len(opposite.turns) == (1 if case.kind == "direct" else 2)
        for value in (case.answer, case.foil):
            assert value not in case.question
            assert all(value not in reply for _, reply in case.turns + opposite.turns)

        fact_values = (case.foil, case.answer) if case.kind == "correction" else (case.answer,)
        for (fact, ack), (other_fact, other_ack), value in zip(case.turns, opposite.turns, fact_values):
            other_value = case.foil if value == case.answer else case.answer
            assert value in fact and other_value not in fact
            assert other_fact == fact.replace(value, other_value)
            assert ack == other_ack
        if case.kind == "distractor":
            assert case.turns[1] == opposite.turns[1]
            assert all(value not in case.turns[1][0] for value in (case.answer, case.foil))


@pytest.mark.parametrize("with_history", [False, True])
def test_encode_recall_shifts_and_masks_answer_and_eos(with_history):
    case = RecallCase(
        "correction",
        (("画室钥匙在前台抽屉。", "知道了。"), ("画室钥匙改放在木匣里。", "知道了。")),
        "画室钥匙放哪了？",
        "木匣里",
        "前台抽屉",
    )
    tokenizer = ByteBPETokenizer()
    writes, input_ids, targets = encode_recall(case, tokenizer, "cpu", with_history=with_history)
    assert isinstance(writes, tuple)
    assert len(writes) == len(case.turns)
    for write, turn in zip(writes, case.turns):
        assert write.tolist() == [tokenizer.encode_chat_turn(*turn)]
    for tensor in (*writes, input_ids, targets):
        assert tensor.dtype == torch.long
        assert tensor.device.type == "cpu"

    prompt = tokenizer.encode_conversation_prompt(
        case.question, recent_turns=case.turns if with_history else None, autonomous=False
    )
    candidates = [tokenizer.encode(value) for value in (case.answer, case.foil)]
    assert input_ids.shape == targets.shape == (2, len(prompt) + max(map(len, candidates)))
    assert prompt[-1] == AI_ID
    for row, candidate in enumerate(candidates):
        padding = [PAD_ID] * (input_ids.size(1) - len(prompt) - len(candidate))
        assert input_ids[row].tolist() == prompt + candidate + padding
        assert targets[row].tolist() == [PAD_ID] * (len(prompt) - 1) + candidate + [EOS_ID] + padding


def test_answer_scores_and_recall_loss_are_normalized_and_differentiable():
    targets = torch.tensor([[PAD_ID, 3, EOS_ID, PAD_ID], [PAD_ID, 4, 3, EOS_ID]])
    rng = torch.Generator().manual_seed(31)
    logits = torch.randn(2, 4, 6, generator=rng).half().requires_grad_()
    logp = logits.detach().float().log_softmax(dim=-1)
    expected = torch.stack((
        logp[0, [1, 2], [3, EOS_ID]].mean(),
        logp[1, [1, 2, 3], [4, 3, EOS_ID]].mean(),
    ))

    scores = answer_scores(logits, targets)
    assert scores.shape == (2,)
    assert scores.dtype == torch.float32
    torch.testing.assert_close(scores, expected)
    (score_grad,) = torch.autograd.grad(scores.sum(), logits)
    assert (score_grad[0, 1, 3] > 0) and (score_grad[1, 1, 4] > 0)
    assert torch.count_nonzero(score_grad[targets == PAD_ID]) == 0

    loss = recall_loss(logits, targets)
    assert loss.ndim == 0 and loss.dtype == torch.float32
    margin_penalty = torch.logaddexp(torch.zeros(()), expected[1] - expected[0])
    torch.testing.assert_close(loss, -expected[0] + margin_penalty)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[targets == PAD_ID]) == 0
    assert logits.grad[0, 1, 3] < 0
    assert logits.grad[1, 1, 4] > 0


def test_recall_loss_is_stable_for_a_large_negative_margin():
    logits = torch.tensor([[[120.0, 0.0, -120.0]], [[0.0, -120.0, 120.0]]], requires_grad=True)
    targets = torch.full((2, 1), EOS_ID)
    loss = recall_loss(logits, targets)
    torch.testing.assert_close(loss, torch.tensor(480.0))
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
