"""Curriculum and primitive checks for the Eden mechanism transplant round."""

import json
import random
import statistics

import pytest
import torch

from adhara_core import EOS_ID
from scripts import gwt_abstract_common as common


statistics_mean = statistics.mean


@pytest.fixture(autouse=True)
def restore_numerical_settings():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


@pytest.fixture(scope="module")
def world():
    data = common.curriculum(7)
    return data, common.train_tokenizer(data["rows"]["train"])


def test_curriculum_is_deterministic_and_splits_are_disjoint():
    first, second = common.curriculum(7), common.curriculum(7)
    assert first["rows"] == second["rows"] and first["rank"] == second["rank"]
    assert common.curriculum(8)["rank"] != first["rank"]
    queries = {split: {row["query"] for row in first["rows"][split]} for split in common.SPLITS}
    assert not queries["train"] & queries["combo"] and not queries["train"] & queries["symbol"]
    assert not queries["combo"] & queries["symbol"]
    rows = first["rows"]
    assert {len(rows["train"]), len(rows["combo"]), len(rows["symbol"])} == {1164, 404, 52}
    for row in rows["train"] + rows["combo"]:
        assert set(row["args"]) <= set(common.SYMBOLS[:16])
    for row in rows["symbol"]:
        assert set(row["args"]) <= set(common.SYMBOLS[16:]) and row["rule"] in common.SYMBOL_AGNOSTIC


def test_rules_follow_their_definitions(world):
    data, _ = world
    rows = [row for split in common.SPLITS for row in data["rows"][split]]
    for row in rows:
        args = row["args"]
        if row["rule"] == "swap":
            assert row["answer"] == f"{args[1]} {args[0]}"
        elif row["rule"] == "rev":
            assert row["answer"] == " ".join(reversed(args))
        elif row["rule"] == "same":
            assert row["answer"] == ("yes" if args[0] == args[1] else "no")
        elif row["rule"] == "low":
            assert row["answer"] == min(args, key=data["rank"].get)
        else:
            assert row["answer"] == data["mix"][f"{args[0]} {args[1]}"]
    same = [row for row in data["rows"]["train"] if row["rule"] == "same"]
    assert {row["answer"] for row in same} == {"yes", "no"}


def test_held_out_combinations_never_occur_in_training_for_that_rule(world):
    data, _ = world
    # Splits are independent per rule: "held out" means the RULE never saw the
    # combination, not that the pair is absent from the whole training set.
    for rule in ("swap", "low", "mix"):
        trained = {tuple(row["args"]) for row in data["rows"]["train"] if row["rule"] == rule}
        held = [row for row in data["rows"]["combo"] if row["rule"] == rule]
        assert len(trained) == 180 and len(held) == 60
        assert not any(tuple(row["args"]) in trained for row in held)
        seen = {name for row in data["rows"]["train"] if row["rule"] == rule for name in row["args"]}
        assert seen == set(common.SYMBOLS[:16])
    triples = {tuple(row["args"]) for row in data["rows"]["train"] if row["rule"] == "rev"}
    held = [row for row in data["rows"]["combo"] if row["rule"] == "rev"]
    assert len(held) == 96 and not any(tuple(row["args"]) in triples for row in held)
    unequal = {tuple(row["args"]) for row in data["rows"]["train"] if row["rule"] == "same"}
    assert all(tuple(row["args"]) not in unequal for row in data["rows"]["combo"]
               if row["rule"] == "same" and row["answer"] == "no")


def test_tokenizer_keeps_seen_words_atomic(world):
    _, tok = world
    for word in (*common.SYMBOLS[:16], *(f" {name}" for name in common.SYMBOLS[:16]), *common.RULES, "yes", "no"):
        assert len(tok.encode(word, allow_special=False)) == 1
    assert len(tok.encode("bexi", allow_special=False)) > 1


def test_pack_rows_supervises_the_answer_only(world):
    _, tok = world
    rows = common.curriculum(7)["rows"]["train"][:3]
    x, y, q_len, a_len = common.pack_rows(tok, rows)
    assert x.shape == y.shape == (3, x.size(1))
    for i, row in enumerate(rows):
        prompt = tok.encode_chat_turn(row["query"])
        answer = tok.encode(row["answer"], allow_special=False) + [EOS_ID]
        assert q_len[i] == len(prompt) and a_len[i] == len(answer)
        assert (y[i, :len(prompt) - 1] == -100).all()
        assert y[i][y[i] != -100].tolist() == answer
        assert x[i, :len(prompt) + len(answer) - 1].tolist() == prompt + answer[:-1]
    with pytest.raises(ValueError):
        common.pack_rows(tok, rows, 3)


def test_candidates_are_complete_and_seeded(world):
    data, _ = world
    for row in common.eval_rows(data):
        pool = common.candidates(row, 3)
        assert row["answer"] in pool and pool == common.candidates(row, 3)
        assert len(pool) == {"swap": 2, "rev": 6, "same": 2, "low": 16, "mix": 16}[row["rule"]]
        if row["rule"] not in ("same",):
            assert len(set(pool)) == len(pool)


def test_batched_greedy_matches_the_reference_decoder(world):
    data, tok = world
    torch.manual_seed(0)
    model = common.make_model(tok)
    rows = common.eval_rows(data)[:16]
    replies, self_pe, first_entropy = common.batched_greedy(model, tok, rows, steps=2, with_stats=True)
    assert replies == common.batched_greedy(model, tok, rows, steps=2)
    for i, row in enumerate(rows):
        reference = tok.decode(model.generate(tok.encode_chat_turn(row["query"]), temperature=0,
                                              max_new_tokens=8, use_cache=True, steps_override=2),
                               skip_special=True)
        assert replies[i] == reference
    assert all(value >= 0 for value in self_pe)


def test_question_hidden_state_does_not_read_the_answer(world):
    data, tok = world
    torch.manual_seed(0)
    model = common.make_model(tok).eval()
    rows = data["rows"]["train"][:12]
    x, _, q_len, _ = common.pack_rows(tok, rows)
    with torch.no_grad():
        full = model(x, update_stats=False, return_hidden=True)["hidden"]
        for i, row in enumerate(rows):
            prefix = x[i:i + 1, :q_len[i]]
            part = model(prefix, update_stats=False, return_hidden=True)["hidden"]
            assert torch.allclose(part[0, -1], full[i, q_len[i] - 1], atol=1e-5, rtol=1e-4)


def test_signature_is_the_mean_over_realized_answer_tokens(world):
    data, tok = world
    rows = data["rows"]["train"][:4]
    _, _, q_len, a_len = common.pack_rows(tok, rows)
    width = max(q + a for q, a in zip(q_len, a_len)) + 2
    hidden = torch.arange(4 * width * 3, dtype=torch.float32).reshape(4, width, 3)
    signature = common.answer_signature(hidden, q_len, a_len)
    for i in range(4):
        expected = hidden[i, q_len[i]:q_len[i] + a_len[i] - 1].mean(dim=0)
        assert torch.equal(signature[i], expected)


def test_mismatched_pairing_never_pairs_equal_answers():
    for answers in (["a", "b"] * 8, ["no"] * 7 + ["yes"], [str(i % 5) for i in range(17)]):
        order = common.mismatched_permutation(answers, random.Random(3))
        assert order == common.mismatched_permutation(answers, random.Random(3))
        assert len(order) == len(answers) and set(order) <= set(range(len(answers)))
        assert not any(answers[i] == answers[j] for i, j in enumerate(order))
    with pytest.raises(ValueError):
        common.mismatched_permutation(["same"] * 8, random.Random(3))


def test_summarize_reports_undefined_statistics_for_one_seed():
    single = common.summarize([0.5])
    assert single["mean"] == 0.5 and single["t"] is None and single["positive"] == 1
    paired = common.summarize([0.1, 0.3, -0.1])
    assert paired["n"] == 3 and paired["positive"] == 2 and paired["negative"] == 1
    assert paired["t"] == paired["mean"] / (paired["sd"] / 3 ** 0.5)


def test_group_metrics_uses_balanced_accuracy_for_same(world):
    data, _ = world
    rows = [dict(row) for row in data["rows"]["combo"] if row["rule"] == "same"]
    assert sum(row["answer"] == "yes" for row in rows) == 8
    # Always answering "no" is right for 120 of 128 rows but only half right
    # under the balanced score the class-imbalanced relation is given.
    for row in rows:
        row.update(reply="no", answer_nll=1.0, correct=row["answer"] == "no")
    groups = common.group_metrics(rows)
    assert groups["combo/same"]["accuracy"] == pytest.approx(0.5)
    assert statistics_mean(row["correct"] for row in rows) == pytest.approx(120 / 128)
    swap = [dict(row, reply=row["answer"], answer_nll=1.0, correct=True)
            for row in data["rows"]["combo"] if row["rule"] == "swap"]
    assert common.group_metrics(swap)["combo/swap"]["accuracy"] == pytest.approx(1.0)


def test_evaluate_leaves_state_untouched_and_reports_every_selector(world):
    data, tok = world
    torch.manual_seed(0)
    model = common.make_model(tok)
    head = torch.nn.Linear(model.config.d_model, model.config.d_model)
    # Training rows are needed for the constant-signature baseline.
    rows = ([row for row in data["rows"]["train"] if row["rule"] == "low"][:6]
            + [row for row in data["rows"]["combo"] if row["rule"] == "low"][:6])
    before = common.model_signature(model, head)
    report = common.evaluate(model, tok, rows, head=head, seed=1)
    assert common.model_signature(model, head) == before and report["state_unchanged"]
    for item in report["answers"]:
        assert {"correct", "correct_nll", "correct_mean", "correct_hyp", "hyp_cos", "hyp_margin",
                "signature_self_cos"} <= set(item)
        assert item["signature_self_cos"] > 0.99
        assert item["candidate_count"] == 16
    light = common.evaluate(model, tok, rows, with_candidates=False)
    assert "correct_nll" not in light["answers"][0]
    assert all("nll_selection" not in cell for cell in light["groups"].values() if isinstance(cell, dict))
    assert [a["reply"] for a in light["answers"]] == [a["reply"] for a in report["answers"]]


def test_train_arms_share_one_batch_sequence_and_budget(world):
    data, tok = world
    rows = data["rows"]["train"]
    width = common.pack_rows(tok, rows)[0].size(1)
    budgets, losses = [], []
    for aux in (None, "mean", "shuffled", "hypothesis"):
        torch.manual_seed(11)
        model = common.make_model(tok)
        head = torch.nn.Linear(model.config.d_model, model.config.d_model) if aux else None
        history = common.train(model, tok, rows, steps=3, batch_size=8, lr=1e-3, seed=5, width=width,
                               head=head, aux=aux, lam=1.0)
        budgets.append(history["budget"])
        losses.append(history["loss"][0])
        assert len(history["loss"]) == 1
    assert len({json.dumps(b, sort_keys=True) for b in budgets}) == 1
    # The first batch is identical, so the first loss is too in every arm.
    assert len(set(losses)) == 1
    with pytest.raises(ValueError):
        common.train(common.make_model(tok), tok, rows, steps=1, batch_size=4, lr=1e-3, seed=5, width=width,
                     aux="unknown", head=torch.nn.Linear(64, 64))
    with pytest.raises(ValueError):
        common.train(common.make_model(tok), tok, rows, steps=1, batch_size=4, lr=1e-3, seed=5, width=width,
                     aux="mean")


def test_hook_can_replace_the_optimizer(world):
    data, tok = world
    rows = data["rows"]["train"][:64]
    width = common.pack_rows(tok, rows)[0].size(1)
    torch.manual_seed(3)
    model = common.make_model(tok, page_size=4, init_pages=1, top_k_units=2, max_pages=3)
    seen = []

    def hook(step, model, opt, out, batch, x, y):
        seen.append(step)
        assert "trace" in out
        return opt

    history = common.train(model, tok, rows, steps=2, batch_size=4, lr=1e-3, seed=1, width=width,
                           hook=hook, trace=True)
    assert seen == [0, 1] and history["budget"]["optimizer_steps"] == 2
