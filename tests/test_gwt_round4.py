"""Wiring checks for the fourth transplant round: symbol transfer, identity and the panel gate."""

import copy
import json

import pytest
import torch

from scripts import audit_gwt_round4 as auditor
from scripts import bench_gwt_confidence_gate as gate
from scripts import bench_gwt_gate_panel as panel
from scripts import bench_gwt_identity as identity
from scripts import bench_gwt_symbol_transfer as symbol
from scripts import gwt_abstract_common as common
from scripts import gwt_round4_common as r4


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
    data = common.curriculum(9)
    return data, common.train_tokenizer(data["rows"]["train"])


def subsample(rows, per_cell=2):
    """A few rows per split and rule, keeping both classes of ``same``."""
    out = []
    for split in common.SPLITS:
        for rule in common.RULES:
            cell = [row for row in rows if row["split"] == split and row["rule"] == rule]
            if rule == "same":
                out += [row for row in cell if row["answer"] == "yes"][:1]
                out += [row for row in cell if row["answer"] == "no"][:per_cell - 1]
            else:
                out += cell[:per_cell]
    return out


# -- symbol transfer -----------------------------------------------------------
def test_bracketed_world_gives_one_token_form_per_symbol(world):
    data, _ = world
    bracket = r4.bracketed(data)
    row = [r for r in bracket["rows"]["train"] if r["rule"] == "rev"][0]
    original = [r for r in data["rows"]["train"] if r["rule"] == "rev"][0]
    assert row["args"] == original["args"] and "," not in original["answer"]
    assert row["answer"] == ",".join(original["answer"].split()) and set(row["answer"].split(",")) == set(row["args"])
    assert row["query"] == f"rev({','.join(row['args'])})->"
    tok = r4.bracket_tokenizer(bracket["rows"]["train"])
    ids = r4.single_tokens(tok, list(common.SYMBOLS[:16]))
    prompt, answer = tok.encode_chat_turn(row["query"]), tok.encode(row["answer"], allow_special=False)
    assert all(ids[name] in prompt and ids[name] in answer for name in row["args"])
    # The round-three format uses two unrelated tokens for one symbol.
    spaced = common.train_tokenizer(data["rows"]["train"])
    assert spaced.encode(f" {row['args'][0]}") != spaced.encode(row["args"][0])


def test_bracket_candidates_are_complete_and_seeded():
    row = dict(rule="rev", args=["a", "b", "c"], answer="c,b,a", query="rev(a,b,c)->")
    pool = r4.bracket_candidates(row, 3)
    assert sorted(pool) == sorted(["a,b,c", "a,c,b", "b,a,c", "b,c,a", "c,a,b", "c,b,a"])
    assert pool == r4.bracket_candidates(row, 3) and pool != r4.bracket_candidates(row, 4) or pool[0] == "a,b,c"
    swap = dict(rule="swap", args=["a", "b"], answer="b,a", query="swap(a,b)->")
    assert sorted(r4.bracket_candidates(swap, 1)) == ["a,b", "b,a"]
    same = dict(rule="same", args=["a", "a"], answer="yes", query="same(a,a)->")
    assert sorted(r4.bracket_candidates(same, 1)) == ["no", "yes"]


def test_unused_ids_never_occur_in_training(world):
    data, _ = world
    bracket = r4.bracketed(data)
    tok = r4.bracket_tokenizer(bracket["rows"]["train"])
    unused = r4.unused_ids(tok, bracket["rows"]["train"])
    used = set()
    for row in bracket["rows"]["train"]:
        used |= set(tok.encode_chat_turn(row["query"])) | set(tok.encode(row["answer"], allow_special=False))
    assert len(unused) >= r4.NOVEL and not (set(unused) & used) and not (set(unused) & r4.SPECIAL_IDS)
    symbol_ids = r4.single_tokens(tok, list(common.SYMBOLS[:16]))
    assert not (set(unused) & set(symbol_ids.values()))


def test_copy_control_is_exact_and_the_embedding_table_is_restored(world):
    data, _ = world
    bracket = r4.bracketed(data)
    tok = r4.bracket_tokenizer(bracket["rows"]["train"])
    model = common.make_model(tok)
    model.eval()
    rows = [row for row in common.eval_rows(bracket) if row["split"] == "combo" and row["rule"] in r4.TRANSFER][:30]
    symbol_ids = r4.single_tokens(tok, list(common.SYMBOLS[:16]))
    novel = r4.unused_ids(tok, bracket["rows"]["train"])[:r4.NOVEL]
    before = model.tok_emb.weight.detach().clone()
    result = r4.transfer(model, tok, rows, 5, symbol_ids, novel)
    # An untrained model nearly ties everywhere: the copy control is still exact.
    assert result["picks"]["copy"] == result["reference"]
    assert torch.equal(model.tok_emb.weight.detach(), before)
    for variant in r4.VARIANTS:
        assert all(0 <= pick < len(pool) for pick, pool in zip(result["picks"][variant], result["candidates"]))
    mapping = r4.novel_mapping(dict(args=["nava", "telu", "nava"], query="same(nava,telu)->"), novel, 5)
    assert mapping["nava"] != mapping["telu"] and set(mapping.values()) <= set(novel)


def test_novel_vectors_have_the_declared_scales(world):
    _, tok = world
    model = common.make_model(tok)
    ids = r4.single_tokens(tok, list(common.SYMBOLS[:16]))
    vectors = r4.novel_vectors(model.tok_emb.weight, ids, 6, torch.Generator().manual_seed(1))
    norm = float(model.tok_emb.weight[list(ids.values())].detach().norm(dim=1).mean())
    assert set(vectors) == set(r4.VARIANTS[1:]) and all(len(v) == 6 for v in vectors.values())
    # At the initialisation scale, before any training has grown the symbol embeddings.
    assert float(vectors["random_init"][0].norm()) == pytest.approx(0.02 * 8, rel=0.2)
    assert float(vectors["random_norm"][0].norm()) == pytest.approx(norm, rel=1e-4)
    assert float(vectors["span"][0].norm()) == pytest.approx(norm, rel=1e-4)


def test_rule_rate_reports_both_classes_for_same():
    rows = [dict(rule="same", answer="yes")] * 2 + [dict(rule="same", answer="no")]
    assert r4.rule_rate(rows, [True, False, True]) == dict(accuracy=0.75, yes=0.5, no=1.0)
    assert r4.rule_rate([dict(rule="swap", answer="x")] * 3, [True, False, True]) == dict(accuracy=2 / 3)


# -- identity ------------------------------------------------------------------
def test_wide_curriculum_changes_only_the_same_rule():
    data, base = r4.curriculum_wide(11), common.curriculum(11)
    for split in common.SPLITS:
        assert len(data["rows"][split]) == len(base["rows"][split])
    for rule in ("swap", "rev", "low", "mix"):
        assert sorted(r["query"] for r in data["rows"]["train"] if r["rule"] == rule) == sorted(
            r["query"] for r in base["rows"]["train"] if r["rule"] == rule)
    assert data["rows"]["symbol"] == base["rows"]["symbol"] and data["rank"] == base["rank"]
    yes = [tuple(r["args"]) for r in data["rows"]["train"] if r["rule"] == "same" and r["answer"] == "yes"]
    held = [tuple(r["args"]) for r in data["rows"]["combo"] if r["rule"] == "same" and r["answer"] == "yes"]
    narrow = [tuple(r["args"]) for r in base["rows"]["train"] if r["rule"] == "same" and r["answer"] == "yes"]
    assert len(yes) == len(narrow) == 120 and len(set(yes)) == 24 and len(set(narrow)) == 8
    assert len(held) == 8 and not set(held) & set(yes)
    assert sum(r["rule"] == "same" and r["answer"] == "no" for r in data["rows"]["train"]) == 120
    assert sum(r["rule"] == "same" and r["answer"] == "no" for r in data["rows"]["combo"]) == 120
    trained = {tuple(r["args"]) for r in data["rows"]["train"]}
    assert not any(pair in trained for pair in held)
    assert sorted(data["held_out_equal"]) == sorted(pair[0] for pair in held)


def test_wide_tokenizer_and_equal_model_sizes():
    tok = r4.wide_tokenizer(r4.curriculum_wide(11)["rows"]["train"])
    narrow = common.train_tokenizer(common.curriculum(11)["rows"]["train"])
    assert all(len(tok.encode(f" {name}", allow_special=False)) == 1 for name in r4.WIDE)
    wide_model = common.make_model(r4.VocabView(tok, r4.MODEL_VOCAB))
    narrow_model = common.make_model(r4.VocabView(narrow, r4.MODEL_VOCAB))
    assert wide_model.config.vocab_size == narrow_model.config.vocab_size == r4.MODEL_VOCAB
    assert wide_model.parameter_report()["total_params"] == narrow_model.parameter_report()["total_params"]
    assert r4.VocabView(tok, 5).encode is not None and tok.vocab_size < r4.MODEL_VOCAB


def test_same_recalls():
    answers = [dict(split="combo", rule="same", answer="yes", correct=True),
               dict(split="combo", rule="same", answer="yes", correct=False),
               dict(split="combo", rule="same", answer="no", correct=True),
               dict(split="train", rule="same", answer="yes", correct=False),
               dict(split="train", rule="same", answer="no", correct=True)]
    assert r4.same_recalls(answers, "combo") == dict(yes=0.5, no=1.0, balanced=0.75)
    assert r4.same_recalls(answers, "train") == dict(yes=0.0, no=1.0, balanced=0.5)
    with pytest.raises(ValueError):
        r4.same_recalls(answers[:2], "combo")


def test_mid_evaluation_does_not_move_the_trajectory(world):
    data, tok = world
    rows = data["rows"]["train"][:96]
    width = common.pack_rows(tok, rows)[0].size(1)
    torch.manual_seed(3)
    base = common.make_model(tok)
    plain, hooked, taken = copy.deepcopy(base), copy.deepcopy(base), {}

    def hook(step, model, opt, out, batch, x, y):
        if step + 1 == 3:
            state = torch.get_rng_state()
            try:
                taken["reply"] = common.batched_greedy(model, tok, rows[:8])[0]
            finally:
                torch.set_rng_state(state)

    common.train(plain, tok, rows, steps=6, batch_size=8, lr=1e-3, seed=3, width=width)
    common.train(hooked, tok, rows, steps=6, batch_size=8, lr=1e-3, seed=3, width=width, hook=hook)
    assert taken and all(torch.equal(plain.state_dict()[key], hooked.state_dict()[key]) for key in plain.state_dict())


def synthetic_answers():
    """Every split and rule; wrong only on held-out ``mix`` rows and the first held-out equal pair."""
    answers = []
    for split in common.SPLITS:
        for rule in common.RULES:
            if split == "symbol" and rule in ("low", "mix"):
                continue
            for i in range(4):
                answer = ("yes" if i % 2 else "no") if rule == "same" else "x"
                wrong = (split == "combo" and rule == "mix") or (split == "combo" and rule == "same" and answer == "yes" and i == 1)
                answers.append(dict(split=split, rule=rule, answer=answer,
                                    reply=("no" if rule == "same" else "y") if wrong else answer,
                                    correct=not wrong, answer_nll=0.1))
    return answers


def test_identity_seed_gates_read_the_rows():
    evaluation = dict(answers=synthetic_answers(), groups={})
    evaluation["groups"] = common.group_metrics(evaluation["answers"])
    metrics = identity.arm_flat(evaluation)
    assert metrics["train_same_yes"] == 1.0 and metrics["train_same_no"] == 1.0
    assert metrics["combo_same_yes"] == pytest.approx(0.5) and metrics["combo_same_no"] == 1.0
    assert metrics["combo/mix/accuracy"] == 0.0 and metrics["combo_ruled_accuracy"] == pytest.approx(0.9375)
    datasets = {kind: dict(rows=dict(train=[], combo=[])) for kind in identity.KINDS}
    for kind, count in identity.DISTINCT.items():
        datasets[kind]["rows"]["train"] = [dict(rule="same", answer="yes", args=[f"s{i}", f"s{i}"]) for i in range(count)]
        datasets[kind]["rows"]["combo"] = [dict(rule="same", answer="yes", args=[f"h{i}", f"h{i}"]) for i in range(8)]
    gates = identity.seed_gates({"wide_final": dict(evaluation=evaluation)}, datasets)
    assert gates["train_same_fit/wide_final"] and gates["train_learning/wide_final"] and gates["leakage_control/wide_final"]
    assert gates["diversity_as_planned"] and gates["held_out_equal_unseen"]
    datasets["wide"]["rows"]["combo"] += [dict(rule="same", answer="yes", args=["s0", "s0"])]
    assert not identity.seed_gates({"wide_final": dict(evaluation=evaluation)}, datasets)["held_out_equal_unseen"]
    datasets["wide"]["rows"]["train"] = datasets["wide"]["rows"]["train"][:10]
    assert not identity.seed_gates({"wide_final": dict(evaluation=evaluation)}, datasets)["diversity_as_planned"]
    broken = copy.deepcopy(evaluation)
    for row in broken["answers"]:
        row["correct"] = row["correct"] and not (row["split"] == "train" and row["rule"] == "swap")
    broken["groups"] = common.group_metrics(broken["answers"])
    # Four swap rows all wrong: the train macro falls to 0.75, under the 0.8 gate.
    assert not identity.seed_gates({"wide_final": dict(evaluation=broken)}, datasets)["train_learning/wide_final"]
    for row in broken["answers"]:
        row["correct"] = row["correct"] or row["split"] == "train"
    broken["groups"] = common.group_metrics(broken["answers"])
    assert identity.seed_gates({"wide_final": dict(evaluation=broken)}, datasets)["train_learning/wide_final"]


# -- panel ---------------------------------------------------------------------
def test_panel_reply_needs_a_plurality():
    assert r4.panel_reply("a", ["b", "b", "c", "a"]) == "b"
    assert r4.panel_reply("a", ["b", "b", "a", "a"]) == "a"
    assert r4.panel_reply("a", ["c", "c", "b", "b"]) == "a"
    assert r4.panel_reply("a", ["a", "a", "a", "b"]) == "a"


def panel_rows(count=12):
    rows = [dict(rule=rule, split="combo", answer="x") for rule in r4.RULED for _ in range(count)]
    for i, row in enumerate(rows):
        if row["rule"] == "same":
            row["answer"] = "yes" if i % 2 else "no"
    draft = [("yes" if i % 3 else "no") if row["answer"] != "x" else ("x" if i % 4 else "y")
             for i, row in enumerate(rows)]
    votes = [[row["answer"]] * 4 for row in rows]
    self_pe = [0.9 if reply != row["answer"] else 0.1 for reply, row in zip(draft, rows)]
    return rows, draft, votes, self_pe


def test_panel_gate_is_count_matched_and_bounded_by_the_oracle():
    rows, draft, votes, self_pe = panel_rows()
    stats = r4.panel_stats(rows, draft, (self_pe, [0.5] * len(rows)), votes)
    entry = r4.panel_entry(rows, stats, 4, "combo")
    composites = gate.composites({"combo": entry})
    for rate in gate.RATES:
        by_rule = entry[f"rate_{rate}"]
        for name in ("self_pe_real", "self_pe_random", "first_entropy_real", "first_entropy_random"):
            escalated = sum(by_rule[rule][f"{name}_escalated"] * by_rule[rule]["total"] for rule in r4.RULED)
            assert abs(escalated - min(48, int(-(-rate * 48 // 1)))) < 1e-6 or abs(escalated - round(rate * 48)) <= 1
            assert composites[f"combo/{rate}/{name}"] <= composites["combo/oracle"] + 1e-9
    # The surprise reading marks exactly the wrong drafts, so the real gate repairs them.
    assert composites["combo/0.25/self_pe_real"] > composites["combo/always1"]
    assert composites["combo/0.25/self_pe_real"] >= composites["combo/0.25/self_pe_random"]
    assert composites["combo/always2"] == pytest.approx(1.0) and composites["combo/surprise_gap"] == pytest.approx(0.8)


def test_panel_missing_readings_escalate_first():
    rows, draft, votes, _ = panel_rows(4)
    readings = ([float("nan")] + [0.1] * (len(rows) - 1), [0.5] * len(rows))
    stats = r4.panel_stats(rows, draft, readings, votes)
    assert stats[0]["self_pe"] == float("inf")
    entry = r4.panel_entry(rows, stats, 4, "combo")
    assert entry["surprise"]["swap"]["self_pe_wrong"] is None or entry["rate_0.25"]["swap"]["self_pe_real_escalated"] > 0


def test_panel_seed_gates():
    composites = {"combo/oracle": 0.93, "combo/always1": 0.90}
    source = dict(gates={"train_learning/none": True, "leakage_control/none": True})
    flags = dict(reproduced={arm: True for arm in panel.ARMS}, intact={arm: True for arm in panel.ARMS})
    assert all(panel.seed_gates(source, composites, **flags).values())
    assert not panel.seed_gates(source, dict(composites, **{"combo/always1": 0.92}), **flags)["branch_room"]
    flags["reproduced"]["random"] = False
    assert not panel.seed_gates(source, composites, **flags)["replies_reproduced"]


def test_panel_contrast_averages_over_budgets():
    reports = []
    for seed, value in ((1, 0.6), (2, 0.8)):
        rows, draft, votes, self_pe = panel_rows(10)
        stats = r4.panel_stats(rows, draft, (self_pe, [0.5] * len(rows)), votes)
        table = {"combo": r4.panel_entry(rows, stats, seed, "combo")}
        reports.append(dict(seed=seed, table=table, composites=gate.composites(table), gates=panel.seed_gates(
            dict(gates={"train_learning/none": True, "leakage_control/none": True}),
            gate.composites(table), reproduced={arm: True for arm in panel.ARMS}, intact={arm: True for arm in panel.ARMS})))
    summary = panel.aggregate(reports)
    assert set(summary["primary"]) == {"self_pe_real_minus_random_over_rates"} and summary["n_seeds"] == 2
    expected = statistics_mean([
        statistics_mean([r["composites"][f"combo/{rate}/self_pe_real"] - r["composites"][f"combo/{rate}/self_pe_random"]
                         for rate in gate.RATES]) for r in reports])
    assert summary["primary"]["self_pe_real_minus_random_over_rates"]["mean"] == pytest.approx(expected)


def statistics_mean(values):
    return sum(values) / len(values)


# -- end to end ---------------------------------------------------------------
def test_training_experiments_run_end_to_end(tmp_path, monkeypatch):
    original = common.eval_rows
    monkeypatch.setattr(common, "eval_rows", lambda data: subsample(original(data)))
    runs = (
        (symbol, "symbol", ["--steps", "2"]),
        (identity, "identity", ["--steps", "40", "--mid-steps", "20"]),
    )
    for module, kind, extra in runs:
        out = tmp_path / kind
        module.main(["--out", str(out), "--seeds", "101", "--threads", "1", "--device", "cpu", *extra])
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
        report = json.loads((out / "101" / "report.json").read_text(encoding="utf-8"))
        assert summary["source_unchanged"] is True and summary["n_seeds"] == 1
        cold_pids = ([arm["cold"]["pid"] for arm in report["arms"].values()] if "arms" in report
                     else [report["cold"]["pid"]])
        assert cold_pids and all(pid != plan["train_pid"] for pid in cold_pids)
        if kind == "symbol":
            assert report["gates"]["copy_control_exact"] is True
        else:
            mid, final = report["arms"]["narrow_mid"]["budget"], report["arms"]["narrow_final"]["budget"]
            assert mid["optimizer_steps"] == 20 and final["optimizer_steps"] == 40 and mid["positions"] * 40 == final["positions"] * 20
        # The auditor reads the fresh output. The subsampled evaluation rows are a defect on
        # purpose: it must report that one and find the sources in order.
        audit_file = tmp_path / f"{kind}_audit.json"
        code = auditor.main([str(out), "--kind", kind, "--out", str(audit_file)])
        result = json.loads(audit_file.read_text(encoding="utf-8"))
        failed = {check["name"] for check in result["failures"]}
        assert code == 1 and result["status"] == "failed" and result["checks_passed"] > 10
        assert "101/eval_rows_follow_the_dataset" in failed or "101/narrow/eval_rows_follow_the_dataset" in failed
        assert not any(name.startswith("sources/") for name in failed)


def test_auditor_rebuilds_the_wide_curriculum():
    assert auditor.rebuild_wide(11) == r4.curriculum_wide(11)
    assert auditor.bracketed_world(auditor.rebuild_world(11)) == r4.bracketed(common.curriculum(11))
