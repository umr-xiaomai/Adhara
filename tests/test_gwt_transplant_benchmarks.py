"""Wiring checks for the three Eden transplant benchmarks: hypothesis, gate and forge."""

import argparse
import json

import pytest
import torch

from scripts import audit_gwt_abstract as auditor
from scripts import bench_gwt_confidence_gate as gate
from scripts import bench_gwt_forge as forge
from scripts import bench_gwt_hypothesis as hypothesis
from scripts import gwt_abstract_common as common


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


def gate_rows_and_stats(count=10):
    rows = [dict(rule=rule, split="combo", args=[common.SYMBOLS[0], common.SYMBOLS[1]], answer="x")
            for rule in gate.RULED for _ in range(count)]
    for i, row in enumerate(rows):
        if row["rule"] == "same":
            row["answer"] = "yes" if i % 2 else "no"
    stats = [dict(reply1="wrong", reply2=row["answer"], correct1=False, correct2=True, oracle=True,
                  self_pe=float(i % 4), first_entropy=float(i % 3))
             for i, row in enumerate(rows)]
    return rows, stats


# -- confidence gate -----------------------------------------------------------
def test_gate_decisions_escalate_a_matched_count():
    stats = [dict(self_pe=float(i), first_entropy=float(9 - i), correct1=i != 0, correct2=True)
             for i in range(10)]
    stats[3]["self_pe"] = float("nan")          # an empty draft escalates first
    decisions = gate.decisions_for(stats, 0.5, 4, "combo")
    assert decisions["always1"] == set() and decisions["always2"] == set(range(10))
    assert decisions["oracle"] == {0}
    assert decisions["self_pe_real"] == {3, 9, 8, 7, 6}
    assert decisions["first_entropy_real"] == {0, 1, 2, 3, 4}
    for stat in gate.STATS:
        assert len(decisions[f"{stat}_random"]) == len(decisions[f"{stat}_real"])
        assert decisions[f"{stat}_random"] == gate.decisions_for(stats, 0.5, 4, "combo")[f"{stat}_random"]
        assert decisions[f"{stat}_random"] != gate.decisions_for(stats, 0.5, 5, "combo")[f"{stat}_random"]


def test_gate_score_escalated_rows_with_the_deep_reply():
    rows, stats = gate_rows_and_stats()
    by_rule = gate.score_split(rows, stats, 0.5, 4, "combo")
    for rule in gate.RULED:
        entry = by_rule[rule]
        assert entry["always1"] == 0.0 and entry["always2"] == 1.0 and entry["oracle"] == 1.0
        assert entry["disagreement"] == 1.0
        assert entry["oracle"] == 1.0
        # A gated row scores the deep reply, a kept row the wrong draft.
        assert entry["self_pe_real"] == pytest.approx(entry["self_pe_real_escalated"])
    mean = lambda policy: sum(by_rule[rule][policy] for rule in gate.RULED) / len(gate.RULED)
    assert mean("self_pe_real") == pytest.approx(0.5)      # exactly half the split is escalated
    assert mean("self_pe_random") == pytest.approx(0.5)
    assert mean("first_entropy_real") == pytest.approx(0.5)


def test_gate_probe_tables_and_gates(world):
    data, tok = world
    torch.manual_seed(0)
    model = common.make_model(tok).eval()
    rows = subsample(common.eval_rows(data), per_cell=3)
    before = common.model_signature(model)
    stats, table = gate.depth_probe(model, tok, rows, seed=1, depths=(1, 2))
    assert common.model_signature(model) == before
    assert set(table) == set(common.SPLITS) and len(stats) == len(rows)
    flat = gate.composites(table)
    for key in ("combo/always1", "combo/always2", "combo/oracle", "combo/surprise_gap",
                "combo/0.5/self_pe_real", "combo/0.5/self_pe_random", "train/always1"):
        assert key in flat
    assert not any(key.startswith("symbol/") for key in flat)   # no `low` or `mix` there
    checks = gate.seed_gates(table)
    assert set(checks) == {"train_learning", "leakage_control", "depth_room"}
    assert checks["leakage_control"] is True and checks["train_learning"] is False
    # The oracle bounds every gate; escalation really changes the replies scored.
    for rate in gate.RATES:
        for policy in ("self_pe_real", "self_pe_random", "first_entropy_real", "first_entropy_random"):
            assert flat[f"combo/{rate}/{policy}"] <= flat["combo/oracle"] + 1e-9
    assert flat["combo/0.5/disagreement"] >= 0.0 and flat["combo/always1"] == 0.0


# -- unit forging --------------------------------------------------------------
def test_forge_tracker_puts_surprise_on_routed_units_only(world):
    data, tok = world
    torch.manual_seed(0)
    model = common.make_model(tok, **forge.POOL)
    rows = data["rows"]["train"][:8]
    x, y, _, _ = common.pack_rows(tok, rows)
    out = model(x, targets=y, update_stats=False, record_trace=True, return_hidden=True)
    tracker = forge.SurpriseTracker(model)
    assert tracker.ema is None
    tracker.observe(out, y)
    assert tracker.ema > 0
    routed = set(out["trace"]["unit_tensor"].reshape(-1).tolist())
    assert set(torch.nonzero(tracker.acc).flatten().tolist()) <= set(routed)
    assert set(torch.nonzero(tracker.hits).flatten().tolist()) <= set(routed)
    assert float(tracker.hits.sum()) == pytest.approx(int((y != -100).sum()))
    assert float(tracker.acc.sum()) >= 0 and tracker.sig.shape == (model.unit_pool.total_slots, 16)
    tracker.observe(out, y)
    assert float(tracker.hits.sum()) == pytest.approx(1.98 * int((y != -100).sum()))


def test_forge_rankings_follow_two_different_criteria(world):
    data, tok = world
    torch.manual_seed(0)
    model = common.make_model(tok, **forge.POOL)
    parents = forge.eligible_parents(model)
    assert len(parents) == forge.POOL["page_size"] - 2      # writable rows are excluded
    tracker = forge.SurpriseTracker(model)
    tracker.acc[parents[0]] = 5.0
    ranked = forge.rankings(model, tracker, parents)
    assert ranked["surprise"][0] == parents[0]
    assert sorted(ranked["variance"]) == sorted(ranked["surprise"]) == sorted(parents)


def test_forge_growth_is_count_matched_and_rebuilds_the_optimizer(world):
    data, tok = world
    args = argparse.Namespace(n_split=2, lr=1e-3, weight_decay=0.01)
    outcomes = {}
    for arm in forge.ARMS:
        torch.manual_seed(5)
        model = common.make_model(tok, page_size=4, init_pages=1, max_pages=4, top_k_units=2, unit_rank=2)
        tracker = forge.SurpriseTracker(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        tracker.acc[:4] = torch.tensor([0.0, 3.0, 0.0, 1.0])
        event, rebuilt = forge.grow(arm, model, opt, tracker, args, seed=1, step=1)
        outcomes[arm] = (event, rebuilt, model)
    assert outcomes["none"][0]["active_after"] == 4 and outcomes["none"][0]["parents"] == []
    assert {outcomes[arm][0]["active_after"] for arm in forge.GROWING} == {6}
    assert outcomes["surprise"][0]["parents"] == [1, 0]      # ranked by the injected surprise
    assert outcomes["surprise"][0]["active_after"] == outcomes["surprise"][0]["active_before"] + 2
    for arm in forge.GROWING:
        rebuilt, model = outcomes[arm][1], outcomes[arm][2]
        assert rebuilt is not None
        covered = {id(p) for group in rebuilt.param_groups for p in group["params"]}
        assert covered == {id(p) for p in model.parameters()}
    assert outcomes["variance"][0]["num_pages"] == 2


def test_forge_seed_gates_detect_unmatched_or_identical_growth(world):
    data, tok = world
    rows = common.eval_rows(data)
    torch.manual_seed(0)
    model = common.make_model(tok, **forge.POOL).eval()
    evaluation = common.evaluate(model, tok, rows, with_candidates=False)
    args = argparse.Namespace(n_split=2, growth_steps=[500])
    arms = {arm: dict(evaluation=evaluation, active_units=8, growth=[],
                      surprise=dict(top_mass_share=0.5, top_hit_share=0.5, corr_mass_hits=0.0))
            for arm in forge.ARMS}
    for arm in forge.GROWING:
        arms[arm]["active_units"] = 10
    for arm in ("variance", "surprise", "surprise_axis"):
        arms[arm]["growth"] = [dict(top_surprise=[1, 2], top_variance=[1, 2])]
    arms["surprise"]["growth"] = [dict(top_surprise=[1, 2], top_variance=[1, 2])]
    checks = forge.seed_gates(arms, args)
    assert checks["growth_matched"] is True and checks["criteria_differ"] is False
    assert checks["leakage_control/none"] is True and checks["train_learning/none"] is False
    arms["random"]["active_units"] = 12
    arms["surprise"]["growth"][0]["top_surprise"] = [3, 4]
    checks = forge.seed_gates(arms, args)
    assert checks["growth_matched"] is False and checks["criteria_differ"] is True
    assert forge.aggregate([dict(seed=1, arms=arms, gates=checks)])["n_seeds"] == 1


# -- hypothesis ----------------------------------------------------------------
def groups(values):
    """Synthetic evaluation groups: one accuracy and answer NLL per split and rule."""
    out = {}
    for (split, rule), (accuracy, nll) in values.items():
        out[f"{split}/{rule}"] = dict(total=10, accuracy=accuracy, answer_nll=nll)
    return out


def test_hypothesis_composites_average_the_unsaturated_rules():
    values = {("combo", rule): (0.5, 0.4) for rule in hypothesis.RULED}
    values.update({("combo", "mix"): (0.05, 2.0)})
    flat = hypothesis.composites(groups(values))
    assert flat["combo_ruled_accuracy"] == pytest.approx(0.5)
    assert flat["combo_open_accuracy"] == pytest.approx(0.5) and flat["combo_open_answer_nll"] == pytest.approx(0.4)
    assert "combo_ruled_hyp_selection" not in flat and "symbol_ruled_accuracy" not in flat


def test_hypothesis_paired_differences_are_per_seed():
    def report(seed, accuracy):
        arms = {}
        for arm, delta in (("plain", 0.0), ("mean", 0.1), ("shuffled", 0.2), ("hypothesis", 0.3)):
            values = {("combo", rule): (accuracy + delta, 0.4) for rule in hypothesis.RULED}
            values.update({("combo", "mix"): (0.05, 2.0)})
            arms[arm] = dict(evaluation=dict(groups=groups(values)), budget={}, loss=[], aux_loss=[],
                             cold={}, clash_rate=0.0, seconds=0.0)
        return dict(seed=seed, arms=arms, gates={})

    summary = hypothesis.aggregate([report(1, 0.5), report(2, 0.6)])
    ladder = summary["hypothesis_minus_plain"]["combo_open_accuracy"]
    assert ladder["per_seed"] == pytest.approx([0.3, 0.3]) and ladder["mean"] == pytest.approx(0.3)
    assert ladder["t"] is None and ladder["positive"] == 2
    assert summary["shuffled_minus_mean"]["combo_open_accuracy"]["mean"] == pytest.approx(0.1)
    assert summary["hypothesis_minus_shuffled"]["combo_ruled_accuracy"]["mean"] == pytest.approx(0.1)
    assert summary["mean_metrics"]["hypothesis"]["combo_open_accuracy"] == pytest.approx(0.85)
    assert summary["mean_metrics"]["plain"]["combo_open_accuracy"] == pytest.approx(0.55)


# -- end to end ----------------------------------------------------------------
def test_three_benchmarks_run_end_to_end(tmp_path, monkeypatch):
    original = common.eval_rows
    monkeypatch.setattr(common, "eval_rows", lambda data: subsample(original(data)))
    runs = (
        (hypothesis, "hypothesis", ["--steps", "3"]),
        (gate, "gate", ["--steps", "3", "--depths", "1", "2"]),
        (forge, "forge", ["--steps", "4", "--growth-steps", "2", "--n-split", "2"]),
    )
    for module, kind, extra in runs:
        out = tmp_path / module.__name__.split(".")[-1]
        module.main(["--out", str(out), "--seeds", "101", "--threads", "1", "--device", "cpu", *extra])
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
        report = json.loads((out / "101" / "report.json").read_text(encoding="utf-8"))
        assert summary["source_unchanged"] is True and summary["n_seeds"] == 1
        cold_pids = [arm["cold"]["pid"] for arm in report["arms"].values()] if "arms" in report else [report["cold"]["pid"]]
        assert cold_pids and all(pid != plan["train_pid"] for pid in cold_pids)
        assert (out / "101" / "dataset.json").exists()
        # The auditor reads the fresh output of every kind. The subsampled evaluation rows are
        # a defect on purpose: it must report that one, and find the sources in order.
        audit_file = tmp_path / f"{out.name}_audit.json"
        code = auditor.main([str(out), "--kind", kind, "--out", str(audit_file)])
        result = json.loads(audit_file.read_text(encoding="utf-8"))
        failed = {check["name"] for check in result["failures"]}
        assert code == 1 and result["status"] == "failed" and result["checks_passed"] > 0
        assert "101/eval_rows_follow_the_dataset" in failed
        assert not any(name.startswith("sources/") for name in failed)
