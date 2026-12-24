"""Pure-stdlib artifact fixtures: no optimizer, torch import, or real model file."""

import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts.audit_gwt_replay import (
    ARMS, COLD_TOLERANCE, SCOPE, TASKS, TokenLengths, audit_run, chunks, feasible_initial_errors,
    main, rank_weights, rebuild_curriculum, rebuild_schedule, rebuild_summary,
    rebuild_tokenizer, replay_draw, sha256, valid_rank_spectrum,
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def evaluation(rows, nll=0.1):
    answers = [dict(row, reply=row["answer"], correct=True, answer_nll=nll) for row in rows]
    return dict(answers=answers, groups={task: dict(hits=sum(r["task"] == task for r in rows),
        total=sum(r["task"] == task for r in rows), accuracy=1, answer_nll=nll)
        for task in TASKS if any(r["task"] == task for r in rows)},
        online_write=False, session_state=False, state_unchanged=True)


def fixture(base):
    """Fabricated records, expressly not evidence of actual model training."""
    source, run = base / "source", base / "run"
    source.mkdir()
    for name in ("adhara_core/example.py", "scripts/bench_gwt_replay.py"):
        path = source / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("# synthetic audit fixture\n", encoding="utf-8")
    options = dict(seeds=[41], foundation_steps=32, cycles=2, wake_steps=2, sleep_steps=2,
                   batch_size=2, capacity=4, threads=2, device="cpu", lr=0.003)
    write(run / "plan.json", dict(options=options, environment=dict(device="cpu", threads=2, pid=100),
          protocol="paired offline supervised A-to-B rehearsal, fixed schedules, no test-based selection",
          optimizer_boundary="all arms reset AdamW at the same post-foundation boundary"))
    write(run / "source_manifest.json", {name: sha256(source / name)
          for name in ("adhara_core/example.py", "scripts/bench_gwt_replay.py")})
    data = rebuild_curriculum(41)
    tokens = rebuild_tokenizer(data["old"] + data["new"] + data["anchor"])
    lengths = TokenLengths(tokens)
    width = max(lengths.needed(row) for task in TASKS for row in data[task])
    batches, seen, schedule = rebuild_schedule(41, options, data)
    prefix = run / "41"
    write(prefix / "dataset.json", data)
    write(prefix / "eval_rows.json", data["test"])
    write(prefix / "schedule.json", schedule)
    before = evaluation(data["test"])
    foundation = data["old"] + data["anchor"]
    fit = evaluation(foundation)
    cold = dict(pid=200, max_abs_nll=0, replies_equal=True, tolerance=COLD_TOLERANCE)
    write(prefix / "foundation_cold.json", dict(pid=200, evaluation=before))
    config = dict(vocab_size=264 + len(tokens["merges"]), fixture_only=True)

    def checkpoint(name):
        directory = prefix / name
        write(directory / "config.json", config)
        write(directory / "tokenizer.json", tokens)
        (directory / "model.pt").write_bytes(b"synthetic fixture, NOT a torch checkpoint")
        return {p.name: sha256(p) for p in directory.iterdir()}

    checkpoint("foundation")
    report = dict(seed=41, config=config, width=width, foundation_steps=options["foundation_steps"],
        foundation_loss=[0.2] * options["foundation_steps"], foundation_seen_indices=seen,
        foundation_learning_demonstrated=True, foundation_fit=fit, before=before,
        foundation_cold=cold, foundation_budget=dict(positions=len(batches) * 2 * width,
        supervised_tokens=sum(lengths.supervised([foundation[i] for i in batch]) for batch in batches)), arms={})
    ids = schedule["memory_ids"]
    for arm in ARMS:
        ema = {i: 0.1 for i in ids}
        draw_rng, shuffle_rng = random.Random(541), random.Random(441)
        cycles, counts, budget = [], Counter(), Counter(probe_positions=3 * len(ids) * max(lengths.needed(data["old"][i]) for i in ids))
        for cycle, planned in enumerate(schedule["cycles"]):
            errors = [float(i + 1) / 10 + cycle / 10 for i in ids]
            for i, error in zip(ids, errors):
                ema[i] = .8 * ema[i] + .2 * error
            weights = dict.fromkeys(ids, 1 / len(ids)) if arm in ("no_replay", "uniform") else rank_weights(ema, ids)
            if arm == "shuffled":
                values = list(weights.values())
                shuffle_rng.shuffle(values)
                weights = dict(zip(ids, values))
            selected = [replay_draw(weights, 2, draw_rng) for _ in planned["sleep_new"]]
            cycles.append(dict(cycle=cycle + 1, training_probe_nll=errors, priority=list(weights.items()),
                selected_old_ids=[] if arm == "no_replay" else selected,
                effective_sample_size=1 / sum(p * p for p in weights.values())))
            for batch in planned["wake"]:
                rows = [data["new"][i] for i in batch]
                budget.update(positions=2 * width, supervised_tokens=lengths.supervised(rows), new_examples=2)
            for old, new in zip(selected, planned["sleep_new"]):
                rows = [data["new"][i] for i in new] if arm == "no_replay" else [data["old"][i] for i in old]
                budget.update(positions=2 * width, supervised_tokens=lengths.supervised(rows))
                budget["new_examples" if arm == "no_replay" else "old_examples"] += 2
                if arm != "no_replay":
                    counts.update(old)
        evaluated = evaluation(data["test"], .15)
        arm_cold = dict(cold, pid=201 + ARMS.index(arm))
        value = dict(evaluation=evaluated, cold=arm_cold, budget=dict(budget), losses=[.2] * 8,
            cycles=cycles, training_probe_seconds=.1, sample_counts={str(i): n for i, n in counts.items()},
            checkpoint_sha256=checkpoint(arm))
        report["arms"][arm] = value
        write(prefix / f"{arm}_cold.json", dict(pid=arm_cold["pid"], evaluation=evaluated))
        write(prefix / f"{arm}_report.json", value)
    write(prefix / "report.json", report)
    write(run / "summary.json", rebuild_summary([report]))
    return run, source


class GwtAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="gwt-audit-test-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.run, self.source = fixture(self.base)

    def audit(self):
        return audit_run(self.run, source_root=self.source)

    def mutate(self, relative, change):
        path = self.run / relative
        value = json.loads(path.read_text(encoding="utf-8"))
        change(value)
        write(path, value)

    def test_intact_artifacts_pass_without_changing_inputs(self):
        before = {str(p): sha256(p) for p in self.run.rglob("*") if p.is_file()}
        result = self.audit()
        self.assertEqual(result["checks_failed"], 0, [c for c in result["checks"] if not c["passed"]])
        self.assertEqual(result["scope"], SCOPE)
        self.assertEqual(result["status"], "passed_with_limitations")
        self.assertTrue(result["no_training_or_generation_performed"])
        self.assertTrue(result["limitations"])
        self.assertEqual(before, {str(p): sha256(p) for p in self.run.rglob("*") if p.is_file()})

    def test_dataset_tamper_fails(self):
        self.mutate("41/dataset.json", lambda value: value["old"][0].update(answer="wrong"))
        self.assertGreater(self.audit()["checks_failed"], 0)

    def test_foundation_coverage_tamper_fails(self):
        self.mutate("41/report.json", lambda value: value["foundation_seen_indices"].clear())
        self.assertGreater(self.audit()["checks_failed"], 0)

    def test_memory_must_match_experienced_old_sampling(self):
        self.mutate("41/schedule.json", lambda value: value["memory_ids"].__setitem__(0, 31))
        self.assertGreater(self.audit()["checks_failed"], 0)

    def test_selection_and_counts_are_replayed_not_merely_summed(self):
        def change(value):
            row = value["arms"]["priority"]["cycles"][0]["selected_old_ids"][0]
            row.reverse()
        self.mutate("41/report.json", change)
        result = self.audit()
        self.assertTrue(any(not c["passed"] and "deterministic_selection" in c["name"] for c in result["checks"]))

    def test_priority_spectrum_checks_midrank_law(self):
        self.assertTrue(valid_rank_spectrum([.25] * 4))
        self.assertTrue(valid_rank_spectrum([.13, .21, .29, .37]))
        self.assertFalse(valid_rank_spectrum([.10, .20, .30, .40]))
        def change(value):
            pairs = value["arms"]["shuffled"]["cycles"][0]["priority"]
            pairs[0][1] += .001
            pairs[1][1] -= .001
        self.mutate("41/report.json", change)
        self.assertTrue(any(not c["passed"] and "rank_weight_spectrum" in c["name"] for c in self.audit()["checks"]))

    def test_supervised_budget_and_update_count_are_checked(self):
        self.mutate("41/report.json", lambda value: value["arms"]["uniform"]["budget"].update(supervised_tokens=0))
        self.assertTrue(any(not c["passed"] and "fixed_shape_budget" in c["name"] for c in self.audit()["checks"]))

    def test_checkpoint_tamper_or_extra_file_fails(self):
        path = self.run / "41/priority/model.pt"
        path.write_bytes(path.read_bytes() + b"tamper")
        (self.run / "41/priority/extra.txt").write_text("extra", encoding="utf-8")
        result = self.audit()
        self.assertTrue(any(not c["passed"] and "reported_hashes" in c["name"] for c in result["checks"]))
        self.assertTrue(any(not c["passed"] and "exactly_three_files" in c["name"] for c in result["checks"]))

    def test_cold_pid_and_nll_are_cross_checked(self):
        self.mutate("41/priority_cold.json", lambda value: value.update(pid=100))
        self.mutate("41/priority_cold.json", lambda value: value["evaluation"]["answers"][0].update(answer_nll=.5))
        failed = [c["name"] for c in self.audit()["checks"] if not c["passed"]]
        self.assertTrue(any("independent_pid" in name for name in failed))
        self.assertTrue(any("nll_tolerance" in name for name in failed))

    def test_source_and_summary_tamper_fail(self):
        (self.source / "adhara_core/example.py").write_text("# changed", encoding="utf-8")
        self.mutate("summary.json", lambda value: value.update(n_seeds=2))
        failed = [c["name"] for c in self.audit()["checks"] if not c["passed"]]
        self.assertTrue(any(name.startswith("source.hash") for name in failed))
        self.assertIn("summary.rebuilt_from_seed_records", failed)

    def test_incomplete_run_fails_once_without_writing(self):
        self.mutate("plan.json", lambda value: value["options"].update(seeds=[41, 42]))
        before = set(self.run.rglob("*"))
        self.assertGreater(self.audit()["checks_failed"], 0)
        self.assertEqual(before, set(self.run.rglob("*")))

    def test_output_is_exclusive_and_cannot_be_inside_run(self):
        output = self.base / "existing.json"
        output.write_text("unchanged", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            main([str(self.run), "--out", str(output)])
        self.assertEqual(output.read_text(encoding="utf-8"), "unchanged")
        with self.assertRaises(SystemExit):
            main([str(self.run), "--out", str(self.run / "forbidden.json")])
        self.assertFalse((self.run / "forbidden.json").exists())

    def test_difference_constraints_reject_contradictory_ema_orders(self):
        self.assertTrue(feasible_initial_errors(2, [(0, 1, -1)]))
        self.assertFalse(feasible_initial_errors(2, [(0, 1, -1), (1, 0, -1)]))

    def test_ascii_chunk_scanner(self):
        self.assertEqual(chunks("Room: nava!"), ["Room", ":", " nava", "!"])
        self.assertEqual(chunks(" a12_thing?"), [" a", "1", "2", "_thing", "?"])
        self.assertEqual(chunks("  a\tb"), ["  ", "a", "\t", "b"])
        self.assertEqual(chunks("x" * 33), ["x" * 32, "x"])
        for value in ("非ASCII", "a\nb", "<BOS>"):
            with self.assertRaises(ValueError):
                chunks(value)


if __name__ == "__main__":
    unittest.main()
