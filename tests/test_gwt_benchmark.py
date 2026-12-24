"""Isolation and budget primitives for the experimental rehearsal runner."""

import random

import pytest
import torch

from adhara_core import ByteBPETokenizer
from scripts.bench_gwt_replay import admit_seen_old, curriculum, draw, main, pack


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


def test_curriculum_split_and_determinism():
    data = curriculum(41)
    assert data == curriculum(41)
    training = data["old"] + data["new"] + data["anchor"]
    assert len(training) == 48 and len(data["test"]) == 24
    assert not {r["query"] for r in training}.intersection(r["query"] for r in data["test"])
    assert {r["task"] for r in data["test"]} == {"old", "new", "anchor"}


def test_pack_supervises_only_answer_and_fixed_padding():
    tok = ByteBPETokenizer()
    rows = curriculum(41)["old"][:2]
    x, y = pack(tok, rows, 32)
    assert x.shape == y.shape == (2, 32)
    for i, row in enumerate(rows):
        prompt = tok.encode_chat_turn(row["query"])
        assert (y[i, :len(prompt) - 1] == -100).all()
        target = y[i][y[i] != -100].tolist()
        assert target == tok.encode(row["answer"]) + [2]
    with pytest.raises(ValueError):
        pack(tok, rows, 1)
    assert not x.requires_grad and not y.requires_grad


def test_cycle_level_weight_draw_is_unique_and_repeatable():
    weights = {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.4}
    first = draw(weights, 4, random.Random(12))
    assert first == draw(weights, 4, random.Random(12))
    assert sorted(first) == list(weights)
    assert weights == {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.4}


def test_memory_cannot_admit_unexperienced_old_rows():
    seen = {0, 2, 4, 16, 19}
    assert set(admit_seen_old(seen, 16, 3, 41)) == {0, 2, 4}
    with pytest.raises(ValueError):
        admit_seen_old(seen, 16, 4, 41)


def test_output_must_be_exclusive_and_options_valid(tmp_path):
    with pytest.raises(FileExistsError):
        main(["--out", str(tmp_path)])
    for args in (["--batch-size", "17"], ["--batch-size", "16"],
                 ["--lr", "nan"], ["--seeds", "41", "41"]):
        with pytest.raises(SystemExit):
            main(["--out", str(tmp_path / "new"), *args])
    assert not (tmp_path / "new").exists()
