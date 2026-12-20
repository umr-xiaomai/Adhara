from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from neural.config import BASE_VOCAB_SIZE, NeuralBrainConfig
from neural.device_utils import make_grad_scaler
from neural.model import AdharaNeuralBrain
from neural.recall import answer_scores, encode_recall, recall_loss, recall_pair
from neural.tokenizer import ByteBPETokenizer
from neural.trainer import _backward_recall_pair, _recall_pair_index, main, train_from_scratch


@pytest.fixture
def tiny_training(tmp_path):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        corpus = tmp_path / "mini.jsonl"
        rows = [{"q": f"Where is item {i}?", "a": "It is on the shelf."} for i in range(20)]
        corpus.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        config = NeuralBrainConfig.from_preset(
            "tiny", vocab_size=BASE_VOCAB_SIZE, d_model=32, n_heads=4, n_layers=1,
            memory_dim=16, memory_hidden=32, memory_chunk_size=4, dropout=0.2,
        )
        torch.manual_seed(23)
        model = AdharaNeuralBrain(config)
        tokenizer = ByteBPETokenizer()
        stage1 = tmp_path / "stage1"
        model.save_soul(stage1, tokenizer=tokenizer, extra_meta={"train_steps": 1, "tokens_seen": 16})
        yield stage1, dict(
            corpus_paths=[corpus], device="cpu", batch_size=1, grad_accum=2, seq_len=8,
            warmup_steps=0, lr=1e-3, num_workers=1, val_split=0.0, verbose=False,
        )
    finally:
        torch.set_num_threads(old_threads)


def _check_metrics(path: Path, report: dict, *, pairs: int, tokens: int) -> None:
    checkpoint = torch.load(path / "soul.pt", weights_only=True)
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    status = json.loads((path / "train_status.json").read_text(encoding="utf-8"))
    assert meta == checkpoint["meta"]
    for metrics in (report, meta, status):
        assert metrics["recall_pairs_seen"] == pairs
        assert metrics["last_recall_loss"] == report["last_recall_loss"]
    assert meta["tokens_seen"] == status["tokens_seen"] == tokens


def _check_offline_priors(model: AdharaNeuralBrain) -> None:
    for block in model.blocks:
        memory = block.memory
        assert memory.live_updates.item() == 0
        assert torch.equal(memory.live_W1, memory.W1_init)
        assert torch.equal(memory.live_W2, memory.W2_init)


def _expected_pair_loss(path: Path, index: int) -> float:
    model, tokenizer, _ = AdharaNeuralBrain.load_soul(path)
    with torch.no_grad():
        losses = []
        for case in recall_pair(index, split="train", seed=42):
            writes, x, y = encode_recall(case, tokenizer, "cpu")
            a, b = answer_scores(model(x, recall_writes=())["logits"], y)
            losses.append(recall_loss(model(x, recall_writes=writes)["logits"], y, prior_margin=a-b).item())
    return sum(losses) / 2


def test_recall_training_and_resume_preserve_lm_rng(tiny_training, tmp_path):
    enabled_dir, options = tiny_training
    disabled_dir = tmp_path / "disabled"
    start, tokenizer, meta = AdharaNeuralBrain.load_soul(enabled_dir)
    start.save_soul(disabled_dir, tokenizer=tokenizer, extra_meta=meta)

    disabled = train_from_scratch(**options, soul_dir=disabled_dir, steps=1)
    disabled_rng = torch.get_rng_state()
    _check_metrics(disabled_dir, disabled, pairs=0, tokens=32)
    assert disabled["last_recall_loss"] is None

    expected = _expected_pair_loss(enabled_dir, 0)
    enabled = train_from_scratch(
        **options, soul_dir=enabled_dir, steps=1, recall_every=2,
        recall_weight=0.4, grad_checkpoint=True,
    )
    assert torch.equal(torch.get_rng_state(), disabled_rng)
    assert enabled["total_steps"] == 2
    assert enabled["last_loss"] == pytest.approx(disabled["last_loss"], abs=1e-6)
    assert enabled["last_recall_loss"] == pytest.approx(expected, abs=1e-6)
    _check_metrics(enabled_dir, enabled, pairs=1, tokens=32)
    trained, _, _ = AdharaNeuralBrain.load_soul(enabled_dir)
    lm_only, _, _ = AdharaNeuralBrain.load_soul(disabled_dir)
    assert not torch.equal(trained.tok_emb.weight, lm_only.tok_emb.weight)
    _check_offline_priors(trained)

    off_step = train_from_scratch(**options, soul_dir=enabled_dir, steps=1, recall_every=2)
    assert off_step["total_steps"] == 3
    assert off_step["last_recall_loss"] == enabled["last_recall_loss"]
    _check_metrics(enabled_dir, off_step, pairs=1, tokens=48)

    expected = _expected_pair_loss(enabled_dir, 1)
    resumed = train_from_scratch(**options, soul_dir=enabled_dir, steps=1, recall_every=2)
    assert resumed["total_steps"] == 4
    assert resumed["last_recall_loss"] == pytest.approx(expected, abs=1e-6)
    _check_metrics(enabled_dir, resumed, pairs=2, tokens=64)


@pytest.mark.parametrize("world_size", [1, 2, 3, 6])
def test_recall_indices_cover_kinds_on_each_rank(world_size):
    indices = [
        [_recall_pair_index(step, 2, rank, world_size) for step in (2, 4, 6)]
        for rank in range(world_size)
    ]
    assert len({index for rank_indices in indices for index in rank_indices}) == world_size * 3
    for rank_indices in indices:
        assert len({recall_pair(index)[0].kind for index in rank_indices}) == 3


def _ddp_recall_worker(rank: int, world_size: int, port: int, result_dir: str) -> None:
    os.environ.update(
        RANK=str(rank), WORLD_SIZE=str(world_size), LOCAL_RANK=str(rank),
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
    )
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(31)
        config = NeuralBrainConfig.from_preset(
            "tiny", vocab_size=BASE_VOCAB_SIZE, d_model=32, n_heads=4, n_layers=1,
            memory_dim=16, memory_hidden=32, memory_chunk_size=4,
        )
        model = AdharaNeuralBrain(config)
        ddp = DistributedDataParallel(model, find_unused_parameters=True)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        tokenizer = ByteBPETokenizer()
        optimizer.zero_grad(set_to_none=True)
        with ddp.no_sync():
            _backward_recall_pair(
                model, tokenizer, pair_index=rank, seed=42, device=torch.device("cpu"),
                amp_dtype=None, scaler=make_grad_scaler(torch.device("cpu"), enabled=False), weight=0.4,
            )
        for micro_idx in range(2):
            ids = torch.tensor([[1, 30 + micro_idx, 31 + micro_idx, 2]])
            out = ddp(ids, targets=ids, use_live_memory=False)
            (out["loss"] / 2).backward()
        grads = torch.cat([parameter.grad.flatten() for parameter in model.parameters() if parameter.grad is not None])
        torch.save(grads, Path(result_dir) / f"rank-{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_ddp_recall_gradients_join_final_lm_reduction(tmp_path):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    mp.spawn(_ddp_recall_worker, args=(2, port, str(tmp_path)), nprocs=2, join=True)
    rank_zero = torch.load(tmp_path / "rank-0.pt", weights_only=True)
    rank_one = torch.load(tmp_path / "rank-1.pt", weights_only=True)
    assert torch.allclose(rank_zero, rank_one, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("flag, value", [("every", "-1"), ("weight", "-0.1"), ("weight", "nan"), ("weight", "inf")])
def test_invalid_recall_options(flag, value, tmp_path, capsys):
    destination = tmp_path / "unused"
    with pytest.raises(ValueError) as caught:
        train_from_scratch(corpus_paths=[], soul_dir=destination, **{f"recall_{flag}": float(value)})
    assert f"recall_{flag}" in str(caught.value)
    with pytest.raises(SystemExit) as exc:
        main(["--corpus", "unused", "--soul-dir", str(destination), f"--recall-{flag}", value])
    assert exc.value.code == 2
    assert f"recall_{flag}" in capsys.readouterr().err
    assert not destination.exists()


@pytest.mark.parametrize("save_best", [False, True])
def test_best_restore_uses_current_run_and_preserves_live_memory(tiny_training, save_best):
    soul_dir, options = tiny_training
    start, tokenizer, meta = AdharaNeuralBrain.load_soul(soul_dir)
    best_dir = soul_dir / "best_checkpoint"
    start.save_soul(best_dir, tokenizer=tokenizer, extra_meta={"train_steps": 0})
    if not save_best:
        start.memorize_online(tokenizer.encode_chat_turn("Remember this.", "OK."), steps=1)
        start.grow_memory_banks()
        start.save_soul(soul_dir, tokenizer=tokenizer, extra_meta=meta)

    options.update(val_split=0.1, log_every=1)
    report = train_from_scratch(
        **options, soul_dir=soul_dir, steps=21, patience=1, min_val_delta=100,
        save_best=save_best, recall_every=2, save_every=1,
    )
    assert report["early_stopped"] is True
    assert report["total_steps"] == 3
    assert report["best_val_step"] == 2
    _check_metrics(soul_dir, report, pairs=1, tokens=48)
    final, _, _ = AdharaNeuralBrain.load_soul(soul_dir)
    best, _, best_meta = AdharaNeuralBrain.load_soul(best_dir)

    assert not torch.equal(final.tok_emb.weight, start.tok_emb.weight)
    if save_best:
        assert best_meta["train_steps"] == 2
        assert best_meta["recall_pairs_seen"] == 1
        assert best_meta["last_recall_loss"] == report["last_recall_loss"]
        assert torch.equal(final.tok_emb.weight, best.tok_emb.weight)
        _check_offline_priors(best)
        _check_offline_priors(final)
    else:
        assert best_meta["train_steps"] == 0
        assert not torch.equal(final.tok_emb.weight, best.tok_emb.weight)
        for old, new in zip(start.blocks, final.blocks):
            for name, buffer in old.memory.named_buffers():
                assert torch.equal(buffer, getattr(new.memory, name))
            assert torch.equal(old.memory.grown_banks[0]["W2"], new.memory.grown_banks[0]["W2"])
