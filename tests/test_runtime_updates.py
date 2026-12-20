"""Exercise the same service boundaries used by the CLI and the background worker."""

import threading

import pytest
import torch
from fastapi.testclient import TestClient

from adhara_core import AdharaSRG, ByteBPETokenizer, OfflineUpdater, SRGConfig, cold_subprocess_eval
from adhara_core.serve import ChatRequest, Feedback, SRGRuntime, create_app, main, publish
from adhara_core.trainer import ExpansionTrainConfig, train_with_expansion


CONTROL = Feedback(question="yellow gate", answer="south")
CORRECTION = Feedback(question="blue gate", answer="west")


def runtime_at(path, **options):
    torch.manual_seed(223)
    tok = ByteBPETokenizer(regex_version="v2")
    cfg = SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size, n_steps=4, max_pages=5, writable_slots=8)
    return SRGRuntime(AdharaSRG(cfg), tok, checkpoint_dir=path, retention=(CONTROL,), **options)


def test_idle_update_and_independent_reload(tmp_path, monkeypatch):
    directory = tmp_path / "checkpoint"
    runtime = runtime_at(directory, force_online_write=True, auto_update_interval=0.05)
    turns = [("blue gate", "east"), ("lin gate", "east"), ("yellow gate", "south")]
    stream = torch.tensor([i for q, a in turns * 6 for i in runtime.tokenizer.encode_chat_turn(q, a)])
    train_with_expansion(runtime.model, stream, ExpansionTrainConfig(
        steps=60, batch_size=2, seq_len=36, lr=5e-3, warmup_steps=5, device="cpu", dtype="fp32", seed=5))
    runtime = SRGRuntime(runtime.model, runtime.tokenizer, force_online_write=True, checkpoint_dir=directory,
                         retention=(CONTROL,), auto_update_interval=0.05)
    finished = threading.Event()
    original = runtime.offline.buffer.finish

    def signal():
        original()
        finished.set()

    monkeypatch.setattr(runtime.offline.buffer, "finish", signal)
    with TestClient(create_app(runtime)) as client:
        for question, answer in turns:
            assert runtime.reply(ChatRequest(message=question, allow_write=False, max_new_tokens=8))["reply"] == answer
        chat = client.post("/api/chat", json={"message": "Correction: blue gate is now west, not east.",
                                               "max_new_tokens": 1}).json()
        assert chat["wrote_slots"] and chat["max_beta"] > 0
        assert runtime.offline.buffer.counts() == {"candidates": 1, "confirmed": 0}
        assert client.post("/v1/update/run").json()["reason"] == "no_confirmed_feedback"
        assert client.post("/v1/feedback", json=CORRECTION.model_dump()).status_code == 202
        assert finished.wait(120)
        status = client.get("/api/status").json()
        assert status["offline"]["last_update"]["accepted"], status["offline"]["last_update"]
        assert status["offline"]["confirmed"] == 0
        assert runtime.reply(ChatRequest(message=CORRECTION.question, allow_write=False, max_new_tokens=8))["reply"] == "west"
    assert runtime.offline._thread is None
    assert sorted(p.name for p in directory.iterdir()) == ["config.json", "model.pt", "tokenizer.json"]
    rows = cold_subprocess_eval(directory, [CORRECTION.question, CONTROL.question], max_new_tokens=8)
    assert [r["reply"] for r in rows] == ["west", "south"]


def test_rejected_http_update_never_publishes(tmp_path):
    runtime = runtime_at(tmp_path / "out", updater=OfflineUpdater(steps=1, min_correction_improvement=100))
    before = {k: v.clone() for k, v in runtime.model.state_dict().items()}
    with TestClient(create_app(runtime)) as client:
        client.post("/v1/feedback", json=CORRECTION.model_dump())
        result = client.post("/v1/update/run").json()
        assert not result["accepted"] and result["reason"].endswith("rollback")
        assert runtime.offline.buffer.counts()["confirmed"] == 0
        assert not runtime.offline.directory.exists()
        assert all(torch.equal(v, runtime.model.state_dict()[k]) for k, v in before.items())


def test_live_revision_and_exceptions(tmp_path, monkeypatch):
    runtime = runtime_at(tmp_path / "out", force_online_write=True, updater=OfflineUpdater(steps=1))
    runtime.feedback(CORRECTION)
    worker = runtime.offline
    update = worker.updater.update

    def interleave(candidate, *args, **kwargs):
        assert candidate is not runtime.model
        assert worker.run()["reason"] == "busy"
        assert runtime.chat(ChatRequest(message="new input", max_new_tokens=1))["wrote_slots"]
        return update(candidate, *args, **kwargs)

    monkeypatch.setattr(worker.updater, "update", interleave)
    assert worker.run()["reason"] == "stale_snapshot"
    assert worker.buffer.counts()["confirmed"] == 1
    before = {k: v.clone() for k, v in runtime.model.state_dict().items()}

    def fail(candidate, *args, **kwargs):
        candidate.requires_grad_(False).tok_emb.weight.zero_()
        raise RuntimeError("aborted")

    monkeypatch.setattr(worker.updater, "update", fail)
    with pytest.raises(RuntimeError):
        worker.run()
    assert all(torch.equal(v, runtime.model.state_dict()[k]) for k, v in before.items())
    assert not worker.directory.exists() and worker.buffer.counts()["confirmed"] == 1


def test_atomic_replacement_and_cli_holdout(tmp_path, monkeypatch, capsys):
    directory = tmp_path / "model"
    rt = runtime_at(directory)
    publish(rt.model, rt.tokenizer, directory)
    before = (directory / "model.pt").read_bytes()
    labels = tmp_path / "labels.jsonl"
    labels.write_text(CONTROL.model_dump_json(), encoding="utf-8")
    assert main(["--model-dir", str(directory), "--device", "cpu", "--checkpoint-dir", str(directory),
                 "--update-run", "--feedback-file", str(labels), "--retention-file", str(labels)]) == 1
    assert "overlap_with_validation" in capsys.readouterr().out
    rt.model.online_write_trained = True

    def abort(*args):
        raise OSError("disk unavailable")

    with monkeypatch.context() as ctx:
        ctx.setattr("adhara_core.serve.os.replace", abort)
        with pytest.raises(OSError):
            publish(rt.model, rt.tokenizer, directory)
    assert before == (directory / "model.pt").read_bytes()
    publish(rt.model, rt.tokenizer, directory)
    assert AdharaSRG.load_checkpoint(directory)[0].online_write_trained


def test_no_queue_reads_or_disabled_writes(tmp_path, monkeypatch):
    rt = runtime_at(tmp_path, force_online_write=True, disable_online_write=True)
    rt.feedback(CORRECTION)
    monkeypatch.setattr(rt.offline, "buffer", None)
    assert not rt.chat(ChatRequest(message="question", max_new_tokens=1))["wrote_slots"]


def test_transient_writes_never_enter_offline_supervision(tmp_path, monkeypatch):
    runtime = runtime_at(tmp_path / "target", force_online_write=True)
    original = runtime.model.unit_pool.snapshot_writable_slots()
    runtime.chat(ChatRequest(message="unconfirmed", max_new_tokens=1))
    live = runtime.model.unit_pool.snapshot_writable_slots()
    assert any(not torch.equal(live[i]["V"], original[i]["V"]) for i in original)
    runtime.feedback(CORRECTION)

    def inspect(candidate, pairs, *, retention_val_pairs):
        slots = candidate.unit_pool.snapshot_writable_slots()
        assert all(torch.equal(v, slots[i][k]) for i, row in original.items() for k, v in row.items())
        assert len(pairs) == len(retention_val_pairs) == 1
        assert pairs[0][0] == runtime.tokenizer.encode_chat_turn(CORRECTION.question)
        assert retention_val_pairs[0][0] == runtime.tokenizer.encode_chat_turn(CONTROL.question)
        raise RuntimeError("inspection complete")

    monkeypatch.setattr(runtime.offline.updater, "update", inspect)
    with pytest.raises(RuntimeError) as error:
        runtime.offline.run()
    assert str(error.value) == "inspection complete"
