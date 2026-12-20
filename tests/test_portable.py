"""Portability, offline memory training and deployment boundaries."""

import json
import random

import pytest
import torch

from neural.config import NeuralBrainConfig
from neural.corpus import parse_raw_text
from neural.model import AdharaNeuralBrain
from neural.monitor_app import _running_python, _step_metrics
from neural.recall import recall_pair
from neural.tokenizer import ByteBPETokenizer
from neural.train_memory import run
from scripts.build_long_context_corpus import _make_memory_episode
from scripts.export_model_release import export_release


@pytest.fixture
def source(tmp_path):
    torch.manual_seed(811)
    tok = ByteBPETokenizer()
    cfg = NeuralBrainConfig.from_preset("tiny", vocab_size=tok.vocab_size, n_layers=2, d_model=32,
                                         n_heads=4, n_kv_heads=2, memory_dim=8, memory_hidden=16,
                                         affect_dim=0, max_seq_len=128)
    model = AdharaNeuralBrain(cfg)
    path = tmp_path / "source"
    model.save_soul(path, tokenizer=tok, extra_meta={"private": "sensitive", "train_steps": 8})
    return path


def test_personal_export_restores_dynamic_weights_without_logs(source, tmp_path):
    model, tok, _ = AdharaNeuralBrain.load_soul(source)
    model.grow_micro_experts(rank=4, label="sensitive")
    model.blocks[0].memory.spawn_memory_bank()
    model.eval()
    ids = tok.encode_chat_turn("k", "v")
    model.memorize_online(ids)
    model.save_soul(source, tokenizer=tok, extra_meta={"live_turns": 1, "private": "sensitive"})
    for name in ("replay_buffer.json", "homeostasis.json", "sleep_anchors.jsonl"):
        (source / name).write_text("sensitive")
    private = export_release(soul_dir=source, out_dir=tmp_path / "private", reset_live_memory=False)
    assert {f.name for f in private.iterdir()} == {"soul.pt", "tokenizer.json", "config.json"}
    restored, _, meta = AdharaNeuralBrain.load_soul(private)
    assert meta == {"personal": True}
    assert restored.blocks[-1].ffn.micro_experts[0].label == ""
    assert restored.blocks[0].memory.num_memory_banks == 2
    x = torch.tensor([ids])
    torch.testing.assert_close(restored.eval()(x, use_live_memory=True)["logits"],
                               model(x, use_live_memory=True)["logits"], rtol=0, atol=0)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    for path in (private, source):
        with pytest.raises(ValueError):
            export_release(soul_dir=path, out_dir=tmp_path / "public")
    with pytest.raises(ValueError):
        export_release(soul_dir=source, out_dir=private, reset_live_memory=False)


def test_public_export_resets_banks_and_filters_metadata(source, tmp_path):
    model, tok, meta = AdharaNeuralBrain.load_soul(source)
    model.blocks[0].memory.spawn_memory_bank()
    model.memorize_online(tok.encode_chat_turn("k", "v"))
    model.save_soul(source, tokenizer=tok, extra_meta=meta)
    (source / "sleep_anchors.jsonl").write_text("sensitive")
    path = export_release(soul_dir=source, out_dir=tmp_path / "public")
    restored, _, safe = AdharaNeuralBrain.load_soul(path)
    assert safe["train_steps"] == 8 and "private" not in safe
    assert not (path / "sleep_anchors.jsonl").exists()
    for block in restored.blocks:
        m = block.memory
        assert not m.grown_banks and not m.live_updates.item()
        torch.testing.assert_close(m.live_W1, m.W1_init)


def test_finetune_memory_only(source, tmp_path):
    path = tmp_path / "tuned"
    run(source, path, device="cpu", steps=2, lr=1e-3, seed=48, transfer_every=2)
    tuned, _, meta = AdharaNeuralBrain.load_soul(path)
    before, _, _ = AdharaNeuralBrain.load_soul(source)
    assert meta["recall_pairs"] == meta["transfer_pairs"] == 1
    changed = {key for key, val in before.named_parameters() if not torch.equal(val, tuned.state_dict()[key])}
    assert changed and all(".memory." in key and "_proj." in key for key in changed)
    assert not tuned.memory_stats()["total_updates"]


def test_external_recall_and_corpus(tmp_path, monkeypatch):
    data = {"answers": ["A", "B"], "histories": [[["k=A", ""]], [["k=B", ""]]], "question": "k?"}
    for i, record in enumerate((data, dict(data, answers="AB"), dict(data, histories=[["xy"], ["yx"]]))):
        path = tmp_path / str(i)
        path.write_text(json.dumps(record))
        monkeypatch.setenv("ADHARA_RECALL_DATA", str(path))
        if i:
            with pytest.raises(ValueError):
                recall_pair(i)
        else:
            x, y = recall_pair(i)
            assert x.answer == y.foil == "A" and x.foil == y.answer == "B"
        assert recall_pair(i, split="eval")[0].question != "k?"
    row, = parse_raw_text("Q: a：b\nA： c:d")
    assert row.turns == [("a：b", "c:d")]


def test_random_overwrite_has_no_precomposed_answer():
    episode = _make_memory_episode(["noise"], random.Random(9), haystack_chars=500, n_facts=3, with_overwrite=True)
    turn, answer = episode["messages"][:2]
    *context, question = turn["content"].splitlines()
    values = [s.partition("=")[2] for s in context if s.startswith(question[:-1] + "=")]
    assert len(values) == 2 and answer["content"] == values[-1] != values[0]


def test_monitor_checks_complete_arguments_and_token_speed(tmp_path):
    process = tmp_path / "222"
    process.mkdir()
    cmdline = process / "cmdline"
    cmdline.write_bytes(b"python3\0-m\0neural.trainer\0")
    assert _running_python({"neural.trainer"}, tmp_path)
    cmdline.write_bytes(b"python3\0-m\0neuralXtrainer\0")
    assert not _running_python({"neural.trainer"}, tmp_path)
    data = _step_metrics("step 1/20 | loss=1 | val=1 | mem_surp=0.1 | lr=1e-3 | 2,110 tok/s | eta=5.0m | mem=45MB")
    assert data["tok_s"] == 2110 and data["vram_mb"] == 45 and data["eta_m"] == 5


def test_bfloat16_reload_does_not_round_expert_centroids(source):
    model, tok, _ = AdharaNeuralBrain.load_soul(source, dtype=torch.bfloat16)
    model.grow_micro_experts(rank=8, centroid=torch.randn(model.config.d_model))
    original = model.blocks[-1].ffn.micro_experts[0].centroid
    assert original.dtype == torch.float32 and not torch.equal(original, original.bfloat16().float())
    model.save_soul(source, tokenizer=tok)
    restored, _, _ = AdharaNeuralBrain.load_soul(source, dtype=torch.bfloat16)
    torch.testing.assert_close(restored.blocks[-1].ffn.micro_experts[0].centroid, original, rtol=0, atol=0)
