"""Protocol and data-isolation checks for the public experiments."""

from __future__ import annotations

import json
from argparse import Namespace

import pytest
import torch

from adhara_core.baselines import BaselineDenseTransformer, BaselineLayeredMoE
from adhara_core.config import BOS_ID
from scripts import bench_three_arm as comparison
from scripts import bench_transfer as transfer


@pytest.mark.parametrize(("mode", "edit_count"), [("single-edit", 1), ("multi-edit", 5)])
def test_transfer_blind_protocol(monkeypatch, tmp_path, mode, edit_count):
    # Observe the exact token streams crossing both training boundaries.
    from types import SimpleNamespace

    families = transfer.make_families(42, mode)
    train_pairs = [pair for f in families for pair in f.premises()]
    edited = [f.edit() for f in families if f.new_gate is not None]
    probes = {f.probes()[kind] for f in families for kind in ("inference", "paraphrase")}
    assert not probes.intersection(q for q, _ in train_pairs + edited)
    assert len(set(edited)) == edit_count
    assert all(f.person not in q for q, _ in edited for f in families)
    tok = transfer.ByteBPETokenizer.train_from_texts(
        [s for pair in train_pairs for s in pair], vocab_size=384, min_frequency=1,
    )
    calls = []

    def train(model, stream, config):
        assert stream.tolist() == [t for q, a in train_pairs for t in tok.encode_chat_turn(q, a)]
        return SimpleNamespace(final_params=model.parameter_report())

    def edit(self, model, correction_pairs):
        from adhara_core.updater import UpdateReport

        q, a = edited[len(calls)]
        assert correction_pairs == [(tok.encode_chat_turn(q), tok.encode(a) + [transfer.EOS_ID])]
        calls.append(q)
        return UpdateReport(False, "test", 0, 0, 0, 0, 0, [], [], [], 0, 2, 0)

    cold = []

    def read_copy(path, prompts, **kwargs):
        assert sorted(p.name for p in path.iterdir()) == ["config.json", "model.pt", "tokenizer.json"]
        model, _ = transfer.AdharaSRG.load_checkpoint(path)
        for page in model.unit_pool.pages:
            for weight in (page.k_in, page.U, page.G, page.V, page.E):
                assert not weight[page.writable_mask].count_nonzero()
        cold.append(path.name)
        return [{"prompt": q, "reply": ""} for q in prompts]

    monkeypatch.setattr(transfer, "train_with_expansion", train)
    monkeypatch.setattr(transfer.OfflineUpdater, "update", edit)
    monkeypatch.setattr(transfer, "cold_subprocess_eval", read_copy)
    report = transfer.run(Namespace(mode=mode, steps=1, edit_steps=1, threads=1, device="cpu",
                                    out_dir=tmp_path, seed=42))
    assert len(calls) == edit_count and cold == ["before", "after"]
    assert report["metrics"]["edited_inference_after"]["total"] == edit_count
    assert report["metrics"]["control_retention"]["rate"] is None
    assert not report["accepted"]


def test_four_arm_text_file_and_activity(tmp_path, capsys):
    path = tmp_path / "sample.txt"
    path.write_text("The train crosses the hill.\n" * 9 + "Distinct held out row.", encoding="utf-8")
    comparison.main(["--text-file", str(path), "--include-sse-growth", "--steps", "3",
                     "--batch-size", "1", "--seq-len", "8", "--device", "cpu"])
    report = json.loads(capsys.readouterr().out)
    rows = report["results"]
    assert report["source"] == "text_90_10"
    assert len(rows) == 4 and len({row["val_tokens"] for row in rows}) == 1
    assert [e["pages"] for e in rows[-1]["growth"]] == [3, 4]
    for row in rows:
        assert row["flops_per_step"] > 0 and row["ms_per_step"] > 0
        assert 0 < row["measured_active_params"]["peak_active_params"] <= row["total_params"]
        assert row["val_ppl"] > 0


def test_parquet_inputs_do_not_overlap(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    train = tmp_path / "train.parquet"
    val = tmp_path / "val.parquet"
    pq.write_table(pa.table({"text": ["train only", ""]}), train)
    pq.write_table(pa.table({"text": ["validation only"]}), val)
    args = Namespace(train_parquet=[train], val_parquet=[val], text_file=None)
    _, a, b = comparison._sources(args)
    assert list(a()) == ["train only"] and list(b()) == ["validation only"]
    args.val_parquet = [train]
    with pytest.raises(ValueError):
        comparison._sources(args)


def test_baseline_attention_respects_document_boundaries():
    torch.manual_seed(42)
    for cls in (BaselineDenseTransformer, BaselineLayeredMoE):
        model = cls(vocab_size=64, d_model=32, n_heads=2, n_layers=1).eval()
        x = torch.tensor([[BOS_ID, 23, 25, BOS_ID, 17, 26]])
        y = torch.tensor([[BOS_ID, 12, 43, BOS_ID, 17, 26]])
        with torch.no_grad():
            torch.testing.assert_close(model(x)["logits"][:, 3:], model(y)["logits"][:, 3:])
