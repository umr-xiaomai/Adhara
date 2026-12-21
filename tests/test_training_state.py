"""Streaming, deterministic restarts and real two-process CPU collectives."""
from dataclasses import replace

import pytest
import torch

from adhara_core import AdharaSRG, ByteBPETokenizer, SRGConfig
from adhara_core.streaming import TokenShards
from adhara_core.trainer import ExpansionTrainConfig, train_with_expansion


def small():
    torch.manual_seed(24)
    return AdharaSRG(SRGConfig.from_preset(
        "tiny", d_model=32, d_routing=16, unit_rank=4, residual_ff_dim=16,
        page_size=8, init_pages=2, n_steps=2, top_k_units=3, writable_slots=2,
        top_k_seq_ops=1, n_attn_ops=1, n_delta_ops=1, top_k_writable=1))


def shards(tmp_path):
    paths = [tmp_path / f"{n}.bin" for n in range(2)]
    torch.arange(20, dtype=torch.int32).numpy().tofile(paths[0])
    torch.arange(20, 129, dtype=torch.int32).numpy().tofile(paths[1])
    return paths


def test_rank_shards_wrap_and_cursor(tmp_path):
    paths = shards(tmp_path)
    a, b = TokenShards(paths), TokenShards(paths)
    for i in range(6):
        x, y = a.batch(2, 8, "cpu", 0, 2)
        u, v = b.batch(2, 8, "cpu", 1, 2)
        gold = torch.arange(i*32, i*32 + 33) % 129
        assert torch.equal(torch.cat((x, u)).flatten(), gold[:-1])
        assert torch.equal(torch.cat((y, v)).flatten(), gold[1:].masked_fill(gold[1:] == 1, -100))
        assert a.state_dict() == b.state_dict()
        a = TokenShards(paths)
        a.load_state_dict(b.state_dict())
    paths[0].write_bytes(bytes(80))
    with pytest.raises(ValueError):
        TokenShards(paths).load_state_dict(a.state_dict())


def test_billion_token_sparse_file(tmp_path):
    import struct
    path = tmp_path / "billion.bin"
    with path.open("wb") as out:
        out.truncate(4_000_000_000)
        out.seek(4 * ((1 << 20) - 1))
        out.write(struct.pack("<iii", 17, 62, 29))
        out.seek(3_999_999_996)
        out.write(struct.pack("<i", 33))
    stream = TokenShards([path])
    stream._advance((1 << 20) - 1)
    x, y = stream.batch(1, 2, "cpu")
    assert x.tolist() == [[17, 62]] and y.tolist() == [[62, 29]]
    stream._advance(999_999_999 - stream.offset)
    x, y = stream.batch(1, 1, "cpu")
    assert int(x) == 33 and int(y) == 0 and stream.epoch == 1
    assert stream._view is None or stream._view[1].nbytes <= 4 << 20


def test_parquet_shards(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    from scripts.pack_parquet import pack_files
    tok = ByteBPETokenizer(regex_version="v2")
    paths = []
    for i in range(2):
        paths.append(tmp_path / f"{i}.parquet")
        pq.write_table(pa.table({"text": ["abc", None, "", "xyz"]}), paths[-1])
    out = tmp_path / "out"
    assert sum(pack_files(paths, tok, out, shard_tokens=3, batch_rows=1)) == 20
    stream = TokenShards(sorted(out.glob("*.bin")))
    x, _ = stream.batch(1, 20, "cpu")
    assert x.flatten().tolist() == [1, *tok.encode("abc"), 2, 1, *tok.encode("xyz"), 2] * 2


def test_uint16_token_shards_high_ids_and_resume(tmp_path):
    import numpy as np
    paths = [tmp_path / f"shard_{n}.u16.bin" for n in range(2)]
    a_vals = np.array([1, 264, 32767, 32768, 50000, 65535, 2], dtype="<u2")
    b_vals = np.array([1, 40000, 60000, 2, 1, 999, 2], dtype="<u2")
    a_vals.tofile(paths[0])
    b_vals.tofile(paths[1])
    r0, r1 = TokenShards(paths), TokenShards(paths)
    assert r0.dtype == "uint16"
    assert r0.sizes == [7, 7]
    for step in range(4):
        x1, y1 = r0.batch(1, 4, "cpu", 0, 2)
        u1, v1 = r1.batch(1, 4, "cpu", 1, 2)
        assert r0.state_dict() == r1.state_dict()
        if step == 0:
            assert x1.flatten().tolist() == [1, 264, 32767, 32768]
            assert y1.flatten().tolist() == [264, 32767, 32768, 50000]
            assert u1.flatten().tolist() == [50000, 65535, 2, 1]
            assert v1.flatten().tolist() == [65535, 2, -100, 40000]
        r0_reloaded = TokenShards(paths)
        r0_reloaded.load_state_dict(r0.state_dict())
        r0 = r0_reloaded
        r1_reloaded = TokenShards(paths)
        r1_reloaded.load_state_dict(r1.state_dict())
        r1 = r1_reloaded


def check_resume(paths, folder):
    config = ExpansionTrainConfig(steps=5, batch_size=2, seq_len=8, device="cpu", dtype="fp32",
                                  grad_accum=2, expansion_steps=(2,), expansion_split_count=2,
                                  freeze_oldest_after_pages=3, randomized_steps=True, warmup_steps=2)
    a = small()
    full = train_with_expansion(a, TokenShards(paths), config)
    path = str(folder / "state.pt")
    part = train_with_expansion(small(), TokenShards(paths),
                                replace(config, checkpoint_path=path, checkpoint_every=1, stop_after=3))
    b = small()
    resumed = train_with_expansion(b, TokenShards(paths), replace(config, resume_from=path))
    assert full.loss_history[:3] == part.loss_history
    assert (full.steps_run, part.steps_run, resumed.steps_run) == (5, 3, 2)
    assert resumed.loss_history == full.loss_history
    assert b.unit_pool.num_pages == 3 and b.unit_pool.pages[0].is_int8_frozen
    for name, tensor in a.state_dict().items():
        assert torch.equal(tensor, b.state_dict()[name]), name
    return b


def test_resume_equivalent_after_expansion(tmp_path):
    check_resume(shards(tmp_path), tmp_path)


def distributed_run(rank, root, paths):
    import torch.distributed as dist
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=(root / "rendezvous").as_uri())
    try:
        model = check_resume(paths, root)
        for t in model.state_dict().values():
            if t.numel():
                other = t.clone()
                dist.broadcast(other, 0)
                assert torch.equal(other, t)
    finally:
        dist.destroy_process_group()


def test_gloo_restart(tmp_path):
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo unavailable")
    torch.multiprocessing.spawn(distributed_run, (tmp_path, shards(tmp_path)), nprocs=2, join=True)
