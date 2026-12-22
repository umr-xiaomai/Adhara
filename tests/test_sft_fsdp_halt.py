"""Tests for official SFT masking/CLI, WSD LR, halt_head training, SDPA/FSDP fixes, and Gloo FSDP."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from adhara_core import (
    AI_ID,
    BOS_ID,
    EOS_ID,
    MEM_ID,
    PAD_ID,
    SEP_ID,
    SYS_ID,
    USER_ID,
    AdharaSRG,
    ByteBPETokenizer,
    ExpansionTrainConfig,
    SFTTrainConfig,
    SRGConfig,
    TokenShards,
    mask_assistant_targets,
    train_sft,
    train_with_expansion,
)
from adhara_core import sequence_ops
from adhara_core.trainer import _scheduled_lr, _wsd_lr
from scripts import train_srg


def _make_tiny(seed: int = 19, n_steps: int = 4, vocab_size: int = 512, **overrides) -> AdharaSRG:
    torch.manual_seed(seed)
    cfg = SRGConfig.from_preset(
        "tiny",
        vocab_size=vocab_size,
        d_model=32,
        d_routing=16,
        d_kv_latent=16,
        unit_rank=4,
        residual_ff_dim=16,
        page_size=8,
        init_pages=2,
        max_pages=4,
        writable_slots=2,
        top_k_units=3,
        top_k_writable=1,
        n_steps=n_steps,
        max_steps=max(n_steps + 2, 8),
        checkpoint_steps_per_segment=2,
        n_attn_ops=1,
        n_delta_ops=1,
        attn_heads=2,
        delta_heads=2,
        delta_chunk_size=8,
        top_k_seq_ops=1,
        **overrides,
    )
    return AdharaSRG(cfg)


def _write_shards(folder: Path, tokens: list[int]) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    mid = max(1, len(tokens) // 2)
    p0 = folder / "part_0.bin"
    p1 = folder / "part_1.bin"
    torch.tensor(tokens[:mid], dtype=torch.int32).numpy().tofile(p0)
    torch.tensor(tokens[mid:], dtype=torch.int32).numpy().tofile(p1)
    return [p0, p1]


def test_mask_assistant_targets_single_multi_think_and_boundaries():
    # Single-turn: <BOS> <USER> 20 21 <AI> 30 31 <EOS>
    single = [BOS_ID, USER_ID, 20, 21, AI_ID, 30, 31, EOS_ID]
    # Thinking turn: <BOS> <USER> 20 <MEM> 40 41 <AI> 50 <EOS>
    think = [BOS_ID, USER_ID, 20, MEM_ID, 40, 41, AI_ID, 50, EOS_ID]
    # Multi-turn: <BOS> <USER> 10 <AI> 11 <SEP> <USER> 12 <AI> 13 <EOS>
    multi = [BOS_ID, USER_ID, 10, AI_ID, 11, SEP_ID, USER_ID, 12, AI_ID, 13, EOS_ID]
    # Window starting on AI_ID (supervises y[0]) + packed -100 BOS reset + mid-user
    edge = [AI_ID, 70, EOS_ID, -100, 80, USER_ID, 81, AI_ID, 82, PAD_ID]

    def pad_pair(seq: list[int], width: int) -> tuple[list[int], list[int]]:
        x_row = seq[:-1] + [PAD_ID] * (width - (len(seq) - 1))
        y_row = seq[1:] + [PAD_ID] * (width - (len(seq) - 1))
        return x_row, y_row

    width = max(len(single), len(think), len(multi), len(edge)) - 1
    xs, ys = zip(*(pad_pair(s, width) for s in (single, think, multi, edge)))
    x = torch.tensor(xs, dtype=torch.long)
    y = torch.tensor(ys, dtype=torch.long)

    masked_y, weights = mask_assistant_targets(x, y, supervise_thinking=True, think_weight=0.5)
    # Single-turn: <AI>, 30, 31, EOS are supervised at 1.0
    assert masked_y[0].tolist()[:7] == [-100, -100, -100, AI_ID, 30, 31, EOS_ID]
    assert weights[0].tolist()[:7] == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    # Thinking turn: <MEM>, 40, 41 get 0.5; <AI>, 50, EOS get 1.0
    assert masked_y[1].tolist()[:8] == [-100, -100, MEM_ID, 40, 41, AI_ID, 50, EOS_ID]
    assert weights[1].tolist()[:8] == [0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0]
    # Multi-turn: <AI>, 11, SEP supervised; USER, 12 masked; <AI>, 13, EOS supervised
    assert masked_y[2].tolist()[:10] == [-100, -100, AI_ID, 11, SEP_ID, -100, -100, AI_ID, 13, EOS_ID]
    assert weights[2].tolist()[:10] == [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    # Edge row: starts on AI_ID so y[0]=70 and y[1]=EOS supervised; -100/80/USER/81 masked; <AI>, 82 supervised; PAD masked
    assert masked_y[3].tolist()[:9] == [70, EOS_ID, -100, -100, -100, -100, AI_ID, 82, -100]
    assert weights[3].tolist()[:9] == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]

    # Disabling thinking supervision masks MEM_ID and thought tokens while keeping <AI>, reply, EOS
    masked_no_th, w_no_th = mask_assistant_targets(x[1:2], y[1:2], supervise_thinking=False, think_weight=0.5)
    assert masked_no_th[0].tolist()[:8] == [-100, -100, -100, -100, -100, AI_ID, 50, EOS_ID]
    assert w_no_th[0].tolist()[:8] == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]

    # Fallback on unmarked prose vs strict masking
    prose_x = torch.tensor([[BOS_ID, 20, 21, 22, 23]], dtype=torch.long)
    prose_y = torch.tensor([[20, 21, 22, 23, EOS_ID]], dtype=torch.long)
    my_strict, w_strict = mask_assistant_targets(prose_x, prose_y, fallback_unmarked_prose=False)
    assert int((w_strict > 0).sum().item()) == 0
    assert (my_strict == -100).all()
    my_fb, w_fb = mask_assistant_targets(prose_x, prose_y, fallback_unmarked_prose=True)
    assert torch.equal(my_fb, prose_y)
    assert torch.equal(w_fb, torch.ones_like(w_fb))

    # Window containing SYS_ID resets state
    sys_x = torch.tensor([[AI_ID, 30, SYS_ID, 31, AI_ID]], dtype=torch.long)
    sys_y = torch.tensor([[30, SYS_ID, 31, AI_ID, 32]], dtype=torch.long)
    my_sys, w_sys = mask_assistant_targets(sys_x, sys_y)
    assert my_sys[0].tolist() == [30, -100, -100, AI_ID, 32]
    assert w_sys[0].tolist() == [1.0, 0.0, 0.0, 1.0, 1.0]


def test_train_sft_and_cli_stage_sft(tmp_path):
    tok = ByteBPETokenizer(regex_version="v2")
    model = _make_tiny(seed=31, vocab_size=tok.vocab_size)
    base_dir = tmp_path / "base"
    model.save_checkpoint(base_dir, tok)

    corpus = tmp_path / "sft.jsonl"
    rows = [
        {"q": "What is 2+2?", "thought": "add two and two", "a": "4"},
        {"q": "Name the star.", "thought": "recall identity", "a": "Adhara"},
        {"q": "Say hi.", "a": "Hello!"},
    ] * 8
    corpus.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    # Build packed stream from tokenizer chat turns directly
    seq_ids: list[int] = []
    for r in rows:
        seq_ids.extend(tok.encode_chat_turn(r["q"], r["a"], thought_text=r.get("thought")))
    stream = torch.tensor(seq_ids, dtype=torch.long)

    sft_cfg = SFTTrainConfig(
        steps=16,
        batch_size=2,
        seq_len=48,
        lr=3e-3,
        min_lr=3e-4,
        warmup_steps=2,
        device="cpu",
        dtype="fp32",
        lr_schedule="wsd",
        decay_steps=4,
        think_loss_weight=0.5,
        halt_loss_weight=0.2,
        log_every=0,
    )
    report = train_sft(model, stream, sft_cfg)
    assert report.steps_run == 16
    assert 0.0 < report.supervised_token_ratio < 1.0
    assert report.final_params["total_params"] > 0
    assert report.final_halt_loss is not None and math.isfinite(report.final_halt_loss)
    assert report.final_loss < report.loss_history[0]

    # Pure prose without fallback raises ValueError
    prose = torch.tensor([BOS_ID, 20, 21, 22, 23, 24, 25, 26, 27, 28, EOS_ID] * 4, dtype=torch.long)
    with pytest.raises(ValueError):
        train_sft(
            _make_tiny(seed=32, vocab_size=tok.vocab_size),
            prose,
            SFTTrainConfig(steps=2, batch_size=2, seq_len=16, device="cpu", dtype="fp32", log_every=0),
        )

    # CLI --stage sft end-to-end
    out_dir = tmp_path / "sft_out"
    rc = train_srg.main([
        "--stage", "sft",
        "--model-dir", str(base_dir),
        "--corpus", str(corpus),
        "--out-dir", str(out_dir),
        "--steps", "4",
        "--batch-size", "2",
        "--seq-len", "32",
        "--lr", "0.001",
        "--warmup-steps", "1",
        "--lr-schedule", "wsd",
        "--decay-steps", "2",
        "--halt-loss-weight", "0.2",
        "--think-loss-weight", "0.5",
        "--device", "cpu",
        "--dtype", "fp32",
    ])
    assert rc == 0
    summary = json.loads((tmp_path / "sft_out.train_summary.json").read_text(encoding="utf-8"))
    assert summary["stage"] == "sft"
    assert summary["steps_run"] == 4
    assert 0.0 < summary["supervised_token_ratio"] < 1.0
    assert summary["final_halt_loss"] is not None
    loaded, loaded_tok = AdharaSRG.load_checkpoint(out_dir)
    assert loaded_tok.vocab_size == tok.vocab_size
    assert loaded.parameter_report()["total_params"] == model.parameter_report()["total_params"]


def test_wsd_lr_schedule():
    # Warmup (0..3), stable plateau (4..11), cosine decay (12..19)
    assert math.isclose(_wsd_lr(0, 20, 1.0, 0.1, 4, 8), 0.25)
    assert math.isclose(_wsd_lr(3, 20, 1.0, 0.1, 4, 8), 1.0)
    for s in range(4, 13):
        assert _wsd_lr(s, 20, 1.0, 0.1, 4, 8) == 1.0
    mid = _wsd_lr(16, 20, 1.0, 0.1, 4, 8)
    assert 0.1 < mid < 1.0
    assert _wsd_lr(20, 20, 1.0, 0.1, 4, 8) == 0.1
    assert math.isclose(_scheduled_lr(19, 20, 1.0, 0.1, 4, "wsd", 8), 0.1 + 0.45 * (1.0 + math.cos(math.pi * 7 / 8)))

    # decay_steps=0 holds indefinite plateau at max_lr after warmup
    for s in range(4, 50):
        assert _wsd_lr(s, 50, 2e-4, 2e-5, 4, 0) == 2e-4


def test_halt_head_training_and_early_exit():
    pattern = [BOS_ID, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21]
    x = torch.tensor([pattern[:-1], pattern[:-1]], dtype=torch.long)
    y = torch.tensor([pattern[1:], pattern[1:]], dtype=torch.long)

    # halt_loss_weight=0.0 matches baseline bit-for-bit
    m_base = _make_tiny(seed=41, n_steps=6, halt_threshold=0.7)
    m_zero = copy.deepcopy(m_base)
    m_base.train()
    m_zero.train()
    out_base = m_base(x, targets=y, update_stats=False)
    out_zero = m_zero(x, targets=y, update_stats=False, halt_loss_weight=0.0)
    assert out_zero["halt_loss"] is None
    assert torch.equal(out_base["logits"], out_zero["logits"])
    assert torch.equal(out_base["loss"], out_zero["loss"])

    # Both eager and gradient checkpointing produce finite halt_loss and nonzero halt_head grads
    for ckpt in (False, True):
        m = _make_tiny(seed=42, n_steps=6, halt_threshold=0.7)
        m.gradient_checkpointing = ckpt
        m.train()
        out = m(x, targets=y, update_stats=False, halt_loss_weight=0.5)
        assert out["halt_loss"] is not None and torch.isfinite(out["halt_loss"])
        out["loss"].backward()
        assert m.halt_head.weight.grad is not None and bool(m.halt_head.weight.grad.count_nonzero())
        assert m.halt_head.bias.grad is not None and bool(m.halt_head.bias.grad.count_nonzero())

    # Phase 1: train backbone on easy repeating sequence so intermediate step solves it
    m = _make_tiny(seed=43, n_steps=6, halt_threshold=0.7)
    m.train()
    opt1 = torch.optim.AdamW(m.parameters(), lr=1.5e-2)
    for _ in range(45):
        opt1.zero_grad(set_to_none=True)
        out = m(x, targets=y, update_stats=False, halt_loss_weight=0.0)
        out["loss"].backward()
        opt1.step()
    m.eval()
    assert m(x, adaptive_halt=True, use_cache=False, update_stats=False)["steps_executed"] == m.config.n_steps

    # Phase 2: enable halt_loss_weight=1.0 and train halt_head to exit early
    m.train()
    opt2 = torch.optim.AdamW(m.parameters(), lr=2e-2)
    halt_losses: list[float] = []
    for _ in range(35):
        opt2.zero_grad(set_to_none=True)
        out = m(x, targets=y, update_stats=False, halt_loss_weight=1.0)
        halt_losses.append(float(out["halt_loss"].detach().item()))
        out["loss"].backward()
        opt2.step()
    assert halt_losses[0] > 0.5
    assert halt_losses[-1] < halt_losses[0] * 0.25

    # Phase 3: adaptive_halt exits before n_steps
    m.eval()
    eval_out = m(x, adaptive_halt=True, use_cache=False, update_stats=False)
    assert eval_out["steps_executed"] < m.config.n_steps
    gen = m.generate(x[0, :4], max_new_tokens=2, use_cache=False, adaptive_halt=True)
    assert len(gen) <= 2


def test_sdpa_probe_and_cached_ckpt_keys(monkeypatch):
    # _safe_sdpa disables flash/mem_efficient and enables math on flash_attn runtime error
    calls = {"count": 0, "flash": None, "mem": None, "math": None}

    def fake_sdpa(q, k, v, attn_mask=None, is_causal=False):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("No matching libraries found for flash_attn_2_cuda.so")
        return q

    monkeypatch.setattr(F, "scaled_dot_product_attention", fake_sdpa)
    monkeypatch.setattr(torch.backends.cuda, "enable_flash_sdp", lambda flag: calls.__setitem__("flash", flag))
    monkeypatch.setattr(torch.backends.cuda, "enable_mem_efficient_sdp", lambda flag: calls.__setitem__("mem", flag))
    monkeypatch.setattr(torch.backends.cuda, "enable_math_sdp", lambda flag: calls.__setitem__("math", flag))

    fake_cuda = SimpleNamespace(is_cuda=True)
    res = sequence_ops._safe_sdpa(fake_cuda, fake_cuda, fake_cuda, is_causal=True)
    assert res is fake_cuda
    assert calls["count"] == 2
    assert (calls["flash"], calls["mem"], calls["math"]) == (False, False, True)

    # ensure_sdpa_backend is a no-op on CPU and respects cache
    sequence_ops.ensure_sdpa_backend(torch.device("cpu"), torch.float32)
    cache_key = (0, torch.bfloat16)
    existed = cache_key in sequence_ops._PROBED_SDPA_KEYS
    sequence_ops._PROBED_SDPA_KEYS.add(cache_key)
    try:
        sequence_ops.ensure_sdpa_backend(torch.device("cuda", 0), torch.bfloat16)
    finally:
        if not existed:
            sequence_ops._PROBED_SDPA_KEYS.discard(cache_key)

    # _flush_pending_ckpt_stats produces bit-identical buffers using cached keys, even if k_in is 1D flat
    m_a = _make_tiny(seed=55)
    m_a.gradient_checkpointing = True
    m_a.train()
    m_b = copy.deepcopy(m_a)
    m_c = copy.deepcopy(m_a)
    inp = torch.randint(8, 120, (2, 12))

    m_a(inp, targets=inp, update_stats=True)
    m_b(inp, targets=inp, update_stats=True)
    m_c(inp, targets=inp, update_stats=True)
    assert m_a._pending_ckpt_keys is not None
    assert m_c._pending_ckpt_keys is not None

    m_a._flush_pending_ckpt_stats()
    m_b._pending_ckpt_keys = None
    m_b._flush_pending_ckpt_stats()
    # Simulate FSDP post-backward 1D resharded FlatParameter
    for page in m_c.unit_pool.pages:
        page.k_in = torch.nn.Parameter(torch.zeros(4))
    m_c._flush_pending_ckpt_stats()

    for pa, pb, pc in zip(m_a.unit_pool.pages, m_b.unit_pool.pages, m_c.unit_pool.pages):
        for buf_name in ("usage_ema", "balance_bias", "variance_ema", "variance_axis"):
            assert torch.equal(getattr(pa, buf_name), getattr(pb, buf_name)), buf_name
            assert torch.equal(getattr(pa, buf_name), getattr(pc, buf_name)), buf_name


def _gloo_worker(rank: int, root_str: str, shard_strs: list[str], out_str: str) -> None:
    import torch.distributed as dist

    from adhara_core.training_state import wrap

    torch.set_num_threads(1)
    root = Path(root_str)
    shard_paths = [Path(p) for p in shard_strs]
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=(root / "rendezvous").as_uri())
    try:
        model = _make_tiny(seed=61, n_steps=4)
        with pytest.raises(ValueError):
            wrap(model, torch.device("cpu"), parallelism="fsdp_zero2")

        ckpt_path = str(root / "gloo_state.pt")
        cfg = ExpansionTrainConfig(
            steps=3,
            batch_size=2,
            seq_len=16,
            grad_accum=1,
            lr=1e-3,
            min_lr=1e-4,
            warmup_steps=1,
            lr_schedule="wsd",
            decay_steps=1,
            parallelism="ddp",
            gradient_checkpointing=True,
            halt_loss_weight=0.2,
            device="cpu",
            dtype="fp32",
            checkpoint_path=ckpt_path,
            checkpoint_every=3,
            log_every=0,
        )
        rep = train_with_expansion(model, TokenShards(shard_paths), cfg)
        assert rep.steps_run == 3 and math.isfinite(rep.final_loss)
        if rank == 0:
            assert Path(ckpt_path).is_file()

        for t in model.state_dict().values():
            if t.numel():
                ref = t.clone()
                dist.broadcast(ref, 0)
                assert torch.equal(ref, t)

        # Rank-asymmetric stream: rank 0 has chat turns, rank 1 has pure prose -> verifies collective lockstep
        sft_tokens = (
            [BOS_ID, USER_ID, 20, AI_ID, 30, EOS_ID] * 24
            if rank == 0
            else [BOS_ID, 20, 21, 22, 23, EOS_ID] * 24
        )
        sft_shards = _write_shards(root / f"sft_r{rank}", sft_tokens)
        sft_cfg = SFTTrainConfig(
            steps=2,
            batch_size=2,
            seq_len=16,
            lr=5e-4,
            warmup_steps=1,
            lr_schedule="wsd",
            decay_steps=1,
            parallelism="ddp",
            gradient_checkpointing=True,
            fallback_unmarked_prose=False,
            halt_loss_weight=0.2,
            device="cpu",
            dtype="fp32",
            log_every=0,
        )
        sft_rep = train_sft(model, TokenShards(sft_shards), sft_cfg)
        assert sft_rep.steps_run == 2 and math.isfinite(sft_rep.final_loss)
        assert sft_rep.supervised_tokens > 0
        for t in model.state_dict().values():
            if t.numel():
                ref = t.clone()
                dist.broadcast(ref, 0)
                assert torch.equal(ref, t)
        if rank == 0:
            tok = ByteBPETokenizer(regex_version="v2")
            model.save_checkpoint(Path(out_str), tok)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_fsdp_wrapper_helpers_mocked(monkeypatch, tmp_path):
    import contextlib
    import random

    from adhara_core import training_state
    from adhara_core.device_utils import _NoOpGradScaler

    calls = {"clipped": None, "state_dict": 0, "opt_save": 0, "opt_load": 0}

    class FakeFSDP:
        def __init__(self, inner):
            self.inner = inner

        def clip_grad_norm_(self, max_norm):
            calls["clipped"] = max_norm
            return torch.tensor(0.5)

        def state_dict(self):
            calls["state_dict"] += 1
            return {k: v.clone() for k, v in self.inner.state_dict().items()}

        @staticmethod
        @contextlib.contextmanager
        def state_dict_type(*_args, **_kwargs):
            yield

        @staticmethod
        def optim_state_dict(_net, opt):
            calls["opt_save"] += 1
            return opt.state_dict()

        @staticmethod
        def optim_state_dict_to_load(_net, _opt, optim_sd):
            calls["opt_load"] += 1
            return optim_sd

    monkeypatch.setattr(training_state, "FSDP", FakeFSDP)
    monkeypatch.setattr(training_state, "is_fsdp", lambda net: isinstance(net, FakeFSDP))

    model = _make_tiny(seed=73)
    orig_sd = {k: v.clone() for k, v in model.state_dict().items()}
    fake_net = FakeFSDP(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = _NoOpGradScaler()
    rng = random.Random(7)
    shards = _write_shards(tmp_path / "mock_fsdp_shards", [BOS_ID, 20, 21, EOS_ID] * 24)
    stream = TokenShards(shards)
    probe = stream.batch(1, 8, "cpu")
    ckpt_path = tmp_path / "mock_fsdp_state.pt"
    cfg = ExpansionTrainConfig(
        steps=2,
        batch_size=1,
        seq_len=8,
        device="cpu",
        dtype="fp32",
        checkpoint_path=str(ckpt_path),
        checkpoint_every=1,
        log_every=0,
    )

    assert float(training_state.clip_grad_norm(fake_net, model, 1.5)) == 0.5
    assert calls["clipped"] == 1.5
    full_sd = training_state.full_state_dict(fake_net, model, rank0_only=True)
    assert set(full_sd) == set(orig_sd)

    training_state.save_training(cfg, model, opt, scaler, rng, stream, 1, [1.23], [], probe, network=fake_net)
    assert calls["opt_save"] == 1
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert saved["fsdp"] is True and saved["optimizer_names"] == []

    training_state.restore_progress(saved, opt, scaler, rng, torch.device("cpu"), model=model, network=fake_net)
    assert calls["opt_load"] == 1

    unwrapped = training_state.unwrap_fsdp_model(fake_net, model, torch.device("cpu"))
    assert unwrapped is model
    assert unwrapped.tok_emb.weight.dim() == 2
    for name, tensor in orig_sd.items():
        assert torch.equal(tensor, unwrapped.state_dict()[name]), name


def test_portable_cross_world_size_resume_and_gloo_fsdp(tmp_path):
    tok = ByteBPETokenizer(regex_version="v2")
    raw = ([BOS_ID, USER_ID, 20, 21, AI_ID, 30, 31, EOS_ID] * 24)
    shard_paths = _write_shards(tmp_path / "shards", raw)

    # Save 1-rank srg_training_v1 state
    m1 = _make_tiny(seed=61, vocab_size=tok.vocab_size)
    state_path = tmp_path / "state.pt"
    s1_stream = TokenShards(shard_paths)
    cfg1 = ExpansionTrainConfig(
        steps=3,
        batch_size=2,
        seq_len=16,
        device="cpu",
        dtype="fp32",
        lr_schedule="cosine",
        checkpoint_path=str(state_path),
        checkpoint_every=3,
        log_every=0,
    )
    train_with_expansion(m1, s1_stream, cfg1)
    saved_cursor = s1_stream.state_dict()

    # Portable resume_weights_only=True from srg_training_v1 into a different schedule (WSD, steps=2)
    m2 = _make_tiny(seed=99, vocab_size=tok.vocab_size)
    s2_stream = TokenShards(shard_paths)
    cfg2 = ExpansionTrainConfig(
        steps=2,
        batch_size=1,
        seq_len=16,
        device="cpu",
        dtype="fp32",
        lr_schedule="wsd",
        decay_steps=0,
        resume_from=str(state_path),
        resume_weights_only=True,
        stop_after=1,
        log_every=0,
    )
    from adhara_core.training_state import load_training

    m2_check = _make_tiny(seed=99, vocab_size=tok.vocab_size)
    check_stream = TokenShards(shard_paths)
    assert load_training(cfg2, m2_check, check_stream) is None
    assert check_stream.state_dict() == saved_cursor
    for name, tensor in m1.state_dict().items():
        assert torch.equal(tensor, m2_check.state_dict()[name]), name

    rep2 = train_with_expansion(m2, s2_stream, replace(cfg2, stop_after=None))
    assert rep2.steps_run == 2 and math.isfinite(rep2.final_loss)

    # Also test resume_weights_only=True from a portable checkpoint directory
    ckpt_dir = tmp_path / "portable"
    m1.save_checkpoint(ckpt_dir, tok)
    m3 = _make_tiny(seed=101, vocab_size=tok.vocab_size)
    assert load_training(replace(cfg2, resume_from=str(ckpt_dir)), m3, TokenShards(shard_paths)) is None
    for name, tensor in m1.state_dict().items():
        assert torch.equal(tensor, m3.state_dict()[name]), name

    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo unavailable")
    out_dir = tmp_path / "gloo_out"
    gloo_shards = _write_shards(tmp_path / "gloo_shards", ([BOS_ID, USER_ID, 20, AI_ID, 30, EOS_ID] * 32))
    torch.multiprocessing.spawn(
        _gloo_worker,
        (str(tmp_path), [str(p) for p in gloo_shards], str(out_dir)),
        nprocs=2,
        join=True,
    )
    loaded, _ = AdharaSRG.load_checkpoint(out_dir)
    assert loaded.tok_emb.weight.dim() == 2

    # Real cross-world-size relay: load 2-rank saved srg_training_v1 into 1-rank WSD run
    gloo_state_path = tmp_path / "gloo_state.pt"
    gloo_saved = torch.load(gloo_state_path, map_location="cpu", weights_only=True)
    assert len(gloo_saved["ranks"]) == 2
    m_relay = _make_tiny(seed=123, n_steps=4)
    relay_stream = TokenShards(gloo_shards)
    relay_cfg = ExpansionTrainConfig(
        steps=2,
        batch_size=1,
        seq_len=16,
        device="cpu",
        dtype="fp32",
        lr_schedule="wsd",
        decay_steps=1,
        resume_from=str(gloo_state_path),
        resume_weights_only=True,
        log_every=0,
    )
    assert load_training(relay_cfg, m_relay, relay_stream) is None
    assert relay_stream.state_dict() == gloo_saved["ranks"][0]["cursor"]
    relay_rep = train_with_expansion(m_relay, TokenShards(gloo_shards), relay_cfg)
    assert relay_rep.steps_run == 2 and math.isfinite(relay_rep.final_loss)
