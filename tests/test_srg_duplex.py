"""Tests for Adhara-SRG text full-duplex streaming, TTS sink, barge-in, voice codec hooks, and serving."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
import torch

from adhara_core import (
    DUPLEX_SILENCE_ID,
    AdharaSRG,
    ByteBPETokenizer,
    DuplexAction,
    DuplexModalityCodec,
    DuplexSample,
    DuplexSession,
    DuplexTrainConfig,
    SRGConfig,
    SentenceChunkedTextSink,
    anatomy_report,
    build_duplex_timeline,
    train_duplex,
)
from adhara_core.serve import SRGRuntime, create_app
from scripts import train_srg


def _tiny_tok() -> ByteBPETokenizer:
    return ByteBPETokenizer(regex_version="v2")


def test_duplex_opt_in_zero_step_fusion_and_anatomy_firewall():
    torch.manual_seed(11)
    cfg_base = SRGConfig.from_preset("tiny")
    base = AdharaSRG(cfg_base)
    assert base.duplex is None
    base_params = base.parameter_report()["total_params"]

    # Enabling duplex on an existing model preserves zero-shock step-0 single-stream identity.
    bridge = base.enable_duplex(tick_ms=80)
    assert base.duplex is bridge
    assert base.parameter_report()["total_params"] > base_params
    assert anatomy_report(base)["passed"]

    u_ids = torch.tensor([[10, 11, 12]], dtype=torch.long)
    sil = torch.full_like(u_ids, DUPLEX_SILENCE_ID)
    fused_u, act_u = bridge.fuse_inputs(base.tok_emb, u_ids, sil)
    assert torch.equal(fused_u, base.tok_emb(u_ids))
    assert act_u.tolist() == [[1, 1, 1]]

    fused_a, act_a = bridge.fuse_inputs(base.tok_emb, sil, u_ids)
    assert torch.equal(fused_a, base.tok_emb(u_ids))
    assert act_a.tolist() == [[2, 2, 2]]

    fused_ov, act_ov = bridge.fuse_inputs(base.tok_emb, u_ids, u_ids)
    assert torch.allclose(fused_ov, base.tok_emb(u_ids))
    assert act_ov.tolist() == [[3, 3, 3]]


def test_duplex_timeline_training_barge_in_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(23)
    tok = _tiny_tok()
    cfg = SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size, duplex_enabled=True, duplex_tick_ms=80)
    model = AdharaSRG(cfg)

    samples = [
        DuplexSample(
            user_text="hello there",
            assistant_text="hi, how can I help?",
            lead_silence=1,
            tail_silence=1,
        ),
        DuplexSample(
            user_text="tell me a story",
            assistant_text="once upon a time in a far city",
            interrupt_text="stop now",
            interrupt_after_tokens=4,
            post_interrupt_text="okay, stopped.",
            lead_silence=1,
            tail_silence=1,
        ),
        DuplexSample(
            user_text="please check the status today",
            assistant_text="status is green.",
            backchannel_text="ok",
            backchannel_at_user_token=2,
            lead_silence=1,
            tail_silence=1,
        ),
    ]
    tl = build_duplex_timeline(tok, samples[1])
    assert int(DuplexAction.YIELD) in tl["target_actions"].tolist()
    assert int(DuplexAction.SPEAK) in tl["target_actions"].tolist()
    assert int(DuplexAction.LISTEN) in tl["target_actions"].tolist()

    report = train_duplex(
        model,
        tok,
        samples,
        DuplexTrainConfig(
            steps=45,
            batch_size=3,
            lr=3e-3,
            control_loss_weight=1.5,
            yield_class_weight=3.0,
            device="cpu",
            seed=23,
        ),
    )
    assert report.final_loss < report.initial_loss
    assert report.control_accuracy >= 0.85
    assert report.yield_accuracy is not None and report.yield_accuracy >= 0.5

    # Portable checkpoint roundtrip preserves duplex weights bit-identically.
    ckpt_dir = model.save_checkpoint(tmp_path / "duplex_ckpt", tok)
    reloaded, _ = AdharaSRG.load_checkpoint(ckpt_dir, device="cpu")
    assert reloaded.duplex is not None and reloaded.config.duplex_enabled
    u_test = tl["user_ids"].unsqueeze(0)
    a_test = tl["assistant_prev_ids"].unsqueeze(0)
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        o1 = model.forward_duplex(u_test, a_test, update_stats=False)
        o2 = reloaded.forward_duplex(u_test, a_test, update_stats=False)
    assert torch.equal(o1["logits"], o2["logits"])
    assert torch.equal(o1["control_logits"], o2["control_logits"])


def test_duplex_session_tts_sink_abort_and_user_only_write():
    torch.manual_seed(31)
    tok = _tiny_tok()
    cfg = SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size, duplex_enabled=True, write_gate_threshold=0.0)
    model = AdharaSRG(cfg)
    sink = SentenceChunkedTextSink(min_flush_chars=3, max_chunk_chars=16)
    sess = DuplexSession(model, tok, tts_sink=sink, silence_write_patience=1)

    # 1. Feed user text incrementally, then verify TTS phrase flushing on a clean sink buffer.
    r_user = sess.step_text_chunk("hi", allow_write=False)
    assert len(r_user) == len(tok.encode("hi", allow_special=False))

    # Clear any random untrained tokens emitted above before testing deterministic phrase chunking.
    sink.on_abort("test_reset")
    sink.abort_events.clear()
    emitted = []
    for ch in "Hello world! Next":
        emitted.extend(sink.on_token(ch))
    assert emitted == ["Hello world!"]
    assert sink.pending_text() == " Next"

    # Simulate active speaking then barge-in interrupt -> abort_tts fires and clears TTS buffer.
    sess.speaking = True
    sess.assistant_prev_id = tok.encode("a", allow_special=False)[0]
    r_int = sess.step_text_chunk("wait", force_interrupt=True)
    assert r_int[0].action == DuplexAction.YIELD
    assert r_int[0].abort_tts is True
    assert sink.pending_text() == ""
    assert sink.abort_events == ["user_barge_in"]

    # Silence boundary with allow_write=True commits user-only tokens into writable slots.
    r_sil = sess.step(DUPLEX_SILENCE_ID, allow_write=True)
    assert r_sil.wrote_slots > 0


def test_reserved_voice_audio_codebook_bridge_and_codec_protocol(tmp_path):
    torch.manual_seed(47)
    tok = _tiny_tok()
    cfg = SRGConfig.from_preset(
        "tiny",
        vocab_size=tok.vocab_size,
        duplex_enabled=True,
        duplex_audio_codebooks=4,
        duplex_audio_vocab_size=32,
    )
    model = AdharaSRG(cfg)
    assert model.duplex is not None and model.duplex.audio_bridge is not None
    assert anatomy_report(model)["passed"]

    u_ids = torch.tensor([[12, 13, 14]], dtype=torch.long)
    a_ids = torch.tensor([[0, 15, 16]], dtype=torch.long)
    u_aud = torch.randint(0, 32, (1, 3, 4))
    a_aud = torch.randint(0, 32, (1, 3, 4))

    # Zero-init audio residual projection guarantees exact 0.0 step-0 text logit drift!
    model.eval()
    with torch.no_grad():
        out_text_only = model.forward_duplex(u_ids, a_ids, update_stats=False)
        out_with_audio = model.forward_duplex(
            u_ids, a_ids, user_audio_codes=u_aud, assistant_prev_audio_codes=a_aud, update_stats=False
        )
    assert torch.equal(out_text_only["logits"], out_with_audio["logits"])
    assert out_with_audio["audio_logits"] is not None and len(out_with_audio["audio_logits"]) == 4
    assert all(al.shape == (1, 3, 32) for al in out_with_audio["audio_logits"])

    # Audio codebook supervision backpropagates cleanly into AudioCodebookBridge.
    model.train()
    tgt_aud = torch.randint(0, 32, (1, 3, 4))
    out_tr = model.forward_duplex(
        u_ids, a_ids, user_audio_codes=u_aud, target_audio_codes=tgt_aud, update_stats=False
    )
    assert out_tr["audio_loss"] is not None
    out_tr["loss"].backward()
    assert model.duplex.audio_bridge.out_codebook_heads[0].weight.grad is not None
    assert bool(model.duplex.audio_bridge.out_codebook_heads[0].weight.grad.count_nonzero())

    # Plug a mock streaming codec implementing DuplexModalityCodec into DuplexSession.
    class _MockAudioCodec:
        tick_ms = 80
        num_codebooks = 4
        vocab_size = 32

        def encode_chunk(self, raw_chunk):
            return [int(x) % 32 for x in raw_chunk[:4]]

        def decode_chunk(self, codes):
            return bytes(codes)

    codec = _MockAudioCodec()
    assert isinstance(codec, DuplexModalityCodec)
    sess = DuplexSession(model.eval(), tok, audio_codec=codec)
    tick_res = sess.step(
        DUPLEX_SILENCE_ID,
        raw_audio_chunk=[1, 2, 3, 4],
        action_override=DuplexAction.SPEAK,
    )
    assert tick_res.emitted_audio_codes is not None and len(tick_res.emitted_audio_codes) == 4

    # Checkpoint save/reload preserves AudioCodebookBridge cleanly.
    ckpt_dir = model.save_checkpoint(tmp_path / "voice_ready_ckpt", tok)
    reloaded, _ = AdharaSRG.load_checkpoint(ckpt_dir, device="cpu")
    assert reloaded.duplex is not None and reloaded.duplex.audio_bridge is not None
    assert reloaded.config.duplex_audio_codebooks == 4


def test_duplex_http_websocket_and_cli_stage(tmp_path):
    torch.manual_seed(59)
    tok = _tiny_tok()
    cfg = SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size, duplex_enabled=True)
    model = AdharaSRG(cfg)
    rt = SRGRuntime(model, tok, disable_online_write=True, session_capacity=4)
    app = create_app(rt)
    client = TestClient(app)

    st = client.get("/api/status").json()
    assert st["duplex_enabled"] is True and st["duplex_tick_ms"] == 80

    # HTTP duplex tick + barge-in interrupt
    r1 = client.post("/v1/duplex/tick", json={"session_id": "s1", "text": "hello"}).json()
    assert r1["session_id"] == "s1" and len(r1["ticks"]) >= 1

    # WebSocket full-duplex bidirectional stream
    with client.websocket_connect("/ws/duplex?session_id=ws1") as ws:
        ws.send_json({"text": "hi"})
        msg1 = ws.receive_json()
        assert msg1["session_id"] == "ws1" and len(msg1["ticks"]) >= 1
        ws.send_json({"drain": True, "max_drain_ticks": 3})
        msg2 = ws.receive_json()
        assert len(msg2["ticks"]) >= 1
        ws.send_json({"reset": True, "text": ""})
        msg3 = ws.receive_json()
        assert msg3["ticks"][0]["tick_index"] == 0

    # CLI --stage duplex upgrades a legacy non-duplex checkpoint and saves a duplex checkpoint
    base_dir = tmp_path / "base_ckpt"
    AdharaSRG(SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size)).save_checkpoint(base_dir, tok)
    duplex_jsonl = tmp_path / "duplex.jsonl"
    duplex_jsonl.write_text(
        json.dumps(
            {
                "user_text": "hi",
                "assistant_text": "hello friend",
                "interrupt_text": "wait",
                "interrupt_after_tokens": 2,
                "post_interrupt_text": "yes?",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_duplex"
    rc = train_srg.main(
        [
            "--stage", "duplex",
            "--model-dir", str(base_dir),
            "--duplex-file", str(duplex_jsonl),
            "--out-dir", str(out_dir),
            "--steps", "6",
            "--batch-size", "2",
            "--device", "cpu",
        ]
    )
    assert rc == 0
    upgraded, _ = AdharaSRG.load_checkpoint(out_dir, device="cpu")
    assert upgraded.duplex is not None and upgraded.config.duplex_enabled
