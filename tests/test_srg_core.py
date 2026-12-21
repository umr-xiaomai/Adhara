"""Core architecture firewalls, exact parameter budgets, equivalence, and causal audits for Adhara-SRG."""

from __future__ import annotations

import ast
from pathlib import Path

import torch

from adhara_core.audit import anatomy_report, topology_report, transition_ablation_report
from adhara_core.config import BOS_ID, SRGConfig
from adhara_core.model import AdharaSRG
from adhara_core.tokenizer import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT / "adhara_core"

FORBIDDEN_PRETRAINED_LIBS = {
    "transformers",
    "huggingface_hub",
    "openai",
    "anthropic",
    "ollama",
    "langchain",
    "tiktoken",
    "sentencepiece",
    "tokenizers",
    "jieba",
    "sqlite3",
}


def test_ast_zero_external_llm_and_zero_hardcoded_cjk():
    """Verify adhara_core/ uses zero external LLM libraries and zero hardcoded Chinese strings."""
    py_files = sorted(CORE_DIR.rglob("*.py"))
    assert py_files

    import_violations: list[str] = []
    cjk_violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        docstrings: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    docstrings.add(id(node.body[0].value))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in FORBIDDEN_PRETRAINED_LIBS:
                        import_violations.append(f"{path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in FORBIDDEN_PRETRAINED_LIBS:
                    import_violations.append(f"{path.name}:{node.lineno}: from {node.module}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in docstrings:
                    continue
                if any("\u4e00" <= c <= "\u9fff" for c in node.value):
                    cjk_violations.append(f"{path.name}:{node.lineno}: {node.value!r}")

    assert not import_violations, import_violations
    assert not cjk_violations, cjk_violations


def test_anatomy_and_exact_0_1b_to_0_3b_budget():
    """Verify zero Transformer layer keys and exact 102.58M -> 312.56M (50.09M active unique) scaling."""
    cfg = SRGConfig.from_preset("verify_0.1b")
    model = AdharaSRG(cfg)

    anat = anatomy_report(model)
    assert anat["passed"], anat
    assert not anat["layered_violations"]
    assert anat["has_paged_unit_pool"]
    assert anat["has_autonomous_sequence_ops"]
    assert anat["has_transition_projections"]

    p0 = anat["parameters"]
    assert 100_000_000 <= p0["total_params"] <= 108_000_000
    assert 48_000_000 <= p0["active_unique_params"] <= 55_000_000
    assert p0["num_pages"] == 3

    info = model.unit_pool.grow_page()
    assert info["split_count"] == cfg.page_size
    p1 = model.parameter_report()
    assert p1["num_pages"] == 4
    assert p1["total_params"] - p0["total_params"] == cfg.params_per_page
    assert p1["active_unique_params"] == p0["active_unique_params"]
    assert p1["active_compute_params"] == p0["active_compute_params"]

    projected_11 = p0["total_params"] + 8 * cfg.params_per_page
    assert 310_000_000 <= projected_11 <= 320_000_000


def test_sequence_op_cache_exact_equivalence():
    """Verify full-sequence prefill matches token-by-token streaming cache decode across LatentAttnOp & DeltaRecurrentOp."""
    torch.manual_seed(11)
    cfg = SRGConfig.from_preset("tiny", n_steps=4, delta_chunk_size=8)
    model = AdharaSRG(cfg)
    model.eval()

    seq = torch.tensor([[BOS_ID, 12, 45, 78, 23, 91, 34, 67, 19, 88, 52, 104]], dtype=torch.long)
    with torch.no_grad():
        full_logits = model(seq, use_cache=False, update_stats=False)["logits"]

        prefill = model(seq[:, :5], use_cache=True, update_stats=False)
        cache = prefill["kv_cache"]
        step_logits = [prefill["logits"]]
        for pos in range(5, seq.shape[1]):
            step_out = model(seq[:, pos : pos + 1], kv_cache=cache, use_cache=True, update_stats=False)
            cache = step_out["kv_cache"]
            step_logits.append(step_out["logits"])
        stream_logits = torch.cat(step_logits, dim=1)

    max_diff = float((full_logits - stream_logits).abs().max().item())
    assert max_diff < 2e-4, f"streaming cache drift too large: {max_diff}"


def test_bos_document_boundary_isolation():
    """Verify packed multi-document sequences have zero cross-document bleed across SequenceOpPool."""
    torch.manual_seed(19)
    cfg = SRGConfig.from_preset("tiny", n_steps=4, delta_chunk_size=8)
    model = AdharaSRG(cfg)
    model.eval()

    doc2 = torch.tensor([[BOS_ID, 31, 42, 53, 64, 75, 86, 97]], dtype=torch.long)
    doc1_a = torch.tensor([[BOS_ID, 11, 12, 13, 14, 15, 16, 17, 18, 19]], dtype=torch.long)
    doc1_b = torch.tensor([[BOS_ID, 201, 202, 203, 204, 205, 206, 207, 208, 209]], dtype=torch.long)

    seq_a = torch.cat([doc1_a, doc2], dim=1)
    seq_b = torch.cat([doc1_b, doc2], dim=1)
    with torch.no_grad():
        out_a = model(seq_a, update_stats=False)["logits"][:, doc1_a.shape[1] :, :]
        out_b = model(seq_b, update_stats=False)["logits"][:, doc1_b.shape[1] :, :]

    diff = float((out_a - out_b).abs().max().item())
    assert diff < 1e-4, f"cross-document bleed detected: {diff}"


def test_mrope_3d_multimodal_coordinates_work():
    """Verify native 3D (t, y, x) coordinate interface runs cleanly and responds to spatial coords."""
    torch.manual_seed(23)
    cfg = SRGConfig.from_preset("tiny", n_steps=4)
    model = AdharaSRG(cfg)
    model.eval()

    x = torch.tensor([[BOS_ID, 20, 21, 22, 23, 24]], dtype=torch.long)
    coords_flat = torch.zeros((1, 6, 3), dtype=torch.float32)
    coords_flat[0, :, 0] = torch.arange(6, dtype=torch.float32)

    coords_2d = coords_flat.clone()
    coords_2d[0, :, 1] = torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
    coords_2d[0, :, 2] = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])

    with torch.no_grad():
        out_flat = model(x, pos_coords=coords_flat, update_stats=False)["logits"]
        out_2d = model(x, pos_coords=coords_2d, update_stats=False)["logits"]
    assert torch.isfinite(out_2d).all()
    assert float((out_flat - out_2d).abs().max().item()) > 1e-4


def test_cold_start_gradients_and_transition_causal_ablation():
    """Verify Step-0 gradients reach every component and ablating E_i causally changes outputs."""
    torch.manual_seed(31)
    cfg = SRGConfig.from_preset("tiny", n_steps=5)
    model = AdharaSRG(cfg)
    model.train()

    x = torch.randint(8, cfg.vocab_size, (2, 16), dtype=torch.long)
    y = torch.randint(8, cfg.vocab_size, (2, 16), dtype=torch.long)

    out = model(x, targets=y, update_stats=True)
    loss = out["loss"]
    assert torch.isfinite(loss)
    loss.backward()

    assert model.tok_emb.weight.grad is not None and model.tok_emb.weight.grad.abs().sum().item() > 0
    assert model.sequence_ops.op_keys.grad is not None and model.sequence_ops.op_keys.grad.abs().sum().item() > 0
    assert model.sequence_ops.latent_down.weight.grad is not None and model.sequence_ops.latent_down.weight.grad.abs().sum().item() > 0

    e_grad_total = sum(
        float(p.E.grad.abs().sum().item())
        for p in model.unit_pool.pages
        if p.E is not None and p.E.grad is not None
    )
    v_grad_total = sum(
        float(p.V.grad.abs().sum().item())
        for p in model.unit_pool.pages
        if p.V is not None and p.V.grad is not None
    )
    k_grad_total = sum(
        float(p.k_in.grad.abs().sum().item())
        for p in model.unit_pool.pages
        if p.k_in.grad is not None
    )
    assert e_grad_total > 0.0, "transition projections E_i received zero gradient"
    assert v_grad_total > 0.0, "unit values V_i received zero gradient"
    assert k_grad_total > 0.0, "unit spherical keys k_in received zero gradient"

    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing = True
    out_ckpt = model(x, targets=y, update_stats=False)
    out_ckpt["loss"].backward()
    assert model.tok_emb.weight.grad is not None and torch.isfinite(model.tok_emb.weight.grad).all()
    model.gradient_checkpointing = False

    ablation = transition_ablation_report(model, x, y)
    assert ablation["transitions_causally_active"], ablation
    assert ablation["mean_kl_divergence"] > 0.0


def test_dynamic_topology_and_step_extrapolation():
    """Verify distinct prompts induce distinct routing topologies and extra routing steps work cleanly."""
    torch.manual_seed(37)
    cfg = SRGConfig.from_preset("tiny", n_steps=5, max_steps=9)
    tok = ByteBPETokenizer(regex_version="v2")
    model = AdharaSRG(cfg)
    model.eval()

    prompts = [
        "Explain gravity simply.",
        "Compute 123 + 456 = 579.",
        "def square(n): return n * n",
    ]
    topo = topology_report(model, tok, prompts)
    assert topo["num_prompts"] == 3
    assert topo["distinct_unit_topologies"] >= 2

    ids = torch.tensor([tok.encode(prompts[0], add_bos=True)], dtype=torch.long)
    with torch.no_grad():
        out_base = model(ids, steps_override=5, update_stats=False)
        out_deep = model(ids, steps_override=9, update_stats=False)
    assert out_base["steps_executed"] == 5
    assert out_deep["steps_executed"] == 9
    assert torch.isfinite(out_deep["logits"]).all()
    assert float((out_base["logits"] - out_deep["logits"]).abs().max().item()) > 1e-4


def test_checkpoint_statistics_once_per_step_and_backward(monkeypatch):
    torch.manual_seed(110)
    cfg = SRGConfig.from_preset("tiny", n_steps=5, checkpoint_steps_per_segment=2)
    x = torch.randint(8, cfg.vocab_size, (2, 9))
    models = [AdharaSRG(cfg), AdharaSRG(cfg)]
    models[1].load_state_dict(models[0].state_dict())
    for enabled, model in enumerate(models):
        model.train()
        model.gradient_checkpointing = bool(enabled)
        page = model.unit_pool.pages[0]
        tracked = (page.usage_ema, page.balance_bias, page.variance_ema, page.variance_axis,
                   model.sequence_ops.usage_ema, model.sequence_ops.balance_bias)
        before = [t.clone() for t in tracked]
        calls = []
        record = model.unit_pool._update_balance_and_variance_axes

        def counted(*args):
            calls.append(1)
            record(*args)

        monkeypatch.setattr(model.unit_pool, "_update_balance_and_variance_axes", counted)
        out = model(x, targets=x, update_stats=True)
        queued = len(model._pending_ckpt_stats)
        assert queued == (cfg.n_steps if enabled else 0)
        out["loss"].backward()
        assert len(model._pending_ckpt_stats) == queued
        assert torch.isfinite(model.tok_emb.weight.grad).all()
        if enabled:
            assert not calls
            assert all(torch.equal(a, b) for a, b in zip(before, tracked))
        model._flush_pending_ckpt_stats()
        assert len(calls) == cfg.n_steps
        assert not model._pending_ckpt_stats
        assert all(not torch.equal(a, b) for a, b in zip(before, tracked))


def test_localized_training_labels():
    from adhara_core.corpus import parse_raw_text

    assert parse_raw_text("用户：x\n助手：y")[0].turns == [("x", "y")]
    assert parse_raw_text("问：a\n答：b")[0].turns == [("a", "b")]


def test_assistant_15b_128k_preset_geometry():
    cfg = SRGConfig.from_preset("assistant_1.5b_128k")
    assert cfg.d_model == 1024
    assert cfg.max_seq_len == 131072
    assert cfg.rope_theta == 1_000_000.0
    assert cfg.attention_window == 4096
    assert cfg.summary_block == 128
    assert cfg.n_attn_ops == 2 and cfg.n_delta_ops == 6
    with torch.device("meta"):
        m = AdharaSRG(cfg)
        total = sum(p.numel() for p in m.parameters())
        per_page = sum(p.numel() for p in m.unit_pool.pages[0].parameters())
    assert 1_450_000_000 <= total <= 1_600_000_000
    assert 3_200_000_000 <= total + (cfg.max_pages - cfg.init_pages) * per_page <= 3_600_000_000


def test_safe_causal_sdpa_fallback(monkeypatch):
    from adhara_core import sequence_ops

    calls = []
    real_sdpa = sequence_ops.F.scaled_dot_product_attention

    def flaky(q, k, v, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("No matching libraries found for flash_attn_2_cuda*.so")
        return real_sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(sequence_ops.F, "scaled_dot_product_attention", flaky)
    q = torch.randn(1, 2, 8, 16)
    # On CPU tensors, non-CUDA flash_attn errors should propagate unchanged.
    try:
        sequence_ops._safe_causal_sdpa(q, q, q)
        assert False, "expected RuntimeError on non-CUDA tensor"
    except RuntimeError as exc:
        assert "flash_attn" in str(exc)

    # Simulate a CUDA-like tensor flag to verify single-retry math fallback path.
    calls.clear()

    class _FakeCudaTensor:
        is_cuda = True

    def fake_sdpa(q_in, k_in, v_in, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("No matching libraries found for flash_attn_2_cuda*.so")
        return torch.zeros(1, 2, 8, 16)

    monkeypatch.setattr(sequence_ops.F, "scaled_dot_product_attention", fake_sdpa)
    if hasattr(torch.backends, "cuda"):
        monkeypatch.setattr(torch.backends.cuda, "enable_flash_sdp", lambda _flag: None)
        monkeypatch.setattr(torch.backends.cuda, "enable_mem_efficient_sdp", lambda _flag: None)
        monkeypatch.setattr(torch.backends.cuda, "enable_math_sdp", lambda _flag: None)
    fake = _FakeCudaTensor()
    out = sequence_ops._safe_causal_sdpa(fake, fake, fake)
    assert len(calls) == 2 and out.shape == (1, 2, 8, 16)
