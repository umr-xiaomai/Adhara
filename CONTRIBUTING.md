# Contributing to Adhara-SRG / 参与贡献指南

Thank you for contributing to **Adhara-SRG (Self-Routing Graph)**! Both code and released weights are licensed under **Apache-2.0**.

感谢你关注并参与 **Adhara-SRG（弧矢七自路由图架构）** 开源共创！本项目代码与发布权重均基于 **Apache-2.0** 协议开源。

---

## 1. Non-Negotiable Architecture Guardrails / 不可妥协的架构红线

Before opening a PR, please ensure every change preserves these invariants (automatically verified in CI):

1. **Pure PyTorch & Zero External LLM Dependencies**:
   - `adhara_core/` must remain pure PyTorch (`torch` + Python standard library + `numpy`/`fastapi`/`pydantic`).
   - Do **not** import `transformers`, `huggingface_hub`, `openai`, `anthropic`, `ollama`, `langchain`, `tiktoken`, `sentencepiece`, `tokenizers`, `jieba`, or `sqlite3` inside `adhara_core/` (enforced by AST audit in `tests/test_srg_core.py`).
2. **Zero-Cheating Policy (No Regex, No Lookup Tables, History-Free Inference)**:
   - First-party code across `adhara_core/`, `scripts/`, `tests/`, and `.github/` must contain **zero regular expressions** and zero shell regex utilities (`grep`, `rg`, `awk`, `sed`, `=~`, etc.), enforced by `tests/test_source_policy.py`.
   - Replies must be generated strictly by model weights (`adhara_core/model.py`), never from scripted templates, hardcoded strings, or hidden transcript replay. Default inference (`AdharaSRG.reply` and `adhara_core/serve.py`) is history-free.
3. **Layerless Architecture & Portable Checkpoints**:
   - Do not reintroduce rigid Transformer layer stacks (`layers.*`, `blocks.*`, `.mlp.`, `.moe.gate`); `anatomy_report()` in `adhara_core/audit.py` enforces this invariant.
   - Portable checkpoints contain only `model.pt`, `config.json`, and `tokenizer.json`, and must cold-load with `strict=True` in an isolated fresh process (`cold_subprocess_eval`).

---

## 2. Development Setup & Testing / 本地开发与测试

```bash
# 1. Create a virtual environment (Python 3.11+ recommended)
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. Install CPU PyTorch + test dependencies (or use requirements-gpu.txt for CUDA)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt

# 3. Run the full test suite and AST firewalls (must pass 100%)
python -B -m pytest -q -p no:cacheprovider tests
```

Run targeted suites during fast iteration:

```bash
# Regex & source policy firewall
python -B -m pytest -q -p no:cacheprovider tests/test_source_policy.py

# Core layerless anatomy, cache equivalence, document isolation, and causal transition audits
python -B -m pytest -q -p no:cacheprovider tests/test_srg_core.py

# Subspace Split Expansion (SSE), per-page INT8 freeze, and progressive scaling
python -B -m pytest -q -p no:cacheprovider tests/test_sse_and_freeze.py

# Dual-state online slot writes, OfflineUpdater, RetentionGuard, and cold-subprocess verification
python -B -m pytest -q -p no:cacheprovider tests/test_dual_state_continual.py
```

Verify Unix LF (`\n`) line endings on shell scripts (matching `.github/workflows/test.yml`):

```bash
python -c 'from pathlib import Path; bad = [str(p) for p in Path("scripts").rglob("*.sh") if b"\r" in p.read_bytes()]; assert not bad, f"CRLF found in: {bad}"; print("LF check OK")'
```

---

## 3. High-Impact Areas Welcoming Contributions / 重点欢迎贡献的方向

- **Scaling & Distributed Training**: FSDP2 / ZeRO-3 integration and multi-node scaling for `scripts/train_srg.py` across `verify_0.1b` and `scale_10b` presets while keeping SSE page growth and AdamW moment transfer (`sync_optimizer_after_expansion`) seamless.
- **Kernel & Hardware Backends**: Triton / FlashAttention / grouped-BMM kernel acceleration for `adhara_core/unit_pool.py` and `adhara_core/sequence_ops.py`, plus CUDA / ROCm / MPS / Ascend NPU optimizations in `adhara_core/device_utils.py`.
- **Quantization & Page Freezing**: INT4/INT8/FP8 page compression and on-demand dequantization improvements for `UnitPage.freeze_page_int8()` so large page pools run on single-GPU setups.
- **Guarded Offline Updates & Benchmarks**: Expanding stress tests for `OfflineUpdater` (`adhara_core/updater.py`) and matched-compute 3-arm comparisons in `scripts/bench_three_arm.py`.
- **Native 3D M-RoPE Multimodal Extensions**: Extending the built-in 3D `(t, y, x)` coordinate path in `adhara_core/sequence_ops.py` for vision/audio token streams.

---

## 4. Pull Request Checklist / 提交 PR 前检查

- [ ] `python -B -m pytest -q -p no:cacheprovider tests` passes with 0 failures.
- [ ] `tests/test_source_policy.py` and `tests/test_srg_core.py` AST firewalls pass cleanly.
- [ ] New functionality includes targeted unit tests under `tests/`.
- [ ] All shell scripts under `scripts/` (`*.sh`) use Unix **LF** line endings (see `.gitattributes`).
- [ ] No large binary blobs, corpora, `.pt` checkpoints, API keys, or local machine paths are staged.
- [ ] Changes are submitted under the [Apache License 2.0](LICENSE).
