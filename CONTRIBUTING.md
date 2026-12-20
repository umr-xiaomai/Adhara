# Contributing to Adhara2 / 参与贡献指南

Thank you for helping bring **Adhara2（弧矢七）** to life! Both code and official weights are licensed under **Apache-2.0**.

感谢你关注并参与 **Adhara2（弧矢七）** 开源共创！本项目代码与官方权重均基于 **Apache-2.0** 协议发布。

---

## 1. Non-Negotiable Architecture Guardrails / 不可妥协的架构红线

Before opening a PR, please keep these invariants in mind (enforced automatically in CI):

1. **Zero Pretrained LLM Backbones & Zero Third-Party LLM Frameworks**:
   - `neural/` must remain pure PyTorch (`torch` + standard library + `numpy`/`fastapi`). Do **not** import `transformers`, `huggingface_hub`, `peft`, `trl`, `vllm`, `tiktoken`, `sentencepiece`, `tokenizers`, `jieba`, `openai`, `anthropic`, `ollama`, or `sqlite3` inside `neural/`.
2. **Keep replies model-generated and first-party code free of regular expressions**:
   - Never serve a scripted answer, insert an inferred fact, reconstruct instructions from a template or query training records during generation. Moving these rules to JSON does not make them acceptable. The default request supplies only the current user input. Keep explicit history opt-in.
   - Provide training examples, prompt curricula and optional literal write exclusions externally. Keep test fixtures and held-out probes separate from training. UI text, protocol identifiers, numerical operations and formatting for machine-readable tasks are allowed.
   - Use deterministic scanners in Python, web clients, training tools, monitoring, tests and CI. Keep older tokenizer files readable. Test compatibility with the original tokenizer and checkpoint.
3. **Strict Backward Compatibility for `.pt` Souls**:
   - Any newly added model submodule or checkpoint metadata (such as `micro_experts_spec`) must default cleanly so existing `soul.pt` checkpoints still load with `strict=True`.

---

## 2. Development Setup & Testing / 本地开发与测试

```bash
# 1. Create a virtual environment (Python 3.11+ recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Install CPU PyTorch + dev/test dependencies
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt

# 3. Run the entire test suite (must pass 100%)
python -B -m pytest -q -p no:cacheprovider tests
```

Run the fast AST firewall and self-growth verification subset during iteration:

```bash
python -B -m pytest -q -p no:cacheprovider tests/test_source_policy.py tests/test_learning_service.py
python -B -m pytest -q -p no:cacheprovider tests/test_self_growth.py
```

---

## 3. High-Impact Areas Welcoming Contributions / 重点欢迎贡献的方向

- **Scaling `Adhara2-1B → 4B → 8B` Training Infrastructure**: FSDP2 / ZeRO-3 integration, 128K Context / Ring Parallelism, and FlashAttention / Triton kernels compatible with Titans chunked fast-weight updates.
- **Consumer-GPU Quantized Live Inference**: Keeping slow weights in INT4/FP8 while keeping Titans fast weights and momentum in FP32 and active `SwiGLUMicroExpert` adapters in FP16/BF16 so an 8B brain runs & grows on a single 12–24 GB GPU.
- **Hardware Backends**: AMD ROCm, Apple Silicon MPS, and Ascend NPU kernel optimizations inside `neural/device_utils.py`.
- **Autonomous Document Self-Learning**: Extending `neural/learning_lab.py` and `neural/sleep_replay.py` to read local Markdown/PDF docs, test comprehension, and consolidate verified knowledge into routed micro-experts.
- **Pure-Neural Benchmarks & Bilingual Probes**: Expanding held-out scenarios in `evaluation/recall_episodes.json` and regression probes in `evaluation/sleep_probes.jsonl`.
- **Web UI & Client Integrations**: Improvements to `neural/static/` (`chat.html`, `brain.html`, `monitor.html`) and OpenAI `/v1` client tooling.

---

## 4. Pull Request Checklist / 提交 PR 前检查

- [ ] `python -B -m pytest -q -p no:cacheprovider tests` passes with 0 failures.
- [ ] New functionality includes targeted unit tests under `tests/`.
- [ ] Shell scripts (`.sh`) use **LF** line endings (see `.gitattributes`).
- [ ] No large binary blobs, corpora, `.pt` checkpoints, API keys, or local machine paths are staged.
- [ ] Changes are submitted under the [Apache License 2.0](LICENSE).
