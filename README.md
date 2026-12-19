# Adhara (弧矢七) — From-Scratch Self-Growing Live-Weight Neural Brain

<p align="center">
  <b>English</b> | <a href="README_ZH.md">简体中文</a> | <a href="ARCHITECTURE.md">Architecture (ZH)</a> | <a href="docs/ADHARA_FRONTIER_ROADMAP.md">Frontier Roadmap (ZH)</a> | <a href="MODEL_CARD.md">Model Card</a> | <a href="CONTRIBUTING.md">Contributing</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache-2.0"></a>
  <a href="https://github.com/umr-xiaomai/Adhara/releases"><img src="https://img.shields.io/badge/Release-Adhara%202.5%20(v2.5)-6f42c1.svg" alt="Release Adhara 2.5"></a>
  <a href="https://huggingface.co/hoilai-ltd/Adhara2-0.3B"><img src="https://img.shields.io/badge/Hugging%20Face-Adhara2--0.3B-FFD21E.svg" alt="Hugging Face Adhara2-0.3B"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B%20%7C%20CUDA%20%7C%20Ascend%20NPU-EE4C2C.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/Pretrained%20LLM-0%25%20From%20Scratch-2ea44f.svg" alt="Zero Pretrained LLM">
  <img src="https://img.shields.io/badge/Tests-153%20Passed-brightgreen.svg" alt="Tests">
</p>

> **When Training Ends, Growth Begins.**
> **Adhara** (by **HoiLai / [`hoilai-ltd`](https://huggingface.co/hoilai-ltd)**) is an open-source, **100% from-scratch, self-growing, live-weight neural brain** (`neural/`, current release **`Adhara 2.5` / `v2.5`**) built with **zero pretrained LLM weights** and **zero third-party LLM inference libraries**.
>
> **Releases & Compatibility**: `main` ships the **`Adhara 2.5` ([`v2.5`](https://github.com/umr-xiaomai/Adhara/releases/tag/v2.5))** architecture while maintaining **100% `strict=True` backward compatibility** with released [`hoilai-ltd/Adhara2-0.3B`](https://huggingface.co/hoilai-ltd/Adhara2-0.3B) checkpoints. The original **`Adhara 2` ([`v2`](https://github.com/umr-xiaomai/Adhara/releases/tag/v2))** release is permanently preserved on branch [`release/adhara2`](https://github.com/umr-xiaomai/Adhara/tree/release/adhara2).

Alongside HoiLai's physical world-state vision branch ([`Adhara2-WSV-Pulsar-12B`](https://huggingface.co/hoilai-ltd/Adhara2-WSV-Pulsar-12B) & [`Adhara2-WSV-Horizon-27B-Preview`](https://huggingface.co/hoilai-ltd/Adhara2-WSV-Horizon-27B-Preview)), this repository introduces the **zero-pretrained continual-learning brain architecture**: instead of freezing weights at release time and faking memory with giant prompts or external RAG pipelines, Adhara2 updates VRAM-resident fast weights online during conversation, consolidates user feedback via guarded SimPO sleep cycles, and dynamically grows routed micro-experts on demand without catastrophic forgetting.

---

## What's New in Adhara 2.5 (`v2.5`)

`Adhara2.5` evolves the `Adhara2` live-weight brain into an **$O(L)$ linear-time hybrid architecture** with native deep latent reasoning, tool-interactive RLVR dreaming, progressive multi-dimensional zero-forgetting growth, and pure-tensor cross-generation weight portability — all implemented in 100% pure PyTorch with zero external LLM libraries:

1. **7:1 $O(L)$ Chunkwise Gated DeltaNet + Learned NSA++ Block-Sparse GQA + Sparse MoE** (`neural/linear_delta.py`, `neural/sparse_modules.py`):
   - Exact block-recursive WY `GatedDeltaNetLayer` with `<BOS>` document isolation, $O(1)$ streaming decode state `live_S`, and **Context-Dropout** training so associative fast weights actively wake up (`adhara25_sandbox` 121.2M validated on single RTX 3060 12GB: **`128K` context in `2.27 GiB` VRAM / `6.75s`**, no-context DeltaNet overwrite **`25% → 100%`**, `SemanticHead` contrastive isotropy margin **`0.0427 → 0.5735`, `13.4×`**).
   - Learned salience block-compression (`Learned NSA++`) on sparse global attention layers plus DeepSeek-style Shared + Top-K Routed `SparseMoESwiGLU`.
2. **Deep Latent Reasoning Core + Multi-Turn Agentic RLVR / GRPO** (`neural/sparse_modules.py`, `neural/rlvr.py`):
   - **Full-Block Input-Injected `LatentRecurrentCore`**: Causal RoPE cross-token re-attention + SwiGLU recurrence with Adaptive Computation Time (ACT) halting, per-step KV cache, and **Test-Time Depth Scaling** (`latent_steps > max_steps`).
   - **Continuous Latent Thought (`ContinuousThoughtProjector`) + Native PRM (`ProcessValueHead`)**: Coconut-style lossless continuous `<MEM>` hidden-state feed-back and step-level value scoring driving `reason_with_search()` backtracking.
   - **Closed-Loop Dreaming RLVR (`DreamingGRPOTrainer`)**: Reference-free multi-epoch PPO-Clip GRPO with entropy regularization, pluggable objective verifiers (`ExactMathVerifier`, `SymbolicRuleVerifier`, isolated `PythonUnitTestVerifier`), multi-turn tool-interactive sandboxes (`MathScratchpadToolEnv`, `PythonREPLToolEnv`), and a 5-level ZPD `AdaptiveCurriculumProposer` (verified `25% → 100%` greedy / `96.88%` rollout purely from 0/1 verifier rewards).
3. **Event-Driven Neurogenesis, Nyström Sketch-ONSP & 6× Developmental Growth** (`neural/neurogenic.py`, `neural/growth.py`):
   - **Event-Driven 3-Way Plasticity + Nyström `Sketch-ONSP`**: Streaming low-rank orthogonal null-space projection ($O(N d r + d r^2)$, `-21.4%` anchor drift) + fused 3-GEMM micro-expert dispatch + incremental expert-only rollback snapshots (`>90%` RAM savings).
   - **4-Stage Zero-Forgetting Organic Growth (`DevelopmentalGrowthController`)**: Function-preserving MoE expert expansion (`grow_moe_experts` / `AdditiveMoEBank`), lossless depth growth (`grow_backbone_layers`), width growth (`grow_d_model`), and progressive FFN widening — verified **`1.41M → 8.71M` (`6.16×`)** with exact `0.0` `save_soul/load_soul` round-trip.
4. **GICSB v2: Zero-Text Pure-Tensor Cross-Generation Soul Bus** (`neural/soul_bus.py`):
   - Generation-Invariant Canonical Soul Bus (`.soulbus.pt`) with bilateral Read + Write-ABI alignment (freezing target backbone) and PCIe-style append-only bus widening — zero-shot cross-architecture hot-plug verified on `4L d=128 → 6L d=192` (`0% → 87.5%`) and `64D → 96D` (`0% → 100.0%`) with `0.0%` target trunk drift.
5. **3-Stage Training CLI & Native PyTorch FSDP** (`neural/trainer.py`):
   - Unified `--stage pretrain | coconut | grpo` pipeline plus native `--fsdp` sharding and `--compile`, alongside new presets: `adhara25_tiny`, `adhara25_reasoner_tiny`, `adhara25_sandbox`, `adhara25_0.5b`, and `adhara25_1.5b_moe`.

---

## How Adhara2 Works

```text
User Turn ──► Write Admission Gate (anti-poisoning + per-user trust score)
                    │
                    ▼
          Evidence Ledger (exact contract + self-embedded semantic lookup + ambiguity abstain)
                    │
                    ▼
   AdharaNeuralBrain (100% scratch PyTorch: ByteBPE 32K + 3:1 Local-4K / Global-YaRN GQA)
     ├── Titans Live Fast Weights (online surprise-gated updates, anchored to W_init, O(1) VRAM)
     ├── Dynamic Neurogenesis (grow/prune memory banks when core drift saturates)
     └── Routed SwiGLU Micro-Experts (zero-init residual growth, freeze backbone & old experts)
                    │
                    ▼
     Autonomous <MEM> / <AI> Generation + Implicit Dissatisfaction Detection
                    │
                    ▼
     Guarded Sleep Consolidation (slow-wave + reference-free SimPO + train_experts_only)
     └── 64 bilingual regression probes (slow & live paths) ──► atomic rollback on >0.05 nats drift
```

---

## Key Capabilities

1. **100% From-Scratch Architecture + AST Firewall**: Pure PyTorch implementation of GQA hybrid attention, RoPE/YaRN, Titans live fast weights, UTF-8 byte-level `ByteBPE` (32,768 vocab, zero `<UNK>`), and reference-free SimPO alignment. Static AST checks ([tests/test_neural_brain.py](tests/test_neural_brain.py)) strictly forbid `transformers`, `huggingface_hub`, `tiktoken`, `sentencepiece`, `jieba`, `ollama`, `vllm`, `sqlite3`, and hardcoded CJK reply templates inside `neural/`.
2. **VRAM-Resident Titans Fast Weights + Counterfactual No-Context Recall**: Each layer pairs slow priors `(W1_init, W2_init)` with live fast weights `(live_W1, live_W2)` and surprise momentum `(live_S1, live_S2)` anchored to priors to prevent weight collapse. Stage 2 injects differentiable counterfactual recall episodes (18 bilingual scenarios, 144 subjects, 432 disjoint values) so the model learns to recall, resist distractors, and accept corrections **strictly from weights after source text is removed**.
3. **Evidence Ledger, Bounded Inquiry Lab & Guarded Sleep**: Per-user atomic JSON evidence/gap ledgers with provenance, self-embedded semantic lookup, ambiguity abstention, and `as_of` time-travel queries; a crash-safe bounded hypothesis verification lab; and `guarded_sleep` with full CPU snapshot + dual-path (`slow` & `live`) regression gating across 64 bilingual probes.
4. **Progressive Routing Micro-Experts & Personalized SimPO Sleep**:
   - `SwiGLUMicroExpert`: Attached to FFN blocks with zero-initialized output projections (bit-identical to pre-growth output at birth) and Top-2 cosine routing over self-computed embeddings.
   - `train_experts_only=True`: Freeze slow backbone + existing experts and specialize only newly grown micro-experts during guarded sleep.
   - Externalized bilingual implicit dissatisfaction rules (`too_verbose`, `lecturing`, `ooc`, `off_target`) feeding a `PreferenceReplayPair` queue for guarded personalized SimPO sleep.
5. **Multi-Tenant "One-Brain-Per-User" Isolation & Cross-Hardware Execution**: Shared slow weights remain strictly read-only online while each user gets isolated fast weights, grown banks, 16D latent state, 128K short-term stream, and trust-gated write admission across **NVIDIA CUDA (including Pascal `sm_61` Tesla P40 auto-FP32), Huawei Ascend NPU (910A FP16 / 910B BF16 + HCCL DDP), and CPU**.

---

## Open Weights & Benchmarks

All source code and official weights are released under **[Apache-2.0](LICENSE)**. Full architecture details and honest limitations are documented in [MODEL_CARD.md](MODEL_CARD.md).

| Release | Total Live Params | Training Setup | `val_loss` | `eval_recall` Paired Flip | Links |
| --- | ---: | --- | ---: | ---: | --- |
| **`hoilai-ltd/Adhara2-0.3B`** *(first checkpoint)* | `363.37M` (20L GQA + Titans) | ZH/EN logic & dialogue (`47.5k` steps / `3.11B` tok + 459 SimPO pairs, 2× Ascend 910A) | `1.5316` (S1) / `1.5370` (S2) | `79.17%` (`hist`) · `66.67%` (`sleep`) | [`hoilai-ltd/Adhara2-0.3B`](https://huggingface.co/hoilai-ltd/Adhara2-0.3B) · [HF Space Kit](deploy/hf_space/) |
| `Adhara2-1B` *(community target)* | `1,058.86M` (24L 7:1 GQA) | 10B+ tokens (A800/A100 80G scripts ready) | — | — | See [Community Roadmap](#community-roadmap-toward-a--8b-local-self-growing-brain) |

---

## 3-Minute Quickstart

### 1. Install

```bash
git clone https://github.com/umr-xiaomai/Adhara.git
cd Adhara

# Fast CPU install (demo + full 153-test suite)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt

# Or NVIDIA GPU install (match your CUDA version)
# pip install torch --index-url https://download.pytorch.org/whl/cu124
# pip install -r requirements-gpu.txt
```

### 2. Try the Full Continual-Learning Loop on CPU (No Checkpoint Needed)

```bash
python -B -m neural.serve \
  --soul-dir runs/adhara2-demo --preset tiny \
  --device cpu --host 127.0.0.1 --port 8766 \
  --openwebui-upstream "" --online-update-every 4
```

For a personal instance, `--online-update-every 4` attempts a micro-expert update every four admitted owner turns and immediately on accepted corrections, confirmations or teaching. Ordinary turns use only the user's input as a next-token target. The three-event growth cooldown counts owner turns and new teaching or feedback events. Novel, hard-to-predict inputs can trigger growth up to 32 experts per layer. The default is 0.

Scheduled sleep defaults to every 64 admitted owner turns. When regular consolidation has no eligible replay, sleep can practice on owner text or generate verified addition, subtraction and multiplication tasks. Practice updates only micro-experts and requires improvement on separate validation inputs. With fast online updates enabled, scheduled sleep prioritizes verified arithmetic and skips text practice. Use `--no-sleep-practice` to disable the new lessons and chat correction parser. Run `python -m neural.eval_continual --chat-sleep` to compare exact matches before chat, after chat and after sleep on independent tasks. Pretraining optionally supports `--transfer-every 32 --transfer-weight 0.1` for paired rule lessons.

Explicit corrections and teaching can also update one existing shared FFN output matrix. The model compares answer gradients in the last two blocks to select a layer. Add `--online-experts-only` to freeze the backbone during automatic updates. Only `default` supplies training data, but the resulting weights are shared. Use a separate model directory for private conversations.

Updates run synchronously. Inspect `auto_sleep` for `ffn_layer`, `backbone_updated`, `added_params` and before/after losses. Accepted updates must improve the target and new replay sample. Each probe must stay within 0.05 nats of its pre-update loss. Fixed probes also retain their original slow-weight baseline across restarts. Accepted changes are saved immediately. Run `python -m neural.eval_continual` to test held-out rules after reloading. Add `--experts-only` for the control or `--soul-dir PATH` to evaluate a temporary copy of a trained checkpoint.

### 3. Run with the Released `Adhara2-0.3B` Checkpoint

Download the clean `BF16` weights from [`hoilai-ltd/Adhara2-0.3B`](https://huggingface.co/hoilai-ltd/Adhara2-0.3B) into `souls/Adhara2-0.3B/` and launch:

```bash
# Option A: download checkpoint files via huggingface_hub CLI
pip install -U huggingface_hub
hf download hoilai-ltd/Adhara2-0.3B \
  soul.pt config.json tokenizer.json meta.json sleep_anchors.jsonl \
  --local-dir souls/Adhara2-0.3B

python -m neural.serve \
  --soul-dir souls/Adhara2-0.3B \
  --host 0.0.0.0 --port 8766 \
  --device auto --dtype auto \
  --online-memory-steps 3 --auto-sleep-every 64 --auto-save-every 16 \
  --openwebui-upstream ""
```

Open the three built-in web UIs:
- **Chat UI**: `http://127.0.0.1:8766/chat`
- **Live Brain Visualizer**: `http://127.0.0.1:8766/brain`
- **Telemetry Dashboard**: `http://127.0.0.1:8766/`

---

## Model Presets & KV-Cache Footprint (BF16)

Defined in [neural/config.py](neural/config.py). `mid`, `pro`, `1b`, and `xl` use **3:1 Local-4K Sliding Window / Global YaRN Hybrid Attention (`rope_theta=500000`)** plus lossless depth growth, FFN widening, routed micro-expert growth, and progressive `4K → 2M` context extension.

| Preset | Layers (Local 4K / Global) | `d_model` / `ffn` | Heads (`Q / KV`) | Slow Params | Live Fast Params | **Total Live** | `128K` KV | `1M` KV | `2M` KV | Target Hardware |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `tiny` | `4` (`0 / 4`) | `128 / 320` | `4 / 4` | `1.50M` | `0.07M` | **`1.56M`** | `0.25 GB` | `2.00 GB` | `4.00 GB` | CPU CI / flow demo |
| `mini` | `8` (`0 / 8`) | `512 / 1408` | `8 / 8` | `43.55M` | `2.10M` | **`45.65M`** | `2.00 GB` | `16.00 GB` | `32.00 GB` | Fast ablation |
| `base` | `12` (`0 / 12`) | `768 / 2048` | `12 / 12` | `138.47M` | `7.08M` | **`145.55M`** | `4.50 GB` | `36.00 GB` | `72.00 GB` | 12 GB GPU prototype |
| `mid` | `20` (`15 / 5`) | `1024 / 2880` | `16 / 4` | `342.40M` | `20.97M` | **`363.37M`** | `0.68 GB` | `5.06 GB` | `10.06 GB` | **`Adhara2-0.3B`** (4090 / Ascend 910A·910B) |
| `pro` | `20` (`15 / 5`) | `1536 / 4416` | `16 / 4` | `682.90M` | `20.97M` | **`703.87M`** | `1.03 GB` | `7.59 GB` | `15.09 GB` | A800/A100 80G (~12.5B tok) |
| **`1b`** | **`24` (`18 / 6`)** | **`1792 / 5056`** | **`14 / 2`** | **`1,033.69M`** | **`25.17M`** | **`1,058.86M`** | **`0.82 GB`** | **`6.07 GB`** | **`12.07 GB`** | **`Adhara2-1B`** (A800 80G flagship, 1M/2M ready) |
| `xl` | `24` (`18 / 6`) | `2048 / 5888` | `16 / 4` | `1,390.10M` | `39.32M` | **`1,429.43M`** | `1.64 GB` | `12.14 GB` | `24.14 GB` | Multi-GPU A800/A100 |

### Adhara2.5 Presets (`O(L)` Gated DeltaNet + Learned NSA++ + Deep Reasoning)

| Preset | Architecture (`Linear / Sparse Global`) | `d_model` | MoE / Reasoning Core | Target Use |
| --- | --- | ---: | --- | --- |
| `adhara25_tiny` | `4L` (`3` DeltaNet / `1` Sparse GQA) | `128` | Dense + `SemanticHead` | Fast CPU CI & mechanism verification |
| `adhara25_reasoner_tiny` | `4L` (`3` DeltaNet / `1` Sparse GQA) | `128` | Full-Block `LatentRecurrentCore` + `<MEM>` Thought + PRM | Deep reasoning & Agentic GRPO/RLVR CI |
| `adhara25_sandbox` | `12L` (`10` DeltaNet / `2` Sparse GQA) | `768` | `121.2M` Dense + `SemanticHead` + Context-Dropout | Single RTX 3060 12GB (`128K` in `2.27 GiB` VRAM) |
| **`adhara25_0.5b`** | **`24L` (`21` DeltaNet / `3` Sparse GQA)** | **`1280`** | **Dense + Learned NSA++ + Latent Core + PRM + `<MEM>`** | **500M dense seed (`32K → 128K+` native)** |
| **`adhara25_1.5b_moe`** | **`24L` (`21` DeltaNet / `3` Sparse GQA)** | **`1024`** | **Shared + `8×` Top-2 MoE (~1.5B total / ~450M active) + Full Reasoning** | **Frontier sparse MoE seed (ready for 4-stage growth & FSDP)** |

```bash
# Run Adhara2.5 3-stage training CLI (supports --fsdp and --compile)
python -m neural.trainer --stage pretrain --preset adhara25_0.5b --corpus corpora/train.jsonl --soul-dir souls/adhara25_0.5b
python -m neural.trainer --stage coconut  --soul-dir souls/adhara25_0.5b --corpus corpora/train.jsonl
python -m neural.trainer --stage grpo     --soul-dir souls/adhara25_0.5b

# Benchmark 2K -> 128K NIAH, no-context DeltaNet overwrite & SemanticHead isotropy
python scripts/bench_adhara25.py --device auto
python scripts/eval_adhara25_longctx.py --soul-dir souls/adhara25_sandbox --device auto
```

---

## Corpus Recipe, Training & Pure-Neural Evaluation

For split pretraining runs, `--steps` counts additional steps and `--schedule-steps` specifies the global learning rate horizon. Set the horizon on the first run and resume with the same rate settings and world size. Use a separate directory for serving, since updated inference weights start a fresh optimizer.

Large third-party corpora are **not** bundled in Git. All original seed sets, 459 SimPO preference pairs, 18 bilingual counterfactual recall scenarios, 64 sleep probes, and the reproducible corpus builder live under `config/` and `scripts/`:

```bash
# 1. Build reproducible 70% ZH / 25% EN / 5% multilingual corpus (use --smoke for offline dry-run)
pip install modelscope pyarrow httpx
python scripts/build_corpus.py --scale large --workers 10 --gzip

# 2. Launch automated 3-stage pipeline (Stage 1 pretrain -> Stage 2 4K + recall loss -> Stage 3 SimPO)
MODEL_PRESET=1b ADHARA_CORPORA_DIR=./corpora bash scripts/train_a800.sh
# Or RTX 4090:      bash scripts/train_4090.sh
# Or Ascend 910A/B: bash scripts/prep_ascend.sh && MODEL_PRESET=mid bash scripts/train_ascend.sh

# 3. Pure-neural benchmarks (strictly bypasses server history and evidence ledger)
python -m neural.eval_recall --soul-dir souls/Adhara2-0.3B --device auto --pairs 36 --seed 42
python -m neural.eval_lifetime --soul-dir souls/Adhara2-0.3B --device auto --pairs 12 --seed 42

# 4. Package clean weights for Hugging Face / ModelScope (strips private users/ and caches)
python scripts/export_model_release.py \
  --soul-dir souls/Adhara2-0.3B \
  --out-dir dist/Adhara2-0.3B \
  --hf-repo hoilai-ltd/Adhara2-0.3B
```

---

## Core API Endpoints

- **Chat & Streaming**: `POST /api/chat`, `POST /api/chat/stream`, `WS /ws`, OpenAI-compatible `GET /v1/models` & `POST /v1/chat/completions` (`model: "adhara"`).
- **Live Memory & Feedback**: `POST /api/memory/compile`, `POST /api/memory/inject`, `POST /api/feedback`, `POST /api/feed`, `POST /api/sleep` (guarded sleep with SimPO + optional `train_experts_only`).
- **Self-Growth & Continual Learning**: `POST /api/brain/{grow,prune}`, `POST /api/learning/{status,lookup,teach,next,prefer,grow_expert}`, `POST /api/learning/lab/{start,advance,cancel}`.
- **Multi-Tenant Safety & Telemetry**: `GET /api/security/status`, `GET/DELETE /api/users/{user_id}/memory`, `GET /api/brain/telemetry`, `GET /api/overview`.

> **Security Note**: Run at most one writer process per `--soul-dir`, and place authentication in front of write endpoints (`/api/learning/*`, `/api/sleep`, `/api/brain/*`) before exposing a deployment publicly.

---

## Running the Test Suite

```bash
python -B -m pytest -q -p no:cacheprovider tests
```

All **153 tests** cover the AST anti-LLM/anti-hardcoding firewall, ByteBPE zero-`<UNK>` round-trips, Titans BOS document isolation, counterfactual recall gradients, evidence/lab/guarded-sleep rollback, progressive micro-experts, `Adhara2.5` Chunkwise Gated DeltaNet & Learned NSA++ block-sparse attention, Nyström Sketch-ONSP, GICSB v2 zero-text cross-gen hot-plug transfer, Full-Block Latent Recursion + Coconut `<MEM>` + PRM search, multi-turn Agentic RLVR/GRPO, and 6× 4-stage zero-forgetting developmental growth.

---

## Community Roadmap: Toward a `≤ 8B` Local Self-Growing Brain

Our north star is a **local-first `≤ 8B` self-growing brain** that any individual can host on consumer hardware and evolve over months of real interaction via isolated micro-experts, dreaming RLVR, and guarded sleep (see full architecture roadmap in [docs/ADHARA_FRONTIER_ROADMAP.md](docs/ADHARA_FRONTIER_ROADMAP.md)):

- [x] **Adhara 2 (`v2`, preserved on `release/adhara2`)**: Titans live fast weights, counterfactual no-context recall, guarded 64-probe sleep, routed `SwiGLUMicroExpert` growth, self-embedded semantic ledger, personalized SimPO sleep, CUDA + Ascend NPU DDP.
- [x] **`hoilai-ltd/Adhara2-0.3B` Public Checkpoint & Code Release** (`47.5k` steps / `3.11B` tokens + `459` SimPO pairs; `eval_recall` `history_only = 79.17%`, `memory_only = 50.00%`; `eval_lifetime` post-sleep `retained 33.33% → 66.67%` persisting across reload — see [MODEL_CARD.md](MODEL_CARD.md)).
- [x] **Adhara 2.5 (`v2.5` on `main`)**: 7:1 $O(L)$ Chunkwise Gated DeltaNet + Learned NSA++ Block-Sparse GQA + Sparse MoE, Full-Block Latent Recursion + Coconut `<MEM>` + PRM Search + Multi-Turn Agentic RLVR/GRPO, Nyström Sketch-ONSP, 6× 4-Stage Developmental Growth, GICSB v2 Zero-Text Cross-Gen Hot-Plug ABI, 3-Stage CLI & Native PyTorch `--fsdp`.
- [ ] **Open Community Scaling Goals** (contributions & compute grants welcome — see [CONTRIBUTING.md](CONTRIBUTING.md)):
  - Pretrain **`Adhara2.5-0.5B`** & **`Adhara2.5-1.5B-A0.45B MoE`** long-context + deep-reasoning checkpoints on multi-GPU clusters (FSDP + 3-stage `pretrain → coconut → grpo`).
  - Scale toward `Adhara3` native early-fusion multimodal + JEPA causal world-state pretraining and quantized slow backbone + full-precision active fast weights/micro-experts.

---

## License & Citation

Released under the **[Apache License 2.0](LICENSE)** for both code and official model weights.

```bibtex
@software{hoilai_adhara2_2026,
  title   = {Adhara2: A From-Scratch, Self-Growing, Live-Weight Neural Brain},
  author  = {HoiLai (hoilai-ltd) and Adhara2 Contributors},
  year    = {2026},
  license = {Apache-2.0},
  url     = {https://github.com/umr-xiaomai/Adhara}
}
```
