---
license: apache-2.0
language:
  - zh
  - en
pipeline_tag: text-generation
library_name: pytorch
tags:
  - adhara
  - adhara2
  - hoilai
  - continual-learning
  - self-growing
  - dynamic-memory
  - titans
  - micro-experts
  - from-scratch
  - pytorch
---

# Adhara2-0.3B: When Training Ends, Growth Begins

**`hoilai-ltd/Adhara2-0.3B`** is the first open-weight checkpoint of **HoiLai [`Adhara2`](https://huggingface.co/hoilai-ltd)** — an open-source, **100% from-scratch, self-growing, live-weight neural brain architecture** built with **zero pretrained LLM weights** and **zero third-party LLM frameworks**.

> **When Training Ends, Growth Begins.**
> Instead of shipping frozen weights that simulate memory through giant prompts or external RAG databases, Adhara2 updates VRAM-resident fast weights online during conversation, grows lossless depth/FFN width and zero-forgetting routed micro-experts on demand, and consolidates user feedback through atomically guarded sleep cycles.

Alongside HoiLai's physical world-state vision branch ([`Adhara2-WSV-Pulsar-12B`](https://huggingface.co/hoilai-ltd/Adhara2-WSV-Pulsar-12B) & [`Adhara2-WSV-Horizon-27B-Preview`](https://huggingface.co/hoilai-ltd/Adhara2-WSV-Horizon-27B-Preview)), this release packages **both the complete standalone pure-PyTorch codebase (`neural/`, `config/`, `scripts/`, `tests/`) and the clean exported `BF16` weights (`soul.pt`, `config.json`, `tokenizer.json`, `meta.json`)** so you can clone, verify, serve, and grow the network in one place.

- **Organization**: [HoiLai (`hoilai-ltd`)](https://huggingface.co/hoilai-ltd)
- **GitHub Source Code**: [`umr-xiaomai/Adhara2`](https://github.com/umr-xiaomai/Adhara2)
- **Hugging Face Weights & Bundle**: [`hoilai-ltd/Adhara2-0.3B`](https://huggingface.co/hoilai-ltd/Adhara2-0.3B)
- **License**: [Apache-2.0](LICENSE) (both source code and weights)
- **Live Space Kit**: Ready-to-deploy Docker Space template in [`deploy/hf_space/`](deploy/hf_space/)

---

## Architecture & Self-Growth Mechanisms

```text
User Turn ──► Write Admission Gate (anti-poisoning + per-user trust score)
                    │
                    ▼
          Evidence Ledger (exact contract + self-embedded semantic lookup + ambiguity abstain)
                    │
                    ▼
   AdharaNeuralBrain (100% scratch PyTorch: ByteBPE 32K + 3:1 Local-4K / Global-YaRN GQA)
     ├── Titans Live Fast Weights (online surprise-gated updates anchored to W_init, O(1) VRAM)
     ├── Structural Neurogenesis (lossless layer depth, FFN widening, grow/prune memory banks)
     └── Routed SwiGLU Micro-Experts (zero-init residual growth, freeze backbone & old experts)
                    │
                    ▼
     Autonomous <MEM> / <AI> Routing + Implicit Dissatisfaction Detection
                    │
                    ▼
     Guarded Sleep Consolidation (replay + reference-free SimPO + train_experts_only)
     └── 64 bilingual regression probes (slow & live paths) ──► atomic rollback on >0.05 nats drift
```

Core capabilities built purely in native PyTorch (enforced via static AST firewall tests in `tests/test_neural_brain.py` forbidding `transformers`, `huggingface_hub`, `tiktoken`, `jieba`, `vllm`, `ollama`, `sqlite3`, and hardcoded reply strings inside `neural/`):

1. **Zero-Pretrained Hybrid Backbone**: UTF-8 byte-level `ByteBPE` (`32,768` vocab, zero `<UNK>`), 20-layer `3:1` Local-4K Sliding Window / Global YaRN GQA (`rope_theta = 500000.0`), 16D continuous unlabeled latent state, and single-model logit routing between internal `<MEM>` thought and direct `<AI>` output.
2. **VRAM-Resident Titans Fast Weights (`neural/memory_layer.py`)**: Each block pairs read-only slow priors `(W1_init, W2_init)` with per-user live fast weights `(live_W1, live_W2)` and surprise momentum `(live_S1, live_S2)`, updated online with trust-region clamping and `<BOS>` document-boundary isolation.
3. **Zero-Forgetting Structural Growth (`neural/model.py`)**:
   - `grow_micro_experts()` attaches low-rank gated `SwiGLUMicroExpert` modules with zero-initialized output projections (bit-identical output at creation) and Top-2 cosine routing over Adhara2's own final-layer mean-pooled sentence embeddings; `train_experts_only=True` freezes the slow backbone and prior experts while specializing new experts.
   - `grow_backbone_layers()`, `widen_ffn()`, and `grow_memory_banks()` / `prune_memory_banks()` provide function-preserving capacity expansion and dynamic bank allocation without full retraining.
4. **Evidence Ledger & 64-Probe Guarded Sleep (`neural/evidence.py`, `neural/sleep_guard.py`)**: Per-user atomic JSON ledger (exact contract, hybrid self-embedded semantic lookup, ambiguity abstention, `as_of` snapshots) and full CPU-snapshot atomic sleep guard validating both `slow` and `live` paths across 64 bilingual probes before committing slow-weight or micro-expert updates.

---

## Model Specifications

| Property | Value |
| --- | --- |
| **Preset** | `mid` (`neural/config.py`) |
| **Total Live Parameters** | **`363.37M`** (`342.40M` slow weights + `20.97M` VRAM-resident Titans fast weights) |
| **Release Weight Format** | `BF16` (`soul.pt`, `format_version: 4`, live fast weights reset to trained priors) |
| **Architecture** | 20 layers (`15` Local-4K Sliding Window + `5` Global YaRN, `rope_theta = 500000`) |
| **Hidden / FFN Dim** | `d_model = 1024`, `ffn_hidden = 2880` (`SwiGLU` + optional routed `SwiGLUMicroExpert`) |
| **Attention Heads (GQA 4:1)** | `16` Query heads / `4` KV heads (`head_dim = 64`) |
| **Latent State** | `16D` unlabeled continuous latent vector (AdaLN modulated) |
| **Tokenizer** | From-scratch UTF-8 byte-level `ByteBPE` (`32,768` vocab, `0 <UNK>`, 8 structural tokens) |
| **KV-Cache Footprint (BF16)** | `0.68 GB` @ 128K · `5.06 GB` @ 1M · `10.06 GB` @ 2M |
| **Serving Footprint** | `~1.1–1.4 GB` VRAM (`BF16`) or runnable directly on CPU (`FP32` upcast on load) |

---

## Training Summary

Trained **100% from random initialization** with zero pretrained weights or teacher distillation checkpoints:

| Stage | Objective | Observed Execution & Metrics |
| --- | --- | --- |
| **Stage 1** | Bilingual Fluency & Multi-Turn Dialogue | `34,000` steps (`2,228,224,000` tokens / `~2.23B`, `70% ZH / 25% EN / 5% other`), Best `val_loss = 1.5316` (`last = 1.5308`) |
| **Stage 2** | 4K Context, `<MEM>` Thinking & Counterfactual Recall | `+13,500` steps (`47,500` cumulative / `3,112,960,000` tokens `~3.11B`), `1,686` recall episodes (`last_recall_loss = 1.3591`), Best `val_loss = 1.5370` (`last = 1.5366`) |
| **Stage 3 (SimPO)** | Honesty & Anti-Template Alignment | Reference-free SimPO across **`459`** logic/honesty preference pairs (`config/preference_logic_pairs.jsonl`, `2 epochs`): preference margin **`-1.0240 → +5.3744`** (`100.0%` post-alignment pair win rate) |
| **Compute Hardware** | `2× Huawei Ascend 910A (32 GB)` | CANN 8.0 + PyTorch 2.1 + HCCL DDP (`FP16`, `grad-ckpt`, zero NaN/overflow) |

---

## Pure-Neural Benchmarks (Observed Results)

Both evaluation CLIs **strictly bypass the server conversation buffer and the Evidence Ledger** so they measure only what the neural network weights themselves read, retain, resist, correct, and consolidate after sleep. Raw JSON outputs are included directly in this repository (`eval_recall.json` and `eval_lifetime.json`).

### 1. Counterfactual Recall (`python -m neural.eval_recall --soul-dir . --pairs 36 --seed 42 --device cuda:0`)

Measured across `36` paired cases (`72` scored instances covering `direct`, `distractor`, and `correction` splits, with 24-token greedy generation enabled):

| Condition | Accuracy | Paired Flip Rate | Mean Log-Prob Delta vs Baseline | Generation Exact Match |
| --- | ---: | ---: | ---: | ---: |
| `baseline` (no write, no history) | `50.00%` | `0.00%` | `0.0000` | `0.00%` |
| `history_only` (prompt history, frozen memory) | **`79.17%`** | **`58.33%`** | **`+1.9351`** | `0.00%` |
| `memory_only` (source removed, un-slept fast weights) | `50.00%` | `0.00%` | `-0.0006` | `0.00%` |
| `both` (prompt history + live fast weights) | **`79.17%`** | **`58.33%`** | **`+1.9339`** | `0.00%` |

Breakdown by scenario kind (`history_only` / `both`):
- **Stage 3 (released checkpoint, generation enabled)**: `direct = 87.50%`, `distractor = 87.50%`, `correction = 62.50%`.
- **Stage 2 pre-SimPO checkpoint (`--no-generation`, 36 pairs)**: `history_only = 86.11%` (`paired_flip = 72.22%`, `direct = 87.50%`, `distractor = 95.83%`, `correction = 75.00%`, `memory_only = 50.00%`).

### 2. 6-Stage Pure-Neural Lifetime Diagnosis (`python -m neural.eval_lifetime --soul-dir . --pairs 12 --seed 42 --device cuda:0`)

Measured across `12` counterfactual pairs (`36` probes total across `retained`, `corrected`, and `unwritten` negative controls) with live writes, `4` distractor writes, explicit corrections, raw sleep replay (`8` steps), and full disk reload (`save_soul` → `load_soul`):

| Stage | Retained Accuracy (Mean Margin) | Corrected Accuracy (Mean Margin) | Unwritten Control (Mean Margin) |
| --- | ---: | ---: | ---: |
| `baseline` | `33.33%` (`-0.9380`) | `41.67%` (`-0.0992`) | `50.00%` (`-0.6708`) |
| `after_write` | `33.33%` (`-0.8990`) | `41.67%` (`-0.0668`) | `50.00%` (`-0.6385`) |
| `after_interference` | `33.33%` (`-0.9007`) | `41.67%` (`-0.0658`) | `50.00%` (`-0.6386`) |
| `after_correction` | `33.33%` (`-0.9133`) | `58.33%` (`+0.0748`) | `50.00%` (`-0.6317`) |
| **`after_sleep`** | **`66.67%` (`+0.0536`)** | `25.00%` (`-0.3163`) | `41.67%` (`-0.3939`) |
| **`after_reload`** | **`66.67%` (`+0.0536`)** | `25.00%` (`-0.3163`) | `41.67%` (`-0.3939`) |

Key empirical takeaway:
- Without conversation history or sleep consolidation, raw `0.3B` fast weights alone (`memory_only` and `after_write`) remain near the `50%` chance baseline on these held-out 36-pair counterfactual probes.
- Running the **sleep consolidation cycle lifts `retained` accuracy from `33.33%` to `66.67%`** (flipping mean log-probability margin from `-0.9380` to `+0.0536`), and that improvement persists identically after saving and reloading the checkpoint (`after_reload = 66.67%`).

---

## Quickstart (Code + Weights in One Clone)

```bash
# 1. Clone the complete repository (weights + pure-PyTorch codebase)
git clone https://huggingface.co/hoilai-ltd/Adhara2-0.3B
cd Adhara2-0.3B

# 2. Install runtime dependencies
#    GPU (match your CUDA version):
pip install -r requirements-gpu.txt
#    Or CPU-only:
# pip install torch --index-url https://download.pytorch.org/whl/cpu
# pip install -r requirements-dev.txt

# 3. Verify the full self-growth engine & AST firewall (125 tests)
python -B -m pytest -q -p no:cacheprovider tests

# 4. Launch the resident live neural brain server
python -m neural.serve \
  --soul-dir . \
  --host 127.0.0.1 --port 8766 \
  --device auto --dtype auto \
  --online-memory-steps 3 --auto-sleep-every 64 --auto-save-every 16 \
  --openwebui-upstream ""
```

Open `http://127.0.0.1:8766/chat` to chat and teach facts, `http://127.0.0.1:8766/brain` to watch per-layer live fast-weight norms and 16D latent evolution, or test structural self-growth via API:

```bash
# Grow a zero-forgetting micro-expert on top of frozen slow weights
curl -X POST http://127.0.0.1:8766/api/learning/grow_expert \
  -H "Content-Type: application/json" \
  -d '{"label": "personal-style", "rank": 8, "seed_text": "short candid replies without lecturing"}'

# Run guarded sleep specializing only active micro-experts (atomic rollback on >0.05 nats drift)
curl -X POST http://127.0.0.1:8766/api/sleep \
  -H "Content-Type: application/json" \
  -d '{"train_experts_only": true}'
```

---

## Honest Limitations & Roadmap

- **Intended Use**: Continual-learning architecture research, live fast-weight / guarded-sleep experimentation, zero-external-LLM personal assistant prototyping, and zero-forgetting `SwiGLUMicroExpert` testing.
- **Honest Limitations**:
  - At `363.37M` total live parameters and `~3.11B` cumulative pretraining tokens, **`Adhara2-0.3B` is a compact research preview**, not a substitute for `7B–700B` frontier models on broad trivia, complex coding, or deep multi-step reasoning.
  - Pure-weight zero-context single-turn `memory_only` recall prior to sleep sits at `50.0%` (`0.0%` strict 24-token exact-match generation), and `corrected` accuracy after standalone replay in `eval_lifetime` drops to `25.0%`. In live deployment (`neural.serve`), persistent cross-session recall relies on combining online fast weights, per-user Evidence Ledger resolution (`auto`), guarded sleep consolidation (`33.3% → 66.7%`), and dedicated micro-experts.
  - Bilingual fluency favors Chinese (`70%` corpus mix) followed by English (`25%`).
- **Roadmap**: Scale the exact same zero-pretrained self-growing architecture to **`Adhara2-1B → 4B → 8B`** dense backbones (`neural/config.py` presets & `scripts/train_a800.sh` already included) with FSDP2/ZeRO-3 and 128K context parallelism.
- **Deployment Security**: Place authentication in front of mutation endpoints (`/api/learning/*`, `/api/sleep`, `/api/brain/*`) before exposing a live instance to untrusted networks.

---

## Citation

```bibtex
@misc{hoilai_adhara2_0_3b_2026,
  title   = {Adhara2-0.3B: When Training Ends, Growth Begins},
  author  = {HoiLai (hoilai-ltd) and Adhara2 Contributors},
  year    = {2026},
  license = {Apache-2.0},
  url     = {https://huggingface.co/hoilai-ltd/Adhara2-0.3B}
}
```
