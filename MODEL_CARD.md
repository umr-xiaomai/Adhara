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
  - titans
  - continual-learning
  - from-scratch
  - dynamic-memory
  - self-growing
  - pytorch
---

# HoiLai `Adhara2-363M-Preview`

**`hoilai-ltd/Adhara2-363M-Preview`** is the first public checkpoint of **Adhara2 Live Neural Brain** by **HoiLai (`hoilai-ltd`)** — a **100% from-scratch, self-growing, live-weight neural brain** trained with **zero pretrained LLM weights** and **zero third-party LLM frameworks**.

Alongside HoiLai's physical world-state vision models ([`Adhara2-WSV-Pulsar-12B`](https://huggingface.co/hoilai-ltd/Adhara2-WSV-Pulsar-12B) and [`Adhara2-WSV-Horizon-27B-Preview`](https://huggingface.co/hoilai-ltd/Adhara2-WSV-Horizon-27B-Preview)), `Adhara2-363M-Preview` demonstrates an end-to-end continual-learning neural architecture combining:
- **Titans-style VRAM-resident fast weights** updated online during conversation (anchored to slow priors to prevent collapse),
- **Differentiable counterfactual no-context recall training**,
- **Per-user evidence ledger & 64-probe guarded sleep consolidation** (atomic rollback on regression), and
- **Progressive routing micro-experts (`SwiGLUMicroExpert`)** that can be grown and specialized while freezing the slow backbone and prior experts.

- **Organization**: [HoiLai (`hoilai-ltd`)](https://huggingface.co/hoilai-ltd)
- **Source Code**: [GitHub Repository](https://github.com/hoilai-ltd/Adhara2)
- **Live Interactive Demo**: Hugging Face Space *(deployable from `deploy/hf_space/`)*
- **License**: [Apache-2.0](LICENSE) (both code and weights)

---

## Model Specifications

| Property | Value |
| --- | --- |
| **Preset** | `mid` (`neural/config.py`) |
| **Total Live Parameters** | **`362.65M`** (`341.68M` slow weights + `20.97M` VRAM-resident Titans fast weights) |
| **Architecture** | 20 layers (`15` Local-4K Sliding Window + `5` Global YaRN, `rope_theta=500000`) |
| **Hidden / FFN Dim** | `d_model = 1024`, `ffn_hidden = 2880` (SwiGLU + optional routed `SwiGLUMicroExpert`) |
| **Attention Heads (GQA 4:1)** | `16` Query heads / `4` KV heads (`head_dim = 64`) |
| **Latent State** | `16D` unlabeled continuous latent vector (AdaLN modulated, updated via `memory_surprise`) |
| **Tokenizer** | From-scratch UTF-8 byte-level `ByteBPE` (`32,768` vocab, `0 <UNK>`, 8 structural tokens `<PAD>`..`<SEP>`) |
| **Autonomous Thinking** | Single-model logit routing between `<MEM>` (internal thought) and `<AI>` (direct reply) |
| **KV-Cache Footprint (BF16)** | `0.68 GB` @ 128K · `5.06 GB` @ 1M · `10.06 GB` @ 2M |
| **Inference Footprint** | `~1.1–1.4 GB` VRAM (BF16/FP16) or runnable directly on CPU (FP32) |

---

## Training Summary

Trained 100% from random initialization with zero pretrained weights or teacher distillation checkpoints:

| Stage | Objective | Details |
| --- | --- | --- |
| **Stage 1** | Bilingual Fluency & Multi-Turn Dialogue | Bilingual corpus (`70% ZH / 25% EN / 5% multilingual`), `46,000` steps (`~3.01B` tokens) |
| **Stage 2** | Logic, `<MEM>` Thinking & Counterfactual Recall | Street-smart & long-dialogue corpus + differentiable no-context recall loss (`recall_every=16`), `20,000` steps (`~1.31B` tokens) |
| **Stage 3** | Honesty & Anti-Template Alignment | Reference-free SimPO/ORPO on 409 logic/honesty preference pairs (`config/preference_logic_pairs.jsonl`) |
| **Hardware** | `2× Huawei Ascend 910A (32 GB)` | CANN 8.0 + PyTorch 2.1 + HCCL DDP, FP16 (`~18,200 tok/s`, zero NaN/overflow) |

---

## Pure-Neural Benchmarks *(Release Checklist — Fill on Dec 16)*

Both CLI evaluations **strictly bypass the server history buffer and evidence ledger** so they measure only what the neural weights themselves write, retain, resist, correct, and consolidate.

### 1. Pretraining / Stage Metrics
- **Stage 1 Best `val_loss`**: `[TBD · fill after Dec 16 completion]`
- **Stage 2 Best `val_loss`**: `[TBD · fill after Dec 16 completion]`
- **Stage 3 SimPO Margin**: `[TBD · fill after Dec 16 completion]`

### 2. Counterfactual No-Context Recall (`python -m neural.eval_recall --pairs 12 --seed 42`)

| Condition | Accuracy | Paired Flip Rate | Mean Log-Prob Margin |
| --- | ---: | ---: | ---: |
| `baseline` (no write, no history) | `[TBD]` | `[TBD]` | `[TBD]` |
| `history_only` (prompt history, frozen memory) | `[TBD]` | `[TBD]` | `[TBD]` |
| **`memory_only` (source removed, weights only)** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** |
| `both` (history + live fast weights) | `[TBD]` | `[TBD]` | `[TBD]` |

### 3. 6-Stage Pure-Neural Lifetime Diagnosis (`python -m neural.eval_lifetime --pairs 6 --seed 42 --no-generation`)

| Stage | Retained Accuracy | Corrected Accuracy | Unwritten Control |
| --- | ---: | ---: | ---: |
| `baseline` | `[TBD]` | `[TBD]` | `[TBD]` |
| `after_write` | `[TBD]` | `[TBD]` | `[TBD]` |
| `after_interference` | `[TBD]` | `[TBD]` | `[TBD]` |
| `after_correction` | `[TBD]` | `[TBD]` | `[TBD]` |
| `after_sleep` | `[TBD]` | `[TBD]` | `[TBD]` |
| `after_reload` | `[TBD]` | `[TBD]` | `[TBD]` |

---

## Quickstart Usage

```bash
git clone https://github.com/hoilai-ltd/Adhara2.git
cd Adhara2
pip install -r requirements-gpu.txt  # or CPU PyTorch + requirements.txt

# Place downloaded files (soul.pt, config.json, tokenizer.json, meta.json, sleep_anchors.jsonl)
# inside souls/Adhara2-363M-Preview/ and launch:
python -m neural.serve \
  --soul-dir souls/Adhara2-363M-Preview \
  --host 127.0.0.1 --port 8766 \
  --device auto --dtype auto \
  --online-memory-steps 3 --auto-sleep-every 64 --auto-save-every 16 \
  --openwebui-upstream ""
```

Open `http://127.0.0.1:8766/chat` to chat, teach facts, inspect live fast-weight telemetry at `/brain`, or grow a dedicated micro-expert via API:

```bash
# Grow a zero-forgetting micro-expert on top of frozen slow weights
curl -X POST http://127.0.0.1:8766/api/learning/grow_expert \
  -H "Content-Type: application/json" \
  -d '{"label": "personal-style", "rank": 8, "seed_text": "short candid replies without lecturing"}'

# Run guarded sleep specializing only active micro-experts (rolls back automatically on drift)
curl -X POST http://127.0.0.1:8766/api/sleep \
  -H "Content-Type: application/json" \
  -d '{"train_experts_only": true}'
```

---

## Intended Use & Honest Limitations

- **Intended Use**: Continual-learning research, live-weight memory experimentation, local personal AI companion prototypes, and testing zero-forgetting micro-expert self-growth.
- **Honest Limitations**:
  - At `363M` total parameters and `~4.3B` training tokens, this preview checkpoint is **not** designed to compete with `7B–700B` frontier LLMs on world-encyclopedia trivia, competitive coding, or complex multi-step math.
  - Conversational fluency and factual memory improve as you interactively correct it, supply evidence, and run guarded sleep cycles; however, raw single-turn reasoning remains bounded by the `363M` backbone capacity.
  - Our community roadmap scales the same self-growing Adhara2 architecture to **`Adhara2-1B → 4B → 8B`** dense backbones.
- **Safety Notice**: Put authentication in front of write endpoints (`/api/learning/*`, `/api/sleep`, `/api/brain/*`) before deploying publicly.

---

## Citation

```bibtex
@misc{hoilai_adhara2_363m_preview_2026,
  title   = {Adhara2-363M-Preview: A From-Scratch, Self-Growing, Live-Weight Neural Brain},
  author  = {HoiLai (hoilai-ltd) and Adhara2 Contributors},
  year    = {2026},
  license = {Apache-2.0},
  url     = {https://huggingface.co/hoilai-ltd/Adhara2-363M-Preview}
}
```
