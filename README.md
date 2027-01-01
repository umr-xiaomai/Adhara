# Adhara Model Open Source

[中文文档](README_ZH.md) · [Architecture & Empirical Ledger](ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md)

Official open-source repository of the **Adhara** continual-learning model family by Xi'an Hoilai Technology Co., Ltd. (StarLifeAI / Adhara Lab), released under **Apache-2.0**.

This repository hosts our continual-learning model architectures, training pipelines, CUDA/Triton kernels, serving stack, and reproducible verification suites—spanning native from-scratch foundation models and open-weight plug-in adaptation packages.

---

## Model Families & Architectures

| Line | Codebase | Status | Overview |
|---|---|---|---|
| **Native `Adhara-SRG`** *(Self-Routing Graph · **`Adhara3.1`** System-1 Brain)* | [`adhara_core/`](adhara_core/) | **Active Flagship** | Pure-PyTorch layerless self-routing architecture trained from scratch with zero external LLM, tokenizer, or database dependencies. Powers **`Adhara3.1`** (`StarLife-WSV + JEPA + Adhara-SRG` dual-layer world brain), unifying dynamic-depth sequence mixing (`LatentAttnOp` + Gated DeltaNet over `SharedLatentKV`), `PagedUnitPool` with live Subspace Split Expansion (SSE) and INT8 page freezing, dual-track `SRGEpisodicMemoryBank` (entity-ID slots + shallow visual prototypes + text spans), SM89 Triton/FLA kernels, `80 ms` full-duplex (`DuplexBridge` + zero-init `WorldStateFrameBridge` + `RawAudioFrameBridge`), and elastic multi-GPU 24h resume. Presets include `adhara3.1_0.5b` / `adhara3_0.5b` (`srg_v4_0.5b`) and `srg_v4_1.5b`. |
| **Plug-in `Adhara-EM`** *(Episodic Memory Package)* | [`adhara_em/`](adhara_em/) | **Mature Open Releases** | Lightweight (`22–34 MiB`) modular continual adaptation packages (`SharedPagedMemoryBank`, user-only `EMOnlineWriteHead`, zero-initialized `ResidualBifurcationAdapter`) grafted onto frozen open-weight MoE / CausalLM / VLM backbones via [`adhara_em/backbones/`](adhara_em/backbones/) and [`config/em_presets/`](config/em_presets/). Its verified dual-gate verbatim episodic memory mechanism has been natively absorbed into `Adhara-SRG` (`SRGEpisodicMemoryBank`). |

---

## Open-Weight Releases & Technical Reports

Verified open-weight distributions (with `trust_remote_code=True` auto-mount on full repos and `-BrainPack` adapter-only companion repos) are published on Hugging Face and ModelScope under **Apache-2.0**:

| Release | Specification & Package SHA-256 | Hugging Face | ModelScope |
|---|---|---|---|
| **`Adhara3-EM-35B-A3B-Qwen4`** *(Full Auto-Mount)* | Frozen `Qwen4-35B-A3B-FP8` + `22.1 MiB` V3.5-ACL `B42` (`82798643…`) | [hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4](https://huggingface.co/hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4) | [Hoilai/Adhara3-EM-35B-A3B-Qwen4](https://modelscope.cn/models/Hoilai/Adhara3-EM-35B-A3B-Qwen4) |
| **`Adhara3-EM-35B-A3B-Qwen4-BrainPack`** *(22.1 MiB)* | Plug-in continual adaptation package for local `Qwen4-35B-A3B-FP8` | [hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4-BrainPack](https://huggingface.co/hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4-BrainPack) | [Hoilai/Adhara3-EM-35B-A3B-Qwen4-BrainPack](https://modelscope.cn/models/Hoilai/Adhara3-EM-35B-A3B-Qwen4-BrainPack) |
| **`Adhara3-EM-4B-Qwen3.5`** *(Full Auto-Mount, ~8 GiB BF16)* | Stage-1 BF16 `Qwen3.5-4B` (297/297 vision intact) + `33.9 MiB` 2K-slot hybrid package: live **V4.4** (`fdec3f0f…`, `0.00%` query false-write) & sealed paper **V4.3** (`91673697…`) in git history | [hoilai-ltd/Adhara3-EM-4B-Qwen3.5](https://huggingface.co/hoilai-ltd/Adhara3-EM-4B-Qwen3.5) | [Hoilai/Adhara3-EM-4B-Qwen3.5](https://modelscope.cn/models/Hoilai/Adhara3-EM-4B-Qwen3.5) |
| **`Adhara3-EM-4B-Qwen3.5-BrainPack`** *(33.9 MiB + LoRA)* | Plug-in continual adaptation package + Stage-1 Identity LoRA & deterministic `merge4.py` for local `Qwen3.5-4B` | [hoilai-ltd/Adhara3-EM-4B-Qwen3.5-BrainPack](https://huggingface.co/hoilai-ltd/Adhara3-EM-4B-Qwen3.5-BrainPack) | [Hoilai/Adhara3-EM-4B-Qwen3.5-BrainPack](https://modelscope.cn/models/Hoilai/Adhara3-EM-4B-Qwen3.5-BrainPack) |
| **`Adhara3-0.5B` / `Adhara3.1`** *(Native `Adhara-SRG` · `WSV + JEPA + SRG`)* | `480.36M → 791.86M` layerless self-routing core (`adhara3.1_0.5b` / `adhara3_0.5b`: `4+6+4` sandwich, `Block AttnRes`, `MTP`, dual-track `SRGEpisodicMemoryBank`, `80 ms` full-duplex + `WorldStateFrameBridge` for `StarLife-WSV` / `V-JEPA 2` System-0 coupling) | *In pretraining pipeline* | *In pretraining pipeline* |

**Accompanying Technical Reports**:
- *Adhara-EM: A Plug-in Continual Adaptation Package for Frozen Large Language Models* (Preprints.org, 2026)
- *Adhara-SRG: A Layerless Self-Routing World-Brain Architecture for Dynamic Computation, Live Expansion, and Deterministic Physical Grounding* (Working Draft, 2026)

---

## Quick Start

### 1. Local Setup & Verification

Install PyTorch for your device first (Python 3.11+ recommended):

```bash
python -m pip install -r requirements-dev.txt
python -B -m pytest -q -p no:cacheprovider tests
python scripts/verify_audit.py --preset tiny
```

### 2. Native `Adhara-SRG` Training Lifecycle

`scripts/train_srg.py --stage` supports six stages: `all | pretrain | sft | meta | episodic | duplex`.

```bash
# Quick end-to-end smoke run (pretraining + online writer meta-training)
python scripts/train_srg.py --preset tiny --corpus corpus.txt --out-dir work/model --stage all --steps 40 --meta-steps 8 --grad-ckpt

# Stage 1: From-scratch pretraining (supports WSD LR, DDP / FSDP Zero2/3, live SSE growth)
python scripts/train_srg.py --preset tiny --corpus corpus.txt --stage pretrain --out-dir work/base

# Stage 2: Supervised Fine-Tuning (with <MEM> thinking masking, WSD LR, optional halt_head loss)
python scripts/train_srg.py --stage sft --model-dir work/base --corpus sft.jsonl --out-dir work/sft --lr-schedule wsd --halt-loss-weight 0.2

# Stage 3a: Native dual-gate verbatim episodic memory (SRGEpisodicMemoryBank, zero backbone drift)
python scripts/train_srg.py --stage episodic --model-dir work/sft --episodic-file episodes.jsonl --out-dir work/episodic

# Stage 3b: Fast-weight online slot writer meta-training (user-only turn supervision)
python scripts/train_srg.py --stage meta --model-dir work/base --meta-file episodes.jsonl --meta-steps 80 --out-dir work/adapted

# Stage 4: Dual-stream text full-duplex (80 ms floor control + TTS barge-in; reserved voice hooks)
python scripts/train_srg.py --stage duplex --model-dir work/sft --duplex-file duplex.jsonl --out-dir work/duplex --steps 200 --duplex-freeze-backbone
```

**Multi-GPU Packed Streaming & Elastic 24h Preemption Resume**:

```bash
# Pack Parquet corpora into memory-mapped uint16 shards
python -B -m scripts.pack_parquet corpus/*.parquet --tokenizer vocab.json --out work/packed

# Profile SM89 Triton / FLA throughput & VRAM on L40S
python scripts/profile_srg_l40s.py --presets adhara3.1_0.5b --backends auto pytorch --batch-size 4 --seq-len 2048

# Matched-FLOPs 4-arm LM benchmark (Dense vs. Layered MoE vs. SRG v4.4 Static vs. SRG v4.4 + Live SSE)
python scripts/bench_m2_matched_arms.py --scale m2_150m --packed-dir work/packed --out-dir work/m2 --include-ablations

# Elastic multi-GPU launch (preserves full AdamW moments across 1/2/3/4 GPUs at constant global batch)
bash scripts/launch_srg_elastic.sh
```

- Portable inference checkpoints contain `config.json`, `tokenizer.json`, and `model.pt` (`adhara_srg_v3` or `adhara_srg_v4`), with `<out-dir>.train_summary.json` written beside them.
- `online_write_trained` is recorded only after supervised writer gradients; `SRGRuntime` keeps online writes disabled when missing or false unless explicitly overridden with `--force-online-write`.
- Full streaming/recovery flags (`--resume`, `--elastic-resume`, `--max-wall-minutes`, `--expansion-steps`, `--freeze-after`, `--balance-key-budget`, `--attention-window`) are detailed in [ARCHITECTURE.md](ARCHITECTURE.md).

### 3. Serving, Guarded Updates & Full-Duplex Endpoints

```bash
# Single-prompt CLI inference (history-free by default)
python -m adhara_core.serve --model-dir work/model --prompt "Which route is open?" --no-write

# HTTP + WebSocket service with confirmed feedback, idle RetentionGuard updates, and full-duplex
python -m adhara_core.serve --model-dir work/model --checkpoint-dir work/live --retention-file guard.jsonl --serve --auto-update-interval 60

curl -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" -d '{"message":"Which route is open?"}'
curl -X POST http://127.0.0.1:8000/v1/feedback -H "Content-Type: application/json" -d '{"question":"Which route is open?","answer":"west"}'
curl -X POST http://127.0.0.1:8000/v1/update/run
```

When serving a `--stage duplex` checkpoint (`duplex_enabled=True`), `adhara_core/serve.py` additionally exposes:
- `POST /v1/duplex/tick` and `WS /ws/duplex`: Per-tick floor-control actions (`listen`, `speak`, `backchannel`, `yield`), incremental text streaming, sentence-chunked `tts_flushed` output (`SentenceChunkedTextSink`), and immediate `abort_tts` signals on user barge-in.
- Reserved voice interfaces (`AudioCodebookBridge`, encoder-free 16 kHz `RawAudioFrameBridge`, and `DuplexModalityCodec`) live in [adhara_core/duplex.py](adhara_core/duplex.py) with exact `0.0` step-0 text logit drift when disabled.

### 4. Plug-in `Adhara-EM` CLI (Frozen Open-Weight Backbones)

```bash
python scripts/gen_em_data.py --out-dir work/em_data
python scripts/train_adhara_em.py --config config/em_presets/35b_a3b_qwen4.json --mode audit
python scripts/train_adhara_em.py --config config/em_presets/4b_qwen35_1k_mem.json --mode span-router \
  --episodes work/em_data/episodes_train.jsonl --eval-episodes work/em_data/episodes_eval.jsonl \
  --feature-cache work/em_cache.pt --queue-size 0 --update-weight 0.6 --repel-weight 0.0 \
  --query-neg-weight 0.75 --self-align-weight 0.30 --sem-preserve-weight 0.20 --brain-out work/em_brain
python scripts/train_adhara_em.py --config config/em_presets/35b_a3b_qwen4.json --mode eval \
  --brain-in work/em_brain --eval-episodes work/em_data/episodes_eval.jsonl
```

Built-in presets live under [`config/em_presets/`](config/em_presets/) (`35b_a3b_qwen4.json`, `4b_qwen35_1k_mem.json`, `4b_qwen3_1k_mem.json`), with lazy `transformers` loading strictly confined to `load_hf_base()`.

---

## Core Architecture & Presets (`Adhara-SRG`)

```mermaid
flowchart TD
    IN["Input Tokens + 3D M-RoPE + Optional Duplex / World-State Bridges"] --> EMB["tok_emb x(0) & spherical routing_init r(0)"]
    EMB --> PRE["Optional Prelude FixedStageOp"]
    PRE --> LOOP

    subgraph GRAPH["Layerless Self-Routing Step (AdharaSRG._run_step)"]
        LOOP["Routing Step s = 0 .. S_act - 1 (+ StepConditioning)"] --> KV["SharedLatentKV Bus: Z(s) = W_kv RMSNorm(x)"]
        KV --> SEQ["SequenceOpPool: Top-K LatentAttnOp (p-RoPE, V-Norm) & Gated DeltaNet"]
        SEQ --> UNORM["unit_in_norm(x + dx_seq / sqrt(S_act))"]
        LOOP --> RES["ResidualCore: Shared SwiGLU"]
        UNORM --> POOL["PagedUnitPool: Paired Exclusion + Locked/Writable Quota + Triton Grouped GEMM"]
        SEQ --> RUPD["Routing Update: r(s+1) = Norm(alpha*r(s) + dr_seq + sum g_i E_i h_i)"]
        POOL --> RUPD
        SEQ --> XUPD["State Update: x(s+1) = x(s) + (dx_seq + dx_pool)/sqrt(S_act) + dx_res"]
        POOL --> XUPD
        RES --> XUPD
    end

    XUPD --> CODA["StepAttnRes + Optional Coda + LM Head (+ MTP / MoR / DuplexAction)"]

    subgraph LIFE["Unified Continual Learning & Live Capacity Growth"]
        MEM["SRGEpisodicMemoryBank: Dual write/update Gates + IDF Hybrid Rerank (1K+ Slots)"] -.->|"Prefix / Native Memory"| CODA
        USER["User-Only Turn (Replies Excluded)"] --> WRITE["OnlineSlotWriteHead (End-Conditioned + m=0 Sink)"]
        WRITE -->|"Capped Delta (V, E, k)"| POOL
        UPD["OfflineUpdater: Closed-Form dE_i / Targeted SSE + RetentionGuard"] -->|"Atomic Commit or Bit-Exact Rollback"| POOL
        SSE["Live SSE grow_page() (Oja Axis) & UnitPage.freeze_page_int8()"] -->|"Constant Active K"| POOL
    end
```

### Official `Adhara-SRG` Presets

| Preset | Vocab | Width (`d`) | Steps *(Pre+Core+Coda)* | Seq Ops (`K_s`) | Pages × `B` (`r`, `K`) | Initial → Max Params | Notes |
|---|---:|---:|---|---|---|---:|---|
| `tiny` | 512 | 128 | `6` | `2A+2D (1)` | `2→6 × 32 (16, 8)` | `0.83M → 1.68M` | Fast CPU CI & audit |
| `small` | 8,192 | 256 | `10` | `3A+3D (1)` | `3→9 × 256 (24, 16)` | `18.91M → 49.06M` | Single-GPU sandbox (Sprints 1–6) |
| `verify_0.1b` | 32,768 | 512 | `16` | `6A+2D (1)` | `3→11 × 512 (32, 32)` | `102.58M → 312.56M` | Public reference verification scale |
| **`adhara3_0.5b`** *(alias `srg_v4_0.5b`)* | 49,152 | 1,024 | `4+6+4` | `2A+2D (2)` | `6→12 × 128 (128, 16)` | **`480.36M → 791.86M`** | Flagship L40S preset (`Block AttnRes`, `p-RoPE/V-Norm`, `step_conditioning`, `MTP`, `MoR`, `SRGEpisodicMemoryBank`) |
| **`srg_v4_1.5b`** | 49,152 | 1,536 | `4+8+4` | `2A+2D (2)` | `14→24 × 128 (128, 20)` | **`1.43B → 2.20B`** | Multi-GPU L40S flagship scale |
| `assistant_1.5b_128k` | 32,768 | 1,024 | `16` | `2A+6D (1)` | `14→32 × 512 (64, 128)` | `1.53B → 3.40B` | 128K windowed-summary projection |
| `scale_10b` | 65,536 | 2,560 | `24` | `6A+10D (2)` | `10→16 × 1024 (128, 64)` | `11.01B → 17.15B` | Analytical cluster projection |

---

## Verified Empirical Summary & Full Ledger

All raw per-seed tables, ablations, negative results, and reproduction commands are preserved in [ARCHITECTURE.md](ARCHITECTURE.md):

| Benchmark / Audit | Verified Result & Explicit Boundary | Detailed Record |
|---|---|---|
| **0.3B Bilingual Live SSE Growth** *(907M tokens)* | Scaled `93.44M → 277.17M` (`3 → 10` pages, 8 live splits) at constant `27.82M` active upper bound with instantaneous `|ΔPPL| ≤ 0.094`; zero-shot depth extrapolation `S=8 → 10` lowered EN/ZH Wiki PPL; transition ablation flipped `81.83%` of routes. | [Paper 06](CITATION.cff) |
| **Single-L40S SM89 Kernels (v4.0–v4.2)** | Custom single-launch BF16 Triton + FLA Gated DeltaNet lifted 0.5B throughput `3.00×` vs. PyTorch to **`15,974.9 tok/s`** (`30.30 GiB`, loss diff `1.91e-6`, 119-tensor grad cos `0.999691`), exposing a `6.9×` SM89 launch bottleneck in PyTorch 2.11 `torch._grouped_mm`; elastic resume bit-exact across 121 AdamW tensors. *(v4.4 fused Gather-UG/VE & Chunked CE kernels are CPU-verified and queued for SM89 profiling.)* | [ARCHITECTURE §12.6](ARCHITECTURE.md#126-adhara-srg-v4-l40s-pretraining-kernel-acceleration-and-architectural-upgrades) |
| **Multi-Hop Compositional Editing** *(Sprint 2, 3 seeds)* | Closed-form $\Delta E_i$ achieved **`100%`** direct/inference/paraphrase accuracy across 25 sequential cold edits (`0/75` old answers, `90/90` controls) vs. `1.3%` inference for gradient SSE; cutting feedback dropped inference `105/105 → 1/105` while preserving `105/105` direct answers. | [ARCHITECTURE §6](ARCHITECTURE.md#6-compositional_v2) |
| **Paged Phrase Transitions & Online Writer** *(Sprints 4–5)* | 6-seed context-varied writer hit **`67/72`** immediate and **`67/72`** autonomous cold accuracy (`71/72` confirmed) with `0/72` hypothetical/chat false writes and `0/288` control drift. Honest boundary: legacy pre-v4.4 WikiText-103 joint PPL still carried `+1.60%`–`+3.62%` overhead (motivating the v4.4 `adhara3_0.5b` rebalancing). | [ARCHITECTURE §10–11](ARCHITECTURE.md#11-sprint-5-experiments) |
| **Frozen-Backbone Continual Adaptation (`Adhara-EM`)** | Verified across 35B-A3B sparse MoE (`22.1 MiB`, B42 `91.67%` Gemini-rated single-fact accuracy, `282/282` token-identical on recalled turns) and 4B hybrid VLM (`33.9 MiB`, 297/297 vision intact, V4.4 `0.00%` query false-write). | [ARCHITECTURE §12.4](ARCHITECTURE.md#124-pragmatic-adhara-em-track-and-backbone-plugins) |

### Controlled Baselines (`bench_three_arm.py`)

Run matched-boundary `Dense Transformer`, `Layered MoE`, `Adhara-SRG` static, and `Adhara-SRG + Live SSE` comparisons on the same train-only ByteBPE tokenizer and `<BOS>` document masks:

```bash
python -m pip install pyarrow
python scripts/bench_three_arm.py --text-file corpus.txt --include-sse-growth
```

---

## Repository Map

| Path | Role |
|---|---|
| [README_ZH.md](README_ZH.md) | Chinese documentation |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Full architecture specification, Mermaid flows, and complete Sprint 1–6 / Post-Sprint-5 empirical ledger |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution rules, pure-PyTorch / zero-regex guardrails, and PR checklist |
| [adhara_core/config.py](adhara_core/config.py) | `SRGConfig`, special tokens, presets (`tiny`, `small`, `verify_0.1b`, `adhara3_0.5b`, `srg_v4_1.5b`, `assistant_1.5b_128k`, `scale_10b`) |
| [adhara_core/sequence_ops.py](adhara_core/sequence_ops.py) | `RMSNorm` (`F.rms_norm`), 3D/proportional `M-RoPE`, scale-free Value RMSNorm, `LatentAttnOp`, `DeltaRecurrentOp`, `SequenceOpPool`, `SharedLatentKV` |
| [adhara_core/unit_pool.py](adhara_core/unit_pool.py) | `UnitPage`, `PagedUnitPool`, zero-sync token-sorted dispatch, `Paired Exclusion`, dual-state quota, SSE & INT8 page freeze |
| [adhara_core/kernels.py](adhara_core/kernels.py) | SM89 Triton fused kernels (Gather-UG, Norm-SwiGLU-Gate, VE Scatter-Add), `torch._grouped_mm`, FLA Gated DeltaNet, and `chunked_linear_ce_zloss` |
| [adhara_core/model.py](adhara_core/model.py) | `AdharaSRG`, `FixedStageOp`, `StepAttnRes`, `MultiTokenPredictor` (`generate_speculative`), `ResidualCore`, `OnlineSlotWriteHead`, `halt_head`, portable I/O |
| [adhara_core/episodic_memory.py](adhara_core/episodic_memory.py) | Native `SRGEpisodicMemoryBank` (dual `write_beta`/`update_beta` gates, null sink, IDF hybrid reranker, lossless consolidation) |
| [adhara_core/duplex.py](adhara_core/duplex.py) | `DuplexBridge`, `DuplexSession`, `SentenceChunkedTextSink`, `AudioCodebookBridge`, encoder-free `RawAudioFrameBridge`, `DuplexModalityCodec` |
| [adhara_core/bifurcation.py](adhara_core/bifurcation.py) · [skill_location.py](adhara_core/skill_location.py) · [skill_training.py](adhara_core/skill_training.py) · [skill_eval.py](adhara_core/skill_eval.py) | Local bifurcation children (`BifurcationChildren`) and isolated skill training / cold-subprocess guards |
| [adhara_core/contextual.py](adhara_core/contextual.py) · [updater.py](adhara_core/updater.py) | Contextual span transitions, closed-form $\Delta E_i$, `OfflineUpdater`, targeted SSE, and atomic `RetentionGuard` |
| [adhara_core/trainer.py](adhara_core/trainer.py) · [training_state.py](adhara_core/training_state.py) · [streaming.py](adhara_core/streaming.py) | `train_with_expansion`, `train_sft`, WSD LR, DDP/FSDP, elastic multi-GPU checkpointing, and memory-mapped shard streaming |
| [adhara_core/serve.py](adhara_core/serve.py) · [audit.py](adhara_core/audit.py) · [baselines.py](adhara_core/baselines.py) | Single-turn & full-duplex HTTP/WS server, anatomy/causal audits, and matched `Dense` / `LayeredMoE` controls |
| [adhara_core/tokenizer.py](adhara_core/tokenizer.py) · [corpus.py](adhara_core/corpus.py) · [device_utils.py](adhara_core/device_utils.py) · [numerics.py](adhara_core/numerics.py) | Zero-regex `ByteBPETokenizer`, packed corpus loader, accelerator abstraction, and numerical utilities |
| [adhara_core/replay.py](adhara_core/replay.py) · [docs/gwt_reuse_research.md](docs/gwt_reuse_research.md) | Isolated GWT/Eden research artifacts (excluded from default training via `tests/test_gwt_research_isolation.py`) |
| [adhara_em/](adhara_em/) · [config/em_presets/](config/em_presets/) | Mature `Adhara-EM` plug-in continual adaptation modules, backbone plugin registry, and JSON presets |
| [scripts/](scripts/) | Entrypoints (`train_srg.py`, `profile_srg_l40s.py`, `launch_srg_elastic.sh`, `pack_parquet.py`, `bench_three_arm.py`, `bench_transfer.py`, `train_adhara_em.py`, `verify_audit.py`) |
| [tests/](tests/) | Regression & verification suites (`test_srg_core.py`, `test_srg_v4_upgrades.py`, `test_adhara31_mvp.py`, `test_srg_duplex.py`, `test_adhara_em.py`, `test_sft_fsdp_halt.py`, `test_sprint6a.py`, `test_gwt_research_isolation.py`) |
| [LICENSE](LICENSE) · [NOTICE](NOTICE) · [CITATION.cff](CITATION.cff) | Apache-2.0 license, attribution notice, and citation metadata |

---

## License, Attribution & Citation

- **License**: Released under the official [Apache License 2.0](LICENSE). Under Section 4 of Apache-2.0, any redistribution or derivative work must include a copy of the license, clearly state file modifications, and retain the attribution notices in [NOTICE](NOTICE).
- **Academic Use & Prior Art**: Reproduction and baseline comparison in academic research are welcomed. Please cite this repository and accompanying technical reports per [CITATION.cff](CITATION.cff), and preserve all copyright and attribution notices. All public commits, tagged releases, and preprints constitute timestamped public prior art.
