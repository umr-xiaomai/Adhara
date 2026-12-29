# Project Adhara · Adhara-SRG 3.0

[中文文档](README_ZH.md) · [Architecture](ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md)

Adhara-SRG is a PyTorch language model with recurrent routing, writable parameters and bounded capacity growth. A token can select different sequence operators and compute units at each step. An active unit contributes both a content update (`V`) and a routing update (`E`). The model uses a byte-level BPE tokenizer trained from scratch.

By default, generation uses the current prompt and model weights. Optional bounded sessions carry recurrent matrices across turns. A permitted online write uses only the user input and commits after generation. The service supports explicit corrections, idle updates and atomic saving. Unconfirmed chat signals never become supervised answers.

## Two tracks: Native Adhara-SRG vs Pragmatic Adhara-EM

This repository hosts two clearly separated tracks:

- **Native `Adhara-SRG` (`adhara_core/`, named `Adhara-<number>`)**: Pure PyTorch layerless self-routing architecture trained from scratch with zero external LLM, tokenizer, or database libraries. Supports pretraining (including v4 L40S presets `srg_v4_0.5b` / `srg_v4_1.5b` with Huginn/LOOM prelude-coda sandwich, input injection, MoR per-token early exit, optional Triton/`torch._grouped_mm` & FLA Gated DeltaNet acceleration, and elastic 2/3/4-GPU 24h Slurm resume), SFT (`--stage sft`), episodic meta-writing (`--stage meta`), native EM-style dual-gate lossless episodic memory (`--stage episodic`), local skill bifurcation, and opt-in text full-duplex (`--stage duplex`, with reserved voice codebook hooks).
- **Pragmatic `Adhara-EM` (`adhara_em/`, named `Adhara-EM-<params>` / `Adhara3-EM-*`)**: Low-compute modular attachment that mounts Adhara's continual adaptation module (zero-initialized cross-layer `SharedPagedMemoryBank` with dual-gate write/update-intent routing and optional coarse-to-fine dense-gated IDF lexical reranking, user-only `EMOnlineWriteHead`, and zero-initialized `ResidualBifurcationAdapter` conditional residual branches) onto frozen open-source **MoE or dense CausalLM/VLM** backbones via the modular `adhara_em/backbones/` plugin registry (`Qwen4MoeBackboneAdapter` + generic `BackboneAdapter`). Model-family presets live under `config/em_presets/` (`35b_a3b_qwen4.json`, `4b_qwen3_1k_mem.json`, `4b_qwen35_1k_mem.json`), alongside built-in `--preset` shortcuts (`35b_a3b`, `35b_a3b_q36`, `4b_qwen3`, `4b_qwen3_1k`, `tiny_test`).

| Dimension | Native `Adhara-SRG` (`adhara_core/`) | Pragmatic `Adhara-EM` (`adhara_em/`) |
|---|---|---|
| Naming | `Adhara-<number>` | `Adhara-EM-<params>` / `Adhara3-EM-*` |
| Pretrained base | None (trained from scratch) | Frozen open-source MoE / CausalLM / VLM (lazy `transformers` import inside `load_hf_base()`) |
| What EM gains | — | Strong bilingual/code/reasoning & long context at ~1% compute; exact `0.00%` step-0 drift; portable per-user `brain.pt` (**22.1 MiB** on 35B-A3B, scalable to 1K writable slots via `4b_qwen35_1k_mem.json` / `4b_qwen3_1k_mem.json`) |
| What EM loses | — | Layerless self-routing graph (fixed `L`-layer stack), per-token dynamic depth / `halt_head` early exit, scratch-owned weights/tokenizer |

```bash
# Native SRG SFT (with <MEM> thinking masking, WSD LR, optional FSDP / halt training)
python scripts/train_srg.py --stage sft --model-dir work/base --corpus sft.jsonl --out-dir work/sft --lr-schedule wsd --halt-loss-weight 0.2

# Native SRG Text Full-Duplex (dual-stream floor control + TTS barge-in)
python scripts/train_srg.py --stage duplex --model-dir work/sft --duplex-file duplex.jsonl --out-dir work/duplex --steps 200 --duplex-freeze-backbone

# Adhara-EM via JSON preset (35B-A3B MoE or 4B dense/VLM 1K-slot memory)
python scripts/gen_em_data.py --out-dir work/em_data
python scripts/train_adhara_em.py --config config/em_presets/35b_a3b_qwen4.json --mode audit
python scripts/train_adhara_em.py --config config/em_presets/4b_qwen35_1k_mem.json --mode span-router --episodes work/em_data/episodes_train.jsonl --eval-episodes work/em_data/episodes_eval.jsonl --feature-cache work/em_cache.pt --queue-size 0 --update-weight 0.6 --repel-weight 0.0 --query-neg-weight 0.75 --self-align-weight 0.30 --sem-preserve-weight 0.20 --brain-out work/em_brain
python scripts/train_adhara_em.py --config config/em_presets/35b_a3b_qwen4.json --mode skill-evolve --brain-in work/em_brain --skills skills.jsonl --anchors anchors.jsonl --brain-out work/em_brain_v2
python scripts/train_adhara_em.py --config config/em_presets/35b_a3b_qwen4.json --mode eval --brain-in work/em_brain_v2 --eval-episodes work/em_data/episodes_eval.jsonl
```

### Open-Weight Releases: `Adhara3-EM-35B-A3B-Qwen4` & `Adhara3-EM-4B-Qwen3.5`

Both verified Adhara-EM releases (accompanying *Adhara-EM: A Plug-in Continual Adaptation Package for Frozen Large Language Models*, with `trust_remote_code=True` auto-mount) are available on Hugging Face and ModelScope under Apache-2.0 (adapter-only companion repos use the `-BrainPack` suffix):

| Distribution | Spec / Adapter Package SHA-256 | Hugging Face | ModelScope |
|---|---|---|---|
| **`Adhara3-EM-35B-A3B-Qwen4`** (Full Auto-Mount) | Frozen `Qwen4-35B-A3B-FP8` + `22.1 MiB` V3.5-ACL `B42` (`82798643…`) | [hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4](https://huggingface.co/hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4) | [Hoilai/Adhara3-EM-35B-A3B-Qwen4](https://modelscope.cn/models/Hoilai/Adhara3-EM-35B-A3B-Qwen4) |
| **`Adhara3-EM-35B-A3B-Qwen4-BrainPack`** (22.1 MiB) | Plug-in continual adaptation package for local `Qwen4-35B-A3B-FP8` | [hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4-BrainPack](https://huggingface.co/hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4-BrainPack) | [Hoilai/Adhara3-EM-35B-A3B-Qwen4-BrainPack](https://modelscope.cn/models/Hoilai/Adhara3-EM-35B-A3B-Qwen4-BrainPack) |
| **`Adhara3-EM-4B-Qwen3.5`** (Full Auto-Mount, ~8 GiB BF16) | Stage-1 BF16 `Qwen3.5-4B` (297/297 vision intact) + `33.9 MiB` 2K-slot hybrid package: live **V4.4** (`fdec3f0f…`, 0.00% query false-write) & sealed paper **V4.3** (`91673697…`) in git history | [hoilai-ltd/Adhara3-EM-4B-Qwen3.5](https://huggingface.co/hoilai-ltd/Adhara3-EM-4B-Qwen3.5) | [Hoilai/Adhara3-EM-4B-Qwen3.5](https://modelscope.cn/models/Hoilai/Adhara3-EM-4B-Qwen3.5) |
| **`Adhara3-EM-4B-Qwen3.5-BrainPack`** (33.9 MiB + LoRA) | Plug-in continual adaptation package + Stage-1 Identity LoRA & deterministic `merge4.py` for local `Qwen3.5-4B` | [hoilai-ltd/Adhara3-EM-4B-Qwen3.5-BrainPack](https://huggingface.co/hoilai-ltd/Adhara3-EM-4B-Qwen3.5-BrainPack) | [Hoilai/Adhara3-EM-4B-Qwen3.5-BrainPack](https://modelscope.cn/models/Hoilai/Adhara3-EM-4B-Qwen3.5-BrainPack) |

## Run locally

Install PyTorch for your device first. Use Python 3.11 or newer.

```bash
python -m pip install -r requirements-dev.txt
python -B -m pytest -q -p no:cacheprovider tests
python scripts/verify_audit.py --preset tiny
```

## Train the model and its writer

Use a text file or a directory of supported training files. The first command runs both stages. The next two show how to separate them.

```bash
python scripts/train_srg.py --preset tiny --corpus corpus.txt --out-dir work/model --stage all --steps 40 --meta-steps 8 --grad-ckpt
python scripts/train_srg.py --preset tiny --corpus corpus.txt --stage pretrain --out-dir work/base
python scripts/train_srg.py --stage meta --model-dir work/base --meta-file episodes.jsonl --meta-steps 80 --out-dir work/adapted
```

- `--stage` accepts `all | pretrain | sft | meta | duplex | episodic`. `--stage all` defaults to pretraining followed by eight meta steps. `--stage pretrain` learns next-token prediction and leaves the online writer disabled. `--stage sft`, `--stage meta`, `--stage duplex`, and `--stage episodic` reuse a saved model and tokenizer from `--model-dir`.
- `--stage episodic` trains the native EM-style `SRGEpisodicMemoryBank` (symmetric bi-encoder + null sink + dual `write_beta`/`update_beta` asymmetric overwrite gates + coarse-to-fine IDF hybrid reranker) on frozen SRG hidden states with zero backbone drift (`--episodic-file`, `--episodic-epochs`, `--episodic-lr`).
- **SRG v4 L40S Pretraining & Elastic Multi-GPU Resume**: New presets `srg_v4_0.5b` (`499.66M -> 811.24M`, `166.05M` active compute) and `srg_v4_1.5b` (`1560.60M -> 2724.84M`, `415.26M` active compute) enable Huginn/LOOM sandwich stages (`--prelude-steps`, `--coda-steps`, `--input-injection`), MoR per-token early exit (`--mor-token-exit`), zero-sync CUDA kernel dispatch (`--kernel-backend auto|triton|grouped_mm|pytorch` + optional `fla` Triton Gated DeltaNet + `--sparse-seq-dispatch`), elastic multi-GPU resume (`--elastic-resume`, preserving full AdamW moments across 2/3/4 GPUs at constant global batch size and supporting WSD plateau extension), and 24h preemption protection (`--max-wall-minutes 1380` + `SIGUSR1`/`SIGTERM` handler). See `scripts/profile_srg_l40s.py` and `scripts/launch_srg_elastic.sh`.
- `--stage sft` trains assistant replies (plus optional `<MEM>` thinking spans via `--think-loss-weight` / `--no-supervise-thinking`), supports `--lr-schedule cosine|wsd`, `--halt-loss-weight`, and multi-GPU `--parallelism ddp|fsdp_zero2|fsdp_zero3` (also available in pretraining alongside `--resume-weights-only`).
- `--stage duplex` attaches a zero-initialized `DuplexBridge` (`duplex_enabled=True`) for simultaneous dual-stream text full-duplex (`LISTEN` / `SPEAK` / `BACKCHANNEL` / `YIELD`). Supply `--duplex-file` with JSONL episodes (`user_text`, `assistant_text`, optional `interrupt_text`, `interrupt_after_tokens`, `post_interrupt_text`, `backchannel_text`), and configure `--duplex-tick-ms` (default `80`), `--duplex-freeze-backbone`, `--duplex-control-weight`, `--duplex-yield-weight`, or reserved audio codebook sizes (`--duplex-audio-codebooks`, `--duplex-audio-vocab-size`).
- For explicit writer supervision, supply `--meta-file` with one JSON object per line. Without it, the script builds reconstruction episodes from training turns or text prefixes and continuations. This fallback exercises the write path. Robust fact selection and rejection of hypothetical statements require separate evaluation.
- `--meta-lr` defaults to `0.0001` and `--meta-seq-len` to 128. Both stages use the same batch size. The legacy path can train both the model and writer. Paged meta-training updates only the writer. Keep validation examples out of both stages.

```jsonl
{"teach":"The west route is open.","query":"Which route is open?","answer":"west","distractor":"east","should_write":true}
{"teach":"Suppose the east route were open.","query":"Which route is open?","answer":"west","should_write":false}
```

A completed run with supervised writer gradients sets `online_write_trained` in `model.pt`. This flag records training history. Check accuracy independently. The portable directory contains `config.json`, `tokenizer.json` and `model.pt`. The CLI writes `<out-dir>.train_summary.json` beside it.

```bash
python -m adhara_core.serve --model-dir work/model --prompt "Which route is open?" --no-write
python scripts/verify_audit.py --model-dir work/model
bash scripts/run_0.1b_to_0.3b.sh /path/to/corpus /path/to/out_dir
```

`SRGRuntime` disables writes for missing or false training metadata and prints a warning. A request can disable writes but cannot bypass that restriction. The operator can explicitly allow experiments with `--force-online-write`. `GET /api/status` shows both flags. The CLI runs one prompt and exits without saving changes.

### Streaming pretraining and recovery

Pack training Parquet files with the same byte BPE vocabulary used by the model. The two-GPU example below requires two visible CUDA devices. The benchmark host had one. Use `python` in place of the launcher for one process.

~~~bash
python -B -m scripts.pack_parquet corpus/*.parquet --tokenizer vocab.json --out work/packed
torchrun --standalone --nproc-per-node=2 scripts/train_srg.py \
  --shards work/packed/*.bin --tokenizer work/packed/tokenizer.json \
  --stage pretrain --preset verify_0.1b --device cuda --dtype bf16 \
  --batch-size 8 --seq-len 128 --grad-accum 2 --steps 1000 \
  --routing-steps 8 --top-k-units 158 --unit-rank 12 --diverse --balance-key-budget \
  --span-top-k 2 --span-content-dim 64 --span-search-bands 1 --write-context-gate \
  --fast-dispatch --grad-ckpt --checkpoint-segment 1 \
  --expansion-steps 300,600 --freeze-after 4 \
  --training-state work/training.pt --save-every 100 --out-dir work/base
~~~

- Each rank reads its slice of a shared packed stream. The reader maps one 4 MiB window, plus minibatch tensors and per-shard metadata. Packing memory also depends on the largest input record and Arrow batch. A sparse billion-token file tested window, shard and epoch boundaries.
- Add `--resume work/training.pt` to the same launch command. For a planned interruption use `--stop-after 400` with the original total step count. Keep the vocabulary, shard contents and order, world size, architecture and schedule fixed. The first state save and each restore hash every input shard.
- Rank zero atomically replaces the training file. It holds model and page state, AdamW moments, step and scheduler settings, scaler, per-rank RNGs, probe batches and stream cursors. The portable inference directory is separate. Run `--stage meta --model-dir work/base --meta-file episodes.jsonl --align-writer` in a single process after pretraining. The writer needs labeled positive and negative training episodes.
- Add `--deterministic` on both launches for strict repeatability on the same hardware and software. `--balance-key-budget` trades unit seats for extra routing keys as the model grows. The example uses 158 seats on three pages and would use 130 on eleven.
- `--attention-window 128 --summary-block 128` enables local attention with compressed older blocks. Leave both at zero for the original attention. `--fast-dispatch` enables grouped unit dispatch. The ordinary PyTorch path remains selectable.

## Confirmed feedback and idle updates

Both `guard.jsonl` and `corrections.jsonl` contain one `{"question":"...","answer":"..."}` per line. Supply independent validation prompts in the guard file. Use the HTTP calls while the service is running. The last command illustrates a separate batch job.

~~~bash
python -m adhara_core.serve --model-dir work/model --checkpoint-dir work/live --retention-file guard.jsonl --serve --auto-update-interval 60
curl -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" -d '{"message":"Which route is open?"}'
curl -X POST http://127.0.0.1:8000/v1/feedback -H "Content-Type: application/json" -d '{"question":"Which route is open?","answer":"west"}'
curl -X POST http://127.0.0.1:8000/v1/update/run
python -m adhara_core.serve --model-dir work/model --checkpoint-dir work/offline --retention-file guard.jsonl --update-run --feedback-file corrections.jsonl
~~~

- One instance shares one model and binds to loopback. A chat that actually writes records the user text, peak gate and slot count. Separate in-process queues hold signals and confirmed corrections. Neither queue is available to model generation.
- `/v1/feedback` supplies an operator-confirmed answer. Each manual run consumes one correction. The optional scheduler checks for idle time at the configured interval in seconds. It defaults to off. `GET /api/status` exposes queue counts, revision and last result. Pending items are volatile.
- A private copy restores the last committed slots before training. Publication requires lower correction loss, validation within tolerance, exact correction decoding and preservation of previously correct holdout responses. Publication resets transient slots. A rejected correction leaves the live instance unchanged. Exceptions and conflicting online writes leave the item pending. To resume, set `--model-dir` to the published directory.

### Text full-duplex and reserved voice hooks

When serving a checkpoint trained with `--stage duplex` (`duplex_enabled=True`), `adhara_core/serve.py` exposes two streaming endpoints alongside `/api/chat`:

- `POST /v1/duplex/tick`: Advances a persistent `DuplexSession` (keyed by `session_id`) by incoming user text chunks, silence/drain ticks (`drain=true`), or optional `audio_codes`, returning per-tick floor-control actions (`listen`, `speak`, `backchannel`, `yield`), incremental decoded text, sentence-chunked `tts_flushed` phrases from `SentenceChunkedTextSink`, and immediate `abort_tts` signals on user barge-in.
- `WS /ws/duplex`: Full-duplex JSON WebSocket streaming over the same `DuplexSession` state and strict user-only online write boundary (only user tokens committed after silence patience; assistant speech never enters the write head).
- `GET /api/status` reports `duplex_enabled`, `duplex_tick_ms`, `duplex_audio_codebooks`, and `duplex_sessions`. Future native voice codecs can plug directly into `DuplexModalityCodec` and `AudioCodebookBridge` in [adhara_core/duplex.py](adhara_core/duplex.py) without modifying the SRG backbone.

## Sprint 5 · Joint evaluation and pretraining readiness

**No model passed all release thresholds.** All 117 implementation tests passed on the single-GPU server. The current model still trades language quality for editable knowledge. The six-seed writer experiment and the three-seed joint experiment use different backbones. See [the measurements, ablations and commands](ARCHITECTURE.md#11-sprint-5-experiments).

The joint experiment uses one starting checkpoint per seed for WikiText-103, dialogue and the edit stream. Both arms see 542 identical language batches under a 30,000-row training limit. The paged model has compressed keys, a wider shared FFN and zero-initialized mixing. Auxiliary gradients are limited to embeddings and addressing after warm-up. The activation difference includes all keys. A dialogue success requires the direct answer and both associated inferences to match. Each edit supplies only a corrected premise. No calibration set or retention probes are used for this stream.

| Seed | Static → paged PPL | Change | Active difference | Immediate / cold, each out of 12 | Explicit / implicit after 50 edits |
|---:|---:|---:|---:|---:|---:|
| 42 | 39.3815 → 41.0508 | +4.24% | −0.35% | 11 / 11 | 50 / 50 |
| 43 | 39.9873 → 41.6917 | +4.26% | −0.12% | 12 / 12 | 41 / 41 |
| 44 | 39.6397 → 40.5688 | +2.34% | −0.55% | 10 / 10 | 47 / 49 |

Mean PPL rose 3.62%. Immediate and autonomous cold correction both scored 33/36. Transfer reached 138/150 and 140/150 against a 97% target. Raising lexical and FFN learning rates in both arms reduced the mean PPL gap to 1.60% but lowered transfer to 134/150 and 131/150. No run passed every criterion.

- Refitting only the writer on six Sprint 4 checkpoints gave 67/72 immediate, 67/72 autonomous cold and 71/72 confirmed cold successes. Hypothetical and casual writes were both 0/72. Autonomous publication now rejects divergent continuations. Agreement checks reconstruction fidelity and cannot establish truth.
- The compact INT8 scan and float reranking recovered 384/384 novel Top-4 seats per seed at 1,024 and 10,240 units. Exact GPU search was faster. Under 200 edits in 36 or 50 locked units, local inverse moments gained two explicit answers per capacity but lost six or ten controls. The default is the identity metric.
- On new conditional programs, the eight-shot paged model answered 30, 24, 26 and 26 of 192 unseen inputs after 0, 10, 25 and 50 prior programs. At the last milestone zero-shot also scored 26. Rule generalization did not improve consistently.
- At fixed batch 8 × 512, grouped dispatch sped up the backbone by 1.26× at 8 steps and 1.11× at 16 steps. On one RTX 3080 Ti the 8-step backbone at 48 × 128 averaged 3,307 tokens/s. Full phrase routing averaged 1,612 at 104M and 413 at 313M, with approximately 50M active parameters. The full path missed the 5× target. Single-card deterministic BF16 and two-process CPU Gloo restarts matched uninterrupted training exactly. Eight-card estimates are scenarios pending a multi-GPU pilot.

## Sprint 4 • Paged phrase transitions

Use `--span-top-k 2` in [train_srg.py](scripts/train_srg.py) to enable the paged path. The [full experiment](ARCHITECTURE.md#reproducing-the-joint-experiment) also trains on randomized compositions and writing episodes. Every contextual read uses the same page family as the online writer. A learned address routes to K units. Continuous outputs feed the next step. The supervised updater applies local corrections using optional rank-sized inverse moments. Training-only calibration uses 288 atomic questions. The earlier dense route remains available for checkpoint compatibility.

Start the server with `--session-capacity 8` and supply `session_id` for recurrent state, or omit both for independent turns. The confirmed route accepts `/v1/feedback` then `/v1/update/run`. For trained paged writers, `POST /v1/update/run?autonomous=true` publishes slot tensors without answer labels. Optional `--auto-consolidate` with `--auto-update-interval` enables this on idle. Publication resets sessions. A consistent reconstruction can still encode a wrong answer.

Each cell below counts exact direct / explicit two-hop / implicit two-hop answers out of 12 independent synthetic trials per seed. Statement and correction gates opened 12/12 each per seed. Immediate reads used no conversation history, session state or supplied labels. The cold columns use separate publications from the same correction. The final two columns count unintended writes out of 12.

| Seed | Statement | Correction | Autonomous cold | Confirmed cold | Hypothetical | Chat |
|---|---|---|---|---|---:|---:|
| 42 | 12 / 12 / 11 | 12 / 12 / 12 | 10 / 10 / 10 | 11 / 11 / 11 | 0 | 0 |
| 43 | 10 / 10 / 10 | 10 / 10 / 10 | 10 / 10 / 10 | 12 / 12 / 12 | 0 | 0 |
| 44 | 10 / 10 / 10 | 10 / 10 / 10 | 10 / 10 / 10 | 12 / 12 / 12 | 0 | 0 |
| 45 | 9 / 9 / 9 | 9 / 9 / 9 | 9 / 9 / 9 | 12 / 12 / 12 | 0 | 0 |
| 46 | 11 / 11 / 11 | 11 / 11 / 11 | 11 / 11 / 11 | 12 / 12 / 12 | 0 | 0 |
| 47 | 11 / 11 / 11 | 11 / 11 / 11 | 10 / 10 / 10 | 12 / 12 / 12 | 0 | 1 |

All three answers matched on 63/72 immediate corrections, 60/72 autonomous restarts and 71/72 confirmed restarts. Other relations were unchanged in each arm (0/288 changed, 287/287 previously correct answers retained). One greeting changed a previously correct answer on seed 47. All 72 autonomous publications passed reconstruction, including 12 exact-match failures. Two differed only by a leading space. One confirmed publication failed exact decoding and was scored on the unchanged checkpoint. This experiment used two held-out sentence patterns per category, known atomic entities and a four-position output window. Open-domain dialogue remains untested.

The revision experiment supplies only a corrected atomic answer. Each round clears writable state and runs in a new process. A has no validation probes. B validates against 143 other atomic questions. The four round columns count direct / explicit / implicit hits out of the requested edits. Each pair on the right gives explicit · implicit results at round 50. Control retention and cross-talk use only previously correct answers. Cross-talk counts losses on other unedited relations of the affected people. First-edit survival covers the direct question and its inference. Old answers are counted across direct, inference and rephrased questions.

| Seed | Track | 1 | 5 | 25 | 50 | Rephrased | Controls retained | Cross-talk | First retained | Old answers |
|---:|:---:|---|---|---|---|---|---|---|---|---|
| 42 | A | 1/1/1 | 4/5/5 | 22/24/24 | 47/49/48 | 47/50 · 47/50 | 136/136 · 135/135 | 0/42 · 0/41 | 2/2 · 2/2 | 0/150 · 0/150 |
| 42 | B | 1/1/1 | 4/5/5 | 23/24/23 | 48/49/47 | 47/50 · 46/50 | 136/136 · 135/135 | 0/42 · 0/41 | 2/2 · 2/2 | 2/150 · 2/150 |
| 43 | A | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 50/50 · 49/50 | 133/136 · 134/136 | 2/42 · 1/42 | 2/2 · 2/2 | 0/150 · 0/150 |
| 43 | B | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 50/50 · 49/50 | 133/136 · 134/136 | 2/42 · 1/42 | 2/2 · 2/2 | 0/150 · 0/150 |
| 44 | A | 1/1/1 | 5/5/5 | 25/25/25 | 49/49/49 | 48/50 · 47/50 | 138/138 · 136/136 | 0/44 · 0/42 | 2/2 · 2/2 | 0/150 · 0/150 |
| 44 | B | 1/1/1 | 5/5/5 | 24/24/24 | 48/48/48 | 47/50 · 46/50 | 138/138 · 136/136 | 0/44 · 0/42 | 2/2 · 2/2 | 4/150 · 4/150 |
| 45 | A | 1/1/1 | 5/5/5 | 24/23/23 | 49/48/48 | 48/50 · 48/50 | 135/135 · 135/135 | 0/42 · 0/42 | 2/2 · 2/2 | 0/150 · 0/150 |
| 45 | B | 1/1/1 | 5/5/5 | 24/23/23 | 49/48/48 | 48/50 · 48/50 | 135/135 · 135/135 | 0/42 · 0/42 | 2/2 · 2/2 | 0/150 · 0/150 |
| 46 | A | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 49/50 · 48/50 | 138/138 · 138/138 | 0/44 · 0/44 | 2/2 · 2/2 | 0/150 · 0/150 |
| 46 | B | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 49/50 · 48/50 | 138/138 · 138/138 | 0/44 · 0/44 | 2/2 · 2/2 | 0/150 · 0/150 |
| 47 | A | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 50/50 · 50/50 | 137/137 · 137/137 | 0/43 · 0/43 | 2/2 · 2/2 | 0/150 · 0/150 |
| 47 | B | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 50/50 · 50/50 | 137/137 · 137/137 | 0/43 · 0/43 | 2/2 · 2/2 | 0/150 · 0/150 |

In a separate run with three revisions of the same rule, every seed and track answered all three versions correctly after each restart. Each track scored 18/18 on each question type, with 0/54 old answers per wording. Replacing the inverse blocks with identity gave the same final A scores on all six seeds. The calibration benefit is unproven.

The worst-probe guard rejected round 18 on seed 42 and rounds 15 and 49 on seed 44. Rejections count against the requested targets. On seed 43, round 46 passed the guard with a worst increase of 0.177 nats, below 0.25, yet changed an unrelated fact. Both tracks lost previously correct answers.

The phrase cost below uses d=2560, role rank 16 and span width 5. Each read is one token at one routing step, including candidate key probes. The full model also pays for the base router and index refreshes.

| Phrase configuration | Stored weights | Active per read | FP32 inverse |
|---|---:|---:|---:|
| Dense, theoretical | 524,288,000 | 524,288,000 | 6.25 GiB |
| 1,024 units, rank 16, K=4, measured | 212,074,496 | 1,123,328 | 1 MiB |
| 10,240 units, rank 128, K=4, projected | 16,965,959,680 | 6,922,240 | 640 MiB |

At 1,024 units the exact nearest unit was in the indexed Top-4 for 96/96 perturbed known directions and 31/96 random directions. The transfer model used exact search on a single page. It assigned a separate direction to each of 432 atomic examples. Expansion to two pages and quantization of the new page preserved inference counts. Seed 47 lost one direct answer on expansion (72/72 to 71/72). Sparse recall at scale and knowledge compression remain open.

The same initial joint weights were evaluated on the complete WikiText-103 validation split. Mean activation including keys differed by less than 0.8%. **All three seeds regressed** against the matched static model.

| Seed | Static PPL | Joint PPL | Change |
|---|---:|---:|---:|
| 42 | 43.0743 | 48.1832 | +11.86% |
| 43 | 43.7924 | 49.3199 | +12.62% |
| 44 | 44.0336 | 48.6339 | +10.45% |

The full suite passed 93 tests on the RTX 3080 Ti server, with one Starlette test client deprecation warning.

[Architecture, raw counts, ablations and reproduction](ARCHITECTURE.md#10-paged-phrase-transitions)

## Multi-relation transfer with multi_rel_v3

The following measurements are historical Sprint 3 results. Current calibration always excludes held-out atomic prompts, including when using the legacy `--precondition all` spelling.

This is the default transfer benchmark. The v2 byte BPE encodes the synthetic people, attributes and answers as two or three tokens. Each person has three independent relations. Only the 48 training people have composition targets. The 24 held-out people receive atomic supervision. Training resamples both links on training people and differentiates through a temporary transition fit using token cross-entropy. There are no depth labels or fixed token embeddings.

~~~bash
python -B scripts/bench_transfer.py --protocol multi_rel_v3 --device cuda --seed 42 --edits 50 --track both --out-dir work/final/42
python -B scripts/bench_transfer.py --device cuda --seed 42 --edits 50 --track both --precondition --reuse-fit work/final/42 --skip-service --out-dir work/metric/42
python -B -m scripts.writer_eval --device cuda --source work/final/42 --out-dir work/gates/42
~~~

The contextual model retains the sequence operators and residual stream. Learned content and role features address a shared matrix that predicts several continuous vectors. Later reads consume these vectors without looking up token IDs. Learned weights mix reads within a fixed step budget. Offline edits change only the shared matrix on the local path. For each requested change the parent mutes all writable rows and launches a fresh CPU interpreter. In the 50-edit runs, A has no retention samples. B validates on 143 other atomic facts. The two tracks run independently from the same weights.

Seeds 42–46 scored 360/360 on both held-out inference and rephrasing before any edits. Cutting intermediate feedback preserved 360/360 direct answers but reduced inference to 0/360. Three revisions of a single rule gave the latest answer in all 45 direct and indirect probes per track with zero earlier values. The table pools five seeds per track for the separate distinct-edit stream. Crosstalk counts lost inference and paraphrase answers on untouched relations of the edited people.

| Rule | Track | Edits | Direct | Inference | Paraphrase | Old values | Controls retained | Crosstalk | First direct and inference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain | A | 1 | 5/5 | 5/5 | 5/5 | 0/15 | 1425/1425 | 0/20 | 5/5 |
| Plain | A | 5 | 25/25 | 25/25 | 25/25 | 0/75 | 1360/1365 | 0/100 | 5/5 |
| Plain | A | 25 | 117/125 | 120/125 | 120/125 | 0/375 | 1044/1065 | 14/470 | 4/5 |
| Plain | A | 50 | 209/250 | 207/250 | 206/250 | 9/750 | 671/690 | 14/220 | 3/5 |
| Plain | B | 1 | 5/5 | 5/5 | 5/5 | 0/15 | 1425/1425 | 0/20 | 5/5 |
| Plain | B | 5 | 25/25 | 25/25 | 25/25 | 0/75 | 1360/1365 | 0/100 | 5/5 |
| Plain | B | 25 | 117/125 | 120/125 | 120/125 | 0/375 | 1044/1065 | 14/470 | 4/5 |
| Plain | B | 50 | 209/250 | 207/250 | 206/250 | 9/750 | 671/690 | 14/220 | 3/5 |
| Preconditioned | A | 1 | 5/5 | 5/5 | 5/5 | 0/15 | 1425/1425 | 0/20 | 5/5 |
| Preconditioned | A | 5 | 25/25 | 25/25 | 25/25 | 0/75 | 1365/1365 | 0/100 | 5/5 |
| Preconditioned | A | 25 | 125/125 | 125/125 | 125/125 | 0/375 | 1065/1065 | 0/470 | 5/5 |
| Preconditioned | A | 50 | 250/250 | 250/250 | 250/250 | 0/750 | 690/690 | 0/220 | 5/5 |
| Preconditioned | B | 1 | 5/5 | 5/5 | 5/5 | 0/15 | 1425/1425 | 0/20 | 5/5 |
| Preconditioned | B | 5 | 25/25 | 25/25 | 25/25 | 0/75 | 1365/1365 | 0/100 | 5/5 |
| Preconditioned | B | 25 | 125/125 | 125/125 | 125/125 | 0/375 | 1065/1065 | 0/470 | 5/5 |
| Preconditioned | B | 50 | 250/250 | 250/250 | 250/250 | 0/750 | 690/690 | 0/220 | 5/5 |

The historical preconditioner used one fixed inverse second moment estimated from 432 prompts, including held-out atomic prompts. It adds 16 MiB of offline state and never enters generation. The plain rule needs no such statistic. The validation guard alone did not catch the accumulated errors. [Per-seed results, setup and ablations](ARCHITECTURE.md#8-multi-relation-transfer) cover both rules.

With `--precondition disjoint`, only 288 prompts from the training families contribute to calibration. At 50 edits Track A retained 244/250 inference answers, 682/690 controls and all five first edits. Crosstalk was 6/220. Reducing calibration coverage weakens protection.

**The main questions name the intermediate relation.** Removing that cue reduced pre-edit inference to 4/360. After 50 Track A edits with full calibration the models scored 0/250 on implicit inference and 26/250 on the alternate phrasing. Training for 96 extra steps on the 48 training people raised these two scores to 244/250 and 209/250. On the original questions the adapted models dropped to 246/250 and 245/250. [The additional benchmark](ARCHITECTURE.md#questions-without-the-intermediate-relation) separates these runs from the primary protocol.

A separate diagnostic with seed 47 scored 68/72 on pre-edit inference and 3/5 after five edits with the plain rule or 4/5 with full preconditioning. The inferred second address for the first edited rule had cosine 0.0554 with the direct address. The second read received high probability but failed to follow revisions. The main table covers the five requested seeds. Only the main configuration kept 45 and 46 blind during development.

For new models, `scripts/train_srg.py --contextual-routing --span-interaction 1.5` enables the continuous pathway. Add `--gated-context` for learned residual scales. Use `--write-context-gate` to add a learned turn-level gate. Meta-training accepts `category` for balanced sampling, `should_write` for the label, `--gate-weight` for the gate loss and `--writer-only` for updating only the writer. Meta-only runs inherit the architecture of the source checkpoint.

With 100 writer training steps and no force flag, the slot and context gates triggered on 48/60 and 51/60 corrections, 45/60 and 42/60 statements, 20/60 and 9/60 hypotheticals, and 0/60 casual turns each. Neither got an immediate correction right in 60 probes. One confirmed label per seed produced 15/15 exact cold answers with 1,425/1,425 controls preserved for each writer. This earlier path required a supplied correction for durable learning.

On [WikiText-103 validation](ARCHITECTURE.md#9-wikitext-103-paired-language-modeling), mean subword PPL was 21.51428 for static SRG, 22.45152 for context, 22.47630 with pairwise interactions and 21.26208 with interactions plus learned residual scales. Seed 44 still regressed by 0.01858 in the last comparison. The separately trained models used 358,400 training tokens each and 128-token windows. The contextual models have more parameters. These runs used separate checkpoints. Sprint 4 evaluates both capabilities together. Multi-GPU training remains untested.

## Blind composition with compositional_v2

~~~bash
for seed in 42 43 44; do
  python -B scripts/bench_transfer.py --protocol compositional_v2 --variant baseline --seed "$seed" --device cpu
  python -B scripts/bench_transfer.py --protocol compositional_v2 --edits 25 --track both --device cuda --seed "$seed" --update-rule both
done
~~~

The v2 protocol trains on 48 independent families with premise and composition examples. Another 35 families have premise supervision only. The full paraphrase template is held out globally. Training includes depth labels. Only one pass-to-gate premise reaches each correction. Before editing, each held-out composition phrasing must independently score at least 80%.

- Use `--edits 1`, `5` or `25` for prefixes of the same stream. The limit is 100 with at least ten unedited controls. Every round clears writable rows. A new CPU process receives a portable checkpoint and questions, then generates up to ten tokens greedily. Scoring uses exact decoded strings.
- Track A has no retention samples. B validates against the remaining atomic premises and previously accepted revisions without training on them. Both start from identical weights. The default `--update-rule local` makes minimum-norm rank-one changes to selected locked transitions. The `both` option adds a CPU SSE reference using the same initial checkpoint.
- Each `report.json` includes predictions, update logs, per-round counts and milestone traces with ablations. Control retention counts previously correct direct, composed and rephrased answers on still unedited families. Old hits count the three prompt types on edited families. The last column counts seeds retaining both the direct and inference answers for the first edit.

The original four-step baseline scored 1/105 inference and 0/105 paraphrase on CPU, and 1/105 on each on GPU. Neither passed the pre-edit gate. On GPU, both premises were correct for 100 families, yet each composition phrasing scored only 1/100 on this subset. The opt-in aligned configuration with staged training scored 105/105 on each. Existing presets keep alignment off by default. Results below pool seeds 42, 43 and 44, with training and local updates on an RTX 3080 Ti using PyTorch 2.13.0+cu132.

| Track | Round | Accepted | Direct | Inference | Paraphrase | Old hits | Controls retained | Both first answers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 1 | 3/3 | 3/3 | 3/3 | 3/3 | 0/9 | 306/306 | 3/3 |
| A | 5 | 15/15 | 15/15 | 15/15 | 15/15 | 0/45 | 270/270 | 3/3 |
| A | 25 | 75/75 | 75/75 | 75/75 | 75/75 | 0/225 | 90/90 | 3/3 |
| B | 1 | 3/3 | 3/3 | 3/3 | 3/3 | 0/9 | 306/306 | 3/3 |
| B | 5 | 15/15 | 15/15 | 15/15 | 15/15 | 0/45 | 270/270 | 3/3 |
| B | 25 | 75/75 | 75/75 | 75/75 | 75/75 | 0/225 | 90/90 | 3/3 |

At 25 edits, the SSE reference scored 1/75 and 27/75 on inference for A and B, retaining 2/90 and 75/90 controls. The local update achieved identical scores in both tracks. No guard rejection was needed. Cutting only the intermediate signal preserved 105/105 pre-edit direct answers while inference fell to 1/105.

Both rules also ran on CPU from the same pre-edit checkpoints. Local updates reproduced all 150 GPU rounds on CPU. Independent one- and five-edit retraining runs reproduced every answer in the corresponding prefixes of the 25-edit runs. In the five-edit rerun for seed 42, the selected unit sets differed in three rounds per track.

This synthetic experiment uses single-token names, two hops and one successor per source. Only disjoint training families receive composition labels. Additional seeds 45, 46 and 47 scored 5/5, 5/5 and 4/5 on inference after five edits in each track. Seed 47 sometimes emitted the intermediate attribute. Section 8 of the architecture document extends this to synthetic multi-token phrases and competing relations. See [per-seed results and ablations](ARCHITECTURE.md#6-compositional_v2).

## Historical control with premises_only_v1

```bash
python scripts/bench_transfer.py --protocol premises_only_v1 --mode single-edit --seed 42
python scripts/bench_transfer.py --protocol premises_only_v1 --mode multi-edit --seed 42
```

Ten randomized families supply only person → pass and pass → gate training pairs. Each offline edit supplies one pass → gate target. The updater receives no person → gate target, validation feedback or retries. Two independent processes score copied checkpoints before and after the edit sequence. All remaining writable rows are zeroed in those copies. Scoring uses exact greedy decoded answers. See `work/transfer/<mode>-42/report.json` for prompts, predictions, update outcomes and denominators.

First CPU run with PyTorch 2.15.0+cpu, one thread, seed 42, tiny four-step model, 180 pretraining steps and up to 60 optimizer steps per edit.

| Mode | Accepted | Direct | Inference | Reworded inference | Old answer hits | Preserved control answers |
|---|---:|---:|---:|---:|---:|---:|
| Single edit | 1/1 | 1/1 | 1/1 | 1/1 | 0/3 | 8/9 |
| Five sequential edits | 5/5 | 3/5 | 0/5 | 0/5 | 4/15 | 1/5 |

Before editing, all ten pass rules and bindings were correct, but neither inference phrasing succeeded for any person. After one edit, the new gate also appeared for several unrelated people. The single success does not establish compositional transfer. Old-answer hits count exact matches to superseded labels across three prompt types. Control retention includes only previously correct answers. Raw control accuracy was 8/27 and 1/15. This experiment evaluates supervised offline edits, independently of the online writer.

Repeating with seeds 43 and 44 gives the following pooled counts across all three seeds. For each seed, the two modes share initial conditions and the first edit. Their results are reported separately.

| Mode | Accepted | Direct | Inference | Reworded inference | Old answer hits | Preserved control answers |
|---|---:|---:|---:|---:|---:|---:|
| Single edit | 3/3 | 3/3 | 2/3 | 1/3 | 0/9 | 24/25 |
| Five sequential edits | 15/15 | 11/15 | 0/15 | 1/15 | 6/45 | 9/13 |

Before the sequential edits, inference accuracy on the affected people was only 1/15. The new protocol measures composition before editing and transfer afterward.

## Compare language modeling on held-out data

The default run uses synthetic smoke data. `--text-file` reserves the last 10% of lines for validation. Parquet mode reads a `text` column from separate files. Install `pyarrow` and place the Salesforce WikiText-103 raw v1 shards in the paths shown below. The reference dataset revision is `b08601e04326c79dfdd32d625aee71d232d685c3`.

```bash
python -m pip install pyarrow
python scripts/bench_three_arm.py --steps 3 --include-sse-growth
python scripts/bench_three_arm.py --text-file corpus.txt --include-sse-growth
python scripts/bench_three_arm.py --train-parquet wikitext-103-raw-v1/train-00000-of-00002.parquet wikitext-103-raw-v1/train-00001-of-00002.parquet --val-parquet wikitext-103-raw-v1/validation-00000-of-00001.parquet --preset small --steps 600 --batch-size 8 --seq-len 256 --lr 0.0005 --seed 42 --include-sse-growth --output work/wiki103.json
```

All arms use one train-only tokenizer, the same sampled windows, document boundaries and token-weighted validation. The fourth arm requests growth at steps 200 and 400. `--train-rows`, `--tokenizer-rows` and `--val-batches` control the data limits. The default validation pass uses the entire split.

The JSON reports CE, PPL, step time, throughput, growth events, logical activation counts and FLOPs for supported operations in a separate forward/backward probe of the final layout. Operator counts use executed shapes and omit unsupported work. Time excludes validation, profiling and growth. The arms match token budget and can have different compute costs.

## Update and capacity guarantees

- `OfflineUpdater.update` accepts optional `retention_train_pairs` for optimization and `retention_val_pairs` for acceptance only. Legacy `retention_pairs` is a validation alias. Overlapping training and validation prompts are rejected.
- The correction loss must drop by more than `min_correction_improvement` (default 0). Both the muted and restored states must pass the correction and validation checks. A failed gate restores the full snapshot. Exceptions also roll back and propagate.
- `max_pages` limits growth and promotion. At capacity, eligible unused units can be recycled. If space still runs out, allocation is truncated with a warning. A schedule specifies attempts, not guaranteed page counts.
- `parameter_report()["active_unique_params"]` is the configured dispatch upper bound at nominal depth. `measured_active_params` deduplicates unit and operator IDs for each token, reports the mean and peak and accounts for full-key routing separately. Top-K limits dispatch. Key scoring and damping storage scale with total slots.

## Model layout

```mermaid
flowchart TD
    IN["Input Token IDs & 3D M-RoPE Coords (t, y, x)"] --> EMB["tok_emb x(0) & routing_init r(0) on Unit Sphere"]
    EMB --> LOOP

    subgraph GRAPH["Layerless Self-Routing Step (AdharaSRG._run_step)"]
        LOOP["Routing Step s = 0 .. n_steps_active - 1"] --> KV["SharedLatentKV Bus: Z(s) = latent_down(RMSNorm(x))"]
        KV --> SEQ["SequenceOpPool: Top-K LatentAttnOp & DeltaRecurrentOp"]
        SEQ --> UNORM["unit_in_norm(x + dx_seq / sqrt(n_steps_active))"]
        LOOP --> RES["ResidualCore: Shared SwiGLU"]
        UNORM --> POOL["PagedUnitPool: Dual-State Top-K (Locked + top_k_writable)"]
        SEQ --> RUPD["Routing Update: r(s+1) = Norm(alpha*r(s) + dr_seq + sum g_i E_i h_i)"]
        POOL --> RUPD
        SEQ --> XUPD["State Update: x(s+1) = x(s) + (dx_seq + dx_pool)/sqrt(n_steps_active) + dx_res"]
        POOL --> XUPD
        RES --> XUPD
    end

    RUPD --> CHECK["Configured step budget"]
    XUPD --> CHECK
    CHECK -->|"Next Routing Step"| LOOP
    CHECK -->|"Final Step"| HEAD["final_norm & LM Head Logits (Zero-History Decode)"]

    subgraph LIFE["Online Continual Write, Guarded Offline Updates & Capacity Growth"]
        USER["User-Only Turn Hidden States (Never Model Replies)"] --> WRITE["OnlineSlotWriteHead (End-Conditioned + m=0 Sink)"]
        WRITE -->|"Writer enabled: capped Delta (V, E, k)"| POOL
        UPD["OfflineUpdater: promotion + SSE + masked training + two checks"] -->|"Atomic Commit or Bit-Exact Rollback"| POOL
        SSE["SSE grow_page() (Paired Exclusion) & UnitPage.freeze_page_int8()"] -->|"Bounded page allocation"| POOL
    end
```

## Presets and previous measurements

| Preset | Width | Steps | Initial → maximum pages | Allocated parameters at preset vocabulary | Nominal dispatch bound |
|---|---:|---:|---:|---:|---:|
| tiny | 128 | 6 | 2 → 6 | 0.83M → 1.68M | 0.72M |
| small | 256 | 10 | 3 → 9 | 18.91M → 49.06M | 6.97M |
| verify_0.1b | 512 | 16 | 3 → 11 | 102.58M → 312.56M | 50.09M |
| assistant_1.5b_128k | 1024 | 16 | 14 → 32 | 1.53B → 3.40B | 0.49B |
| scale_10b | 2560 | 24 | 10 → 16 | 11.01B → 17.15B | 2.31B |

The `assistant_1.5b_128k` (128K context, 4096-token sliding window + 128-token compressed summaries, 6 Delta + 2 Attn ops) and `scale_10b` presets are configuration projections. The CLI uses the actual learned vocabulary. The text loader materializes its training stream. Use `--shards` for bounded input memory and `torchrun` for distributed pretraining.

Earlier RTX 3080 Ti measurements are preserved in [ARCHITECTURE.md](ARCHITECTURE.md). The historical WikiText-103 PPLs were 130.12 (dense), 133.64 (MoE), 86.18 (static SRG) and 90.44 (growth). The earlier growth run predates optimizer-state preservation. The new command reconstructs the comparison with explicit splits and settings. Verification of this historical four-arm configuration covers three steps on 100 rows per split. The 600-step numbers await a fresh run. Earlier supervised correction results use a different protocol from the blind test above.

### Repository Map

| Path | Role |
| --- | --- |
| [README_ZH.md](README_ZH.md) | Chinese project overview and measurement notes |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System architecture overview, Mermaid dataflow, and measured-vs-target ledger |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution rules, pure-PyTorch guardrails, and PR checklist |
| [adhara_core/config.py](adhara_core/config.py) | `SRGConfig`, special tokens, presets (`tiny`, `small`, `verify_0.1b`, `assistant_1.5b_128k`, `scale_10b`), parameter accounting |
| [adhara_core/sequence_ops.py](adhara_core/sequence_ops.py) | `RMSNorm`, 3D `M-RoPE`, `LatentAttnOp`, `DeltaRecurrentOp`, `SequenceOpPool`, `SharedLatentKV` |
| [adhara_core/unit_pool.py](adhara_core/unit_pool.py) | `UnitPage`, `PagedUnitPool`, Bucketed Grouped-BMM, Vectorized `Paired Exclusion`, Dual-State quota, SSE & INT8 freeze |
| [adhara_core/model.py](adhara_core/model.py) | `AdharaSRG`, `ResidualCore`, `OnlineSlotWriteHead`, `halt_head`, deferred checkpoint stats, history-free decode & portable checkpoint I/O (`adhara_srg_v3`/`v4`) |
| [adhara_core/duplex.py](adhara_core/duplex.py) | Text full-duplex `DuplexBridge`, `DuplexSession`, `SentenceChunkedTextSink` (barge-in TTS abort), `train_duplex`, plus reserved voice hooks (`AudioCodebookBridge`, `DuplexModalityCodec`) |
| [adhara_core/bifurcation.py](adhara_core/bifurcation.py) | Flat local bifurcation child rows (`BifurcationChildren`) with ancestry validation |
| [adhara_core/skill_location.py](adhara_core/skill_location.py), [skill_training.py](adhara_core/skill_training.py) & [skill_eval.py](adhara_core/skill_eval.py) | Isolated local-split skill planning, low-rank/local-row training, and cold subprocess guard |
| [adhara_core/contextual.py](adhara_core/contextual.py) | Continuous span prediction, role-conditioned addresses and causal readout |
| [adhara_core/updater.py](adhara_core/updater.py) | `OfflineUpdater`, `UpdateReport`, batched `_sequence_loss`, low-rank span updates, targeted SSE & atomic `RetentionGuard` |
| [adhara_core/training_state.py](adhara_core/training_state.py) and [streaming.py](adhara_core/streaming.py) | DDP / FSDP (`fsdp_zero2`, `fsdp_zero3`) synchronization, pretraining state and mapped shards |
| [adhara_core/trainer.py](adhara_core/trainer.py) | `train_with_expansion`, `train_sft` (`<MEM>` masking, WSD LR, FSDP, `halt_loss_weight`), `sync_optimizer_after_expansion`, `train_episodic_correction_meta` |
| [adhara_core/replay.py](adhara_core/replay.py) | Research-only training error replay memory (isolated from default trainer by `tests/test_gwt_research_isolation.py`) |
| [adhara_core/audit.py](adhara_core/audit.py) | `anatomy_report`, `transition_ablation_report`, `topology_report`, `cold_subprocess_eval` |
| [adhara_core/baselines.py](adhara_core/baselines.py) | `BaselineDenseTransformer` and `BaselineLayeredMoE` for held-out comparisons |
| [adhara_core/tokenizer.py](adhara_core/tokenizer.py) & [adhara_core/corpus.py](adhara_core/corpus.py) | From-scratch zero-regex `ByteBPETokenizer` and packed corpus loader |
| [adhara_core/serve.py](adhara_core/serve.py) | Single-turn serving, text full-duplex HTTP/WS endpoints (`/v1/duplex/tick`, `/ws/duplex`), confirmed feedback, idle updates and atomic publication |
| [adhara_core/device_utils.py](adhara_core/device_utils.py) & [adhara_core/numerics.py](adhara_core/numerics.py) | Accelerator abstraction (CUDA/CPU/NPU), autocast, AdamW helpers, and numerical utilities |
| [adhara_em/](adhara_em/) & [adhara_em/backbones/](adhara_em/backbones/) | Pragmatic `Adhara-EM` track: `EMConfig`, `SharedPagedMemoryBank` (dual-gate & hybrid lexical reranker), `EMOnlineWriteHead`, `ResidualBifurcationAdapter`, `AdharaEMGraft`, and modular backbone plugins (`BackboneAdapter`, `Qwen4MoeBackboneAdapter`) |
| [config/corpus_roles.json](config/corpus_roles.json) & [config/em_presets/](config/em_presets/) | Localized corpus role markers and `Adhara-EM` JSON presets (`35b_a3b_qwen4.json`, `4b_qwen3_1k_mem.json`, `4b_qwen35_1k_mem.json`) |
| [scripts/train_srg.py](scripts/train_srg.py) & [scripts/run_0.1b_to_0.3b.sh](scripts/run_0.1b_to_0.3b.sh) | Native SRG pretraining, SFT, meta-writer, and full-duplex training entrypoints |
| [scripts/train_adhara_em.py](scripts/train_adhara_em.py) & [scripts/gen_em_data.py](scripts/gen_em_data.py) | `Adhara-EM` audit, span-router/write-head/skill-evolve training, evaluation, and bilingual data generation |
| [scripts/bench_skill_learning.py](scripts/bench_skill_learning.py) and [bench_collisions.py](scripts/bench_collisions.py) | Blind rule generalization and repeated edits at reduced capacity |
| [scripts/bench_training.py](scripts/bench_training.py) and [summarize_joint.py](scripts/summarize_joint.py) | Training costs and same-checkpoint validation |
| [scripts/verify_audit.py](scripts/verify_audit.py) | Inspect route traces and activation counts |
| [scripts/bench_transfer.py](scripts/bench_transfer.py) | Protocol selection and cold premise-edit benchmarks |
| [scripts/bench_three_arm.py](scripts/bench_three_arm.py) | Held-out comparison with optional live expansion |
| [scripts/multi_rel.py](scripts/multi_rel.py) · [scripts/writer_eval.py](scripts/writer_eval.py) | Multi-relation training, repeated revisions and service evaluation |
| [scripts/probe_transition.py](scripts/probe_transition.py) | Cold intermediate-span substitution and sequence-output ablation |
| [scripts/bench_implicit.py](scripts/bench_implicit.py) | Implicit relation questions and a training-family adaptation control |
| [docs/gwt_reuse_research.md](docs/gwt_reuse_research.md) | Isolated research record of GWT/Eden reuse experiments (Rounds 1–4; kept out of default training) |
| [tests/](tests/) | Regression suites & firewalls (`test_source_policy.py`, `test_srg_core.py`, `test_srg_duplex.py`, `test_adhara_em.py`, `test_sft_fsdp_halt.py`, `test_sprint6a.py`, `test_gwt_research_isolation.py`, etc.) |
| [LICENSE](LICENSE) · [NOTICE](NOTICE) · [CITATION.cff](CITATION.cff) | Official Apache-2.0 license, mandatory attribution notice, and citation metadata |

---

## License, Attribution & Citation

- **License**: Released under the official [Apache License 2.0](LICENSE). Under Section 4 of Apache-2.0, any redistribution of this work or derivative works must include a copy of the license, clearly state modifications made to files, and retain the attribution notices in [NOTICE](NOTICE).
- **Academic Use & Prior Art**: Reproduction and baseline comparison in academic research are warmly welcomed. In accordance with academic integrity and [CITATION.cff](CITATION.cff), please cite the repository and accompanying papers when using the architecture, code, or weights—do not strip copyright/attribution notices or present unmodified public designs as independent inventions. All public commits, tagged releases, and preprints constitute timestamped public prior art.
