# Project Adhara · Adhara-SRG 3.0

[中文文档](README_ZH.md) · [Architecture](ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md)

Adhara-SRG is a PyTorch language model with recurrent routing, writable parameters and bounded capacity growth. A token can select different sequence operators and compute units at each step. An active unit contributes both a content update (`V`) and a routing update (`E`). The model uses a byte-level BPE tokenizer trained from scratch.

The runtime generates from the current question and the model state. After generation, the runtime can commit a candidate computed from user tokens alone. Online edits change the running instance. Export it explicitly to preserve changes. Offline corrections require a separate call with supervised premise pairs. The service does not automatically schedule updates or isolate users.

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

- `--stage all` defaults to pretraining followed by eight meta steps. `--stage pretrain` learns next-token prediction and leaves the online writer disabled. `--stage meta` reuses a saved model and tokenizer.
- For explicit supervision, supply `--meta-file` with one JSON object per line. Without it, the script builds reconstruction episodes from training turns or text prefixes and continuations. This fallback exercises the write path. Robust fact selection and rejection of hypothetical statements require separate evaluation.
- `--meta-lr` defaults to `0.0001` and `--meta-seq-len` to 128. Both stages use the same batch size. Meta-training updates trainable model parameters as well as the writer. Keep validation examples out of both stages.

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

## Check transfer without teaching the conclusion

```bash
python scripts/bench_transfer.py --mode single-edit --seed 42
python scripts/bench_transfer.py --mode multi-edit --seed 42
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

Before the sequential edits, inference accuracy on the affected people was only 1/15. A follow-up experiment should establish baseline composition on separate families before testing transfer after editing.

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
| scale_10b | 2560 | 24 | 10 → 16 | 11.01B → 17.15B | 2.31B |

The large preset is a projection. The CLI uses the actual learned vocabulary. The current trainer is single-device and materializes its training stream in memory.

Earlier RTX 3080 Ti measurements are preserved in [ARCHITECTURE.md](ARCHITECTURE.md). The historical WikiText-103 PPLs were 130.12 (dense), 133.64 (MoE), 86.18 (static SRG) and 90.44 (growth). The earlier growth run predates optimizer-state preservation. The new command reconstructs the comparison with explicit splits and settings. Verification so far covers three steps on 100 rows per split. The 600-step numbers await a fresh run. Earlier supervised correction results use a different protocol from the blind test above.

### Repository Map

| Path | Role |
| --- | --- |
| [README_ZH.md](README_ZH.md) | Chinese project overview and measurement notes |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System architecture overview, Mermaid dataflow, and measured-vs-target ledger |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution rules, pure-PyTorch guardrails, and PR checklist |
| [adhara_core/config.py](adhara_core/config.py) | `SRGConfig`, special tokens, presets (`tiny`, `small`, `verify_0.1b`, `scale_10b`), parameter accounting |
| [adhara_core/sequence_ops.py](adhara_core/sequence_ops.py) | `RMSNorm`, 3D `M-RoPE`, `LatentAttnOp`, `DeltaRecurrentOp`, `SequenceOpPool`, `SharedLatentKV` |
| [adhara_core/unit_pool.py](adhara_core/unit_pool.py) | `UnitPage`, `PagedUnitPool`, Bucketed Grouped-BMM, Vectorized `Paired Exclusion`, Dual-State quota, SSE & INT8 freeze |
| [adhara_core/model.py](adhara_core/model.py) | `AdharaSRG`, `ResidualCore`, `OnlineSlotWriteHead`, deferred checkpoint stats, history-free decode & portable checkpoint I/O |
| [adhara_core/updater.py](adhara_core/updater.py) | `OfflineUpdater`, `UpdateReport`, batched `_sequence_loss`, targeted SSE & atomic `RetentionGuard` |
| [adhara_core/trainer.py](adhara_core/trainer.py) | `train_with_expansion`, `sync_optimizer_after_expansion`, `train_episodic_correction_meta`, checkpoint export |
| [adhara_core/audit.py](adhara_core/audit.py) | `anatomy_report`, `transition_ablation_report`, `topology_report`, `cold_subprocess_eval` |
| [adhara_core/baselines.py](adhara_core/baselines.py) | `BaselineDenseTransformer` and `BaselineLayeredMoE` for held-out comparisons |
| [adhara_core/tokenizer.py](adhara_core/tokenizer.py) & [adhara_core/corpus.py](adhara_core/corpus.py) | From-scratch zero-regex `ByteBPETokenizer` and packed corpus loader |
| [adhara_core/serve.py](adhara_core/serve.py) | History-free CLI and FastAPI runtime (`SRGRuntime`, `/api/status`, `/api/chat`) |
| [adhara_core/device_utils.py](adhara_core/device_utils.py) & [adhara_core/numerics.py](adhara_core/numerics.py) | Accelerator abstraction (CUDA/CPU/NPU), autocast, AdamW helpers, and numerical utilities |
| [scripts/train_srg.py](scripts/train_srg.py) & [scripts/run_0.1b_to_0.3b.sh](scripts/run_0.1b_to_0.3b.sh) | Pretraining and meta-training entrypoints |
| [scripts/verify_audit.py](scripts/verify_audit.py) | Inspect route traces and activation counts |
| [scripts/bench_transfer.py](scripts/bench_transfer.py) | Cold, premise-only transfer evaluation |
| [scripts/bench_three_arm.py](scripts/bench_three_arm.py) | Held-out comparison with optional live expansion |
| [tests/](tests/) | Regression tests for routing, updates, training, benchmarks and source policy |
| [LICENSE](LICENSE) | Project license |
