# Adhara · 弧矢七

[中文说明](README_ZH.md) · [Hugging Face checkpoint](https://huggingface.co/hoilai-ltd/Adhara2-0.3B) · [Architecture](ARCHITECTURE.md) · [Experiment data](evaluation/weight_only_audit.json) · [Project history](docs/ADHARA_HISTORY_ZH.md)

Adhara is a PyTorch language model and a set of experiments in learning from conversations. The default chat path gives the model the current question. An admitted turn can change fast weights after generation. Explicit teaching can also train small experts and selected backbone weights under a regression check.

The released **Adhara2-0.3B** checkpoint is the original 20-layer GQA Transformer with Titans-style memory. The repository also contains experimental **Adhara2.5** presets with Gated DeltaNet, sparse attention and optional MoE. These configurations do not describe the public 0.3B weights.

## What the checkpoint actually recalled

| Experiment on the original weights | Result |
| --- | ---: |
| Rank two answers without a write or history | 36/72 |
| Rank them with a fast write and no history | 36/72 |
| Rank them with history alone | 57/72 |
| Reverse the fact and get both rankings right with fast weights alone | 0/36 pairs |
| Generate the exact answer after explicit teaching, fast writes only | 0/36 |
| Generate the exact answer after teaching with guarded updates enabled | 5/36 |
| Generate the exact answer to an unseen paraphrase after those updates | 1/36 |

Ranking uses two opposing facts per question and scores each candidate including EOS. Free generation uses three independent runs of 12 lessons each, 16 greedy tokens per question, and a new process with only the exported model, tokenizer and config. Each run starts from the public base. The two experiments use different protocols. The results show limited recall and little transfer. The separate 64-step memory training trial did not improve history-free ranking and is excluded from the published weights.

## Run a private instance

Use Python 3.11+ with a PyTorch build for the target device. From the GitHub checkout, install the runtime and download only the checkpoint files into a fresh directory. Keep the public copy separate from any writable instance.

```bash
python -m pip install torch -r requirements.txt huggingface_hub
hf download hoilai-ltd/Adhara2-0.3B soul.pt config.json tokenizer.json meta.json --local-dir souls/base
python -m neural.serve --soul-dir souls/base --device auto --read-only --host 127.0.0.1 --port 8766
```

Open [chat](http://127.0.0.1:8766/chat), [memory telemetry](http://127.0.0.1:8766/brain) or [the dashboard](http://127.0.0.1:8766/). A missing checkpoint initializes a random model. For a writable instance, stop the preview, then run the following from the project root.

```bash
python -m scripts.export_model_release --soul-dir souls/base --out-dir souls/personal --personal
python -m neural.serve --soul-dir souls/personal --device auto --online-update-every 4 --auto-sleep-every 64
```

The basic server is for trusted clients. User IDs select fast-weight slots, they do not authenticate callers. Owner updates can affect everyone sharing the slow model. Keep writable instances behind access control. The Space entrypoint uses `--read-only`. A deployment may point `ADHARA_WRITE_POLICY` at an external JSON file of literal exclusions. There is no built-in language blacklist. Numeric checks, trust and repetition limits remain active.

## Chat and learning

| Endpoint | Action |
| --- | --- |
| `POST /api/chat`, `POST /api/chat/stream`, `/ws` | Send `text`. Default `use_history=false`. Pass `recent_turns` as explicit user/reply pairs or opt into the current session. `memorize=false` disables learning for this turn. |
| `POST /v1/chat/completions` | Supplied multi-turn messages are context. Send only the current user message for a history-free test. Use `memorize=false` for auxiliary requests. |
| `POST /api/learning/teach` | Supply `question` and `answer`. A successful write records a training event. Measure recall separately. |
| `POST /api/feedback` | Supply `turn_id` and `value` of 1 or -1, optionally `corrected_target`. |
| `POST /api/learning/prefer` | Supply `prompt`, `chosen` and `rejected`. |
| `POST /api/sleep`, `POST /api/save` | Attempt consolidation or save the active owner model. |

Inference never looks up answers in a question store. The former lookup and injection routes and the `evidence_mode` option have been removed. Old chat threads are not imported into the prompt. Clear any client-supplied messages when comparing weights. A writable session can store replay, feedback and training state. Treat those files **and personalized weights** as private.

To move a learned model, save it first with `POST /api/save`. Export to a new directory with `python -m scripts.export_model_release --soul-dir souls/personal --out-dir souls/portable --personal`. This keeps the owner's learned parameters and dynamic banks and omits training history, other users and runtime state. Public export resets the fast weights and rejects recognizable personal sources. Use only reviewed, non-personal training checkpoints for release. Resetting fast weights cannot erase information learned by the slow model.

## Training and evaluation

```bash
# Provide a separate training corpus in JSONL, JSON or plain text.
python -m neural.trainer --stage pretrain --preset tiny --corpus corpora/train.jsonl --soul-dir souls/experiment --steps 100 --grad-checkpoint --recall-every 8 --transfer-every 32
python -m neural.train_memory --source souls/base --output souls/tune --device cuda --steps 64 --transfer-every 8
python -m neural.eval_recall --soul-dir souls/base --pairs 36 --seed 42 --device cuda --no-generation
python -m scripts.eval_portable --soul-dir souls/base --pairs 6 --seed 42 --device cuda --adapt
python -m neural.eval_continual --soul-dir souls/base --device cuda --chat-sleep --seeds 52 53 54
```

Use `--device cpu` for CPU. The projection tuner targets Titans layers. The full trainer also supports `--stage coconut`, `--stage grpo`, `--fsdp` and activation checkpointing. For a split run, keep `--schedule-steps`, rate settings and world size constant. Each `--steps` value adds steps. Keep serving and optimizer checkpoints separate.

Set `ADHARA_CORPORA_DIR` to an external data directory. Put a nonempty `seeds.jsonl` there for the offline `python scripts/build_corpus.py --smoke` build. A full build downloads datasets. Supply `scripts/synthesize_corpus.py --curriculum` with an external JSON file keyed by category and language (`zh` and `en`), each with `system`, `prompt` and `themes`. The hardware training scripts accept `ADHARA_PREF_PAIRS` for the preference file and `ADHARA_EVAL_PROMPT` for generation checks. Optional paired recall training data comes from `ADHARA_RECALL_DATA`.

- [Memory objectives and reproducible controls](spec/memory_recall.md) describe external training data and evaluation splits.
- [Online learning and sleep](spec/continual_learning.md) describes opt-in behavior, regression checks and privacy.
- [Architecture roadmap](docs/ADHARA_FRONTIER_ROADMAP.md) describes research directions.
- [Contribution guide](CONTRIBUTING.md) covers the test suite and the source policy. The scanner preserves the legacy `regex_version` field for compatibility.

[Apache-2.0](LICENSE) · [GitHub source](https://github.com/umr-xiaomai/Adhara)
