---
license: apache-2.0
language:
  - zh
  - en
pipeline_tag: text-generation
library_name: pytorch
tags:
  - adhara2
  - continual-learning
  - dynamic-memory
  - titans
  - micro-experts
  - pytorch
---

# Adhara2-0.3B

[Source](https://github.com/umr-xiaomai/Adhara) · [中文说明](https://github.com/umr-xiaomai/Adhara/blob/main/README_ZH.md) · [Measurements](evaluation/weight_only_audit.json) · [Protocol](spec/memory_recall.md)

Adhara2-0.3B is a Chinese and English experimental causal language model by HoiLai. It uses custom PyTorch code, a byte BPE tokenizer and per-layer neural fast weights. The bundled source supports both read-only generation and private, supervised learning.

**This update changes the runtime, training tools and evaluations.** The original checkpoint, tokenizer, configuration and training metadata remain at their published values. The original bundle is available at [revision a1e8350](https://huggingface.co/hoilai-ltd/Adhara2-0.3B/tree/a1e835027c443836c61172f021994f42872a1ff9). The code also contains Adhara2.5 research presets. Loading this checkpoint reconstructs Adhara2.

## Checkpoint

| Field | Value |
| --- | --- |
| File | `soul.pt`, format 4, BF16 base weights |
| SHA-256 | `c70a557008cfb7fe344eaa5654285e8d4f90a00084e16ee3c0234782dbba537b` |
| Architecture | 20 Transformer layers, width 1,024, 16 query heads, 4 KV heads, SwiGLU |
| Training context | 4,096 tokens, local window 4,096, global attention every fourth layer |
| Vocabulary | 32,768 byte BPE tokens including structural markers |
| Parameters | 342,402,160 slow + 20,971,520 live fast weights = 363,373,680, excluding momentum |
| Fast memory | Titans-style two-matrix memory, 512 input and 1,024 hidden dimensions |
| Original training record | 47,500 steps, 3,112,960,000 token presentations and 459 preference pairs, 2 preference epochs |

The original project record describes training from scratch on mixed language, dialogue, reasoning and synthetic data. The historical recipe included curated examples and preference data. Removing those files from this release leaves their possible influence on the trained weights intact. The complete original training corpus is unavailable in this bundle. The `meta.json` validation and preference numbers are historical training diagnostics.

## Weight-only results

The default chat path supplies only the current user request. It does not fetch an answer from a text ledger or insert generated teaching templates. Explicit history remains available. The hosted model files contain the base state, with no personal adaptation from the experiments below.

| Candidate ranking, 36 opposing pairs, seed 42 | Correct branches | Both directions correct |
| --- | ---: | ---: |
| No history or write | 36/72 | 0/36 |
| Fast writes only | 36/72 | 0/36 |
| History only | 57/72 | 21/36 |
| Both | 57/72 | 21/36 |

A separate 64-step trial optimized 42,026,320 projection parameters on 56 random binding pairs and 8 transfer pairs. It remained at 36/72 and 0/36 with fast memory alone. The experimental weights were not released.

| Greedy free generation after explicit teaching | Original questions | Held-out rewordings |
| --- | ---: | ---: |
| Before teaching | 0/36 | 0/36 |
| After fast writes alone | 0/36 | 0/36 |
| With guarded online adaptation | 5/36 | 1/36 |
| After reloading the adapted export | 5/36 | 1/36 |
| After resetting its fast memory | 5/36 | 1/36 |

Each of three seeds (42, 137, 2026) starts with a fresh base and 12 labeled questions. The test uses a 16-token greedy limit and exact match after trimming whitespace. With adaptation enabled, 34 of 36 candidate updates passed the guard. Across the two conditions and three seeds the fresh reader process reproduced the first-step logits and decoded answers on all 144 queries. The reader used only the current question and the three portable files. The test used FP32 on an RTX 3060. Checkpoint fidelity and accurate recall are separate measurements.

A chat-only arithmetic trial used three seeds, three unlabeled user questions per run, and three guarded practice cycles per run. Each run added 1,966,080 parameters. All nine updates passed their local checks. Exact answers on 72 held-out trials stayed at zero, even as mean answer loss decreased in each run. The practice system can generate and verify arithmetic examples. This experiment provides no evidence of broad autonomous skill acquisition.

See [the detailed results](evaluation/weight_only_audit.json). The older `eval_recall.json`, `eval_lifetime.json` and `eval_results/v101_continual_growth_audit.json` describe earlier evaluations. The historical lifecycle test used a different sleep protocol.

## Run

Install PyTorch for the target device. From a checkout of the [source repository](https://github.com/umr-xiaomai/Adhara), run the following commands. The same source is included in this model repository.

```bash
python -m pip install torch -r requirements.txt huggingface_hub
hf download hoilai-ltd/Adhara2-0.3B soul.pt config.json tokenizer.json meta.json --local-dir souls/base
python -m neural.serve --soul-dir souls/base --device auto --read-only --host 127.0.0.1 --port 8766
```

Open `http://127.0.0.1:8766/chat`. From a complete model snapshot, you may instead pass `--soul-dir .` in read-only mode. Starting the server in an empty directory creates a randomly initialized model.

Use a fresh personal directory to test learning. Save via `POST /api/save` before exporting learned weights. The second command below enables periodic owner updates and immediate attempts after explicit teaching.

```bash
python -m scripts.export_model_release --soul-dir souls/base --out-dir souls/personal --personal
python -m neural.serve --soul-dir souls/personal --device auto --online-update-every 4
```

[Online learning and export](spec/continual_learning.md) · [Docker Space](deploy/hf_space/README.md) · [Apache-2.0](LICENSE)

## Limitations and responsible use

This small model can generate incorrect, repetitive or fabricated content. It can forget lessons and overfit to a question's wording. Use it for research with non-sensitive data. The server does not authenticate user IDs. Protect writable endpoints, separate private models from public instances and review training data before use. The release has no built-in semantic denylist. Public previews should use a clean, read-only source. Training records and personal weights can both disclose user data. Never publish a personal directory or assume that resetting fast weights removes information learned by other parameters.
