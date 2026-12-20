---
title: Adhara2 Live Neural Brain
emoji: ✨
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
license: apache-2.0
pinned: false
short_description: Read-only preview of the Adhara2 research model
---

# Adhara2 Space preview

Use the repository root as the Docker build context. Copy `deploy/hf_space/Dockerfile` and this README to the Space root. Keep `neural/`, `evaluation/`, `requirements.txt` and `deploy/hf_space/entrypoint.py` in place.

Set `ADHARA_HF_REPO` to `hoilai-ltd/Adhara2-0.3B` to load the public model. Optionally pin `ADHARA_HF_REVISION` to a commit. The entrypoint downloads `soul.pt`, `config.json`, `tokenizer.json` and optional training metadata. Choose a fresh `ADHARA_SOUL_DIR` when changing the revision because existing files are reused. Without a repository or base URL, a fresh container starts with randomly initialized `tiny` weights.

Use `ADHARA_DEVICE=cpu` and `ADHARA_DTYPE=fp32` for the default CPU configuration. GPU deployments can specify `cuda` and a supported precision.

The entrypoint enables `--read-only`. It blocks learning, sleep, saving and structural changes. Serve clean base weights only. For personal learning run a separate private instance with access control. Open `/chat` for conversation, `/brain` for telemetry or `/` for the dashboard.
