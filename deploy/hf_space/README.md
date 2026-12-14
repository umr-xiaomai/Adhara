---
title: Adhara2 Live Neural Brain
emoji: ✨
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
license: apache-2.0
pinned: false
short_description: HoiLai Adhara2 — from-scratch, self-growing, live-weight neural brain
---

# Adhara2 — Hugging Face Space Demo

This folder packages **HoiLai Adhara2 (弧矢七)** as a ready-to-deploy **Docker Space** (works on Hugging Face's free `CPU basic` tier as well as GPU Spaces).

## How to Deploy to a Hugging Face Space

1. Create a new Space under [`hoilai-ltd`](https://huggingface.co/hoilai-ltd) with **SDK = Docker** and **License = Apache-2.0**.
2. Copy the repository root plus `deploy/hf_space/Dockerfile` (to root `Dockerfile`) and this `deploy/hf_space/README.md` (to root `README.md`) into your Space repo.
3. In the Space **Settings → Variables**, configure:
   - `ADHARA_HF_REPO` (optional): e.g. `hoilai-ltd/Adhara2-363M-Preview` — downloaded at container boot via plain HTTPS (`urllib.request`, zero external LLM libraries).
   - `ADHARA_HF_REVISION` (optional, default `main`): branch/tag/commit of the weight repository.
   - `ADHARA_PRESET` (optional, default `tiny`): fallback preset if `ADHARA_HF_REPO` is empty so the interactive `/chat` and `/brain` UI still boots cleanly.
   - `ADHARA_DEVICE` (optional, default `cpu`): `cpu` or `cuda` (for GPU Spaces).
   - `ADHARA_DTYPE` (optional, default `fp32`): `fp32` on CPU, `bf16` on Ampere+ GPU.

## Public Space Safety Defaults

- The entrypoint launches with `--auto-save-every 0 --auto-sleep-every 0` so multi-user public visits stay isolated inside per-user in-memory slots without mutating the base checkpoint.
- Open `/chat` for the live chat interface, `/brain` for the real-time Titans fast-weight visualizer, and `/` for the telemetry overview.
