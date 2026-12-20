"""Train only neural memory projections against paired, history-free queries."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .device_utils import make_grad_scaler
from .memory_layer import NeuralLongTermMemory
from .model import AdharaNeuralBrain
from .trainer import _backward_recall_pair


def run(source: Path, output: Path, *, device: str, steps: int, lr: float, seed: int, transfer_every: int):
    if steps < 1 or not math.isfinite(lr) or lr <= 0 or transfer_every < 0:
        raise ValueError("invalid training settings")
    if source.resolve() == output.resolve() or output.exists() and any(output.iterdir()):
        raise ValueError("use a fresh output directory")
    if not (source / "tokenizer.json").is_file():
        raise FileNotFoundError("source tokenizer required")
    torch.manual_seed(seed)
    dev = torch.device(device)
    model, tokenizer, _ = AdharaNeuralBrain.load_soul(source, device=dev, dtype=torch.float32)
    model.requires_grad_(False)
    trainable = []
    for layer in model.blocks:
        mem = layer.memory
        if isinstance(mem, NeuralLongTermMemory):
            for proj in (mem.q_proj, mem.k_proj, mem.v_proj, mem.o_proj, mem.gate_proj):
                proj.requires_grad_(True)
                trainable.extend(proj.parameters())
    if not trainable:
        raise ValueError("this training mode requires neural fast-memory layers")
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    scaler = make_grad_scaler(dev, enabled=False)
    # Long transfer episodes retain several full fast states per layer.
    # Recompute block activations during backward to bound GPU usage.
    model.gradient_checkpointing = True
    model.train()
    counts = [0, 0]
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        transfer = bool(transfer_every and step % transfer_every == 0)
        loss = _backward_recall_pair(
            model, tokenizer, pair_index=counts[transfer], seed=seed, device=dev,
            amp_dtype=None, scaler=scaler, weight=1.0, transfer=transfer,
        )
        if not torch.isfinite(loss):
            raise ValueError("nonfinite retrieval loss")
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        counts[transfer] += 1
        if step == 1 or step % 10 == 0 or step == steps:
            print(json.dumps(dict(step=step, loss=loss.item(), norm=norm.item(), transfer=transfer)), flush=True)
    model.sync_live_memory_from_init()
    model.save_soul(output, tokenizer=tokenizer, extra_meta=dict(
        memory_tuning_steps=steps, recall_pairs=counts[0], transfer_pairs=counts[1],
        seed=seed, lr=lr, transfer_every=transfer_every, trainable_params=sum(p.numel() for p in trainable),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--transfer-every", type=int, default=8)
    run(**vars(parser.parse_args()))
