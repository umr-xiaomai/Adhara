"""Distributed training state, including per-rank RNGs and stream cursors."""
import hashlib
import inspect
import os
import random
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .streaming import TokenShards
from .updater import OfflineUpdater


def layout():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def wrap(model, device):
    if layout()[1] == 1:
        return model
    # Both the active subgraph and the trainable page set can change.
    ids = [device.index] if device.type == "cuda" else None
    kwargs = {"forward_sync_buffers": False} if "forward_sync_buffers" in inspect.signature(
        DistributedDataParallel).parameters else {"broadcast_buffers": False}
    return DistributedDataParallel(model, device_ids=ids, **kwargs,
                                   find_unused_parameters=True, gradient_as_bucket_view=True)


@torch.no_grad()
def sync_routing(model, complete=False):
    _, world = layout()
    if world == 1:
        return
    if complete:
        for tensor in model.state_dict().values():
            if tensor.numel():
                dist.broadcast(tensor, 0)
        return
    stats = [model.sequence_ops.usage_ema, model.sequence_ops.balance_bias]
    for page in model.unit_pool.pages:
        stats.extend((page.usage_ema, page.balance_bias, page.variance_ema, page.variance_axis))
    # Coalesce statistics so a page does not add collective launches.
    packed = torch.cat([v.flatten() for v in stats])
    dist.all_reduce(packed)
    packed.div_(world)
    for v, shared in zip(stats, packed.split([v.numel() for v in stats])):
        v.copy_(shared.view_as(v))


def _settings(config):
    skip = {"resume_from", "checkpoint_path", "checkpoint_every", "stop_after", "log_every", "device"}
    settings = {k: v for k, v in asdict(config).items() if k not in skip}
    settings["deterministic"] = torch.are_deterministic_algorithms_enabled()
    return settings


def _cursor(stream):
    if isinstance(stream, TokenShards):
        return stream.state_dict()
    h = hashlib.sha256()
    for chunk in stream.split(1 << 20):
        h.update(chunk.detach().cpu().contiguous().numpy().tobytes())
    return dict(tensor=h.hexdigest(), dtype=str(stream.dtype))


def save_training(config, model, optimizer, scaler, rng, stream, step, losses, events, probe):
    rank, world = layout()
    device = model.tok_emb.weight.device
    local = dict(cpu=torch.get_rng_state(), python=random.getstate(), sampler=rng.getstate(),
                 cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                 cursor=_cursor(stream), probe=tuple(p.cpu() for p in probe))
    ranks = [None] * world
    if world > 1:
        dist.all_gather_object(ranks, local)
    else:
        ranks[0] = local
    if rank == 0:
        path = Path(config.checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(format="srg_training_v1", config=model.config.to_dict(), settings=_settings(config),
                       num_pages=model.unit_pool.num_pages, state_dict=model.state_dict(),
                       int8_frozen_pages=[p.is_int8_frozen for p in model.unit_pool.pages],
                       writer=model.online_write_trained, optimizer=optimizer.state_dict(),
                       scaler=scaler.state_dict(), step=step, ranks=ranks, losses=losses, events=events)
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            target = Path(folder) / "state.pt"
            with target.open("wb") as output:
                torch.save(payload, output)
                output.flush()
                os.fsync(output.fileno())
            os.replace(target, path)
    if world > 1:
        dist.barrier()


def load_training(config, model, stream):
    rank, world = layout()
    state = torch.load(config.resume_from, map_location="cpu", weights_only=True)
    if (state.get("format") != "srg_training_v1" or state["settings"] != _settings(config)
            or state["config"] != model.config.to_dict() or len(state["ranks"]) != world):
        raise ValueError("incompatible training schedule, model or world size")
    local = state["ranks"][rank]
    if isinstance(stream, TokenShards):
        stream.load_state_dict(local["cursor"])
    elif local["cursor"] != _cursor(stream):
        raise ValueError("training data changed")
    OfflineUpdater._restore_full_snapshot(model, state)
    model.online_write_trained = state["writer"]
    return state


def restore_progress(state, optimizer, scaler, rng, device):
    local = state["ranks"][layout()[0]]
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    rng.setstate(local["sampler"])
    random.setstate(local["python"])
    torch.set_rng_state(local["cpu"])
    if local["cuda"] is not None:
        torch.cuda.set_rng_state(local["cuda"], device)
    return tuple(p.to(device) for p in local["probe"])
