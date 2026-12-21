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
from .config import SRGConfig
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
        # Resize before tensor collectives. Only the leader needs to make cuts.
        n = torch.tensor(len(model.unit_pool.bifurcation_children), device=model.tok_emb.weight.device)
        dist.broadcast(n, 0)
        model.unit_pool.prepare_children(int(n))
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


def rebuild_after_bifurcation(model, optimizer, splits):
    """Call on all ranks after dropping the previous DDP wrapper, between steps."""
    pool = model.unit_pool
    old = pool.bifurcation_children
    rank, world = layout()
    error = [None]
    if rank == 0:
        try:
            for source, direction, threshold in splits:
                pool.split_bifurcation(source, direction, threshold)
        except Exception as exc:
            pool.bifurcation_children = old
            error[0] = str(exc)
    if world > 1:
        dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise ValueError(error[0])
    sync_routing(model, complete=True)
    new = pool.bifurcation_children
    if new is not old:
        for name in new.names:
            prev, param = getattr(old, name), getattr(new, name)
            if prev is None:
                optimizer.param_groups[0]["params"].append(param)
                continue
            for group in optimizer.param_groups:
                group["params"] = [param if p is prev else p for p in group["params"]]
            state = optimizer.state.pop(prev, {})
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and value.shape == prev.shape:
                    expanded = value.new_zeros(param.shape)
                    expanded[:len(old)].copy_(value)
                    state[key] = expanded
            optimizer.state[param] = state
    return wrap(model, model.tok_emb.weight.device)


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
                       num_children=len(model.unit_pool.bifurcation_children),
                       optimizer_names=_optimizer_names(model, optimizer),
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
            or SRGConfig.from_dict(state["config"]).to_dict() != model.config.to_dict() or len(state["ranks"]) != world):
        raise ValueError("incompatible training schedule, model or world size")
    local = state["ranks"][rank]
    if isinstance(stream, TokenShards):
        stream.load_state_dict(local["cursor"])
    elif local["cursor"] != _cursor(stream):
        raise ValueError("training data changed")
    OfflineUpdater._restore_full_snapshot(model, state)
    model.online_write_trained = state["writer"]
    return state


def _optimizer_names(model, optimizer):
    names = {param: name for name, param in model.named_parameters()}
    return [[names[param] for param in group["params"]] for group in optimizer.param_groups]


def restore_progress(state, optimizer, scaler, rng, device, model=None):
    local = state["ranks"][layout()[0]]
    if model is not None and "optimizer_names" in state:
        params = dict(model.named_parameters())
        for group, names in zip(optimizer.param_groups, state["optimizer_names"], strict=True):
            group["params"] = [params[name] for name in names]
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    rng.setstate(local["sampler"])
    random.setstate(local["python"])
    torch.set_rng_state(local["cpu"])
    if local["cuda"] is not None:
        torch.cuda.set_rng_state(local["cuda"], device)
    return tuple(p.to(device) for p in local["probe"])
