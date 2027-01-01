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
from torch.distributed.fsdp import (
    FullOptimStateDictConfig,
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.nn.parallel import DistributedDataParallel

from .streaming import TokenShards
from .config import SRGConfig
from .updater import OfflineUpdater

PARALLELISM_MODES = ("ddp", "fsdp_zero2", "fsdp_zero3")


def layout():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def is_fsdp(network) -> bool:
    return isinstance(network, FSDP)


def wrap(model, device, parallelism: str = "ddp", *, param_dtype: torch.dtype | None = None):
    if parallelism not in PARALLELISM_MODES:
        raise ValueError(f"unknown parallelism {parallelism!r}; expected one of {PARALLELISM_MODES}")
    if layout()[1] == 1:
        return model
    if parallelism == "ddp":
        # Both the active subgraph and the trainable page set can change.
        ids = [device.index] if device.type in ("cuda", "npu") and device.index is not None else None
        kwargs = {"forward_sync_buffers": False} if "forward_sync_buffers" in inspect.signature(
            DistributedDataParallel).parameters else {"broadcast_buffers": False}
        return DistributedDataParallel(model, device_ids=ids, **kwargs,
                                       find_unused_parameters=True, gradient_as_bucket_view=True)
    if device.type not in ("cuda", "npu"):
        raise ValueError("FSDP parallelism requires a CUDA or NPU accelerator")
    from .model import FixedStageOp, MTPStage

    strategy = (
        ShardingStrategy.SHARD_GRAD_OP if parallelism == "fsdp_zero2" else ShardingStrategy.FULL_SHARD
    )
    fsdp_kwargs: dict = {
        "sharding_strategy": strategy,
        "device_id": device,
        "use_orig_params": True,
        "auto_wrap_policy": ModuleWrapPolicy({FixedStageOp, MTPStage}),
        "limit_all_gathers": True,
    }
    if param_dtype == torch.bfloat16:
        # Keep routing/SSE control buffers in FP32 while sharding/gathering weights in BF16 (crucial at 8B-A1B).
        fsdp_kwargs["mixed_precision"] = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
        )
    return FSDP(model, **fsdp_kwargs)


def clip_grad_norm(network, model, max_norm: float) -> torch.Tensor:
    if is_fsdp(network):
        return network.clip_grad_norm_(max_norm)
    trainable = [p for p in model.parameters() if p.requires_grad]
    return torch.nn.utils.clip_grad_norm_(trainable, max_norm)


def full_state_dict(network, model, *, rank0_only: bool = True) -> dict[str, torch.Tensor]:
    if not is_fsdp(network):
        return model.state_dict()
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=rank0_only)
    with FSDP.state_dict_type(network, StateDictType.FULL_STATE_DICT, cfg):
        return network.state_dict()


def unwrap_fsdp_model(network, model, device):
    """Gather full unsharded weights back onto ``model`` after dropping FSDP."""
    if not is_fsdp(network):
        return model
    from .model import AdharaSRG

    full_sd = full_state_dict(network, model, rank0_only=False)
    meta = dict(
        num_pages=model.unit_pool.num_pages,
        num_children=len(model.unit_pool.bifurcation_children),
        int8_frozen_pages=[p.is_int8_frozen for p in model.unit_pool.pages],
        state_dict=full_sd,
        writer=model.online_write_trained,
    )
    cfg = model.config
    grad_ckpt = model.gradient_checkpointing
    was_training = model.training
    fresh = AdharaSRG(cfg)
    OfflineUpdater._restore_full_snapshot(fresh, meta)
    fresh.online_write_trained = meta["writer"]
    fresh.gradient_checkpointing = grad_ckpt
    fresh.to(device)
    fresh.train(was_training)
    model.__dict__.clear()
    model.__dict__.update(fresh.__dict__)
    return model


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
    skip = {
        "resume_from",
        "resume_weights_only",
        "elastic_resume",
        "checkpoint_path",
        "checkpoint_every",
        "stop_after",
        "max_wall_minutes",
        "log_every",
        "device",
    }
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


def save_training(config, model, optimizer, scaler, rng, stream, step, losses, events, probe, network=None):
    rank, world = layout()
    device = model.tok_emb.weight.device
    npu_state = torch.npu.get_rng_state(device) if device.type == "npu" and hasattr(torch, "npu") else None
    local = dict(cpu=torch.get_rng_state(), python=random.getstate(), sampler=rng.getstate(),
                 cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                 npu=npu_state,
                 cursor=_cursor(stream), probe=tuple(p.cpu() for p in probe))
    ranks = [None] * world
    if world > 1:
        dist.all_gather_object(ranks, local)
    else:
        ranks[0] = local
    fsdp_mode = bool(network is not None and is_fsdp(network))
    if fsdp_mode:
        model_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        optim_cfg = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(network, StateDictType.FULL_STATE_DICT, model_cfg, optim_cfg):
            state_dict = network.state_dict()
            optim_state = FSDP.optim_state_dict(network, optimizer)
        opt_names = []
    else:
        state_dict = model.state_dict()
        optim_state = optimizer.state_dict()
        opt_names = _optimizer_names(model, optimizer)
    if rank == 0:
        path = Path(config.checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(format="srg_training_v1", config=model.config.to_dict(), settings=_settings(config),
                       world_size=world,
                       global_batch_sequences=world * int(config.batch_size) * int(config.grad_accum),
                       num_pages=model.unit_pool.num_pages, state_dict=state_dict,
                       num_children=len(model.unit_pool.bifurcation_children),
                       optimizer_names=opt_names,
                       fsdp=fsdp_mode,
                       int8_frozen_pages=[p.is_int8_frozen for p in model.unit_pool.pages],
                       writer=model.online_write_trained, optimizer=optim_state,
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
    src = Path(config.resume_from)
    if getattr(config, "resume_weights_only", False):
        if src.is_dir():
            cfg = SRGConfig.load(src / "config.json")
            payload = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
            if payload.get("format") not in ("adhara_srg_v3", "adhara_srg_v4"):
                raise ValueError(f"unsupported checkpoint format: {payload.get('format')!r}")
            state = dict(
                config=cfg.to_dict(),
                num_pages=payload["num_pages"],
                num_children=payload.get("num_children", 0),
                int8_frozen_pages=payload.get("int8_frozen_pages", [False] * int(payload["num_pages"])),
                state_dict=payload["state_dict"],
                writer=payload.get("online_write_trained") is True,
            )
        else:
            state = torch.load(src, map_location="cpu", weights_only=True)
            if state.get("format") != "srg_training_v1":
                raise ValueError(f"unsupported training state format: {state.get('format')!r}")
        if SRGConfig.from_dict(state["config"]).to_dict() != model.config.to_dict():
            raise ValueError("incompatible model config for portable resume")
        OfflineUpdater._restore_full_snapshot(model, state)
        model.online_write_trained = bool(state.get("writer", False))
        if isinstance(stream, TokenShards) and state.get("ranks"):
            stream.load_state_dict(state["ranks"][0]["cursor"])
        return None
    state = torch.load(src, map_location="cpu", weights_only=True)
    if state.get("format") != "srg_training_v1":
        raise ValueError("incompatible training state format")
    if SRGConfig.from_dict(state["config"]).to_dict() != model.config.to_dict():
        raise ValueError("incompatible model config for training resume")

    elastic = bool(getattr(config, "elastic_resume", False))
    cur_settings = _settings(config)
    saved_settings = state["settings"]

    if not elastic:
        if saved_settings != cur_settings or len(state["ranks"]) != world:
            raise ValueError("incompatible training schedule, model or world size")
        local = state["ranks"][rank]
        if isinstance(stream, TokenShards):
            stream.load_state_dict(local["cursor"])
        elif local["cursor"] != _cursor(stream):
            raise ValueError("training data changed")
        OfflineUpdater._restore_full_snapshot(model, state)
        model.online_write_trained = state["writer"]
        return state

    # Elastic multi-GPU resume (e.g. 2 <-> 3 <-> 4 GPUs across 24h Slurm jobs):
    # preserve full AdamW moments and exact global batch geometry without fixing world_size.
    saved_world = int(state.get("world_size", len(state["ranks"])))
    saved_global = int(
        state.get(
            "global_batch_sequences",
            saved_world * int(saved_settings["batch_size"]) * int(saved_settings["grad_accum"]),
        )
    )
    cur_global = world * int(config.batch_size) * int(config.grad_accum)
    if cur_global != saved_global:
        raise ValueError(
            f"elastic resume requires identical global batch sequences: "
            f"saved={saved_global}, current={cur_global} "
            f"(world={world} * batch_size={config.batch_size} * grad_accum={config.grad_accum})"
        )
    elastic_ignore = {"batch_size", "grad_accum", "parallelism", "deterministic"}
    if saved_settings.get("lr_schedule") == "wsd" and cur_settings.get("lr_schedule") == "wsd":
        # WSD allows extending or triggering decay when resuming from the stable plateau.
        elastic_ignore.update({"steps", "decay_steps"})
    for key in set(saved_settings) | set(cur_settings):
        if key in elastic_ignore:
            continue
        if saved_settings.get(key) != cur_settings.get(key):
            raise ValueError(f"incompatible elastic resume setting {key!r}: saved={saved_settings.get(key)!r}, current={cur_settings.get(key)!r}")
    if int(state["step"]) > int(config.steps):
        raise ValueError(f"restored step {state['step']} exceeds target steps {config.steps}")

    ref_rank = state["ranks"][rank] if rank < len(state["ranks"]) else state["ranks"][0]
    if isinstance(stream, TokenShards):
        stream.load_state_dict(state["ranks"][0]["cursor"])
    elif ref_rank["cursor"] != _cursor(stream):
        raise ValueError("training data changed")
    OfflineUpdater._restore_full_snapshot(model, state)
    model.online_write_trained = state["writer"]
    state["_elastic"] = True
    return state


def _optimizer_names(model, optimizer):
    names = {param: name for name, param in model.named_parameters()}
    return [[names[param] for param in group["params"]] for group in optimizer.param_groups]


def restore_progress(state, optimizer, scaler, rng, device, model=None, network=None):
    rank, _ = layout()
    has_rank_state = rank < len(state["ranks"])
    local = state["ranks"][rank] if has_rank_state else state["ranks"][0]
    if network is not None and is_fsdp(network) and state.get("fsdp"):
        model_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        optim_cfg = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(network, StateDictType.FULL_STATE_DICT, model_cfg, optim_cfg):
            sharded_opt = FSDP.optim_state_dict_to_load(network, optimizer, state["optimizer"])
            optimizer.load_state_dict(sharded_opt)
    elif network is not None and is_fsdp(network) and not state.get("fsdp"):
        # Cross-parallelism elastic resume (e.g. DDP -> FSDP): rebuild FSDP-sharded optimizer state from full dict.
        model_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        optim_cfg = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(network, StateDictType.FULL_STATE_DICT, model_cfg, optim_cfg):
            sharded_opt = FSDP.optim_state_dict_to_load(network, optimizer, state["optimizer"])
            optimizer.load_state_dict(sharded_opt)
    else:
        if model is not None and "optimizer_names" in state and state["optimizer_names"] and not state.get("fsdp"):
            params = dict(model.named_parameters())
            for group, names in zip(optimizer.param_groups, state["optimizer_names"], strict=True):
                group["params"] = [params[name] for name in names]
        optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    if has_rank_state and not state.get("_elastic"):
        rng.setstate(local["sampler"])
        random.setstate(local["python"])
        torch.set_rng_state(local["cpu"])
        if local["cuda"] is not None:
            torch.cuda.set_rng_state(local["cuda"], device)
        if local.get("npu") is not None and hasattr(torch, "npu"):
            torch.npu.set_rng_state(local["npu"], device)
    elif has_rank_state and state.get("_elastic"):
        rng.setstate(local["sampler"])
        random.setstate(local["python"])
        torch.set_rng_state(local["cpu"])
        if local["cuda"] is not None and device.type == "cuda":
            torch.cuda.set_rng_state(local["cuda"], device)
    else:
        # Newly added rank after scaling up GPU count: derive deterministic rank-unique RNG stream.
        seed = int(state["settings"].get("seed", 42)) + int(state.get("step", 0)) * 997 + rank
        rng.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
    return tuple(p.to(device) for p in local["probe"])
