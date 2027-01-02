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
    eff_max = float("inf") if float(max_norm) <= 0.0 else float(max_norm)
    if is_fsdp(network):
        return network.clip_grad_norm_(eff_max)
    trainable = [p for p in model.parameters() if p.requires_grad]
    return torch.nn.utils.clip_grad_norm_(trainable, eff_max)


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

    ep_mem = model.episodic_memory
    if ep_mem is not None:
        # P1-R6-04C: Hold write freeze across gather + ownership swap so zero online mutations
        # can slip between version validation and model.__dict__ replacement!
        with ep_mem.freeze_writes():
            ep_ver_before = ep_mem.mutation_version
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
            defer_stats = bool(getattr(model, "_defer_stats_to_step", False))
            routing_overrides = model.export_routing_overrides()
            ep_snap = ep_mem.export_atomic_snapshot()
            if ep_snap["mutation_version"] != ep_ver_before:
                raise RuntimeError("concurrent episodic_memory mutation detected during FSDP unwrap_fsdp_model gather")
            fresh = AdharaSRG(cfg)
            OfflineUpdater._restore_full_snapshot(fresh, meta)
            if fresh.episodic_memory is not None:
                fresh.episodic_memory.load_spans(ep_snap["spans"])
                fresh.episodic_memory.load_metadata(ep_snap["meta"])
            fresh.online_write_trained = meta["writer"]
            fresh.gradient_checkpointing = grad_ckpt
            fresh._defer_stats_to_step = defer_stats
            fresh.load_routing_overrides(routing_overrides)
            fresh.to(device)
            fresh.train(was_training)
            # P1-R6-04C: Permanently retire the superseded memory instance BEFORE releasing
            # freeze_writes so paused threads waiting on old._mem_lock can never silently write
            # to the discarded object after ownership moves to fresh!
            ep_mem.retire_forever()
            model.__dict__.clear()
            model.__dict__.update(fresh.__dict__)
            return model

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
    defer_stats = bool(getattr(model, "_defer_stats_to_step", False))
    routing_overrides = model.export_routing_overrides()
    fresh = AdharaSRG(cfg)
    OfflineUpdater._restore_full_snapshot(fresh, meta)
    fresh.online_write_trained = meta["writer"]
    fresh.gradient_checkpointing = grad_ckpt
    fresh._defer_stats_to_step = defer_stats
    fresh.load_routing_overrides(routing_overrides)
    fresh.to(device)
    fresh.train(was_training)
    model.__dict__.clear()
    model.__dict__.update(fresh.__dict__)
    return model


@torch.no_grad()
def sync_routing(model, complete=False):
    rank, world = layout()
    if world == 1:
        return
    if complete:
        # Synchronize page count, INT8 freeze states, and bifurcation children BEFORE tensor broadcasts
        # so multi-GPU SSE growth or freezing can never deadlock on mismatched state_dict lengths.
        from .unit_pool import UnitPage

        dev = model.tok_emb.weight.device
        dtype = model.tok_emb.weight.dtype
        meta_obj = (
            [
                model.unit_pool.num_pages,
                [p.is_int8_frozen for p in model.unit_pool.pages],
                len(model.unit_pool.bifurcation_children),
            ]
            if rank == 0
            else [None, None, None]
        )
        dist.broadcast_object_list(meta_obj, src=0)
        target_pages, target_frozen, target_children = int(meta_obj[0]), list(meta_obj[1]), int(meta_obj[2])
        cfg = model.config
        while len(model.unit_pool.pages) > target_pages:
            model.unit_pool.pages.pop(-1)
        while len(model.unit_pool.pages) < target_pages:
            model.unit_pool.pages.append(
                UnitPage(
                    cfg.page_size,
                    cfg.d_model,
                    cfg.d_routing,
                    cfg.unit_rank,
                    cfg.n_steps,
                    active_count=0,
                    writable_count=0,
                    config=cfg,
                ).to(device=dev, dtype=dtype)
            )
        for page, should_freeze in zip(model.unit_pool.pages, target_frozen):
            if should_freeze and not page.is_int8_frozen:
                page.freeze_page_int8()
            elif not should_freeze and page.is_int8_frozen:
                page.unfreeze_page(dtype=dtype)
        model.unit_pool.prepare_children(target_children)
        model.unit_pool._meta_cache = None
        for tensor in model.state_dict().values():
            if tensor.numel():
                dist.broadcast(tensor, 0)
        return
    stats = [model.sequence_ops.usage_ema, model.sequence_ops.balance_bias]
    for page in model.unit_pool.pages:
        stats.extend((page.usage_ema, page.balance_bias, page.variance_ema, page.variance_axis))
    # Coalesce floating-point statistics so a page does not add collective launches.
    packed = torch.cat([v.flatten() for v in stats])
    dist.all_reduce(packed)
    packed.div_(world)
    for v, shared in zip(stats, packed.split([v.numel() for v in stats])):
        v.copy_(shared.view_as(v))
    # Synchronize discrete twin-unbinding state (MIN: -1 < valid_gid, and smaller TTL wins).
    pair_ids = torch.cat([p.paired_global_id for p in model.unit_pool.pages])
    pair_ttls = torch.cat([p.pair_ttl for p in model.unit_pool.pages])
    dist.all_reduce(pair_ids, op=dist.ReduceOp.MIN)
    dist.all_reduce(pair_ttls, op=dist.ReduceOp.MIN)
    dist.all_reduce(model.unit_pool.pair_flush_step, op=dist.ReduceOp.MAX)
    offset = 0
    for page in model.unit_pool.pages:
        n = page.page_size
        page.paired_global_id.copy_(pair_ids[offset : offset + n])
        page.pair_ttl.copy_(pair_ttls[offset : offset + n])
        page.pair_max_ttl.masked_fill_(page.paired_global_id < 0, 0)
        offset += n


@torch.no_grad()
def sync_and_flush_routing_stats(model, *, advance_pair_ttl: bool = True) -> int:
    """All-reduce raw additive routing counts/Oja sums across ranks before applying one exact update.

    Eliminates post-sign averaging bias (``avg(sign(rho - u_r)) != sign(rho - avg(u_r))``) and
    Oja unit-vector cancellation under multi-GPU training, while advancing SSE pair TTL exactly
    once per successful optimizer step.
    """
    _, world = layout()
    raw = model._extract_pending_raw_stats()
    cached_keys: torch.Tensor | None = None
    if raw is not None:
        cached_keys = raw["all_keys"]
        op_counts = raw["op_counts"]
        op_tokens = raw["op_tokens"]
        unit_counts = raw["unit_counts"]
        unit_tokens = raw["unit_tokens"]
        var_sum = raw["var_sum"]
        oja_step = raw["oja_step"]
        if world > 1:
            parts = [op_counts, op_tokens, unit_counts, unit_tokens, var_sum, oja_step.flatten()]
            packed = torch.cat(parts)
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            op_counts, op_tokens, unit_counts, unit_tokens, var_sum, oja_flat = packed.split(
                [p.numel() for p in parts]
            )
            oja_step = oja_flat.view_as(oja_step)
        op_rate = op_counts / op_tokens.clamp(min=1.0)
        model.sequence_ops.apply_balance_update(op_rate)
        model.unit_pool.apply_raw_stats(
            unit_counts,
            float(unit_tokens.item()),
            var_sum,
            oja_step,
            cached_keys,
            int(raw["k_eff"]),
            exact_quota_split=model._uses_exact_unit_quota_split(),
        )

    unbound = 0
    if advance_pair_ttl:
        unbound = model.unit_pool.step_pair_unbinding(all_keys=cached_keys)
        if world > 1:
            pair_ids = torch.cat([p.paired_global_id for p in model.unit_pool.pages])
            pair_ttls = torch.cat([p.pair_ttl for p in model.unit_pool.pages])
            dist.all_reduce(pair_ids, op=dist.ReduceOp.MIN)
            dist.all_reduce(pair_ttls, op=dist.ReduceOp.MIN)
            dist.all_reduce(model.unit_pool.pair_flush_step, op=dist.ReduceOp.MAX)
            offset = 0
            for page in model.unit_pool.pages:
                n = page.page_size
                page.paired_global_id.copy_(pair_ids[offset : offset + n])
                page.pair_ttl.copy_(pair_ttls[offset : offset + n])
                page.pair_max_ttl.masked_fill_(page.paired_global_id < 0, 0)
                offset += n
            model.unit_pool._meta_cache = None
    return unbound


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
    # P1-R8-02: Catch pre-gather local IO/cursor errors (e.g. rank-1 TokenShards.state_dict() OSError)
    # and all_reduce error flags BEFORE all_gather_object so no rank ever hangs asymmetrically!
    local = None
    prep_exc: Exception | None = None
    prep_err_msg: str | None = None
    try:
        npu_state = torch.npu.get_rng_state(device) if device.type == "npu" and hasattr(torch, "npu") else None
        local = dict(cpu=torch.get_rng_state(), python=random.getstate(), sampler=rng.getstate(),
                     cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                     npu=npu_state,
                     cursor=_cursor(stream), probe=tuple(p.cpu() for p in probe))
    except Exception as exc:
        prep_exc = exc
        prep_err_msg = f"rank {rank}: {type(exc).__name__}: {exc}"
    if world > 1:
        prep_t = torch.tensor([int(prep_exc is not None)], device=device, dtype=torch.int32)
        dist.all_reduce(prep_t, op=dist.ReduceOp.MAX)
        if int(prep_t.item()) != 0:
            prep_errs: list[str | None] = [None] * world
            dist.all_gather_object(prep_errs, prep_err_msg)
            if prep_exc is not None:
                raise prep_exc
            first_msg = next((m for m in prep_errs if m), "unknown pre-gather error")
            raise RuntimeError(f"save_training pre-gather failed ({first_msg})")
    elif prep_exc is not None:
        raise prep_exc

    ranks = [None] * world
    if world > 1:
        dist.all_gather_object(ranks, local)
    else:
        ranks[0] = local
    fsdp_mode = bool(network is not None and is_fsdp(network))
    ep_ver_before = model.episodic_memory.mutation_version if (fsdp_mode and model.episodic_memory is not None) else None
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

    # P1-R6-04B / P1-R7-03: Check snapshot errors AND episodic_memory mutation conflicts across ALL
    # ranks via collective reduction BEFORE disk write / barrier so no rank ever deadlocks!
    ep_snap = None
    snap_exc: Exception | None = None
    snap_err_msg: str | None = None
    if model.episodic_memory is not None:
        try:
            ep_snap = model.episodic_memory.export_atomic_snapshot()
        except Exception as exc:
            snap_exc = exc
            snap_err_msg = f"rank {rank}: {type(exc).__name__}: {exc}"
    local_conflict = int(
        fsdp_mode
        and ep_snap is not None
        and ep_ver_before is not None
        and ep_snap["mutation_version"] != ep_ver_before
    )
    local_snap_err = int(snap_exc is not None)
    if world > 1:
        status_t = torch.tensor([local_conflict, local_snap_err], device=device, dtype=torch.int32)
        dist.all_reduce(status_t, op=dist.ReduceOp.MAX)
        global_conflict = int(status_t[0].item())
        global_snap_err = int(status_t[1].item())
        if global_snap_err != 0:
            err_list: list[str | None] = [None] * world
            dist.all_gather_object(err_list, snap_err_msg)
            if snap_exc is not None:
                raise snap_exc
            first_msg = next((m for m in err_list if m), "unknown snapshot error")
            raise RuntimeError(f"episodic_memory snapshot failed in save_training ({first_msg})")
        local_conflict = global_conflict
    elif snap_exc is not None:
        raise snap_exc
    if local_conflict != 0:
        raise RuntimeError("concurrent episodic_memory mutation detected during FSDP save_training gather")

    write_exc: Exception | None = None
    write_err: list[str | None] = [None]
    if rank == 0:
        try:
            path = Path(config.checkpoint_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            ep_spans = None
            ep_meta = None
            if ep_snap is not None:
                if not fsdp_mode:
                    for k_ep, v_ep in ep_snap["state_dict"].items():
                        state_dict[f"episodic_memory.{k_ep}"] = v_ep
                ep_spans = ep_snap["spans"]
                ep_meta = ep_snap["meta"]
            payload = dict(format="srg_training_v1", config=model.config.to_dict(), settings=_settings(config),
                           world_size=world,
                           global_batch_sequences=world * int(config.batch_size) * int(config.grad_accum),
                           num_pages=model.unit_pool.num_pages, state_dict=state_dict,
                           num_children=len(model.unit_pool.bifurcation_children),
                           optimizer_names=opt_names,
                           fsdp=fsdp_mode,
                           int8_frozen_pages=[p.is_int8_frozen for p in model.unit_pool.pages],
                           routing_overrides=model.export_routing_overrides(),
                           writer=model.online_write_trained, optimizer=optim_state,
                           scaler=scaler.state_dict(), step=step, ranks=ranks, losses=losses, events=events)
            if ep_spans is not None:
                payload["episodic_spans"] = ep_spans
                payload["episodic_meta"] = ep_meta
            with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                target = Path(folder) / "state.pt"
                with target.open("wb") as output:
                    torch.save(payload, output)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(target, path)
        except Exception as exc:
            write_exc = exc
            write_err[0] = f"{type(exc).__name__}: {exc}"
    if world > 1:
        dist.broadcast_object_list(write_err, src=0)
    if write_err[0] is not None:
        if write_exc is not None:
            raise write_exc
        raise RuntimeError(f"save_training failed on rank 0: {write_err[0]}")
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
                routing_overrides=payload.get("routing_overrides"),
                state_dict=payload["state_dict"],
                writer=payload.get("online_write_trained") is True,
            )
            if "episodic_spans" in payload:
                state["episodic_spans"] = payload["episodic_spans"]
            if "episodic_meta" in payload:
                state["episodic_meta"] = payload["episodic_meta"]
        else:
            state = torch.load(src, map_location="cpu", weights_only=True)
            if state.get("format") != "srg_training_v1":
                raise ValueError(f"unsupported training state format: {state.get('format')!r}")
        if SRGConfig.from_dict(state["config"]).to_dict() != model.config.to_dict():
            raise ValueError("incompatible model config for portable resume")
        OfflineUpdater._restore_full_snapshot(model, state)
        model.load_routing_overrides(state.get("routing_overrides"))
        if model.episodic_memory is not None:
            if "episodic_spans" in state:
                model.episodic_memory.load_spans(state["episodic_spans"])
            if "episodic_meta" in state:
                model.episodic_memory.load_metadata(state["episodic_meta"])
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
        model.load_routing_overrides(state.get("routing_overrides"))
        if model.episodic_memory is not None:
            if "episodic_spans" in state:
                model.episodic_memory.load_spans(state["episodic_spans"])
            if "episodic_meta" in state:
                model.episodic_memory.load_metadata(state["episodic_meta"])
        model.online_write_trained = state["writer"]
        return state

    # Elastic multi-GPU resume (e.g. 2 <-> 3 <-> 4 GPUs across 24h Slurm jobs):
    # preserve full AdamW moments and exact global batch geometry without fixing world_size.
    saved_is_fsdp = bool(state.get("fsdp", False))
    cur_is_fsdp = bool(config.parallelism in ("fsdp_zero2", "fsdp_zero3") and world > 1)
    if saved_is_fsdp != cur_is_fsdp:
        raise ValueError(
            f"cross-parallelism elastic resume between DDP (fsdp={saved_is_fsdp}) and FSDP (fsdp={cur_is_fsdp}) "
            f"is unsupported; use --resume-weights-only or match parallelism family"
        )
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
    elastic_ignore = {"batch_size", "grad_accum", "deterministic"}
    if saved_is_fsdp == cur_is_fsdp:
        elastic_ignore.add("parallelism")
    if saved_settings.get("lr_schedule") == "wsd" and cur_settings.get("lr_schedule") == "wsd":
        # WSD allows extending or triggering decay when resuming from the stable plateau,
        # but forbids any upward LR jump once cosine decay has actually started.
        from .trainer import _wsd_lr

        saved_step = int(state["step"])
        saved_steps = int(saved_settings.get("steps", 0))
        saved_decay = int(saved_settings.get("decay_steps", 0))
        saved_warmup = int(saved_settings.get("warmup_steps", 0))
        if saved_step > saved_warmup and saved_step < int(config.steps):
            last_lr = _wsd_lr(
                saved_step - 1,
                saved_steps,
                float(saved_settings["lr"]),
                float(saved_settings["min_lr"]),
                saved_warmup,
                saved_decay,
            )
            next_lr = _wsd_lr(
                saved_step,
                int(config.steps),
                float(config.lr),
                float(config.min_lr),
                int(config.warmup_steps),
                int(config.decay_steps),
            )
            if next_lr > last_lr + 1e-12:
                raise ValueError(
                    f"cannot resume WSD checkpoint at step {saved_step} with upward LR jump "
                    f"({last_lr:.6g} -> {next_lr:.6g}); adjust steps/decay_steps so decay remains monotonic"
                )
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
    model.load_routing_overrides(state.get("routing_overrides"))
    if model.episodic_memory is not None:
        if "episodic_spans" in state:
            model.episodic_memory.load_spans(state["episodic_spans"])
        if "episodic_meta" in state:
            model.episodic_memory.load_metadata(state["episodic_meta"])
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
