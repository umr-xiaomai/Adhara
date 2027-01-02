"""Unified accelerator abstraction for NVIDIA CUDA, Huawei Ascend NPU (torch_npu), and CPU.

Provides PyTorch 2.1+ (CANN 8.0 / Ascend 910B) and PyTorch 2.4+ (CUDA) compatible helpers:
- Automatic device resolution: cuda -> npu -> cpu
- Safe autocast & GradScaler (handles PyTorch 2.1 torch.npu.amp vs newer torch.amp)
- Multi-card DDP initialization via torchrun (hccl on Ascend, nccl on CUDA, gloo on CPU)
- Hardware telemetry probing via nvidia-smi or Huawei npu-smi
"""

from __future__ import annotations

import contextlib
import os
import subprocess
from typing import Any, ContextManager

import torch
import torch.distributed as dist

_NPU_IMPORT_ATTEMPTED = False
_NPU_IMPORT_OK = False


def try_import_npu() -> bool:
    """Safely attempt importing torch_npu without crashing on non-Ascend machines."""
    global _NPU_IMPORT_ATTEMPTED, _NPU_IMPORT_OK
    if _NPU_IMPORT_ATTEMPTED:
        return _NPU_IMPORT_OK
    _NPU_IMPORT_ATTEMPTED = True
    try:
        import torch_npu  # type: ignore  # noqa: F401

        _NPU_IMPORT_OK = True
    except Exception:
        _NPU_IMPORT_OK = False
    return _NPU_IMPORT_OK


def is_npu_available() -> bool:
    """Return True if Huawei Ascend NPU runtime (torch_npu) is installed and ready."""
    try_import_npu()
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None:
        return False
    try:
        return bool(npu_mod.is_available())
    except Exception:
        return False


def is_accelerator(device: torch.device) -> bool:
    return device.type in ("cuda", "npu")


def is_bf16_supported(device: torch.device) -> bool:
    if device.type == "cuda":
        try:
            return bool(torch.cuda.is_bf16_supported())
        except Exception:
            return False
    if device.type == "npu":
        npu_mod = getattr(torch, "npu", None)
        if npu_mod is None:
            return False
        fn = getattr(npu_mod, "is_bf16_supported", None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:
                return True
        # Ascend 910B (snt9b) natively supports BF16; inspect device name if possible
        try:
            name = str(npu_mod.get_device_name(device.index or 0)).lower()
            if "910b" in name or "910_93" in name or "snt9" in name:
                return True
            if "910a" in name or "910pro" in name:
                return False
        except Exception:
            pass
        return True
    return False


def resolve_device(device_arg: str = "auto", local_rank: int | None = None) -> torch.device:
    """Resolve requested device string ('auto', 'cuda', 'npu', 'cpu', or indexed)."""
    arg = str(device_arg or "auto").strip().lower()
    if arg == "auto":
        if torch.cuda.is_available():
            return torch.device(f"cuda:{local_rank}" if local_rank is not None else "cuda")
        if is_npu_available():
            return torch.device(f"npu:{local_rank}" if local_rank is not None else "npu")
        return torch.device("cpu")

    if arg.startswith("npu"):
        try_import_npu()
        if ":" not in arg and local_rank is not None:
            return torch.device(f"npu:{local_rank}")
        return torch.device(arg)

    if arg.startswith("cuda"):
        if ":" not in arg and local_rank is not None:
            return torch.device(f"cuda:{local_rank}")
        return torch.device(arg)

    return torch.device(arg)


def configure_accelerator(device: torch.device) -> None:
    """Apply safe performance & stability defaults for CUDA or Huawei Ascend NPU."""
    if device.type == "cuda":
        if device.index is not None:
            torch.cuda.set_device(device.index)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif device.type == "npu":
        try_import_npu()
        npu_mod = getattr(torch, "npu", None)
        if npu_mod is not None:
            if device.index is not None:
                npu_mod.set_device(device.index)
            # Disable slow JIT graph compilation on dynamic eval shapes (CANN 8.0 best practice)
            set_compile = getattr(npu_mod, "set_compile_mode", None)
            if callable(set_compile):
                try:
                    set_compile(jit_compile=False)
                except Exception:
                    pass
            # Enable HF32 cube acceleration when available on 910B
            matmul_cfg = getattr(getattr(npu_mod, "matmul", None), "allow_hf32", None)
            if matmul_cfg is not None:
                try:
                    npu_mod.matmul.allow_hf32 = True
                except Exception:
                    pass


def seed_accelerator(seed: int, device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    elif device.type == "npu" and is_npu_available():
        torch.npu.manual_seed_all(seed)


def resolve_autocast_dtype(dtype_arg: str, device: torch.device) -> torch.dtype | None:
    """Pick optimal mixed-precision autocast dtype for CUDA, Ascend NPU, or CPU."""
    if not is_accelerator(device):
        return None
    key = str(dtype_arg or "auto").strip().lower()
    if key == "fp32":
        return None
    if key == "bf16":
        return torch.bfloat16 if is_bf16_supported(device) else torch.float16
    if key == "fp16":
        return torch.float16
    # auto
    return torch.bfloat16 if is_bf16_supported(device) else torch.float16


def resolve_serve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    """Pick weight dtype for resident live inference on CUDA, Ascend NPU, or CPU."""
    if not is_accelerator(device):
        return torch.float32
    key = str(dtype_arg or "auto").strip().lower()
    if key == "fp32":
        return torch.float32
    if key == "bf16":
        return torch.bfloat16 if is_bf16_supported(device) else torch.float16
    if key == "fp16":
        return torch.float16
    # On older NVIDIA Pascal GPUs (e.g. Tesla P40, sm_61), native FP16 runs at 1/64 speed
    # while FP32 runs at full 12 TFLOPS and 407M weights fit easily in 1.7 GB / 24 GB VRAM.
    if device.type == "cuda":
        try:
            major, _ = torch.cuda.get_device_capability(device.index or 0)
            if major < 7:
                return torch.float32
        except Exception:
            pass
    return torch.bfloat16 if is_bf16_supported(device) else torch.float16


def autocast_context(device: torch.device, amp_dtype: torch.dtype | None) -> ContextManager[Any]:
    """PyTorch 2.1 (CANN 8.0) and PyTorch 2.4+ safe autocast context manager."""
    if amp_dtype is None or not is_accelerator(device):
        return contextlib.nullcontext()
    if device.type == "npu":
        npu_mod = getattr(torch, "npu", None)
        if npu_mod is not None and hasattr(npu_mod, "amp") and hasattr(npu_mod.amp, "autocast"):
            return npu_mod.amp.autocast(dtype=amp_dtype)
        return torch.amp.autocast(device_type="npu", dtype=amp_dtype, enabled=True)
    return torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)


def autocast_disabled(device: torch.device) -> ContextManager[Any]:
    """Explicitly disable any outer FP16/BF16 autocast so sensitive inner ops stay true FP32."""
    if device.type == "npu":
        npu_mod = getattr(torch, "npu", None)
        if npu_mod is not None and hasattr(npu_mod, "amp") and hasattr(npu_mod.amp, "autocast"):
            return npu_mod.amp.autocast(enabled=False)
        return torch.amp.autocast(device_type="npu", enabled=False)
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", enabled=False)
    return contextlib.nullcontext()


class _NoOpGradScaler:
    """Fallback scaler interface when mixed-precision fp16 scaling is disabled."""

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        if state:
            raise ValueError("expected unscaled optimizer state")

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        return None

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        optimizer.step()

    def update(self) -> None:
        return None


def make_grad_scaler(device: torch.device, enabled: bool, *, fsdp: bool = False) -> Any:
    """Create PyTorch 2.1+ and 2.4+ safe GradScaler (including ShardedGradScaler for FSDP FP16)."""
    if not enabled or not is_accelerator(device):
        return _NoOpGradScaler()
    if device.type == "npu":
        npu_mod = getattr(torch, "npu", None)
        if npu_mod is not None and hasattr(npu_mod, "amp") and hasattr(npu_mod.amp, "GradScaler"):
            # Ascend 910A FP16 starts cleanly without overflow skips at init_scale=1024
            return npu_mod.amp.GradScaler(init_scale=1024.0, enabled=True)
        return _NoOpGradScaler()
    if fsdp and device.type == "cuda":
        from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

        return ShardedGradScaler(enabled=True)
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)


def clear_spurious_npu_overflow(device: torch.device, parameters: Any) -> bool:
    """Clear Ascend 910A's sticky hardware float-status flag ONLY if all grads are finite.

    CANN 8.0 on Ascend 910A sets the hardware overflow flag on certain short/unaligned
    auxiliary ops (e.g. counterfactual recall loss and variable-length SimPO pairs) even
    when every parameter gradient is 100% finite. Clearing the flag strictly after
    verifying ``all(isfinite(p.grad))`` prevents false-positive GradScaler skips without
    ever masking genuine NaN/Inf gradients.
    """
    if device.type != "npu":
        return False
    npu_mod = getattr(torch, "npu", None)
    if (
        npu_mod is None
        or not hasattr(npu_mod, "get_npu_overflow_flag")
        or not hasattr(npu_mod, "clear_npu_overflow_flag")
    ):
        return False
    try:
        if hasattr(npu_mod, "synchronize"):
            npu_mod.synchronize()
        if not bool(npu_mod.get_npu_overflow_flag()):
            return False
        grads = [p.grad for p in parameters if getattr(p, "grad", None) is not None]
        if not grads:
            npu_mod.clear_npu_overflow_flag()
            return True
        all_finite = bool(torch.stack([torch.isfinite(g).all() for g in grads]).all().item())
        if all_finite:
            npu_mod.clear_npu_overflow_flag()
            return True
    except Exception:
        pass
    return False


def make_adamw_optimizer(
    param_groups: list[dict[str, Any]],
    *,
    device: torch.device,
    lr: float,
    betas: tuple[float, float] = (0.9, 0.95),
) -> torch.optim.Optimizer:
    """Create the fastest safe AdamW optimizer for CUDA, Ascend NPU, or CPU."""
    if device.type == "cuda":
        return torch.optim.AdamW(param_groups, lr=lr, betas=betas, fused=True)
    # Note: torch_npu.optim.NpuFusedAdamW rejects zero_grad(set_to_none=True) and can clash
    # with GradScaler.unscale_; standard AdamW on NPU is ~18ms amortized with grad_accum>=4.
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas)


def max_memory_allocated_mb(device: torch.device) -> float:
    try:
        if device.type == "cuda":
            return round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
        if device.type == "npu":
            return round(torch.npu.max_memory_allocated(device) / (1024**2), 1)
    except Exception:
        pass
    return 0.0


def accelerator_runtime_info(device: torch.device) -> dict[str, Any]:
    """Return runtime VRAM / HBM & hardware info for /api/status across CUDA, NPU, and CPU."""
    info: dict[str, Any] = {
        "device": str(device),
        "backend": device.type,
        "cuda_available": torch.cuda.is_available(),
        "npu_available": is_npu_available(),
    }
    try:
        if device.type == "cuda":
            idx = device.index or 0
            props = torch.cuda.get_device_properties(idx)
            info.update(
                {
                    "gpu_name": props.name,
                    "vram_total_mb": round(props.total_memory / (1024**2), 1),
                    "vram_allocated_mb": round(torch.cuda.memory_allocated(idx) / (1024**2), 1),
                    "vram_reserved_mb": round(torch.cuda.memory_reserved(idx) / (1024**2), 1),
                }
            )
        elif device.type == "npu":
            idx = device.index or 0
            name = "Huawei Ascend NPU"
            try:
                name = str(torch.npu.get_device_name(idx))
            except Exception:
                pass
            total_mb = 0.0
            try:
                props = torch.npu.get_device_properties(idx)
                total_mb = round(float(getattr(props, "total_memory", 0)) / (1024**2), 1)
            except Exception:
                pass
            info.update(
                {
                    "gpu_name": name,
                    "vram_total_mb": total_mb,
                    "vram_allocated_mb": round(torch.npu.memory_allocated(idx) / (1024**2), 1),
                    "vram_reserved_mb": round(torch.npu.memory_reserved(idx) / (1024**2), 1),
                }
            )
    except Exception:
        pass
    return info


def query_hardware_telemetry() -> dict[str, Any]:
    """Probe live GPU/NPU telemetry via nvidia-smi or Huawei npu-smi info."""
    # 1. NVIDIA nvidia-smi
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 6:
                return {
                    "available": True,
                    "backend": "cuda",
                    "name": parts[0],
                    "utilization_pct": float(parts[1]),
                    "memory_used_mb": float(parts[2]),
                    "memory_total_mb": float(parts[3]),
                    "temperature_c": float(parts[4]),
                    "power_w": float(parts[5]),
                }
    except Exception:
        pass

    # 2. Huawei Ascend npu-smi info
    try:
        out = subprocess.check_output(
            ["npu-smi", "info"],
            text=True,
            timeout=4,
            stderr=subprocess.DEVNULL,
        )
        if out:
            card_rows, bus_rows, hbm_matches = [], [], []
            for line in out.splitlines():
                cols = [part.strip() for part in line.strip().strip("|").split("|")]
                if len(cols) < 3:
                    continue
                chip = cols[0].split()
                row = cols[2].replace("/", " / ").split()
                for j, part in enumerate(row[1:-1], 1):
                    if part == "/" and row[j-1].isdigit() and row[j+1].isdigit():
                        hbm_matches.append((row[j-1], row[j+1]))
                if (len(chip) >= 2 and chip[0].isdigit() and chip[1].lower().startswith(("ascend", "910"))
                        and len(row) >= 2 and row[0].replace(".", "", 1).isdigit() and row[1].isdigit()):
                    card_rows.append((chip[0], chip[1], row[0], row[1]))
                if (cols[1].count(":") == 2 and len(row) >= 4 and row[-2] == "/"
                        and all(part.isdigit() for part in (row[0], row[-3], row[-1]))):
                    bus_rows.append((row[0], row[-3], row[-1]))
            if card_rows:
                base_name = f"Huawei Ascend {card_rows[0][1]}"
                name = f"{len(card_rows)}x {base_name}" if len(card_rows) > 1 else base_name
                power_w = round(sum(float(r[2]) for r in card_rows), 1)
                temp_c = max(float(r[3]) for r in card_rows)
            else:
                name = "Huawei Ascend NPU"
                power_w = temp_c = 0.0

            if bus_rows:
                util_pct = round(sum(float(r[0]) for r in bus_rows) / len(bus_rows), 1)
                mem_used = sum(float(r[1]) for r in bus_rows)
                mem_total = sum(float(r[2]) for r in bus_rows)
            else:
                mem_used = 0.0
                mem_total = 0.0
                for u_s, t_s in hbm_matches:
                    t_val = float(t_s)
                    if t_val >= 8192 and t_val >= mem_total:
                        mem_used = float(u_s)
                        mem_total = t_val
                util_pct = 0.0

            devices = [
                {
                    "id": int(card_rows[i][0]) if i < len(card_rows) else i,
                    "util_pct": float(bus_rows[i][0]),
                    "mem_used_mb": float(bus_rows[i][1]),
                    "mem_total_mb": float(bus_rows[i][2]),
                    "power_w": float(card_rows[i][2]) if i < len(card_rows) else 0.0,
                    "temp_c": float(card_rows[i][3]) if i < len(card_rows) else 0.0,
                }
                for i in range(len(bus_rows))
            ]
            return {
                "available": True,
                "backend": "npu",
                "name": name,
                "device_count": max(1, len(card_rows), len(bus_rows)),
                "utilization_pct": util_pct,
                "memory_used_mb": mem_used,
                "memory_total_mb": mem_total,
                "temperature_c": temp_c,
                "power_w": power_w,
                "devices": devices,
            }
    except Exception:
        pass

    return {"available": False}


def distributed_backend(device: torch.device) -> str:
    if device.type == "npu":
        return "hccl"
    if device.type == "cuda":
        return "nccl"
    return "gloo"


def init_distributed(device_arg: str = "auto") -> tuple[torch.device, int, int, int, bool]:
    """Initialize DDP when launched under torchrun; no-op for single-process runs.

    Returns (device, rank, world_size, local_rank, is_distributed).
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1

    dev = resolve_device(device_arg, local_rank=local_rank if is_ddp else None)
    configure_accelerator(dev)

    if is_ddp and not dist.is_initialized():
        backend = distributed_backend(dev)
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return dev, rank, world_size, local_rank, is_ddp


def cleanup_distributed(is_ddp: bool) -> None:
    if is_ddp and dist.is_initialized():
        try:
            dist.destroy_process_group()
        except Exception:
            pass
