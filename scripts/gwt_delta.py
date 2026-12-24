"""Training-side, per-parameter int8 delta diagnostics; not a checkpoint format.

The base fingerprint binds names, shapes, dtypes and raw tensor contents of
parameters, state_dict entries and registered buffers (including non-persistent
buffers). It is a functional consistency check, not an authenticity guarantee.
Only float32 parameters are supported. Buffers must not change and are never
included in the delta payload. Python attributes, optimizer state, gradients and
transient inference state are not serialized. Apply to a clean, quiescent base:
the result is a deepcopy of that base, not of the parent.

``payload_bytes`` counts only int8 values and float32 scales. A torch.save file
also contains metadata and archive overhead; measure its actual size separately.
"""

from __future__ import annotations

import copy
import hashlib
import json

import torch
from torch import nn


_FORMAT = "adhara_gwt_delta_int8_v1"
_PACKAGE_KEYS = {"format", "base_sha256", "parameters"}
_ENTRY_KEYS = {"name", "shape", "dtype", "scale", "values"}


def _cpu_tensor(tensor: torch.Tensor, label: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{label} must be a tensor; extra state is unsupported")
    if tensor.layout != torch.strided or tensor.is_quantized or tensor.device.type == "meta":
        raise ValueError(f"{label} must be a materialized, dense tensor")
    result = tensor.detach().to(device="cpu", copy=True).contiguous()
    if (result.is_floating_point() or result.is_complex()) and not bool(torch.isfinite(result).all()):
        raise ValueError(f"{label} contains NaN or Inf")
    return result


def _inventory(model: nn.Module) -> tuple[dict, dict, dict, dict]:
    if not isinstance(model, nn.Module):
        raise TypeError("base and parent must be torch.nn.Module instances")
    parameters = dict(model.named_parameters())
    all_parameters = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    state = dict(model.state_dict())
    for name, parameter in all_parameters.items():
        if parameter.dtype != torch.float32:
            raise TypeError(f"parameter {name!r} must have dtype float32")
    for group in (parameters, state, buffers):
        for name, tensor in group.items():
            if type(name) is not str or not isinstance(tensor, torch.Tensor):
                raise TypeError("model state must contain string names and tensors only")
    return parameters, all_parameters, state, buffers


def _metadata_equal(left: dict, right: dict, label: str) -> None:
    if left.keys() != right.keys():
        raise ValueError(f"{label} names differ")
    for name, tensor in left.items():
        other = right[name]
        if tensor.shape != other.shape or tensor.dtype != other.dtype:
            raise ValueError(f"{label} shape or dtype differs for {name!r}")


def _unchanged(left: dict, right: dict, label: str) -> None:
    _metadata_equal(left, right, label)
    for name, tensor in left.items():
        a = _cpu_tensor(tensor, f"base {label} {name}")
        b = _cpu_tensor(right[name], f"parent {label} {name}")
        if not torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)):
            raise ValueError(f"{label} changed for {name!r}; only parameters may change")


def _aliases(parameters: dict, all_parameters: dict) -> dict:
    canonical = {id(tensor): name for name, tensor in parameters.items()}
    return {name: canonical[id(tensor)] for name, tensor in all_parameters.items()}


def _fingerprint(inventory: tuple[dict, dict, dict, dict]) -> str:
    parameters, all_parameters, state, buffers = inventory
    digest = hashlib.sha256()
    # Length-prefix every field, including empty/scalar tensors, to bind structure.
    def field(value: bytes) -> None:
        digest.update(len(value).to_bytes(8, "little"))
        digest.update(value)

    field(json.dumps(_aliases(parameters, all_parameters), sort_keys=True).encode("utf-8"))
    for group_name, group in (("parameters", parameters), ("state_dict", state), ("buffers", buffers)):
        field(group_name.encode("utf-8"))
        field(str(len(group)).encode("ascii"))
        for name in sorted(group):
            tensor = _cpu_tensor(group[name], f"base {group_name} {name}")
            field(json.dumps([name, list(tensor.shape), str(tensor.dtype)], ensure_ascii=True).encode("utf-8"))
            raw = tensor.reshape(-1).view(torch.uint8)
            digest.update(raw.numel().to_bytes(8, "little"))
            # Bounded Python conversion avoids a NumPy dependency and a giant list.
            for chunk in raw.split(1024 * 1024):
                digest.update(bytes(chunk.tolist()))
    return digest.hexdigest()


def _entries(package: dict) -> dict:
    if type(package) is not dict or package.keys() != _PACKAGE_KEYS:
        raise ValueError("delta package has invalid top-level fields")
    if type(package["format"]) is not str or package["format"] != _FORMAT:
        raise ValueError("unsupported delta package format")
    fingerprint = package["base_sha256"]
    if (type(fingerprint) is not str or len(fingerprint) != 64
            or any(character not in "0123456789abcdef" for character in fingerprint)):
        raise ValueError("invalid base SHA256")
    if type(package["parameters"]) is not list:
        raise ValueError("parameters must be a list")
    entries = {}
    for entry in package["parameters"]:
        if type(entry) is not dict or entry.keys() != _ENTRY_KEYS:
            raise ValueError("delta parameter has invalid fields")
        name, shape = entry["name"], entry["shape"]
        if type(name) is not str or not name or name in entries:
            raise ValueError("delta parameter names must be unique nonempty strings")
        if type(shape) is not list or any(type(size) is not int or size < 0 for size in shape):
            raise ValueError(f"invalid shape for {name!r}")
        if type(entry["dtype"]) is not str or entry["dtype"] != "float32":
            raise ValueError(f"unsupported parameter dtype for {name!r}")
        scale, values = entry["scale"], entry["values"]
        if (type(scale) is not torch.Tensor or scale.device.type != "cpu"
                or scale.layout != torch.strided or scale.dtype != torch.float32 or scale.ndim != 0):
            raise ValueError(f"{name!r} scale must be a CPU scalar float32 tensor")
        if not bool(torch.isfinite(scale)) or not bool(scale > 0):
            raise ValueError(f"{name!r} scale must be finite and positive")
        if (type(values) is not torch.Tensor or values.device.type != "cpu"
                or values.layout != torch.strided or values.dtype != torch.int8
                or list(values.shape) != shape):
            raise ValueError(f"{name!r} values must be a CPU int8 tensor with the declared shape")
        entries[name] = entry
    return entries


def _reconstruct(base: torch.Tensor, values: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    delta = values.to(torch.float32) * scale.detach()
    result = torch.where(values != 0, base + delta, base)
    if not bool(torch.isfinite(delta).all()) or not bool(torch.isfinite(result).all()):
        raise ValueError("decoded delta or reconstructed parameter contains NaN or Inf")
    return result


@torch.no_grad()
def encode_delta(base: nn.Module, parent: nn.Module) -> dict:
    """Encode parent-minus-base, with one symmetric float32 scale per tensor.

    Scale is absmax/127 (at least the smallest float32 subnormal), or exactly 1
    for zero/empty differences. No model forward pass or training is performed.
    Buffers and state-dict entries other than parameters must be bitwise equal.
    """
    base_inventory, parent_inventory = _inventory(base), _inventory(parent)
    parameters, all_parameters, state, buffers = base_inventory
    parent_parameters, parent_all_parameters, parent_state, parent_buffers = parent_inventory
    _metadata_equal(parameters, parent_parameters, "parameter")
    _metadata_equal(all_parameters, parent_all_parameters, "parameter alias")
    if _aliases(parameters, all_parameters) != _aliases(parent_parameters, parent_all_parameters):
        raise ValueError("parameter alias topology differs")
    _metadata_equal(state, parent_state, "state_dict")
    _unchanged(buffers, parent_buffers, "buffer")
    _unchanged({name: value for name, value in state.items() if name not in all_parameters},
               {name: value for name, value in parent_state.items() if name not in parent_all_parameters},
               "state_dict buffer")
    fingerprint = _fingerprint(base_inventory)
    entries = []
    zero = torch.tensor(0.0, dtype=torch.float32, device="cpu")
    one = torch.tensor(1.0, dtype=torch.float32, device="cpu")
    minimum_scale = torch.nextafter(zero, one)
    for name in sorted(parameters):
        old = _cpu_tensor(parameters[name], f"base parameter {name}")
        new = _cpu_tensor(parent_parameters[name], f"parent parameter {name}")
        delta = new - old
        if not bool(torch.isfinite(delta).all()):
            raise ValueError(f"parameter delta {name!r} contains NaN or Inf")
        absmax = delta.abs().max() if delta.numel() else zero
        scale = torch.maximum(absmax / 127, minimum_scale) if bool(absmax > 0) else one.clone()
        values = torch.round(delta / scale).clamp(-127, 127).to(torch.int8)
        _reconstruct(old, values, scale)
        entries.append({"name": name, "shape": list(old.shape), "dtype": "float32",
                        "scale": scale, "values": values})
    return {"format": _FORMAT, "base_sha256": fingerprint, "parameters": entries}


@torch.no_grad()
def apply_delta(base: nn.Module, package: dict, *, shuffle_seed: int | None = None) -> nn.Module:
    """Return deepcopy(base) plus the decoded delta, optionally shuffled per tensor.

    Shuffling uses a private CPU generator and sorted parameter names; neither
    the package nor global random state is changed. Base-owned Python attributes
    stay base-owned copies; no parent attributes or training state are imported.
    """
    entries = _entries(package)
    if shuffle_seed is not None and (type(shuffle_seed) is not int
                                    or not -(2 ** 63) <= shuffle_seed < 2 ** 64):
        raise ValueError("shuffle_seed must be an integer in the torch seed range or None")
    inventory = _inventory(base)
    parameters = inventory[0]
    if entries.keys() != parameters.keys():
        raise ValueError("delta parameter names do not match base")
    for name, parameter in parameters.items():
        if entries[name]["shape"] != list(parameter.shape) or entries[name]["dtype"] != "float32":
            raise ValueError(f"delta shape or dtype does not match base parameter {name!r}")
    if _fingerprint(inventory) != package["base_sha256"]:
        raise ValueError("base content SHA256 mismatch")
    generator = torch.Generator(device="cpu").manual_seed(shuffle_seed) if shuffle_seed is not None else None
    result = copy.deepcopy(base)
    result_parameters = dict(result.named_parameters())
    for name in sorted(parameters):
        values, scale = entries[name]["values"], entries[name]["scale"]
        if generator is not None:
            order = torch.randperm(values.numel(), generator=generator, device="cpu")
            values = values.reshape(-1)[order].reshape(values.shape)
        old = _cpu_tensor(parameters[name], f"base parameter {name}")
        result_parameters[name].copy_(_reconstruct(old, values, scale))
        # Gradients are training state, not part of the reconstructed candidate.
        result_parameters[name].grad = None
    return result


def payload_bytes(package: dict) -> int:
    """Logical values+scales bytes, excluding metadata/torch.save archive overhead.

    This is not the size of a torch.save file and is not a compression ratio.
    Obtain actual file bytes with Path.stat().st_size after saving the package.
    """
    return sum(entry[key].numel() * entry[key].element_size()
               for entry in _entries(package).values() for key in ("values", "scale"))
