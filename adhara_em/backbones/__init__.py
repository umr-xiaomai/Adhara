"""Plugin registry for model-family backbone adapters (add new backbones without editing existing ones)."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from .base import BackboneAdapter, find_decoder_layers
from .qwen4_moe import Qwen4MoeBackboneAdapter

_DEFAULT_ADAPTER = BackboneAdapter()
_SPECIALIZED_ADAPTERS: list[BackboneAdapter] = [
    Qwen4MoeBackboneAdapter(),
]


def register_backbone(adapter: BackboneAdapter) -> None:
    """Register a specialized backbone adapter (checked before the generic CausalLM fallback)."""
    for idx, existing in enumerate(_SPECIALIZED_ADAPTERS):
        if existing.name == adapter.name:
            _SPECIALIZED_ADAPTERS[idx] = adapter
            return
    _SPECIALIZED_ADAPTERS.append(adapter)


def list_backbones() -> list[str]:
    """Return registered backbone adapter names in resolution order."""
    return [a.name for a in _SPECIALIZED_ADAPTERS] + [_DEFAULT_ADAPTER.name]


def resolve_backbone(model_or_config: Any) -> BackboneAdapter:
    """Resolve the matching BackboneAdapter from a model instance or HuggingFace config."""
    cfg = getattr(model_or_config, "config", model_or_config) if isinstance(model_or_config, nn.Module) else model_or_config
    for adapter in _SPECIALIZED_ADAPTERS:
        if adapter.matches(cfg):
            return adapter
    return _DEFAULT_ADAPTER


__all__ = [
    "BackboneAdapter",
    "Qwen4MoeBackboneAdapter",
    "find_decoder_layers",
    "list_backbones",
    "register_backbone",
    "resolve_backbone",
]
