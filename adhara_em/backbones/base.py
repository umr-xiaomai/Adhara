"""Generic backbone adapter interface for grafting Adhara-EM onto frozen CausalLM / MoE models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from ..config import EMConfig


def find_decoder_layers(base_model: nn.Module) -> nn.ModuleList:
    """Locate the decoder layer ModuleList across common HuggingFace and synthetic LM layouts."""
    candidates = (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "language_model", "model", "layers"),
        ("language_model", "model", "layers"),
        ("layers",),
        ("transformer", "h"),
    )
    for chain in candidates:
        obj: Any = base_model
        ok = True
        for attr in chain:
            obj = getattr(obj, attr, None)
            if obj is None:
                ok = False
                break
        if ok and isinstance(obj, nn.ModuleList):
            return obj
    raise ValueError("could not locate decoder layer ModuleList on base_model")


class BackboneAdapter:
    """Default adapter for standard CausalLM / MoE backbones (Qwen3, Llama, Mistral, Gemma, etc.)."""

    name: str = "generic_causal_lm"

    def matches(self, model_config: Any) -> bool:
        return True

    def find_decoder_layers(self, base_model: nn.Module) -> nn.ModuleList:
        return find_decoder_layers(base_model)

    def build_device_map(
        self,
        loader: Any,
        model_config: Any,
        cfg: EMConfig,
        *,
        max_gpu_gb: int,
        max_cpu_gb: int,
    ) -> dict[str, int | str] | None:
        return None

    def extra_from_pretrained_kwargs(self, model_config: Any, cfg: EMConfig) -> dict[str, Any]:
        return {}

    def tap_target(self, layer: nn.Module) -> nn.Module:
        """Module on which to register the per-tap forward hook."""
        return layer

    def extract_tap_query(self, args: tuple[Any, ...], hidden: torch.Tensor) -> torch.Tensor:
        """Hidden tensor fed into memory.read() / tap query capture."""
        return hidden

    def uses_mlp_hook_tracking(self) -> bool:
        """Return True when tap hooks live on layer.mlp and must rebind upon bifurcation wrap."""
        return False

    def candidate_bifurcation_paths(
        self,
        base_model: nn.Module,
        tap_layers: tuple[int, ...],
        limit: int = 16,
    ) -> list[str]:
        """Discover individual MoE experts, falling back to dense/fused .mlp blocks on tap_layers."""
        individual: list[str] = []
        mlp_blocks: list[str] = []
        tap_set = set(tap_layers)
        for name, _ in base_model.named_modules():
            parts = name.split(".")
            if len(parts) >= 2 and parts[-2] == "experts" and parts[-1].isdigit():
                individual.append(name)
            elif len(parts) >= 3 and parts[-1] == "mlp" and parts[-2].isdigit():
                if int(parts[-2]) in tap_set:
                    mlp_blocks.append(name)
        if individual:
            return individual[-limit:]
        if mlp_blocks:
            return mlp_blocks[-limit:]
        all_mlps = [name for name, _ in base_model.named_modules() if name.endswith(".mlp")]
        return all_mlps[-limit:]
