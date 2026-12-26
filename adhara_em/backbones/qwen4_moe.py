"""Isolated backbone adapter for Qwen4 4-stream Hyper-Connection FP8 MoE models."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from .base import BackboneAdapter, find_decoder_layers

if TYPE_CHECKING:
    from ..config import EMConfig


class Qwen4MoeBackboneAdapter(BackboneAdapter):
    """Handles Qwen4's 4-stream 8192-dim layer outputs (.mlp tapping) and CPU-resident n-gram table."""

    name: str = "qwen4_moe"

    def matches(self, model_config: Any) -> bool:
        if model_config is None:
            return False
        text_config = getattr(model_config, "text_config", model_config)
        return (
            getattr(model_config, "model_type", None) == "qwen4_moe"
            or getattr(text_config, "model_type", None) == "qwen4_moe_text"
        )

    def _is_fp8(self, model_config: Any, cfg: EMConfig) -> bool:
        if cfg.load_in_4bit or model_config is None:
            return False
        quant = getattr(model_config, "quantization_config", None) or {}
        return isinstance(quant, dict) and quant.get("quant_method") == "fp8"

    def extra_from_pretrained_kwargs(self, model_config: Any, cfg: EMConfig) -> dict[str, Any]:
        if self._is_fp8(model_config, cfg):
            return {"use_kernels": False}
        return {}

    def build_device_map(
        self,
        loader: Any,
        model_config: Any,
        cfg: EMConfig,
        *,
        max_gpu_gb: int,
        max_cpu_gb: int,
    ) -> dict[str, int | str] | None:
        if not self._is_fp8(model_config, cfg):
            return None
        from transformers.integrations.accelerate import compute_module_sizes
        from transformers.quantizers.auto import AutoHfQuantizer

        with torch.device("meta"):
            model = loader.from_config(deepcopy(model_config), trust_remote_code=False, dtype=torch.bfloat16)
            quantizer = AutoHfQuantizer.from_config(model.config.quantization_config, pre_quantized=True)
            quantizer.preprocess_model(model=model, dtype=torch.bfloat16, device_map="auto", checkpoint_files=None)
        sizes, _ = compute_module_sizes(model, hf_quantizer=quantizer, only_modules=False)
        ngram_tables = tuple(name for name, _ in model.named_modules() if name.endswith(".ngram_embedding"))
        if not ngram_tables:
            return None

        placement: dict[str, int | str] = {}

        def place(module: nn.Module, name: str) -> None:
            if name in ngram_tables:
                # Native Qwen4 moves lookup indices and selected rows; omitting the table
                # keeps it on CPU without an Accelerate hook staging the entire table.
                return
            if name and not any(table.startswith(name + ".") for table in ngram_tables):
                placement[name] = "cpu" if name.endswith(".visual") else 0
                return
            for tensor, _ in (*module.named_parameters(recurse=False), *module.named_buffers(recurse=False)):
                placement[f"{name}.{tensor}" if name else tensor] = 0
            for child, child_module in module.named_children():
                place(child_module, f"{name}.{child}" if name else child)

        place(model, "")
        gib = 1024**3
        gpu_budget = (max_gpu_gb - 2) * gib
        gpu_bytes = sum(sizes[name] for name, device in placement.items() if device == 0)
        layers = find_decoder_layers(model)
        module_names = {id(module): name for name, module in model.named_modules()}
        offload_order = [module_names[id(layer)] for idx, layer in enumerate(layers) if idx not in cfg.tap_layers]
        for name in reversed(offload_order):
            if gpu_bytes <= gpu_budget:
                break
            if placement.get(name) == 0:
                placement[name] = "cpu"
                gpu_bytes -= sizes[name]
        if gpu_bytes > gpu_budget or sizes[""] - gpu_bytes > max_cpu_gb * gib:
            raise ValueError("Qwen4 FP8 does not fit the given memory limits with its memory taps on GPU")
        return placement

    def tap_target(self, layer: nn.Module) -> nn.Module:
        return layer.mlp

    def extract_tap_query(self, args: tuple[Any, ...], hidden: torch.Tensor) -> torch.Tensor:
        return args[0]

    def uses_mlp_hook_tracking(self) -> bool:
        return True
