"""Adhara-EM graft wrapper attaching shared memory and residual expert bifurcation to frozen MoE models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .bifurcation import ResidualBifurcationAdapter
from .config import EMConfig
from .memory import EMOnlineWriteHead, SharedPagedMemoryBank


def find_decoder_layers(base_model: nn.Module) -> nn.ModuleList:
    """Locate the decoder layer ModuleList across common HuggingFace and synthetic LM layouts."""
    candidates = (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "language_model", "model", "layers"),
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


def load_hf_base(cfg: EMConfig, *, device_map: str = "auto") -> tuple[nn.Module, Any]:
    """Lazily import transformers and load a frozen HuggingFace MoE base model."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs: dict[str, Any] = {"device_map": device_map, "trust_remote_code": True}
    if cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model_id, **kwargs)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model, tokenizer


def _resolve_parent_and_attr(root: nn.Module, path: str) -> tuple[nn.Module, str, nn.Module]:
    parts = [p for p in path.split(".") if p]
    if not parts:
        raise ValueError("empty module path")
    parent: Any = root
    for name in parts[:-1]:
        parent = parent[int(name)] if name.isdigit() and isinstance(parent, (nn.ModuleList, nn.Sequential)) else getattr(parent, name)
    attr = parts[-1]
    target = parent[int(attr)] if attr.isdigit() and isinstance(parent, (nn.ModuleList, nn.Sequential)) else getattr(parent, attr)
    return parent, attr, target


def _set_child(parent: nn.Module, attr: str, module: nn.Module) -> None:
    if attr.isdigit() and isinstance(parent, (nn.ModuleList, nn.Sequential)):
        parent[int(attr)] = module
    else:
        setattr(parent, attr, module)


class AdharaEMGraft(nn.Module):
    """Lightweight continual-learning cortex attached to a frozen external MoE backbone."""

    def __init__(self, base_model: nn.Module, cfg: EMConfig) -> None:
        super().__init__()
        self.config = cfg
        self.base_model = base_model
        for p in self.base_model.parameters():
            p.requires_grad_(False)

        self.memory = SharedPagedMemoryBank(cfg)
        self.write_head = EMOnlineWriteHead(cfg)
        self.bifurcations: dict[str, ResidualBifurcationAdapter] = {}
        self._handles: list[Any] = []
        self._enabled = True
        self._capture_hidden: torch.Tensor | None = None
        self._should_capture = False

        layers = find_decoder_layers(self.base_model)
        if max(cfg.tap_layers) >= len(layers):
            raise ValueError(f"tap_layers {cfg.tap_layers} exceed base_model layer count {len(layers)}")

        last_tap = max(cfg.tap_layers)
        for tap_idx, layer_idx in enumerate(cfg.tap_layers):
            is_last = layer_idx == last_tap

            def _hook(_mod: nn.Module, _inp: Any, out: Any, _t: int = tap_idx, _cap: bool = is_last) -> Any:
                if not self._enabled and not self._should_capture:
                    return out
                if isinstance(out, tuple):
                    h = out[0]
                    if self._should_capture and _cap:
                        self._capture_hidden = h.detach()
                    if not self._enabled:
                        return out
                    delta = self.memory.read(h, _t)
                    return (h + delta, *out[1:])
                if self._should_capture and _cap:
                    self._capture_hidden = out.detach()
                if not self._enabled:
                    return out
                return out + self.memory.read(out, _t)

            self._handles.append(layers[layer_idx].register_forward_hook(_hook))

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def attach_bifurcation(
        self,
        module_path: str,
        direction: torch.Tensor,
        threshold: float,
        rank: int | None = None,
    ) -> ResidualBifurcationAdapter:
        adapter = self.bifurcations.get(module_path)
        if adapter is None:
            parent, attr, target = _resolve_parent_and_attr(self.base_model, module_path)
            if isinstance(target, ResidualBifurcationAdapter):
                adapter = target
            else:
                adapter = ResidualBifurcationAdapter(
                    target,
                    self.config.hidden_size,
                    max_children=self.config.max_bifurcation_children,
                )
                _set_child(parent, attr, adapter)
            self.bifurcations[module_path] = adapter
        adapter.add_child(direction, threshold, self.config.bifurcation_rank if rank is None else int(rank))
        return adapter

    def _forward_logits(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if attention_mask is not None:
            out = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
        else:
            out = self.base_model(input_ids)
        if isinstance(out, torch.Tensor):
            return out
        return out.logits if hasattr(out, "logits") else out["logits"]

    def forward(self, input_ids: torch.Tensor, *, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._forward_logits(input_ids, attention_mask=attention_mask)

    @torch.no_grad()
    def verify_zero_step_identity(self, input_ids: torch.Tensor) -> float:
        was_enabled = self._enabled
        self._enabled = False
        try:
            base_logits = self._forward_logits(input_ids).float()
        finally:
            self._enabled = was_enabled
        graft_logits = self._forward_logits(input_ids).float()
        return float((graft_logits - base_logits).abs().max().item())

    @torch.no_grad()
    def observe_user_turn(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        allow_write: bool = True,
        commit: bool = False,
    ) -> dict[str, Any]:
        if not allow_write:
            return {"wrote": False, "committed": 0, "max_beta": 0.0, "candidate": {}}
        self._capture_hidden = None
        self._should_capture = True
        try:
            self._forward_logits(input_ids, attention_mask=attention_mask)
        finally:
            self._should_capture = False
        if self._capture_hidden is None:
            raise RuntimeError("failed to capture user-turn hidden state from tap layer")
        h_seq = self._capture_hidden
        self._capture_hidden = None
        proposals = self.write_head.propose(h_seq, token_mask=attention_mask)
        candidate = self.write_head.build_candidate(
            proposals,
            self.memory,
            threshold=self.config.write_gate_threshold,
        )
        committed = self.memory.commit_candidate(candidate) if (commit and candidate) else 0
        max_beta = float(proposals["slot_betas"].max().item()) if proposals["slot_betas"].numel() else 0.0
        return {
            "wrote": bool(candidate),
            "committed": committed,
            "max_beta": max_beta,
            "background_mass": float(proposals["background_mass"].mean().item()),
            "candidate": candidate,
        }

    def brain_param_count(self) -> int:
        total = sum(p.numel() for p in self.memory.parameters()) + sum(p.numel() for p in self.write_head.parameters())
        for adapter in self.bifurcations.values():
            for branch in adapter.branches:
                total += sum(p.numel() for p in branch.parameters())
        return int(total)

    def save_brain_pack(self, out_dir: str | Path) -> Path:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        self.config.save(target / "config.json")
        payload = {
            "format": "adhara_em_brain_v1",
            "em_name": self.config.em_name,
            "base_model_id": self.config.base_model_id,
            "memory": {k: v.detach().cpu() for k, v in self.memory.state_dict().items()},
            "write_head": {k: v.detach().cpu() for k, v in self.write_head.state_dict().items()},
            "bifurcations": {path: adapter.child_state_dict() for path, adapter in self.bifurcations.items()},
        }
        torch.save(payload, target / "brain.pt")
        return target

    def load_brain_pack(self, brain_dir: str | Path) -> dict[str, Any]:
        src = Path(brain_dir)
        payload = torch.load(src / "brain.pt", map_location="cpu", weights_only=True)
        if payload.get("format") != "adhara_em_brain_v1":
            raise ValueError(f"unsupported brain pack format: {payload.get('format')!r}")
        self.memory.load_state_dict(payload["memory"], strict=True)
        self.write_head.load_state_dict(payload["write_head"], strict=True)
        for path, sd in payload.get("bifurcations", {}).items():
            adapter = self.bifurcations.get(path)
            if adapter is None:
                parent, attr, target = _resolve_parent_and_attr(self.base_model, path)
                if not isinstance(target, ResidualBifurcationAdapter):
                    adapter = ResidualBifurcationAdapter(
                        target,
                        int(sd["hidden_size"]),
                        max_children=int(sd["max_children"]),
                    )
                    _set_child(parent, attr, adapter)
                else:
                    adapter = target
                self.bifurcations[path] = adapter
            adapter.load_child_state_dict(sd)
        return payload
