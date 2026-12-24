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


def load_hf_base(
    cfg: EMConfig,
    *,
    device_map: str = "auto",
    max_gpu_gb: int = 36,
    max_cpu_gb: int = 80,
) -> tuple[nn.Module, Any]:
    """Lazily import transformers and load a frozen HuggingFace MoE base model."""
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs: dict[str, Any] = {"device_map": device_map, "trust_remote_code": True}
    if cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=[
                "lm_head",
                "embed_tokens",
                "gate",
                "router",
                "ngram",
                "engram",
                "ple",
                "visual",
            ],
        )
        if device_map == "auto" and torch.cuda.is_available():
            kwargs["max_memory"] = {0: f"{int(max_gpu_gb)}GiB", "cpu": f"{int(max_cpu_gb)}GiB"}
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_id, trust_remote_code=True)
    model = None
    last_exc: Exception | None = None
    loaders = [AutoModelForCausalLM]
    for cls_name in ("AutoModelForImageTextToText", "AutoModel"):
        cls = getattr(transformers, cls_name, None)
        if cls is not None:
            loaders.append(cls)
    for loader in loaders:
        try:
            model = loader.from_pretrained(cfg.base_model_id, **kwargs)
            break
        except ValueError as exc:
            last_exc = exc
            continue
    if model is None:
        raise RuntimeError(f"failed to load {cfg.base_model_id!r}: {last_exc}")

    text_cfg = getattr(model.config, "text_config", model.config)
    hidden = getattr(text_cfg, "hidden_size", None)
    n_layers = getattr(text_cfg, "num_hidden_layers", None)
    if isinstance(hidden, int) and hidden > 0:
        cfg.hidden_size = hidden
    if isinstance(n_layers, int) and n_layers > 0:
        cfg.num_layers = n_layers
        valid_taps = tuple(i for i in cfg.tap_layers if 0 <= i < n_layers)
        if not valid_taps:
            step = max(1, n_layers // 6)
            valid_taps = tuple(range(n_layers // 3, n_layers - 1, step))[:6] or (n_layers - 1,)
        cfg.tap_layers = valid_taps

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
        parent = (
            parent[int(name)]
            if name.isdigit() and isinstance(parent, (nn.ModuleList, nn.Sequential))
            else getattr(parent, name)
        )
    attr = parts[-1]
    target = (
        parent[int(attr)]
        if attr.isdigit() and isinstance(parent, (nn.ModuleList, nn.Sequential))
        else getattr(parent, attr)
    )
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
        self._active_overrides: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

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
                    delta = self.memory.read(h, _t, slot_overrides=self._active_overrides)
                    return (h + delta, *out[1:])
                if self._should_capture and _cap:
                    self._capture_hidden = out.detach()
                if not self._enabled:
                    return out
                return out + self.memory.read(out, _t, slot_overrides=self._active_overrides)

            self._handles.append(layers[layer_idx].register_forward_hook(_hook))

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def enable_training_checkpointing(self) -> None:
        """Enable gradient checkpointing and input grads on frozen HF bases to fit 48GB VRAM."""
        cfg = getattr(self.base_model, "config", None)
        if cfg is not None:
            if hasattr(cfg, "use_cache"):
                cfg.use_cache = False
            text_cfg = getattr(cfg, "text_config", None)
            if text_cfg is not None and hasattr(text_cfg, "use_cache"):
                text_cfg.use_cache = False
        gc_fn = getattr(self.base_model, "gradient_checkpointing_enable", None)
        if callable(gc_fn):
            gc_fn()
        req_fn = getattr(self.base_model, "enable_input_require_grads", None)
        if callable(req_fn):
            req_fn()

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

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        slot_overrides: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        prev = self._active_overrides
        self._active_overrides = slot_overrides
        try:
            return self._forward_logits(input_ids, attention_mask=attention_mask)
        finally:
            self._active_overrides = prev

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

    def observe_user_turn(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        allow_write: bool = True,
        differentiable: bool = False,
        commit: bool = False,
    ) -> dict[str, Any]:
        if not allow_write:
            return {"wrote": False, "committed": 0, "max_beta": 0.0, "candidate": {}, "overrides": None}

        # Always extract frozen base hidden states without building a giant base autograd graph.
        self._capture_hidden = None
        self._should_capture = True
        try:
            with torch.no_grad():
                self._forward_logits(input_ids, attention_mask=attention_mask)
        finally:
            self._should_capture = False
        if self._capture_hidden is None:
            raise RuntimeError("failed to capture user-turn hidden state from tap layer")
        h_seq = self._capture_hidden
        self._capture_hidden = None

        if differentiable:
            proposals = self.write_head.propose(h_seq, token_mask=attention_mask)
            overrides = (proposals["slot_keys"], proposals["slot_values"], proposals["slot_betas"])
            max_beta = float(proposals["slot_betas"].detach().max().item()) if proposals["slot_betas"].numel() else 0.0
            return {
                "wrote": True,
                "committed": 0,
                "max_beta": max_beta,
                "slot_betas": proposals["slot_betas"],
                "background_mass": float(proposals["background_mass"].detach().mean().item()),
                "overrides": overrides,
                "candidate": {},
            }

        with torch.no_grad():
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
                "slot_betas": proposals["slot_betas"],
                "background_mass": float(proposals["background_mass"].mean().item()),
                "overrides": None,
                "candidate": candidate,
            }

    @torch.no_grad()
    def retrieve_memory_spans(
        self,
        query_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        top_k: int | None = None,
        min_weight: float | None = None,
        min_cosine: float | None = None,
    ) -> list[dict[str, Any]]:
        """Route a cold-start query via trained neural keys and return matching verbatim token spans."""
        if not self.memory.slot_spans or not bool((self.memory.active_mask & self.memory.slot_occupied).any().item()):
            return []

        k_req = self.config.memory_top_k if top_k is None else int(top_k)
        w_thr = self.config.span_retrieve_min_weight if min_weight is None else float(min_weight)
        c_thr = self.config.span_retrieve_min_cosine if min_cosine is None else float(min_cosine)

        self._capture_tap_queries = {}
        try:
            with self._pure_base_mode():
                self._forward_logits(query_ids, attention_mask=attention_mask)
            captured = dict(self._capture_tap_queries)
        finally:
            self._capture_tap_queries = None

        if not captured:
            return []

        if attention_mask is not None:
            last_idx = max(0, int(attention_mask[0].long().sum().item()) - 1)
        else:
            last_idx = max(0, int(query_ids.shape[1]) - 1)

        scales = self.memory.layer_scales.detach().abs().float().tolist()
        scale_sum = sum(scales[t] for t in captured)
        slot_w: dict[int, float] = {}
        slot_c: dict[int, float] = {}
        for tap_idx, h_q in captured.items():
            tap_weight = (scales[tap_idx] / scale_sum) if scale_sum > 1e-8 else (1.0 / len(captured))
            h_last = h_q[0, min(last_idx, h_q.shape[1] - 1)]
            for sid, w, cos in self.memory.query_slots(h_last, top_k=k_req):
                if sid not in self.memory.slot_spans:
                    continue
                slot_w[sid] = slot_w.get(sid, 0.0) + tap_weight * w
                slot_c[sid] = slot_c.get(sid, 0.0) + tap_weight * cos

        ranked: list[dict[str, Any]] = []
        for sid, agg_w in slot_w.items():
            best_cos = slot_c[sid]
            if agg_w >= w_thr and best_cos >= c_thr:
                ranked.append(
                    {
                        "slot_id": sid,
                        "weight": agg_w,
                        "cosine": best_cos,
                        "token_ids": list(self.memory.slot_spans[sid]),
                    }
                )
        ranked.sort(key=lambda item: (item["weight"], item["cosine"]), reverse=True)
        return ranked[: max(1, k_req)]

    @torch.no_grad()
    def build_memory_augmented_ids(
        self,
        query_ids: torch.Tensor,
        *,
        sep_ids: list[int] | None = None,
        attention_mask: torch.Tensor | None = None,
        top_k: int | None = None,
        min_weight: float | None = None,
        min_cosine: float | None = None,
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        """Prepend top-K neurally recalled verbatim spans ahead of query_ids (exact identity if none match)."""
        recalled = self.retrieve_memory_spans(
            query_ids,
            attention_mask=attention_mask,
            top_k=top_k,
            min_weight=min_weight,
            min_cosine=min_cosine,
        )
        if not recalled:
            return query_ids, []
        sep = [int(t) for t in sep_ids] if sep_ids else []
        prefix: list[int] = []
        for item in recalled:
            prefix.extend(item["token_ids"])
            if sep:
                prefix.extend(sep)
        prefix_t = torch.tensor([prefix], device=query_ids.device, dtype=query_ids.dtype)
        return torch.cat([prefix_t, query_ids], dim=1), recalled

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
