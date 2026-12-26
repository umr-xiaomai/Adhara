"""Configuration for Adhara-EM (External MoE) pragmatic graft adapters."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class EMConfig:
    """Configuration for grafting Adhara continual-learning adapters onto frozen MoE backbones."""

    em_name: str = "Adhara-EM-35B-A3B"
    base_model_id: str = "Qwen/Qwen4-35B-A3B"
    hidden_size: int = 2048
    num_layers: int = 40
    tap_layers: tuple[int, ...] = (15, 19, 23, 27, 31, 35)
    memory_slots: int = 1024
    writable_slots: int = 128
    memory_top_k: int = 4
    memory_key_dim: int = 256
    memory_value_rank: int = 256
    memory_read_mode: str = "span"
    span_query_source: str = "final"
    max_span_tokens: int = 64
    span_retrieve_min_weight: float = 0.25
    span_retrieve_min_cosine: float = 0.20
    span_candidate_top_k: int = 0
    span_hybrid_lexical_weight: float = 0.0
    write_slots: int = 4
    write_slot_dim: int = 128
    write_gate_threshold: float = 0.5
    overwrite_cosine_threshold: float = 0.80
    new_fact_overwrite_cosine: float = 0.97
    update_gate_threshold: float = 0.5
    bifurcation_rank: int = 64
    max_bifurcation_children: int = 128
    bifurcation_delta: float = 0.05
    load_in_4bit: bool = True

    def __post_init__(self) -> None:
        self.tap_layers = tuple(int(i) for i in self.tap_layers)
        if self.hidden_size < 1 or self.num_layers < 1:
            raise ValueError("hidden_size and num_layers must be positive")
        if not self.tap_layers or any(i < 0 or i >= self.num_layers for i in self.tap_layers):
            raise ValueError("tap_layers must be non-empty indices within [0, num_layers)")
        if self.memory_slots < 2 or not (1 <= self.writable_slots < self.memory_slots):
            raise ValueError("writable_slots must be in [1, memory_slots - 1]")
        if self.memory_top_k < 1 or self.memory_top_k > self.memory_slots:
            raise ValueError("memory_top_k must be in [1, memory_slots]")
        if min(self.memory_key_dim, self.memory_value_rank, self.write_slots, self.write_slot_dim, self.bifurcation_rank) < 1:
            raise ValueError("adapter dimensions must be positive")
        if not 0.0 < self.bifurcation_delta < 1.0:
            raise ValueError("bifurcation_delta must be in (0, 1)")
        if self.memory_read_mode not in ("span", "latent", "hybrid"):
            raise ValueError("memory_read_mode must be one of 'span', 'latent', 'hybrid'")
        if self.span_query_source not in ("final", "taps"):
            raise ValueError("span_query_source must be 'final' or 'taps'")
        if self.max_span_tokens < 1:
            raise ValueError("max_span_tokens must be positive")
        if self.span_candidate_top_k < 0:
            raise ValueError("span_candidate_top_k must be non-negative")
        if self.span_hybrid_lexical_weight < 0.0:
            raise ValueError("span_hybrid_lexical_weight must be non-negative")
        if not -1.0 < self.overwrite_cosine_threshold < 1.0:
            raise ValueError("overwrite_cosine_threshold must be in (-1, 1)")
        if not -1.0 < self.new_fact_overwrite_cosine <= 1.0:
            raise ValueError("new_fact_overwrite_cosine must be in (-1, 1]")
        if not 0.0 <= self.update_gate_threshold <= 1.0:
            raise ValueError("update_gate_threshold must be in [0, 1]")

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> EMConfig:
        key = str(name).strip().lower()
        presets: dict[str, dict[str, Any]] = {
            "35b_a3b": dict(
                em_name="Adhara-EM-35B-A3B",
                base_model_id="Qwen/Qwen4-35B-A3B",
                hidden_size=2048,
                num_layers=40,
                tap_layers=(15, 19, 23, 27, 31, 35),
                memory_slots=1024,
                writable_slots=128,
                memory_top_k=4,
                memory_key_dim=256,
                memory_value_rank=256,
                write_slots=4,
                write_slot_dim=128,
                bifurcation_rank=64,
                max_bifurcation_children=128,
                load_in_4bit=True,
            ),
            "35b_a3b_q36": dict(
                em_name="Adhara-EM-35B-A3B",
                base_model_id="Qwen/Qwen3.6-35B-A3B",
                hidden_size=2048,
                num_layers=40,
                tap_layers=(15, 19, 23, 27, 31, 35),
                memory_slots=1024,
                writable_slots=128,
                memory_top_k=4,
                memory_key_dim=256,
                memory_value_rank=256,
                write_slots=4,
                write_slot_dim=128,
                bifurcation_rank=64,
                max_bifurcation_children=128,
                load_in_4bit=True,
            ),
            "4b_qwen3": dict(
                em_name="Adhara-EM-4B-Qwen3",
                base_model_id="Qwen/Qwen3-4B-Instruct-2507",
                hidden_size=2560,
                num_layers=36,
                tap_layers=(11, 15, 19, 23, 27, 31),
                memory_slots=1024,
                writable_slots=128,
                memory_top_k=4,
                memory_key_dim=256,
                memory_value_rank=256,
                write_slots=4,
                write_slot_dim=128,
                bifurcation_rank=64,
                max_bifurcation_children=128,
                load_in_4bit=False,
            ),
            "4b_qwen3_1k": dict(
                em_name="Adhara3-EM-4B-Qwen3",
                base_model_id="Qwen/Qwen3-4B-Instruct-2507",
                hidden_size=2560,
                num_layers=36,
                tap_layers=(11, 15, 19, 23, 27, 31),
                memory_slots=2048,
                writable_slots=1024,
                memory_top_k=4,
                memory_key_dim=512,
                memory_value_rank=256,
                span_candidate_top_k=16,
                span_hybrid_lexical_weight=0.25,
                write_slots=4,
                write_slot_dim=128,
                bifurcation_rank=64,
                max_bifurcation_children=128,
                load_in_4bit=False,
            ),
            "tiny_test": dict(
                em_name="Adhara-EM-tiny-test",
                base_model_id="synthetic-tiny-moe",
                hidden_size=32,
                num_layers=4,
                tap_layers=(1, 3),
                memory_slots=16,
                writable_slots=4,
                memory_top_k=2,
                memory_key_dim=16,
                memory_value_rank=8,
                write_slots=2,
                write_slot_dim=8,
                bifurcation_rank=4,
                max_bifurcation_children=8,
                load_in_4bit=False,
            ),
        }
        if key not in presets:
            raise ValueError(f"unknown EM preset {name!r}; expected one of {sorted(presets)}")
        params = dict(presets[key])
        params.update(overrides)
        return cls(**params)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tap_layers"] = list(self.tap_layers)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EMConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        if "tap_layers" in valid:
            valid["tap_layers"] = tuple(int(i) for i in valid["tap_layers"])
        return cls(**valid)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> EMConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
