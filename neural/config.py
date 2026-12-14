"""Configuration and hardware-matched presets for Project Adhara v4.0."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Fixed special token IDs — bytes 0..255 occupy IDs [BYTE_OFFSET, BYTE_OFFSET + 255].
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
USER_ID = 3
AI_ID = 4
SYS_ID = 5
MEM_ID = 6
SEP_ID = 7
BYTE_OFFSET = 8
BASE_VOCAB_SIZE = BYTE_OFFSET + 256  # 264

SPECIAL_TOKENS: dict[str, int] = {
    "<PAD>": PAD_ID,
    "<BOS>": BOS_ID,
    "<EOS>": EOS_ID,
    "<USER>": USER_ID,
    "<AI>": AI_ID,
    "<SYS>": SYS_ID,
    "<MEM>": MEM_ID,
    "<SEP>": SEP_ID,
}
ID_TO_SPECIAL: dict[int, str] = {v: k for k, v in SPECIAL_TOKENS.items()}

# Pure unlabeled continuous internal state defaults (no hand-named discrete emotion labels).
# New v4.3 brains use a 16D zero-centered latent feature vector that evolves organically via
# the model's learned gated state head + real Titans memory surprise.
# Legacy 4D checkpoints keep their exact resting prior [0.85, 0.15, 0.0, 0.55] for 100% compatibility.
LEGACY_AFFECT_4D: tuple[float, ...] = (0.85, 0.15, 0.0, 0.55)


def default_latent_state(affect_dim: int) -> list[float]:
    dim = max(1, int(affect_dim))
    if dim == 4:
        return list(LEGACY_AFFECT_4D)
    return [0.0] * dim


@dataclass
class NeuralBrainConfig:
    """Architecture hyperparameters for Adhara v4.0 dynamic-memory neural brain."""

    preset: str = "base"
    vocab_size: int = 24576
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 0  # 0 => standard MHA (n_kv_heads == n_heads) for 100% legacy checkpoint compatibility
    n_layers: int = 12
    ffn_mult: float = 2.667
    ffn_hidden_override: int = 0  # >0 => exact FFN hidden size preserved across zero-forgetting Net2WiderNet growth
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    local_window_size: int = 0  # >0 => 3:1 hybrid sliding-window/global attention (O(1) KV on local layers up to 2M+)
    global_attn_every: int = 4
    dropout: float = 0.0
    norm_eps: float = 1e-6

    # Titans-style live VRAM neural long-term memory parameters
    memory_dim: int = 384
    memory_hidden: int = 768
    memory_chunk_size: int = 64
    memory_max_lr: float = 0.25
    memory_weight_norm_cap: float = 12.0
    memory_grad_clip: float = 1.0
    memory_init_std: float = 0.02

    # Continuous unlabeled 16D latent internal state vector (backward compatible with legacy 4D checkpoints)
    affect_dim: int = 16

    # Weight tying between input token embedding and output LM head
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be >= {BASE_VOCAB_SIZE}, got {self.vocab_size}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if self.n_kv_heads < 0:
            raise ValueError("n_kv_heads must be >= 0")
        if self.n_heads % self.effective_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by effective_kv_heads ({self.effective_kv_heads})"
            )
        if self.memory_chunk_size < 1:
            raise ValueError("memory_chunk_size must be >= 1")

    @property
    def effective_kv_heads(self) -> int:
        return int(self.n_kv_heads) if int(self.n_kv_heads) > 0 else int(self.n_heads)

    def is_global_layer(self, layer_idx: int) -> bool:
        """Hybrid attention schedule: every K-th layer and the final layer use Global YaRN attention."""
        if int(self.local_window_size) <= 0:
            return True
        every = max(1, int(self.global_attn_every))
        return ((int(layer_idx) + 1) % every == 0) or (int(layer_idx) == int(self.n_layers) - 1)

    def kv_cache_bytes_for_context(self, context_len: int, *, bytes_per_elem: int = 2) -> int:
        """Exact total KV-cache bytes across all local + global layers at any target context length (e.g. 1M/2M)."""
        kv_per_tok_layer = 2 * self.effective_kv_heads * self.head_dim * int(bytes_per_elem)
        total = 0
        for idx in range(self.n_layers):
            eff_len = int(context_len) if self.is_global_layer(idx) else min(int(context_len), int(self.local_window_size))
            total += eff_len * kv_per_tok_layer
        return total

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def ffn_hidden(self) -> int:
        if int(self.ffn_hidden_override) > 0:
            return int(self.ffn_hidden_override)
        raw = int(self.d_model * self.ffn_mult)
        # Round up to multiple of 64 for Tensor Core alignment
        return max(64, ((raw + 63) // 64) * 64)

    @property
    def affect_embed_dim(self) -> int:
        return min(128, self.d_model)

    def estimate_params(self) -> dict[str, int]:
        """Estimate slow backbone params and live VRAM fast-memory params."""
        emb = self.vocab_size * self.d_model
        lm_head = 0 if self.tie_embeddings else self.vocab_size * self.d_model
        a_dim = self.affect_embed_dim
        affect_enc = self.affect_dim * a_dim + a_dim * a_dim

        # Per layer: QKV+O GQA attn, SwiGLU FFN (3 projections), Memory slow projs + gates, AdaLN mod
        kv_dim = self.effective_kv_heads * self.head_dim
        attn = (self.d_model + 2 * kv_dim) * self.d_model + self.d_model * self.d_model
        ffn = 3 * self.d_model * self.ffn_hidden
        mem_slow = (
            3 * self.d_model * self.memory_dim
            + self.memory_dim * self.d_model
            + (self.d_model + self.affect_dim) * 4
            + 2 * self.memory_dim * self.memory_hidden
        )
        adaln = a_dim * (6 * self.d_model)
        per_layer_slow = attn + ffn + mem_slow + adaln
        total_slow = emb + lm_head + affect_enc + self.n_layers * per_layer_slow

        # Per layer live dynamic memory tensors: W1, W2 (plus momentum S1, S2)
        fast_weights = self.n_layers * 2 * self.memory_dim * self.memory_hidden
        return {
            "slow_backbone_params": total_slow,
            "live_fast_memory_weights": fast_weights,
            "live_fast_memory_with_momentum": fast_weights * 2,
            "total_params": total_slow + fast_weights,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NeuralBrainConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> NeuralBrainConfig:
        key = preset.strip().lower()
        if key not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
        merged = {**PRESETS[key], "preset": key, **overrides}
        return cls(**merged)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> NeuralBrainConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


PRESETS: dict[str, dict[str, Any]] = {
    # Fast CPU verification / CI preset (~1.4M params)
    "tiny": {
        "vocab_size": 1024,
        "d_model": 128,
        "n_heads": 4,
        "n_layers": 4,
        "ffn_mult": 2.5,
        "max_seq_len": 256,
        "memory_dim": 64,
        "memory_hidden": 128,
        "memory_chunk_size": 16,
    },
    # Single RTX 4090 fast scratch iteration (~45M params)
    "mini": {
        "vocab_size": 16384,
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 8,
        "ffn_mult": 2.667,
        "max_seq_len": 1024,
        "memory_dim": 256,
        "memory_hidden": 512,
        "memory_chunk_size": 32,
    },
    # RTX 3080 Ti 12GB / RTX 4090 fast sweet spot (~146M params w/ 32k vocab)
    "base": {
        "vocab_size": 32768,
        "d_model": 768,
        "n_heads": 12,
        "n_layers": 12,
        "ffn_mult": 2.667,
        "max_seq_len": 2048,
        "memory_dim": 384,
        "memory_hidden": 768,
        "memory_chunk_size": 128,
    },
    # RTX 4090 48GB sweet spot (~380M params, 20 layers, GQA 4:1 + 3:1 Hybrid 4K/Global YaRN)
    "mid": {
        "vocab_size": 32768,
        "d_model": 1024,
        "n_heads": 16,
        "n_kv_heads": 4,
        "n_layers": 20,
        "ffn_mult": 2.8,
        "max_seq_len": 4096,
        "rope_theta": 500000.0,
        "local_window_size": 4096,
        "global_attn_every": 4,
        "memory_dim": 512,
        "memory_hidden": 1024,
        "memory_chunk_size": 256,
    },
    # RTX 4090 48GB / A100 / A800 80GB (~740M params, 20L, GQA 4:1 + 3:1 Hybrid 4K/Global YaRN -> 1M/2M ready)
    "pro": {
        "vocab_size": 32768,
        "d_model": 1536,
        "n_heads": 16,
        "n_kv_heads": 4,
        "n_layers": 20,
        "ffn_mult": 2.85,
        "max_seq_len": 4096,
        "rope_theta": 500000.0,
        "local_window_size": 4096,
        "global_attn_every": 4,
        "memory_dim": 512,
        "memory_hidden": 1024,
        "memory_chunk_size": 256,
    },
    # A800 / A100 80GB 140h flagship (~1.06B live params, 24L = 18 Local 4K + 6 Global YaRN, GQA 7:1 -> 1M=6GB / 2M=12GB KV!)
    "1b": {
        "vocab_size": 32768,
        "d_model": 1792,
        "n_heads": 14,
        "n_kv_heads": 2,
        "n_layers": 24,
        "ffn_mult": 2.8,
        "max_seq_len": 4096,
        "rope_theta": 500000.0,
        "local_window_size": 4096,
        "global_attn_every": 4,
        "memory_dim": 512,
        "memory_hidden": 1024,
        "memory_chunk_size": 256,
    },
    # A100 / A800 80GB or RTX Pro 6000 96GB (~1.5B params, 24L, GQA 4:1 + 3:1 Hybrid 4K/Global YaRN -> 1M/2M ready)
    "xl": {
        "vocab_size": 32768,
        "d_model": 2048,
        "n_heads": 16,
        "n_kv_heads": 4,
        "n_layers": 24,
        "ffn_mult": 2.85,
        "max_seq_len": 4096,
        "rope_theta": 500000.0,
        "local_window_size": 4096,
        "global_attn_every": 4,
        "memory_dim": 640,
        "memory_hidden": 1280,
        "memory_chunk_size": 256,
    },
}
