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

    # Continuous unlabeled 16D latent internal state vector (0 disables affect hooks for pure core; 4D legacy)
    affect_dim: int = 16

    # Weight tying between input token embedding and output LM head
    tie_embeddings: bool = True

    # Adhara2.5 linear-time hybrid architecture & continual-learning upgrades (all default-off for v1.0.1 compat)
    arch_version: str = "adhara2"
    linear_attn_ratio: int = 0  # >0 (e.g. 7) => 7:1 hybrid Chunkwise Gated DeltaNet + Block-Sparse GQA
    delta_n_heads: int = 0  # 0 => defaults to n_heads
    delta_head_dim: int = 0  # 0 => defaults to head_dim
    delta_chunk_size: int = 64  # Power-of-2 chunk size for exact block-recursive WY DeltaNet
    delta_conv_kernel: int = 4  # Causal short depthwise conv kernel (0 disables)
    sparse_attn_block_size: int = 0  # >0 (e.g. 64) => sub-quadratic Top-K block-sparse attention on global layers
    sparse_attn_top_k: int = 8  # Historical summary blocks attended alongside sink + local window
    sparse_attn_learned_compress: bool = False  # True => Learned NSA++ per-head salience block compression
    sparse_attn_sub_tile: int = 0  # >0 => fine-grained causal query sub-tile size (0 defaults to block_size)
    sparse_attn_branch_gate: bool = False  # True => learned per-head dynamic blending of fine vs compressed NSA++
    qk_norm: bool = False  # True => per-head RMSNorm on Q and K before RoPE for large-scale training stability
    z_loss_weight: float = 0.0  # >0 (e.g. 1e-4) => LM head log-sum-exp z-loss preventing logit blowup
    latent_recur_steps: int = 0  # >0 (e.g. 4..8) => Universal adaptive-halting latent recurrent reasoning core
    latent_recur_mixer: bool = False  # True => Full-block input-injected causal attention + SwiGLU recurrence
    latent_recur_window: int = 0  # >0 => bounded sliding window for LatentRecurrentCore (0 => local_window_size or max_seq_len)
    latent_core_layer_idx: int = -1  # <0 => auto (n_layers // 2) - 1; pinned automatically across depth growth
    latent_ponder_weight: float = 0.01  # ACT ponder-cost weight encouraging fast halting on easy tokens
    latent_halt_epsilon: float = 0.01  # ACT cumulative halting threshold (1 - eps)
    enable_value_head: bool = False  # True => Native PRM Process Value Head V(h_t) in (0, 1) for search & RLVR
    enable_thought_proj: bool = False  # True => Continuous latent <MEM> thought projector (Coconut-style superposition)
    semantic_head_dim: int = 0  # >0 (e.g. 256) => native isotropic contrastive semantic projection head
    unified_semantic_routing: bool = False  # True => route micro-experts in isotropic SemanticHead space
    micro_expert_routing_decay: float = 1.0  # 1.0 => cumulative mean; <1.0 (e.g. 0.95) => causal bias-corrected EMA
    learnable_micro_expert_gate: bool = False  # True => per-expert learnable (gate_scale, gate_bias) calibration
    moe_num_experts: int = 0  # >0 (e.g. 8) => DeepSeek-style Shared + Top-K Routed Sparse MoE FFN
    moe_top_k: int = 2
    moe_expert_hidden: int = 0  # 0 => auto-derived from ffn_hidden
    moe_aux_loss_weight: float = 0.01
    moe_aux_free_balance: bool = False  # True => DeepSeek-V3 style auxiliary-loss-free dynamic router bias balancing
    context_dropout_prob: float = 0.0  # >0 => hard-evict attention KV mid-sequence to wake up live fast weights
    soul_bus_dim: int = 0  # >0 => Generation-Invariant Canonical Soul Bus (GICSB v2) zero-text cross-gen ABI
    soul_bus_slots: int = 4  # Canonical relative-depth bus slots distributed across the network
    soul_bus_layer_indices: tuple[int, ...] | list[int] | None = None  # Pinned layer indices across depth growth
    soul_bus_memory: bool = False  # True => portable Delta-Rule bus_live_S state inside CanonicalSoulBusSlot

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
        if self.affect_dim < 0:
            raise ValueError("affect_dim must be >= 0")
        if self.linear_attn_ratio < 0:
            raise ValueError("linear_attn_ratio must be >= 0")
        if self.delta_chunk_size < 2 or (self.delta_chunk_size & (self.delta_chunk_size - 1)) != 0:
            raise ValueError(f"delta_chunk_size must be a power of 2 >= 2, got {self.delta_chunk_size}")
        if self.sparse_attn_block_size < 0:
            raise ValueError("sparse_attn_block_size must be >= 0")
        if self.sparse_attn_sub_tile < 0:
            raise ValueError("sparse_attn_sub_tile must be >= 0")
        if self.latent_recur_steps < 0:
            raise ValueError("latent_recur_steps must be >= 0")
        if self.moe_num_experts < 0:
            raise ValueError("moe_num_experts must be >= 0")
        if self.moe_num_experts > 0 and not (1 <= self.moe_top_k <= self.moe_num_experts):
            raise ValueError(f"moe_top_k ({self.moe_top_k}) must be in [1, {self.moe_num_experts}]")
        if self.soul_bus_dim < 0:
            raise ValueError("soul_bus_dim must be >= 0")
        if self.soul_bus_slots < 1:
            raise ValueError("soul_bus_slots must be >= 1")
        if self.z_loss_weight < 0.0:
            raise ValueError("z_loss_weight must be >= 0.0")
        if not (0.0 < float(self.micro_expert_routing_decay) <= 1.0):
            raise ValueError(
                f"micro_expert_routing_decay must be in (0.0, 1.0], got {self.micro_expert_routing_decay}"
            )
        if self.latent_recur_window < 0:
            raise ValueError("latent_recur_window must be >= 0")

    @property
    def effective_latent_window(self) -> int:
        """Bounded sliding-window size for LatentRecurrentCore causal attention (prevents O(L^2) masks)."""
        if int(self.latent_recur_window) > 0:
            return int(self.latent_recur_window)
        if int(self.local_window_size) > 0:
            return int(self.local_window_size)
        return int(self.max_seq_len)

    @property
    def effective_kv_heads(self) -> int:
        return int(self.n_kv_heads) if int(self.n_kv_heads) > 0 else int(self.n_heads)

    @property
    def effective_delta_heads(self) -> int:
        return int(self.delta_n_heads) if int(self.delta_n_heads) > 0 else int(self.n_heads)

    @property
    def effective_delta_head_dim(self) -> int:
        return int(self.delta_head_dim) if int(self.delta_head_dim) > 0 else int(self.head_dim)

    @property
    def effective_moe_expert_hidden(self) -> int:
        if int(self.moe_expert_hidden) > 0:
            return int(self.moe_expert_hidden)
        raw = max(64, self.ffn_hidden // 2)
        return max(64, ((raw + 63) // 64) * 64)

    def is_linear_layer(self, layer_idx: int) -> bool:
        """True when layer_idx uses O(L) Chunkwise Gated DeltaNet instead of quadratic attention."""
        ratio = int(self.linear_attn_ratio)
        if ratio <= 0:
            return False
        period = ratio + 1
        idx = int(layer_idx)
        # Keep every (ratio+1)-th layer AND the final layer as sparse retrieval attention
        if idx == int(self.n_layers) - 1:
            return False
        return ((idx + 1) % period) != 0

    def is_global_layer(self, layer_idx: int) -> bool:
        """Hybrid attention schedule: every K-th layer and the final layer use Global / Sparse Attention."""
        if self.is_linear_layer(layer_idx):
            return False
        if int(self.linear_attn_ratio) > 0:
            return True
        if int(self.local_window_size) <= 0:
            return True
        every = max(1, int(self.global_attn_every))
        return ((int(layer_idx) + 1) % every == 0) or (int(layer_idx) == int(self.n_layers) - 1)

    def soul_bus_slot_map(self) -> dict[int, int]:
        """Map layer_idx -> canonical relative-depth slot_id (0..K-1) when soul_bus_dim > 0."""
        if int(self.soul_bus_dim) <= 0:
            return {}
        if self.soul_bus_layer_indices:
            return {int(l_idx): slot_id for slot_id, l_idx in enumerate(self.soul_bus_layer_indices)}
        n = int(self.n_layers)
        k = min(int(self.soul_bus_slots), n)
        upper = list(range(n // 2, n))
        pool = upper if len(upper) >= k else list(range(n))
        m = len(pool)
        if k == 1:
            chosen = [pool[-1]]
        else:
            chosen = [pool[round(i * (m - 1) / (k - 1))] for i in range(k)]
        return {layer_idx: slot_id for slot_id, layer_idx in enumerate(chosen)}

    def kv_cache_bytes_for_context(self, context_len: int, *, bytes_per_elem: int = 2) -> int:
        """Exact total KV-cache + constant linear-state bytes across all layers at target context length."""
        kv_per_tok_layer = 2 * self.effective_kv_heads * self.head_dim * int(bytes_per_elem)
        delta_state_bytes = (
            self.effective_delta_heads * self.effective_delta_head_dim * self.effective_delta_head_dim * 4
        )
        total = 0
        for idx in range(self.n_layers):
            if self.is_linear_layer(idx):
                total += delta_state_bytes
            else:
                eff_len = (
                    int(context_len)
                    if self.is_global_layer(idx)
                    else min(int(context_len), int(self.local_window_size))
                )
                total += eff_len * kv_per_tok_layer
        if int(self.latent_recur_steps) > 0 and bool(self.latent_recur_mixer):
            total += int(self.latent_recur_steps) * min(int(context_len), self.effective_latent_window) * kv_per_tok_layer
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
        if int(self.affect_dim) <= 0:
            return 0
        return min(128, self.d_model)

    def estimate_params(self) -> dict[str, int]:
        """Estimate slow backbone params and live VRAM fast-memory params."""
        emb = self.vocab_size * self.d_model
        lm_head = 0 if self.tie_embeddings else self.vocab_size * self.d_model
        a_dim = self.affect_embed_dim
        affect_enc = (self.affect_dim * a_dim + a_dim * a_dim) if a_dim > 0 else 0
        sem_head = (
            (self.d_model * max(64, self.d_model // 2) + max(64, self.d_model // 2) * self.semantic_head_dim)
            if int(self.semantic_head_dim) > 0
            else 0
        )

        kv_dim = self.effective_kv_heads * self.head_dim
        delta_dim = self.effective_delta_heads * self.effective_delta_head_dim
        if int(self.moe_num_experts) > 0:
            exp_h = self.effective_moe_expert_hidden
            ffn = (
                3 * self.d_model * exp_h * (1 + int(self.moe_num_experts))
                + self.d_model * int(self.moe_num_experts)
            )
        else:
            ffn = 3 * self.d_model * self.ffn_hidden
        adaln = a_dim * (6 * self.d_model) if a_dim > 0 else 0

        total_slow = emb + lm_head + affect_enc + sem_head
        if int(self.soul_bus_dim) > 0:
            total_slow += len(self.soul_bus_slot_map()) * (2 * self.d_model + 1) * int(self.soul_bus_dim)
        fast_weights = 0
        for idx in range(self.n_layers):
            if self.is_linear_layer(idx):
                # Gated DeltaNet linear layer: QKV+G+O projections + decay/write gates + S_init prior
                mixer = (
                    4 * self.d_model * delta_dim
                    + delta_dim * self.d_model
                    + (self.d_model + self.affect_dim) * 2 * self.effective_delta_heads
                    + self.effective_delta_heads * self.effective_delta_head_dim * self.effective_delta_head_dim
                )
                total_slow += mixer + ffn + adaln
                fast_weights += (
                    self.effective_delta_heads * self.effective_delta_head_dim * self.effective_delta_head_dim
                )
            else:
                attn = (self.d_model + 2 * kv_dim) * self.d_model + self.d_model * self.d_model
                mem_slow = (
                    3 * self.d_model * self.memory_dim
                    + self.memory_dim * self.d_model
                    + (self.d_model + self.affect_dim) * 4
                    + 2 * self.memory_dim * self.memory_hidden
                ) if int(self.linear_attn_ratio) == 0 else 0
                total_slow += attn + ffn + mem_slow + adaln
                if int(self.linear_attn_ratio) == 0:
                    fast_weights += 2 * self.memory_dim * self.memory_hidden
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
    # --- Adhara2.5 Presets: O(L) Chunkwise Gated DeltaNet + Block-Sparse GQA + Contrastive Semantic Head ---
    # Fast CPU verification / CI preset (~2M params, 3 DeltaNet + 1 Block-Sparse GQA)
    "adhara25_tiny": {
        "arch_version": "adhara2.5",
        "vocab_size": 1024,
        "d_model": 128,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 4,
        "ffn_mult": 2.5,
        "max_seq_len": 256,
        "rope_theta": 500000.0,
        "local_window_size": 64,
        "linear_attn_ratio": 3,
        "delta_n_heads": 4,
        "delta_head_dim": 32,
        "delta_chunk_size": 16,
        "delta_conv_kernel": 4,
        "sparse_attn_block_size": 16,
        "sparse_attn_top_k": 4,
        "semantic_head_dim": 64,
        "context_dropout_prob": 0.25,
        "memory_dim": 64,
        "memory_hidden": 128,
        "memory_chunk_size": 16,
    },
    # Local RTX 3060 12GB Phase-0 mechanism sandbox (~100M params, 10 DeltaNet + 2 Block-Sparse GQA)
    "adhara25_sandbox": {
        "arch_version": "adhara2.5",
        "vocab_size": 32768,
        "d_model": 768,
        "n_heads": 12,
        "n_kv_heads": 4,
        "n_layers": 12,
        "ffn_mult": 2.667,
        "max_seq_len": 4096,
        "rope_theta": 1000000.0,
        "local_window_size": 512,
        "linear_attn_ratio": 5,
        "delta_n_heads": 12,
        "delta_head_dim": 64,
        "delta_chunk_size": 64,
        "delta_conv_kernel": 4,
        "sparse_attn_block_size": 64,
        "sparse_attn_top_k": 8,
        "semantic_head_dim": 256,
        "context_dropout_prob": 0.25,
        "memory_dim": 384,
        "memory_hidden": 768,
        "memory_chunk_size": 64,
    },
    # Adhara2.5-0.5B Dense Seed (~500M params, 24L = 21 Gated DeltaNet + 3 Block-Sparse GQA, 32K->128K+)
    "adhara25_0.5b": {
        "arch_version": "adhara2.5",
        "vocab_size": 32768,
        "d_model": 1280,
        "n_heads": 16,
        "n_kv_heads": 4,
        "n_layers": 24,
        "ffn_mult": 2.667,
        "max_seq_len": 32768,
        "rope_theta": 1000000.0,
        "local_window_size": 1024,
        "linear_attn_ratio": 7,
        "delta_n_heads": 16,
        "delta_head_dim": 80,
        "delta_chunk_size": 64,
        "delta_conv_kernel": 4,
        "sparse_attn_block_size": 64,
        "sparse_attn_top_k": 12,
        "sparse_attn_learned_compress": True,
        "latent_recur_steps": 4,
        "latent_recur_mixer": True,
        "latent_ponder_weight": 0.01,
        "enable_value_head": True,
        "enable_thought_proj": True,
        "semantic_head_dim": 256,
        "context_dropout_prob": 0.25,
        "memory_dim": 512,
        "memory_hidden": 1024,
        "memory_chunk_size": 64,
    },
    # Adhara2.5-1.5B-A0.45B Sparse MoE (~1.5B total / ~450M active, 24L = 21 Gated DeltaNet + 3 Block-Sparse GQA)
    "adhara25_1.5b_moe": {
        "arch_version": "adhara2.5",
        "vocab_size": 32768,
        "d_model": 1024,
        "n_heads": 16,
        "n_kv_heads": 4,
        "n_layers": 24,
        "ffn_mult": 2.667,
        "max_seq_len": 32768,
        "rope_theta": 1000000.0,
        "local_window_size": 1024,
        "linear_attn_ratio": 7,
        "delta_n_heads": 16,
        "delta_head_dim": 64,
        "delta_chunk_size": 64,
        "delta_conv_kernel": 4,
        "sparse_attn_block_size": 64,
        "sparse_attn_top_k": 12,
        "sparse_attn_learned_compress": True,
        "latent_recur_steps": 4,
        "latent_recur_mixer": True,
        "latent_ponder_weight": 0.01,
        "enable_value_head": True,
        "enable_thought_proj": True,
        "semantic_head_dim": 256,
        "moe_num_experts": 8,
        "moe_top_k": 2,
        "moe_expert_hidden": 1024,
        "moe_aux_loss_weight": 0.01,
        "context_dropout_prob": 0.25,
        "memory_dim": 512,
        "memory_hidden": 1024,
        "memory_chunk_size": 64,
    },
    # Fast CPU/GPU deep-reasoning verification preset (Full-Block Latent Recursion + Continuous <MEM> + PRM Value Head)
    "adhara25_reasoner_tiny": {
        "arch_version": "adhara2.5",
        "vocab_size": 1024,
        "d_model": 128,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 4,
        "ffn_mult": 2.5,
        "max_seq_len": 256,
        "rope_theta": 500000.0,
        "local_window_size": 64,
        "linear_attn_ratio": 3,
        "delta_n_heads": 4,
        "delta_head_dim": 32,
        "delta_chunk_size": 16,
        "delta_conv_kernel": 4,
        "sparse_attn_block_size": 16,
        "sparse_attn_top_k": 4,
        "sparse_attn_learned_compress": True,
        "latent_recur_steps": 4,
        "latent_recur_mixer": True,
        "latent_ponder_weight": 0.01,
        "enable_value_head": True,
        "enable_thought_proj": True,
        "semantic_head_dim": 64,
        "context_dropout_prob": 0.25,
        "memory_dim": 64,
        "memory_hidden": 128,
        "memory_chunk_size": 16,
    },
    # Adhara2.5-1B Dense Frontier (~1.1B params, 65K vocab, 24L 7:1 DeltaNet + NSA++, GICSB v2 bus + memory)
    "adhara25_1b": {
        "arch_version": "adhara2.5",
        "vocab_size": 65536,
        "d_model": 1792,
        "n_heads": 14,
        "n_kv_heads": 2,
        "n_layers": 24,
        "ffn_mult": 2.8,
        "max_seq_len": 32768,
        "rope_theta": 1000000.0,
        "local_window_size": 1024,
        "linear_attn_ratio": 7,
        "delta_n_heads": 14,
        "delta_head_dim": 128,
        "delta_chunk_size": 64,
        "delta_conv_kernel": 4,
        "sparse_attn_block_size": 64,
        "sparse_attn_top_k": 16,
        "sparse_attn_learned_compress": True,
        "sparse_attn_sub_tile": 64,
        "sparse_attn_branch_gate": True,
        "qk_norm": True,
        "z_loss_weight": 1e-4,
        "latent_recur_steps": 4,
        "latent_recur_mixer": True,
        "latent_ponder_weight": 0.01,
        "enable_value_head": True,
        "enable_thought_proj": True,
        "semantic_head_dim": 256,
        "unified_semantic_routing": True,
        "micro_expert_routing_decay": 0.95,
        "learnable_micro_expert_gate": True,
        "context_dropout_prob": 0.25,
        "soul_bus_dim": 256,
        "soul_bus_slots": 4,
        "soul_bus_memory": True,
        "affect_dim": 0,
        "memory_dim": 512,
        "memory_hidden": 1024,
        "memory_chunk_size": 64,
    },
    # Adhara2.5-3B-A0.85B Sparse MoE (65K vocab, 28L 7:1, 16 routed experts Top-2, aux-loss-free balancing)
    "adhara25_3b_moe": {
        "arch_version": "adhara2.5",
        "vocab_size": 65536,
        "d_model": 1536,
        "n_heads": 16,
        "n_kv_heads": 4,
        "n_layers": 28,
        "ffn_mult": 2.667,
        "max_seq_len": 65536,
        "rope_theta": 2000000.0,
        "local_window_size": 1024,
        "linear_attn_ratio": 7,
        "delta_n_heads": 16,
        "delta_head_dim": 96,
        "delta_chunk_size": 64,
        "delta_conv_kernel": 4,
        "sparse_attn_block_size": 64,
        "sparse_attn_top_k": 16,
        "sparse_attn_learned_compress": True,
        "sparse_attn_sub_tile": 64,
        "sparse_attn_branch_gate": True,
        "qk_norm": True,
        "z_loss_weight": 1e-4,
        "latent_recur_steps": 6,
        "latent_recur_mixer": True,
        "latent_ponder_weight": 0.01,
        "enable_value_head": True,
        "enable_thought_proj": True,
        "semantic_head_dim": 256,
        "unified_semantic_routing": True,
        "micro_expert_routing_decay": 0.95,
        "learnable_micro_expert_gate": True,
        "moe_num_experts": 16,
        "moe_top_k": 2,
        "moe_expert_hidden": 1024,
        "moe_aux_loss_weight": 0.001,
        "moe_aux_free_balance": True,
        "context_dropout_prob": 0.25,
        "soul_bus_dim": 256,
        "soul_bus_slots": 4,
        "soul_bus_memory": True,
        "affect_dim": 0,
        "memory_dim": 512,
        "memory_hidden": 1024,
        "memory_chunk_size": 64,
    },
    # Adhara2.5-7B-A1.6B Frontier Sparse MoE (131K vocab, 32L 7:1, 32 routed experts Top-2, 512D Soul Bus)
    "adhara25_7b_moe": {
        "arch_version": "adhara2.5",
        "vocab_size": 131072,
        "d_model": 2048,
        "n_heads": 16,
        "n_kv_heads": 4,
        "n_layers": 32,
        "ffn_mult": 2.667,
        "max_seq_len": 131072,
        "rope_theta": 5000000.0,
        "local_window_size": 2048,
        "linear_attn_ratio": 7,
        "delta_n_heads": 16,
        "delta_head_dim": 128,
        "delta_chunk_size": 64,
        "delta_conv_kernel": 4,
        "sparse_attn_block_size": 64,
        "sparse_attn_top_k": 24,
        "tie_embeddings": False,
        "sparse_attn_learned_compress": True,
        "sparse_attn_sub_tile": 64,
        "sparse_attn_branch_gate": True,
        "qk_norm": True,
        "z_loss_weight": 1e-4,
        "latent_recur_steps": 8,
        "latent_recur_mixer": True,
        "latent_ponder_weight": 0.01,
        "enable_value_head": True,
        "enable_thought_proj": True,
        "semantic_head_dim": 512,
        "unified_semantic_routing": True,
        "micro_expert_routing_decay": 0.95,
        "learnable_micro_expert_gate": True,
        "moe_num_experts": 32,
        "moe_top_k": 2,
        "moe_expert_hidden": 1024,
        "moe_aux_loss_weight": 0.001,
        "moe_aux_free_balance": True,
        "context_dropout_prob": 0.25,
        "soul_bus_dim": 512,
        "soul_bus_slots": 4,
        "soul_bus_memory": True,
        "affect_dim": 0,
        "memory_dim": 640,
        "memory_hidden": 1280,
        "memory_chunk_size": 64,
    },
}
