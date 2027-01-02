"""Configuration and exact parameter accounting for Adhara-SRG (Self-Routing Graph)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Reserved atomic structural tokens (IDs 0..7) compatible with ByteBPETokenizer.
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
USER_ID = 3
AI_ID = 4
SYS_ID = 5
MEM_ID = 6
SEP_ID = 7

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
BYTE_OFFSET = len(SPECIAL_TOKENS)  # Raw UTF-8 bytes 0..255 map to IDs 8..263
BASE_VOCAB_SIZE = BYTE_OFFSET + 256  # 264


@dataclass
class SRGConfig:
    """Architecture specification for Adhara-SRG (Self-Routing Graph).

    Eliminates rigid Transformer layer stacks: autonomous sequence operators
    (LatentAttnOp and DeltaRecurrentOp) and paged dual-state compute units
    coexist inside one spherical routing-state space.
    """

    # Core dimensions
    vocab_size: int = 32768
    d_model: int = 512
    d_routing: int = 64
    d_kv_latent: int = 64
    unit_rank: int = 32
    residual_ff_dim: int = 192
    tie_embeddings: bool = True

    # Native 3D (t, y, x) M-RoPE coordinates for future multimodal extension
    pos_ndims: int = 3
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    rope_partial_factor: float = 1.0  # Proportional M-RoPE (p-RoPE): rotate leading p fraction, leave tail NoPE
    attn_v_norm: bool = False  # Scale-free RMSNorm on attention values for deep recurrent stability
    attention_window: int = 0
    summary_block: int = 0
    fast_dispatch: bool = False
    kernel_backend: str = "auto"
    packed_step_cache_max_mb: int = 3072  # Skip redundant full-pool BF16 UG/VE copies above this cap (e.g., 8B-A1B)
    sparse_seq_dispatch: bool = False
    balance_key_budget: bool = False
    sequential_residual: bool = False  # feed the current sequence update into the shared FFN
    residual_shift: bool = False
    attention_decay: bool = False
    norm_eps: float = 1e-6

    # Layerless dynamic routing steps + optional Huginn/LOOM sandwich & MoR dynamic depth
    n_steps: int = 16
    max_steps: int = 24
    prelude_steps: int = 0
    coda_steps: int = 0
    input_injection: bool = False
    input_injection_scale: float = 0.1
    step_conditioning: bool = False  # Per-step zero-init embeddings so shared core ops differentiate depth phases
    attn_res_enabled: bool = False  # Depth-wise Block Attention Residuals across SRG routing steps
    attn_res_block_size: int = 2
    mtp_steps: int = 0  # Lightweight Multi-Token Prediction lookahead stages (0 disables MTP)
    mtp_loss_weight: float = 0.3
    mor_token_exit: bool = False
    halt_threshold: float = 0.92
    checkpoint_steps_per_segment: int = 4

    # Autonomous sequence operator pool (no fixed layer indices)
    n_attn_ops: int = 6
    n_delta_ops: int = 2
    attn_heads: int = 8
    delta_heads: int = 8
    delta_chunk_size: int = 64
    delta_conv_kernel: int = 4
    top_k_seq_ops: int = 1
    seq_op_temp: float = 0.35

    # Unified paged unit pool (dual-state: locked units + online writable slots)
    page_size: int = 512
    init_pages: int = 3
    max_pages: int = 11
    max_bifurcation_children: int = 0
    max_bifurcation_depth: int = 1
    writable_slots: int = 128
    top_k_units: int = 32
    top_k_writable: int = 2

    # Self-routing & Subspace Split Expansion (SSE) dynamics
    aligned_routing: bool = False
    contextual_routing: bool = False
    span_width: int = 5
    span_top_k: int = 0  # zero preserves the legacy checkpoint layout
    span_search_bands: int = 16
    span_content_dim: int = 128
    role_rank: int = 16
    span_interaction: float = 0.0
    gated_context: bool = False
    competitive_read: bool = False
    routing_temp: float = 0.25
    routing_momentum: float = 0.70
    revisit_decay: float = 0.50
    revisit_damping: float = 1.50
    balance_lr: float = 0.01
    pair_cos_threshold: float = 0.95
    pair_weight_cos_threshold: float = 0.96
    pair_unbind_steps: int = 1000
    pair_balance_weight: float = 0.25
    split_epsilon: float = 0.02
    axis_lr: float = 0.05

    # Unified online slot write head (end-conditioned multi-slot Delta updater)
    write_slots: int = 4
    write_slot_dim: int = 32
    write_top_k: int = 4
    write_norm_cap: float = 4.0
    write_key_shift: float = 0.35
    write_gate_threshold: float = 0.02
    write_context_gate: bool = False

    # Full-duplex dual-stream interface (text today; reserved multi-codebook / raw-PCM audio tomorrow)
    duplex_enabled: bool = False
    duplex_tick_ms: int = 80
    duplex_audio_codebooks: int = 0
    duplex_audio_vocab_size: int = 0
    duplex_raw_audio_frame_samples: int = 0  # Encoder-free 16 kHz raw PCM frame (e.g. 640 = 40 ms)
    duplex_raw_audio_hop_samples: int = 0
    duplex_world_state_dim: int = 0  # Optional zero-init explicit WSV state-frame bridge dim (0 disables)

    # Native EM-style dual-gate lossless episodic memory (0.0 step-0 drift when empty)
    episodic_memory_enabled: bool = False
    episodic_slots: int = 2048
    episodic_writable_slots: int = 1024
    episodic_key_dim: int = 128
    episodic_top_k: int = 4
    episodic_candidate_top_k: int = 16
    episodic_hybrid_lexical_weight: float = 0.25
    episodic_min_weight: float = 0.15
    episodic_min_cosine: float = 0.20
    episodic_overwrite_cos_new: float = 0.97
    episodic_overwrite_cos_update: float = 0.80
    episodic_write_threshold: float = 0.50
    episodic_update_threshold: float = 0.50
    episodic_max_span_tokens: int = 96

    # Training stability
    z_loss_weight: float = 1e-4
    dropout: float = 0.0
    preset_name: str = "verify_0.1b"

    def __post_init__(self) -> None:
        if self.max_bifurcation_children < 0 or self.max_bifurcation_depth < 1:
            raise ValueError("invalid local split capacity or depth")
        if self.attention_window and self.attention_decay:
            raise ValueError("attention decay requires full attention")
        if min(self.attention_window, self.summary_block) < 0 or (self.summary_block and not self.attention_window):
            raise ValueError("summary blocks require a positive attention window")
        if self.span_top_k < 0 or self.span_top_k > self.init_pages * self.page_size - self.writable_slots:
            raise ValueError("invalid span dispatch budget")
        if not 1 <= self.span_search_bands <= 64:
            raise ValueError("span_search_bands must be between 1 and 64")
        if self.span_top_k and self.span_interaction:
            raise ValueError("span_interaction applies only to the dense transition")
        if self.span_top_k and not self.contextual_routing:
            raise ValueError("span dispatch requires contextual routing")
        if self.contextual_routing and (self.aligned_routing or not self.tie_embeddings):
            raise ValueError("contextual routing needs tied embeddings and replaces aligned routing")
        if self.competitive_read and not self.span_top_k:
            raise ValueError("competitive read needs a paged transition")
        if (self.gated_context or self.span_interaction) and not self.contextual_routing:
            raise ValueError("context options require contextual_routing")
        if not 0 <= self.span_interaction < float("inf"):
            raise ValueError("span_interaction must be finite and nonnegative")
        if min(self.span_width, self.role_rank, self.span_content_dim) < 1:
            raise ValueError("span_width and role_rank must be positive")
        if self.aligned_routing and (self.d_routing != self.d_model or not self.tie_embeddings):
            raise ValueError("aligned routing requires tied embeddings and d_routing == d_model")
        if self.vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be >= {BASE_VOCAB_SIZE}, got {self.vocab_size}")
        if self.d_model % self.attn_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by attn_heads ({self.attn_heads})")
        if self.d_model % self.delta_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by delta_heads ({self.delta_heads})")
        if (self.d_model // self.attn_heads) % 2 != 0:
            raise ValueError("attn head_dim must be even for M-RoPE")
        if self.n_attn_ops + self.n_delta_ops < 1:
            raise ValueError("at least 1 sequence operator is required")
        if self.top_k_seq_ops < 1 or self.top_k_seq_ops > self.n_attn_ops + self.n_delta_ops:
            raise ValueError("top_k_seq_ops must be in [1, n_attn_ops + n_delta_ops]")
        if self.page_size < 4 or self.init_pages < 1:
            raise ValueError("page_size must be >= 4 and init_pages >= 1")
        if self.max_pages < self.init_pages:
            raise ValueError("max_pages must be at least init_pages")
        total_init_units = self.page_size * self.init_pages
        if self.writable_slots < 1 or self.writable_slots >= total_init_units:
            raise ValueError(f"writable_slots ({self.writable_slots}) must be in [1, {total_init_units - 1}]")
        if self.top_k_units < 1 or self.top_k_units > total_init_units:
            raise ValueError(f"top_k_units ({self.top_k_units}) must be in [1, {total_init_units}]")
        if self.delta_chunk_size < 2 or (self.delta_chunk_size & (self.delta_chunk_size - 1)) != 0:
            raise ValueError(f"delta_chunk_size must be a power of 2 >= 2, got {self.delta_chunk_size}")
        if self.n_steps < 1 or self.max_steps < self.n_steps:
            raise ValueError("n_steps must be >= 1 and max_steps >= n_steps")
        if self.prelude_steps < 0 or self.coda_steps < 0:
            raise ValueError("prelude_steps and coda_steps must be non-negative")
        if not (0.0 < float(self.rope_partial_factor) <= 1.0):
            raise ValueError(f"rope_partial_factor must be in (0, 1], got {self.rope_partial_factor}")
        if self.attn_res_block_size < 1:
            raise ValueError("attn_res_block_size must be >= 1")
        if self.mtp_steps < 0:
            raise ValueError("mtp_steps must be non-negative")
        if self.mtp_loss_weight < 0.0:
            raise ValueError("mtp_loss_weight must be non-negative")
        if self.kernel_backend not in ("auto", "pytorch", "triton", "grouped_mm"):
            raise ValueError(f"unknown kernel_backend {self.kernel_backend!r}")
        if self.packed_step_cache_max_mb < 0:
            raise ValueError("packed_step_cache_max_mb must be non-negative")
        if not (0.0 < float(self.pair_cos_threshold) <= 1.0):
            raise ValueError(f"pair_cos_threshold must be in (0, 1], got {self.pair_cos_threshold}")
        if not (0.0 < float(self.pair_weight_cos_threshold) <= 1.0):
            raise ValueError(f"pair_weight_cos_threshold must be in (0, 1], got {self.pair_weight_cos_threshold}")
        if self.pair_unbind_steps < 0:
            raise ValueError("pair_unbind_steps must be non-negative")
        if float(self.pair_balance_weight) < 0.0:
            raise ValueError("pair_balance_weight must be non-negative")
        if self.episodic_memory_enabled:
            if self.episodic_slots < 2 or not 1 <= self.episodic_writable_slots <= self.episodic_slots:
                raise ValueError("invalid episodic_slots / episodic_writable_slots")
            if self.episodic_key_dim < 8 or self.episodic_top_k < 1:
                raise ValueError("invalid episodic_key_dim or episodic_top_k")
        if self.duplex_tick_ms < 1:
            raise ValueError("duplex_tick_ms must be positive")
        if self.duplex_audio_codebooks < 0 or self.duplex_audio_vocab_size < 0:
            raise ValueError("duplex audio dimensions must be non-negative")
        if self.duplex_audio_codebooks > 0:
            if not self.duplex_enabled:
                raise ValueError("duplex_audio_codebooks requires duplex_enabled=True")
            if self.duplex_audio_vocab_size < 2:
                raise ValueError("duplex_audio_vocab_size must be >= 2 when duplex_audio_codebooks > 0")
        if self.duplex_raw_audio_frame_samples < 0 or self.duplex_raw_audio_hop_samples < 0:
            raise ValueError("duplex raw audio frame/hop samples must be non-negative")
        if self.duplex_raw_audio_frame_samples > 0 and not self.duplex_enabled:
            raise ValueError("duplex_raw_audio_frame_samples requires duplex_enabled=True")

    @property
    def n_seq_ops(self) -> int:
        return self.n_attn_ops + self.n_delta_ops

    @property
    def attn_head_dim(self) -> int:
        return self.d_model // self.attn_heads

    @property
    def delta_head_dim(self) -> int:
        return self.d_model // self.delta_heads

    @property
    def span_dim(self) -> int:
        return min(self.span_content_dim, self.d_model) + self.role_rank

    def seats_for_pages(self, pages: int) -> int:
        """Exchange unit seats for extra routing keys at nominal depth."""
        if not self.balance_key_budget or pages <= self.init_pages:
            return self.top_k_units
        key = self.d_routing + (self.unit_rank * self.span_dim if self.span_top_k else 0)
        seat = (3 * self.d_model + self.d_routing) * self.unit_rank
        per_page = (self.page_size * key + seat - 1) // seat
        removed = ((pages - self.init_pages) * per_page + self.n_steps - 1) // self.n_steps
        return max(1, self.top_k_units - removed)

    @property
    def params_per_unit(self) -> int:
        # U (r*d) + G (r*d) + V (d*r) + E (d_r*r) + k_in (d_r)
        return ((3 * self.unit_rank * self.d_model) + (self.d_routing * self.unit_rank) + self.d_routing
                + (self.unit_rank * (self.span_dim + self.span_width * self.d_model) if self.span_top_k else 0))

    @property
    def params_per_page(self) -> int:
        return self.page_size * self.params_per_unit

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> SRGConfig:
        key = str(name).strip().lower()
        presets: dict[str, dict[str, Any]] = {
            # Fast CPU tests (0.83M init -> 1.68M max, 0.72M nominal dispatch upper bound)
            "tiny": dict(
                vocab_size=512,
                d_model=128,
                d_routing=32,
                d_kv_latent=32,
                unit_rank=16,
                residual_ff_dim=64,
                tie_embeddings=True,
                max_seq_len=256,
                n_steps=6,
                max_steps=10,
                checkpoint_steps_per_segment=3,
                n_attn_ops=2,
                n_delta_ops=2,
                attn_heads=4,
                delta_heads=4,
                delta_chunk_size=16,
                delta_conv_kernel=4,
                top_k_seq_ops=1,
                page_size=32,
                init_pages=2,
                max_pages=6,
                writable_slots=12,
                top_k_units=8,
                write_slots=4,
                write_slot_dim=16,
                write_top_k=3,
                preset_name="tiny",
            ),
            # Small GPU sandbox (18.91M init -> 49.06M max, 6.97M nominal dispatch upper bound)
            "small": dict(
                vocab_size=8192,
                d_model=256,
                d_routing=48,
                d_kv_latent=48,
                unit_rank=24,
                residual_ff_dim=128,
                tie_embeddings=True,
                max_seq_len=1024,
                n_steps=10,
                max_steps=16,
                checkpoint_steps_per_segment=5,
                n_attn_ops=3,
                n_delta_ops=3,
                attn_heads=4,
                delta_heads=4,
                delta_chunk_size=32,
                delta_conv_kernel=4,
                top_k_seq_ops=1,
                page_size=256,
                init_pages=3,
                max_pages=9,
                writable_slots=64,
                top_k_units=16,
                write_slots=4,
                write_slot_dim=24,
                write_top_k=4,
                preset_name="small",
            ),
            # Primary public verification scale:
            # 3 pages = 102.58M init -> 11 pages = 312.56M max, 50.09M nominal dispatch upper bound
            "verify_0.1b": dict(
                vocab_size=32768,
                d_model=512,
                d_routing=64,
                d_kv_latent=64,
                unit_rank=32,
                residual_ff_dim=192,
                tie_embeddings=True,
                max_seq_len=2048,
                n_steps=16,
                max_steps=24,
                checkpoint_steps_per_segment=4,
                n_attn_ops=6,
                n_delta_ops=2,
                attn_heads=8,
                delta_heads=8,
                delta_chunk_size=64,
                delta_conv_kernel=4,
                top_k_seq_ops=1,
                page_size=512,
                init_pages=3,
                max_pages=11,
                writable_slots=128,
                top_k_units=32,
                top_k_writable=2,
                write_slots=4,
                write_slot_dim=32,
                write_top_k=4,
                preset_name="verify_0.1b",
            ),
            # Edge single-user personal assistant target:
            # 14 pages = 1.53B init -> 32 pages = 3.40B max, 0.49B nominal dispatch upper bound, 128K context
            "assistant_1.5b_128k": dict(
                vocab_size=32768,
                d_model=1024,
                d_routing=96,
                d_kv_latent=128,
                unit_rank=64,
                residual_ff_dim=1024,
                tie_embeddings=True,
                max_seq_len=131072,
                rope_theta=1_000_000.0,
                attention_window=4096,
                summary_block=128,
                fast_dispatch=True,
                n_steps=16,
                max_steps=24,
                checkpoint_steps_per_segment=4,
                n_attn_ops=2,
                n_delta_ops=6,
                attn_heads=16,
                delta_heads=16,
                delta_chunk_size=64,
                delta_conv_kernel=4,
                top_k_seq_ops=1,
                page_size=512,
                init_pages=14,
                max_pages=32,
                writable_slots=256,
                top_k_units=128,
                top_k_writable=2,
                write_slots=4,
                write_slot_dim=48,
                write_top_k=4,
                preset_name="assistant_1.5b_128k",
            ),
            # Adhara3-0.5B / Adhara3.1 System-1 core (SRG v4.4 language-balanced L40S sweet-spot,
            # ~480M init -> ~792M max SSE): 4+6+4 Huginn sandwich (~82M distinct hybrid stages) +
            # 2A+2D dynamic seq routing + step conditioning + Block AttnRes + p-RoPE/V-Norm +
            # rank-128 Tensor-Core unit pool (2.1% density, 50/50 shared-vs-routed FFN) +
            # MTP speculative head + MoR + dual-track native EM memory + optional WSV bridge.
            "srg_v4_0.5b": dict(
                vocab_size=49152,
                d_model=1024,
                d_routing=96,
                d_kv_latent=128,
                unit_rank=128,
                residual_ff_dim=2048,
                tie_embeddings=True,
                max_seq_len=32768,
                rope_theta=1_000_000.0,
                rope_partial_factor=0.5,
                attn_v_norm=True,
                attention_window=4096,
                summary_block=128,
                fast_dispatch=True,
                kernel_backend="auto",
                sparse_seq_dispatch=True,
                prelude_steps=4,
                n_steps=6,
                max_steps=12,
                coda_steps=4,
                input_injection=True,
                input_injection_scale=0.1,
                step_conditioning=True,
                attn_res_enabled=True,
                attn_res_block_size=2,
                mtp_steps=1,
                mtp_loss_weight=0.3,
                mor_token_exit=True,
                checkpoint_steps_per_segment=2,
                n_attn_ops=2,
                n_delta_ops=2,
                attn_heads=16,
                delta_heads=16,
                delta_chunk_size=64,
                delta_conv_kernel=4,
                top_k_seq_ops=2,
                page_size=128,
                init_pages=6,
                max_pages=12,
                writable_slots=64,
                top_k_units=16,
                top_k_writable=2,
                write_slots=4,
                write_slot_dim=48,
                write_top_k=4,
                episodic_memory_enabled=True,
                episodic_slots=2048,
                episodic_writable_slots=1024,
                episodic_key_dim=128,
                preset_name="srg_v4_0.5b",
            ),
            # SRG v4.4 1.5B L40S flagship: 4+8+4 Huginn sandwich + 2A+2D dynamic seq routing +
            # step conditioning + Block AttnRes + p-RoPE/V-Norm + rank-128 unit pool + MTP + EM memory.
            "srg_v4_1.5b": dict(
                vocab_size=49152,
                d_model=1536,
                d_routing=128,
                d_kv_latent=192,
                unit_rank=128,
                residual_ff_dim=3072,
                tie_embeddings=True,
                max_seq_len=65536,
                rope_theta=1_000_000.0,
                rope_partial_factor=0.5,
                attn_v_norm=True,
                attention_window=4096,
                summary_block=128,
                fast_dispatch=True,
                kernel_backend="auto",
                sparse_seq_dispatch=True,
                prelude_steps=4,
                n_steps=8,
                max_steps=16,
                coda_steps=4,
                input_injection=True,
                input_injection_scale=0.1,
                step_conditioning=True,
                attn_res_enabled=True,
                attn_res_block_size=2,
                mtp_steps=1,
                mtp_loss_weight=0.3,
                mor_token_exit=True,
                checkpoint_steps_per_segment=2,
                n_attn_ops=2,
                n_delta_ops=2,
                attn_heads=16,
                delta_heads=16,
                delta_chunk_size=64,
                delta_conv_kernel=4,
                top_k_seq_ops=2,
                page_size=128,
                init_pages=14,
                max_pages=24,
                writable_slots=128,
                top_k_units=20,
                top_k_writable=2,
                write_slots=4,
                write_slot_dim=64,
                write_top_k=4,
                episodic_memory_enabled=True,
                episodic_slots=2048,
                episodic_writable_slots=1024,
                episodic_key_dim=128,
                preset_name="srg_v4_1.5b",
            ),
            # Adhara3.1-8B-A1B flagship embodied robot brain (~8.00B init -> ~15.40B max SSE,
            # ~1.00B active compute / 0.99B FLOPs-equiv per token, 50/50 shared-vs-routed FFN):
            # Tensor-Core power-of-2 dims (d=2048, head_dim=128, r=256, d_kv_latent=256 -> 6 KB/tok KV),
            # 4+8+4 Huginn sandwich + 2A+2D dynamic seq routing + 18->36 x 256 paged units +
            # 4096-slot native dual-track episodic memory + zero-copy sparse robot decode (<4 GiB INT4).
            "srg_v4_8b_a1b": dict(
                vocab_size=65536,
                d_model=2048,
                d_routing=128,
                d_kv_latent=256,
                unit_rank=256,
                residual_ff_dim=4096,
                tie_embeddings=True,
                max_seq_len=131072,
                rope_theta=1_000_000.0,
                rope_partial_factor=0.5,
                attn_v_norm=True,
                attention_window=4096,
                summary_block=128,
                fast_dispatch=True,
                kernel_backend="auto",
                packed_step_cache_max_mb=3072,
                sparse_seq_dispatch=True,
                prelude_steps=4,
                n_steps=8,
                max_steps=16,
                coda_steps=4,
                input_injection=True,
                input_injection_scale=0.1,
                step_conditioning=True,
                attn_res_enabled=True,
                attn_res_block_size=2,
                mtp_steps=1,
                mtp_loss_weight=0.3,
                mor_token_exit=True,
                checkpoint_steps_per_segment=2,
                n_attn_ops=2,
                n_delta_ops=2,
                attn_heads=16,
                delta_heads=16,
                delta_chunk_size=64,
                delta_conv_kernel=4,
                top_k_seq_ops=2,
                page_size=256,
                init_pages=18,
                max_pages=36,
                writable_slots=256,
                top_k_units=16,
                top_k_writable=2,
                write_slots=4,
                write_slot_dim=64,
                write_top_k=4,
                episodic_memory_enabled=True,
                episodic_slots=4096,
                episodic_writable_slots=2048,
                episodic_key_dim=256,
                preset_name="srg_v4_8b_a1b",
            ),
            # Pure layerless SRG v4.4 0.5B variant (0+10+0, no FixedStageOp sandwich):
            # ~502M init -> ~917M max SSE, ~195M non-emb active compute; motivated by Exp B
            # where pure layerless SRG beat sandwiched SRG & Dense/MoE on WikiText-103.
            "srg_v4_0.5b_pure": dict(
                vocab_size=49152,
                d_model=1024,
                d_routing=96,
                d_kv_latent=128,
                unit_rank=128,
                residual_ff_dim=2048,
                tie_embeddings=True,
                max_seq_len=32768,
                rope_theta=1_000_000.0,
                rope_partial_factor=0.5,
                attn_v_norm=True,
                attention_window=4096,
                summary_block=128,
                fast_dispatch=True,
                kernel_backend="auto",
                sparse_seq_dispatch=True,
                prelude_steps=0,
                n_steps=10,
                max_steps=18,
                coda_steps=0,
                input_injection=True,
                input_injection_scale=0.1,
                step_conditioning=True,
                attn_res_enabled=True,
                attn_res_block_size=2,
                mtp_steps=1,
                mtp_loss_weight=0.3,
                mor_token_exit=True,
                checkpoint_steps_per_segment=2,
                n_attn_ops=2,
                n_delta_ops=2,
                attn_heads=16,
                delta_heads=16,
                delta_chunk_size=64,
                delta_conv_kernel=4,
                top_k_seq_ops=2,
                page_size=128,
                init_pages=8,
                max_pages=16,
                writable_slots=64,
                top_k_units=12,
                top_k_writable=2,
                write_slots=4,
                write_slot_dim=48,
                write_top_k=4,
                episodic_memory_enabled=True,
                episodic_slots=2048,
                episodic_writable_slots=1024,
                episodic_key_dim=128,
                preset_name="srg_v4_0.5b_pure",
            ),
            # Pure layerless SRG v4.4 8B-A1B flagship embodied brain (0+12+0, no sandwich):
            # ~8.09B init -> ~15.90B max SSE, ~0.96B non-emb active compute.
            "srg_v4_8b_a1b_pure": dict(
                vocab_size=65536,
                d_model=2048,
                d_routing=128,
                d_kv_latent=256,
                unit_rank=256,
                residual_ff_dim=4096,
                tie_embeddings=True,
                max_seq_len=131072,
                rope_theta=1_000_000.0,
                rope_partial_factor=0.5,
                attn_v_norm=True,
                attention_window=4096,
                summary_block=128,
                fast_dispatch=True,
                kernel_backend="auto",
                packed_step_cache_max_mb=3072,
                sparse_seq_dispatch=True,
                prelude_steps=0,
                n_steps=12,
                max_steps=20,
                coda_steps=0,
                input_injection=True,
                input_injection_scale=0.1,
                step_conditioning=True,
                attn_res_enabled=True,
                attn_res_block_size=2,
                mtp_steps=1,
                mtp_loss_weight=0.3,
                mor_token_exit=True,
                checkpoint_steps_per_segment=2,
                n_attn_ops=2,
                n_delta_ops=2,
                attn_heads=16,
                delta_heads=16,
                delta_chunk_size=64,
                delta_conv_kernel=4,
                top_k_seq_ops=2,
                page_size=256,
                init_pages=19,
                max_pages=38,
                writable_slots=256,
                top_k_units=14,
                top_k_writable=2,
                write_slots=4,
                write_slot_dim=64,
                write_top_k=4,
                episodic_memory_enabled=True,
                episodic_slots=4096,
                episodic_writable_slots=2048,
                episodic_key_dim=256,
                preset_name="srg_v4_8b_a1b_pure",
            ),
            # Cluster projection (11.01B init -> 17.15B max, 2.31B nominal dispatch upper bound)
            "scale_10b": dict(
                vocab_size=65536,
                d_model=2560,
                d_routing=128,
                d_kv_latent=256,
                unit_rank=128,
                residual_ff_dim=1024,
                tie_embeddings=False,
                max_seq_len=32768,
                n_steps=24,
                max_steps=36,
                checkpoint_steps_per_segment=4,
                n_attn_ops=6,
                n_delta_ops=10,
                attn_heads=20,
                delta_heads=20,
                delta_chunk_size=64,
                delta_conv_kernel=4,
                top_k_seq_ops=2,
                page_size=1024,
                init_pages=10,
                max_pages=16,
                writable_slots=512,
                top_k_units=64,
                write_slots=4,
                write_slot_dim=64,
                write_top_k=6,
                preset_name="scale_10b",
            ),
        }
        aliases = {
            "adhara3_0.5b": "srg_v4_0.5b",
            "adhara3.1_0.5b": "srg_v4_0.5b",
            "adhara31_0.5b": "srg_v4_0.5b",
            "adhara3.1": "srg_v4_0.5b",
            "adhara3_8b_a1b": "srg_v4_8b_a1b",
            "adhara3.1_8b_a1b": "srg_v4_8b_a1b",
            "adhara31_8b_a1b": "srg_v4_8b_a1b",
            "adhara3.2_8b_a1b": "srg_v4_8b_a1b",
            "adhara3.1_0.5b_pure": "srg_v4_0.5b_pure",
            "adhara3.1_8b_a1b_pure": "srg_v4_8b_a1b_pure",
        }
        if key in aliases:
            params = dict(presets[aliases[key]])
            params["preset_name"] = key
            params.update(overrides)
            return cls(**params)
        if key not in presets:
            raise ValueError(f"unknown preset {name!r}; expected one of {sorted([*presets, *aliases])}")
        params = dict(presets[key])
        params.update(overrides)
        return cls(**params)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SRGConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SRGConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
