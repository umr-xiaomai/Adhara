"""Project Adhara v4.0 — GPU-Resident Dynamic-Weight Neural Brain.

Built 100% from scratch (zero pretrained weights, zero hardcoded replies):
- Pure post-natal ByteBPETokenizer (zero <UNK>, zero pretrained vocab)
- Titans-style NeuralLongTermMemory living directly in GPU VRAM as live dynamic weights
- Continuous 4D Homeostasis affect conditioning across every layer and memory gate
- Surprise-prioritized sleep consolidation replay into slow backbone weights
"""

from .config import (
    AI_ID,
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    MEM_ID,
    PAD_ID,
    PRESETS,
    SEP_ID,
    SPECIAL_TOKENS,
    SYS_ID,
    USER_ID,
    NeuralBrainConfig,
)
from .tokenizer import ByteBPETokenizer

__all__ = [
    "AI_ID",
    "BOS_ID",
    "BYTE_OFFSET",
    "ByteBPETokenizer",
    "EOS_ID",
    "MEM_ID",
    "NeuralBrainConfig",
    "PAD_ID",
    "PRESETS",
    "SEP_ID",
    "SPECIAL_TOKENS",
    "SYS_ID",
    "USER_ID",
]
