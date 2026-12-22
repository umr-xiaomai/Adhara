"""Adhara-SRG (Self-Routing Graph) Foundation Model Package."""

from .audit import anatomy_report, cold_subprocess_eval, measured_active_params, topology_report, transition_ablation_report
from .baselines import BaselineDenseTransformer, BaselineLayeredMoE
from .config import (
    AI_ID,
    BASE_VOCAB_SIZE,
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    ID_TO_SPECIAL,
    MEM_ID,
    PAD_ID,
    SEP_ID,
    SPECIAL_TOKENS,
    SYS_ID,
    USER_ID,
    SRGConfig,
)
from .updater import OfflineUpdater, UpdateReport
from .skill_location import SkillData, SkillOptions, SkillPlan
from .skill_training import SkillReport
from .model import AdharaSRG, OnlineSlotWriteHead
from .sequence_ops import DeltaRecurrentOp, LatentAttnOp, SequenceOpPool
from .tokenizer import ByteBPETokenizer
from .streaming import TokenShards
from .trainer import (
    EpisodicMetaSample,
    ExpansionTrainConfig,
    ExpansionTrainReport,
    SFTTrainConfig,
    SFTTrainReport,
    mask_assistant_targets,
    sync_optimizer_after_expansion,
    train_episodic_correction_meta,
    train_sft,
    train_with_expansion,
)
from .unit_pool import PagedUnitPool, UnitPage

__all__ = [
    "AI_ID",
    "BASE_VOCAB_SIZE",
    "BOS_ID",
    "BYTE_OFFSET",
    "EOS_ID",
    "ID_TO_SPECIAL",
    "MEM_ID",
    "PAD_ID",
    "SEP_ID",
    "SPECIAL_TOKENS",
    "SYS_ID",
    "USER_ID",
    "AdharaSRG",
    "BaselineDenseTransformer",
    "BaselineLayeredMoE",
    "ByteBPETokenizer",
    "DeltaRecurrentOp",
    "EpisodicMetaSample",
    "ExpansionTrainConfig",
    "ExpansionTrainReport",
    "LatentAttnOp",
    "OfflineUpdater",
    "SFTTrainConfig",
    "SFTTrainReport",
    "SkillData",
    "SkillOptions",
    "SkillPlan",
    "SkillReport",
    "OnlineSlotWriteHead",
    "PagedUnitPool",
    "SRGConfig",
    "SequenceOpPool",
    "UnitPage",
    "TokenShards",
    "UpdateReport",
    "anatomy_report",
    "cold_subprocess_eval",
    "mask_assistant_targets",
    "measured_active_params",
    "topology_report",
    "train_episodic_correction_meta",
    "train_sft",
    "train_with_expansion",
    "transition_ablation_report",
]
