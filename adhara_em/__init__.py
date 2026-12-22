"""Adhara-EM: pragmatic continual-learning graft adapters for frozen open-source MoE models."""

from .bifurcation import ResidualBifurcationAdapter, calibrate_joint_threshold, compute_conflict_score
from .config import EMConfig
from .graft import AdharaEMGraft, find_decoder_layers, load_hf_base
from .memory import EMOnlineWriteHead, SharedPagedMemoryBank

__all__ = [
    "AdharaEMGraft",
    "EMConfig",
    "EMOnlineWriteHead",
    "ResidualBifurcationAdapter",
    "SharedPagedMemoryBank",
    "calibrate_joint_threshold",
    "compute_conflict_score",
    "find_decoder_layers",
    "load_hf_base",
]
