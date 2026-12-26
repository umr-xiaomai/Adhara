"""Adhara-EM: pragmatic continual-learning graft adapters for frozen open-source MoE/CausalLM models."""

from .backbones import BackboneAdapter, Qwen4MoeBackboneAdapter, find_decoder_layers, list_backbones, register_backbone, resolve_backbone
from .bifurcation import ResidualBifurcationAdapter, calibrate_joint_threshold, compute_conflict_score
from .config import EMConfig
from .graft import AdharaEMGraft, load_hf_base
from .memory import EMOnlineWriteHead, SharedPagedMemoryBank

__all__ = [
    "AdharaEMGraft",
    "BackboneAdapter",
    "EMConfig",
    "EMOnlineWriteHead",
    "Qwen4MoeBackboneAdapter",
    "ResidualBifurcationAdapter",
    "SharedPagedMemoryBank",
    "calibrate_joint_threshold",
    "compute_conflict_score",
    "find_decoder_layers",
    "list_backbones",
    "load_hf_base",
    "register_backbone",
    "resolve_backbone",
]
