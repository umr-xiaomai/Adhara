"""Adhara3.1 unified two-layer world-brain runtime: StarLife-WSV + JEPA + Adhara-SRG.

Enforces the four empirical architectural boundaries:
1. No cross-backbone hidden-state concatenation: System 0 (pluggable frozen visual front-end
   such as V-JEPA 2 + 5 deterministic WSV discriminative heads + 20 Hz Horizon safety guard)
   communicates with System 1 (Adhara-SRG) strictly through the explicit typed contract
   ``Adhara-WSV-SRG-v2.5`` (``WorldStatePacket`` + normalized shallow visual prototypes for
   1-shot OOD registration).
2. Zero autoregressive decoding inside System 0: identical visual inputs produce bit-exact
   deterministic state predictions (0.0 output variance) and white-box 1 mm safety abstention.
3. Asynchronous multi-rate decoupling: System 0b keyframes (2-5 Hz), System 0a Horizon safety
   guard (20 Hz), and System 1 Adhara-SRG full-duplex control (12.5 Hz / 80 ms) run cleanly
   without lockstep stalls.
4. Pure-PyTorch core: optional V-JEPA 2 / PIL integrations are lazy-imported only when
   ``VJEPA2VisualFrontend`` is explicitly instantiated.
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BOS_ID
from .duplex import DuplexAction, DuplexSession, DuplexTickResult, SentenceChunkedTextSink
from .model import AdharaSRG
from .tokenizer import ByteBPETokenizer

WSV_CONTRACT_VERSION = "Adhara-WSV-SRG-v2.5"
WSV_HEAD_NAMES: tuple[str, ...] = ("change", "type", "relation", "rel_pos", "attrs")

DEFAULT_CHANGE_LABELS: tuple[str, ...] = ("none", "appeared", "displaced", "disappeared")
DEFAULT_RELATION_LABELS: tuple[str, ...] = (
    "above",
    "belongs_to",
    "below",
    "contains",
    "facing",
    "held_by",
    "in",
    "near",
    "next_to",
    "on",
    "part_of",
    "none",
)
DEFAULT_REL_POS_LABELS: tuple[str, ...] = (
    "back",
    "back_left",
    "back_right",
    "front",
    "front_left",
    "front_right",
    "inside",
    "left",
    "right",
    "top",
)
DEFAULT_TYPE_LABELS: tuple[str, ...] = (
    "book",
    "bottle",
    "bottle_cap",
    "chair",
    "cup",
    "desk_lamp",
    "eraser",
    "keyboard",
    "lamp_head",
    "laptop",
    "monitor",
    "monitor_stand",
    "mouse",
    "mug",
    "notebook",
    "pen",
    "pen_cap",
    "phone",
    "phone_stand",
    "plant",
    "table",
    "tape",
    "tray",
    "wall_shelf",
)

# ImageNet normalization constants used by V-JEPA 2 encoders.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


# ============================================================================
# 1. Explicit System 0 <-> System 1 State Contract (Adhara-WSV-SRG-v2.5)
# ============================================================================


@dataclass
class EntityState:
    """Explicit physical state for a single tracked entity at one world step."""

    track_id: str
    type_label: str
    change: str = "none"
    bbox_before: tuple[float, float, float, float] | None = None
    bbox_after: tuple[float, float, float, float] | None = None
    present_before: bool = True
    present_after: bool = True
    occluded: bool = False
    host_id: str | None = None
    unknown_ood: bool = False
    confidence: float = 1.0
    note: str = ""

    def to_summary_text(self) -> str:
        parts = [f"entity={self.track_id}", f"type={self.type_label}", f"change={self.change}"]
        if self.host_id:
            parts.append(f"host={self.host_id}")
        if self.occluded or not self.present_after:
            parts.append("occluded=true")
        if self.unknown_ood:
            parts.append("unknown_ood=true")
        if self.bbox_after is not None:
            bx = ",".join(f"{float(v):.1f}" for v in self.bbox_after)
            parts.append(f"bbox=[{bx}]")
        if self.note:
            parts.append(f"note={self.note}")
        return " | ".join(parts)


@dataclass
class RelationState:
    """Explicit pairwise spatial/physical relation between two tracked entities."""

    from_id: str
    to_id: str
    relation: str
    rel_pos: str = "top"
    contact: bool = False
    support: bool = False
    confidence: float = 1.0


@dataclass
class WorldStatePacket:
    """Explicit typed state packet S_t = (O_t, r_t, P, G) under Adhara-WSV-SRG-v2.5."""

    frame_ts_ms: int
    visual_frontend: str
    entities: list[EntityState] = field(default_factory=list)
    relations: list[RelationState] = field(default_factory=list)
    horizon_margin_mm: float = 10.0
    collapse_risk: float = 0.0
    abstention_triggered: bool = False
    abstention_reason: str | None = None

    def to_state_vector(self, state_dim: int = 32) -> torch.Tensor:
        """Encode explicit physical state S_t into a deterministic fixed-size float32 vector."""
        if state_dim < 16:
            raise ValueError(f"state_dim must be >= 16, got {state_dim}")
        vec = torch.zeros(state_dim, dtype=torch.float32)
        n_ent = max(1, len(self.entities))
        n_rel = max(1, len(self.relations))

        # Core safety & global geometry scalars
        vec[0] = max(0.0, min(1.0, float(self.horizon_margin_mm) / 25.0))
        vec[1] = 1.0 if self.abstention_triggered else 0.0
        vec[2] = max(0.0, min(1.0, float(self.collapse_risk)))
        vec[3] = min(1.0, len(self.entities) / 32.0)
        vec[4] = sum(1.0 for e in self.entities if e.occluded or not e.present_after) / n_ent
        vec[5] = sum(1.0 for e in self.entities if e.unknown_ood) / n_ent
        vec[6] = sum(float(e.confidence) for e in self.entities) / n_ent
        vec[7] = sum(1.0 for r in self.relations if r.contact) / n_rel
        vec[8] = sum(1.0 for r in self.relations if r.support) / n_rel

        # Change histogram (slots 9..12)
        change_idx = {lbl: idx for idx, lbl in enumerate(DEFAULT_CHANGE_LABELS)}
        for ent in self.entities:
            c_i = change_idx.get(ent.change)
            if c_i is not None and 9 + c_i < state_dim:
                vec[9 + c_i] += 1.0 / n_ent

        # Relation histogram (slots 13..24)
        rel_idx = {lbl: idx for idx, lbl in enumerate(DEFAULT_RELATION_LABELS)}
        for rel in self.relations:
            r_i = rel_idx.get(rel.relation)
            if r_i is not None and 13 + r_i < state_dim:
                vec[13 + r_i] += 1.0 / n_rel

        # Safety urgency indicator (slot 25): sharply rises as margin approaches <= 1.0 mm
        if state_dim > 25:
            vec[25] = 1.0 if float(self.horizon_margin_mm) <= 1.0 else max(0.0, 1.0 - float(self.horizon_margin_mm) / 5.0)
        return vec

    def to_contract_dict(self) -> dict[str, Any]:
        return {
            "contract": WSV_CONTRACT_VERSION,
            "frame_ts_ms": int(self.frame_ts_ms),
            "visual_frontend": self.visual_frontend,
            "system0_horizon_20hz": {
                "abstention_triggered": bool(self.abstention_triggered),
                "abstention_reason": self.abstention_reason,
                "margin_mm": round(float(self.horizon_margin_mm), 4),
                "collapse_risk": round(float(self.collapse_risk), 4),
            },
            "events": [
                {
                    "track_id": e.track_id,
                    "type": e.type_label,
                    "event": e.change,
                    "host_id": e.host_id,
                    "occluded": bool(e.occluded),
                    "unknown_ood": bool(e.unknown_ood),
                    "confidence": round(float(e.confidence), 4),
                }
                for e in self.entities
            ],
            "relations": [
                {
                    "from_id": r.from_id,
                    "to_id": r.to_id,
                    "relation": r.relation,
                    "rel_pos": r.rel_pos,
                    "contact": bool(r.contact),
                    "support": bool(r.support),
                }
                for r in self.relations
            ],
        }


# ============================================================================
# 2. Geometric Feature Helpers (Compatible with StarLife-WSV Five Heads)
# ============================================================================


def compute_slot_geometry(
    bbox_before: Sequence[float] | None,
    bbox_after: Sequence[float] | None,
    width: float,
    height: float,
) -> list[float]:
    """Build the 13-dim explicit 2D bounding-box geometry vector for one entity slot."""
    w = max(1.0, float(width))
    h = max(1.0, float(height))

    def _norm(box: Sequence[float] | None) -> tuple[float, float, float, float, float]:
        if box is None:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        x1, y1, x2, y2 = (float(box[0]) / w, float(box[1]) / h, float(box[2]) / w, float(box[3]) / h)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        return cx, cy, bw, bh, bw * bh

    pb = 1.0 if bbox_before is not None else 0.0
    pa = 1.0 if bbox_after is not None else 0.0
    bx, by, bw, bh, ba = _norm(bbox_before)
    ax, ay, aw, ah, aa = _norm(bbox_after)
    dx = ax - bx if (pb and pa) else 0.0
    dy = ay - by if (pb and pa) else 0.0
    disp = math.hypot(dx, dy)
    dw = aw - bw if (pb and pa) else 0.0
    dh = ah - bh if (pb and pa) else 0.0
    area_ratio = (aa / max(ba, 1e-6)) if (pb and pa) else (1.0 if pa else 0.0)
    return [pb, pa, dx, dy, disp, dw, dh, ax, ay, min(4.0, area_ratio), aw, ah, aa]


def compute_pair_geometry(
    box_a: Sequence[float],
    box_b: Sequence[float],
    width: float,
    height: float,
) -> tuple[float, list[float]]:
    """Build normalized center distance and 9-dim pairwise bounding-box geometry."""
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    ax1, ay1, ax2, ay2 = float(box_a[0]) / w, float(box_a[1]) / h, float(box_a[2]) / w, float(box_a[3]) / h
    bx1, by1, bx2, by2 = float(box_b[0]) / w, float(box_b[1]) / h, float(box_b[2]) / w, float(box_b[3]) / h
    acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
    bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    aw, ah = max(1e-6, ax2 - ax1), max(1e-6, ay2 - ay1)
    bw, bh = max(1e-6, bx2 - bx1), max(1e-6, by2 - by1)

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    iou = inter / max(union, 1e-6)

    dx = acx - bcx
    dy = acy - bcy
    dist = math.hypot(dx, dy)
    geom = [
        dx,
        dy,
        math.log(aw / bw),
        math.log(ah / bh),
        iou,
        inter / max(aw * ah, 1e-6),
        inter / max(bw * bh, 1e-6),
        (ay2 - by1),
        (by2 - ay1),
    ]
    return dist, geom


# ============================================================================
# 3. Pluggable Frozen Visual Front-Ends (DeterministicPatch + V-JEPA 2)
# ============================================================================


@runtime_checkable
class VisualFrontend(Protocol):
    """Frozen visual front-end protocol for System 0b (backbone-agnostic judo)."""

    @property
    def name(self) -> str: ...

    @property
    def feat_dim(self) -> int: ...

    def encode_pair_rois(
        self,
        before_image: torch.Tensor | str | Path,
        after_image: torch.Tensor | str | Path,
        boxes_before: Sequence[Sequence[float] | None],
        boxes_after: Sequence[Sequence[float] | None],
        image_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def encode_crop(self, image: torch.Tensor | str | Path, bbox: Sequence[float] | None = None) -> torch.Tensor: ...


def _ensure_rgb_tensor(image: torch.Tensor | str | Path) -> tuple[torch.Tensor, tuple[int, int]]:
    """Return float32 RGB tensor ``(3, H, W)`` in ``[0, 1]`` plus original ``(W, H)``."""
    if isinstance(image, torch.Tensor):
        t = image.detach().float()
        if t.ndim == 4:
            t = t[0]
        if t.ndim != 3:
            raise ValueError(f"expected (3, H, W) RGB tensor, got shape {tuple(t.shape)}")
        if t.shape[0] != 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1)
        if t.max().item() > 1.5:
            t = t / 255.0
        h, w = int(t.shape[1]), int(t.shape[2])
        return t.clamp(0.0, 1.0), (w, h)

    from PIL import Image
    import numpy as np

    with Image.open(image) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous(), (w, h)


def _roi_pool_patch_grid(
    patch_grid: torch.Tensor,
    box: Sequence[float] | None,
    width: int,
    height: int,
) -> torch.Tensor:
    """Average-pool patch tokens inside a pixel bounding box on a ``(H_p, W_p, D)`` feature grid."""
    hp, wp, dim = patch_grid.shape
    if box is None:
        return torch.zeros(dim, device=patch_grid.device, dtype=torch.float32)
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    x1 = max(0, min(wp - 1, int(math.floor(float(box[0]) / w * wp))))
    y1 = max(0, min(hp - 1, int(math.floor(float(box[1]) / h * hp))))
    x2 = max(x1 + 1, min(wp, int(math.ceil(float(box[2]) / w * wp))))
    y2 = max(y1 + 1, min(hp, int(math.ceil(float(box[3]) / h * hp))))
    region = patch_grid[y1:y2, x1:x2, :].float()
    return F.normalize(region.mean(dim=(0, 1)), dim=-1, eps=1e-6)


class DeterministicPatchFrontend(nn.Module):
    """Pure-PyTorch frozen spatial-temporal patch encoder for CPU tests and synthetic MVP validation."""

    def __init__(self, feat_dim: int = 64, grid_size: int = 16, seed: int = 20261231) -> None:
        super().__init__()
        self._feat_dim = int(feat_dim)
        self.grid_size = int(grid_size)
        g = torch.Generator().manual_seed(int(seed))
        self.conv1 = nn.Conv2d(3, self._feat_dim, kernel_size=4, stride=4, bias=True)
        self.conv2 = nn.Conv2d(self._feat_dim, self._feat_dim, kernel_size=3, padding=1, bias=True)
        with torch.no_grad():
            self.conv1.weight.copy_(torch.randn(self.conv1.weight.shape, generator=g) * 0.15)
            self.conv1.bias.zero_()
            self.conv2.weight.copy_(torch.randn(self.conv2.weight.shape, generator=g) * 0.12)
            self.conv2.bias.zero_()
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @property
    def name(self) -> str:
        return "deterministic-patch-mvp"

    @property
    def feat_dim(self) -> int:
        return self._feat_dim

    @property
    def proto_dim(self) -> int:
        return self._feat_dim

    def extract_prototype_feature(self, feat: torch.Tensor) -> torch.Tensor:
        return feat.detach().float()

    @torch.no_grad()
    def _grid(self, rgb: torch.Tensor) -> torch.Tensor:
        dev = self.conv1.weight.device
        x = F.interpolate(rgb.unsqueeze(0).to(dev), size=(self.grid_size * 4, self.grid_size * 4), mode="bilinear", align_corners=False)
        x = (x - 0.5) * 2.0
        h = F.gelu(self.conv1(x))
        h = F.gelu(self.conv2(h)) + h
        h = h[0].permute(1, 2, 0).contiguous()
        return h - h.mean(dim=-1, keepdim=True)

    @torch.no_grad()
    def encode_pair_rois(
        self,
        before_image: torch.Tensor | str | Path,
        after_image: torch.Tensor | str | Path,
        boxes_before: Sequence[Sequence[float] | None],
        boxes_after: Sequence[Sequence[float] | None],
        image_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_rgb, b_sz = _ensure_rgb_tensor(before_image)
        a_rgb, a_sz = _ensure_rgb_tensor(after_image)
        w, h = image_size if image_size[0] > 0 and image_size[1] > 0 else b_sz
        gb = self._grid(b_rgb)
        ga = self._grid(a_rgb)
        fb = torch.stack([_roi_pool_patch_grid(gb, bx, w, h) for bx in boxes_before], dim=0)
        fa = torch.stack([_roi_pool_patch_grid(ga, bx, a_sz[0] if image_size[0] <= 0 else w, a_sz[1] if image_size[1] <= 0 else h) for bx in boxes_after], dim=0)
        return fb, fa

    @torch.no_grad()
    def encode_crop(self, image: torch.Tensor | str | Path, bbox: Sequence[float] | None = None) -> torch.Tensor:
        rgb, (w, h) = _ensure_rgb_tensor(image)
        if bbox is not None:
            x1 = max(0, min(w - 1, int(math.floor(float(bbox[0])))))
            y1 = max(0, min(h - 1, int(math.floor(float(bbox[1])))))
            x2 = max(x1 + 1, min(w, int(math.ceil(float(bbox[2])))))
            y2 = max(y1 + 1, min(h, int(math.ceil(float(bbox[3])))))
            rgb = rgb[:, y1:y2, x1:x2]
        grid = self._grid(rgb)
        return F.normalize(grid.float().mean(dim=(0, 1)), dim=-1, eps=1e-6)


class VJEPA2VisualFrontend:
    """Frozen Meta V-JEPA 2 visual front-end (e.g. ``facebook/vjepa2-vitl-fpc64-256``).

    Lazy-imports ``transformers`` only on initialization so core ``adhara_core`` stays pure PyTorch.
    Feeds dual-frame clips ``[before, before, after, after]`` (2 temporal tubelets) in a single
    forward pass and maps entity bounding boxes directly onto the exact ``(H_p, W_p)`` spatial grid
    without center-crop clipping.
    """

    def __init__(
        self,
        model_id: str = "facebook/vjepa2-vitl-fpc64-256",
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        mode: str = "roi_pool",
        crop_padding: float = 0.08,
        crop_batch_size: int = 16,
    ) -> None:
        if mode not in ("roi_pool", "crop", "hybrid"):
            raise ValueError(f"unsupported V-JEPA 2 extraction mode: {mode!r}")
        self.model_id = str(model_id)
        self.device = torch.device(device)
        self.dtype = dtype
        self.mode = mode
        self.crop_padding = float(crop_padding)
        self.crop_batch_size = max(1, int(crop_batch_size))

        from transformers import AutoModel

        try:
            self.model = AutoModel.from_pretrained(
                self.model_id,
                dtype=self.dtype,
                attn_implementation="sdpa",
            ).to(self.device)
        except TypeError:
            self.model = AutoModel.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype,
                attn_implementation="sdpa",
            ).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        cfg = self.model.config
        self._hidden_size = int(getattr(cfg, "hidden_size", 1024))
        self._feat_dim = self._hidden_size * 2 if self.mode == "hybrid" else self._hidden_size
        self.crop_size = int(getattr(cfg, "crop_size", 256))
        self.patch_size = int(getattr(cfg, "patch_size", 16))
        self.tubelet_size = int(getattr(cfg, "tubelet_size", 2))
        self.grid_hw = self.crop_size // self.patch_size

        self._mean = torch.tensor(_IMAGENET_MEAN, device=self.device, dtype=torch.float32).view(1, 1, 3, 1, 1)
        self._std = torch.tensor(_IMAGENET_STD, device=self.device, dtype=torch.float32).view(1, 1, 3, 1, 1)

    @property
    def name(self) -> str:
        return f"vjepa2:{self.model_id.rsplit('/', 1)[-1]}:{self.mode}"

    @property
    def feat_dim(self) -> int:
        return self._feat_dim

    @property
    def proto_dim(self) -> int:
        return self._hidden_size

    def extract_prototype_feature(self, feat: torch.Tensor) -> torch.Tensor:
        """Project hybrid ``2D`` ``[roi, crop]`` features into the canonical ``D``-dim crop prototype space."""
        t = feat.detach().float()
        if self.mode == "hybrid" and t.shape[-1] == 2 * self._hidden_size:
            return F.normalize(t[..., self._hidden_size :], dim=-1, eps=1e-8)
        return t

    def _prep_frames(self, frames_rgb: Sequence[torch.Tensor]) -> torch.Tensor:
        resized = [
            F.interpolate(
                f.unsqueeze(0).to(device=self.device, dtype=torch.float32),
                size=(self.crop_size, self.crop_size),
                mode="bilinear",
                align_corners=False,
            )[0]
            for f in frames_rgb
        ]
        clip = torch.stack(resized, dim=0).unsqueeze(0)  # (1, T, 3, H, W)
        clip = (clip - self._mean) / self._std
        return clip.to(dtype=self.dtype)

    @torch.no_grad()
    def _encode_clip_tokens(self, pixel_values_videos: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "get_vision_features"):
            tokens = self.model.get_vision_features(pixel_values_videos=pixel_values_videos)
        else:
            out = self.model(pixel_values_videos=pixel_values_videos, skip_predictor=True)
            tokens = out.last_hidden_state
        return tokens

    def _crop_rgb(self, rgb: torch.Tensor, width: int, height: int, bbox: Sequence[float] | None) -> torch.Tensor:
        if bbox is None:
            return rgb
        bw = max(1.0, float(bbox[2]) - float(bbox[0]))
        bh = max(1.0, float(bbox[3]) - float(bbox[1]))
        pad_x = bw * self.crop_padding
        pad_y = bh * self.crop_padding
        x1 = max(0, min(width - 1, int(math.floor(float(bbox[0]) - pad_x))))
        y1 = max(0, min(height - 1, int(math.floor(float(bbox[1]) - pad_y))))
        x2 = max(x1 + 1, min(width, int(math.ceil(float(bbox[2]) + pad_x))))
        y2 = max(y1 + 1, min(height, int(math.ceil(float(bbox[3]) + pad_y))))
        return rgb[:, y1:y2, x1:x2]

    @torch.no_grad()
    def encode_crops_batched(
        self,
        image: torch.Tensor | str | Path,
        boxes: Sequence[Sequence[float] | None],
        *,
        batch_size: int | None = None,
    ) -> torch.Tensor:
        """Encode all non-None entity crops from one image in batched GPU forward pass(es)."""
        rgb, (w, h) = _ensure_rgb_tensor(image)
        out = torch.zeros((len(boxes), self._hidden_size), device=self.device, dtype=torch.float32)
        valid_indices = [i for i, bx in enumerate(boxes) if bx is not None]
        if not valid_indices:
            return out
        chunk = max(1, int(batch_size if batch_size is not None else self.crop_batch_size))
        for start in range(0, len(valid_indices), chunk):
            sub_idx = valid_indices[start : start + chunk]
            clips = []
            for idx in sub_idx:
                crop = self._crop_rgb(rgb, w, h, boxes[idx])
                resized = F.interpolate(
                    crop.unsqueeze(0).to(device=self.device, dtype=torch.float32),
                    size=(self.crop_size, self.crop_size),
                    mode="bilinear",
                    align_corners=False,
                )[0]
                clips.append(torch.stack([resized] * self.tubelet_size, dim=0))
            pv = ((torch.stack(clips, dim=0) - self._mean) / self._std).to(dtype=self.dtype)
            tokens = self._encode_clip_tokens(pv)
            feats = F.normalize(tokens.float().mean(dim=1), dim=-1, eps=1e-6)
            for pos, idx in enumerate(sub_idx):
                out[idx] = feats[pos]
        return out

    @torch.no_grad()
    def encode_pair_rois(
        self,
        before_image: torch.Tensor | str | Path,
        after_image: torch.Tensor | str | Path,
        boxes_before: Sequence[Sequence[float] | None],
        boxes_after: Sequence[Sequence[float] | None],
        image_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_rgb, b_sz = _ensure_rgb_tensor(before_image)
        a_rgb, a_sz = _ensure_rgb_tensor(after_image)
        w, h = image_size if image_size[0] > 0 and image_size[1] > 0 else b_sz

        if self.mode == "crop":
            fb = self.encode_crops_batched(b_rgb, boxes_before)
            fa = self.encode_crops_batched(a_rgb, boxes_after)
            return fb, fa

        # Dual-frame clip: tubelet 0 = before (repeated tubelet_size times), tubelet 1 = after
        frames = [*([b_rgb] * self.tubelet_size), *([a_rgb] * self.tubelet_size)]
        pv = self._prep_frames(frames)
        tokens = self._encode_clip_tokens(pv)  # (1, 2 * grid_hw * grid_hw, D)
        n_spatial = self.grid_hw * self.grid_hw
        if tokens.shape[1] < 2 * n_spatial:
            raise RuntimeError(f"unexpected V-JEPA 2 token count {tokens.shape[1]} < {2 * n_spatial}")
        grid_b = tokens[0, :n_spatial].view(self.grid_hw, self.grid_hw, self._hidden_size)
        grid_a = tokens[0, n_spatial : 2 * n_spatial].view(self.grid_hw, self.grid_hw, self._hidden_size)
        fb_roi = torch.stack([_roi_pool_patch_grid(grid_b, bx, w, h) for bx in boxes_before], dim=0)
        fa_roi = torch.stack(
            [_roi_pool_patch_grid(grid_a, bx, a_sz[0] if image_size[0] <= 0 else w, a_sz[1] if image_size[1] <= 0 else h) for bx in boxes_after],
            dim=0,
        )
        if self.mode == "hybrid":
            fb_crop = self.encode_crops_batched(b_rgb, boxes_before)
            fa_crop = self.encode_crops_batched(a_rgb, boxes_after)
            return torch.cat([fb_roi, fb_crop], dim=-1), torch.cat([fa_roi, fa_crop], dim=-1)
        return fb_roi, fa_roi

    @torch.no_grad()
    def encode_crop(self, image: torch.Tensor | str | Path, bbox: Sequence[float] | None = None) -> torch.Tensor:
        rgb, (w, h) = _ensure_rgb_tensor(image)
        crop = self._crop_rgb(rgb, w, h, bbox)
        pv = self._prep_frames([crop] * self.tubelet_size)
        tokens = self._encode_clip_tokens(pv)
        return F.normalize(tokens[0].float().mean(dim=0), dim=-1, eps=1e-6)


# ============================================================================
# 4. System 0 Discriminative Heads (WSV Five-Head) & 20 Hz Horizon Safety Guard
# ============================================================================


class _DiscriminativeMLPHead(nn.Module):
    def __init__(self, d_in: int, n_out: int, hidden: int = 512, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, max(16, hidden // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, hidden // 2), n_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class WSVFiveHeadModule(nn.Module):
    """Non-autoregressive, zero-variance StarLife-WSV five-head discriminative module.

    Drop-in compatible with any frozen visual feature dimension ``feat_dim`` (e.g. 1024 for
    V-JEPA 2 ViT-L, 1408 for ViT-g, 3840 for Gemma-4-12B, or 64 for lightweight CPU tests).
    """

    def __init__(
        self,
        feat_dim: int,
        *,
        type_labels: Sequence[str] = DEFAULT_TYPE_LABELS,
        change_labels: Sequence[str] = DEFAULT_CHANGE_LABELS,
        relation_labels: Sequence[str] = DEFAULT_RELATION_LABELS,
        rel_pos_labels: Sequence[str] = DEFAULT_REL_POS_LABELS,
        hidden: int = 512,
        dropout: float = 0.2,
        ood_conf_threshold: float = 0.55,
    ) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.hidden = int(hidden)
        self.dropout = float(dropout)
        self.ood_conf_threshold = float(ood_conf_threshold)
        self.label_maps: dict[str, list[str]] = {
            "change": list(change_labels),
            "type": list(type_labels),
            "relation": list(relation_labels),
            "rel_pos": list(rel_pos_labels),
        }
        d = self.feat_dim
        n_rel = len(self.label_maps["relation"])
        self.heads = nn.ModuleDict(
            {
                "h_change": _DiscriminativeMLPHead(3 * d + 14, len(self.label_maps["change"]), hidden, dropout),
                "h_type": _DiscriminativeMLPHead(2 * d, len(self.label_maps["type"]), hidden, dropout),
                "h_relation": _DiscriminativeMLPHead(3 * d + 10, n_rel, hidden, dropout),
                "h_rel_pos": _DiscriminativeMLPHead(3 * d + 10 + n_rel, len(self.label_maps["rel_pos"]), hidden, dropout),
                "h_attrs": _DiscriminativeMLPHead(3 * d + 10, 2, hidden, dropout),
            }
        )
        self.register_buffer("geom_mean", torch.zeros(13, dtype=torch.float32))
        self.register_buffer("geom_std", torch.ones(13, dtype=torch.float32))

    def _build_features(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        dev = next(self.parameters()).device
        sb = batch["slot_before"].to(device=dev, dtype=torch.float32)
        sa = batch["slot_after"].to(device=dev, dtype=torch.float32)
        diff = (sa - sb).abs()
        slot_mask = batch["slot_mask"].to(device=dev, dtype=torch.float32).unsqueeze(-1)
        geom = (batch["slot_geom"].to(device=dev, dtype=torch.float32) - self.geom_mean) / self.geom_std.clamp_min(1e-6)
        change_x = torch.cat((sb, sa, diff, slot_mask, geom), dim=-1)
        type_x = torch.cat((sa, diff), dim=-1)

        frm = batch["frm"].to(device=dev, dtype=torch.long)
        to = batch["to"].to(device=dev, dtype=torch.long)
        if frm.numel() > 0:
            a = sa.index_select(0, frm)
            b = sa.index_select(0, to)
            pair_dist = batch["pair_dist"].to(device=dev, dtype=torch.float32).unsqueeze(-1)
            pair_geom = batch["pair_bbox_geom"].to(device=dev, dtype=torch.float32)
            rel_x = torch.cat((a, b, (a - b).abs(), pair_dist, pair_geom), dim=-1)
        else:
            rel_x = torch.zeros((0, 3 * self.feat_dim + 10), device=dev, dtype=torch.float32)
        return {"change": change_x, "type": type_x, "relation": rel_x, "attrs": rel_x}

    def forward(self, batch: dict[str, torch.Tensor], *, teacher_relation: bool = False) -> dict[str, torch.Tensor]:
        feats = self._build_features(batch)
        out: dict[str, torch.Tensor] = {
            "change": self.heads["h_change"](feats["change"]),
            "type": self.heads["h_type"](feats["type"]),
        }
        n_rel = len(self.label_maps["relation"])
        if feats["relation"].shape[0] > 0:
            out["relation"] = self.heads["h_relation"](feats["relation"])
            out["attrs"] = self.heads["h_attrs"](feats["attrs"])
            if teacher_relation and "y_relation" in batch:
                rel_ids = batch["y_relation"].to(device=out["relation"].device, dtype=torch.long).clamp_min(0)
            else:
                rel_ids = out["relation"].argmax(dim=-1)
            rel_oh = F.one_hot(rel_ids, num_classes=n_rel).float()
            out["rel_pos"] = self.heads["h_rel_pos"](torch.cat((feats["relation"], rel_oh), dim=-1))
        else:
            dev = out["change"].device
            out["relation"] = torch.zeros((0, n_rel), device=dev, dtype=torch.float32)
            out["rel_pos"] = torch.zeros((0, len(self.label_maps["rel_pos"])), device=dev, dtype=torch.float32)
            out["attrs"] = torch.zeros((0, 2), device=dev, dtype=torch.float32)
        return out

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        out = self(batch, teacher_relation=True)
        losses: dict[str, torch.Tensor] = {}
        dev = out["change"].device
        for name in ("change", "type", "relation", "rel_pos"):
            if out[name].shape[0] == 0 or ("y_" + name) not in batch:
                continue
            target = batch["y_" + name].to(device=dev, dtype=torch.long)
            valid = target >= 0
            if name == "rel_pos" and "y_relation" in batch:
                valid = valid & (batch["y_relation"].to(device=dev, dtype=torch.long) >= 0)
            if valid.any():
                losses[name] = F.cross_entropy(out[name][valid], target[valid])
        if out["attrs"].shape[0] > 0 and "y_attrs" in batch:
            target = batch["y_attrs"].to(device=dev, dtype=torch.float32)
            losses["attrs"] = F.binary_cross_entropy_with_logits(out["attrs"], target)
        if not losses:
            raise ValueError("no supervised targets found in WSV batch")
        total = sum(losses.values())
        return total, losses

    @torch.no_grad()
    def predict_deterministic(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        """Run deterministic zero-variance inference with per-slot confidence & OOD flags."""
        was_training = self.training
        self.eval()
        out = self(batch, teacher_relation=False)
        change_probs = F.softmax(out["change"], dim=-1)
        type_probs = F.softmax(out["type"], dim=-1)
        change_conf, change_ids = change_probs.max(dim=-1)
        type_conf, type_ids = type_probs.max(dim=-1)

        rel_ids = out["relation"].argmax(dim=-1) if out["relation"].shape[0] > 0 else torch.empty(0, dtype=torch.long)
        rel_conf = (
            F.softmax(out["relation"], dim=-1).max(dim=-1).values
            if out["relation"].shape[0] > 0
            else torch.empty(0, dtype=torch.float32)
        )
        pos_ids = out["rel_pos"].argmax(dim=-1) if out["rel_pos"].shape[0] > 0 else torch.empty(0, dtype=torch.long)
        attrs_prob = out["attrs"].sigmoid() if out["attrs"].shape[0] > 0 else torch.empty((0, 2), dtype=torch.float32)

        if was_training:
            self.train()
        return {
            "change_ids": change_ids.cpu().tolist(),
            "change_labels": [self.label_maps["change"][i] for i in change_ids.cpu().tolist()],
            "change_conf": [float(v) for v in change_conf.cpu().tolist()],
            "type_ids": type_ids.cpu().tolist(),
            "type_labels": [self.label_maps["type"][i] for i in type_ids.cpu().tolist()],
            "type_conf": [float(v) for v in type_conf.cpu().tolist()],
            "unknown_ood": [float(v) < self.ood_conf_threshold for v in type_conf.cpu().tolist()],
            "relation_ids": rel_ids.cpu().tolist(),
            "relation_labels": [self.label_maps["relation"][i] for i in rel_ids.cpu().tolist()],
            "relation_conf": [float(v) for v in rel_conf.cpu().tolist()],
            "rel_pos_ids": pos_ids.cpu().tolist(),
            "rel_pos_labels": [self.label_maps["rel_pos"][i] for i in pos_ids.cpu().tolist()],
            "attrs_contact": [bool(v > 0.5) for v in attrs_prob[:, 0].cpu().tolist()] if attrs_prob.numel() else [],
            "attrs_support": [bool(v > 0.5) for v in attrs_prob[:, 1].cpu().tolist()] if attrs_prob.numel() else [],
        }


class HorizonSafetyGuard(nn.Module):
    """Lightweight 20 Hz deterministic physical margin & 1 mm white-box safety abstention guard."""

    def __init__(
        self,
        *,
        safety_margin_mm: float = 1.0,
        collapse_risk_threshold: float = 0.50,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.safety_margin_mm = float(safety_margin_mm)
        self.collapse_risk_threshold = float(collapse_risk_threshold)
        # Compact residual dynamics correction over explicit geometric clearance + action delta.
        self.dynamics_mlp = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )
        # Zero-init final layer so uncalibrated MVP defaults to exact white-box physical geometry.
        nn.init.zeros_(self.dynamics_mlp[-1].weight)
        nn.init.zeros_(self.dynamics_mlp[-1].bias)

    @torch.no_grad()
    def evaluate_step(
        self,
        *,
        clearance_mm: float,
        action_delta_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
        support_count: int = 1,
        occluded_ratio: float = 0.0,
        has_blocking_ood: bool = False,
    ) -> dict[str, Any]:
        """Evaluate next-step 20 Hz clearance and deterministic 1 mm safety abstention."""
        dev = self.dynamics_mlp[0].weight.device
        step_norm = math.sqrt(
            float(action_delta_mm[0]) ** 2 + float(action_delta_mm[1]) ** 2 + float(action_delta_mm[2]) ** 2
        )
        feat = torch.tensor(
            [
                float(clearance_mm) / 25.0,
                float(action_delta_mm[0]) / 25.0,
                float(action_delta_mm[1]) / 25.0,
                float(action_delta_mm[2]) / 25.0,
                step_norm / 25.0,
                float(support_count),
                float(occluded_ratio),
                1.0 if has_blocking_ood else 0.0,
            ],
            device=dev,
            dtype=torch.float32,
        )
        residual = self.dynamics_mlp(feat)
        # Explicit geometric upper-bound conservative margin after applying action step.
        pred_margin_mm = float(clearance_mm) - step_norm + float(residual[0].item())
        base_collapse = (
            (0.65 if support_count <= 0 else 0.05)
            + 0.25 * max(0.0, min(1.0, float(occluded_ratio)))
            + (0.35 if pred_margin_mm <= self.safety_margin_mm else 0.0)
        )
        collapse_risk = float(max(0.0, min(1.0, base_collapse + 0.1 * torch.tanh(residual[1]).item())))

        reason = None
        if pred_margin_mm <= self.safety_margin_mm:
            reason = f"margin_le_{self.safety_margin_mm:.1f}mm"
        elif collapse_risk >= self.collapse_risk_threshold:
            reason = "high_collapse_risk"
        elif has_blocking_ood:
            reason = "unknown_ood_object"

        return {
            "margin_mm": round(pred_margin_mm, 4),
            "collapse_risk": round(collapse_risk, 4),
            "abstention_triggered": reason is not None,
            "abstention_reason": reason,
        }


# ============================================================================
# 5. Unified Adhara3.1 World-Brain Runtime (System 0 <-> System 1)
# ============================================================================


@dataclass
class WorldBrainTickResult:
    """Result of one synchronized Adhara3.1 perception + memory + 80 ms duplex cycle."""

    packet: WorldStatePacket
    duplex: DuplexTickResult
    committed_entities: int
    overwritten_entities: int
    safe_hold: bool
    ood_matches: dict[str, dict[str, Any]]
    system0_ms: float
    total_ms: float
    cross_entity_overwrites: int = 0


_BUS_ID_LOCK = threading.Lock()
_NEXT_BUS_ID = 1


def _alloc_bus_id() -> int:
    global _NEXT_BUS_ID
    with _BUS_ID_LOCK:
        bid = _NEXT_BUS_ID
        _NEXT_BUS_ID += 1
        return bid


class WorldStateBus:
    """Thread-safe decoupled state bus isolating async System-0 vision from System-1 full-duplex chat.

    Designed for both multi-threaded and multi-process (IPC JSON/shared-memory) robot deployments:
    System 0 publishes explicit ``WorldStatePacket`` snapshots at 2-5 Hz (and Horizon updates at 20 Hz)
    without blocking System 1, while System 1 reads the latest 32-dim state vector and emergency
    abstention latch in O(1) microseconds.
    """

    def __init__(self, state_dim: int = 32, *, safety_margin_mm: float = 1.0) -> None:
        self.bus_id: int = _alloc_bus_id()
        self.state_dim = int(state_dim)
        self.safety_margin_mm = float(safety_margin_mm)
        self._lock = threading.Lock()
        self._packet: WorldStatePacket | None = None
        self._roi_features: dict[str, torch.Tensor] = {}
        self._state_vec: torch.Tensor = torch.zeros(self.state_dim, dtype=torch.float32)
        self._seq: int = 0
        self._safety_version: int = 0
        self._last_frame_ts_ms: int = -1
        self._last_danger_ts_ms: int = -1
        self._danger_clear_ts_watermark: int = -1
        self._last_danger_seq: int = 0
        self._last_safe_seq: int = 0
        self._abstention: bool = False
        self._abstention_reason: str | None = None
        self._safety_latched: bool = False
        self._safety_latch_reason: str | None = None
        self._dropped_stale_count: int = 0
        self._next_stage_ticket: int = 1
        self._staged_outputs_maxlen: int = 256
        self._staged_outputs: deque[tuple[int, int, Any]] = deque()
        # Per-subscriber ownership table (sub_id -> listener) so one brain rebinding its sink
        # NEVER revokes another brain's active danger subscription on a shared sink (P0-R8-01B).
        self._abort_listener_subs: dict[int, Callable[[int, str], None]] = {}
        self._next_abort_sub_id: int = 1

    def register_abort_listener(self, listener: Callable[[int, str], None]) -> int:
        """Register a non-blocking cancellation hook and return its independent subscription ID."""
        with self._lock:
            sub_id = self._next_abort_sub_id
            self._next_abort_sub_id += 1
            self._abort_listener_subs[sub_id] = listener
            return sub_id

    def unregister_abort_subscription(self, sub_id: int) -> bool:
        """Unregister exactly one subscription handle without affecting sibling subscribers."""
        with self._lock:
            return self._abort_listener_subs.pop(int(sub_id), None) is not None

    def unregister_abort_listener(self, listener: Callable[[int, str], None] | int) -> bool:
        """Unregister by subscription ID or remove one matching callback subscription (ref-counted)."""
        if isinstance(listener, int):
            return self.unregister_abort_subscription(listener)
        with self._lock:
            for sub_id, cb in list(self._abort_listener_subs.items()):
                if cb == listener or getattr(cb, "_cancel_target", None) == listener:
                    del self._abort_listener_subs[sub_id]
                    return True
            return False

    def _classify_danger_scalars(
        self, margin: float, abstention_triggered: bool, abstention_reason: str | None
    ) -> tuple[bool, str | None]:
        if abstention_triggered:
            return True, abstention_reason or "horizon_safety_hold"
        if (not math.isfinite(margin)) or margin <= self.safety_margin_mm:
            return True, abstention_reason or f"margin_le_{self.safety_margin_mm:.1f}mm"
        return False, None

    def _is_packet_dangerous(self, packet: WorldStatePacket) -> tuple[bool, str | None]:
        return self._classify_danger_scalars(
            float(packet.horizon_margin_mm),
            bool(packet.abstention_triggered),
            packet.abstention_reason,
        )

    def publish(
        self,
        packet: WorldStatePacket,
        roi_features: dict[str, torch.Tensor] | None = None,
        *,
        observation_safety_version: int | None = None,
    ) -> int:
        # P0-R3-01 / P1-R6-01: Acquire bus._lock IMMEDIATELY on entry and read each scalar ONCE so
        # danger classification, backfilled fields, and safety_version belong to ONE atomic transaction.
        listeners_to_notify: list[Callable[[int, str], None]] = []
        with self._lock:
            pkt_ts = int(packet.frame_ts_ms)
            entry_margin = float(packet.horizon_margin_mm)
            entry_abst = bool(packet.abstention_triggered)
            entry_reason = packet.abstention_reason
            is_danger, danger_reason = self._classify_danger_scalars(entry_margin, entry_abst, entry_reason)
            if is_danger:
                self._safety_latched = True
                self._safety_latch_reason = danger_reason or "horizon_safety_hold"
                self._last_danger_ts_ms = max(self._last_danger_ts_ms, pkt_ts)
                self._danger_clear_ts_watermark = max(
                    self._danger_clear_ts_watermark,
                    self._last_danger_ts_ms,
                    self._last_frame_ts_ms,
                )
                self._safety_version += 1
                self._seq += 1
                self._last_danger_seq = self._seq
                self._staged_outputs.clear()
                seq_assigned = self._seq
                new_ver = self._safety_version
                latch_reason_now = self._safety_latch_reason
                should_update_pkt = self._packet is None or pkt_ts >= self._last_frame_ts_ms
                if should_update_pkt:
                    self._last_frame_ts_ms = pkt_ts
                self._abstention = True
                self._abstention_reason = latch_reason_now
                # Deduplicate notification targets per danger event while preserving independent subscriptions.
                deduped: list[Callable[[int, str], None]] = []
                for cb in self._abort_listener_subs.values():
                    if cb not in deduped:
                        deduped.append(cb)
                listeners_to_notify = deduped
            else:
                if (
                    observation_safety_version is not None
                    and int(observation_safety_version) != self._safety_version
                ):
                    self._dropped_stale_count += 1
                    return self._seq
                pub_start_ver = self._safety_version
                seq_assigned = -1
                new_ver = pub_start_ver
                latch_reason_now = ""
                should_update_pkt = False

        if is_danger:
            for listener in listeners_to_notify:
                try:
                    listener(new_ver, latch_reason_now)
                except Exception:
                    pass
            if should_update_pkt:
                pkt_copy = copy.deepcopy(packet)
                # P1-R6-01: Pin backfilled danger packet scalars strictly to the entry-frozen
                # transaction values so caller mutation before deepcopy can never desync
                # stored frame_ts_ms / horizon_margin_mm from _danger_clear_ts_watermark!
                pkt_copy.frame_ts_ms = pkt_ts
                pkt_copy.horizon_margin_mm = entry_margin
                pkt_copy.abstention_triggered = True
                pkt_copy.abstention_reason = latch_reason_now
                vec = pkt_copy.to_state_vector(self.state_dim).clone()
                feats_cpu = (
                    {str(k): v.detach().cpu().float().clone() for k, v in roi_features.items()}
                    if roi_features
                    else {}
                )
                with self._lock:
                    if self._seq == seq_assigned:
                        self._packet = pkt_copy
                        self._state_vec = vec
                        self._roi_features = feats_cpu
            return seq_assigned

        pkt_copy = copy.deepcopy(packet)
        # Re-verify cloned packet scalars against entry snapshot so caller in-place mutation
        # between entry check and deepcopy can NEVER install a dangerous or timestamp-altered packet.
        post_danger, post_reason = self._is_packet_dangerous(pkt_copy)
        if post_danger:
            return self.publish(pkt_copy, roi_features)
        if int(pkt_copy.frame_ts_ms) != pkt_ts:
            with self._lock:
                self._dropped_stale_count += 1
                return self._seq
        vec = pkt_copy.to_state_vector(self.state_dim).clone()
        feats_cpu = (
            {str(k): v.detach().cpu().float().clone() for k, v in roi_features.items()}
            if roi_features
            else {}
        )
        with self._lock:
            if (
                self._safety_version != pub_start_ver
                or (self._packet is not None and pkt_ts <= self._last_frame_ts_ms)
                or (self._danger_clear_ts_watermark >= 0 and pkt_ts <= self._danger_clear_ts_watermark)
            ):
                self._dropped_stale_count += 1
                return self._seq
            self._packet = pkt_copy
            self._roi_features = feats_cpu
            self._state_vec = vec
            self._last_frame_ts_ms = pkt_ts
            self._abstention = False
            self._abstention_reason = None
            self._seq += 1
            self._last_safe_seq = self._seq
            return self._seq

    def acknowledge_safe_clear(self, *, expected_version: int | None = None) -> bool:
        """Explicitly clear the sticky safety latch once a fresh safe frame strictly newer than danger & prior watermark arrives."""
        with self._lock:
            if expected_version is not None and int(expected_version) != self._safety_version:
                return False
            # P2-R4-02: Idempotent no-op when already clear (do not spuriously bump safety_version).
            if not self._safety_latched and not self._abstention:
                return True
            if self._packet is not None and self._packet.abstention_triggered:
                return False
            if self._last_danger_seq > 0 and self._last_safe_seq <= self._last_danger_seq:
                return False
            if self._danger_clear_ts_watermark >= 0 and self._last_frame_ts_ms <= self._danger_clear_ts_watermark:
                return False
            self._safety_latched = False
            self._safety_latch_reason = None
            self._abstention = False
            self._abstention_reason = None
            self._safety_version += 1
            return True

    def is_version_valid(self, expected_safety_version: int) -> bool:
        """O(1) lock-minimal atomic check that no safety hold or version change has invalidated ``expected_safety_version``."""
        with self._lock:
            return (
                not self._safety_latched
                and not self._abstention
                and self._safety_version == int(expected_safety_version)
            )

    def stage_output_ticket(self, expected_safety_version: int, payload: Any) -> int:
        """Non-blocking, O(1) per-producer ticketed staging (returns 0 if invalidated or queue full — never evicts live tickets)."""
        with self._lock:
            if self._safety_latched or self._abstention or self._safety_version != int(expected_safety_version):
                return 0
            if len(self._staged_outputs) >= self._staged_outputs_maxlen:
                return 0
            tid = self._next_stage_ticket
            self._next_stage_ticket += 1
            self._staged_outputs.append((int(expected_safety_version), tid, payload))
            return tid

    def cancel_staged_ticket(self, ticket_id: int) -> bool:
        """Remove a staged ticket cleanly on exception paths without disturbing other producers."""
        target = int(ticket_id)
        with self._lock:
            found = False
            remaining: deque[tuple[int, int, Any]] = deque()
            for item in self._staged_outputs:
                if item[1] == target and not found:
                    found = True
                else:
                    remaining.append(item)
            self._staged_outputs = remaining
            return found

    def stage_output(self, expected_safety_version: int, payload: Any) -> bool:
        """Non-blocking, O(1) lock-guarded version check + bounded staging (ZERO external callbacks under lock!)."""
        return self.stage_output_ticket(expected_safety_version, payload) > 0

    def drain_staged_outputs(
        self, expected_safety_version: int, *, ticket_id: int | None = None
    ) -> tuple[bool, list[Any]]:
        """Atomically pop staged outputs for ``expected_safety_version`` (returns False if requested ``ticket_id`` is missing)."""
        exp_v = int(expected_safety_version)
        with self._lock:
            if self._safety_latched or self._abstention or self._safety_version != exp_v:
                cur_v = self._safety_version
                if self._safety_latched or self._abstention:
                    self._staged_outputs.clear()
                else:
                    self._staged_outputs = deque(
                        item for item in self._staged_outputs if item[0] >= cur_v and item[0] != exp_v
                    )
                return False, []
            out: list[Any] = []
            remaining: deque[tuple[int, int, Any]] = deque()
            for item_v, item_tid, payload in self._staged_outputs:
                if item_v == exp_v and (ticket_id is None or item_tid == int(ticket_id)):
                    out.append(payload)
                else:
                    remaining.append((item_v, item_tid, payload))
            self._staged_outputs = remaining
            if ticket_id is not None and not out:
                return False, []
            return True, out

    def try_commit_output(
        self,
        expected_safety_version: int,
        commit_fn: Callable[[], Any],
        *,
        staged_payload: Any = None,
    ) -> tuple[bool, Any]:
        """Stage an immutable versioned output record and commit OUTSIDE bus._lock with exception-safe ticket cleanup."""
        payload_rec = (
            staged_payload
            if staged_payload is not None
            else {"kind": "duplex_output", "safety_version": int(expected_safety_version)}
        )
        tid = self.stage_output_ticket(expected_safety_version, payload_rec)
        if tid <= 0:
            return False, None
        consumed = False
        try:
            res = commit_fn()
            ok, _ = self.drain_staged_outputs(expected_safety_version, ticket_id=tid)
            consumed = True
            if not ok:
                return False, None
            return True, res
        finally:
            if not consumed:
                self.cancel_staged_ticket(tid)

    def snapshot_state_only(
        self,
    ) -> tuple[WorldStatePacket | None, torch.Tensor, int, int, bool]:
        """Fast lock-minimal snapshot for System-1 chat (ZERO deepcopy or ROI cloning under bus._lock; P2-R4-03)."""
        with self._lock:
            pkt_ref = self._packet
            vec_out = self._state_vec.clone()
            seq = self._seq
            ver = self._safety_version
            latched = self._safety_latched
            latch_reason = self._safety_latch_reason
            hold = bool(latched or self._abstention)
        # Perform packet deepcopy OUTSIDE bus._lock (self._packet is never mutated in-place after publish).
        pkt_out = copy.deepcopy(pkt_ref) if pkt_ref is not None else None
        if latched:
            if pkt_out is not None and not pkt_out.abstention_triggered:
                pkt_out.abstention_triggered = True
                pkt_out.abstention_reason = latch_reason or "sticky_safety_latch"
            if vec_out.numel() > 1:
                vec_out[1] = 1.0
        return pkt_out, vec_out, seq, ver, hold

    def snapshot_with_version(
        self,
    ) -> tuple[WorldStatePacket | None, torch.Tensor, dict[str, torch.Tensor], int, int, bool]:
        """Atomically capture references under lock and clone packet/ROI tensors OUTSIDE bus._lock (never blocks danger)."""
        with self._lock:
            pkt_ref = self._packet
            vec_out = self._state_vec.clone()
            rois_ref = dict(self._roi_features)
            seq = self._seq
            ver = self._safety_version
            latched = self._safety_latched
            latch_reason = self._safety_latch_reason
            hold = bool(latched or self._abstention)
        pkt_out = copy.deepcopy(pkt_ref) if pkt_ref is not None else None
        if latched:
            if pkt_out is not None and not pkt_out.abstention_triggered:
                pkt_out.abstention_triggered = True
                pkt_out.abstention_reason = latch_reason or "sticky_safety_latch"
            if vec_out.numel() > 1:
                vec_out[1] = 1.0
        rois_out = {k: v.clone() for k, v in rois_ref.items()}
        return pkt_out, vec_out, rois_out, seq, ver, hold

    def snapshot(self) -> tuple[WorldStatePacket | None, torch.Tensor, dict[str, torch.Tensor], int]:
        pkt_out, vec_out, rois_out, seq, _, _ = self.snapshot_with_version()
        return pkt_out, vec_out, rois_out, seq

    @property
    def safety_version(self) -> int:
        with self._lock:
            return int(self._safety_version)

    @property
    def is_safe_hold(self) -> bool:
        with self._lock:
            return bool(self._safety_latched or self._abstention)

    @property
    def abstention_reason(self) -> str | None:
        with self._lock:
            return self._safety_latch_reason if self._safety_latched else self._abstention_reason

    @property
    def dropped_stale_count(self) -> int:
        with self._lock:
            return int(self._dropped_stale_count)


class Adhara31WorldBrain:
    """Unified Adhara3.1 (StarLife-WSV + JEPA + Adhara-SRG) dual-layer world brain.

    Couples System 0 (frozen visual front-end + deterministic WSV 5 heads + 20 Hz Horizon safety
    guard) to System 1 (Adhara-SRG with dual-track ``SRGEpisodicMemoryBank`` and zero-shock
    ``WorldStateFrameBridge``) strictly across the explicit ``Adhara-WSV-SRG-v2.5`` bus.
    """

    def __init__(
        self,
        *,
        srg_model: AdharaSRG,
        tokenizer: ByteBPETokenizer,
        visual_frontend: VisualFrontend,
        wsv_heads: WSVFiveHeadModule | None = None,
        horizon_guard: HorizonSafetyGuard | None = None,
        world_state_dim: int = 32,
        tick_ms: int = 80,
    ) -> None:
        self.srg = srg_model
        self.tokenizer = tokenizer
        self.visual_frontend = visual_frontend
        self.world_state_dim = int(world_state_dim)
        self.wsv_heads = wsv_heads if wsv_heads is not None else WSVFiveHeadModule(visual_frontend.feat_dim)
        self.horizon_guard = horizon_guard if horizon_guard is not None else HorizonSafetyGuard()

        if self.srg.episodic_memory is None:
            self.srg.enable_episodic_memory()
        if self.srg.duplex is None or self.srg.duplex.world_state_bridge is None:
            self.srg.enable_duplex(tick_ms=int(tick_ms), world_state_dim=self.world_state_dim)

        self.tts_sink = SentenceChunkedTextSink()
        self.duplex_session = DuplexSession(self.srg, self.tokenizer, tts_sink=self.tts_sink)
        self._fifo_lock = threading.RLock()
        self._bus_bind_lock = threading.RLock()
        self._pending_user_tokens: deque[int] = deque(maxlen=512)
        self._pending_user_seqs: deque[int] = deque()
        self._next_reserve_seq: int = 1
        self._pending_overflow_tokens: deque[int] = deque()
        self._pending_raw_user_texts: deque[str] = deque()
        self._pending_raw_max_items: int = 256
        self._pending_raw_max_chars: int = 16384
        self._pending_raw_chars: int = 0
        self._dropped_user_tail_count: int = 0
        self.step_counter = 0

    def reset_session(self) -> None:
        """Reset both duplex KV/audio state and pending user-token FIFO cleanly (atomic with FIFO lock; P1-R10-02)."""
        fifo_lock = getattr(self, "_fifo_lock", None)
        if fifo_lock is None:
            fifo_lock = threading.RLock()
            self._fifo_lock = fifo_lock
        with fifo_lock:
            self.duplex_session.reset()
            self._pending_user_tokens.clear()
            if hasattr(self, "_pending_user_seqs"):
                self._pending_user_seqs.clear()
            self._pending_overflow_tokens.clear()
            self._pending_raw_user_texts.clear()
            self._pending_raw_chars = 0

    def _defer_user_text_fast(self, user_text: str) -> None:
        """O(1) head-preserving zero-tokenization deferral on emergency YIELD ticks (drops new tail overflow, never head; P1-R5-02)."""
        if not user_text:
            return
        txt = str(user_text)
        if len(self._pending_raw_user_texts) >= self._pending_raw_max_items:
            self._dropped_user_tail_count += 1
            return
        avail = self._pending_raw_max_chars - self._pending_raw_chars
        if avail <= 0:
            self._dropped_user_tail_count += 1
            return
        if len(txt) > avail:
            txt = txt[:avail]
            self._dropped_user_tail_count += 1
        self._pending_raw_user_texts.append(txt)
        self._pending_raw_chars += len(txt)

    def _enqueue_user_text(self, user_text: str) -> None:
        """Drain deferred raw texts incrementally preserving every unconsumed token suffix (P1-R5-02)."""
        cap = self._pending_user_tokens.maxlen
        if user_text:
            self._defer_user_text_fast(user_text)
        while self._pending_overflow_tokens and (cap is None or len(self._pending_user_tokens) < cap):
            self._pending_user_tokens.append(self._pending_overflow_tokens.popleft())
        while self._pending_raw_user_texts and (cap is None or len(self._pending_user_tokens) < cap):
            raw = self._pending_raw_user_texts.popleft()
            self._pending_raw_chars = max(0, self._pending_raw_chars - len(raw))
            self._enqueue_single_text(raw)

    def _enqueue_single_text(self, user_text: str) -> None:
        cap = self._pending_user_tokens.maxlen
        encoded = self.tokenizer.encode(user_text, allow_special=False)
        for idx, tok_id in enumerate(encoded):
            if cap is not None and len(self._pending_user_tokens) >= cap:
                # Preserve exact unconsumed suffix in order so zero tokens are lost when token FIFO is full!
                self._pending_overflow_tokens.extend(int(t) for t in encoded[idx:])
                break
            self._pending_user_tokens.append(int(tok_id))

    def _project_visual_prototype(self, visual_feature: torch.Tensor) -> torch.Tensor:
        """Normalize frontend-specific ROI vectors (e.g. V-JEPA 2 hybrid 2D) into canonical prototype dim."""
        proj = getattr(self.visual_frontend, "extract_prototype_feature", None)
        if callable(proj):
            return proj(visual_feature)
        return visual_feature

    def _next_user_token_id(self, user_text: str) -> int:
        """Enqueue multi-token user utterances into a bounded FIFO and stream 1 token per 80 ms tick."""
        tok_id, _ = self._reserve_user_token_id(user_text)
        return tok_id

    def _reserve_user_token_id(self, user_text: str) -> tuple[int, int]:
        """Reserve the next user token along with its monotonic sequence ID for ordered restore (P1-R10-04)."""
        fifo_lock = getattr(self, "_fifo_lock", None)
        if fifo_lock is None:
            fifo_lock = threading.RLock()
            self._fifo_lock = fifo_lock
        with fifo_lock:
            self._enqueue_user_text(user_text)
            seqs = getattr(self, "_pending_user_seqs", None)
            if seqs is None:
                seqs = deque()
                self._pending_user_seqs = seqs
            # Align sequence deque for any newly appended tokens.
            while len(seqs) < len(self._pending_user_tokens):
                nxt = int(getattr(self, "_next_reserve_seq", 1))
                self._next_reserve_seq = nxt + 1
                seqs.append(nxt)
            if self._pending_user_tokens:
                tok_id = int(self._pending_user_tokens.popleft())
                seq_id = int(seqs.popleft()) if seqs else 0
                return tok_id, seq_id
            return 0, 0

    def _restore_user_token_head(
        self, tok_id: int, expected_lifecycle_epoch: int, *, reserve_seq: int = 0
    ) -> bool:
        """Restore a reserved user token in original sequence order if rejected by a same-lifecycle rebind (P1-R10-04)."""
        if int(tok_id) == 0:
            return False
        fifo_lock = getattr(self, "_fifo_lock", None)
        if fifo_lock is None:
            fifo_lock = threading.RLock()
            self._fifo_lock = fifo_lock
        with fifo_lock:
            if self.duplex_session.lifecycle_epoch() != int(expected_lifecycle_epoch):
                return False
            seqs = getattr(self, "_pending_user_seqs", None)
            if seqs is None:
                seqs = deque()
                self._pending_user_seqs = seqs
            while len(seqs) < len(self._pending_user_tokens):
                nxt = int(getattr(self, "_next_reserve_seq", 1))
                self._next_reserve_seq = nxt + 1
                seqs.append(nxt)
            cap = self._pending_user_tokens.maxlen
            if cap is not None and len(self._pending_user_tokens) >= cap:
                tail = self._pending_user_tokens.pop()
                if seqs:
                    seqs.pop()
                self._pending_overflow_tokens.appendleft(tail)
            # Insert in ascending reserve_seq order so concurrent restores never invert token order!
            toks_list = list(self._pending_user_tokens)
            seqs_list = list(seqs)
            ins_idx = 0
            if reserve_seq > 0:
                while ins_idx < len(seqs_list) and seqs_list[ins_idx] < int(reserve_seq):
                    ins_idx += 1
            toks_list.insert(ins_idx, int(tok_id))
            seqs_list.insert(ins_idx, int(reserve_seq))
            self._pending_user_tokens.clear()
            self._pending_user_tokens.extend(toks_list)
            seqs.clear()
            seqs.extend(seqs_list)
            return True

    @torch.no_grad()
    def _encode_text_hidden(self, text: str) -> tuple[torch.Tensor, list[int]]:
        dev = self.srg.tok_emb.weight.device
        span_ids = self.tokenizer.encode(text, allow_special=False)[: self.srg.config.episodic_max_span_tokens]
        if not span_ids:
            span_ids = [BOS_ID]
        inp = torch.tensor([[BOS_ID, *span_ids]], device=dev, dtype=torch.long)
        was_training = self.srg.training
        self.srg.eval()
        out = self.srg(inp, update_stats=False, return_hidden=True)
        if was_training:
            self.srg.train()
        return out["hidden"], span_ids

    @torch.no_grad()
    def register_unknown_object(
        self,
        track_id: str,
        visual_feature: torch.Tensor,
        description: str,
        *,
        append_view: bool = False,
        max_views: int = 8,
    ) -> dict[str, Any]:
        """1-shot (or multi-view) OOD non-standard object registration (<1 ms, 0 backprop)."""
        assert self.srg.episodic_memory is not None
        t0 = time.perf_counter()
        summary = f"entity={track_id} | label={description.strip()}"
        h_seq, span_ids = self._encode_text_hidden(summary)
        # Single atomic lock transaction: commit entity slot AND attach visual prototype together
        # so concurrent writers can never swap slots between calls (P1-11).
        proto = self._project_visual_prototype(visual_feature)
        res = self.srg.episodic_memory.commit_entity_state(
            track_id,
            h_seq,
            span_ids,
            visual_prototype=proto,
            append_visual_prototype=bool(append_view),
            max_visual_views=int(max_views),
            beta=1.0,
        )
        res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        res["summary"] = summary
        return res

    @torch.no_grad()
    def register_object_views(
        self,
        track_id: str,
        visual_features: Sequence[torch.Tensor],
        description: str,
        *,
        max_views: int = 8,
    ) -> dict[str, Any]:
        """Register multiple viewpoint crops (e.g. 2-3 angles) for robust cross-room object Re-ID."""
        if not visual_features:
            raise ValueError("visual_features must contain at least one feature vector")
        stacked = torch.stack([f.detach().cpu().float().reshape(-1) for f in visual_features], dim=0)
        return self.register_unknown_object(
            track_id,
            stacked,
            description,
            append_view=False,
            max_views=max_views,
        )

    @torch.no_grad()
    def add_object_view(
        self,
        track_id: str,
        visual_feature: torch.Tensor,
        *,
        max_views: int = 8,
    ) -> int:
        """Atomically append an additional viewpoint prototype to an already-registered object slot."""
        assert self.srg.episodic_memory is not None
        return self.srg.episodic_memory.add_entity_visual_view(
            str(track_id),
            self._project_visual_prototype(visual_feature),
            max_views=int(max_views),
        )

    @torch.no_grad()
    def identify_object(
        self,
        visual_feature: torch.Tensor,
        *,
        top_k: int = 3,
        min_cosine: float = 0.65,
        min_margin: float = 0.05,
        centered: bool = True,
        min_raw_cosine: float = 0.0,
        view_agg: str = "max",
        view_count_penalty: float = 0.0,
    ) -> dict[str, Any]:
        """Match an unseen/OOD visual crop vector against registered 1-shot prototypes."""
        assert self.srg.episodic_memory is not None
        match = self.srg.episodic_memory.match_visual_prototype(
            self._project_visual_prototype(visual_feature),
            top_k=top_k,
            min_cosine=min_cosine,
            min_margin=min_margin,
            centered=centered,
            min_raw_cosine=min_raw_cosine,
            view_agg=view_agg,
            view_count_penalty=view_count_penalty,
        )
        if match["matched"] and match["token_ids"]:
            match["decoded_text"] = self.tokenizer.decode(match["token_ids"])
        else:
            match["decoded_text"] = ""
        return match

    @torch.no_grad()
    def perceive_pair(
        self,
        before_image: torch.Tensor | str | Path,
        after_image: torch.Tensor | str | Path,
        detections: dict[str, Any],
        *,
        clearance_mm: float = 10.0,
        action_delta_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
        ts_ms: int | None = None,
    ) -> tuple[WorldStatePacket, dict[str, torch.Tensor]]:
        """Run System 0 deterministically: Frozen Visual Front-End -> WSV 5 Heads -> Horizon Guard."""
        width = int(detections.get("width", 0))
        height = int(detections.get("height", 0))
        before_map = {str(e["id"]): e["bbox"] for e in detections.get("before", [])}
        after_map = {str(e["id"]): e["bbox"] for e in detections.get("after", [])}
        track_ids = sorted(set(before_map) | set(after_map))

        if not track_ids:
            hz = self.horizon_guard.evaluate_step(clearance_mm=clearance_mm, action_delta_mm=action_delta_mm)
            pkt = WorldStatePacket(
                frame_ts_ms=int(time.time() * 1000) if ts_ms is None else int(ts_ms),
                visual_frontend=self.visual_frontend.name,
                horizon_margin_mm=hz["margin_mm"],
                collapse_risk=hz["collapse_risk"],
                abstention_triggered=hz["abstention_triggered"],
                abstention_reason=hz["abstention_reason"],
            )
            return pkt, {}

        boxes_b = [before_map.get(tid) for tid in track_ids]
        boxes_a = [after_map.get(tid) for tid in track_ids]
        fb, fa = self.visual_frontend.encode_pair_rois(before_image, after_image, boxes_b, boxes_a, (width, height))

        slot_geom = torch.tensor(
            [compute_slot_geometry(bb, ba, width or 256, height or 256) for bb, ba in zip(boxes_b, boxes_a)],
            dtype=torch.float32,
        )
        slot_mask = torch.tensor([1.0 if ba is not None else 0.0 for ba in boxes_a], dtype=torch.float32)

        present_idx = [idx for idx, ba in enumerate(boxes_a) if ba is not None]
        frm_list: list[int] = []
        to_list: list[int] = []
        p_dist: list[float] = []
        p_geom: list[list[float]] = []
        # Evaluate all ordered directed pairs (a_i != b_i) to match leak-free directed WSV training 1-to-1.
        for a_i in present_idx:
            for b_i in present_idx:
                if a_i == b_i:
                    continue
                frm_list.append(a_i)
                to_list.append(b_i)
                dist, g = compute_pair_geometry(boxes_a[a_i], boxes_a[b_i], width or 256, height or 256)
                p_dist.append(dist)
                p_geom.append(g)

        batch = {
            "slot_before": fb,
            "slot_after": fa,
            "slot_mask": slot_mask,
            "slot_geom": slot_geom,
            "frm": torch.tensor(frm_list, dtype=torch.long),
            "to": torch.tensor(to_list, dtype=torch.long),
            "pair_dist": torch.tensor(p_dist, dtype=torch.float32),
            "pair_bbox_geom": torch.tensor(p_geom, dtype=torch.float32).reshape(-1, 9),
        }
        pred = self.wsv_heads.predict_deterministic(batch)

        roi_features: dict[str, torch.Tensor] = {}
        entities: list[EntityState] = []
        for idx, tid in enumerate(track_ids):
            pb = boxes_b[idx] is not None
            pa = boxes_a[idx] is not None
            feat_vec = (fa[idx] if pa else fb[idx]).detach().cpu().float()
            roi_features[tid] = feat_vec
            entities.append(
                EntityState(
                    track_id=tid,
                    type_label=pred["type_labels"][idx],
                    change=pred["change_labels"][idx],
                    bbox_before=tuple(float(v) for v in boxes_b[idx]) if pb else None,
                    bbox_after=tuple(float(v) for v in boxes_a[idx]) if pa else None,
                    present_before=pb,
                    present_after=pa,
                    occluded=pb and not pa,
                    unknown_ood=bool(pred["unknown_ood"][idx]),
                    confidence=float(pred["type_conf"][idx]),
                )
            )

        relations: list[RelationState] = []
        for p_idx, (a_i, b_i) in enumerate(zip(frm_list, to_list)):
            rel_lbl = pred["relation_labels"][p_idx]
            if rel_lbl == "none":
                continue
            relations.append(
                RelationState(
                    from_id=track_ids[a_i],
                    to_id=track_ids[b_i],
                    relation=rel_lbl,
                    rel_pos=pred["rel_pos_labels"][p_idx],
                    contact=pred["attrs_contact"][p_idx],
                    support=pred["attrs_support"][p_idx],
                    confidence=float(pred["relation_conf"][p_idx]),
                )
            )

        n_support = sum(1 for r in relations if r.support)
        occ_ratio = sum(1.0 for e in entities if e.occluded or not e.present_after) / max(1, len(entities))
        has_ood = any(e.unknown_ood for e in entities)
        hz = self.horizon_guard.evaluate_step(
            clearance_mm=clearance_mm,
            action_delta_mm=action_delta_mm,
            support_count=max(1, n_support) if not relations else n_support,
            occluded_ratio=occ_ratio,
            has_blocking_ood=has_ood,
        )
        packet = WorldStatePacket(
            frame_ts_ms=int(time.time() * 1000) if ts_ms is None else int(ts_ms),
            visual_frontend=self.visual_frontend.name,
            entities=entities,
            relations=relations,
            horizon_margin_mm=hz["margin_mm"],
            collapse_risk=hz["collapse_risk"],
            abstention_triggered=hz["abstention_triggered"],
            abstention_reason=hz["abstention_reason"],
        )
        return packet, roi_features

    @torch.no_grad()
    def step_world_tick(
        self,
        packet: WorldStatePacket,
        *,
        roi_features: dict[str, torch.Tensor] | None = None,
        user_text: str = "",
        force_interrupt: bool = False,
        commit_visible_entities: bool = True,
        ood_min_cosine: float = 0.65,
        ood_min_margin: float = 0.05,
        safety_reflex_shortcircuit: bool = True,
        steps_override: int | None = None,
    ) -> WorldBrainTickResult:
        """Advance System 1 by one 80 ms full-duplex tick with dual-track memory & safety gating."""
        assert self.srg.episodic_memory is not None
        t0 = time.perf_counter()
        entry_life_ep = self.duplex_session.lifecycle_epoch()
        fifo_lock = getattr(self, "_fifo_lock", None)
        if fifo_lock is None:
            fifo_lock = threading.RLock()
            self._fifo_lock = fifo_lock
        committed = 0
        overwritten = 0
        cross_overwritten = 0
        ood_matches: dict[str, dict[str, Any]] = {}
        safe_hold = bool(
            packet.abstention_triggered
            or (not math.isfinite(float(packet.horizon_margin_mm)))
            or float(packet.horizon_margin_mm) <= float(self.horizon_guard.safety_margin_mm)
        )

        # Red Line #3: Execute immediate safety YIELD BEFORE any OOD lookup or memory lock wait
        # so emergency braking is NEVER delayed by GPU sync or _mem_lock contention (P0-R3-03 / P1-R10-02).
        if safe_hold and safety_reflex_shortcircuit:
            sys0_done = time.perf_counter()
            duplex_res = self.duplex_session.force_safety_yield(
                reason=packet.abstention_reason or "horizon_1mm_abstention",
                expected_lifecycle_epoch=entry_life_ep,
            )
            with fifo_lock:
                if self.duplex_session.lifecycle_epoch() == entry_life_ep:
                    self._defer_user_text_fast(user_text)
            # Optional read-only OOD visual prototype lookup AFTER safety YIELD completes,
            # without mutating the caller's packet in-place (P2-R3-02).
            if roi_features is not None:
                for ent in packet.entities:
                    feat = roi_features.get(ent.track_id)
                    if ent.unknown_ood and feat is not None:
                        ood_matches[ent.track_id] = self.identify_object(
                            feat, min_cosine=ood_min_cosine, min_margin=ood_min_margin
                        )
            if duplex_res.entry_rejected_reason != "lifecycle_reset":
                self.step_counter += 1
            total_ms = (time.perf_counter() - t0) * 1000.0
            return WorldBrainTickResult(
                packet=packet,
                duplex=duplex_res,
                committed_entities=0,
                overwritten_entities=0,
                safe_hold=True,
                ood_matches=ood_matches,
                system0_ms=round((sys0_done - t0) * 1000.0, 3),
                total_ms=round(total_ms, 3),
                cross_entity_overwrites=0,
            )

        # Normal (non-hold) read-only OOD lookup + Track A/B deterministic entity state persistence
        # without mutating the caller's packet entities in-place (P2-R3-02).
        for ent in packet.entities:
            feat = roi_features.get(ent.track_id) if roi_features is not None else None
            resolved_ent = ent
            if ent.unknown_ood and feat is not None:
                m = self.identify_object(feat, min_cosine=ood_min_cosine, min_margin=ood_min_margin)
                ood_matches[ent.track_id] = m
                if m["matched"]:
                    resolved_ent = replace(ent, unknown_ood=False, note=str(m["decoded_text"]))

            # Never wipe a previously stored host/pose OR allocate a new empty occluded record
            # (which could evict valid tracked entities) when an entity is occluded without host info.
            if commit_visible_entities and (resolved_ent.present_after or resolved_ent.host_id or resolved_ent.occluded):
                if resolved_ent.occluded and not resolved_ent.host_id:
                    continue
                h_seq, span_ids = self._encode_text_hidden(resolved_ent.to_summary_text())
                proto_feat = (
                    self._project_visual_prototype(feat)
                    if (feat is not None and ent.present_after)
                    else None
                )
                res = self.srg.episodic_memory.commit_entity_state(
                    ent.track_id,
                    h_seq,
                    span_ids,
                    visual_prototype=proto_feat,
                    append_visual_prototype=True,
                    beta=1.0,
                )
                if res.get("wrote"):
                    committed += 1
                    if res.get("overwrote"):
                        overwritten += 1
                    if res.get("cross_entity_overwrite"):
                        cross_overwritten += 1

        sys0_done = time.perf_counter()

        # Track C: explicit world-state frame S_t -> WorldStateFrameBridge -> 80 ms DuplexSession
        state_vec = packet.to_state_vector(self.world_state_dim)
        with fifo_lock:
            if self.duplex_session.lifecycle_epoch() != entry_life_ep:
                duplex_res = DuplexTickResult(
                    tick_index=-1,
                    action=DuplexAction.YIELD,
                    action_name="YIELD",
                    action_probs={"LISTEN": 0.0, "SPEAK": 0.0, "BACKCHANNEL": 0.0, "YIELD": 1.0},
                    emitted_token_id=0,
                    emitted_text="",
                    tts_flushed=[],
                    abort_tts=True,
                    steps_executed=0,
                    tick_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    entry_rejected_reason="lifecycle_reset",
                )
                return WorldBrainTickResult(
                    packet=packet,
                    duplex=duplex_res,
                    committed_entities=committed,
                    overwritten_entities=overwritten,
                    safe_hold=safe_hold,
                    ood_matches=ood_matches,
                    system0_ms=round((sys0_done - t0) * 1000.0, 3),
                    total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    cross_entity_overwrites=cross_overwritten,
                )
            user_tok_id, user_tok_seq = self._reserve_user_token_id(user_text)
        action_override = DuplexAction.YIELD if safe_hold else None

        duplex_res = self.duplex_session.step(
            user_token_id=user_tok_id,
            world_state_frame=state_vec,
            force_interrupt=bool(force_interrupt or safe_hold),
            action_override=action_override,
            steps_override=steps_override,
            expected_lifecycle_epoch=entry_life_ep,
        )
        if duplex_res.entry_rejected_reason == "binding_changed" and user_tok_id != 0:
            self._restore_user_token_head(user_tok_id, entry_life_ep, reserve_seq=user_tok_seq)
        if duplex_res.entry_rejected_reason != "lifecycle_reset":
            self.step_counter += 1
        total_ms = (time.perf_counter() - t0) * 1000.0
        return WorldBrainTickResult(
            packet=packet,
            duplex=duplex_res,
            committed_entities=committed,
            overwritten_entities=overwritten,
            safe_hold=safe_hold,
            ood_matches=ood_matches,
            system0_ms=round((sys0_done - t0) * 1000.0, 3),
            total_ms=round(total_ms, 3),
            cross_entity_overwrites=cross_overwritten,
        )

    @torch.no_grad()
    def step_duplex_from_bus(
        self,
        bus: WorldStateBus,
        *,
        user_text: str = "",
        force_interrupt: bool = False,
        safety_reflex_shortcircuit: bool = True,
        steps_override: int | None = None,
    ) -> WorldBrainTickResult:
        """Advance System-1 full-duplex chat cleanly from a decoupled ``WorldStateBus`` without blocking on Vision."""
        # Capture call-start lifecycle BEFORE bus snapshot so reset_session() during snapshot is isolated (P1-R10-02).
        entry_life_ep = self.duplex_session.lifecycle_epoch()
        pkt, state_vec, _, pre_safety_ver, bus_hold = bus.snapshot_state_only()
        if pkt is None:
            pkt = WorldStatePacket(
                frame_ts_ms=int(time.time() * 1000),
                visual_frontend=self.visual_frontend.name,
            )
        t0 = time.perf_counter()
        # Cross-tick safety lifecycle check (P0-R3-02 / P0-R9-01A / P1-R10-02 / P1-R10-05): verify
        # entry_life_ep and allocate/capture monotonic _bus_bind_epoch (prevents X->Y->X ABA and
        # blocks pre-subscription delayed ticks from clobbering newer bus subscriptions!).
        cur_bus_key = (int(bus.bus_id), int(pre_safety_ver))
        with self.duplex_session._state_lock:
            if int(getattr(self.duplex_session, "_lifecycle_epoch", 0)) != entry_life_ep:
                duplex_res = DuplexTickResult(
                    tick_index=-1,
                    action=DuplexAction.YIELD,
                    action_name="YIELD",
                    action_probs={"LISTEN": 0.0, "SPEAK": 0.0, "BACKCHANNEL": 0.0, "YIELD": 1.0},
                    emitted_token_id=0,
                    emitted_text="",
                    tts_flushed=[],
                    abort_tts=True,
                    steps_executed=0,
                    tick_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    safety_version=pre_safety_ver,
                    session_output_epoch=0,
                    safety_domain=bus.bus_id,
                    entry_rejected_reason="lifecycle_reset",
                )
                return WorldBrainTickResult(
                    packet=pkt,
                    duplex=duplex_res,
                    committed_entities=0,
                    overwritten_entities=0,
                    safe_hold=bool(bus_hold or pkt.abstention_triggered),
                    ood_matches={},
                    system0_ms=0.0,
                    total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    cross_entity_overwrites=0,
                )
            last_bus_key = getattr(self.duplex_session, "_last_bus_key", None)
            if last_bus_key != cur_bus_key:
                if last_bus_key is not None:
                    self.duplex_session.abort_stale_buffers(
                        reason="inter_tick_safety_domain_or_version_change"
                    )
                self.duplex_session._bus_bind_epoch = int(getattr(self.duplex_session, "_bus_bind_epoch", 0)) + 1
            tick_bus_epoch = int(getattr(self.duplex_session, "_bus_bind_epoch", 0))
            self.duplex_session._last_bus_key = cur_bus_key
            self.duplex_session._last_bus_safety_version = pre_safety_ver

        fifo_lock = getattr(self, "_fifo_lock", None)
        if fifo_lock is None:
            fifo_lock = threading.RLock()
            self._fifo_lock = fifo_lock

        safe_hold = bool(
            bus_hold
            or pkt.abstention_triggered
            or (not math.isfinite(float(pkt.horizon_margin_mm)))
            or float(pkt.horizon_margin_mm) <= float(self.horizon_guard.safety_margin_mm)
        )
        if safe_hold and safety_reflex_shortcircuit:
            duplex_res = self.duplex_session.force_safety_yield(
                reason=bus.abstention_reason or pkt.abstention_reason or "horizon_1mm_abstention",
                expected_lifecycle_epoch=entry_life_ep,
            )
            with fifo_lock:
                if self.duplex_session.lifecycle_epoch() == entry_life_ep:
                    self._defer_user_text_fast(user_text)
            if duplex_res.entry_rejected_reason != "lifecycle_reset":
                self.step_counter += 1
            return WorldBrainTickResult(
                packet=pkt,
                duplex=duplex_res,
                committed_entities=0,
                overwritten_entities=0,
                safe_hold=True,
                ood_matches={},
                system0_ms=0.0,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                cross_entity_overwrites=0,
            )

        with fifo_lock:
            if self.duplex_session.lifecycle_epoch() != entry_life_ep:
                duplex_res = DuplexTickResult(
                    tick_index=-1,
                    action=DuplexAction.YIELD,
                    action_name="YIELD",
                    action_probs={"LISTEN": 0.0, "SPEAK": 0.0, "BACKCHANNEL": 0.0, "YIELD": 1.0},
                    emitted_token_id=0,
                    emitted_text="",
                    tts_flushed=[],
                    abort_tts=True,
                    steps_executed=0,
                    tick_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    safety_version=pre_safety_ver,
                    session_output_epoch=0,
                    safety_domain=bus.bus_id,
                    entry_rejected_reason="lifecycle_reset",
                )
                return WorldBrainTickResult(
                    packet=pkt,
                    duplex=duplex_res,
                    committed_entities=0,
                    overwritten_entities=0,
                    safe_hold=safe_hold,
                    ood_matches={},
                    system0_ms=0.0,
                    total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    cross_entity_overwrites=0,
                )
            user_tok_id, user_tok_seq = self._reserve_user_token_id(user_text)

        # Unified (bus_id, bus_bind_epoch, sink_identity, subscription_id, binding_epoch, lifecycle_epoch)
        # transaction (P0-R8-01B / P0-R9-01 / P1-R10-02 / P1-R10-04 / P1-R10-05).
        bind_lock = getattr(self, "_bus_bind_lock", None)
        if bind_lock is None:
            bind_lock = threading.RLock()
            self._bus_bind_lock = bind_lock
        with bind_lock:
            cur_sink, cur_bind_ep, cur_life_ep_bind, cur_bus_ep_bind = self.duplex_session.snapshot_full_binding()
            # P1-R10-05: Only touch subscriptions/cancellations if THIS tick still owns BOTH lifecycle
            # AND monotonic bus_bind_epoch (blocks delayed X tick from cancelling/unsubscribing newer Y)!
            if cur_life_ep_bind == entry_life_ep and cur_bus_ep_bind == tick_bus_epoch:
                make_hook = getattr(cur_sink, "make_domain_cancel_hook", None)
                sink_cancel = (
                    make_hook(bus.bus_id)
                    if callable(make_hook)
                    else getattr(cur_sink, "cancel_generation", None)
                )
                prev_binding = getattr(self, "_attached_bus_sub", None)
                if prev_binding is not None:
                    prev_bus, prev_sub_id, prev_sink, prev_bind_ep = prev_binding
                    if prev_bus is not bus or prev_sink is not cur_sink or prev_bind_ep != cur_bind_ep:
                        cancel_prev = getattr(prev_sink, "cancel_session_output", None)
                        if callable(cancel_prev):
                            cancel_prev(self.duplex_session.session_id, "bus_or_sink_rebound")
                        if prev_bus is not bus and cur_sink is not prev_sink:
                            cancel_cur = getattr(cur_sink, "cancel_session_output", None)
                            if callable(cancel_cur):
                                cancel_cur(self.duplex_session.session_id, "bus_rebound")
                        prev_bus.unregister_abort_subscription(prev_sub_id)
                        self._attached_bus_sub = None
                if getattr(self, "_attached_bus_sub", None) is None and callable(sink_cancel):
                    new_sub_id = bus.register_abort_listener(sink_cancel)
                    self._attached_bus_sub = (bus, new_sub_id, cur_sink, cur_bind_ep)
                    cur_sink_after, cur_bind_ep_after, cur_life_after, cur_bus_after = (
                        self.duplex_session.snapshot_full_binding()
                    )
                    if (
                        cur_sink_after is not cur_sink
                        or cur_bind_ep_after != cur_bind_ep
                        or cur_life_after != entry_life_ep
                        or cur_bus_after != tick_bus_epoch
                    ):
                        bus.unregister_abort_subscription(new_sub_id)
                        self._attached_bus_sub = None

        # Atomic versioned safety gate + non-blocking commit guard + pre-flush emit guard (P0-R6-01).
        def _bus_tripped() -> bool:
            return not bus.is_version_valid(pre_safety_ver)

        def _bus_emit_valid() -> bool:
            return bus.is_version_valid(pre_safety_ver)

        def _commit_guard(fn: Callable[[], Any], payload: Any = None) -> tuple[bool, Any]:
            return bus.try_commit_output(pre_safety_ver, fn, staged_payload=payload)

        duplex_res = self.duplex_session.step(
            user_token_id=user_tok_id,
            world_state_frame=state_vec,
            force_interrupt=bool(force_interrupt or safe_hold),
            action_override=DuplexAction.YIELD if safe_hold else None,
            steps_override=steps_override,
            safety_gate=_bus_tripped,
            safety_commit_guard=_commit_guard,
            safety_emit_guard=_bus_emit_valid,
            safety_version=pre_safety_ver,
            safety_domain=bus.bus_id,
            expected_sink=cur_sink,
            expected_binding_epoch=cur_bind_ep,
            expected_bus_id=bus.bus_id,
            expected_bus_key=cur_bus_key,
            expected_bus_bind_epoch=tick_bus_epoch,
            expected_lifecycle_epoch=entry_life_ep,
            source_validator=_bus_emit_valid,
        )
        # P1-R10-04: Preserve reserved user token in exact sequence order on ANY same-lifecycle
        # binding rejection (entry OR mid-forward!); discard cleanly on lifecycle reset!
        if duplex_res.entry_rejected_reason == "binding_changed" and user_tok_id != 0:
            self._restore_user_token_head(user_tok_id, entry_life_ep, reserve_seq=user_tok_seq)

        tripped_mid_tick = bool(safe_hold or bus.is_safe_hold or bus.safety_version != pre_safety_ver)
        if tripped_mid_tick and duplex_res.action != DuplexAction.YIELD:
            # P1-R10-05: Post-commit catch verifies ALL six ownership dimensions atomically under
            # _state_lock (including monotonic _bus_bind_epoch against X->Y->X ABA)!
            with self.duplex_session._state_lock:
                now_sink = self.duplex_session.tts_sink
                now_bind_ep = int(getattr(self.duplex_session, "_sink_binding_epoch", 0))
                now_life_ep = int(getattr(self.duplex_session, "_lifecycle_epoch", 0))
                now_bus_ep = int(getattr(self.duplex_session, "_bus_bind_epoch", 0))
                now_bus_key = getattr(self.duplex_session, "_last_bus_key", None)
                ep_fn = getattr(now_sink, "session_output_epoch", None)
                now_out_ep = int(ep_fn(self.duplex_session.session_id)) if callable(ep_fn) else 0
                if (
                    now_sink is cur_sink
                    and now_bind_ep == cur_bind_ep
                    and now_life_ep == entry_life_ep
                    and now_bus_ep == tick_bus_epoch
                    and now_bus_key == cur_bus_key
                    and (
                        duplex_res.session_output_epoch is None
                        or now_out_ep == int(duplex_res.session_output_epoch)
                    )
                ):
                    self.duplex_session.abort_stale_buffers(reason="post_commit_safety_hold")
            duplex_res.action = DuplexAction.YIELD
            duplex_res.action_name = "YIELD"
            duplex_res.abort_tts = True
            duplex_res.emitted_token_id = 0
            duplex_res.emitted_text = ""
            duplex_res.tts_flushed = []
            duplex_res.emitted_audio_codes = None
        if duplex_res.entry_rejected_reason != "lifecycle_reset":
            self.step_counter += 1
        return WorldBrainTickResult(
            packet=pkt,
            duplex=duplex_res,
            committed_entities=0,
            overwritten_entities=0,
            safe_hold=tripped_mid_tick,
            ood_matches={},
            system0_ms=0.0,
            total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            cross_entity_overwrites=0,
        )

    def lookup_entity_state(self, track_id: str) -> str | None:
        """Exact O(1) atomic deterministic lookup of a tracked physical entity (survives full occlusion)."""
        assert self.srg.episodic_memory is not None
        span = self.srg.episodic_memory.lookup_entity_span(str(track_id))
        if span is None:
            return None
        return self.tokenizer.decode(span)

    @torch.no_grad()
    def query_memory_text(self, query_text: str, *, top_k: int = 4) -> list[dict[str, Any]]:
        """Query dual-track episodic memory via bi-encoder + lexical IDF hybrid retrieval."""
        assert self.srg.episodic_memory is not None
        if self.srg.episodic_memory.occupied_count() == 0:
            return []
        h_q, q_ids = self._encode_text_hidden(query_text)
        hits = self.srg.episodic_memory.retrieve(h_q, query_token_ids=q_ids, top_k=top_k)
        out: list[dict[str, Any]] = []
        for item in hits:
            out.append(
                {
                    "slot_id": item["slot_id"],
                    "score": round(float(item.get("hybrid_score", item.get("weight", 0.0))), 4),
                    "weight": round(float(item.get("weight", 0.0)), 4),
                    "cosine": round(float(item["cosine"]), 4),
                    "text": self.tokenizer.decode(item["token_ids"]),
                }
            )
        return out


def save_wsv_heads(module: WSVFiveHeadModule, out_dir: str | Path, *, metadata: dict[str, Any] | None = None) -> Path:
    """Persist WSVFiveHeadModule weights and label schema cleanly."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    cfg = {
        "contract": WSV_CONTRACT_VERSION,
        "feat_dim": module.feat_dim,
        "hidden": module.hidden,
        "dropout": module.dropout,
        "ood_conf_threshold": module.ood_conf_threshold,
        "label_maps": module.label_maps,
        "metadata": metadata or {},
    }
    (target / "wsv_heads_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    torch.save(module.state_dict(), target / "wsv_heads.pt")
    return target


def load_wsv_heads(model_dir: str | Path, *, device: str | torch.device = "cpu") -> WSVFiveHeadModule:
    src = Path(model_dir)
    cfg = json.loads((src / "wsv_heads_config.json").read_text(encoding="utf-8"))
    lm = cfg["label_maps"]
    mod = WSVFiveHeadModule(
        feat_dim=int(cfg["feat_dim"]),
        type_labels=lm["type"],
        change_labels=lm["change"],
        relation_labels=lm["relation"],
        rel_pos_labels=lm["rel_pos"],
        hidden=int(cfg.get("hidden", 512)),
        dropout=float(cfg.get("dropout", 0.2)),
        ood_conf_threshold=float(cfg.get("ood_conf_threshold", 0.55)),
    )
    state = torch.load(src / "wsv_heads.pt", map_location="cpu", weights_only=True)
    mod.load_state_dict(state, strict=True)
    mod.to(device)
    mod.eval()
    return mod
