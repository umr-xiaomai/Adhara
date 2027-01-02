#!/usr/bin/env python3
"""Adhara3.1 (StarLife-WSV + JEPA + Adhara-SRG) End-to-End MVP Verification Suite.

Runs five real, non-extrapolated benchmarks on a single consumer GPU (e.g. RTX 3080 Ti 12 GiB)
or CPU smoke environment:
  MVP-1: Full-stack VRAM footprint, latency, and 0.0-variance System-0 determinism audit
  MVP-2: Frozen V-JEPA 2 (or patch frontend) -> StarLife-WSV 5-head training & holdout eval
  MVP-3: T6-Hard long-horizon occlusion replay (50 / 200 / 500 frames) vs stateless & neural baselines
  MVP-4: T10-Continual 1-shot OOD unknown-object registration via visual prototypes (0 backprop)
  MVP-5: 80 ms safety-coupled full-duplex YIELD (1 mm guard + barge-in) & zero-shock live SSE split
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adhara_core import (  # noqa: E402
    BOS_ID,
    Adhara31WorldBrain,
    AdharaSRG,
    ByteBPETokenizer,
    DEFAULT_CHANGE_LABELS,
    DEFAULT_REL_POS_LABELS,
    DEFAULT_RELATION_LABELS,
    DEFAULT_TYPE_LABELS,
    DeterministicPatchFrontend,
    DuplexAction,
    EntityState,
    HorizonSafetyGuard,
    SRGConfig,
    VJEPA2VisualFrontend,
    WSVFiveHeadModule,
    WorldStatePacket,
    save_wsv_heads,
)
from adhara_core.device_utils import resolve_device  # noqa: E402
from adhara_core.world_brain import compute_pair_geometry, compute_slot_geometry  # noqa: E402


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _vram_mib(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {"allocated_mib": 0.0, "peak_mib": 0.0, "allocated_gib": 0.0, "peak_gib": 0.0}
    alloc = torch.cuda.memory_allocated(device) / (1024.0**2)
    peak = torch.cuda.max_memory_allocated(device) / (1024.0**2)
    return {
        "allocated_mib": round(alloc, 2),
        "peak_mib": round(peak, 2),
        "allocated_gib": round(alloc / 1024.0, 3),
        "peak_gib": round(peak / 1024.0, 3),
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(pct / 100.0 * len(ordered))) - 1))
    return round(float(ordered[idx]), 3)


def _macro_f1(y_true: list[int], y_pred: list[int], n_classes: int) -> tuple[float, float]:
    if not y_true:
        return 0.0, 0.0
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    acc = correct / len(y_true)
    f1s: list[float] = []
    for c in range(n_classes):
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != c and b == c)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == c and b != c)
        if tp + fp + fn == 0:
            continue
        f1s.append((2.0 * tp) / max(1, 2 * tp + fp + fn))
    return round(acc, 4), round(sum(f1s) / max(1, len(f1s)), 4)


# ============================================================================
# Procedural Visual Scene Generator (used when no external WSV manifest given)
# ============================================================================


_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.88, 0.18, 0.18),
    (0.16, 0.72, 0.28),
    (0.18, 0.36, 0.88),
    (0.92, 0.78, 0.12),
    (0.76, 0.22, 0.82),
    (0.12, 0.76, 0.78),
    (0.92, 0.48, 0.14),
    (0.42, 0.26, 0.16),
    (0.85, 0.42, 0.64),
    (0.32, 0.56, 0.22),
    (0.28, 0.28, 0.58),
    (0.68, 0.68, 0.22),
)


def _render_pattern_image(
    objects: list[dict[str, Any]],
    *,
    width: int = 256,
    height: int = 256,
    bg_tint: tuple[float, float, float] = (0.12, 0.14, 0.18),
    noise_std: float = 0.0,
    seed: int = 0,
) -> torch.Tensor:
    img = torch.zeros((3, height, width), dtype=torch.float32)
    for c in range(3):
        img[c].fill_(bg_tint[c])
    yy = torch.linspace(0.0, 1.0, height).view(height, 1)
    xx = torch.linspace(0.0, 1.0, width).view(1, width)
    img[0] += 0.04 * xx
    img[2] += 0.04 * yy

    for obj in objects:
        x1, y1, x2, y2 = [int(round(v)) for v in obj["bbox"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, max(x1 + 2, x2)), min(height, max(y1 + 2, y2))
        col = obj["color"]
        pattern = int(obj.get("pattern", 0))
        patch = torch.zeros((3, y2 - y1, x2 - x1), dtype=torch.float32)
        for c in range(3):
            patch[c].fill_(col[c])
        py = torch.arange(y2 - y1, dtype=torch.float32).view(-1, 1)
        px = torch.arange(x2 - x1, dtype=torch.float32).view(1, -1)
        if pattern % 4 == 1:
            stripe = ((px // 4) % 2 == 0).float()
            patch = patch * (0.65 + 0.35 * stripe)
        elif pattern % 4 == 2:
            stripe = ((py // 4) % 2 == 0).float()
            patch = patch * (0.65 + 0.35 * stripe)
        elif pattern % 4 == 3:
            checker = (((px // 5) + (py // 5)) % 2 == 0).float()
            patch = patch * (0.55 + 0.45 * checker)
        img[:, y1:y2, x1:x2] = patch

    if noise_std > 0.0:
        g = torch.Generator().manual_seed(int(seed))
        img = img + torch.randn(img.shape, generator=g) * float(noise_std)
    return img.clamp(0.0, 1.0)


def _generate_procedural_wsv_pairs(num_pairs: int = 32, seed: int = 42) -> list[dict[str, Any]]:
    """Build deterministic dual-frame visual scenes with ground-truth change/type/relation/attrs labels."""
    rng = random.Random(seed)
    type_subset = ["table", "mug", "book", "phone", "mouse", "bottle"]
    pairs: list[dict[str, Any]] = []
    w, h = 256, 256

    for idx in range(num_pairs):
        bg = (0.10 + 0.06 * rng.random(), 0.12 + 0.06 * rng.random(), 0.15 + 0.06 * rng.random())
        table_box = [24.0, 168.0, 232.0, 236.0]
        objs_b: list[dict[str, Any]] = [{"slot": 0, "type_key": "table", "bbox": table_box, "color": _PALETTE[7], "pattern": 0}]
        objs_a: list[dict[str, Any]] = [{"slot": 0, "type_key": "table", "bbox": table_box, "color": _PALETTE[7], "pattern": 0}]
        entities_meta = [{"slot": 0, "type_key": "table", "bbox_before": table_box, "bbox_after": table_box, "change": "none"}]

        chosen_types = rng.sample(type_subset[1:], k=3)
        change_choices = ["none", "displaced", "appeared", "disappeared"]
        active_change = change_choices[idx % len(change_choices)]

        x_anchors = [44.0, 112.0, 178.0]
        for j, t_key in enumerate(chosen_types):
            slot = j + 1
            c_idx = type_subset.index(t_key)
            base_x = x_anchors[j] + rng.uniform(-6.0, 6.0)
            on_table = (j != 2) or (idx % 2 == 0)
            base_y = 124.0 if on_table else 52.0
            bw, bh = 38.0, 44.0
            b_box = [base_x, base_y, base_x + bw, base_y + bh]
            chg = active_change if j == 1 else ("none" if j == 0 else ("displaced" if (idx + j) % 3 == 0 else "none"))

            if chg == "appeared":
                bb, ba = None, b_box
            elif chg == "disappeared":
                bb, ba = b_box, None
            elif chg == "displaced":
                shift_x = rng.choice([-24.0, 24.0])
                nx = max(26.0, min(w - bw - 26.0, base_x + shift_x))
                bb, ba = b_box, [nx, base_y, nx + bw, base_y + bh]
            else:
                bb, ba = b_box, b_box

            if bb is not None:
                objs_b.append({"slot": slot, "type_key": t_key, "bbox": bb, "color": _PALETTE[c_idx], "pattern": c_idx})
            if ba is not None:
                objs_a.append({"slot": slot, "type_key": t_key, "bbox": ba, "color": _PALETTE[c_idx], "pattern": c_idx})
            entities_meta.append({"slot": slot, "type_key": t_key, "bbox_before": bb, "bbox_after": ba, "change": chg})

        relations: list[dict[str, Any]] = []
        present = [e for e in entities_meta if e["bbox_after"] is not None]
        for a in present:
            for b in present:
                if a["slot"] == b["slot"]:
                    continue
                if a["slot"] > 0 and b["slot"] == 0:
                    ay2 = a["bbox_after"][3]
                    if abs(ay2 - table_box[1]) <= 12.0:
                        relations.append(
                            {
                                "from_slot": a["slot"],
                                "to_slot": 0,
                                "type": "on",
                                "rel_pos": "top",
                                "contact": True,
                                "support": True,
                            }
                        )
                    else:
                        relations.append(
                            {
                                "from_slot": a["slot"],
                                "to_slot": 0,
                                "type": "above",
                                "rel_pos": "top",
                                "contact": False,
                                "support": False,
                            }
                        )
                elif a["slot"] > 0 and b["slot"] > a["slot"]:
                    ax = 0.5 * (a["bbox_after"][0] + a["bbox_after"][2])
                    bx = 0.5 * (b["bbox_after"][0] + b["bbox_after"][2])
                    if abs(ax - bx) < 88.0:
                        relations.append(
                            {
                                "from_slot": a["slot"],
                                "to_slot": b["slot"],
                                "type": "next_to",
                                "rel_pos": "left" if ax < bx else "right",
                                "contact": False,
                                "support": False,
                            }
                        )

        pairs.append(
            {
                "pair_id": f"proc_scene_{idx:03d}",
                "split": "train" if idx < int(num_pairs * 0.75) else "eval",
                "width": w,
                "height": h,
                "before": _render_pattern_image(objs_b, width=w, height=h, bg_tint=bg, noise_std=0.015, seed=seed + idx * 2),
                "after": _render_pattern_image(objs_a, width=w, height=h, bg_tint=bg, noise_std=0.015, seed=seed + idx * 2 + 1),
                "entities": entities_meta,
                "relations": relations,
            }
        )
    return pairs


def _load_manifest_pairs(
    manifest_path: Path,
    *,
    max_pairs: int = 0,
    mask_from_gt_change: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Load real WorldForge / StarLife-WSV manifest.jsonl pairs with leak-free detector boxes.

    By default ``mask_from_gt_change=False`` strictly uses observable detector bounding boxes and
    explicit ``present_before``/``present_after`` flags, NEVER using ground-truth ``change`` labels
    to null out ``bbox_before`` or ``bbox_after``.
    """
    root = manifest_path.parent
    raw_rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_pairs > 0:
        raw_rows = raw_rows[:max_pairs]
    if not raw_rows:
        raise ValueError(f"empty WSV manifest: {manifest_path}")

    seen_types: set[str] = set(DEFAULT_TYPE_LABELS)
    for row in raw_rows:
        for ent in row.get("entities", []):
            seen_types.add(str(ent["type_key"]))
    type_labels = sorted(seen_types)

    has_eval = any(str(r.get("split", "train")) in ("val", "validation", "test", "eval") for r in raw_rows)
    pairs: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        changes = {int(c["slot"]): str(c["type"]) for c in row.get("changes", [])}
        entities_meta = []
        for ent in row["entities"]:
            slot = int(ent["slot"])
            chg = changes.get(slot, "none")
            bb = ent.get("bbox_before", ent.get("bbox"))
            ba = ent.get("bbox_after", ent.get("bbox"))
            if ent.get("present_before") is False:
                bb = None
            if ent.get("present_after") is False:
                ba = None
            if mask_from_gt_change:
                if chg == "appeared":
                    bb = None
                if chg == "disappeared":
                    ba = None
            entities_meta.append(
                {
                    "slot": slot,
                    "type_key": str(ent["type_key"]),
                    "bbox_before": bb,
                    "bbox_after": ba,
                    "change": chg,
                }
            )
        meta = row.get("meta") or {}
        w = int(meta.get("width", row.get("width", 1280)))
        h = int(meta.get("height", row.get("height", 720)))
        split_raw = str(row.get("split", "train"))
        if has_eval:
            split = "train" if split_raw == "train" else "eval"
        else:
            split = "eval" if (idx % 4 == 3) else "train"
        pairs.append(
            {
                "pair_id": str(row.get("pair_id", f"row_{idx:05d}")),
                "split": split,
                "width": w,
                "height": h,
                "before": root / str(row["before"]),
                "after": root / str(row["after"]),
                "entities": entities_meta,
                "relations": list(row.get("relations", [])),
            }
        )
    return pairs, type_labels


def _extract_wsv_batch(
    pair: dict[str, Any],
    frontend: Any,
    label_maps: dict[str, list[str]],
) -> dict[str, torch.Tensor]:
    entities = pair["entities"]
    slot_to_idx = {int(e["slot"]): idx for idx, e in enumerate(entities)}
    boxes_b = [e["bbox_before"] for e in entities]
    boxes_a = [e["bbox_after"] for e in entities]
    w, h = int(pair["width"]), int(pair["height"])

    fb, fa = frontend.encode_pair_rois(pair["before"], pair["after"], boxes_b, boxes_a, (w, h))
    fb = fb.detach().cpu().float()
    fa = fa.detach().cpu().float()

    slot_mask = torch.tensor([1.0 if ba is not None else 0.0 for ba in boxes_a], dtype=torch.float32)
    present_before = torch.tensor([bb is not None for bb in boxes_b], dtype=torch.bool)
    present_after = torch.tensor([ba is not None for ba in boxes_a], dtype=torch.bool)
    slot_geom = torch.tensor([compute_slot_geometry(bb, ba, w, h) for bb, ba in zip(boxes_b, boxes_a)], dtype=torch.float32)

    chg_map = {v: i for i, v in enumerate(label_maps["change"])}
    typ_map = {v: i for i, v in enumerate(label_maps["type"])}
    rel_map = {v: i for i, v in enumerate(label_maps["relation"])}
    pos_map = {v: i for i, v in enumerate(label_maps["rel_pos"])}

    y_change = torch.tensor([chg_map.get(str(e["change"]), 0) for e in entities], dtype=torch.long)
    y_type = torch.tensor([typ_map.get(str(e["type_key"]), -1) for e in entities], dtype=torch.long)

    # Index relations by exact ordered directed pair (u, v) so evaluation NEVER peeks at
    # ground-truth direction to orient candidate pairs (matches live perceive_pair 1-to-1).
    rel_lookup: dict[tuple[int, int], dict[str, Any]] = {}
    for rel in pair.get("relations", []):
        u = int(rel["from_slot"])
        v = int(rel["to_slot"])
        if u == v or u not in slot_to_idx or v not in slot_to_idx:
            continue
        if boxes_a[slot_to_idx[u]] is None or boxes_a[slot_to_idx[v]] is None:
            continue
        key = (u, v)
        if key not in rel_lookup or (rel.get("support") and not rel_lookup[key].get("support")):
            rel_lookup[key] = rel

    present_slots = [int(e["slot"]) for e in entities if e["bbox_after"] is not None]
    frm_l: list[int] = []
    to_l: list[int] = []
    p_dist: list[float] = []
    p_geom: list[list[float]] = []
    y_rel: list[int] = []
    y_pos: list[int] = []
    y_attr: list[list[float]] = []

    for s_a in present_slots:
        for s_b in present_slots:
            if s_a == s_b:
                continue
            ann = rel_lookup.get((s_a, s_b))
            ui, vi = slot_to_idx[s_a], slot_to_idx[s_b]
            dist, g = compute_pair_geometry(boxes_a[ui], boxes_a[vi], w, h)
            frm_l.append(ui)
            to_l.append(vi)
            p_dist.append(dist)
            p_geom.append(g)
            if ann is not None:
                y_rel.append(rel_map.get(str(ann.get("type", "none")), rel_map["none"]))
                y_pos.append(pos_map.get(str(ann.get("rel_pos", "")), -1))
                y_attr.append([1.0 if ann.get("contact") else 0.0, 1.0 if ann.get("support") else 0.0])
            else:
                y_rel.append(rel_map["none"])
                y_pos.append(-1)
                y_attr.append([0.0, 0.0])

    return {
        "slot_before": fb,
        "slot_after": fa,
        "slot_mask": slot_mask,
        "present_before": present_before,
        "present_after": present_after,
        "slot_geom": slot_geom,
        "frm": torch.tensor(frm_l, dtype=torch.long),
        "to": torch.tensor(to_l, dtype=torch.long),
        "pair_dist": torch.tensor(p_dist, dtype=torch.float32),
        "pair_bbox_geom": torch.tensor(p_geom, dtype=torch.float32).reshape(-1, 9),
        "y_change": y_change,
        "y_type": y_type,
        "y_relation": torch.tensor(y_rel, dtype=torch.long),
        "y_rel_pos": torch.tensor(y_pos, dtype=torch.long),
        "y_attrs": torch.tensor(y_attr, dtype=torch.float32).reshape(-1, 2),
    }


# ============================================================================
# Five MVP Verification Suites
# ============================================================================


def run_mvp1_footprint_and_determinism(
    brain: Adhara31WorldBrain,
    sample_pair: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    dets = {
        "width": sample_pair["width"],
        "height": sample_pair["height"],
        "before": [
            {"id": f"ent_{e['slot']}", "bbox": e["bbox_before"]}
            for e in sample_pair["entities"]
            if e["bbox_before"] is not None
        ],
        "after": [
            {"id": f"ent_{e['slot']}", "bbox": e["bbox_after"]}
            for e in sample_pair["entities"]
            if e["bbox_after"] is not None
        ],
    }

    # Determinism check (exact 0.0 variance across two identical calls)
    pkt1, feats1 = brain.perceive_pair(sample_pair["before"], sample_pair["after"], dets, ts_ms=1000)
    pkt2, feats2 = brain.perceive_pair(sample_pair["before"], sample_pair["after"], dets, ts_ms=1000)
    exact_contract_match = pkt1.to_contract_dict() == pkt2.to_contract_dict()
    max_feat_diff = max(
        (float((feats1[k] - feats2[k]).abs().max().item()) for k in feats1 if k in feats2),
        default=0.0,
    )

    # Timed System 0b perception latency
    sys0_ms: list[float] = []
    for _ in range(5):
        _sync_cuda(device)
        t0 = time.perf_counter()
        brain.perceive_pair(sample_pair["before"], sample_pair["after"], dets, ts_ms=1000)
        _sync_cuda(device)
        sys0_ms.append((time.perf_counter() - t0) * 1000.0)

    # Timed System 0a Horizon 20 Hz guard latency
    hz_ms: list[float] = []
    for i in range(100):
        t0 = time.perf_counter()
        brain.horizon_guard.evaluate_step(clearance_mm=5.0 - 0.04 * i, action_delta_mm=(0.5, 0.0, 0.0))
        hz_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_hz_ms = sum(hz_ms) / len(hz_ms)

    vram = _vram_mib(device)
    srg_params = sum(p.numel() for p in brain.srg.parameters())
    wsv_params = sum(p.numel() for p in brain.wsv_heads.parameters())
    hz_params = sum(p.numel() for p in brain.horizon_guard.parameters())
    fe_params = sum(p.numel() for p in brain.visual_frontend.model.parameters()) if hasattr(brain.visual_frontend, "model") else sum(p.numel() for p in brain.visual_frontend.parameters())

    return {
        "visual_frontend": brain.visual_frontend.name,
        "visual_feat_dim": brain.visual_frontend.feat_dim,
        "srg_preset": brain.srg.config.preset_name,
        "params": {
            "visual_frontend": fe_params,
            "wsv_five_heads": wsv_params,
            "horizon_guard": hz_params,
            "srg_system1": srg_params,
            "total": fe_params + wsv_params + hz_params + srg_params,
        },
        "vram": vram,
        "zero_variance_verified": exact_contract_match and max_feat_diff == 0.0,
        "max_repeat_feature_diff": max_feat_diff,
        "system0_pair_ms_median": _percentile(sys0_ms, 50.0),
        "system0_pair_hz_est": round(1000.0 / max(1e-3, _percentile(sys0_ms, 50.0)), 2),
        "horizon_step_ms_mean": round(mean_hz_ms, 4),
        "horizon_max_hz": round(1000.0 / max(1e-4, mean_hz_ms), 1),
    }


def run_mvp2_jepa_wsv_heads(
    brain: Adhara31WorldBrain,
    pairs: list[dict[str, Any]],
    *,
    epochs: int,
    lr: float,
    device: torch.device,
    seed: int,
    out_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    train_pairs: list[dict[str, Any]] = [p for p in pairs if p["split"] == "train"]
    eval_pairs: list[dict[str, Any]] = [p for p in pairs if p["split"] != "train"]
    if not eval_pairs:
        if len(train_pairs) < 2:
            raise ValueError("WSV training/evaluation requires at least 2 disjoint scene pairs")
        cut = max(1, len(train_pairs) // 4)
        eval_pairs = train_pairs[-cut:]
        train_pairs = train_pairs[:-cut]
    if not train_pairs or not eval_pairs:
        raise ValueError(f"WSV split must be non-empty on both sides (train={len(train_pairs)}, eval={len(eval_pairs)})")

    train_pair_ids = [str(p["pair_id"]) for p in train_pairs]
    eval_pair_ids = [str(p["pair_id"]) for p in eval_pairs]

    def _collect_image_sigs(plist: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
        paths: set[str] = set()
        digests: set[str] = set()
        for item in plist:
            for key in ("before", "after"):
                val = item.get(key)
                if isinstance(val, (str, Path)):
                    p_obj = Path(val)
                    try:
                        resolved = str(p_obj.resolve())
                    except OSError:
                        resolved = str(p_obj)
                    paths.add(resolved)
                    if p_obj.is_file():
                        digests.add(hashlib.sha256(p_obj.read_bytes()).hexdigest())
        return paths, digests

    # Always run full pair_id + single-image path + image-content SHA-256 leakage check AFTER final split
    # and BEFORE expensive visual feature extraction (P0-R3-04).
    tr_paths, tr_hashes = _collect_image_sigs(train_pairs)
    ev_paths, ev_hashes = _collect_image_sigs(eval_pairs)
    overlap_ids = set(train_pair_ids) & set(eval_pair_ids)
    overlap_paths = tr_paths & ev_paths
    overlap_hashes = tr_hashes & ev_hashes
    if overlap_ids or overlap_paths or overlap_hashes:
        raise ValueError(
            f"WSV train/eval split leakage detected: overlap_pair_ids={sorted(overlap_ids)[:4]}, "
            f"overlap_image_paths={len(overlap_paths)}, overlap_image_sha256={len(overlap_hashes)}"
        )
    input_split_audit = {
        "file_sha256_applicable": bool(tr_paths or ev_paths),
        "train_unique_image_paths": len(tr_paths),
        "eval_unique_image_paths": len(ev_paths),
        "train_unique_image_sha256": len(tr_hashes),
        "eval_unique_image_sha256": len(ev_hashes),
        "overlap_pair_ids": 0,
        "overlap_image_paths": 0,
        "overlap_image_sha256": 0,
        "train_images_manifest_sha256": hashlib.sha256("\n".join(sorted(tr_hashes)).encode("utf-8")).hexdigest() if tr_hashes else None,
        "eval_images_manifest_sha256": hashlib.sha256("\n".join(sorted(ev_hashes)).encode("utf-8")).hexdigest() if ev_hashes else None,
    }

    train_batches = [_extract_wsv_batch(p, brain.visual_frontend, brain.wsv_heads.label_maps) for p in train_pairs]
    eval_batches = [_extract_wsv_batch(p, brain.visual_frontend, brain.wsv_heads.label_maps) for p in eval_pairs]

    extract_sec = round(time.perf_counter() - t0, 2)

    # Snapshot exact initial weights so full, geom_only, vision_only, and mask_only start bit-identically.
    import copy

    init_sd = {k: v.detach().cpu().clone() for k, v in brain.wsv_heads.state_dict().items()}
    init_hasher = hashlib.sha256()
    for k in sorted(init_sd):
        init_hasher.update(k.encode("utf-8"))
        init_hasher.update(init_sd[k].contiguous().numpy().tobytes())
    init_weights_sha256 = init_hasher.hexdigest()

    def _train_and_eval_variant(
        head_module: WSVFiveHeadModule,
        tr_list: list[dict[str, torch.Tensor]],
        ev_list: list[dict[str, torch.Tensor]],
        *,
        zero_vision: bool = False,
        zero_geom: bool = False,
        mask_only: bool = False,
        presence_only: bool = False,
        shuffle_vision: bool = False,
    ) -> tuple[list[float], dict[str, dict[str, float]], float, dict[str, Any] | None]:
        shuf_rng = random.Random(seed + 997)
        chg_labels = list(brain.wsv_heads.label_maps["change"])

        def _apply_split_transform(split_list: list[dict[str, torch.Tensor]]) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any] | None]:
            if not (zero_vision or zero_geom or mask_only or presence_only or shuffle_vision):
                return split_list, None
            out_list = [dict(b) for b in split_list]
            shuf_audit: dict[str, Any] | None = None
            if shuffle_vision:
                # P1-R3-09: Split-wide cross-scene presence-stratified derangement using explicit
                # bbox presence masks (NEVER crossing train/eval splits), eliminating per-scene singletons!
                strata: dict[tuple[bool, bool], list[tuple[int, int]]] = {}
                for b_idx, b in enumerate(split_list):
                    pb_t = b.get("present_before")
                    pa_t = b.get("present_after")
                    if pb_t is None:
                        pb_t = b["slot_before"].abs().sum(dim=-1) > 0
                    if pa_t is None:
                        pa_t = b["slot_after"].abs().sum(dim=-1) > 0
                    pb_l = pb_t.tolist()
                    pa_l = pa_t.tolist()
                    for ei in range(int(b["slot_before"].shape[0])):
                        strata.setdefault((bool(pb_l[ei]), bool(pa_l[ei])), []).append((b_idx, ei))
                new_sb = [b["slot_before"].clone() for b in split_list]
                new_sa = [b["slot_after"].clone() for b in split_list]
                stratum_stats: dict[str, dict[str, int]] = {}
                chg_total: dict[str, int] = {lbl: 0 for lbl in chg_labels}
                chg_shuffled: dict[str, int] = {lbl: 0 for lbl in chg_labels}
                total_entities = 0
                total_shuffled = 0
                total_fixed_points = 0
                cross_scene_assignments = 0
                same_scene_assignments = 0
                changed_feature_entities = 0
                single_scene_strata = 0
                for skey, coords in strata.items():
                    n_s = len(coords)
                    total_entities += n_s
                    scenes_in_s = sorted({b_i for b_i, _ in coords})
                    if len(scenes_in_s) <= 1:
                        single_scene_strata += 1
                    if n_s >= 2:
                        # Group by scene so rotating by the max scene block size maximizes cross-scene
                        # replacement (strictly 100% cross-scene whenever max_block <= n_s // 2; P1-R3-09).
                        by_scene: dict[int, list[tuple[int, int]]] = {}
                        for coord in coords:
                            by_scene.setdefault(coord[0], []).append(coord)
                        scene_keys = list(by_scene.keys())
                        shuf_rng.shuffle(scene_keys)
                        order: list[tuple[int, int]] = []
                        max_block = 0
                        for sc in scene_keys:
                            blk = list(by_scene[sc])
                            shuf_rng.shuffle(blk)
                            max_block = max(max_block, len(blk))
                            order.extend(blk)
                        shift = max_block if (len(scene_keys) >= 2 and max_block < n_s) else shuf_rng.randint(1, n_s - 1)
                        sc_cross = 0
                        sc_same = 0
                        for pos_k, (dst_b, dst_e) in enumerate(order):
                            src_b, src_e = order[(pos_k + shift) % n_s]
                            new_sb[dst_b][dst_e] = split_list[src_b]["slot_before"][src_e]
                            new_sa[dst_b][dst_e] = split_list[src_b]["slot_after"][src_e]
                            if src_b != dst_b:
                                sc_cross += 1
                                cross_scene_assignments += 1
                            else:
                                sc_same += 1
                                same_scene_assignments += 1
                            diff_b = float((new_sb[dst_b][dst_e] - split_list[dst_b]["slot_before"][dst_e]).abs().max().item())
                            diff_a = float((new_sa[dst_b][dst_e] - split_list[dst_b]["slot_after"][dst_e]).abs().max().item())
                            if max(diff_b, diff_a) > 1e-6:
                                changed_feature_entities += 1
                            c_lbl = chg_labels[int(split_list[dst_b]["y_change"][dst_e].item())]
                            chg_total[c_lbl] = chg_total.get(c_lbl, 0) + 1
                            chg_shuffled[c_lbl] = chg_shuffled.get(c_lbl, 0) + 1
                        total_shuffled += n_s
                        stratum_stats[f"pb{int(skey[0])}_pa{int(skey[1])}"] = {
                            "total": n_s,
                            "shuffled": n_s,
                            "fixed_points": 0,
                            "cross_scene": sc_cross,
                            "same_scene": sc_same,
                        }
                    else:
                        for dst_b, dst_e in coords:
                            c_lbl = chg_labels[int(split_list[dst_b]["y_change"][dst_e].item())]
                            chg_total[c_lbl] = chg_total.get(c_lbl, 0) + 1
                        total_fixed_points += n_s
                        same_scene_assignments += n_s
                        stratum_stats[f"pb{int(skey[0])}_pa{int(skey[1])}"] = {
                            "total": n_s,
                            "shuffled": 0,
                            "fixed_points": n_s,
                            "cross_scene": 0,
                            "same_scene": n_s,
                        }
                for b_idx in range(len(out_list)):
                    out_list[b_idx]["slot_before"] = new_sb[b_idx]
                    out_list[b_idx]["slot_after"] = new_sa[b_idx]
                shuf_audit = {
                    "total_entities": total_entities,
                    "shuffled_entities": total_shuffled,
                    "fixed_points": total_fixed_points,
                    "cross_scene_assignments": cross_scene_assignments,
                    "same_scene_assignments": same_scene_assignments,
                    "single_scene_strata": single_scene_strata,
                    "changed_feature_ratio": round(changed_feature_entities / max(1, total_entities), 4),
                    "strata": stratum_stats,
                    "per_change_coverage": {
                        lbl: {
                            "total": chg_total[lbl],
                            "shuffled": chg_shuffled[lbl],
                            "coverage": round(chg_shuffled[lbl] / max(1, chg_total[lbl]), 4),
                        }
                        for lbl in chg_labels
                    },
                }
            for out_b in out_list:
                if zero_vision or mask_only:
                    out_b["slot_before"] = torch.zeros_like(out_b["slot_before"])
                    out_b["slot_after"] = torch.zeros_like(out_b["slot_after"])
                if presence_only:
                    pb_t = out_b.get("present_before")
                    pa_t = out_b.get("present_after")
                    pres_b = (
                        pb_t.unsqueeze(-1).to(out_b["slot_before"].dtype)
                        if pb_t is not None
                        else (out_b["slot_before"].abs().sum(dim=-1, keepdim=True) > 0).to(out_b["slot_before"].dtype)
                    )
                    pres_a = (
                        pa_t.unsqueeze(-1).to(out_b["slot_after"].dtype)
                        if pa_t is not None
                        else (out_b["slot_after"].abs().sum(dim=-1, keepdim=True) > 0).to(out_b["slot_after"].dtype)
                    )
                    sb = torch.zeros_like(out_b["slot_before"])
                    sa = torch.zeros_like(out_b["slot_after"])
                    sb[:, :1] = pres_b
                    sa[:, :1] = pres_a
                    out_b["slot_before"] = sb
                    out_b["slot_after"] = sa
                    out_b["slot_geom"] = torch.zeros_like(out_b["slot_geom"])
                    out_b["pair_dist"] = torch.zeros_like(out_b["pair_dist"])
                    out_b["pair_bbox_geom"] = torch.zeros_like(out_b["pair_bbox_geom"])
                if zero_geom:
                    out_b["slot_geom"] = torch.zeros_like(out_b["slot_geom"])
                    out_b["pair_dist"] = torch.zeros_like(out_b["pair_dist"])
                    out_b["pair_bbox_geom"] = torch.zeros_like(out_b["pair_bbox_geom"])
                    out_b["slot_mask"] = torch.ones_like(out_b["slot_mask"])
                if mask_only:
                    out_b["slot_geom"] = torch.zeros_like(out_b["slot_geom"])
                    out_b["pair_dist"] = torch.zeros_like(out_b["pair_dist"])
                    out_b["pair_bbox_geom"] = torch.zeros_like(out_b["pair_bbox_geom"])
            return out_list, shuf_audit

        tr_eff, tr_shuf_audit = _apply_split_transform(tr_list)
        ev_eff, ev_shuf_audit = _apply_split_transform(ev_list)
        shuf_report = {"train": tr_shuf_audit, "eval": ev_shuf_audit} if shuffle_vision else None
        all_g = torch.cat([b["slot_geom"] for b in tr_eff], dim=0)
        head_module.geom_mean.copy_(all_g.mean(dim=0).to(device))
        head_module.geom_std.copy_(all_g.std(dim=0, unbiased=False).clamp_min(1e-3).to(device))

        torch.manual_seed(seed)
        rng_v = random.Random(seed)
        opt_v = torch.optim.AdamW(head_module.parameters(), lr=lr, weight_decay=1e-3)
        head_module.train()
        hist_v: list[float] = []
        for _ in range(max(1, int(epochs))):
            order = list(range(len(tr_eff)))
            rng_v.shuffle(order)
            ep_loss = 0.0
            for idx in order:
                opt_v.zero_grad(set_to_none=True)
                loss, _ = head_module.compute_loss(tr_eff[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head_module.parameters(), 1.0)
                opt_v.step()
                ep_loss += float(loss.detach().cpu().item())
            hist_v.append(round(ep_loss / max(1, len(order)), 4))

        head_module.eval()
        y_true_v: dict[str, list[int]] = {k: [] for k in ("change", "type", "relation", "rel_pos")}
        y_pred_v: dict[str, list[int]] = {k: [] for k in ("change", "type", "relation", "rel_pos")}
        attr_tp_v = [0, 0]
        attr_fp_v = [0, 0]
        attr_fn_v = [0, 0]
        with torch.no_grad():
            for b in ev_eff:
                pred = head_module.predict_deterministic(b)
                for head in ("change", "type", "relation", "rel_pos"):
                    gt = b["y_" + head].tolist()
                    pr = pred[head + "_ids"]
                    for g_i, p_i in zip(gt, pr):
                        if g_i >= 0:
                            y_true_v[head].append(int(g_i))
                            y_pred_v[head].append(int(p_i))
                if b["y_attrs"].shape[0] > 0:
                    gt_a = b["y_attrs"].tolist()
                    for row_i, (gt_c, gt_s) in enumerate(gt_a):
                        for a_i, (g_val, p_val) in enumerate(
                            ((gt_c > 0.5, pred["attrs_contact"][row_i]), (gt_s > 0.5, pred["attrs_support"][row_i]))
                        ):
                            if p_val and g_val:
                                attr_tp_v[a_i] += 1
                            elif p_val and not g_val:
                                attr_fp_v[a_i] += 1
                            elif (not p_val) and g_val:
                                attr_fn_v[a_i] += 1

        hm: dict[str, dict[str, float]] = {}
        f1s: list[float] = []
        for head in ("change", "type", "relation", "rel_pos"):
            acc, mf1 = _macro_f1(y_true_v[head], y_pred_v[head], len(head_module.label_maps[head]))
            hm[head] = {"accuracy": acc, "macro_f1": mf1, "support": len(y_true_v[head])}
            if y_true_v[head]:
                f1s.append(mf1)
        attrs_support = sum(int(b["y_attrs"].shape[0]) for b in ev_eff)
        af1 = [
            round((2.0 * attr_tp_v[i]) / max(1, 2 * attr_tp_v[i] + attr_fp_v[i] + attr_fn_v[i]), 4)
            for i in range(2)
        ]
        am = round(sum(af1) / 2.0, 4)
        hm["attrs"] = {"contact_f1": af1[0], "support_f1": af1[1], "macro_f1": am, "support": attrs_support}
        if attrs_support > 0:
            f1s.append(am)
        return hist_v, hm, round(sum(f1s) / max(1, len(f1s)), 4), shuf_report

    loss_hist, head_metrics, full_mean_f1, _ = _train_and_eval_variant(
        brain.wsv_heads, train_batches, eval_batches, zero_vision=False, zero_geom=False
    )

    # Counterfactual ablations starting from the EXACT SAME initial weights (init_sd).
    def _clone_fresh_heads() -> WSVFiveHeadModule:
        m = WSVFiveHeadModule(
            brain.wsv_heads.feat_dim,
            type_labels=brain.wsv_heads.label_maps["type"],
            change_labels=brain.wsv_heads.label_maps["change"],
            relation_labels=brain.wsv_heads.label_maps["relation"],
            rel_pos_labels=brain.wsv_heads.label_maps["rel_pos"],
            hidden=int(brain.wsv_heads.hidden),
            dropout=0.1,
        ).to(device)
        m.load_state_dict({k: v.to(device) for k, v in init_sd.items()}, strict=True)
        return m

    _, geom_only_heads, geom_only_f1, _ = _train_and_eval_variant(
        _clone_fresh_heads(), train_batches, eval_batches, zero_vision=True, zero_geom=False
    )
    _, vision_only_heads, vision_only_f1, _ = _train_and_eval_variant(
        _clone_fresh_heads(), train_batches, eval_batches, zero_vision=False, zero_geom=True
    )
    _, mask_only_heads, mask_only_f1, _ = _train_and_eval_variant(
        _clone_fresh_heads(), train_batches, eval_batches, mask_only=True
    )
    _, presence_only_heads, presence_only_f1, _ = _train_and_eval_variant(
        _clone_fresh_heads(), train_batches, eval_batches, presence_only=True
    )
    _, shuffled_vision_heads, shuffled_vision_f1, shuffled_vision_audit = _train_and_eval_variant(
        _clone_fresh_heads(), train_batches, eval_batches, shuffle_vision=True
    )

    save_wsv_heads(
        brain.wsv_heads,
        out_dir / "wsv_heads",
        metadata={"visual_frontend": brain.visual_frontend.name, "train_pairs": len(train_batches), "eval_pairs": len(eval_batches)},
    )
    return {
        "train_pairs": len(train_batches),
        "eval_pairs": len(eval_batches),
        "train_pair_ids": train_pair_ids,
        "eval_pair_ids": eval_pair_ids,
        "input_split_audit": input_split_audit,
        "init_weights_sha256": init_weights_sha256,
        "epochs": epochs,
        "feature_extract_sec": extract_sec,
        "initial_train_loss": loss_hist[0],
        "final_train_loss": loss_hist[-1],
        "heads": head_metrics,
        "five_head_mean_macro_f1": full_mean_f1,
        "counterfactual_ablations": {
            "geom_only_zero_vision": {"five_head_mean_macro_f1": geom_only_f1, "heads": geom_only_heads},
            "vision_only_zero_geom": {"five_head_mean_macro_f1": vision_only_f1, "heads": vision_only_heads},
            "mask_only_zero_vision_and_geom": {"five_head_mean_macro_f1": mask_only_f1, "heads": mask_only_heads},
            "presence_only_before_after": {"five_head_mean_macro_f1": presence_only_f1, "heads": presence_only_heads},
            "shuffled_vision_real_geom": {
                "five_head_mean_macro_f1": shuffled_vision_f1,
                "heads": shuffled_vision_heads,
                "derangement_audit": shuffled_vision_audit,
            },
        },
    }


def run_mvp3_t6_hard_occlusion_replay(
    brain: Adhara31WorldBrain,
    *,
    horizons: list[int],
    n_entities: int = 20,
) -> dict[str, Any]:
    """Compare stateless WSV, neural-only key writes, and Adhara3.1 deterministic entity_slot_map."""
    assert brain.srg.episodic_memory is not None
    mem = brain.srg.episodic_memory
    mem.clear_writable()

    ground_truth: dict[str, str] = {}
    neural_only_collisions = 0
    neural_seen_keys: list[tuple[str, torch.Tensor]] = []

    # Step 0: place 20 entities with identical syntactic template into distinct containers
    # and run a real neural-only bank clone in parallel for true apples-to-apples replay.
    import copy

    neural_only_bank = copy.deepcopy(mem)
    with torch.no_grad():
        neural_only_bank.write_gate.bias.fill_(5.0)
    neural_only_overwrites = 0
    neural_only_cross_entity_overwrites = 0
    neural_only_writes = 0
    neural_only_successful_writes = 0
    adhara31_writes = 0
    adhara31_successful_writes = 0
    neural_slot_truth: dict[int, str] = {}

    init_entities: list[EntityState] = []
    cached_distractor_enc: dict[str, tuple[torch.Tensor, list[int]]] = {}
    for i in range(n_entities):
        eid = f"part_{i:02d}"
        host = f"bin_{i % 5:02d}"
        ground_truth[eid] = host
        ent = EntityState(
            track_id=eid,
            type_label="mug",
            change="displaced",
            bbox_after=(40.0 + i * 2.0, 60.0, 80.0 + i * 2.0, 100.0),
            present_before=True,
            present_after=True,
            occluded=False,
            host_id=host,
        )
        init_entities.append(ent)
        h_seq, span_ids = brain._encode_text_hidden(ent.to_summary_text())
        key = mem.propose_write(h_seq)["key"][0].detach().cpu().float()
        if any(float(torch.dot(F.normalize(key, dim=-1), F.normalize(pk, dim=-1)).item()) >= brain.srg.config.episodic_overwrite_cos_new for _, pk in neural_seen_keys):
            neural_only_collisions += 1
        neural_seen_keys.append((eid, key))
        n_res = neural_only_bank.commit_turn(h_seq, span_ids, allow_write=True)
        neural_only_writes += 1
        if n_res.get("wrote"):
            neural_only_successful_writes += 1
        if n_res.get("overwrote"):
            neural_only_overwrites += 1
        n_sid = int(n_res.get("slot_id", -1))
        if n_sid >= 0:
            prev_owner = neural_slot_truth.get(n_sid)
            if prev_owner is not None and prev_owner != eid:
                neural_only_cross_entity_overwrites += 1
            neural_slot_truth[n_sid] = eid

    pkt0 = WorldStatePacket(
        frame_ts_ms=1000,
        visual_frontend=brain.visual_frontend.name,
        entities=init_entities,
        horizon_margin_mm=12.0,
    )
    # Count cross-entity evictions across ALL phases with symmetric write counts (P1-R3-08).
    reg_tick = brain.step_world_tick(pkt0, commit_visible_entities=True, steps_override=2)
    adhara31_writes += len(init_entities)
    adhara31_successful_writes += int(reg_tick.committed_entities)
    actual_cross_entity_overwrites = int(reg_tick.cross_entity_overwrites)

    # Pre-encode natural query hidden states once for real neural_only_bank.retrieve() Recall@1/@4.
    query_cache: dict[str, tuple[torch.Tensor, list[int]]] = {}
    for eid in ground_truth:
        query_cache[eid] = brain._encode_text_hidden(f"entity={eid} where is {eid} host")

    # Stream ALL max(horizons) occlusion frames with real memory commits on every single frame!
    max_h = max(horizons)
    horizon_results: dict[str, Any] = {}
    t_lookup: list[float] = []
    frames_executed = 0

    for frame_idx in range(1, max_h + 1):
        d_id = f"distractor_{frame_idx % 8}"
        d_ent = EntityState(
            track_id=d_id,
            type_label="book",
            change="displaced",
            bbox_after=(10.0, 10.0, 40.0, 40.0),
            present_after=True,
            occluded=False,
        )
        d_summary = d_ent.to_summary_text()
        if d_summary not in cached_distractor_enc:
            cached_distractor_enc[d_summary] = brain._encode_text_hidden(d_summary)
        d_h, d_span = cached_distractor_enc[d_summary]

        # Authoritative symmetric overwrite accounting from every single commit return dict!
        e_res = mem.commit_entity_state(d_id, d_h, d_span, beta=1.0)
        adhara31_writes += 1
        if e_res.get("wrote"):
            adhara31_successful_writes += 1
        if e_res.get("cross_entity_overwrite"):
            actual_cross_entity_overwrites += 1
        n_res = neural_only_bank.commit_turn(d_h, d_span, allow_write=True)
        neural_only_writes += 1
        if n_res.get("wrote"):
            neural_only_successful_writes += 1
        if n_res.get("overwrote"):
            neural_only_overwrites += 1
        n_sid = int(n_res.get("slot_id", -1))
        if n_sid >= 0:
            prev_owner = neural_slot_truth.get(n_sid)
            if prev_owner is not None and prev_owner != d_id:
                neural_only_cross_entity_overwrites += 1
            neural_slot_truth[n_sid] = d_id
        frames_executed += 1

        if frame_idx in horizons:
            occ_batch = [d_ent] + [
                EntityState(
                    track_id=eid,
                    type_label="mug",
                    change="disappeared",
                    present_before=False,
                    present_after=False,
                    occluded=True,
                    host_id=None,
                )
                for eid in ground_truth
            ]
            pkt_f = WorldStatePacket(
                frame_ts_ms=1000 + frame_idx * 50,
                visual_frontend=brain.visual_frontend.name,
                entities=occ_batch,
                horizon_margin_mm=10.0,
            )
            # P1-R3-08: distractor d_id was already committed above; disable duplicate commit on checkpoint
            # tick so Neural-only and Adhara3.1 execute strictly symmetric write counts (520 == 520)!
            chk_tick = brain.step_world_tick(pkt_f, commit_visible_entities=False, steps_override=1)
            actual_cross_entity_overwrites += int(chk_tick.cross_entity_overwrites)

            # Evaluate all four distinct metrics genuinely:
            # (1) Stateless WSV, (2) Neural-only storage survival upper bound,
            # (3) Real neural_only_bank.retrieve() Recall@1 and Recall@4,
            # (4) Deterministic Adhara3.1 entity_slot_map Recall@1.
            stateless_by_id = {e.track_id: e for e in pkt_f.entities}
            stateless_hits = sum(
                1 for eid, host in ground_truth.items()
                if stateless_by_id[eid].present_after and stateless_by_id[eid].host_id == host
            )
            neural_decoded_spans = [brain.tokenizer.decode(sp) for sp in neural_only_bank.slot_spans.values()]
            neural_survival_hits = sum(
                1 for eid, host in ground_truth.items()
                if any((eid in txt and f"host={host}" in txt) for txt in neural_decoded_spans)
            )
            neural_pure_r1_hits = 0
            neural_r1_hits = 0
            neural_r4_hits = 0
            adhara_hits = 0
            for eid, expected_host in ground_truth.items():
                q_h, q_ids = query_cache[eid]
                # Standalone top_k=1 pure-neural (no lexical IDF) AND standalone top_k=1 hybrid + top_k=4 hybrid (P1-R3-08).
                n_pure1 = neural_only_bank.retrieve(q_h, query_token_ids=None, top_k=1)
                if n_pure1:
                    txt_p1 = brain.tokenizer.decode(n_pure1[0]["token_ids"])
                    if eid in txt_p1 and f"host={expected_host}" in txt_p1:
                        neural_pure_r1_hits += 1
                n_hyb1 = neural_only_bank.retrieve(q_h, query_token_ids=q_ids, top_k=1)
                if n_hyb1:
                    txt_h1 = brain.tokenizer.decode(n_hyb1[0]["token_ids"])
                    if eid in txt_h1 and f"host={expected_host}" in txt_h1:
                        neural_r1_hits += 1
                n_hits = neural_only_bank.retrieve(q_h, query_token_ids=q_ids, top_k=4)
                decoded_n = [brain.tokenizer.decode(h["token_ids"]) for h in n_hits]
                if any((eid in txt and f"host={expected_host}" in txt) for txt in decoded_n):
                    neural_r4_hits += 1

                t0 = time.perf_counter()
                rec = brain.lookup_entity_state(eid)
                t_lookup.append((time.perf_counter() - t0) * 1000.0)
                if rec is not None and eid in rec and f"host={expected_host}" in rec:
                    adhara_hits += 1
            horizon_results[f"frames_{frame_idx}"] = {
                "stateless_wsv_recall": round(stateless_hits / n_entities, 4),
                "neural_only_storage_survival": round(neural_survival_hits / n_entities, 4),
                "neural_only_pure_neural_recall_at_1": round(neural_pure_r1_hits / n_entities, 4),
                "neural_only_retrieve_recall_at_1": round(neural_r1_hits / n_entities, 4),
                "neural_only_retrieve_recall_at_4": round(neural_r4_hits / n_entities, 4),
                "adhara31_dual_track_recall": round(adhara_hits / n_entities, 4),
                "adhara31_hits": f"{adhara_hits}/{n_entities}",
                "gain_pp": round((adhara_hits - stateless_hits) / n_entities * 100.0, 2),
            }

    actual_unique_entities = n_entities + min(8, max_h)
    return {
        "tracked_entities": n_entities,
        "unique_entities_total": actual_unique_entities,
        "writable_capacity_slots": int(mem.n_writable),
        "capacity_regime": "under_capacity_eviction" if int(mem.n_writable) < actual_unique_entities else "over_capacity_retention",
        "neural_write_gate_bias_forced": 5.0,
        "frames_executed": frames_executed,
        "neural_only_write_calls": neural_only_writes,
        "neural_only_successful_writes": neural_only_successful_writes,
        "adhara31_write_calls": adhara31_writes,
        "adhara31_successful_writes": adhara31_successful_writes,
        "identical_template_neural_collisions_without_entity_map": neural_only_collisions,
        "neural_only_actual_overwrites": neural_only_overwrites,
        "neural_only_cross_entity_overwrites": neural_only_cross_entity_overwrites,
        "adhara31_cross_entity_overwrites": actual_cross_entity_overwrites,
        "entity_slot_map_size": len(mem.entity_slot_map),
        "lookup_latency_ms_mean": round(sum(t_lookup) / max(1, len(t_lookup)), 4),
        "horizons": horizon_results,
    }


def run_mvp4_t10_oneshot_visual_prototypes(
    brain: Adhara31WorldBrain,
    *,
    seed: int = 42,
    n_register: int = 8,
    n_unseen: int = 4,
) -> dict[str, Any]:
    """1-shot OOD non-standard part registration & calibrated cosine/margin abstention."""
    assert brain.srg.episodic_memory is not None
    brain.srg.episodic_memory.clear_writable()

    n_total = n_register + n_unseen
    ref_crops: list[tuple[str, str, torch.Tensor]] = []
    query_crops: list[tuple[str, bool, torch.Tensor]] = []

    for i in range(n_total):
        oid = f"ood_part_{i:02d}"
        desc = f"nonstandard_flange_M{i + 3}_titanium"
        col = _PALETTE[i % len(_PALETTE)]
        bg = (0.14, 0.14, 0.16)
        box_ref = [60.0, 60.0, 196.0, 196.0]
        # Distinct geometric layout + pattern per OOD part
        sub_x = 80.0 + (i % 4) * 22.0
        sub_y = 80.0 + (i // 4) * 26.0
        accent = _PALETTE[(i * 5 + 3) % len(_PALETTE)]
        objs_ref = [
            {"bbox": box_ref, "color": col, "pattern": i % 4},
            {"bbox": [sub_x, sub_y, sub_x + 42.0, sub_y + 42.0], "color": accent, "pattern": (i + 2) % 4},
        ]
        # Perturbed novel view (translation + lighting shift + sensor noise)
        dx = ((i % 3) - 1) * 10.0
        dy = (((i + 1) % 3) - 1) * 8.0
        box_q = [box_ref[0] + dx, box_ref[1] + dy, box_ref[2] + dx, box_ref[3] + dy]
        objs_q = [
            {"bbox": box_q, "color": tuple(min(1.0, c * 0.94 + 0.03) for c in col), "pattern": i % 4},
            {"bbox": [sub_x + dx, sub_y + dy, sub_x + dx + 42.0, sub_y + dy + 42.0], "color": accent, "pattern": (i + 2) % 4},
        ]
        img_ref = _render_pattern_image(objs_ref, bg_tint=bg, noise_std=0.01, seed=seed + i * 10)
        img_q = _render_pattern_image(objs_q, bg_tint=(0.18, 0.16, 0.14), noise_std=0.03, seed=seed + i * 10 + 1)
        f_ref = brain.visual_frontend.encode_crop(img_ref, box_ref)
        f_q = brain.visual_frontend.encode_crop(img_q, box_q)
        ref_crops.append((oid, desc, f_ref))
        query_crops.append((oid, i < n_register, f_q))

    # Before 1-shot registration: all queries must abstain
    pre_abstain = sum(1 for _, _, fq in query_crops if brain.identify_object(fq)["abstained"])

    # Calibrate threshold automatically from registered inter-prototype cosine ceiling
    reg_latencies: list[float] = []
    reg_vecs: list[torch.Tensor] = []
    for oid, desc, f_ref in ref_crops[:n_register]:
        r = brain.register_unknown_object(oid, f_ref, desc)
        reg_latencies.append(float(r["latency_ms"]))
        reg_vecs.append(F.normalize(f_ref.detach().cpu().float(), dim=-1))

    # Compute leak-free threshold strictly from centered inter-prototype similarities among REGISTERED parts only
    reg_bank = torch.stack(reg_vecs, dim=0)
    centroid = reg_bank.mean(dim=0, keepdim=True)
    reg_centered = F.normalize(reg_bank - centroid, dim=-1, eps=1e-6)
    reg_offdiag = [
        float(torch.dot(reg_centered[i], reg_centered[j]).item())
        for i in range(len(reg_vecs))
        for j in range(len(reg_vecs))
        if i != j
    ]
    mean_off = sum(reg_offdiag) / max(1, len(reg_offdiag))
    std_off = math.sqrt(sum((x - mean_off) ** 2 for x in reg_offdiag) / max(1, len(reg_offdiag)))
    cal_min_cos = max(0.35, min(0.95, mean_off + 1.5 * std_off))
    cal_min_margin = 0.08

    # Diagnostic same-object vs cross-object centered cosine stats on queries (reported only, never used for threshold)
    same_cos: list[float] = []
    cross_cos: list[float] = []
    for idx, (oid, is_reg, fq) in enumerate(query_crops):
        qn = F.normalize(F.normalize(fq.detach().cpu().float().unsqueeze(0), dim=-1, eps=1e-6) - centroid, dim=-1, eps=1e-6)[0]
        sims = [float(torch.dot(qn, reg_centered[j]).item()) for j in range(len(reg_vecs))]
        if is_reg:
            same_cos.append(sims[idx])
            cross_cos.extend(s for j, s in enumerate(sims) if j != idx)
        else:
            cross_cos.extend(sims)

    max_cross = max(cross_cos) if cross_cos else 0.5
    min_same = min(same_cos) if same_cos else 0.8

    reg_correct = 0
    unseen_abstained = 0
    for oid, is_reg, fq in query_crops:
        m = brain.identify_object(fq, min_cosine=cal_min_cos, min_margin=cal_min_margin, centered=True)
        if is_reg:
            if m["matched"] and m["entity_id"] == oid:
                reg_correct += 1
        else:
            if m["abstained"]:
                unseen_abstained += 1

    return {
        "registered_parts": n_register,
        "unseen_distractors": n_unseen,
        "centered_prototype_space": True,
        "pre_registration_abstention": f"{pre_abstain}/{n_total}",
        "registration_latency_ms_mean": round(sum(reg_latencies) / max(1, len(reg_latencies)), 3),
        "calibrated_min_cosine": round(cal_min_cos, 4),
        "same_object_cosine_min": round(min_same, 4),
        "cross_object_cosine_max": round(max_cross, 4),
        "oneshot_recognition_accuracy": round(reg_correct / max(1, n_register), 4),
        "oneshot_recognition_hits": f"{reg_correct}/{n_register}",
        "unseen_distractor_abstention_rate": round(unseen_abstained / max(1, n_unseen), 4),
        "unseen_distractor_abstentions": f"{unseen_abstained}/{n_unseen}",
    }


def run_mvp5_duplex_safety_and_sse(
    brain: Adhara31WorldBrain,
    device: torch.device,
    *,
    n_safety_trials: int = 10,
    n_bargein_trials: int = 10,
) -> dict[str, Any]:
    """Verify 0.0 step-0 bridge drift, <=80 ms YIELD safety & barge-in latency, and live SSE growth."""
    # 1. Exact step-0 zero-shock check of WorldStateFrameBridge
    dev = brain.srg.tok_emb.weight.device
    u_t = torch.tensor([[12, 18, 24]], device=dev, dtype=torch.long)
    a_t = torch.tensor([[0, 15, 22]], device=dev, dtype=torch.long)
    wsv_nonzero = torch.ones((1, 3, brain.world_state_dim), device=dev, dtype=brain.srg.tok_emb.weight.dtype)
    with torch.no_grad():
        o_base = brain.srg.forward_duplex(u_t, a_t, update_stats=False)
        o_wsv = brain.srg.forward_duplex(u_t, a_t, world_state_frames=wsv_nonzero, update_stats=False)
        step0_logit_drift = float((o_base["logits"] - o_wsv["logits"]).abs().max().item())
        step0_ctrl_drift = float((o_base["control_logits"] - o_wsv["control_logits"]).abs().max().item())

    # 2. Safety 1 mm abstention & human barge-in YIELD latency
    safety_lat: list[float] = []
    bargein_lat: list[float] = []
    safety_yield_ok = 0
    bargein_yield_ok = 0

    for i in range(n_safety_trials):
        brain.reset_session()
        # Put session into active SPEAK state
        brain.duplex_session.step(action_override=DuplexAction.SPEAK)
        hz = brain.horizon_guard.evaluate_step(clearance_mm=0.8, action_delta_mm=(0.2, 0.0, 0.0))
        pkt = WorldStatePacket(
            frame_ts_ms=2000 + i * 80,
            visual_frontend=brain.visual_frontend.name,
            horizon_margin_mm=hz["margin_mm"],
            collapse_risk=hz["collapse_risk"],
            abstention_triggered=hz["abstention_triggered"],
            abstention_reason=hz["abstention_reason"],
        )
        _sync_cuda(device)
        ts0 = time.perf_counter()
        res = brain.step_world_tick(pkt, commit_visible_entities=False)
        _sync_cuda(device)
        safety_lat.append((time.perf_counter() - ts0) * 1000.0)
        if res.duplex.action == DuplexAction.YIELD and res.duplex.abort_tts and res.safe_hold:
            safety_yield_ok += 1

    for i in range(n_bargein_trials):
        brain.reset_session()
        brain.duplex_session.step(action_override=DuplexAction.SPEAK)
        pkt = WorldStatePacket(
            frame_ts_ms=5000 + i * 80,
            visual_frontend=brain.visual_frontend.name,
            horizon_margin_mm=12.0,
            collapse_risk=0.02,
            abstention_triggered=False,
        )
        _sync_cuda(device)
        tb0 = time.perf_counter()
        res = brain.step_world_tick(pkt, user_text="stop", force_interrupt=True, commit_visible_entities=False)
        _sync_cuda(device)
        bargein_lat.append((time.perf_counter() - tb0) * 1000.0)
        if res.duplex.action == DuplexAction.YIELD and res.duplex.abort_tts:
            bargein_yield_ok += 1

    all_yield_lat = safety_lat + bargein_lat

    # 3. Live zero-shock SSE page split on System-1 PagedUnitPool (pure CE, update_stats=False, + no-split negative control)
    probe_ids = torch.tensor(
        [[BOS_ID, *brain.tokenizer.encode("Workstation safety rule: stop if clearance falls below 1 mm.", allow_special=False)[:48]]],
        device=dev,
        dtype=torch.long,
    )
    brain.srg.eval()
    with torch.no_grad():
        o_before = brain.srg(probe_ids[:, :-1], targets=probe_ids[:, 1:], update_stats=False, record_trace=True)
        o_repeat = brain.srg(probe_ids[:, :-1], targets=probe_ids[:, 1:], update_stats=False)
        loss_before = float(o_before["ce_loss"].item())
        neg_ctrl_delta = abs(float(o_repeat["ce_loss"].item()) - loss_before)
        pages_before = brain.srg.unit_pool.num_pages
        active_k_before = int(o_before["trace"]["unit_tensor"].shape[-1])
        can_grow = brain.srg.unit_pool.num_pages < brain.srg.config.max_pages
        split_info = brain.srg.unit_pool.grow_page() if can_grow else {"grown": False, "split_count": 0}
        pages_after = brain.srg.unit_pool.num_pages
        o_after = brain.srg(probe_ids[:, :-1], targets=probe_ids[:, 1:], update_stats=False, record_trace=True)
        loss_after = float(o_after["ce_loss"].item())
        active_k_after = int(o_after["trace"]["unit_tensor"].shape[-1])
        ppl_before = math.exp(min(20.0, loss_before))
        ppl_after = math.exp(min(20.0, loss_after))

    return {
        "world_state_bridge_step0_logit_drift": step0_logit_drift,
        "world_state_bridge_step0_control_drift": step0_ctrl_drift,
        "evaluation_protocol": "deterministic_reflex_and_override_wiring_latency",
        "safety_1mm_yield_rate": f"{safety_yield_ok}/{n_safety_trials}",
        "bargein_yield_rate": f"{bargein_yield_ok}/{n_bargein_trials}",
        "safety_reflex_ms_p50": _percentile(safety_lat, 50.0),
        "safety_reflex_ms_p95": _percentile(safety_lat, 95.0),
        "safety_reflex_ms_p99": _percentile(safety_lat, 99.0),
        "bargein_override_ms_p50": _percentile(bargein_lat, 50.0),
        "bargein_override_ms_p95": _percentile(bargein_lat, 95.0),
        "bargein_override_ms_p99": _percentile(bargein_lat, 99.0),
        "yield_tick_ms_p50": _percentile(all_yield_lat, 50.0),
        "yield_tick_ms_p95": _percentile(all_yield_lat, 95.0),
        "yield_tick_ms_p99": _percentile(all_yield_lat, 99.0),
        "within_80ms_budget_p95": _percentile(bargein_lat, 95.0) <= 80.0 and _percentile(safety_lat, 95.0) <= 80.0,
        "sse_growth": {
            "grown": bool(split_info.get("grown", can_grow and pages_after > pages_before)),
            "pages_before": pages_before,
            "pages_after": pages_after,
            "split_count": int(split_info.get("split_count", 0)),
            "active_top_k_constant": active_k_before == active_k_after,
            "no_split_neg_ctrl_delta_ce": round(neg_ctrl_delta, 8),
            "probe_nll_before": round(loss_before, 6),
            "probe_nll_after": round(loss_after, 6),
            "delta_nll_abs": round(abs(loss_after - loss_before), 6),
            "delta_ppl_abs": round(abs(ppl_after - ppl_before), 6),
        },
    }


def _format_markdown(report: dict[str, Any]) -> str:
    m1 = report["mvp1_footprint_and_determinism"]
    m2 = report["mvp2_jepa_wsv_heads"]
    m3 = report["mvp3_t6_hard_occlusion_replay"]
    m4 = report["mvp4_t10_oneshot_visual_prototypes"]
    m5 = report["mvp5_duplex_safety_and_sse"]

    lines = [
        "# Adhara3.1 (StarLife-WSV + JEPA + Adhara-SRG) MVP Verification Report",
        "",
        f"- **Device / Dtype**: `{report['device']}` (`{report['dtype']}`)",
        f"- **System 0 Visual Frontend**: `{m1['visual_frontend']}` (`feat_dim={m1['visual_feat_dim']}`)",
        f"- **System 1 SRG Backbone**: `{m1['srg_preset']}` (`{m1['params']['srg_system1']:,}` params)",
        f"- **Total Stack VRAM Peak**: `{m1['vram']['peak_gib']:.3f} GiB` (`{m1['vram']['peak_mib']:.1f} MiB`)",
        f"- **System 0 Zero-Variance Determinism**: `{m1['zero_variance_verified']}` (max repeat diff `{m1['max_repeat_feature_diff']}`)",
        "",
        "## Summary Matrix",
        "",
        "| Suite | Key Metric | Measured Result |",
        "|---|---|---|",
        f"| **MVP-1 Footprint** | Full-stack Peak VRAM / System-0 Pair Latency / Horizon Rate | `{m1['vram']['peak_gib']:.3f} GiB` / `{m1['system0_pair_ms_median']} ms` / `{m1['horizon_max_hz']} Hz` |",
        f"| **MVP-2 WSV 5 Heads** | 5-Head Mean Macro-F1 (`{m2['train_pairs']} train / {m2['eval_pairs']} eval`) | `{m2['five_head_mean_macro_f1'] * 100:.2f}%` (Change `{m2['heads']['change']['macro_f1']*100:.1f}%`, Type `{m2['heads']['type']['macro_f1']*100:.1f}%`, Rel `{m2['heads']['relation']['macro_f1']*100:.1f}%`) |",
        f"| **MVP-3 T6-Hard Occlusion** | Long-Occlusion Recall (`{m3['tracked_entities']}` identical-template entities) | Stateless `0.0%` vs **Adhara3.1 `{list(m3['horizons'].values())[-1]['adhara31_dual_track_recall']*100:.1f}%`** (`{m3['adhara31_cross_entity_overwrites']}` cross-entity overwrites; neural-only R@1: `{list(m3['horizons'].values())[-1]['neural_only_retrieve_recall_at_1']*100:.1f}%`, cross-entity overwrites: `{m3['neural_only_cross_entity_overwrites']}`, total overwrites: `{m3['neural_only_actual_overwrites']}`) |",
        f"| **MVP-4 T10 1-Shot OOD** | 1-Shot Visual Prototype Recognition / Unseen Abstention | `{m4['oneshot_recognition_hits']}` (`{m4['oneshot_recognition_accuracy']*100:.1f}%`) / `{m4['unseen_distractor_abstentions']}` (`{m4['unseen_distractor_abstention_rate']*100:.1f}%`), reg `{m4['registration_latency_ms_mean']} ms` |",
        f"| **MVP-5 Duplex + SSE** | 1 mm Safety & Barge-in `YIELD` P95 / Live SSE `|ΔNLL|` | Safety `{m5['safety_1mm_yield_rate']}`, Barge-in `{m5['bargein_yield_rate']}`, P95 `{m5['yield_tick_ms_p95']} ms` / SSE `{m5['sse_growth']['pages_before']}→{m5['sse_growth']['pages_after']}`p `|ΔNLL|={m5['sse_growth']['delta_nll_abs']}` |",
        "",
    ]
    return "\n".join(lines)


def _write_sha256_manifest(out_dir: Path) -> None:
    entries: dict[str, str] = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "sha256_manifest.json":
            rel = p.relative_to(out_dir).as_posix()
            entries[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    (out_dir / "sha256_manifest.json").write_text(
        json.dumps(entries, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Adhara3.1 (WSV + JEPA + SRG) end-to-end MVP benchmark suite")
    p.add_argument("--frontend", choices=("synthetic", "vjepa2"), default="synthetic")
    p.add_argument("--vjepa-model", default="facebook/vjepa2-vitl-fpc64-256")
    p.add_argument("--vjepa-mode", choices=("roi_pool", "crop", "hybrid"), default="roi_pool")
    p.add_argument("--srg-checkpoint", type=Path, default=None, help="Optional pretrained Adhara-SRG checkpoint dir")
    p.add_argument("--srg-preset", default="tiny", help="Preset if --srg-checkpoint is not given")
    p.add_argument("--wsv-manifest", type=Path, default=None, help="Optional WorldForge/WSV manifest.jsonl")
    p.add_argument("--allow-gt-change-mask", action="store_true", help="Legacy diagnostic only: null boxes from GT change label")
    p.add_argument("--wsv-max-pairs", type=int, default=0)
    p.add_argument("--wsv-epochs", type=int, default=20)
    p.add_argument("--wsv-lr", type=float, default=5e-4)
    p.add_argument("--wsv-hidden", type=int, default=256)
    p.add_argument("--occlusion-horizons", default="50,200,500")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=Path("work/adhara31_mvp"))
    return p


def run_mvp(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if args.dtype == "bf16" and (device.type != "cuda" or torch.cuda.is_bf16_supported()):
        torch_dtype = torch.bfloat16
    elif args.dtype == "fp16" and device.type == "cuda":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load System 0b frozen visual frontend
    if args.frontend == "vjepa2":
        frontend: Any = VJEPA2VisualFrontend(
            args.vjepa_model,
            device=device,
            dtype=torch_dtype,
            mode=args.vjepa_mode,
        )
    else:
        frontend = DeterministicPatchFrontend(feat_dim=64, seed=args.seed).to(device)

    # 2. Load WSV pair dataset (real manifest or procedural scenes)
    if args.wsv_manifest is not None:
        pairs, type_labels = _load_manifest_pairs(
            Path(args.wsv_manifest),
            max_pairs=args.wsv_max_pairs,
            mask_from_gt_change=bool(getattr(args, "allow_gt_change_mask", False)),
        )
        wsv_source = str(args.wsv_manifest)
    else:
        pairs = _generate_procedural_wsv_pairs(num_pairs=32, seed=args.seed)
        type_labels = list(DEFAULT_TYPE_LABELS)
        wsv_source = "procedural_32_pairs"

    # 3. Load or construct System 1 (Adhara-SRG)
    if args.srg_checkpoint is not None:
        srg, tok = AdharaSRG.load_checkpoint(args.srg_checkpoint, device=device)
        if device.type == "cuda" and torch_dtype in (torch.bfloat16, torch.float16):
            srg.to(dtype=torch_dtype)
    else:
        tok = ByteBPETokenizer()
        cfg = SRGConfig.from_preset(
            args.srg_preset,
            episodic_memory_enabled=True,
            duplex_enabled=True,
            duplex_world_state_dim=32,
        )
        if args.srg_preset == "tiny":
            cfg = SRGConfig.from_preset(
                "tiny",
                vocab_size=tok.vocab_size,
                episodic_memory_enabled=True,
                episodic_slots=128,
                episodic_writable_slots=64,
                duplex_enabled=True,
                duplex_world_state_dim=32,
            )
        srg = AdharaSRG(cfg).to(device=device, dtype=torch_dtype if device.type == "cuda" else torch.float32)

    if srg.episodic_memory is None:
        srg.enable_episodic_memory()
    if srg.duplex is None or srg.duplex.world_state_bridge is None:
        srg.enable_duplex(tick_ms=80, world_state_dim=32)

    wsv_heads = WSVFiveHeadModule(
        frontend.feat_dim,
        type_labels=type_labels,
        change_labels=DEFAULT_CHANGE_LABELS,
        relation_labels=DEFAULT_RELATION_LABELS,
        rel_pos_labels=DEFAULT_REL_POS_LABELS,
        hidden=int(args.wsv_hidden),
        dropout=0.1,
    ).to(device)
    horizon_guard = HorizonSafetyGuard(safety_margin_mm=1.0).to(device)

    brain = Adhara31WorldBrain(
        srg_model=srg,
        tokenizer=tok,
        visual_frontend=frontend,
        wsv_heads=wsv_heads,
        horizon_guard=horizon_guard,
        world_state_dim=32,
        tick_ms=80,
    )

    horizons = [int(x.strip()) for x in str(args.occlusion_horizons).split(",") if x.strip()]
    m1 = run_mvp1_footprint_and_determinism(brain, pairs[0], device)
    m2 = run_mvp2_jepa_wsv_heads(brain, pairs, epochs=args.wsv_epochs, lr=args.wsv_lr, device=device, seed=args.seed, out_dir=out_dir)
    m3 = run_mvp3_t6_hard_occlusion_replay(brain, horizons=horizons, n_entities=20)
    m4 = run_mvp4_t10_oneshot_visual_prototypes(brain, seed=args.seed)
    m5 = run_mvp5_duplex_safety_and_sse(brain, device)

    report = {
        "system": "Adhara3.1 (StarLife-WSV + JEPA + Adhara-SRG)",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "dtype": str(torch_dtype).replace("torch.", ""),
        "wsv_source": wsv_source,
        "allow_gt_change_mask": bool(getattr(args, "allow_gt_change_mask", False)),
        "seed": int(args.seed),
        "mvp1_footprint_and_determinism": m1,
        "mvp2_jepa_wsv_heads": m2,
        "mvp3_t6_hard_occlusion_replay": m3,
        "mvp4_t10_oneshot_visual_prototypes": m4,
        "mvp5_duplex_safety_and_sse": m5,
    }

    (out_dir / "mvp_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "mvp_report.md").write_text(_format_markdown(report), encoding="utf-8")
    _write_sha256_manifest(out_dir)
    print(_format_markdown(report), flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_mvp(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
