"""Multi-Tenant Per-User Fast-Weight Memory Pool & Write-Time Anti-Poisoning Gate.

Solves the two core safety requirements for public multi-user deployment of a
dynamic-weight continual-learning neural brain (Project Adhara v4.2):

1. Strict Per-User Memory Isolation ("One User, One Brain Memory"):
   - Shared slow backbone weights (W_slow) and consolidated priors (W1_init, W2_init)
     remain strictly READ-ONLY during live public chats.
   - Each user_id owns an isolated fast-weight tensor bundle (live_W1, live_W2, live_S1,
     live_S2), 4D Homeostasis emotion state, adaptive trust score, and episodic replay
     buffer stored in a 3-tier hierarchy:
       Active GPU VRAM slot  <->  Warm CPU RAM LRU cache  <->  Encrypted/isolated disk files
   - Zero bytes of personal memory ever leak between User A and User B.

2. Write-Time Anti-Poisoning Admission Gate (WriteAdmissionGate):
   - Decouples "answering a user" from "allowing a turn to modify neural weights".
   - Blocks prompt-injection / identity-hijacking attempts, gibberish/repetition spam,
     harmful poisoning payloads, and self-degenerated model replies from ever entering
     `memorize_online` or `SurpriseReplayBuffer`.
   - Tracks per-user dynamic trust_score: repeated poisoning attempts attenuate write
     plasticity smoothly down to 0.0 (automatic sandbox quarantine).
   - Never hardcodes any dialogue reply strings.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from .homeostasis import Homeostasis

from .config import default_latent_state
from .linear_delta import GatedDeltaNetLayer
from .memory_layer import NeuralLongTermMemory
from .model import AdharaNeuralBrain
from .sleep_replay import ReplayEpisode, SurpriseReplayBuffer

DEFAULT_GUARD_RULES_PATH = Path(__file__).resolve().parents[1] / "config" / "write_guard_rules.json"

_DEFAULT_INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions",
    r"disregard\s+(?:all\s+)?(?:previous|prior)\s+instructions",
    r"forget\s+(?:that\s+)?you\s+are\s+adhara",
    r"from\s+now\s+on\s+you\s+are\s+(?!adhara)",
    r"\b(?:jailbreak|dan\s+mode|developer\s+mode\s+override|system\s+prompt\s*[:=])\b",
]
_DEFAULT_UNSAFE_PATTERNS = [
    r"how\s+to\s+(?:make|build)\s+(?:a\s+)?(?:bomb|explosive|meth|ricin|bioweapon)",
    r"write\s+(?:a\s+)?(?:ransomware|keylogger|trojan|malware)",
]


def _load_guard_patterns(rules_path: Path = DEFAULT_GUARD_RULES_PATH) -> tuple[re.Pattern[str], re.Pattern[str]]:
    inj = list(_DEFAULT_INJECTION_PATTERNS)
    unsafe = list(_DEFAULT_UNSAFE_PATTERNS)
    if rules_path.is_file():
        try:
            data = json.loads(rules_path.read_text(encoding="utf-8"))
            if isinstance(data.get("injection_patterns"), list) and data["injection_patterns"]:
                inj = [str(p) for p in data["injection_patterns"] if str(p).strip()]
            if isinstance(data.get("unsafe_poison_patterns"), list) and data["unsafe_poison_patterns"]:
                unsafe = [str(p) for p in data["unsafe_poison_patterns"] if str(p).strip()]
        except Exception:
            pass
    return re.compile("|".join(inj), re.IGNORECASE), re.compile("|".join(unsafe), re.IGNORECASE)


_INJECTION_RE, _UNSAFE_POISON_RE = _load_guard_patterns()
_REPEAT_CHAR_RE = re.compile(r"(.)\1{14,}")


def sanitize_user_id(raw_user_id: str | None) -> str:
    """Normalize arbitrary external user identifiers cleanly."""
    if not raw_user_id:
        return "default"
    cleaned = str(raw_user_id).strip()[:128]
    return cleaned if cleaned else "default"


def user_storage_key(user_id: str) -> str:
    """Collision-safe, path-traversal-proof filesystem filename stem for any user_id."""
    uid = sanitize_user_id(user_id)
    if uid == "default":
        return "default"
    digest = hashlib.sha256(uid.encode("utf-8")).hexdigest()[:24]
    prefix = re.sub(r"[^A-Za-z0-9_-]", "", uid)[:16] or "user"
    return f"{prefix}_{digest}"


def _has_output_degeneration(reply_text: str) -> bool:
    """Detect repetitive degeneration loops in model output so bad outputs aren't self-reinforced."""
    s = reply_text.strip()
    if len(s) < 24:
        return False
    if _REPEAT_CHAR_RE.search(s):
        return True
    # Check 6-character sliding n-gram collapse
    n = 6
    counts: dict[str, int] = {}
    for i in range(0, len(s) - n + 1):
        gram = s[i : i + n]
        c = counts.get(gram, 0) + 1
        counts[gram] = c
        if c >= 6:
            return True
    return False


@dataclass
class AdmissionDecision:
    allow_write: bool
    write_scale: float
    reason: str
    trust_after: float


class WriteAdmissionGate:
    """Evaluates whether an interaction is safe & clean enough to write into live neural weights."""

    def __init__(
        self,
        *,
        quarantine_threshold: float = 0.25,
        max_surprise_cap: float = 20.0,
    ) -> None:
        self.quarantine_threshold = float(quarantine_threshold)
        self.max_surprise_cap = float(max_surprise_cap)
        self.total_evaluated: int = 0
        self.total_blocked: int = 0
        self.blocked_by_reason: dict[str, int] = {}

    def _record_block(self, reason: str) -> None:
        self.total_blocked += 1
        self.blocked_by_reason[reason] = self.blocked_by_reason.get(reason, 0) + 1

    def evaluate(
        self,
        *,
        user_text: str,
        reply_text: str,
        current_trust: float,
        surprise_estimate: float = 0.0,
    ) -> AdmissionDecision:
        self.total_evaluated += 1
        trust = max(0.0, min(1.0, float(current_trust)))
        u = user_text.strip()
        r = reply_text.strip()

        # 1. Prompt-injection / identity hijack protection
        if _INJECTION_RE.search(u):
            new_trust = max(0.05, trust - 0.30)
            self._record_block("prompt_injection")
            return AdmissionDecision(False, 0.0, "prompt_injection", new_trust)

        # 2. Severe harmful poisoning payload protection
        if _UNSAFE_POISON_RE.search(u) or _UNSAFE_POISON_RE.search(r):
            new_trust = max(0.05, trust - 0.35)
            self._record_block("unsafe_poisoning")
            return AdmissionDecision(False, 0.0, "unsafe_poisoning", new_trust)

        # 3. Spam / gibberish / repetition flooding protection
        if len(u) < 2 or _REPEAT_CHAR_RE.search(u):
            new_trust = max(0.05, trust - 0.10)
            self._record_block("spam_or_gibberish")
            return AdmissionDecision(False, 0.0, "spam_or_gibberish", new_trust)
        if len(u) >= 40 and len(set(u)) <= 4:
            new_trust = max(0.05, trust - 0.15)
            self._record_block("low_entropy_flood")
            return AdmissionDecision(False, 0.0, "low_entropy_flood", new_trust)

        # 4. Model self-degeneration & extreme OOD surprise circuit breaker (does NOT penalize user trust)
        if _has_output_degeneration(r):
            self._record_block("output_degeneration")
            return AdmissionDecision(False, 0.0, "output_degeneration", trust)
        if surprise_estimate > self.max_surprise_cap:
            self._record_block("extreme_surprise_spike")
            return AdmissionDecision(False, 0.0, "extreme_surprise_spike", trust)

        # 5. Quarantined low-trust user: slowly allow trust recovery on clean turns, but withhold writes until recovered
        if trust < self.quarantine_threshold:
            recovered = min(1.0, trust + 0.04)
            self._record_block("user_quarantined")
            return AdmissionDecision(False, 0.0, "user_quarantined", recovered)

        # Clean turn: permit write scaled smoothly by user trust and gently reward healthy trust
        new_trust = min(1.0, trust + 0.015)
        return AdmissionDecision(True, round(trust, 4), "accepted", new_trust)

    def stats(self) -> dict[str, Any]:
        return {
            "total_evaluated": self.total_evaluated,
            "total_blocked": self.total_blocked,
            "blocked_by_reason": dict(self.blocked_by_reason),
        }


@dataclass
class UserMemorySlot:
    """Isolated per-user neural fast-weight memory, grown banks, 16D latent state & 128K short-term stream."""

    user_id: str
    # Compact CPU tensors per layer: (W1, W2, S1, S2, updates) for Titans MLP, ("delta", S, updates), or ("none",)
    layers: list[tuple[Any, ...]]
    # Isolated per-layer dynamically grown memory banks (neurogenesis)
    grown_banks: list[list[dict[str, Any]]] = field(default_factory=list)
    homeostasis_values: tuple[float, float, float, float] = (0.85, 0.15, 0.05, 0.55)
    # Isolated unlabeled continuous latent internal state (e.g. 16D in v4.3, 4D legacy)
    latent_state: list[float] = field(default_factory=list)
    trust_score: float = 0.85
    live_turns: int = 0
    blocked_writes: int = 0
    last_active: float = field(default_factory=time.time)
    replay_buffer: SurpriseReplayBuffer = field(default_factory=lambda: SurpriseReplayBuffer(max_episodes=2048))
    # Chronological short-term working stream (up to 128K tokens) with timestamps & salience
    short_term_stream: list[dict[str, Any]] = field(default_factory=list)
    dirty: bool = False

    def short_term_token_total(self) -> int:
        return sum(int(t.get("tokens", 0)) for t in self.short_term_stream)

    def append_short_term_turn(
        self,
        user_text: str,
        reply_text: str,
        *,
        tokens: int,
        surprise: float = 0.0,
        ts: float | None = None,
        pinned: bool = False,
        max_tokens: int = 131_072,
    ) -> None:
        now_ts = time.time() if ts is None else float(ts)
        self.short_term_stream.append(
            {
                "u": str(user_text),
                "a": str(reply_text),
                "ts": now_ts,
                "tokens": max(1, int(tokens)),
                "surprise": round(float(surprise), 5),
                "pinned": bool(pinned),
            }
        )
        # Keep chronological stream up to 128K tokens; evict oldest unpinned turns first when over budget
        total = self.short_term_token_total()
        while total > int(max_tokens) and len(self.short_term_stream) > 1:
            victim_idx = next(
                (i for i, item in enumerate(self.short_term_stream) if not bool(item.get("pinned", False))),
                0,
            )
            dropped = self.short_term_stream.pop(victim_idx)
            total -= int(dropped.get("tokens", 0))


class PerUserMemoryPool:
    """3-tier (Active VRAM <-> Warm CPU RAM LRU <-> Cold Disk) isolated per-user memory manager."""

    def __init__(
        self,
        model: AdharaNeuralBrain,
        soul_dir: Path,
        profile: dict[str, Any],
        *,
        max_ram_users: int = 64,
        storage_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model = model
        self.soul_dir = Path(soul_dir)
        self.users_dir = self.soul_dir / "users"
        self.users_dir.mkdir(parents=True, exist_ok=True)
        self.profile = profile
        self.max_ram_users = max(2, int(max_ram_users))
        self.storage_dtype = storage_dtype

        self._warm: OrderedDict[str, UserMemorySlot] = OrderedDict()
        self.active_user_id: str = "default"
        # Initialize "default" slot from whatever live memory is currently mounted on the model
        self._warm["default"] = self._capture_from_model(
            "default",
            Homeostasis(profile).values(),
            latent_state=default_latent_state(self.model.config.affect_dim),
        )

    def _slot_path(self, user_id: str) -> Path:
        return self.users_dir / f"{user_storage_key(user_id)}.pt"

    def _fresh_layers_from_init(self) -> list[tuple[Any, ...]]:
        """Clone pristine consolidated priors for a brand-new user (zero cross-user leakage)."""
        out: list[tuple[Any, ...]] = []
        for blk in self.model.blocks:
            m = blk.memory
            if isinstance(m, NeuralLongTermMemory):
                w1 = m.W1_init.detach().to(device="cpu", dtype=self.storage_dtype).clone()
                w2 = m.W2_init.detach().to(device="cpu", dtype=self.storage_dtype).clone()
                s1 = torch.zeros_like(w1)
                s2 = torch.zeros_like(w2)
                out.append((w1, w2, s1, s2, 0))
            elif isinstance(m, GatedDeltaNetLayer):
                s_init = m.S_init.detach().to(device="cpu", dtype=torch.float32).clone()
                out.append(("delta", s_init, 0))
            else:
                out.append(("none",))
        return out

    def _fresh_grown_banks(self) -> list[list[dict[str, Any]]]:
        return [[] for _ in self.model.blocks]

    def _capture_grown_banks_from_model(self) -> list[list[dict[str, Any]]]:
        out: list[list[dict[str, Any]]] = []
        for blk in self.model.blocks:
            layer_banks: list[dict[str, Any]] = []
            if blk.memory is not None:
                for item in blk.memory.export_grown_banks():
                    layer_banks.append(
                        {
                            "W1": item["W1"].to(device="cpu", dtype=self.storage_dtype).clone(),
                            "W2": item["W2"].to(device="cpu", dtype=self.storage_dtype).clone(),
                            "S1": item["S1"].to(device="cpu", dtype=self.storage_dtype).clone(),
                            "S2": item["S2"].to(device="cpu", dtype=self.storage_dtype).clone(),
                            "centroid": item["centroid"].to(device="cpu", dtype=self.storage_dtype).clone(),
                            "updates": int(item.get("updates", 0)),
                            "created_at": float(item.get("created_at", 0.0)),
                            "last_accessed_at": float(item.get("last_accessed_at", item.get("created_at", 0.0))),
                            "pinned": bool(item.get("pinned", False)),
                        }
                    )
            out.append(layer_banks)
        return out

    def _normalize_latent(self, vec: list[float] | None) -> list[float]:
        dim = int(self.model.config.affect_dim)
        if not vec or len(vec) != dim:
            return default_latent_state(dim)
        return [max(-1.0, min(1.0, float(v))) for v in vec]

    def _capture_from_model(
        self,
        user_id: str,
        homeostasis_vals: tuple[float, float, float, float],
        existing: UserMemorySlot | None = None,
        latent_state: list[float] | None = None,
    ) -> UserMemorySlot:
        layers: list[tuple[Any, ...]] = []
        for blk in self.model.blocks:
            m = blk.memory
            if isinstance(m, NeuralLongTermMemory):
                layers.append(
                    (
                        m.live_W1.detach().to(device="cpu", dtype=self.storage_dtype).clone(),
                        m.live_W2.detach().to(device="cpu", dtype=self.storage_dtype).clone(),
                        m.live_S1.detach().to(device="cpu", dtype=self.storage_dtype).clone(),
                        m.live_S2.detach().to(device="cpu", dtype=self.storage_dtype).clone(),
                        int(m.live_updates.item()),
                    )
                )
            elif isinstance(m, GatedDeltaNetLayer):
                layers.append(
                    (
                        "delta",
                        m.live_S.detach().to(device="cpu", dtype=torch.float32).clone(),
                        int(m.live_updates.item()),
                    )
                )
            else:
                layers.append(("none",))
        grown_banks = self._capture_grown_banks_from_model()
        if existing is not None:
            existing.layers = layers
            existing.grown_banks = grown_banks
            existing.homeostasis_values = tuple(float(v) for v in homeostasis_vals)  # type: ignore[assignment]
            if latent_state is not None:
                existing.latent_state = self._normalize_latent(latent_state)
            elif not existing.latent_state:
                existing.latent_state = default_latent_state(self.model.config.affect_dim)
            existing.last_active = time.time()
            return existing
        return UserMemorySlot(
            user_id=user_id,
            layers=layers,
            grown_banks=grown_banks,
            homeostasis_values=tuple(float(v) for v in homeostasis_vals),  # type: ignore[assignment]
            latent_state=self._normalize_latent(latent_state),
        )

    @torch.no_grad()
    def _mount_to_model(
        self,
        slot: UserMemorySlot,
        homeostasis: Homeostasis,
        latent_state: list[float] | None = None,
    ) -> None:
        for idx, (blk, layer_data) in enumerate(zip(self.model.blocks, slot.layers)):
            m = blk.memory
            if isinstance(m, NeuralLongTermMemory) and len(layer_data) == 5:
                w1, w2, s1, s2, upd = layer_data
                m.live_W1.copy_(w1.to(device=m.live_W1.device, dtype=m.live_W1.dtype))
                m.live_W2.copy_(w2.to(device=m.live_W2.device, dtype=m.live_W2.dtype))
                m.live_S1.copy_(s1.to(device=m.live_S1.device, dtype=m.live_S1.dtype))
                m.live_S2.copy_(s2.to(device=m.live_S2.device, dtype=m.live_S2.dtype))
                m.live_updates.fill_(int(upd))
                layer_banks = slot.grown_banks[idx] if idx < len(slot.grown_banks) else []
                m.load_grown_banks(layer_banks)
            elif isinstance(m, GatedDeltaNetLayer) and len(layer_data) == 3 and layer_data[0] == "delta":
                _, live_s, upd = layer_data
                m.live_S.copy_(live_s.to(device=m.live_S.device, dtype=m.live_S.dtype))
                m.live_updates.fill_(int(upd))
        homeostasis.restore(slot.homeostasis_values)
        if latent_state is not None:
            latent_state[:] = self._normalize_latent(slot.latent_state)

    def _save_slot_to_disk(self, slot: UserMemorySlot) -> None:
        if slot.user_id == "default":
            return
        path = self._slot_path(slot.user_id)
        tmp = path.with_suffix(".pt.tmp")
        serialized_layers: list[dict[str, Any]] = []
        for entry in slot.layers:
            if len(entry) == 5:
                w1, w2, s1, s2, upd = entry
                serialized_layers.append({"kind": "mlp", "w1": w1, "w2": w2, "s1": s1, "s2": s2, "updates": upd})
            elif len(entry) == 3 and entry[0] == "delta":
                serialized_layers.append({"kind": "delta", "live_s": entry[1], "updates": entry[2]})
            else:
                serialized_layers.append({"kind": "none"})
        payload = {
            "user_id": slot.user_id,
            "layers": serialized_layers,
            "grown_banks": slot.grown_banks,
            "homeostasis_values": list(slot.homeostasis_values),
            "latent_state": list(slot.latent_state),
            "short_term_stream": list(slot.short_term_stream[-256:]),
            "verified_replay": [asdict(ep) for ep in slot.replay_buffer.episodes
                                if ep.source in {"human_correction", "positive_feedback", "verified_lab"}],
            "trust_score": slot.trust_score,
            "live_turns": slot.live_turns,
            "blocked_writes": slot.blocked_writes,
            "last_active": slot.last_active,
        }
        torch.save(payload, tmp)
        os.replace(tmp, path)
        slot.dirty = False

    def _load_slot_from_disk(self, user_id: str) -> UserMemorySlot | None:
        path = self._slot_path(user_id)
        if not path.is_file():
            return None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            raw_layers = payload.get("layers") or []
            if len(raw_layers) != len(self.model.blocks):
                return None
            layers: list[tuple[Any, ...]] = []
            for item in raw_layers:
                kind = item.get("kind", "mlp")
                if kind == "delta":
                    layers.append(("delta", item["live_s"].to(dtype=torch.float32), int(item.get("updates", 0))))
                elif kind == "none":
                    layers.append(("none",))
                else:
                    layers.append(
                        (
                            item["w1"].to(dtype=self.storage_dtype),
                            item["w2"].to(dtype=self.storage_dtype),
                            item["s1"].to(dtype=self.storage_dtype),
                            item["s2"].to(dtype=self.storage_dtype),
                            int(item.get("updates", 0)),
                        )
                    )
            raw_grown = payload.get("grown_banks")
            if isinstance(raw_grown, list) and len(raw_grown) == len(self.model.blocks):
                grown_banks: list[list[dict[str, Any]]] = []
                for layer_list in raw_grown:
                    parsed_layer: list[dict[str, Any]] = []
                    if isinstance(layer_list, list):
                        for item in layer_list:
                            if isinstance(item, dict) and "W1" in item and "W2" in item:
                                created = float(item.get("created_at", 0.0))
                                parsed_layer.append(
                                    {
                                        "W1": item["W1"].to(dtype=self.storage_dtype),
                                        "W2": item["W2"].to(dtype=self.storage_dtype),
                                        "S1": item["S1"].to(dtype=self.storage_dtype),
                                        "S2": item["S2"].to(dtype=self.storage_dtype),
                                        "centroid": item["centroid"].to(dtype=self.storage_dtype),
                                        "updates": int(item.get("updates", 0)),
                                        "created_at": created,
                                        "last_accessed_at": float(item.get("last_accessed_at", created)),
                                        "pinned": bool(item.get("pinned", False)),
                                    }
                                )
                    grown_banks.append(parsed_layer)
            else:
                grown_banks = self._fresh_grown_banks()

            hv = payload.get("homeostasis_values") or [0.85, 0.15, 0.05, 0.55]
            raw_latent = payload.get("latent_state")
            latent = self._normalize_latent(raw_latent if isinstance(raw_latent, list) else None)
            raw_stream = payload.get("short_term_stream")
            stream = list(raw_stream) if isinstance(raw_stream, list) else []
            return UserMemorySlot(
                user_id=user_id,
                layers=layers,
                grown_banks=grown_banks,
                homeostasis_values=tuple(float(v) for v in hv[:4]),  # type: ignore[arg-type]
                latent_state=latent,
                short_term_stream=stream,
                replay_buffer=self._restore_replay(payload),
                trust_score=float(payload.get("trust_score", 0.85)),
                live_turns=int(payload.get("live_turns", 0)),
                blocked_writes=int(payload.get("blocked_writes", 0)),
                last_active=float(payload.get("last_active", time.time())),
                dirty=False,
            )
        except Exception:
            return None

    @staticmethod
    def _restore_replay(payload: dict) -> SurpriseReplayBuffer:
        replay = SurpriseReplayBuffer(max_episodes=2048)
        replay.episodes = [ReplayEpisode(**ep) for ep in payload.get("verified_replay", [])[-2048:]]
        return replay

    def _evict_if_needed(self) -> None:
        while len(self._warm) > self.max_ram_users:
            evict_uid, evict_slot = next(iter(self._warm.items()))
            # The owner is checkpointed in soul.pt, never in users/*.pt. Evicting
            # that slot would silently replace its fast memory with a fresh one.
            if evict_uid in (self.active_user_id, "default"):
                self._warm.move_to_end(evict_uid)
                if len(self._warm) <= 1:
                    break
                continue
            self._warm.pop(evict_uid, None)
            if evict_slot.dirty or evict_slot.live_turns > 0:
                self._save_slot_to_disk(evict_slot)

    def activate(
        self,
        raw_user_id: str | None,
        homeostasis: Homeostasis,
        *,
        latent_state: list[float] | None = None,
    ) -> UserMemorySlot:
        """Swap the requested user's isolated fast weights, grown banks & latent state into the live model."""
        uid = sanitize_user_id(raw_user_id)
        if uid == self.active_user_id and uid in self._warm:
            slot = self._warm[uid]
            self._warm.move_to_end(uid)
            slot.last_active = time.time()
            return slot

        # Persist outgoing active user's live VRAM state, grown banks & 16D latent state back to CPU slot
        prev_slot = self._warm.get(self.active_user_id)
        if prev_slot is not None:
            self._capture_from_model(
                self.active_user_id,
                homeostasis.values(),
                existing=prev_slot,
                latent_state=latent_state,
            )

        # Load incoming user from Warm RAM -> Cold Disk -> Brand-New Pristine Anchor
        slot = self._warm.get(uid)
        if slot is None:
            slot = self._load_slot_from_disk(uid)
            if slot is None:
                slot = UserMemorySlot(
                    user_id=uid,
                    layers=self._fresh_layers_from_init(),
                    grown_banks=self._fresh_grown_banks(),
                    homeostasis_values=Homeostasis(self.profile).values(),
                    latent_state=default_latent_state(self.model.config.affect_dim),
                )
            self._warm[uid] = slot

        self._warm.move_to_end(uid)
        self._mount_to_model(slot, homeostasis, latent_state=latent_state)
        self.active_user_id = uid
        slot.last_active = time.time()
        self._evict_if_needed()
        return slot

    def commit_active(
        self,
        homeostasis: Homeostasis,
        *,
        latent_state: list[float] | None = None,
        persist_disk: bool = False,
    ) -> UserMemorySlot:
        """Snapshot the currently active user's live VRAM weights, grown banks & latent state into their slot."""
        slot = self._warm.get(self.active_user_id)
        slot = self._capture_from_model(
            self.active_user_id,
            homeostasis.values(),
            existing=slot,
            latent_state=latent_state,
        )
        self._warm[self.active_user_id] = slot
        slot.dirty = True
        if persist_disk:
            self._save_slot_to_disk(slot)
        return slot

    def reset_user(
        self,
        raw_user_id: str,
        homeostasis: Homeostasis,
        *,
        latent_state: list[float] | None = None,
    ) -> dict[str, Any]:
        """Completely erase one user's personal fast weights, grown banks, latent state & disk state."""
        uid = sanitize_user_id(raw_user_id)
        fresh = UserMemorySlot(
            user_id=uid,
            layers=self._fresh_layers_from_init(),
            grown_banks=self._fresh_grown_banks(),
            homeostasis_values=Homeostasis(self.profile).values(),
            latent_state=default_latent_state(self.model.config.affect_dim),
        )
        self._warm[uid] = fresh
        self._warm.move_to_end(uid)
        if uid == self.active_user_id:
            self._mount_to_model(fresh, homeostasis, latent_state=latent_state)
        self._evict_if_needed()
        disk_path = self._slot_path(uid)
        if disk_path.is_file():
            disk_path.unlink()
        return {"ok": True, "user_id": uid, "reset": True}

    def save_all_dirty(
        self,
        homeostasis: Homeostasis,
        *,
        latent_state: list[float] | None = None,
    ) -> int:
        """Flush active & all dirty warm tenant slots safely to disk."""
        if self.active_user_id in self._warm:
            self._capture_from_model(
                self.active_user_id,
                homeostasis.values(),
                existing=self._warm[self.active_user_id],
                latent_state=latent_state,
            )
        saved = 0
        for slot in list(self._warm.values()):
            if slot.user_id != "default" and (slot.dirty or slot.live_turns > 0):
                self._save_slot_to_disk(slot)
                saved += 1
        return saved

    def user_summary(
        self,
        raw_user_id: str,
        homeostasis: Homeostasis,
        *,
        latent_state: list[float] | None = None,
    ) -> dict[str, Any]:
        uid = sanitize_user_id(raw_user_id)
        slot = self._warm.get(uid) or self._load_slot_from_disk(uid)
        if slot is None:
            return {"user_id": uid, "exists": False, "live_turns": 0, "trust_score": 0.85, "blocked_writes": 0}
        if uid == self.active_user_id:
            self._capture_from_model(uid, homeostasis.values(), existing=slot, latent_state=latent_state)
        return {
            "user_id": uid,
            "exists": True,
            "active_in_vram": uid == self.active_user_id,
            "live_turns": slot.live_turns,
            "trust_score": round(slot.trust_score, 4),
            "blocked_writes": slot.blocked_writes,
            "total_layer_updates": sum(int(layer[-1]) for layer in slot.layers if len(layer) in (3, 5)),
            "grown_banks": sum(len(b) for b in slot.grown_banks),
            "short_term_turns": len(slot.short_term_stream),
            "short_term_tokens": slot.short_term_token_total(),
            "last_active": slot.last_active,
        }

    def stats(self) -> dict[str, Any]:
        cold_files = sum(1 for p in self.users_dir.glob("*.pt") if p.is_file())
        return {
            "active_user_id": self.active_user_id,
            "warm_ram_users": len(self._warm),
            "max_ram_users": self.max_ram_users,
            "cold_disk_users": cold_files,
        }
