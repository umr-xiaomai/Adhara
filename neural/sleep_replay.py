"""Surprise-prioritized episodic replay buffer and slow-wave sleep consolidator.

Replaces hardcoded fixed-length FIFO history (e.g. maxlen=8) with self-evaluated
priority retention driven by neural surprise, emotional intensity, and feedback reward.
During sleep, high-value episodes are replayed with low learning rate to consolidate
fast VRAM memory traces into slow backbone weights without catastrophic forgetting.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AI_ID, EOS_ID, MEM_ID, PAD_ID, default_latent_state
from .device_utils import autocast_context, is_bf16_supported
from .model import AdharaNeuralBrain


@dataclass
class ReplayEpisode:
    token_ids: list[int]
    affect: list[float]
    surprise: float
    reward: float = 0.0
    timestamp: float = 0.0
    rehearsals: int = 0
    source: str = "live"
    pinned: bool = False
    mentions: int = 1
    last_accessed: float = 0.0
    consolidated: bool = False
    token_count: int = 0
    evidence_key: str = ""
    practice_pending: bool = False

    def __post_init__(self) -> None:
        if self.token_count <= 0:
            self.token_count = len(self.token_ids)
        if self.last_accessed <= 0.0:
            self.last_accessed = float(self.timestamp)

    def emotional_intensity(self) -> float:
        """Compute affective salience for both legacy 4D homeostasis and v4.3 16D unlabeled latent states."""
        n = len(self.affect)
        if n == 0:
            return 0.0
        if n == 4:
            # Legacy 4D [energy, stress, valence, trust]: valence magnitude
            return min(1.0, abs(float(self.affect[2])))
        # Unlabeled continuous latent vector (e.g. 16D in [-1, 1]): RMS L2 activation norm
        sq = sum(float(v) * float(v) for v in self.affect)
        return min(1.0, math.sqrt(sq / float(n)))

    def salience(self) -> float:
        """Time-independent importance score used to promote valuable memories past the short-term window."""
        emotion_gain = 1.0 + 0.85 * self.emotional_intensity()
        if self.reward > 0:
            reward_gain = 1.0 + 0.9 * float(self.reward)
        elif self.reward < 0:
            reward_gain = max(0.15, 1.0 + 0.7 * float(self.reward))
        else:
            reward_gain = 1.0
        mention_gain = 1.0 + 0.35 * math.log1p(max(0, int(self.mentions) - 1))
        pin_bonus = 2.0 if self.pinned else 0.0
        return max(
            1e-4,
            (0.08 + max(0.0, float(self.surprise))) * emotion_gain * reward_gain * mention_gain + pin_bonus,
        )

    def classify_tier(
        self,
        now: float,
        *,
        short_term_window_hours: float = 72.0,
        importance_threshold: float = 0.55,
    ) -> str:
        """Human-like 3-tier memory classification:
        1. short_term: inside the active time window (retain all recent memories)
        2. long_term_important: past the window, promoted by high salience / pinning / repetition / reward
        3. long_term_unimportant: past the window and low importance (evicted oldest-first)
        """
        ref_ts = max(float(self.timestamp), float(self.last_accessed))
        age_hours = max(0.0, (float(now) - ref_ts) / 3600.0)
        if age_hours <= float(short_term_window_hours):
            return "short_term"
        if (
            self.pinned
            or int(self.mentions) >= 2
            or float(self.reward) >= 0.5
            or self.salience() >= float(importance_threshold)
        ):
            return "long_term_important"
        return "long_term_unimportant"

    def priority(self, now: float) -> float:
        """Self-evaluated retention/replay score combining salience, recency, and rehearsal novelty."""
        ref_ts = max(float(self.timestamp), float(self.last_accessed))
        age_hours = max(0.0, (float(now) - ref_ts) / 3600.0)
        recency = math.exp(-age_hours / 72.0)  # gentle 3-day half-life baseline
        novelty_decay = 1.0 / (1.0 + 0.18 * max(0, self.rehearsals))
        return max(1e-4, self.salience() * (0.35 + 0.65 * recency) * novelty_decay)


@dataclass
class PreferenceReplayPair:
    """Trusted personalized (chosen, rejected) conversational preference pair for guarded SimPO sleep."""

    prompt: str
    chosen: str
    rejected: str
    chosen_thought: str = ""
    source: str = "human_correction"
    timestamp: float = 0.0
    rehearsals: int = 0
    consolidated: bool = False
    evidence_key: str = ""


class SurpriseReplayBuffer:
    """Human-like 3-tier time-window episodic buffer.

    Retention hierarchy:
      Tier 1: short_term (all memories inside short_term_window_hours)
      Tier 2: long_term_important (past window, high salience / pinned / repeated)
      Tier 3: long_term_unimportant (past window, low salience -> forgotten oldest-first)
    """

    def __init__(
        self,
        max_episodes: int = 4096,
        *,
        short_term_window_hours: float = 72.0,
        importance_threshold: float = 0.55,
        short_term_token_budget: int = 131_072,
    ) -> None:
        if max_episodes < 1:
            raise ValueError("max_episodes must be >= 1")
        self.max_episodes = int(max_episodes)
        self.short_term_window_hours = max(0.0, float(short_term_window_hours))
        self.importance_threshold = max(0.0, float(importance_threshold))
        self.short_term_token_budget = max(1024, int(short_term_token_budget))
        self.episodes: list[ReplayEpisode] = []
        self.preference_pairs: list[PreferenceReplayPair] = []
        # Separate from chat cadence. Persist admitted teaching even if its weight update is rejected.
        self.teaching_turns = 0
        self.max_preference_pairs = 512

    def __len__(self) -> int:
        return len(self.episodes)

    def _evict_one(self, now: float) -> ReplayEpisode | None:
        if not self.episodes:
            return None
        unimportant: list[int] = []
        important: list[int] = []
        short_term: list[int] = []
        for idx, ep in enumerate(self.episodes):
            tier = ep.classify_tier(
                now,
                short_term_window_hours=self.short_term_window_hours,
                importance_threshold=self.importance_threshold,
            )
            if tier == "long_term_unimportant":
                unimportant.append(idx)
            elif tier == "long_term_important":
                important.append(idx)
            else:
                short_term.append(idx)

        # 1. Evict expired unimportant memories oldest-first (strict time-window forgetting)
        if unimportant:
            victim = min(
                unimportant,
                key=lambda i: (float(self.episodes[i].timestamp), self.episodes[i].salience()),
            )
            return self.episodes.pop(victim)

        # 2. If only important long-term and short-term remain, evict lowest-value unpinned long-term
        if important:
            victim = min(
                important,
                key=lambda i: (
                    1 if self.episodes[i].pinned else 0,
                    self.episodes[i].priority(now),
                    float(self.episodes[i].timestamp),
                ),
            )
            return self.episodes.pop(victim)

        # 3. Last resort when entire buffer is active short-term: drop lowest-priority unpinned
        victim = min(
            short_term,
            key=lambda i: (1 if self.episodes[i].pinned else 0, self.episodes[i].priority(now)),
        )
        return self.episodes.pop(victim)

    def purge_expired(self, *, now: float | None = None, max_purge: int | None = None) -> int:
        """Forget expired low-importance memories outside the short-term window (oldest-first)."""
        if not self.episodes:
            return 0
        ts = time.time() if now is None else float(now)
        expired_indices = [
            i
            for i, ep in enumerate(self.episodes)
            if ep.classify_tier(
                ts,
                short_term_window_hours=self.short_term_window_hours,
                importance_threshold=self.importance_threshold,
            )
            == "long_term_unimportant"
        ]
        if not expired_indices:
            return 0
        expired_indices.sort(key=lambda i: (float(self.episodes[i].timestamp), self.episodes[i].salience()))
        if max_purge is not None and max_purge >= 0:
            expired_indices = expired_indices[: int(max_purge)]
        drop_set = set(expired_indices)
        self.episodes = [ep for i, ep in enumerate(self.episodes) if i not in drop_set]
        return len(drop_set)

    def add(
        self,
        token_ids: Sequence[int],
        affect: Sequence[float],
        *,
        surprise: float,
        reward: float = 0.0,
        source: str = "live",
        pinned: bool = False,
        mentions: int = 1,
        now: float | None = None,
    ) -> ReplayEpisode:
        ts = time.time() if now is None else float(now)
        ids_list = [int(t) for t in token_ids]
        ep = ReplayEpisode(
            token_ids=ids_list,
            affect=[float(v) for v in affect],
            surprise=max(0.0, float(surprise)),
            reward=max(-1.0, min(2.0, float(reward))),
            timestamp=ts,
            rehearsals=0,
            source=str(source),
            pinned=bool(pinned),
            mentions=max(1, int(mentions)),
            last_accessed=ts,
            consolidated=False,
            token_count=len(ids_list),
        )
        self.episodes.append(ep)
        while len(self.episodes) > self.max_episodes:
            self._evict_one(ts)
        return ep

    def touch(self, ep: ReplayEpisode, *, now: float | None = None, promote_pin: bool = False) -> None:
        """Mark an existing episode as re-referenced, promoting its mention count and recency."""
        ts = time.time() if now is None else float(now)
        ep.mentions = int(ep.mentions) + 1
        ep.last_accessed = max(float(ep.last_accessed), ts)
        if promote_pin:
            ep.pinned = True

    def tier_breakdown(self, *, now: float | None = None) -> dict[str, int]:
        ts = time.time() if now is None else float(now)
        counts = {"short_term": 0, "long_term_important": 0, "long_term_unimportant": 0}
        for ep in self.episodes:
            t = ep.classify_tier(
                ts,
                short_term_window_hours=self.short_term_window_hours,
                importance_threshold=self.importance_threshold,
            )
            counts[t] = counts.get(t, 0) + 1
        return counts

    def sample(self, k: int, *, now: float | None = None, rng: random.Random | None = None) -> list[ReplayEpisode]:
        if not self.episodes or k <= 0:
            return []
        ts = time.time() if now is None else float(now)
        n = min(int(k), len(self.episodes))
        weights = [ep.priority(ts) for ep in self.episodes]
        gen = rng or random
        # Weighted sampling without replacement via Gumbel/exponential keys
        scored = []
        for ep, w in zip(self.episodes, weights):
            u = max(1e-9, gen.random())
            key = -math.log(u) / max(1e-9, w)
            scored.append((key, ep))
        scored.sort(key=lambda pair: pair[0])
        return [ep for _, ep in scored[:n]]

    def add_preference(
        self,
        prompt: str,
        chosen: str,
        rejected: str,
        *,
        chosen_thought: str = "",
        source: str = "human_correction",
        evidence_key: str = "",
        now: float | None = None,
    ) -> PreferenceReplayPair:
        p_s = str(prompt or "").strip()
        c_s = str(chosen or "").strip()
        r_s = str(rejected or "").strip()
        if not p_s or not c_s or not r_s or c_s == r_s:
            raise ValueError("preference pair requires non-empty prompt and distinct chosen/rejected replies")
        ts = time.time() if now is None else float(now)
        for existing in self.preference_pairs:
            if existing.prompt == p_s and existing.chosen == c_s and existing.rejected == r_s:
                return existing
        pair = PreferenceReplayPair(
            prompt=p_s,
            chosen=c_s,
            rejected=r_s,
            chosen_thought=str(chosen_thought or "").strip(),
            source=str(source),
            timestamp=ts,
            rehearsals=0,
            consolidated=False,
            evidence_key=str(evidence_key or ""),
        )
        self.preference_pairs.append(pair)
        while len(self.preference_pairs) > self.max_preference_pairs:
            victim = next((i for i, item in enumerate(self.preference_pairs) if item.consolidated), 0)
            self.preference_pairs.pop(victim)
        return pair

    def stats(self, *, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else float(now)
        tiers = self.tier_breakdown(now=ts)
        if not self.episodes:
            return {
                "count": 0,
                "capacity": self.max_episodes,
                "mean_surprise": 0.0,
                "mean_priority": 0.0,
                "tiers": tiers,
                "short_term_window_hours": self.short_term_window_hours,
                "short_term_tokens": 0,
                "preference_pairs": len(self.preference_pairs),
            }
        prios = [ep.priority(ts) for ep in self.episodes]
        surps = [ep.surprise for ep in self.episodes]
        st_tokens = sum(
            ep.token_count
            for ep in self.episodes
            if ep.classify_tier(
                ts,
                short_term_window_hours=self.short_term_window_hours,
                importance_threshold=self.importance_threshold,
            )
            == "short_term"
        )
        return {
            "count": len(self.episodes),
            "capacity": self.max_episodes,
            "mean_surprise": sum(surps) / len(surps),
            "mean_priority": sum(prios) / len(prios),
            "max_priority": max(prios),
            "tiers": tiers,
            "short_term_window_hours": self.short_term_window_hours,
            "short_term_tokens": st_tokens,
            "preference_pairs": len(self.preference_pairs),
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        payload: dict[str, Any] = {
            "max_episodes": self.max_episodes,
            "teaching_turns": self.teaching_turns,
            "short_term_window_hours": self.short_term_window_hours,
            "importance_threshold": self.importance_threshold,
            "short_term_token_budget": self.short_term_token_budget,
            "episodes": [asdict(ep) for ep in self.episodes],
        }
        if self.preference_pairs:
            payload["preference_pairs"] = [asdict(p) for p in self.preference_pairs]
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, target)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        max_episodes: int = 4096,
        short_term_window_hours: float = 72.0,
        importance_threshold: float = 0.55,
    ) -> SurpriseReplayBuffer:
        p = Path(path)
        if not p.is_file():
            return cls(
                max_episodes=max_episodes,
                short_term_window_hours=short_term_window_hours,
                importance_threshold=importance_threshold,
            )
        raw = json.loads(p.read_text(encoding="utf-8"))
        buf = cls(
            max_episodes=int(raw.get("max_episodes", max_episodes)),
            short_term_window_hours=float(raw.get("short_term_window_hours", short_term_window_hours)),
            importance_threshold=float(raw.get("importance_threshold", importance_threshold)),
            short_term_token_budget=int(raw.get("short_term_token_budget", 131_072)),
        )
        buf.teaching_turns = max(0, int(raw.get("teaching_turns", 0)))
        valid_fields = set(ReplayEpisode.__dataclass_fields__.keys())
        for item in raw.get("episodes", ()):
            filtered = {k: v for k, v in item.items() if k in valid_fields}
            buf.episodes.append(ReplayEpisode(**filtered))
        pref_fields = set(PreferenceReplayPair.__dataclass_fields__.keys())
        for item in raw.get("preference_pairs", ()):
            if isinstance(item, dict):
                filtered_p = {k: v for k, v in item.items() if k in pref_fields}
                if filtered_p.get("prompt") and filtered_p.get("chosen") and filtered_p.get("rejected"):
                    buf.preference_pairs.append(PreferenceReplayPair(**filtered_p))
        return buf


class _NonFiniteSleepUpdate(RuntimeError):
    """A guarded replay step produced a non-finite loss or gradient."""


class SleepConsolidator:
    """Consolidates high-surprise fast VRAM memories into slow backbone weights during sleep."""

    def __init__(
        self,
        model: AdharaNeuralBrain,
        buffer: SurpriseReplayBuffer,
        *,
        lr: float = 5e-5,
        weight_decay: float = 0.01,
        anchor_strength: float = 1e-3,
        grad_clip: float = 1.0,
        anchor_episodes: Sequence[ReplayEpisode] | None = None,
    ) -> None:
        self.model = model
        self.buffer = buffer
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.anchor_strength = float(anchor_strength)
        self.grad_clip = float(grad_clip)
        self.anchor_episodes: list[ReplayEpisode] = list(anchor_episodes) if anchor_episodes else []

    def _collate(
        self, episodes: Sequence[ReplayEpisode], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_len = min(
            self.model.config.max_seq_len,
            max(len(ep.token_ids) for ep in episodes),
        )
        # Need at least 2 tokens for next-token prediction
        max_len = max(2, max_len)
        bsz = len(episodes)
        x = torch.full((bsz, max_len - 1), PAD_ID, dtype=torch.long, device=device)
        y = torch.full((bsz, max_len - 1), PAD_ID, dtype=torch.long, device=device)
        aff = torch.zeros((bsz, self.model.config.affect_dim), dtype=torch.float32, device=device)

        for i, ep in enumerate(episodes):
            seq = ep.token_ids[-max_len:]
            if len(seq) < 2:
                continue
            L = len(seq) - 1
            x[i, :L] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
            y[i, :L] = torch.tensor(seq[1:], dtype=torch.long, device=device)
            a_vec = ep.affect[: self.model.config.affect_dim]
            aff[i, : len(a_vec)] = torch.tensor(a_vec, dtype=torch.float32, device=device)
        return x, y, aff

    @torch.no_grad()
    def _add_anchor_gradients(self, weights: Mapping[str, torch.Tensor]) -> None:
        # Stream the L2 anchor from the rollback copy, one parameter at a time.
        for name, param in self.model.named_parameters():
            if not param.requires_grad or not param.numel():
                continue
            reference = weights[name].to(device=param.device, dtype=torch.float32)
            delta = param.detach().float() - reference
            delta.mul_(2.0 * self.anchor_strength / param.numel())
            anchor_grad = delta.to(dtype=param.dtype)
            if param.grad is None:
                param.grad = anchor_grad
            else:
                param.grad.add_(anchor_grad)

    @staticmethod
    def _encode_preference(
        tokenizer: Any,
        pair: PreferenceReplayPair,
        max_seq_len: int,
    ) -> tuple[list[int], list[int], int] | None:
        prefix = tokenizer.encode_conversation_prompt(
            pair.prompt,
            recent_turns=None,
            autonomous=bool(pair.chosen_thought),
            max_history_tokens=max(32, max_seq_len // 2),
        )
        chosen_tail: list[int] = []
        if pair.chosen_thought:
            chosen_tail.append(MEM_ID)
            chosen_tail.extend(tokenizer.encode(pair.chosen_thought, allow_special=False))
            chosen_tail.append(AI_ID)
        chosen_tail.extend(tokenizer.encode(pair.chosen, allow_special=False))
        chosen_tail.append(EOS_ID)

        rejected_tail: list[int] = []
        if pair.chosen_thought:
            rejected_tail.append(AI_ID)
        rejected_tail.extend(tokenizer.encode(pair.rejected, allow_special=False))
        rejected_tail.append(EOS_ID)

        max_tail = max(len(chosen_tail), len(rejected_tail))
        if len(prefix) + max_tail > max_seq_len:
            keep_prefix = max(4, max_seq_len - max_tail)
            prefix = prefix[-keep_prefix:]
        c_ids = (prefix + chosen_tail)[:max_seq_len]
        r_ids = (prefix + rejected_tail)[:max_seq_len]
        if len(c_ids) <= len(prefix) or len(r_ids) <= len(prefix) or len(c_ids) < 2 or len(r_ids) < 2:
            return None
        return c_ids, r_ids, len(prefix)

    def _response_avg_logp(
        self,
        token_ids: Sequence[int],
        prefix_len: int,
        *,
        device: torch.device,
        amp_dtype: torch.dtype | None,
        affect: torch.Tensor,
    ) -> torch.Tensor:
        ids = torch.tensor([list(token_ids)], dtype=torch.long, device=device)
        x = ids[:, :-1]
        y = ids[:, 1:]
        with autocast_context(device, amp_dtype):
            logits = self.model(x, affect=affect, targets=None, use_live_memory=False)["logits"].float()
        log_probs = F.log_softmax(logits, dim=-1)
        tok_logp = log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1).squeeze(0)
        start_idx = max(0, min(int(prefix_len) - 1, tok_logp.numel() - 1))
        return tok_logp[start_idx:].mean()

    def consolidate(
        self,
        *,
        steps: int = 8,
        batch_size: int = 4,
        relax_blend: float = 0.15,
        seed: int | None = None,
        anchor_episodes: Sequence[ReplayEpisode] | None = None,
        anchor_ratio: float = 0.25,
        purge_expired: bool = True,
        now: float | None = None,
        _guard_weights: Mapping[str, torch.Tensor] | None = None,
        tokenizer: Any | None = None,
        preference_pairs: Sequence[PreferenceReplayPair] | None = None,
        simpo_beta: float = 2.0,
        simpo_gamma: float = 0.5,
        simpo_weight: float = 0.35,
        train_experts_only: bool = False,
        orthogonal_projector: Any | None = None,
        response_only: bool = False,
        incremental: bool = False,
    ) -> dict[str, Any]:
        """Run slow-wave replay gradient updates with optional SimPO personalization and expert-only mode."""
        t0 = time.perf_counter()
        ts = time.time() if now is None else float(now)
        expired_purged = self.buffer.purge_expired(now=ts) if purge_expired else 0

        valid = [ep for ep in self.buffer.episodes if len(ep.token_ids) >= 2]
        raw_prefs = (
            list(preference_pairs)
            if preference_pairs is not None
            else (list(self.buffer.preference_pairs) if tokenizer is not None else [])
        )
        encoded_prefs: list[tuple[PreferenceReplayPair, list[int], list[int], int]] = []
        if tokenizer is not None and raw_prefs:
            for pair in raw_prefs:
                enc = self._encode_preference(tokenizer, pair, self.model.config.max_seq_len)
                if enc is not None:
                    encoded_prefs.append((pair, enc[0], enc[1], enc[2]))

        if (not valid and not encoded_prefs) or steps <= 0:
            return {
                "steps_run": 0,
                "episodes_replayed": 0,
                "preference_pairs_replayed": 0,
                "anchor_replayed": 0,
                "expired_purged": expired_purged,
                "loss_before": 0.0,
                "loss_after": 0.0,
                "relaxed_blend": 0.0,
                "elapsed_s": 0.0,
            }

        anchors = [
            ep
            for ep in (anchor_episodes if anchor_episodes is not None else self.anchor_episodes)
            if len(ep.token_ids) >= 2
        ]
        rng = random.Random(seed)
        device = self.model.tok_emb.weight.device
        sleep_amp_dtype = torch.bfloat16 if is_bf16_supported(device) else None
        pref_affect = torch.tensor(
            [default_latent_state(self.model.config.affect_dim)], dtype=torch.float32, device=device
        )

        # Optional expert-only sleep mode: freeze base backbone while active micro-experts learn
        saved_grad_flags: list[tuple[nn.Parameter, bool]] | None = None
        if train_experts_only:
            saved_grad_flags = [(p, p.requires_grad) for p in self.model.parameters()]
            allowed = {
                id(p) for block in self.model.blocks for expert in block.ffn.micro_experts
                for p in expert.parameters() if p.requires_grad
            }
            for p, _ in saved_grad_flags:
                p.requires_grad_(id(p) in allowed)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            if saved_grad_flags is not None:
                for p, flag in saved_grad_flags:
                    p.requires_grad = flag
            return {
                "steps_run": 0,
                "episodes_replayed": 0,
                "preference_pairs_replayed": 0,
                "anchor_replayed": 0,
                "expired_purged": expired_purged,
                "loss_before": 0.0,
                "loss_after": 0.0,
                "relaxed_blend": 0.0,
                "elapsed_s": 0.0,
            }

        # Snapshot pre-sleep slow weights for gentle L2 anti-forgetting anchor
        anchor: dict[str, torch.Tensor] = {}
        if self.anchor_strength > 0.0 and _guard_weights is None:
            anchor = {
                name: p.detach().float().clone()
                for name, p in self.model.named_parameters()
                if p.requires_grad
            }

        onsp_ratios: list[float] = []
        # Keep Adam moments and small cumulative updates in FP32 for the selected tensors only.
        masters = {
            p: nn.Parameter(p.detach().float()) for p in trainable_params
            if (incremental or train_experts_only) and p.dtype in (torch.float16, torch.bfloat16)
        }
        optimizer = torch.optim.AdamW(
            [masters.get(p, p) for p in trainable_params],
            lr=self.lr,
            weight_decay=0.0 if orthogonal_projector is not None else self.weight_decay,
            betas=(0.9, 0.95),
        )

        was_training = self.model.training
        self.model.train()
        loss_before: float | None = None
        loss_after: float = 0.0
        replayed_count = 0
        pref_replayed_count = 0
        anchor_replayed = 0

        try:
            for _ in range(int(steps)):
                live_batch: list[ReplayEpisode] = []
                anchor_batch: list[ReplayEpisode] = []
                total_loss: torch.Tensor | None = None

                if valid:
                    n_anchor = 0
                    if anchors and batch_size > 1 and anchor_ratio > 0.0:
                        n_anchor = min(len(anchors), max(1, int(round(batch_size * float(anchor_ratio)))))
                    n_live = max(1, int(batch_size) - n_anchor)
                    live_batch = [ep for ep in self.buffer.sample(n_live, now=ts, rng=rng) if len(ep.token_ids) >= 2]
                    if live_batch:
                        anchor_batch = rng.sample(anchors, k=n_anchor) if n_anchor > 0 else []
                        batch = live_batch + anchor_batch
                        x, y, aff = self._collate(batch, device)
                        for idx, episode in enumerate(live_batch):
                            if (not response_only and episode.source in {"verified_lab", "human_correction",
                                                                         "positive_feedback", "human_teaching"}
                                    and AI_ID in episode.token_ids):
                                # Rehearsing the question is not a substitute for predicting the answer.
                                y[idx].masked_fill_((x[idx] == AI_ID).cumsum(dim=0) == 0, PAD_ID)
                        if response_only:
                            # x and y are shifted by one. The AI marker predicts the first answer token.
                            live_x = x[:len(live_batch)]
                            y[:len(live_batch)].masked_fill_((live_x == AI_ID).cumsum(dim=1) == 0, PAD_ID)
                        if (y != PAD_ID).sum().item() > 0:
                            with autocast_context(device, sleep_amp_dtype):
                                out = self.model(x, affect=aff, targets=y, use_live_memory=False)
                                total_loss = out["loss"]

                chosen_pref: tuple[PreferenceReplayPair, list[int], list[int], int] | None = None
                if encoded_prefs and simpo_weight > 0.0:
                    chosen_pref = rng.choice(encoded_prefs)
                    _, c_ids, r_ids, p_len = chosen_pref
                    c_lp = self._response_avg_logp(
                        c_ids, p_len, device=device, amp_dtype=sleep_amp_dtype, affect=pref_affect
                    )
                    r_lp = self._response_avg_logp(
                        r_ids, p_len, device=device, amp_dtype=sleep_amp_dtype, affect=pref_affect
                    )
                    margin = float(simpo_beta) * (c_lp - r_lp) - float(simpo_gamma)
                    pref_loss = -F.logsigmoid(margin)
                    if total_loss is None:
                        total_loss = float(simpo_weight) * pref_loss + 0.25 * (-c_lp)
                    else:
                        total_loss = total_loss + float(simpo_weight) * pref_loss

                if total_loss is None:
                    break

                if anchor:
                    reg = total_loss.new_zeros((), dtype=torch.float32)
                    for name, p in self.model.named_parameters():
                        if name in anchor:
                            diff = p.float() - anchor[name]
                            reg = reg + (diff * diff).mean()
                    total_loss = total_loss + self.anchor_strength * reg

                step_val = float(total_loss.detach().float().item())
                if _guard_weights is not None and not math.isfinite(step_val):
                    raise _NonFiniteSleepUpdate("non-finite replay loss")
                if loss_before is None:
                    loss_before = step_val
                loss_after = step_val

                if not total_loss.requires_grad:
                    # No active expert received a token in this minibatch.
                    continue
                optimizer.zero_grad(set_to_none=True)
                for p in masters:
                    p.grad = None
                total_loss.backward()
                if _guard_weights is not None and self.anchor_strength > 0.0:
                    self._add_anchor_gradients(_guard_weights)
                if orthogonal_projector is not None:
                    orthogonal_projector.project_gradients(self.model)
                grad_norm = nn.utils.clip_grad_norm_(trainable_params, self.grad_clip)
                if _guard_weights is not None and not bool(torch.isfinite(grad_norm)):
                    raise _NonFiniteSleepUpdate("non-finite replay gradient norm")
                prev_fitted = (
                    orthogonal_projector.capture_fitted_weights(self.model)
                    if orthogonal_projector is not None
                    else {}
                )
                for p, master in masters.items():
                    if p.grad is not None:
                        master.grad = p.grad.float()
                optimizer.step()
                with torch.no_grad():
                    for p, master in masters.items():
                        p.copy_(master)
                if orthogonal_projector is not None and prev_fitted:
                    onsp_ratios.append(orthogonal_projector.project_parameter_deltas(self.model, prev_fitted))
                    with torch.no_grad():
                        for p, master in masters.items():
                            if id(p) in prev_fitted:
                                master.copy_(p)

                for ep in live_batch:
                    ep.rehearsals += 1
                    ep.consolidated = True
                    replayed_count += 1
                if chosen_pref is not None:
                    chosen_pref[0].rehearsals += 1
                    chosen_pref[0].consolidated = True
                    pref_replayed_count += 1
                anchor_replayed += len(anchor_batch)
        finally:
            if saved_grad_flags is not None:
                for p, flag in saved_grad_flags:
                    p.requires_grad = flag
            if not was_training:
                self.model.eval()

        # Transfer fast-weight pressure smoothly into slow priors
        drift_before_relax = self.model.memory_stats()["mean_drift_from_init"]
        if relax_blend > 0.0:
            self.model.relax_live_memory(blend=relax_blend)
        drift_after_relax = self.model.memory_stats()["mean_drift_from_init"]

        return {
            "steps_run": int(steps),
            "episodes_replayed": replayed_count,
            "preference_pairs_replayed": pref_replayed_count,
            "anchor_replayed": anchor_replayed,
            "expired_purged": expired_purged,
            "loss_before": float(loss_before or 0.0),
            "loss_after": float(loss_after),
            "relaxed_blend": float(relax_blend),
            "drift_before_relax": float(drift_before_relax),
            "drift_after_relax": float(drift_after_relax),
            "onsp_grad_removed_ratio": round(sum(onsp_ratios) / len(onsp_ratios), 4) if onsp_ratios else 0.0,
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }
