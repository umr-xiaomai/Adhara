"""Pure post-natal Byte-Level BPE tokenizer trained strictly from scratch.

Zero pretrained vocabulary, zero external tokenizer dependencies, zero <UNK> tokens:
- IDs 0..7: special structural tokens (<PAD>, <BOS>, <EOS>, <USER>, <AI>, <SYS>, <MEM>, <SEP>)
- IDs 8..263: raw UTF-8 bytes 0..255 (guarantees lossless encoding for Chinese, English,
  code, math, emojis, typos, or unpunctuated text from Day 0)
- IDs 264..vocab_size-1: learned BPE merges acquired purely from post-natal experience
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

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
)

# Lightweight Unicode-safe chunk splitter supporting Chinese, English, accented Latin,
# Cyrillic, Japanese Kana, Korean Hangul, Arabic, numbers, whitespace, and punctuation
# without any static dictionary.
# Legacy v1 pre-tokenization splitter (kept bit-identical for Adhara2 / old tokenizer.json compat).
_CHUNK_RE_V1 = re.compile(
    r"[^\S\r\n]+|\r?\n"
    r"|[A-Za-z_\u00c0-\u024f\u0400-\u04ff][A-Za-z0-9_\u00c0-\u024f\u0400-\u04ff']{0,23}"
    r"|[0-9]{1,8}"
    r"|[\u4e00-\u9fff]{1,12}"
    r"|[\u3040-\u30ff]{1,12}"
    r"|[\uac00-\ud7af]{1,12}"
    r"|[\u0600-\u06ff]{1,16}"
    r"|."
)
# Modern v2 pre-tokenization splitter:
# - Single-digit splitting [0-9] for stronger multi-digit arithmetic & math reasoning
# - Leading-space-attached English/code identifiers to avoid 1.5x-2x sequence inflation
# - Longer CJK/Kana/Hangul/Arabic runs to prevent arbitrary 12-char boundary breaks
_CHUNK_RE_V2 = re.compile(
    r"\r?\n"
    r"|[0-9]"
    r"| ?[A-Za-z_\u00c0-\u024f\u0400-\u04ff][A-Za-z_\u00c0-\u024f\u0400-\u04ff']{0,31}"
    r"|[\u4e00-\u9fff]{1,64}"
    r"|[\u3040-\u30ff]{1,64}"
    r"|[\uac00-\ud7af]{1,64}"
    r"|[\u0600-\u06ff]{1,64}"
    r"|[^\S\r\n]+"
    r"|."
)
_CHUNK_RE_MAP = {"v1": _CHUNK_RE_V1, "v2": _CHUNK_RE_V2}
_CHUNK_RE = _CHUNK_RE_V1
_SPECIAL_PATTERN = re.compile(
    "(" + "|".join(re.escape(tok) for tok in sorted(SPECIAL_TOKENS, key=len, reverse=True)) + ")"
)


class ByteBPETokenizer:
    """Scratch-trainable byte-level BPE tokenizer with full UTF-8 byte fallback."""

    def __init__(self, merges: Sequence[tuple[int, int]] = (), *, regex_version: str = "v1") -> None:
        rv = str(regex_version or "v1").strip().lower()
        if rv not in _CHUNK_RE_MAP:
            raise ValueError(f"unsupported tokenizer regex_version={regex_version!r}; expected 'v1' or 'v2'")
        self.regex_version: str = rv
        self._chunk_re = _CHUNK_RE_MAP[rv]
        self.merges: list[tuple[int, int]] = []
        self._merge_to_id: dict[tuple[int, int], int] = {}
        self._merge_rank: dict[tuple[int, int], int] = {}
        self._id_to_bytes: dict[int, bytes] = {
            BYTE_OFFSET + b: bytes([b]) for b in range(256)
        }
        self._chunk_cache: dict[bytes, tuple[int, ...]] = {}
        for pair in merges:
            self._register_merge((int(pair[0]), int(pair[1])))

    def _register_merge(self, pair: tuple[int, int]) -> int:
        if pair in self._merge_to_id:
            return self._merge_to_id[pair]
        new_id = BASE_VOCAB_SIZE + len(self.merges)
        rank = len(self.merges)
        self.merges.append(pair)
        self._merge_to_id[pair] = new_id
        self._merge_rank[pair] = rank
        self._id_to_bytes[new_id] = self._id_to_bytes[pair[0]] + self._id_to_bytes[pair[1]]
        return new_id

    @property
    def vocab_size(self) -> int:
        return BASE_VOCAB_SIZE + len(self.merges)

    @classmethod
    def train_from_texts(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 8192,
        min_frequency: int = 2,
        max_chunks: int = 250_000,
        regex_version: str = "v2",
    ) -> ByteBPETokenizer:
        """Train BPE merge table strictly from scratch on post-natal text corpus."""
        if vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be >= {BASE_VOCAB_SIZE}")
        target_merges = vocab_size - BASE_VOCAB_SIZE
        tok = cls(regex_version=regex_version)
        if target_merges <= 0:
            return tok

        # Count unique pre-tokenized chunks as byte-ID tuples.
        chunk_freq: Counter[bytes] = Counter()
        chunk_re = tok._chunk_re
        for text in texts:
            if not text:
                continue
            for piece in _SPECIAL_PATTERN.split(text):
                if not piece or piece in SPECIAL_TOKENS:
                    continue
                for match in chunk_re.finditer(piece):
                    raw = match.group(0).encode("utf-8")
                    if len(raw) >= 2:
                        chunk_freq[raw] += 1

        if not chunk_freq:
            return tok

        # Keep top frequent chunks if corpus is huge so training stays fast and bounded.
        most_common = chunk_freq.most_common(max_chunks)
        words: list[list[int]] = [
            [BYTE_OFFSET + b for b in raw] for raw, _ in most_common
        ]
        freqs: list[int] = [freq for _, freq in most_common]

        # Build initial pair frequency table + inverted index (pair -> word indices).
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, seq in enumerate(words):
            f = freqs[wi]
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                pair_counts[p] += f
                pair_words[p].add(wi)

        # Max-heap via negative counts with lazy invalidation.
        heap: list[tuple[int, tuple[int, int]]] = [
            (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_frequency
        ]
        heapq.heapify(heap)

        for _ in range(target_merges):
            best_pair: tuple[int, int] | None = None
            best_count = 0
            while heap:
                neg_cnt, pair = heapq.heappop(heap)
                cur_cnt = pair_counts.get(pair, 0)
                if cur_cnt < min_frequency:
                    continue
                if -neg_cnt != cur_cnt:
                    # Stale heap entry; re-push updated count.
                    heapq.heappush(heap, (-cur_cnt, pair))
                    continue
                best_pair = pair
                best_count = cur_cnt
                break

            if best_pair is None or best_count < min_frequency:
                break

            new_id = tok._register_merge(best_pair)
            a, b = best_pair
            affected = list(pair_words.pop(best_pair, ()))
            pair_counts[best_pair] = 0
            dirty_pairs: set[tuple[int, int]] = set()

            for wi in affected:
                seq = words[wi]
                if len(seq) < 2:
                    continue
                f = freqs[wi]
                # Remove old pairs of this word
                old_len = len(seq)
                new_seq: list[int] = []
                i = 0
                changed = False
                while i < old_len:
                    if i + 1 < old_len and seq[i] == a and seq[i + 1] == b:
                        new_seq.append(new_id)
                        i += 2
                        changed = True
                    else:
                        new_seq.append(seq[i])
                        i += 1
                if not changed:
                    continue

                # Decrement old pair counts
                for j in range(old_len - 1):
                    p = (seq[j], seq[j + 1])
                    if p != best_pair:
                        pair_counts[p] = pair_counts.get(p, 0) - f
                        dirty_pairs.add(p)
                # Increment new pair counts
                words[wi] = new_seq
                for j in range(len(new_seq) - 1):
                    p = (new_seq[j], new_seq[j + 1])
                    pair_counts[p] = pair_counts.get(p, 0) + f
                    pair_words[p].add(wi)
                    dirty_pairs.add(p)

            for p in dirty_pairs:
                cnt = pair_counts.get(p, 0)
                if cnt >= min_frequency:
                    heapq.heappush(heap, (-cnt, p))

        return tok

    def _encode_bytes_chunk(self, raw: bytes) -> tuple[int, ...]:
        cached = self._chunk_cache.get(raw)
        if cached is not None:
            return cached

        ids = [BYTE_OFFSET + b for b in raw]
        if len(ids) >= 2 and self._merge_rank:
            merge_rank = self._merge_rank
            merge_to_id = self._merge_to_id
            while len(ids) >= 2:
                best_rank: int | None = None
                best_pair: tuple[int, int] | None = None
                for i in range(len(ids) - 1):
                    pair = (ids[i], ids[i + 1])
                    rank = merge_rank.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank = rank
                        best_pair = pair
                if best_pair is None:
                    break
                new_id = merge_to_id[best_pair]
                a, b = best_pair
                merged: list[int] = []
                i = 0
                n = len(ids)
                while i < n:
                    if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(ids[i])
                        i += 1
                ids = merged

        result = tuple(ids)
        if len(self._chunk_cache) < 262_144:
            self._chunk_cache[raw] = result
        return result

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        allow_special: bool = True,
    ) -> list[int]:
        """Encode arbitrary Unicode text into token IDs (zero <UNK>)."""
        out: list[int] = [BOS_ID] if add_bos else []
        if not text:
            if add_eos:
                out.append(EOS_ID)
            return out

        pieces = _SPECIAL_PATTERN.split(text) if allow_special else [text]
        for piece in pieces:
            if not piece:
                continue
            if allow_special and piece in SPECIAL_TOKENS:
                out.append(SPECIAL_TOKENS[piece])
                continue
            for match in self._chunk_re.finditer(piece):
                raw = match.group(0).encode("utf-8")
                out.extend(self._encode_bytes_chunk(raw))

        if add_eos:
            out.append(EOS_ID)
        return out

    def decode(self, ids: Sequence[int], *, skip_special: bool = True) -> str:
        """Decode token IDs safely back into a UTF-8 string."""
        parts: list[str] = []
        byte_buf = bytearray()

        def _flush() -> None:
            if byte_buf:
                parts.append(bytes(byte_buf).decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            idx = int(tid)
            if idx in ID_TO_SPECIAL:
                if not skip_special:
                    _flush()
                    parts.append(ID_TO_SPECIAL[idx])
                continue
            chunk = self._id_to_bytes.get(idx)
            if chunk is not None:
                byte_buf.extend(chunk)
        _flush()
        return "".join(parts)

    def encode_chat_turn(
        self,
        user_text: str,
        ai_text: str | None = None,
        *,
        thought_text: str | None = None,
        system_text: str | None = None,
        add_bos: bool = True,
        add_eos: bool = True,
        start_thinking: bool = False,
        autonomous: bool = False,
    ) -> list[int]:
        """Format a conversation turn cleanly using atomic structural special tokens.

        Backward-compatible thinking layout uses existing atomic MEM_ID (6) before AI_ID (4):
          - Direct reply:  <BOS> <USER> u <AI> a <EOS>
          - Thought reply: <BOS> <USER> u <MEM> thought <AI> a <EOS>
          - Autonomous:    <BOS> <USER> u   (model itself decides next token: <MEM> vs <AI>)
        """
        ids: list[int] = [BOS_ID] if add_bos else []
        if system_text:
            ids.append(SYS_ID)
            ids.extend(self.encode(system_text, allow_special=False))
        ids.append(USER_ID)
        ids.extend(self.encode(user_text, allow_special=False))

        if thought_text is not None:
            ids.append(MEM_ID)
            ids.extend(self.encode(thought_text, allow_special=False))
            ids.append(AI_ID)
            if ai_text is not None:
                ids.extend(self.encode(ai_text, allow_special=False))
                if add_eos:
                    ids.append(EOS_ID)
            return ids

        if autonomous and ai_text is None:
            return ids

        if start_thinking and ai_text is None:
            ids.append(MEM_ID)
            return ids

        ids.append(AI_ID)
        if ai_text is not None:
            ids.extend(self.encode(ai_text, allow_special=False))
            if add_eos:
                ids.append(EOS_ID)
        return ids

    def encode_multi_turn(
        self,
        turns: Sequence[tuple[str, str] | tuple[str, str | None, str]],
    ) -> list[int]:
        """Encode multi-turn dialogue [(user, ai) or (user, thought, ai), ...] as one sequence."""
        ids: list[int] = [BOS_ID]
        for turn in turns:
            if len(turn) == 3:
                user_text, thought_text, ai_text = turn
            else:
                user_text, ai_text = turn
                thought_text = None
            ids.append(USER_ID)
            ids.extend(self.encode(user_text, allow_special=False))
            if thought_text:
                ids.append(MEM_ID)
                ids.extend(self.encode(thought_text, allow_special=False))
            ids.append(AI_ID)
            ids.extend(self.encode(ai_text, allow_special=False))
            ids.append(SEP_ID)
        if ids and ids[-1] == SEP_ID:
            ids[-1] = EOS_ID
        else:
            ids.append(EOS_ID)
        return ids

    def encode_conversation_prompt(
        self,
        user_text: str,
        *,
        recent_turns: Sequence[tuple[str, str]] | None = None,
        anchor_turns: Sequence[tuple[str, str]] | None = None,
        autonomous: bool = True,
        start_thinking: bool = False,
        max_history_tokens: int | None = None,
    ) -> list[int]:
        """Encode current user prompt with adaptive multi-turn working memory + long-range salient anchors.

        Uses the exact same structural tokens as encode_multi_turn:
            <BOS> <USER> u1 <AI> a1 <SEP> ... <USER> current_u  (model autonomously emits <MEM> or <AI>)
        When max_history_tokens is set, reserves up to 20% for salient earlier anchor_turns (from the
        8K-128K short-term stream) and fills the remaining >=80% with newest verbatim recent_turns.
        Long-term memory still lives inside live VRAM dynamic fast weights across all sessions.
        """
        if not recent_turns and not anchor_turns:
            return self.encode_chat_turn(
                user_text,
                ai_text=None,
                add_bos=True,
                add_eos=False,
                start_thinking=start_thinking,
                autonomous=autonomous,
            )

        def _encode_pair(prev_u: str, prev_a: str) -> list[int] | None:
            pu = prev_u.strip()
            pa = prev_a.strip()
            if not pu or not pa:
                return None
            t_ids: list[int] = [USER_ID]
            t_ids.extend(self.encode(pu, allow_special=False))
            t_ids.append(AI_ID)
            t_ids.extend(self.encode(pa, allow_special=False))
            t_ids.append(SEP_ID)
            return t_ids

        encoded_recent: list[list[int]] = []
        recent_keys: set[tuple[str, str]] = set()
        for prev_u, prev_a in recent_turns or ():
            t_ids = _encode_pair(prev_u, prev_a)
            if t_ids is not None:
                encoded_recent.append(t_ids)
                recent_keys.add((prev_u.strip(), prev_a.strip()))

        encoded_anchors: list[list[int]] = []
        for anc_u, anc_a in anchor_turns or ():
            key = (anc_u.strip(), anc_a.strip())
            if key in recent_keys:
                continue
            t_ids = _encode_pair(anc_u, anc_a)
            if t_ids is not None:
                encoded_anchors.append(t_ids)

        if max_history_tokens is not None and max_history_tokens > 0:
            anchor_budget = int(max_history_tokens * 0.20) if encoded_anchors else 0
            kept_anchors: list[list[int]] = []
            used_anchors = 0
            for t_ids in encoded_anchors:
                if used_anchors + len(t_ids) > anchor_budget:
                    break
                kept_anchors.append(t_ids)
                used_anchors += len(t_ids)

            recent_budget = max(1, max_history_tokens - used_anchors)
            kept_recent: list[list[int]] = []
            used_recent = 0
            for t_ids in reversed(encoded_recent):
                if kept_recent and used_recent + len(t_ids) > recent_budget:
                    break
                if not kept_recent and len(t_ids) > recent_budget:
                    # Keep the most recent turn even if slightly long by trimming AI tail gently
                    kept_recent.append(t_ids[: max(2, recent_budget - 1)] + [SEP_ID])
                    break
                kept_recent.append(t_ids)
                used_recent += len(t_ids)
            kept_recent.reverse()
            encoded_turns = kept_anchors + kept_recent
        else:
            encoded_turns = encoded_anchors + encoded_recent

        ids: list[int] = [BOS_ID]
        for t_ids in encoded_turns:
            ids.extend(t_ids)
        ids.append(USER_ID)
        ids.extend(self.encode(user_text, allow_special=False))
        if autonomous:
            return ids
        ids.append(MEM_ID if start_thinking else AI_ID)
        return ids

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "regex_version": self.regex_version,
            "base_vocab_size": BASE_VOCAB_SIZE,
            "special_tokens": SPECIAL_TOKENS,
            "merges": [[a, b] for a, b in self.merges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ByteBPETokenizer:
        merges = [(int(a), int(b)) for a, b in data.get("merges", ())]
        # Missing regex_version defaults to legacy "v1" for 100% Adhara2 checkpoint compatibility
        rv = str(data.get("regex_version") or "v1")
        return cls(merges=merges, regex_version=rv)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> ByteBPETokenizer:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
