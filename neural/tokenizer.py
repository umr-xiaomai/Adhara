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
    SEP_ID,
    SPECIAL_TOKENS,
    SYS_ID,
    USER_ID,
)

# The serialized "regex_version" field is a legacy wire identifier. Both
# versions now use the same deterministic scanner for training and inference.
_SPECIALS = tuple(sorted(SPECIAL_TOKENS, key=len, reverse=True))


def _pieces(text: str):
    start = 0
    i = text.find("<")
    while i >= 0:
        token = next((t for t in _SPECIALS if text.startswith(t, i)), None)
        if token:
            if start < i:
                yield text[start:i]
            yield token
            start = i + len(token)
            i = text.find("<", start)
        else:
            i = text.find("<", i + 1)
    if start < len(text):
        yield text[start:]


def _identifier(c: str) -> bool:
    return ("A" <= c <= "Z" or "a" <= c <= "z" or c == "_"
            or "\u00c0" <= c <= "\u024f" or "\u0400" <= c <= "\u04ff")


def _chunks(text: str, version: str):
    """Preserve legacy alternation order, chunk limits and ASCII digit handling."""
    v2 = version == "v2"
    i, end = 0, len(text)
    while i < end:
        start = i
        c = text[i]
        i += 1
        if c == "\r" and i < end and text[i] == "\n":
            i += 1
        elif "0" <= c <= "9":
            if not v2:
                while i < end and i - start < 8 and "0" <= text[i] <= "9":
                    i += 1
        elif _identifier(c) or (v2 and c == " " and i < end and _identifier(text[i])):
            if c == " ":
                i += 1
            limit = min(end, i + (31 if v2 else 23))
            while i < limit and (_identifier(text[i]) or text[i] == "'" or (not v2 and "0" <= text[i] <= "9")):
                i += 1
        elif c.isspace() and c not in "\r\n":
            while i < end and text[i].isspace() and text[i] not in "\r\n":
                i += 1
        else:
            for lo, hi, cap in ((chr(0x4e00), chr(0x9fff), 12), ("\u3040", "\u30ff", 12),
                                ("\uac00", "\ud7af", 12), ("\u0600", "\u06ff", 16)):
                if lo <= c <= hi:
                    limit = min(end, start + (64 if v2 else cap))
                    while i < limit and lo <= text[i] <= hi:
                        i += 1
                    break
        yield text[start:i]


class ByteBPETokenizer:
    """Scratch-trainable byte-level BPE tokenizer with full UTF-8 byte fallback."""

    def __init__(self, merges: Sequence[tuple[int, int]] = (), *, regex_version: str = "v1") -> None:
        rv = str(regex_version or "v1").strip().lower()
        if rv not in ("v1", "v2"):
            raise ValueError(f"unsupported tokenizer regex_version={regex_version!r}; expected 'v1' or 'v2'")
        self.regex_version: str = rv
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
        for text in texts:
            if not text:
                continue
            for piece in _pieces(text):
                if not piece or piece in SPECIAL_TOKENS:
                    continue
                for chunk in _chunks(piece, tok.regex_version):
                    raw = chunk.encode("utf-8")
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

        pieces = _pieces(text) if allow_special else [text]
        for piece in pieces:
            if not piece:
                continue
            if allow_special and piece in SPECIAL_TOKENS:
                out.append(SPECIAL_TOKENS[piece])
                continue
            for chunk in _chunks(piece, self.regex_version):
                raw = chunk.encode("utf-8")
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
        autonomous: bool = True,
        start_thinking: bool = False,
        max_history_tokens: int | None = None,
    ) -> list[int]:
        """Fit the newest supplied context before the unmodified current question."""
        if not recent_turns or (max_history_tokens is not None and max_history_tokens <= 0):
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

        encoded_turns = []
        used = 0
        for prev_u, prev_a in reversed(recent_turns):
            turn = _encode_pair(prev_u, prev_a)
            if turn is None:
                continue
            if max_history_tokens is not None and used + len(turn) > max_history_tokens:
                if not encoded_turns and max_history_tokens >= 5:
                    # Keep both roles for the most recent turn, even under a tight budget.
                    ai = turn.index(AI_ID)
                    free = max_history_tokens - 3
                    user_tokens = min(ai - 1, max(free // 2, free - (len(turn) - ai - 2)))
                    encoded_turns.append(turn[:1 + user_tokens] + turn[ai:ai + 1 + free - user_tokens] + [SEP_ID])
                break
            encoded_turns.append(turn)
            used += len(turn)
        ids: list[int] = [BOS_ID]
        for turn in reversed(encoded_turns):
            ids.extend(turn)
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
