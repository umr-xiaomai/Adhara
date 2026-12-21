"""Rank-strided packed token windows over a bounded working set."""
from __future__ import annotations

import hashlib
import mmap
import sys
from pathlib import Path

import torch

from .config import BOS_ID


class TokenShards:
    """Little-endian int32 token files in order. Only the current shard is mapped."""

    def __init__(self, paths):
        if sys.byteorder != "little":
            raise ValueError("packed shards require a little-endian host")
        self.paths = tuple(Path(p) for p in paths)
        sizes = [p.stat().st_size for p in self.paths]
        if not sizes or any(n <= 0 or n % 4 for n in sizes):
            raise ValueError("expected nonempty int32 token files")
        self.sizes = [n // 4 for n in sizes]
        self.shard = self.offset = self.epoch = 0
        self._view = None
        self._signature = None

    def _advance(self, n):
        while n >= self.sizes[self.shard] - self.offset:
            n -= self.sizes[self.shard] - self.offset
            self.shard = (self.shard + 1) % len(self.paths)
            self.epoch += int(self.shard == 0)
            self._view = None
            self.offset = 0
        self.offset += n

    def _read(self, n):
        out = torch.empty(n, dtype=torch.long)
        start = 0
        while start < n:
            window = 1 << 20
            position = self.offset % window
            if self._view is None or self._view[0] != self.offset // window:
                base = self.offset - position
                mapped = min(window, self.sizes[self.shard] - base)
                with self.paths[self.shard].open("rb") as source:
                    mapping = mmap.mmap(source.fileno(), length=mapped*4, access=mmap.ACCESS_COPY, offset=base*4)
                self._view = (base // window, torch.frombuffer(mapping, dtype=torch.int32))
            take = min(n - start, len(self._view[1]) - position)
            out[start:start + take].copy_(self._view[1][position:position + take])
            start += take
            self._advance(take)
        return out

    def batch(self, batch_size, length, device, rank=0, world=1):
        count = batch_size * length
        if not 0 <= rank < world or count < 1:
            raise ValueError("invalid rank or batch geometry")
        self._advance(rank * count)
        x = self._read(count)
        # Peek one token before stepping over the rest of the global batch.
        start = (self.shard, self.offset, self.epoch, self._view)
        last = self._read(1)
        self.shard, self.offset, self.epoch, self._view = start
        self._advance((world - rank - 1) * count)
        y = torch.cat((x[1:], last))
        return x.view(batch_size, length).to(device), y.masked_fill(y == BOS_ID, -100).view(batch_size, length).to(device)

    def state_dict(self):
        if self._signature is None:
            self._signature = []
            for file in self.paths:
                with file.open("rb") as src:
                    h = hashlib.sha256()
                    for block in iter(lambda: src.read(1 << 20), b""):
                        h.update(block)
                    self._signature.append(h.hexdigest())
        return dict(shard=self.shard, offset=self.offset, epoch=self.epoch, signature=self._signature)

    def load_state_dict(self, state):
        i, pos = state["shard"], state["offset"]
        if (state["signature"] != self.state_dict()["signature"] or not 0 <= i < len(self.paths)
                or not 0 <= pos < self.sizes[i] or state["epoch"] < 0):
            raise ValueError("invalid cursor or changed token shards")
        self.shard, self.offset, self.epoch = i, pos, state["epoch"]
        self._view = None
