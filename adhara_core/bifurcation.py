"""Flat local compute rows. Negative member IDs never collide with growing pages."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class BifurcationChildren(nn.Module):
    names = ("U", "G", "V", "E")

    def __init__(self, cfg, ref, count=0):
        super().__init__()
        if not 0 <= count <= cfg.max_bifurcation_children:
            raise ValueError("local capacity exceeded")
        self.count = count
        d, r, k = cfg.d_model, cfg.unit_rank, cfg.d_routing
        for name, shape in zip(self.names, ((r, d), (r, d), (d, r), (k, r))):
            self.register_parameter(name, nn.Parameter(ref.new_empty(count, *shape)) if count else None)
        for name, dtype, shape in (
            ("root_group_id", torch.long, ()), ("source_member_id", torch.long, ()),
            ("direction", torch.float32, (k,)), ("threshold", torch.float32, ()),
            ("active_mask", torch.bool, ()),
        ):
            self.register_buffer(name, torch.empty((count, *shape), device=ref.device, dtype=dtype),
                                 persistent=bool(count))
        self._table = None

    def __len__(self):
        return self.count

    def _apply(self, fn, recurse=True):
        directions, thresholds = self.direction, self.threshold
        super()._apply(fn, recurse)
        self.direction = directions.to(device=self.direction.device)
        self.threshold = thresholds.to(device=self.threshold.device)
        self._table = None
        return self

    def fetch_weights(self, ids, dtype):
        return tuple(getattr(self, name).index_select(0, ids).to(dtype) for name in self.names)

    @staticmethod
    def tangent(direction, key):
        key = F.normalize(key.float(), dim=0)
        v = torch.as_tensor(direction, device=key.device, dtype=torch.float32)
        if v.shape != key.shape:
            raise ValueError("invalid split direction")
        v = v - torch.dot(v, key) * key
        if not torch.isfinite(v).all() or v.norm() < 1e-6:
            raise ValueError("degenerate tangent")
        return F.normalize(v, dim=0)

    def ancestry(self, source):
        depth = 0
        while source < 0:
            row = -1 - source
            if row >= self.count or not self.active_mask[row]:
                raise ValueError("invalid or inactive source member")
            source = int(self.source_member_id[row])
            depth += 1
            if depth > self.count:
                raise ValueError("invalid local cycle")
        return source, depth

    def validate(self, pool):
        """Check saved ancestry before routing; earlier rows may never point forward."""
        self._table = None
        if not self.count:
            return
        if (not torch.isfinite(self.threshold).all() or not torch.isfinite(self.direction).all()
                or (self.direction.norm(dim=1)-1).abs().max() > 1e-4):
            raise ValueError("invalid local routing plane")
        roots = self.root_group_id.tolist()
        active = self.active_mask.tolist()
        depths = []
        for i, source in enumerate(self.source_member_id.tolist()):
            root = roots[i]
            if not 0 <= root < pool.total_slots:
                raise ValueError("invalid root group")
            if source >= 0:
                if source != root:
                    raise ValueError("inconsistent root group")
                depth = 1
            else:
                row = -1-source
                if row >= i or roots[row] != root or (active[i] and not active[row]):
                    raise ValueError("invalid child ancestry")
                depth = depths[row]+1
            if depth > pool.config.max_bifurcation_depth:
                raise ValueError("local depth exceeded")
            depths.append(depth)

    @torch.no_grad()
    def append(self, pool, source, direction, threshold):
        root, depth = self.ancestry(source)
        if (root >= pool.total_slots or depth >= pool.config.max_bifurcation_depth
                or not math.isfinite(threshold) or abs(threshold) > torch.finfo(torch.float32).max):
            raise ValueError("invalid source, threshold or depth")
        i, j = divmod(root, pool.page_size)
        page = pool.pages[i]
        if not page.active_mask[j] or page.writable_mask[j]:
            raise ValueError("source must be an active locked unit")
        vector = self.tangent(direction, page.k_in[j])
        new = type(self)(pool.config, page.k_in, self.count + 1)
        if self.count:
            for name, old in self.state_dict().items():
                getattr(new, name)[:-1].copy_(old)
        weights = (page.fetch_single_unit_float(j) if source >= 0 else
                   [getattr(self, n)[-1-source] for n in self.names])
        for name, w in zip(self.names, weights):
            getattr(new, name)[-1].copy_(w)
        new.root_group_id[-1] = root
        new.source_member_id[-1] = source
        new.direction[-1].copy_(vector)
        new.threshold[-1] = threshold
        new.active_mask[-1] = True
        return new.train(pool.training)

    @torch.no_grad()
    def select(self, roots, states, total, max_depth):
        # The first matching sibling wins. A later split cannot steal a previously
        # assigned region. Test only children of actual hits, never the full bank.
        if not self.count:
            return roots, torch.zeros_like(roots)
        if self._table is None or self._table.size(0) != total + self.count:
            groups = {}
            for i, src in enumerate(self.source_member_id.tolist()):
                index = src if src >= 0 else total - 1 - src
                groups.setdefault(index, []).append(i)
            width = max(map(len, groups.values()))
            table = torch.full((total + self.count, width), -1, dtype=torch.long)
            for index, children in groups.items():
                table[index, :len(children)] = torch.tensor(children)
            self._table = table.to(roots.device)
        members = roots.flatten().clone()
        probes = torch.zeros_like(members)
        slots = torch.arange(members.numel(), device=roots.device)
        state = states.flatten(0, 1).float()
        for _ in range(max_depth):
            selected = members[slots]
            rows = torch.where(selected < 0, total - 1 - selected, selected)
            candidates = self._table[rows]
            hits, cols = torch.where((candidates >= 0) & self.active_mask[candidates])
            if not hits.numel():
                break
            indices = candidates[hits, cols]
            at = slots[hits]
            probes.index_add_(0, at, torch.ones_like(at))
            scores = (state[at // roots.size(-1)] * self.direction[indices]).sum(-1)
            accepted = scores > self.threshold[indices]
            winners = torch.full_like(slots, self.count)
            winners.scatter_reduce_(0, hits[accepted], indices[accepted], reduce="amin")
            ok = winners != self.count
            slots = slots[ok]
            members[slots] = -1 - winners[ok]
        return members.view_as(roots), probes.view_as(roots)


def reference_dispatch(pool, x, members, gates, ablate, overrides, seq_len):
    """A fixed shape per seat and fixed reduction order, independent of membership."""
    n, k = members.shape
    outputs = []
    ids = members.flatten()
    d, r, h = pool.d_model, pool.unit_rank, pool.d_routing
    # Even elementwise kernels can switch vectorization at a bucket boundary.
    # Gather first and do every arithmetic operation in the original seat order.
    chunk = max(1, min(1024, (1 << 22)//((3*d+h)*r)))
    for begin in range(0, len(ids), chunk):
        part = ids[begin:begin+chunk]
        tok = torch.arange(begin, begin+len(part), device=x.device) // k
        weights = [x.new_empty(len(part), *shape) for shape in ((r,d),(r,d),(d,r),(h,r))]
        for index, page in enumerate([*pool.pages, pool.bifurcation_children]):
            local = -1-part if index == pool.num_pages else part-index*pool.page_size
            size = len(page) if index == pool.num_pages else pool.page_size
            at = torch.where((local >= 0) & (local < size))[0]
            if at.numel():
                for dst, src in zip(weights, page.fetch_weights(local[at], x.dtype)):
                    dst.index_copy_(0, at, src)
        u, g, v, e = weights
        if overrides:
            for uid, record in overrides.items():
                hit = part == uid
                batch = tok[hit] // seq_len
                if "V" in record:
                    v[hit] = record["V"][batch].to(x.dtype)
                if "E" in record:
                    e[hit] = record["E"][batch].to(x.dtype)
        z = x[tok].unsqueeze(-1)
        features = F.normalize(F.silu(torch.bmm(g, z)) * torch.bmm(u, z), dim=1, eps=1e-6)
        features = features * gates.flatten()[begin:begin+len(part), None, None]
        dx = torch.bmm(v, features).squeeze(-1)
        dr = x.new_zeros(len(part), h) if ablate else torch.bmm(e, features).squeeze(-1)
        outputs.append(torch.cat((dx, dr), -1).to(x.dtype))
    return torch.cat(outputs).view(n, k, -1).sum(1).split((d,h), -1)
