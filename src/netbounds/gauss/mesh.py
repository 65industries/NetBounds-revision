"""Exact cover by time slabs. A grid's last entry counts steps *inside* its slab."""

import math
from itertools import accumulate, product

import torch


class Cover:
    def __init__(self, plan, s, device):
        if isinstance(plan, dict):
            side, ends, grids = plan["side"], plan["ends"], plan["grids"]
        else:
            side = 1
            ends, grids = zip(*plan) if plan else ([], [])
        if (
            type(side) is not int
            or side < 1
            or 256 % side
            or len(grids) != len(ends) * side ** (s - 1)
        ):
            raise ValueError("incomplete regional grids")
        self.side = side
        step = 256 // side
        left = 0
        rows = []
        counts = []
        self.grids = grids
        for end in ends:
            if type(end) is not int or not left < end <= 256:
                raise ValueError("invalid slab")
            for xyz in product(range(0, 256, step), repeat=s - 1):
                g = grids[len(rows)]
                if len(g) != s or any(type(n) is not int or not 1 <= n <= 2**15 for n in g):
                    raise ValueError("invalid grid")
                counts.append(math.prod(g))
                rows.append([*g, *xyz, left, *([step] * (s - 1)), end - left])
            left = end
        if left != 256 or sum(counts) >= 2**62:
            raise ValueError("incomplete cover or integer overflow")
        self.plan = plan
        self.s = s
        self.count = sum(counts)
        self.offset = torch.tensor([0, *accumulate(counts)], device=device, dtype=torch.int64)
        self.rows = torch.tensor(rows, device=device, dtype=torch.int64)

    def boxes(self, slab, local):
        g, start, size = self.rows[slab].chunk(3, dim=1)
        # Mixed radix, last axis fastest. All divisions on indices are exact integer operations.
        ids = []
        for n in reversed(g.unbind(1)):
            ids.append(local % n)
            local = torch.div(local, n, rounding_mode="floor")
        idx = torch.stack(ids[::-1], 1).float()
        widths = g.float().reciprocal()
        widths *= size.float() * (1 / 256)
        y = (idx + 0.5) * widths
        y += start.float() * (1 / 256)
        return y, widths * 0.5, widths.prod(1)

    def batch(self, start, stop):
        if not 0 <= start < stop <= self.count:
            raise ValueError("bad interval")
        rank = torch.arange(start, stop, device=self.rows.device, dtype=torch.int64)
        slab = torch.bucketize(rank, self.offset[1:-1], right=True)
        return self.boxes(slab, rank - self.offset[slab])
