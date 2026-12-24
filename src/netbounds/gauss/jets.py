"""Affine derivative reference for differential tests, not GPU timings."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement

import torch


@lru_cache(None)
def keys(s):
    # Submultisets of (i,i,j,j), including (i,i,t) for Heat.
    return [
        p
        for k in range(5)
        for p in combinations_with_replacement(range(s), k)
        if sum((p.count(j) + 1) // 2 for j in set(p)) <= 2
    ]


def partitions(p):
    """Set partitions of labelled positions. Maintain least-index block order."""
    if not p:
        yield ()
        return
    for t in partitions(p[:-1]):
        for j, block in enumerate(t):
            yield t[:j] + (block + p[-1:],) + t[j + 1 :]
        yield t + (p[-1:],)


@dataclass
class Jet:
    v: torch.Tensor  # [batch, units]
    a: torch.Tensor  # [batch, s, units]
    b: torch.Tensor  # [batch, units]

    def D(self):
        return self.a.abs().sum(1) + self.b

    def __add__(self, x):
        return Jet(self.v + x.v, self.a + x.a, self.b + x.b)

    def scale(self, c):
        return Jet(c * self.v, c * self.a, abs(c) * self.b)

    def __mul__(self, x):
        return Jet(
            self.v * x.v,
            self.v[:, None] * x.a + x.v[:, None] * self.a,
            self.v.abs() * x.b + x.v.abs() * self.b + self.D() * x.D(),
        )

    def linear(self, w, bias):
        return Jet(self.v @ w.T + bias, self.a @ w.T, self.b @ w.abs().T)


def poly(k, t):
    # P_{k+1} = (1-X^2) P'_k. Horner in ascending parity.
    c = [0, 1]
    for _ in range(k):
        d = [i * v for i, v in enumerate(c)][1:]
        c = [u - v for u, v in zip(d + [0, 0], [0, 0] + d)]
    y = torch.zeros_like(t)
    for v in reversed(c):
        y = y * t + v
    return y


def activation(x):
    M = (None, None, 0.77, 2.0, 4.1, 16.0, 82.0, 272.0)
    d = x.D()
    v = [poly(k, x.v.tanh()) for k in range(7)]
    result = []
    for k in range(5):
        bound = (v[k + 2].abs() + M[k + 3] * d).clamp_max(M[k + 2])
        slope = (
            v[k + 1] if k < 4 else torch.where(d == 0, 0, (poly(4, (x.v + d).tanh()) - v[4]) / d)
        )
        b = slope.abs() * x.b + bound * d.square() * (0.5 if k < 4 else 1.0)
        result.append(Jet(v[k], slope[:, None] * x.a, b))
    return result


def curvature(net, y, e):
    """Affine models for all physical pure second derivatives of the residual."""
    s = net.s
    w, b = (t.to(y) for t in net.layers[0])
    value = y @ w.T + b
    z = torch.zeros_like(value)
    u = {(): Jet(value, e[:, :, None] * w.T, z)}
    for p in keys(s)[1:]:
        u[p] = Jet(w[:, p[0]].expand_as(z) if len(p) == 1 else z, u[()].a * 0, z)
    for w, b in net.layers[1:]:
        g = activation(u[()])
        next_u = {}
        for p in keys(s):
            acc = None
            for blocks in partitions(p):
                term = g[len(blocks)]
                for block in blocks:
                    term = term * u[block]
                acc = term if acc is None else acc + term
            next_u[p] = acc.linear(w.to(y), 0 if p else b.to(y))
        u = next_u
    for j in range(s - 1):
        x = y[:, j : j + 1]
        dx = torch.zeros_like(u[()].a)
        dx[:, j] = e[:, j : j + 1]
        b = Jet(x * (1 - x), (1 - 2 * x[:, None]) * dx, e[:, j : j + 1].square())
        db = Jet(1 - 2 * x, -2 * dx, 0 * x)
        masked = {}
        for p in u:
            count = p.count(j)
            v = b * u[p]
            rest = list(p)
            if count:
                rest.remove(j)
                v = v + (db * u[tuple(rest)]).scale(count)
            if count >= 2:
                rest.remove(j)
                v = v + u[tuple(rest)].scale(-count * (count - 1))
            masked[p] = v
        u = masked
    rows = []
    for i in range(s):
        v = u[(i, i) + (s - 1,) * (1 if net.heat else 2)]
        for j in range(s - 1):
            v = v + u[tuple(sorted((i, i, j, j)))].scale(-0.1 if net.heat else -1.0)
        rows.append(v)
    return (
        torch.cat([v.v for v in rows], 1),
        torch.stack([v.a[..., 0] for v in rows], 1),
        torch.cat([v.b for v in rows], 1),
    )


def residual(net, x):
    """Independent node evaluator using all diagonal Hessian entries."""
    w, b = (t.to(x) for t in net.layers[0])
    v = x @ w.T + b
    d = w.T.expand(len(x), -1, -1)
    dd = torch.zeros_like(d)
    for w, b in net.layers[1:]:
        g = v.tanh()
        p = (1 - g.square())[:, None]
        dd = (p * (dd - 2 * g[:, None] * d.square())) @ w.to(x).T
        d = (p * d) @ w.to(x).T
        v = g @ w.to(x).T + b.to(x)
    d, dd = d[..., 0], dd[..., 0]
    r = d[:, -1] if net.heat else dd[:, -1]
    lam = 0.1 if net.heat else 1.0
    unit = x[:, :-1] * (1 - x[:, :-1])
    r = (r - lam * dd[:, :-1].sum(1)) * unit.prod(1)
    for j in range(net.s - 1):
        factor = torch.cat([unit[:, :j], unit[:, j + 1 :]], 1).prod(1)
        r -= 2 * lam * factor * ((1 - 2 * x[:, j]) * d[:, j] - v[:, 0])
    return r
