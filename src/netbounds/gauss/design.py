"""Choose grids using FP32 pilots, never substitute a sample for a bound."""

import math

import torch

from . import rule
from .evaluate import DEVICE, Cover, clock
from .qualify import pilot_plan


def menu(case):
    # spatial count and time-step count are per region, not global
    d = int(case[-1])
    side = 4
    if case.startswith("heat"):
        profile = pilot_plan(case, 2.85 if d == 3 else 1.65)
    else:
        profile = [(k, [51] * d + [24 if d == 3 else 33]) for k in range(32, 257, 32)]
        if d == 2:
            profile = [(k, [62, 62, 33]) for k, _ in profile]
    shapes = []
    for scale in (
        [0.49, 0.62, 0.75, 0.88, 1.0, 1.16, 1.34, 1.53] if d == 3 else [0.62, 0.81, 1.0, 1.25, 1.55]
    ):
        # Different time-to-space ratios at roughly the same cell count.
        for ratio in [0.46, 0.75, 1.14, 1.85, 3.2] if d == 3 else [0.5, 1.0, 2.0]:
            grids = []
            for _, g in profile:
                x = max(1, round(g[0] / side * scale * ratio ** (-1 / (d + 1))))
                t = max(1, round(g[-1] * scale * ratio ** (d / (d + 1))))
                grids.extend([[x] * d + [t]] * side**d)
            shapes.append(grids)
    return side, [k for k, _ in profile], shapes


def sample(engine, side, ends, grids, draws, seed, batch):
    # Scrambled common points, snapped to actual cells separately for each
    # candidate. Per-axis floor on [0,1) selects a local integer index.
    s = engine.s
    cover = Cover(dict(side=side, ends=ends, grids=grids[0]), s, DEVICE)
    _, origin, size = cover.rows.chunk(3, dim=1)
    scale = size.float() * (1 / 256)
    sobol = torch.quasirandom.SobolEngine(s, scramble=True, seed=seed)
    uv = sobol.draw(draws * len(origin), dtype=torch.float32).view(len(origin), draws, s).to(DEVICE)
    counts = torch.tensor(grids, device=DEVICE, dtype=torch.float32)
    steps = scale[None] / counts
    idx = (counts[:, :, None] * uv).floor().minimum(counts[:, :, None] - 1)
    y = (origin.float() * (1 / 256))[:, None, :] + (idx + 0.5) * steps[:, :, None]
    e = (0.5 * steps)[:, :, None].expand_as(y).reshape(-1, s)
    y = y.reshape(-1, s)
    values = torch.cat(
        [engine.evaluate(y[j : j + batch], e[j : j + batch]) for j in range(0, len(y), batch)]
    )
    mass = values.view(len(grids), len(origin), draws, 4).mean(2) * scale.prod(1)[None, :, None]
    if not mass.isfinite().all() or (mass < 0).any():
        raise ArithmeticError("invalid pilot")
    return mass.cpu(), counts.prod(-1).cpu()


def allocate(cost, error, budget):
    # For each region choose the cheapest cost + multiplier * allowance.
    # Reverse the penalty on cost to keep an initially feasible endpoint.
    error = error / budget
    cost = cost / cost.mean()
    where = torch.arange(error.shape[1])

    def pick(weight):
        which = (error + weight * cost).argmin(0)
        return which, error[which, where].sum().item()

    best, fraction = pick(0.0)
    if fraction > 1:
        raise ValueError("grid menu too coarse")
    lo, hi = 0.0, 1.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        choice, frac = pick(mid)
        if frac <= 1:
            lo, best = mid, choice
        else:
            hi = mid
    return best.tolist()


def tune(engine, batch, root):
    case = engine.net.case
    t0 = clock()
    side, ends, grids = menu(case)
    # The published Q1 estimate only sets a provisional error budget.
    # Neither that estimate nor a pilot integral enters compute().
    baseline = rule.authority(case, root)["affine_l2"]
    budget = engine.net.target**2 - baseline**2
    draws = 16 if engine.s == 4 else 32
    mass, costs = sample(engine, side, ends, grids, draws, 74153, batch)
    errors = mass[:, :, 3]
    trials = []
    factor = 0.82
    for step in range(4):
        ids = allocate(costs, errors, factor * budget)
        chosen = [grids[j][b] for b, j in enumerate(ids)]
        plan = dict(side=side, ends=ends, grids=chosen)
        check, _ = sample(engine, side, ends, [chosen], draws * 8, 98657 + step, batch)
        totals = check.sum((0, 1))
        ratio = totals[3].item() / budget
        trials.append(
            dict(
                factor=factor,
                ids=ids,
                estimated_mass=totals.tolist(),
                cells=sum(math.prod(g) for g in chosen),
            )
        )
        print("independent screening E/budget", ratio, "cells", trials[-1]["cells"], flush=True)
        if ratio <= 0.89:
            break
        factor *= 0.79 / ratio
    else:
        raise RuntimeError("no conservative grid")
    ns = clock() - t0
    return dict(
        plan=plan,
        ns=ns,
        baseline=baseline,
        budget=budget,
        draws=draws,
        training_cells=draws * len(grids) * len(chosen),
        check_cells=draws * 8 * len(trials) * len(chosen),
        trials=trials,
    )
