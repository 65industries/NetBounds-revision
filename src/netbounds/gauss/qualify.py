"""Profiles for the grid search, A10 warm-up and an independent cell check."""

import math

import torch

from . import jets, rule
from .evaluate import DEVICE, Cover, clock

# Each time-slab profile lists the isotropic spatial count and the approximate
# time resolution per UNIT time. Round the latter to full steps in each slab.
EDGES = [1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 128, 192, 256]
HEAT = [
    (36, 680),
    (36, 590),
    (35, 500),
    (34, 425),
    (32, 365),
    (31, 310),
    (29, 270),
    (27, 220),
    (25, 170),
    (22, 116),
    (19, 68),
    (16, 42),
    (14, 30),
]


def pilot_plan(case, factor):
    d = int(case[-1])
    if case == "heat3":
        edges, profile = EDGES, HEAT
    elif case == "heat2":
        edges = list(range(32, 257, 32))
        profile = list(zip([38, 34, 30, 28, 26, 24, 22, 20], [220, 164, 136, 112, 96, 84, 72, 64]))
    else:
        edges, profile = [256], [{"wave2": (40, 165), "wave3": (24, 88)}[case]]
    return [
        (v, [round(nx * factor)] * d + [max(1, round(nt * factor * (v - u) / 256))])
        for u, v, (nx, nt) in zip([0] + edges, edges, profile)
    ]


def compare(eng, root):
    net = eng.net
    s = net.s
    y = torch.rand(12, s)
    e = torch.rand_like(y) * 0.007 + 0.001
    y = e + (1 - 2 * e) * y
    y[0] = e[0]
    y[1] = 1 - e[1]
    y[2:5, -1] = e[2:5, -1]
    x, h = y.to(DEVICE), e.to(DEVICE)
    nodes = x[:, None, :] + (h[:, None, :] * (1 / 3**0.5)) * eng.sg
    f = eng.residual(nodes.flatten(0, 1))
    gpu = (*eng.curvature(x, h), f, eng.evaluate(x, h))
    ref = rule.load(net.case, root=root)
    cpu = jets.curvature(ref, y.double(), e.double())
    values = jets.residual(ref, nodes.cpu().double().flatten(0, 1))
    expected = (
        *cpu,
        values,
        rule.densities(values.view(len(y), -1), rule.signs(y.double()), e.double(), *cpu),
    )
    errors = {}
    for key, actual, want in zip(("H", "a", "rho", "F", "density"), gpu, expected):
        if actual.dtype != torch.float32 or actual.device != DEVICE:
            raise ArithmeticError("expected CUDA float32")
        err = (actual.cpu().double() - want).abs().amax().item()
        scale = want.abs().amax().item()
        errors[key] = [err, scale]
        if not math.isfinite(err) or err > (2.0e-5 if key == "F" else 1.0e-7) + 0.002 * scale:
            raise ArithmeticError((net.case, key, errors))
    return errors


def screen(eng, batch):
    case = eng.net.case
    trial = [[256, [64, 128]]] if eng.s == 2 else pilot_plan(case, 1.5)
    cover = Cover(trial, eng.s, DEVICE)
    y, e, _ = cover.batch(0, batch)
    eng.evaluate(y, e)
    rates = []
    for _ in range(3):
        t = clock()
        y, e, v = cover.batch(0, batch)
        z = (eng.evaluate(y, e) * v[:, None]).sum(0).cpu()
        rates.append(clock() - t)
        if not torch.isfinite(z).all():
            raise ArithmeticError("nonfinite warm-up")
    print(
        "batch",
        batch,
        "ns",
        rates,
        "peak MiB",
        torch.cuda.max_memory_reserved() // 2**20,
        flush=True,
    )
    return rates
