"""Independent checks of the corrected cell rule, masked operator and saved covers."""

import hashlib
import math
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
from netbounds.gauss import benchmark, design, gpu, rule  # noqa: E402
from netbounds.gauss.receipts import load_result, measurements  # noqa: E402

pytestmark = pytest.mark.torch
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_two_examples():
    for s, expected in [(1, 341 / 1260), (2, 4 / 135)]:
        e = torch.ones(1, s, dtype=torch.float64)
        signs = rule.signs(e)
        z = signs / math.sqrt(3)
        a = e.new_zeros(1, s, s)
        if s == 1:
            vals = z[:, 0] - z[:, 0] ** 3 / 6
            a[0, 0, 0] = -1
        else:
            vals = z[:, 0] * (z[:, 1] ** 2 - 1 / 3)
            a[0, 1, 0] = 2
        result = rule.densities(vals[None], signs, e, 0 * e, a, 0 * e)[0]
        for k in (0, 1, 2):
            assert result[k].item() == pytest.approx(expected, abs=1e-14)
        if s == 1:
            assert result[1] < vals.square().mean()
        assert result[3] == 0


@pytest.mark.parametrize("s", [2, 3, 4])
def test_polynomial_square(s):
    # Independently integrate the corrected polynomial, including all mixed terms.
    rng = np.random.default_rng(s)
    x, w = np.polynomial.legendre.leggauss(4)
    z = np.array(list(product(x, repeat=s)))
    weights = np.prod(list(product(w / 2, repeat=s)), axis=1)
    e, h, rho = rng.uniform(0.03, 0.4, (3, s))
    a = rng.normal(size=(s, s))
    f = rng.normal(size=2**s)
    sg = np.array(list(product([-1, 1], repeat=s)))
    p = np.prod((1 + math.sqrt(3) * z[:, None, :] * sg) / 2, axis=2) @ f
    p += ((z * z - 1 / 3) * e**2 / 2 * (h + z @ a.T - 2 / 3 * z * a.diagonal())).sum(1)
    q = weights @ (p * p)
    delta = (e * e) @ rho / math.sqrt(45)
    y = torch.tensor(e[None])
    vals = rule.densities(
        torch.tensor(f[None]),
        rule.signs(y),
        y,
        torch.tensor(h[None]),
        torch.tensor(a[None]),
        torch.tensor(rho[None]),
    )
    np.testing.assert_allclose(
        vals[0].numpy(),
        [max(0, q**0.5 - delta) ** 2, q, (q**0.5 + delta) ** 2, 2 * q**0.5 * delta + delta**2],
        rtol=2e-14,
    )


def test_loader():
    assert len(rule.CASES) == 6
    for case in rule.CASES:
        net = rule.load(case)
        assert len(net.layers) == (4 if case == "wave3" else int(case[-1]) + 2)
        assert all(t.dtype == torch.float32 for layer in net.layers for t in layer)
        assert net.target > 0


def differentiated(net, x):
    """Different path: AD of the complete trial function, not of its factors."""
    x = x.detach().requires_grad_()
    v = x
    for w, b in net.layers[:-1]:
        v = torch.tanh(v @ w.double().T + b.double())
    w, b = net.layers[-1]
    v = (v @ w.double().T + b.double()).flatten()
    for xi in x.T[:-1]:
        v = v * (xi * (1 - xi))

    def D(t):
        return torch.autograd.grad(t.sum(), x, create_graph=True)[0]

    def diag(t):
        return torch.stack([D(g)[:, i] for i, g in enumerate(D(t).T)], 1)

    d2 = diag(v)
    r = D(v)[:, -1] - 0.1 * d2[:, :-1].sum(1) if net.heat else d2[:, -1] - d2[:, :-1].sum(1)
    return r.detach(), diag(r).detach()


@pytest.mark.parametrize("case", list(rule.CASES))
def test_jet(case):
    from netbounds.gauss.jets import curvature, residual

    net = rule.load(case)
    torch.manual_seed(781)
    e = torch.rand(3, net.s, dtype=torch.float64) * 0.003 + 0.0005
    y = torch.rand_like(e) * (1 - 2 * e) + e
    y[0] = e[0]
    y[1] = 1 - e[1]
    r, H = differentiated(net, y)
    torch.testing.assert_close(residual(net, y), r, rtol=2e-10, atol=3e-11)
    h, a, rho = curvature(net, y, e)
    torch.testing.assert_close(h, H, rtol=2e-10, atol=2e-9)
    assert (rho > 0).all() and (a.abs().sum(1) > 0).all()
    for z in [torch.ones_like(y), -torch.ones_like(y), 2 * torch.rand_like(y) - 1]:
        _, actual = differentiated(net, y + e * z)
        defect = (actual - h - (a * z[:, None]).sum(2)).abs()
        assert (defect <= rho).all()


def test_splits():
    from netbounds.gauss.jets import keys, partitions

    assert [len(list(partitions(tuple(range(k))))) for k in range(5)] == [1, 1, 2, 5, 15]
    for d in (2, 3, 4):
        for p in keys(d):
            for term in partitions(p):
                assert all(piece in keys(d) for piece in term)


def test_kernel_plan():
    from netbounds.gauss.gpu import source

    for s in (2, 3, 4):
        code = source(s)
        assert "chain(" in code and "point(" in code
        assert "REPLACE_" not in code


def test_cover():
    from netbounds.gauss.mesh import Cover

    cover = Cover([(1, [2, 1, 1]), (256, [1, 3, 5])], 3, "cpu")
    assert cover.count == 17
    parts = [cover.batch(k, min(k + 4, cover.count)) for k in range(0, 17, 4)]
    y, e, vol = (torch.cat(v) for v in zip(*parts))
    assert (y.dtype, e.dtype, vol.dtype) == (torch.float32,) * 3
    assert vol.sum().item() == pytest.approx(1.0)
    assert torch.allclose((2 * e).prod(1), vol)
    expected = []
    left = 0
    for end, grid in cover.plan:
        for ix in product(*(range(n) for n in grid)):
            x = [(k + 0.5) / n for k, n in zip(ix, grid)]
            x[-1] = (left + (end - left) * x[-1]) / 256
            expected.append(x)
        left = end
    torch.testing.assert_close(y, torch.tensor(expected))
    for plan in [
        [(257, [1, 2])],
        [(256, [1])],
        [(256, [1, 0])],
        [(2, [1, 1])],
        [(5, [1, 1]), (5, [1, 2]), (256, [1, 1])],
    ]:
        with pytest.raises(ValueError):
            Cover(plan, 2, "cpu")


def test_regions():
    from netbounds.gauss.mesh import Cover

    plan = dict(side=2, ends=[64, 256], grids=[[2, 1, 3], [1, 1, 2]] * 4)
    cv = Cover(plan, 3, "cpu")
    y, e, vol = cv.batch(0, cv.count)
    expected = []
    for t0, t1 in [(0, 0.25), (0.25, 1.0)]:
        for a, b in product(range(2), repeat=2):
            nx, _, nt = plan["grids"][b]
            for i, j in product(range(nx), range(nt)):
                expected.append(
                    [0.5 * (a + (i + 0.5) / nx), 0.5 * (b + 0.5), t0 + (j + 0.5) / nt * (t1 - t0)]
                )
    torch.testing.assert_close(y, torch.tensor(expected))
    assert vol.sum().item() == pytest.approx(1.0)
    assert torch.allclose((2 * e).prod(1), vol)
    for fault in [dict(side=3), dict(ends=[65, 250]), dict(grids=plan["grids"][:-1])]:
        with pytest.raises(ValueError):
            Cover(plan | fault, 3, "cpu")


def test_bernstein_caps():
    # For the tanh derivatives, verify the exact constants on [0,1] by parity.
    p = [0, 1]
    for k, cap in enumerate(("1", ".77", "2", "4.1", "16", "82", "272"), 1):
        derivative = [j * p[j] for j in range(1, len(p))]
        p = [a - b for a, b in zip(derivative + [0, 0], [0, 0] + derivative)]
        n = len(p) - 1
        assert n == k + 1 and all(c == 0 for c in p[1 - n % 2 :: 2])
        for a in range(64):
            c = [
                sum(Fraction(p[j] * comb(j, r) * a ** (j - r), 64**j) for j in range(r, n + 1))
                for r in range(n + 1)
            ]
            for i in range(n + 1):
                b = sum(c[r] * Fraction(comb(i, r), comb(n, r)) for r in range(i + 1))
                assert abs(b) <= Fraction(cap)


def test_allocation():
    # Cheap broad boxes are admissible only where they fit the budget.
    costs = torch.tensor([[2.0, 2.0, 2.0], [5.0, 5.0, 5.0]])
    err = torch.tensor([[4.0, 2.0, 0.5], [1.0, 0.5, 0.1]])
    assert design.allocate(costs, err, 2.1) == [1, 1, 0]
    with pytest.raises(ValueError):
        design.allocate(costs, err, 1.0)


@pytest.mark.parametrize("case", list(rule.CASES))
def test_archived_evaluation(case):
    from netbounds.gauss.mesh import Cover

    r, meta = load_result(ROOT, case)
    s = rule.CASES[case].d + 1
    assert gpu.FLAGS == measurements(ROOT)["execution"]["flags"]
    assert hashlib.sha256(gpu.source(s).encode()).hexdigest() == meta["cuda_source_sha256"]
    if s > 2:
        side, ends, grids = design.menu(case)
        selection = [grids[j][b] for b, j in enumerate(meta["selected_grid_ids"])]
        assert dict(side=side, ends=ends, grids=selection) == r["plan"]
    cover = Cover(r["plan"], s, "cpu")
    assert cover.count == r["cells"]
    first, first_e, _ = cover.batch(0, 1)
    last, last_e, _ = cover.batch(cover.count - 1, cover.count)
    torch.testing.assert_close(first, first_e)
    torch.testing.assert_close(last + last_e, torch.ones_like(last))
    # The order of CPU vector reductions can vary between architectures.
    totals = torch.tensor(r["tiles"], dtype=torch.float32).sum(0).numpy()
    saved = np.array(r["totals"], dtype=np.float32)
    np.testing.assert_array_max_ulp(totals, saved, maxulp=4)
    assert np.sqrt(saved[:3]).tolist() == [r["L"], r["Q"], r["U"]]
    assert benchmark.same_result(r | {"ns": r["ns"] + 1}, r)
    assert not benchmark.same_result(r | {"U": r["U"] + 1e-12}, r)


def test_search_does_not_replace_a_directory(tmp_path):
    with pytest.raises(FileExistsError):
        benchmark.reproduce_gauss(ROOT, "heat1", tmp_path, True)
    assert not list(tmp_path.iterdir())
