"""Checkpoint loading and corrected tensor Gauss cell densities. Time is last."""

import hashlib
import io
from dataclasses import dataclass
from itertools import product

import torch

from ..data import repository_root, safe_path
from .receipts import CASES, baseline, measurements


@dataclass(frozen=True)
class Network:
    case: str
    layers: tuple
    target: float

    @property
    def heat(self):
        return self.case.startswith("heat")

    @property
    def s(self):
        return self.layers[0][0].shape[1]


def checked(path, digest):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"wrong input bytes: {path}")
    return blob


def authority(case, root=None):
    root = repository_root(root)
    return baseline(root, case, measurements(root)["cases"][case])


def load(case, device="cpu", root=None):
    root = repository_root(root)
    spec = CASES[case]
    row = authority(case, root)
    width, s, depth = spec.width, spec.d + 1, spec.L
    path = safe_path(root, spec.checkpoint)
    state = torch.load(
        io.BytesIO(checked(path, spec.checkpoint_sha256)), weights_only=True, map_location="cpu"
    )
    storage = torch.float64
    if case == "wave3":
        if state["epoch"] != 317837 or state["config"]["LAMBDA_IC_GRAD"] != 0:
            raise ValueError("wrong Wave 3D selection")
        state = state["model_state_dict"]
        storage = torch.float32
    layers = []
    for i in range(depth + 1):
        key = f"hidden_layers.{i}" if i < depth else "output_layer"
        w, b = state.pop(key + ".weight"), state.pop(key + ".bias")
        out = width if i < depth else 1
        if (
            w.shape != (out, width if i else s)
            or b.shape != (out,)
            or w.dtype != storage
            or b.dtype != storage
        ):
            raise ValueError(key)
        pair = tuple(t.to(device=device, dtype=torch.float32).contiguous() for t in (w, b))
        if not all(t.isfinite().all() for t in pair):
            raise ValueError("nonfinite parameter")
        layers.append(pair)
    if state:
        raise ValueError("unexpected checkpoint keys")
    return Network(case, tuple(layers), row["moment_cross_l2"])


def signs(e):
    return e.new_tensor(list(product((-1, 1), repeat=e.shape[-1])))


def densities(samples, sg, e, H, a, rho):
    """Return [lower², Q, upper², E] per unit volume. Never clip signed Q.

    a[b,i,j] multiplies normalized z_j in the model of physical phi_ii.
    Only the *lower* norm uses the positive part. Nonfinite results or
    inconsistent bounds must fail the full-cover reduction.
    """
    diag = a.diagonal(dim1=-2, dim2=-1)
    off = a - torch.diag_embed(diag)
    A2 = H.square() + off.square().sum(-1) / 3 + (11 / 189) * diag.square()
    m = (samples[:, :, None] * sg).mean(1)
    e2 = e.square()
    correction = (4 * 3**0.5 / 135) * e2 * diag * m + (1 / 45) * e2.square() * A2
    Q = samples.square().mean(1) + correction.sum(1)
    r = (e2 * rho).sum(1) * (1 / 45**0.5)
    q = Q.sqrt()
    return torch.stack(((q - r).clamp_min(0).square(), Q, (q + r).square(), r * (2 * q + r)), 1)
