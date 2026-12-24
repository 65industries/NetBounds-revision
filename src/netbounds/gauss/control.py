"""Fresh 1D Q1 control on the same A10. Use the upstream cells, FP32 reductions."""

import argparse
import math
from pathlib import Path

import torch

from ..data import repository_root
from ..numerics.model import load_checkpoint
from ..numerics.pde import heat_hyper_taylor_rect_batch, wave_hyper_taylor_rect_batch
from ..numerics.reproduce import _decode_centers
from . import rule
from .evaluate import DEVICE, clock, ready, write


def run(case, model, batch, *, full):
    start = clock()
    grid = (500, 500)
    cells = math.prod(grid) if full else batch
    eps = torch.tensor([0.5 / n for n in grid], device=DEVICE, dtype=torch.float32)
    tiles = []
    for i in range(0, cells, batch):
        y = _decode_centers(i, min(i + batch, cells), grid=grid, device=DEVICE)
        kw = dict(model=model, y=y, eps_vec=eps, n_taylor=None)
        if case == "heat1":
            _, _, d = heat_hyper_taylor_rect_batch(**kw, alpha=0.1)
        else:
            _, _, d = wave_hyper_taylor_rect_batch(**kw, c2=1.0)
        vals = torch.stack(
            (d["hyper_taylor_affine_l2sq"], d["hyper_taylor_moment_cross_bound_l2sq"]), 1
        )
        if (
            vals.dtype != torch.float32
            or vals.shape != (len(y), 2)
            or not vals.isfinite().all()
            or (vals < 0).any()
            or (vals[:, 1] < vals[:, 0]).any()
        ):
            raise ArithmeticError("bad Q1 cells")
        tiles.append(vals.sum(0).cpu())
    tiles = torch.stack(tiles)
    Q, U = tiles.sum(0).sqrt().tolist()
    elapsed = clock() - start
    return dict(cells=cells, batch=batch, ns=elapsed, Q=Q, U=U, tiles=tiles.tolist())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--allow-full-pde", action="store_true", required=True)
    args = parser.parse_args()
    root = repository_root()
    meta = ready()
    args.out.mkdir()
    for case, batch in [("heat1", 32768), ("wave1", 16384)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        net = rule.load(case, DEVICE)
        model = load_checkpoint(
            root / rule.CASES[case].checkpoint, width=len(net.layers[0][1]), d=1, L=2, device=DEVICE
        )
        for (w, b), layer in zip(net.layers, model.layers, strict=True):
            if not torch.equal(w, layer.weight) or not torch.equal(b, layer.bias):
                raise ValueError("input mismatch")
        warm = run(case, model, batch, full=False)["ns"]
        print(
            case, "warmup", warm, "peak MiB", torch.cuda.max_memory_reserved() // 2**20, flush=True
        )
        if torch.cuda.max_memory_reserved() >= 16 * 2**30:
            raise MemoryError("qualification")
        rows = []
        for _ in range(3):
            result = run(case, model, batch, full=True)
            print(case, result["U"], net.target, result["ns"], flush=True)
            if abs(result["U"] / net.target - 1) > 5.0e-5:
                raise RuntimeError("Q1 control outside tolerance")
            rows.append(result)
        write(
            args.out / (case + ".json"),
            dict(
                case=case,
                run=meta,
                warmup_ns=warm,
                rows=rows,
                checkpoint=rule.CASES[case].checkpoint_sha256,
                target=net.target,
                peak=torch.cuda.max_memory_reserved(),
            ),
        )
        del net, model


if __name__ == "__main__":
    main()
