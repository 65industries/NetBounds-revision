"""One independent pass; all physical calculations and reductions in FP32."""

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from . import rule
from .gpu import DEVICE, FLAGS, Engine
from .mesh import Cover


def ready():
    uid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if (
        not uid.startswith("GPU-")
        or "," in uid
        or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"
    ):
        raise ValueError("pin one card by UUID; no precision overrides")
    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() != "NVIDIA A10"
    ):
        raise RuntimeError("Gauss reproduction requires a single visible NVIDIA A10 with CUDA")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_flush_denormal(False)
    torch.manual_seed(519071)
    torch.empty(1, device=DEVICE).fill_(1)
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            uid,
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    if [v.replace(" ", "") for v in rows] != [f"{uid},{os.getpid()}"]:
        raise RuntimeError("expected exclusive access to the selected A10")
    result = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        flags=FLAGS,
        dtype="float32",
        tf32=torch.backends.cuda.matmul.allow_tf32,
        precision=torch.get_float32_matmul_precision(),
        started=datetime.now(timezone.utc).isoformat(),
    )
    print(json.dumps(result), flush=True)
    return result


def write(path, data):
    path = Path(path)
    temp = path.with_suffix(".partial")
    with temp.open("x") as out:
        json.dump(data, out, allow_nan=False, separators=(",", ":"))
        out.write("\n")
    os.link(temp, path)
    temp.unlink()


def clock():
    torch.cuda.synchronize()
    return time.perf_counter_ns()


def compute(engine, plan, batch, *, progress=False, chunks=None):
    tic = clock()
    cover = Cover(plan, engine.s, DEVICE)
    tiles = []
    for i in range(0, cover.count, batch):
        end = min(i + batch, cover.count)
        y, e, vol = cover.batch(i, end)
        out = engine.evaluate(y, e)
        if out.dtype != torch.float32 or out.device != DEVICE or out.shape != (end - i, 4):
            raise RuntimeError("cell output")
        masses = (out * vol[:, None]).sum(0)
        bad = (out.amin() < 0) | (out[:, 0] > out[:, 2]).any() | ~out.isfinite().all()
        block = torch.cat((masses, vol.sum().view(1), bad.float().view(1))).cpu()
        if block[-1] != 0:
            raise ArithmeticError(f"invalid cells at {i}:{end}")
        tiles.append(block[:-1])
        if chunks is not None and (len(tiles) % 512 == 0 or end == cover.count):
            width = (len(tiles) - 1) % 512 + 1
            write(
                chunks / f"{len(tiles) - width:06d}.json",
                dict(
                    first=(len(tiles) - width) * batch,
                    stop=end,
                    tiles=torch.stack(tiles[-width:]).tolist(),
                ),
            )
        if progress and (i == 0 or len(tiles) % 512 == 0):
            print("cells", end, "/", cover.count, flush=True)
    tiles = torch.stack(tiles)
    totals = tiles.sum(0)
    if (
        totals.dtype != torch.float32
        or not totals.isfinite().all()
        or abs(totals[4] - 1) > 2e-6
        or not torch.isclose(totals[1] + totals[3], totals[2], rtol=2.0e-6, atol=0)
    ):
        raise ArithmeticError(totals)
    lower, estimate, upper = totals[:3].sqrt().tolist()
    ns = clock() - tic
    return dict(
        plan=plan,
        cells=cover.count,
        nodes=cover.count << engine.s,
        batch=batch,
        ns=ns,
        L=lower,
        Q=estimate,
        U=upper,
        E=totals[3].item(),
        hit=upper <= engine.net.target,
        totals=totals.tolist(),
        tiles=tiles.tolist(),
    )


def setup(case, root):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = clock()
    net = rule.load(case, DEVICE, root)
    t1 = clock()
    eng = Engine(net)
    t2 = clock()
    print("loaded", case, "target", net.target, "source", eng.source_sha, flush=True)
    return eng, dict(
        case=case,
        checkpoint=rule.CASES[case].checkpoint_sha256,
        target=net.target,
        load_ns=t1 - t,
        compile_and_setup_ns=t2 - t1,
        cuda_source=eng.source_sha,
        cubin=eng.binary_sha,
    )
