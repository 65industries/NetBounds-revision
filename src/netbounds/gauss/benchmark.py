"""Re-evaluate a saved full grid or repeat its original wall-clock search."""

import sys
from contextlib import redirect_stdout

import torch

from .design import tune
from .evaluate import DEVICE, Cover, compute, ready, setup, write
from .qualify import compare, screen
from .receipts import BATCH, CASES, load_result, require, uniform_plans, validate_pass


def measure(eng, directory, batch, designs, repeats):
    attempts = []
    for plan in designs:
        count = Cover(plan, eng.s, DEVICE).count
        print("full pass", count, flush=True)
        if count > 155_000_000 or (eng.net.case == "wave3" and count > 48_000_000):
            raise RuntimeError("cost limit")
        parts = None
        if eng.s == 4:
            parts = directory / "parts"
            parts.mkdir()
        for trial in range(repeats):
            row = compute(eng, plan, batch, progress=eng.s == 4, chunks=parts)
            write(directory / f"pass{len(attempts):02d}.json", row)
            print(
                "evaluated", eng.net.case, row["cells"], row["U"], row["hit"], row["ns"], flush=True
            )
            attempts.append(row)
            if not row["hit"]:
                if trial:
                    raise RuntimeError("replay missed target")
                break
        if attempts[-1]["hit"]:
            break
    return attempts


def _search(eng, root, folder, metadata):
    repeats = 1 if eng.s == 4 else 3
    if eng.s == 2:
        designs = uniform_plans()
        design = dict(ns=0, plans=designs)
    else:
        design = tune(eng, BATCH, root)
        designs = [design["plan"]]
    write(folder / "design.json", design)
    write(folder / "meta.json", metadata)
    rows = measure(eng, folder, BATCH, designs, repeats)
    peak = torch.cuda.max_memory_reserved()
    require(peak < 16 * 2**30, "over memory budget")
    write(
        folder / "finished.json",
        dict(passes=len(rows), peak=peak, hit=rows[-1]["hit"], ns=[r["ns"] for r in rows]),
    )
    first = next((i for i, r in enumerate(rows) if r["hit"]), None)
    require(first is not None, "no complete evaluation reached the target")
    winner = rows[first]
    require(
        len(rows[first:]) == repeats and all(same_result(r, winner) for r in rows[first:]),
        "different results on repeated evaluations",
    )
    return winner, (design["ns"] + sum(r["ns"] for r in rows[: first + 1])) / 1e9


def same_result(actual, expected):
    # Timing is not a numerical invariant; every other field, including the
    # full mesh and each tile mass, must match for an exact replay.
    return actual.keys() == expected.keys() and all(
        actual[k] == expected[k] for k in expected if k != "ns"
    )


@torch.inference_mode()
def reproduce_gauss(root, name, search, check):
    reference, m = load_result(root, name)
    if search is not None and (search.exists() or search.is_symlink()):
        raise FileExistsError(f"output already exists: {search}")
    with redirect_stdout(sys.stderr):
        settings = ready()
        eng, meta = setup(name, root)
        require(
            meta["cuda_source"] == m["cuda_source_sha256"],
            "CUDA source differs from the measured case",
        )
        meta["run"] = settings
        meta["differences"] = compare(eng, root)
        meta["warmup"] = screen(eng, BATCH)
        if search is None:
            record = compute(eng, reference["plan"], BATCH, progress=eng.s == 4)
        else:
            search.mkdir()
            record, through = _search(eng, root, search, meta)
    validate_pass(record, CASES[name], m["target"])
    if check:
        require(same_result(record, reference), "full replay differs from saved FP32 results")
    result = dict(
        case=f"{name}-pde-gauss",
        sqrt_Q=record["Q"],
        upper=record["U"],
        lower=record["L"],
        target=m["target"],
        hit=record["hit"],
        cells=record["cells"],
        nodes=record["nodes"],
        evaluation_s=record["ns"] / 1e9,
        same_cuda_binary=meta["cubin"] == m["cubin_sha256"],
        checked=check,
    )
    if search is not None:
        result["through_first_hit_s"] = through
    return result
