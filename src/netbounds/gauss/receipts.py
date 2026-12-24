"""CPU-only replay of full space-time Gauss passes (standard library only)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import statistics
import struct
from pathlib import Path

from ..data import VerificationError, safe_path, sha256_file
from ..numerics.cases import CASES as PAPER_CASES
from ..numerics.cases import Case

# The revised results use the same six networks, not the Q1 grids or estimator.
CASES = {
    name: PAPER_CASES[f"{name}-pde-q1"]
    for name in ("heat1", "heat2", "heat3", "wave1", "wave2", "wave3")
}
DIRECTORY = "data/artifacts/pde/gauss-initial"
MEASUREMENTS = "a1e24c6083da0d71d911f3a3d665ed56fd2cd56379b855dac1bceaed67c8f85d"
BATCH = 4096


def require(ok, message):
    if not ok:
        raise VerificationError(f"Gauss: {message}")


def read_json(root, relative, digest):
    data = safe_path(root, relative).read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, f"{relative}: SHA-256 mismatch")
    return json.loads(data)


def measurements(root):
    meta = read_json(root, f"{DIRECTORY}/measurements.json", MEASUREMENTS)
    mode = meta["execution"]
    require(
        meta["method"] == "gauss-secant"
        and tuple(meta["cases"]) == tuple(CASES)
        and mode["gpu"] == "NVIDIA A10"
        and mode["tf32"] is False
        and mode["dtype"] == "float32"
        and mode["precision"] == "highest",
        "method or case set",
    )
    return meta


def baseline(root, name, m):
    case = CASES[name]
    q1 = read_json(root, case.authority, m["q1_sha256"])
    require(
        q1["equation"] == case.equation
        and q1["dimension"] == case.d
        and q1["certified"] is True
        and q1["moment_cross_l2"] == m["target"]
        and (q1.get("weights_sha256") or q1["configuration"]["checkpoint_sha256"])
        == m["checkpoint_sha256"]
        == case.checkpoint_sha256,
        f"{name}: baseline",
    )
    return q1


def load_result(root: Path, name: str):
    m = measurements(root)["cases"][name]
    baseline(root, name, m)
    case = CASES[name]
    require(
        sha256_file(safe_path(root, case.checkpoint)) == case.checkpoint_sha256, f"{name}: weights"
    )
    row = read_json(root, f"{DIRECTORY}/{name}.json", m["pass_sha256"])
    validate_pass(row, case, m["target"])
    return row, m


def _tile_volumes(plan, d):
    """Sweep contiguous global rank ranges independently of GPU mesh decoding."""
    if d == 1:
        require(isinstance(plan, list) and len(plan) == 1 and plan[0][0] == 256, "1D grid")
        side, ends, grids = 1, [256], [plan[0][1]]
    else:
        side, ends, grids = plan["side"], plan["ends"], plan["grids"]
        require(
            type(side) is int and side == 4 and len(ends) > 0 and ends[-1] == 256, "regional cover"
        )
    regions = side**d
    require(len(grids) == regions * len(ends), "missing regions")
    rank = left = 0
    volumes = []
    for k, end in enumerate(ends):
        require(type(end) is int and end > left, "slab")
        mass = (end - left) / (256 * regions)
        for g in grids[k * regions : (k + 1) * regions]:
            require(len(g) == d + 1 and all(type(n) is int and 0 < n <= 2**15 for n in g), "grid")
            count = math.prod(g)
            last = rank + count
            require(last <= 155_000_000, "grid exceeds experiment limit")
            while rank < last:
                offset = rank % BATCH
                if offset == 0:
                    volumes.append(0.0)
                take = min(BATCH - offset, last - rank)
                volumes[-1] += mass * take / count
                rank += take
        left = end
    require(abs(math.fsum(volumes) - 1) < 1.0e-12, "domain volume")
    return rank, volumes


def _float32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def validate_pass(row: dict, case: Case, target: float):
    cells, volumes = _tile_volumes(row["plan"], case.d)
    tiles, totals = row["tiles"], row["totals"]
    require(row["batch"] == BATCH and type(row["ns"]) is int and row["ns"] > 0, "batch/time")
    require(row["cells"] == cells and row["nodes"] == cells * 2 ** (case.d + 1), "work count")
    require(len(tiles) == len(volumes) and len(totals) == 5, "incomplete reduction")
    # The archived sums were formed in FP32. fsum is an independent consistency
    # check, not a higher-precision replacement for the saved reductions.
    for t, volume in zip(tiles, volumes, strict=True):
        require(len(t) == 5 and all(math.isfinite(x) and x >= 0 for x in t), "invalid masses")
        require(math.isclose(t[4], volume, rel_tol=2e-6), "tile volume")
        require(t[0] <= t[2] and math.isclose(t[1] + t[3], t[2], rel_tol=2e-6), "tile allowance")
    for column, total in zip(zip(*tiles), totals, strict=True):
        require(math.isclose(math.fsum(column), total, rel_tol=2e-6), "total mass")
    require(
        all(
            row[k] == _float32(math.sqrt(v))
            for k, v in zip(("L", "Q", "U"), totals[:3], strict=True)
        ),
        "FP32 roots",
    )
    require(
        0 <= row["L"] <= row["Q"] <= row["U"]
        and row["E"] == totals[3]
        and row["hit"] is (row["U"] <= target),
        "bound or target decision",
    )


def summary(name, row, m):
    """Regenerate the original unrounded comparison, including the first-hit clock."""
    case = CASES[name]
    failed = m["rejected"]
    passed = m["passing_ns"]
    design = m["design_ns"]
    target = m["target"]
    require(
        row["hit"]
        and len(passed) == (1 if case.d == 3 else 3)
        and passed[0] == row["ns"]
        and all(ns > 0 for ns in passed),
        "first passing evaluation",
    )
    if case.d == 1:
        plans = [v["plan"] for v in failed] + [row["plan"]]
        require(
            design == 0
            and plans == uniform_plans()[: len(plans)]
            and all(v["U"] > target and v["ns"] > 0 for v in failed),
            "1D search",
        )
    else:
        require(
            design > 0 and not failed and len(m["selected_grid_ids"]) == len(row["plan"]["grids"]),
            "regional search",
        )
    control = m.get("q1_control")
    require((control is not None) == (case.d == 1), "control coverage")
    q1_s = statistics.median(control["ns"]) * 1e-9 if control else None
    evaluation_s = statistics.median(passed) / 1e9
    rejected = sum(v["ns"] for v in failed)
    workers = m["q1_worker_seconds"]
    require(len(workers) == (1 if case.d == 1 else 7) and min(workers) > 0, "historical timing")
    return dict(
        case=name,
        q1_U=target,
        gauss_U=row["U"],
        sqrt_Q=row["Q"],
        lower=row["L"],
        reduction_percent=100 * (1 - row["U"] / target),
        gauss_cells=row["cells"],
        gauss_nodes=row["nodes"],
        grid_design_s=design / 1e9,
        failed_passes=len(failed),
        rejected_s=rejected / 1e9,
        through_first_hit_s=(design + rejected + passed[0]) / 1e9,
        evaluation_s=evaluation_s,
        repeats=len(passed),
        min_s=min(passed) / 1e9,
        max_s=max(passed) / 1e9,
        q1_evaluated_cells=m["q1_evaluations"],
        q1_worker_s=math.fsum(workers),
        q1_same_a10_U=control["U"] if control else None,
        q1_same_a10_s=q1_s,
        same_a10_ratio=q1_s / evaluation_s if control else None,
        peak_reserved_MiB=m["peak_reserved_bytes"] / 2**20,
        chosen_pass=f"pass{len(failed):02d}.json",
    )


def uniform_plans():
    return [[[256, [n, 2 * n]]] for n in (40, 48, 52, 56, 60, 64)]


def verified_rows(root: Path):
    stream = io.StringIO()
    rows = []
    for name, case in CASES.items():
        record, m = load_result(root, name)
        item = summary(name, record, m)
        if not rows:
            writer = csv.DictWriter(stream, fieldnames=item.keys(), lineterminator="\n")
            writer.writeheader()
        writer.writerow(item)
        rows.append((case, record))
    require(
        safe_path(root, f"{DIRECTORY}/comparison.csv").read_bytes() == stream.getvalue().encode(),
        "comparison CSV does not match the recorded passes",
    )
    return rows
