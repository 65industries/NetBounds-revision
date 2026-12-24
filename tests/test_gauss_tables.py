"""Both presentation formats must describe the same six measured passes."""

import csv
import re
import shutil
from decimal import Decimal
from pathlib import Path

import pytest

from netbounds.cli import main
from netbounds.data import VerificationError
from netbounds.gauss.receipts import CASES, load_result, validate_pass
from netbounds.gauss.tables import render

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = Path("data/artifacts/pde/gauss-initial")
TABLE = Path("paper/tables/pde_residuals_gauss_initial")
ORDER = ("heat1", "heat2", "heat3", "wave1", "wave2", "wave3")


def test_match_saved_csv_and_table4_layout():
    with (ROOT / EVIDENCE / "comparison.csv").open() as stream:
        csv_rows = list(csv.DictReader(stream))
    assert tuple(CASES) == tuple(row["case"] for row in csv_rows) == ORDER
    tables = render(ROOT)
    assert set(tables) == {TABLE.with_suffix(s) for s in (".md", ".tex")}
    for path, body in tables.items():
        assert (ROOT / path).read_bytes() == body.encode()
    tex = tables[TABLE.with_suffix(".tex")]
    md = tables[TABLE.with_suffix(".md")]
    assert r"\begin{tabular}{llcrr}" in tex and tex.count(r"\midrule") == 2
    assert tex.count(r"\label{tab:pde-residuals-gauss-initial}") == 1
    assert r"\begin{document}" not in tex and r"\documentclass" not in tex
    assert "tab:pde-residuals-q1-master" not in tex
    latex_rows = [line for line in tex.splitlines() if line.startswith(("Heat &", "Wave &"))]
    md_rows = [line for line in md.splitlines() if line.startswith(("| Heat |", "| Wave |"))]
    for c, item, a, b in zip(ORDER, csv_rows, latex_rows, md_rows, strict=True):
        info = CASES[c]
        for row, sep in ((a, "&"), (b, "|")):
            equation, network, grid, _, _ = [x.strip() for x in row.strip("|").split(sep)]
            assert equation == info.equation
            assert network == f"$({info.d},{info.L},{info.width})$"
            if info.d == 1:
                assert grid == (r"$52\times 104$" if c == "heat1" else r"$56\times 112$")
            else:
                assert item["gauss_cells"] in grid.replace(",", "") and "graded" in grid
        values = re.findall(r"\d\.\d{4}e-\d\d", a)
        assert values == re.findall(r"\d\.\d{4}e-\d\d", b)
        est, upper = values
        assert est == format(float(item["sqrt_Q"]), ".4e")
        bound = Decimal.from_float(float(item["gauss_U"]))
        assert 0 <= Decimal(upper) - bound < Decimal(1).scaleb(bound.adjusted() - 4)
        assert Decimal(upper) < Decimal(item["q1_U"])


@pytest.mark.parametrize(
    "bad", ["cells", "nodes", "hit", "ns", "Q", "U", "E", "volume", "order", "plan", "tile"]
)
def test_invalid_pass_rejected(bad):
    record, measurements = load_result(ROOT, "heat1")
    if bad == "volume":
        record["tiles"][0][-1] += 0.1
    elif bad == "order":
        record["tiles"].reverse()
    elif bad == "plan":
        record["plan"][0][0] -= 1
    elif bad == "tile":
        record["tiles"][0][1] *= 2
    else:
        record[bad] = 0
    with pytest.raises(VerificationError):
        validate_pass(record, CASES["heat1"], measurements["target"])


def test_stale_output_and_input_fail_closed(tmp_path, capsys):
    for folder in ("data", "paper"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    args = ["tables", "--root", str(tmp_path)]
    for suffix in (".md", ".tex"):
        path = tmp_path / TABLE.with_suffix(suffix)
        path.write_text("stale")
        assert main(args + ["--check"]) == 1
        assert path.read_text() == "stale"
        path.unlink()
        assert main(args) == 0
        assert path.read_bytes() == (ROOT / TABLE.with_suffix(suffix)).read_bytes()
    assert main(args + ["--check"]) == 0
    for name in ("heat1.json", "comparison.csv", "measurements.json"):
        bad = tmp_path / EVIDENCE / name
        original = bad.read_bytes()
        bad.write_bytes(original + b" ")
        assert main(args + ["--check"]) == 1
        bad.write_bytes(original)


def test_cuda_opt_in_before_model_loading(capsys):
    args = ["reproduce", "--case", "heat3-pde-gauss"]
    assert main(args) == 1
    assert "--allow-full-pde" in capsys.readouterr().err
    assert main(args + ["--allow-full-pde", "--device", "cpu"]) == 1
    assert "CUDA" in capsys.readouterr().err
    assert main(args + ["--allow-full-pde", "--device", "cuda", "--batch-size", "1"]) == 1
    assert "4096" in capsys.readouterr().err


def test_reported_time_columns():
    report = (ROOT / "paper/gauss-initial.md").read_text()
    timings = [line for line in report.splitlines() if line.startswith(("| Heat ", "| Wave "))]
    with (ROOT / EVIDENCE / "comparison.csv").open() as stream:
        for line, row in zip(timings, csv.DictReader(stream), strict=True):
            key = row["case"]
            label = f"{key[:-1].title()} {key[-1]}D"
            times = [row[k] for k in ("evaluation_s", "through_first_hit_s", "q1_same_a10_s")]
            assert line.split(" | ") == [
                f"| {label}",
                f"{float(times[0]):.5g}",
                f"{float(times[1]):.5g}",
                (f"{float(times[2]):.5g}" if times[2] else "—") + " |",
            ]


def test_local_links():
    for path in (
        ROOT / "README.md",
        ROOT / "paper/gauss-initial.md",
        ROOT / TABLE.with_suffix(".md"),
    ):
        for link in re.findall(r"\]\(([^)#]+)\)", path.read_text()):
            if "://" not in link:
                assert (path.parent / link).exists(), link
