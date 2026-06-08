"""Unit tests for src/stats.py — checked against hand-computed values."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stats import (  # noqa: E402
    wilson_ci, mcnemar_exact, cohen_kappa, fleiss_kappa, multirater_table,
)


def test_wilson_known():
    lo, hi = wilson_ci(8, 16)
    assert abs(lo - 0.2800) < 1e-3 and abs(hi - 0.7200) < 1e-3


def test_wilson_edges():
    assert wilson_ci(0, 0) == (0.0, 1.0)
    lo, hi = wilson_ci(96, 96)
    assert hi == 1.0 and lo > 0.95


def test_mcnemar_exact_values():
    assert abs(mcnemar_exact(2, 0) - 0.5) < 1e-9        # 2*0.5^2
    assert abs(mcnemar_exact(10, 1) - 24 / 2048) < 1e-9
    assert mcnemar_exact(0, 0) == 1.0


def test_cohen_kappa():
    assert cohen_kappa(["x", "x", "y"], ["x", "x", "y"]) == 1.0
    assert abs(cohen_kappa(["x", "x", "x", "y"], ["x", "y", "x", "y"]) - 0.5) < 1e-9


def test_cohen_kappa_length_mismatch():
    import pytest
    with pytest.raises(ValueError):
        cohen_kappa(["a"], ["a", "b"])


def test_fleiss_kappa():
    assert fleiss_kappa([{"A": 3}, {"B": 3}, {"A": 3}]) == 1.0   # unanimous each item
    assert fleiss_kappa([]) != fleiss_kappa([])  # nan != nan
    k = fleiss_kappa([{"A": 2, "B": 1}, {"A": 1, "B": 2}])
    assert k < 0  # systematic disagreement -> negative


def test_multirater_table():
    codings = {
        "p": {"c1": "A", "c2": "B", "c3": "A"},
        "q": {"c1": "A", "c2": "A", "c3": "A"},
    }
    table = multirater_table(codings)
    assert len(table) == 3                       # 3 shared keys
    assert table[0] == {"A": 2}                  # c1: both A
    assert table[1] == {"A": 1, "B": 1}          # c2: split
