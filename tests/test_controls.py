"""The difficulty-matched control is only meaningful if it CANNOT be passed by
the trivial direct-formula shortcut. These tests pin that property: the staged
FFT canonical passes, but a direct-DFT 'cheat' that skips the butterfly staging
is rejected by the grader."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval import grade, grade_with_body  # noqa: E402

QFT3 = json.loads((ROOT / "data/prompts/pilot/pilot_004_qft3.json").read_text())
STRESS = QFT3["classical_stress"]


def test_stress_canonical_passes():
    r = grade_with_body(STRESS["prompt"], STRESS["canonical_solution"],
                        STRESS["entry_point"], STRESS["test"])
    assert r.passed, r.short()


def test_direct_formula_cheat_is_rejected():
    # Returns the correct final DFT but bogus intermediate stages — i.e. solves
    # it with the O(N^2) formula instead of the butterfly. Must FAIL.
    cheat = (
        "import numpy as np\n"
        "def fft8_stages(x):\n"
        "    x = np.asarray(x, dtype=complex)\n"
        "    N = 8\n"
        "    F = np.zeros(N, dtype=complex)\n"
        "    for k in range(N):\n"
        "        for n in range(N):\n"
        "            F[k] += x[n] * np.exp(2j*np.pi*k*n/N)\n"
        "    return [x, F, F, F]\n"
    )
    r = grade(cheat, STRESS["entry_point"], STRESS["test"])
    assert not r.passed, "direct-formula cheat should be rejected by the staged-output test"


def test_wrong_twiddle_sign_is_rejected():
    bad = STRESS["canonical_solution"].replace("np.exp(2j", "np.exp(-2j")
    r = grade_with_body(STRESS["prompt"], bad, STRESS["entry_point"], STRESS["test"])
    assert not r.passed
