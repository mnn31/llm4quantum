"""Unit tests for src/eval.py — the grading harness must distinguish pass,
wrong-answer, syntax error, missing entry point, and runtime error."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval import grade, grade_with_body  # noqa: E402

PROMPT = "def add(a, b):\n"
TEST = (
    "def check(candidate):\n"
    "    assert candidate(2, 3) == 5\n"
    "    assert candidate(-1, 1) == 0\n"
)


def test_correct_passes():
    r = grade("def add(a, b):\n    return a + b\n", "add", TEST)
    assert r.passed and r.error_class == "ok"


def test_wrong_answer_fails():
    r = grade("def add(a, b):\n    return a - b\n", "add", TEST)
    assert not r.passed and r.error_class == "test_failed"


def test_syntax_error():
    r = grade("def add(a, b)\n    return a + b\n", "add", TEST)
    assert not r.passed and r.error_class == "syntax"


def test_missing_entry_point():
    r = grade("def subtract(a, b):\n    return a - b\n", "add", TEST)
    assert not r.passed and r.error_class == "no_entry_point"


def test_runtime_error_in_code():
    r = grade("raise RuntimeError('boom')\n", "add", TEST)
    assert not r.passed and r.error_class == "runtime"


def test_grade_with_body_glues_prompt():
    r = grade_with_body(PROMPT, "    return a + b\n", "add", TEST)
    assert r.passed
