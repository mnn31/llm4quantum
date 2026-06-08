"""
Generic grading harness for paired prompts.

A "task" — quantum or classical — has the shape used by Qiskit HumanEval:
    prompt           : the user-visible prompt (imports + signature + docstring)
    entry_point      : name of the function to extract from generated code
    canonical_solution : reference body (function body, no def line)
    test             : a snippet that defines `def check(candidate): ...`

To grade, we either:
  - take a model's full code (its job is to write a complete module that defines
    `entry_point`), or
  - take just the body, in which case we glue prompt + body together.

Result categories: ok, syntax, runtime, no_entry_point, test_failed.
"""
from __future__ import annotations

import io
import contextlib
import traceback
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class EvalResult:
    passed: bool
    error_class: str       # ok | syntax | runtime | no_entry_point | test_failed
    error_message: str = ""
    stdout: str = ""
    stderr: str = ""

    def short(self) -> str:
        if self.passed:
            return "PASS"
        return f"FAIL[{self.error_class}]: {self.error_message[:140]}"


def grade(code: str, entry_point: str, test_code: str) -> EvalResult:
    """
    Exec `code` (which must define `entry_point`), then exec `test_code`
    (which must define `check(candidate)`), then call check(entry_point).

    Both execs share a namespace, so the test sees whatever the generated
    code imported. This matches the Qiskit HumanEval / OpenAI HumanEval
    convention.
    """
    namespace: dict[str, Any] = {}
    stdout, stderr = io.StringIO(), io.StringIO()

    try:
        compiled = compile(code, "<generated>", "exec")
    except SyntaxError as e:
        return EvalResult(False, "syntax", f"SyntaxError: {e}")

    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exec(compiled, namespace)
    # Catch BaseException, not just Exception: generated code that calls exit()
    # / sys.exit() raises SystemExit (and Ctrl-C raises KeyboardInterrupt), which
    # would otherwise tear down the whole grading run instead of failing one cell.
    except BaseException as e:
        return EvalResult(
            False, "runtime",
            f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=5)}",
            stdout=stdout.getvalue(), stderr=stderr.getvalue(),
        )

    func = namespace.get(entry_point)
    if not callable(func):
        return EvalResult(
            False, "no_entry_point",
            f"Generated code does not define a callable named '{entry_point}'."
        )

    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exec(compile(test_code, "<test>", "exec"), namespace)
    except Exception as e:
        return EvalResult(
            False, "runtime",
            f"Test setup error: {type(e).__name__}: {e}",
            stdout=stdout.getvalue(), stderr=stderr.getvalue(),
        )

    check = namespace.get("check")
    if not callable(check):
        return EvalResult(False, "no_entry_point", "Test code does not define `check`.")

    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            check(func)
    except AssertionError as e:
        return EvalResult(
            False, "test_failed", f"Assertion failed: {e}",
            stdout=stdout.getvalue(), stderr=stderr.getvalue(),
        )
    except Exception as e:
        return EvalResult(
            False, "runtime",
            f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=5)}",
            stdout=stdout.getvalue(), stderr=stderr.getvalue(),
        )

    return EvalResult(True, "ok", stdout=stdout.getvalue(), stderr=stderr.getvalue())


def grade_with_body(prompt: str, body: str, entry_point: str, test_code: str) -> EvalResult:
    """Convenience: glue prompt + canonical-style body, then grade."""
    return grade(prompt + body, entry_point, test_code)


def grade_pair(pair: dict, generated_quantum: str | None = None,
               generated_classical: str | None = None) -> dict[str, EvalResult]:
    """
    Grade a paired-prompt entry. If a generated string is None, grade the
    canonical solution (used for sanity-checking the harness).
    """
    out = {}
    for half in ("quantum", "classical"):
        spec = pair[half]
        gen = generated_quantum if half == "quantum" else generated_classical
        if gen is None:
            out[half] = grade_with_body(
                spec["prompt"], spec["canonical_solution"],
                spec["entry_point"], spec["test"],
            )
        else:
            out[half] = grade(gen, spec["entry_point"], spec["test"])
    return out


__all__ = ["EvalResult", "grade", "grade_with_body", "grade_pair"]
