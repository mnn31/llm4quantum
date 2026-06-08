"""
Smoke test: every canonical solution in data/prompts/pilot/ must pass its
own test under our harness. If this ever fails, the harness or the prompts
are broken.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval import grade_pair, grade_with_body  # noqa: E402

PILOT_DIR = ROOT / "data" / "prompts" / "pilot"

# Half keys that carry a full task spec (prompt / entry_point / canonical / test).
# `quantum` and `classical` are the original pair; `classical_stress` is the
# difficulty-matched control added for case-study prompts (see src/stress.py).
OPTIONAL_HALVES = ("classical_stress",)


def _load_pairs():
    return sorted(PILOT_DIR.glob("*.json"))


def test_pilot_canonicals_all_pass():
    paths = _load_pairs()
    assert paths, "no pilot prompts found"

    failures = []
    for path in paths:
        pair = json.loads(path.read_text())
        results = grade_pair(pair)  # canonical for both core halves
        for half, r in results.items():
            if not r.passed:
                failures.append(f"{pair['id']} :: {half} :: {r.short()}")

        # Any extra halves (e.g. the matched-difficulty stress control) must
        # also have a self-consistent canonical.
        for half in OPTIONAL_HALVES:
            if half not in pair:
                continue
            spec = pair[half]
            r = grade_with_body(spec["prompt"], spec["canonical_solution"],
                                spec["entry_point"], spec["test"])
            if not r.passed:
                failures.append(f"{pair['id']} :: {half} :: {r.short()}")

    assert not failures, "canonical solutions failed:\n  " + "\n  ".join(failures)


if __name__ == "__main__":
    paths = _load_pairs()
    print(f"Found {len(paths)} pilot pair(s).")
    for path in paths:
        pair = json.loads(path.read_text())
        results = grade_pair(pair)
        print(f"\n[{pair['id']} | tier {pair['tier']} | {pair['category']}]")
        for half, r in results.items():
            print(f"  {half:9s} {r.short()}")
