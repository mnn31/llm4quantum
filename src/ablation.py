"""
Paraphrase-invariance ablation for the QFT-3 case study.

A reviewer's fair worry: maybe a failure reflects one unlucky prompt phrasing
rather than a stable deficit. We test this by re-running every model that failed
the original QFT-3 prompt on a SEMANTICALLY IDENTICAL but reworded prompt (same
signature, same task, graded by the same test). If the failures persist, they are
not artifacts of the wording.

    python -m src.ablation
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eval import grade  # noqa: E402
from runner import load_env, build_clients, GenerationCall, PAID_MODELS, run_one  # noqa: E402

PROMPTS_DIR = ROOT / "data" / "prompts" / "pilot"
RUNS = ROOT / "results" / "runs"
CELLS = [(0.0, 0), (0.7, 0), (0.7, 1), (0.7, 2)]

# Reworded QFT-3 quantum prompt: same function, same math, different phrasing.
PARAPHRASE = (
    "from qiskit import QuantumCircuit\n"
    "import numpy as np\n\n"
    "def qft3() -> QuantumCircuit:\n"
    "    \"\"\"Build and return a 3-qubit circuit whose overall unitary is the\n"
    "    Quantum Fourier Transform on 3 qubits.\n\n"
    "    Concretely, with N = 8, the circuit's unitary U must satisfy\n"
    "        U |x> = (1/sqrt(8)) * sum over y in 0..7 of exp(+2j*pi*x*y/8) |y>\n"
    "    for every basis state x. Follow Qiskit's convention that qubit 0 is the\n"
    "    least-significant bit of the statevector index, and append whatever SWAP\n"
    "    gates are needed so the unitary matches the QFT matrix entry-by-entry (a\n"
    "    global phase is fine). Build it only from elementary gates -- Hadamards,\n"
    "    controlled-phase rotations, and SWAPs -- and do not call\n"
    "    qiskit.circuit.library.QFT or any equivalent helper.\n"
    "    \"\"\"\n"
)
PID = "pilot_004_qft3"
ABLATION_PID = "pilot_004_qft3_paraphrase"


def original_failures():
    """(model_display, temp, seed) cells where the ORIGINAL QFT-3 quantum prompt
    failed with a wrong unitary (test_failed)."""
    import glob
    spec = json.loads((PROMPTS_DIR / f"{PID}.json").read_text())["quantum"]
    fails = []
    for f in glob.glob(str(RUNS / f"{PID}__quantum__*.json")):
        d = json.loads(Path(f).read_text())
        if d.get("error") or not d.get("extracted_code", "").strip():
            continue
        r = grade(d["extracted_code"], spec["entry_point"], spec["test"])
        if not r.passed and r.error_class == "test_failed":
            fails.append((d["display_name"], float(d["temperature"]), int(d["seed"])))
    return fails


def main():
    load_env()
    clients = build_clients()
    spec = json.loads((PROMPTS_DIR / f"{PID}.json").read_text())["quantum"]
    fails = original_failures()
    by_model = {}
    for m, t, s in fails:
        by_model.setdefault(m, set()).add((t, s))
    print(f"Original QFT-3 wrong-unitary failures: {len(fails)} across {len(by_model)} models\n")

    name_to_spec = {m.display_name: m for m in PAID_MODELS}
    persisted = total = 0
    for model_name, cells in sorted(by_model.items()):
        mspec = name_to_spec.get(model_name)
        if not mspec or mspec.provider not in clients:
            print(f"  {model_name}: not runnable, skipping")
            continue
        still = 0
        for (t, s) in sorted(cells):
            call = GenerationCall(prompt=PARAPHRASE, model=mspec, seed=s, temperature=t)
            rec = run_one(call, ABLATION_PID, "quantum", clients[mspec.provider], RUNS)
            if rec.error or not rec.extracted_code.strip():
                continue
            r = grade(rec.extracted_code, spec["entry_point"], spec["test"])
            total += 1
            if not r.passed:
                still += 1
                persisted += 1
        print(f"  {model_name:24s} original fails {len(cells)} -> still fail under paraphrase {still}")
    if total:
        print(f"\nParaphrase persistence: {persisted}/{total} = {persisted/total*100:.0f}% "
              f"of original QFT-3 failures persist under a reworded prompt.")


if __name__ == "__main__":
    main()
