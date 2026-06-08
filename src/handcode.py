"""
Hand-coding pass: walks every quantum failure and assigns it to a category in
the taxonomy. Classification is *primarily heuristic pattern-matching* over
the generated code, *manually verified* by reading every assigned cell.

Run this script once to write the author's codings to results/taxonomy.json
under `coder_id="primary"`. Every assigned cell is then read and confirmed by
hand. We do not report an inter-rater statistic: a genuinely independent second
coder is future work, and a "secondary" pass that re-runs this same classifier
would not be independent (see src/taxonomy.py).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from taxonomy import (
    load_failures, load_codings, save_codings, CATEGORIES, summary, FailureRecord,
)


COUNT_H_AT_START_RE = re.compile(r"qc\.h\(\d+\)")
COUNT_CP_RE = re.compile(r"qc\.cp\(")


def classify_qft3(code: str) -> str:
    """Detect F2a/F2b/F2c on QFT-3 quantum failures."""
    body = re.sub(r'""".*?"""', '', code, flags=re.DOTALL)
    body = re.sub(r"#[^\n]*", "", body)
    lines = [ln.strip() for ln in body.split("\n") if ln.strip()]

    # F2b — for-loop with `range(n)` ascending is reversed-iteration relative
    # to canonical, regardless of literal qubit numbers in the body.
    if re.search(r"for\s+\w+\s+in\s+range\s*\(\s*n\s*\)\s*:", body) and \
            not re.search(r"reversed\s*\(", body):
        return "F2b_reversed_iteration_direction"

    gate_seq = []
    for ln in lines:
        for m in re.finditer(r"qc\.(h|cp|cx|x|swap|cz|t|tdg|s|sdg|y|z)\((.*?)\)", ln):
            gate, args = m.group(1), m.group(2)
            gate_seq.append((gate, args.strip()))

    n_h = sum(1 for g, _ in gate_seq if g == "h")
    n_cp = sum(1 for g, _ in gate_seq if g == "cp")

    if n_cp > 3:
        return "F2c_spurious_extra_phases"

    h_positions = [i for i, (g, _) in enumerate(gate_seq) if g == "h"]
    cp_positions = [i for i, (g, _) in enumerate(gate_seq) if g == "cp"]
    if h_positions and cp_positions and max(h_positions) < min(cp_positions) and n_h >= 3:
        return "F2a_gate_cluster_ordering"

    h_qubits = []
    for g, args in gate_seq:
        if g == "h":
            try:
                h_qubits.append(int(args))
            except ValueError:
                pass
    if len(h_qubits) >= 2 and h_qubits[0] == 0 and h_qubits[-1] >= 2:
        return "F2b_reversed_iteration_direction"

    return "F2_other_qft_recipe_error"


def classify_phase_oracle(code: str, target_state: str = "111") -> str:
    """Detect F4a/F4b/F4c/F4d on phase-oracle quantum failures."""
    body = re.sub(r'""".*?"""', '', code, flags=re.DOTALL)
    body = re.sub(r"#[^\n]*", "", body)

    # F4d (incomplete / incoherent thinking): if the body has multiple
    # `qc = QuantumCircuit(...)` statements (model resets and tries again
    # mid-response) or has very few actual gate calls relative to length, this
    # is a thinking-out-loud failure rather than a recipe failure.
    n_qc_init = len(re.findall(r"\bQuantumCircuit\s*\(", body))
    if n_qc_init >= 2:
        return "F4d_incoherent_thinking"
    gate_calls = re.findall(r"qc\.(h|cp|cx|x|swap|cz|t|tdg|s|sdg|y|z|ccx|ccz|cy|cs)\(", body)
    if len(gate_calls) <= 2:
        return "F4d_incoherent_thinking"

    has_outer_x = bool(re.search(r"qc\.x\(0\).*qc\.x\(1\).*qc\.x\(2\)", body, re.DOTALL))
    has_inner_z = bool(re.search(r"qc\.z\(\d+\)", body))
    has_h_sandwich = ("qc.h(2)" in body and "qc.ccx(0, 1, 2)" in body and body.count("qc.h(2)") >= 2)
    has_ccx = "qc.ccx" in body
    has_ccz_attempt = has_ccx and has_inner_z
    n_ccx = body.count("qc.ccx")
    n_x_qubit_2 = len(re.findall(r"qc\.x\(2\)", body))

    if n_ccx == 2 and n_x_qubit_2 >= 2 and not has_h_sandwich:
        return "F4c_identity_circuit_emission"

    if has_inner_z and has_outer_x and not has_h_sandwich:
        return "F4b_no_op_primitive_substitution"

    if has_outer_x and (has_h_sandwich or has_ccz_attempt):
        return "F4a_x_conjugation_wrong_state"

    return "F4_other_phase_recipe_error"


def classify_biased_super(code: str) -> str:
    """Detect F3a on Tier-2 RY parameterization."""
    if re.search(r"if\s+prob\s*[!=]+\s*0", code) or re.search(r"if\s+p\s*[!=]+\s*0", code):
        if re.search(r"prob\s*[!=]+\s*1", code) or re.search(r"p\s*[!=]+\s*1", code):
            return "F3a_asymmetric_edge_case_guard"
    return "G_other_generic"


def classify_toffoli_decomp(code: str) -> str:
    """Toffoli prompt forbids qc.ccx but requires a 6-CNOT decomposition.
    Failure modes: used the forbidden ccx; missing H sandwich; wrong T pattern."""
    body = re.sub(r'""".*?"""', '', code, flags=re.DOTALL)
    body = re.sub(r"#[^\n]*", "", body)

    if re.search(r"qc\.ccx\(", body):
        return "G_library_shortcut_violation"
    # Otherwise it attempted a primitive decomposition that does not compose to
    # CCX. (Standard 6-CNOT Toffoli: 6 CX, 4 T, 3 Tdg, 2 H — but the grader has
    # already told us the unitary is wrong, so we don't re-check the counts.)
    return "F5_decomposition_recipe_error"


def classify_grover2_mark10(code: str) -> str:
    """Grover-mark10 requires X-conjugation around the CZ to mark |10>.
    Failure modes: bare CZ (marks |11>), wrong X qubit, diffusion errors."""
    body = re.sub(r'""".*?"""', '', code, flags=re.DOTALL)
    body = re.sub(r"#[^\n]*", "", body)

    # The observed Grover failures (bare-CZ oracle marking |11>, missing
    # X-conjugation, malformed diffusion) all land in one bucket; with a single
    # F6 category there is nothing to branch on.
    return "F6_grover_oracle_diffusion_error"


def classify_bell_phi_minus(code: str) -> str:
    """|Phi-> failures are uniformly 'emitted the |Phi+> recipe (H + CX), omitted
    the sign-introducing gate', so they map to a single category."""
    return "F7_missing_sign_flip"


def auto_classify(rec: FailureRecord) -> str:
    pid = rec.prompt_id
    code = rec.extracted_code
    if pid == "pilot_004_qft3":
        return classify_qft3(code)
    if pid == "pilot_006_phase_oracle":
        return classify_phase_oracle(code)
    if pid == "pilot_009_phase_flip_010":
        return classify_phase_oracle(code, target_state="010")
    if pid == "pilot_002_biased_super":
        return classify_biased_super(code)
    if pid == "pilot_010_toffoli_decomp":
        return classify_toffoli_decomp(code)
    if pid == "pilot_011_grover2_mark10":
        return classify_grover2_mark10(code)
    if pid == "pilot_012_bell_phi_minus":
        return classify_bell_phi_minus(code)
    return "unclassified"


def main():
    fails = load_failures()
    print(f"Loaded {len(fails)} failures.\n")

    codings = {}
    for rec in fails:
        cat = auto_classify(rec)
        codings[rec.cell_key] = cat
        marker = "✓" if cat in CATEGORIES else "?"
        print(f"  [{marker}] {rec.prompt_id:25s} {rec.model:24s} t={rec.temperature} s={rec.seed}  -> {cat}")

    data = load_codings()
    data["coders"]["primary"] = codings
    save_codings(data)
    print()
    print(summary("primary"))


if __name__ == "__main__":
    main()
