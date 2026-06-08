"""
Failure-mode taxonomy for the LLM4Quantum benchmark.

Each quantum-half failure is assigned a category code. Categories are split
into two top-level branches: `quantum_specific_*` (failures that pass the
matched classical control — these are the load-bearing data points for the
paper's main claim) and `generic_*` (failures that ALSO fail or would fail
on the matched classical, i.e., not isolated as quantum-specific).

The taxonomy is driven by per-prompt expected-failure lists (the
`expected_quantum_specific_failures` and `expected_generic_failures` fields
in each pilot_NNN.json). Categories below are observation-based, named with
the F-codes used in the paper and the per-finding memory file.

Coding process: the author assigns each failure (primary coding), using the
heuristic auto-classifier in `src/handcode.py` as a first pass and then reading
every cell to confirm or correct it; persisted to `results/taxonomy.json`.
Reproducibility is then checked with independent LLM re-coders (`src/recode.py`,
written to `results/coders.json`), and `src/report.py` reports the inter-rater
Cohen's/Fleiss' kappa from those. Note that the kappa is over fine SUBTYPES; the
author's primary coding assigns every cognitive failure to the quantum_specific
branch, so the binary quantum-specific-vs-generic axis has no measured reliability
(the independent raters in fact disagree on that axis for the Bell-Phi-minus
family). The `cohens_kappa()` helper below duplicates `stats.cohen_kappa` and is
retained only for backward compatibility.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "results" / "runs"
PROMPTS_DIR = ROOT / "data" / "prompts" / "pilot"
TAXONOMY_FILE = ROOT / "results" / "taxonomy.json"

# The headline analysis (src/analysis.py) runs on the paid panel; the free-tier
# OpenRouter cells are infrastructure-test only. Code the same panel so the
# taxonomy cell count matches the paper's failure count.
PAID_PROVIDERS = {"anthropic", "openai", "gemini", "hf"}


# ───────────────────── category definitions ─────────────────────

CATEGORIES: dict[str, dict[str, str]] = {
    # F2 family — QFT-3 ordering / decomposition failures
    "F2a_gate_cluster_ordering": {
        "branch": "quantum_specific",
        "description": "All Hadamard gates emitted at start of circuit; all "
                       "controlled-phase gates clustered after; correct gates and "
                       "angles, wrong interleaving.",
    },
    "F2b_reversed_iteration_direction": {
        "branch": "quantum_specific",
        "description": "Iterates qubits 0 -> n-1 (instead of n-1 -> 0) for the "
                       "QFT decomposition — each H precedes its targeting CPs but "
                       "the recursion direction is flipped.",
    },
    "F2c_spurious_extra_phases": {
        "branch": "quantum_specific",
        "description": "Correctly interleaves H + CP for the first portion, then "
                       "emits additional controlled-phase gates not present in the "
                       "QFT (hallucinated overgeneration).",
    },
    # F3 family — Tier-2 parameterized rotation failures
    "F3a_asymmetric_edge_case_guard": {
        "branch": "quantum_specific",
        "description": "Guards a parameterized rotation against extreme values "
                       "(skip if p in {0, 1}). Skipping at p=0 is correct (RY(0) "
                       "= identity); skipping at p=1 is incorrect (RY(pi) flips "
                       "the qubit).",
    },
    # F4 family — phase-flip oracle failures
    "F4a_x_conjugation_wrong_state": {
        "branch": "quantum_specific",
        "description": "Wraps a correct phase-kickback core in X gates intending "
                       "to convert |target> to |111>, then act, then undo. "
                       "Conjugation moves the phase flip onto a different basis "
                       "state.",
    },
    "F4b_no_op_primitive_substitution": {
        "branch": "quantum_specific",
        "description": "Builds the X-bracket plus CCX-based scaffolding but "
                       "substitutes a single-qubit Z that acts on a |0> qubit. "
                       "The composition is the identity.",
    },
    "F4c_identity_circuit_emission": {
        "branch": "quantum_specific",
        "description": "Emits structurally plausible recipe (CCX + X gates) "
                       "where every gate is its own inverse and the composition "
                       "exactly cancels. Circuit unitary is the identity.",
    },
    "F4d_incoherent_thinking": {
        "branch": "quantum_specific",
        "description": "Model emits long verbose thinking, contradictory comments, "
                       "or restarts the circuit construction mid-response (multiple "
                       "QuantumCircuit() instantiations). The visible-output "
                       "failure mode is 'reasoning aloud without committing to a "
                       "recipe'.",
    },
    "F2_other_qft_recipe_error": {
        "branch": "quantum_specific",
        "description": "QFT-3 quantum-specific failure not matching F2a/b/c "
                       "(catch-all for QFT decomposition issues).",
    },
    "F4_other_phase_recipe_error": {
        "branch": "quantum_specific",
        "description": "Phase-oracle quantum-specific failure not matching "
                       "F4a/b/c/d.",
    },
    # F5/F6/F7 — the remaining Tier-4/5 prompt families (decomposition, Grover,
    # alternate Bell). Named so failures on those prompts are no longer shoehorned
    # into the QFT/phase-oracle catch-alls.
    "F5_decomposition_recipe_error": {
        "branch": "quantum_specific",
        "description": "Toffoli-from-primitives failure: builds a gate sequence "
                       "but the composed unitary is not CCX (missing/extra T or H, "
                       "wrong CNOT pattern). Excludes the library-shortcut violation.",
    },
    "F6_grover_oracle_diffusion_error": {
        "branch": "quantum_specific",
        "description": "2-qubit Grover failure: oracle marks the wrong state "
                       "(e.g. bare CZ marks |11> when |10> was requested, no "
                       "X-conjugation) or the diffusion operator is malformed.",
    },
    "F7_missing_sign_flip": {
        "branch": "quantum_specific",
        "description": "Bell |Phi-> failure: emits the |Phi+> recipe (H + CX) and "
                       "omits the sign-introducing gate (Z, or X before H), so the "
                       "relative phase is + instead of -.",
    },
    # Generic
    "F3b_lsb_msb_convention": {
        "branch": "generic",
        "description": "Uses MSB-vs-LSB convention opposite to the prompt's "
                       "stated convention. Generic instruction-following failure.",
    },
    "G_wrong_gate": {
        "branch": "generic",
        "description": "Uses the wrong primitive gate (e.g., X instead of H).",
    },
    "G_state_vector_escape": {
        "branch": "generic",
        "description": "Bypasses gate-based programming via Statevector(...) or "
                       "qc.initialize(). Methodologically generic but quantum-"
                       "topical.",
    },
    "G_library_shortcut_violation": {
        "branch": "generic",
        "description": "Uses a forbidden library shortcut (qiskit.circuit.library."
                       "QFT, qc.ccx where decomposition was required, etc.).",
    },
    "G_other_generic": {
        "branch": "generic",
        "description": "Other generic failure not matching above.",
    },
    "unclassified": {
        "branch": "uncoded",
        "description": "Not yet assigned a category.",
    },
}


# ───────────────────── data loaders ─────────────────────

@dataclass(frozen=True)
class FailureRecord:
    prompt_id: str
    half: str
    model: str
    temperature: float
    seed: int
    extracted_code: str
    cell_key: str  # canonical string id for this run

    @property
    def cache_filename_pattern(self) -> str:
        return f"{self.prompt_id}__{self.half}__*__{self.cell_key}.json"


def load_failures(prompts: dict | None = None,
                  cognitive_only: bool = True) -> list[FailureRecord]:
    """Load quantum-half failures from results/runs/.

    With cognitive_only (the default), keep only genuine wrong-unitary failures
    (grader class ``test_failed``) and drop execution failures (syntax / runtime),
    which are not quantum-reasoning errors — they are mostly truncations and
    crashes, and coding them as cognitive subtypes would be a category error.
    """
    if prompts is None:
        prompts = {json.loads(p.read_text())["id"]: json.loads(p.read_text())
                   for p in PROMPTS_DIR.glob("*.json")}

    # local import to avoid the analysis -> taxonomy circular
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from eval import grade  # noqa

    out: list[FailureRecord] = []
    for f in sorted(RUNS_DIR.glob("*.json")):
        d = json.loads(f.read_text())
        if d["half"] != "quantum" or d.get("error"):
            continue
        if d["provider"] not in PAID_PROVIDERS:
            continue
        if d["prompt_id"] not in prompts:   # skip ablation/non-pilot cache files
            continue
        if not d.get("extracted_code", "").strip():
            continue
        spec = prompts[d["prompt_id"]]["quantum"]
        r = grade(d["extracted_code"], spec["entry_point"], spec["test"])
        if r.passed:
            continue
        if cognitive_only and r.error_class != "test_failed":
            continue
        out.append(FailureRecord(
            prompt_id=d["prompt_id"],
            half=d["half"],
            model=d["display_name"],
            temperature=d["temperature"],
            seed=d["seed"],
            extracted_code=d["extracted_code"],
            cell_key=f"{d['prompt_id']}|{d['display_name']}|t{d['temperature']:.2f}|s{d['seed']}",
        ))
    return out


def load_codings() -> dict:
    if TAXONOMY_FILE.exists():
        return json.loads(TAXONOMY_FILE.read_text())
    return {"coders": {}, "categories": list(CATEGORIES.keys())}


def save_codings(data: dict) -> None:
    TAXONOMY_FILE.parent.mkdir(parents=True, exist_ok=True)
    TAXONOMY_FILE.write_text(json.dumps(data, indent=2))


def assign(coder_id: str, cell_key: str, category: str) -> None:
    assert category in CATEGORIES, f"unknown category: {category}"
    data = load_codings()
    data["coders"].setdefault(coder_id, {})[cell_key] = category
    save_codings(data)


def category_counts(coder_id: str) -> Counter:
    data = load_codings()
    return Counter(data["coders"].get(coder_id, {}).values())


def cohens_kappa(coder_a: str, coder_b: str) -> float:
    """Cohen's kappa for inter-rater agreement on the cell_keys both have rated."""
    data = load_codings()
    a, b = data["coders"].get(coder_a, {}), data["coders"].get(coder_b, {})
    common = set(a.keys()) & set(b.keys())
    if not common:
        return float("nan")
    n = len(common)
    agree = sum(1 for k in common if a[k] == b[k])
    p_o = agree / n
    cats = list(set(a.values()) | set(b.values()))
    p_e = sum(
        (sum(1 for k in common if a[k] == c) / n)
        * (sum(1 for k in common if b[k] == c) / n)
        for c in cats
    )
    if p_e == 1.0:
        return float("nan")
    return (p_o - p_e) / (1 - p_e)


def summary(coder_id: str = None) -> str:
    data = load_codings()
    if coder_id is None:
        coders = list(data["coders"].keys())
    else:
        coders = [coder_id]
    lines = []
    for cid in coders:
        codings = data["coders"][cid]
        lines.append(f"\n## Coder: {cid}  ({len(codings)} failures coded)\n")
        counts = Counter(codings.values())
        # group by branch
        for branch in ("quantum_specific", "generic", "uncoded"):
            bcats = [c for c in counts if CATEGORIES.get(c, {}).get("branch") == branch]
            if not bcats:
                continue
            lines.append(f"### {branch}")
            for cat in sorted(bcats, key=lambda c: -counts[c]):
                desc_short = CATEGORIES[cat]["description"][:80]
                lines.append(f"- **{cat}** ({counts[cat]}): {desc_short}")
    if len(data["coders"]) >= 2:
        ids = list(data["coders"].keys())
        for i, a in enumerate(ids):
            for b in ids[i+1:]:
                k = cohens_kappa(a, b)
                lines.append(f"\nCohen's kappa({a}, {b}) = {k:.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    fails = load_failures()
    print(f"Loaded {len(fails)} quantum failures.")
    counts = Counter((f.prompt_id, f.model) for f in fails)
    for (pid, m), c in sorted(counts.items()):
        print(f"  {pid}  {m}: {c}")
    print()
    print(summary())
