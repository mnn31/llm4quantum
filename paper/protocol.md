# Research Protocol — LLM4Quantum

**Working title:** *Generic or Quantum-Specific? Isolating Quantum-Specific Failure Modes in LLM Code Generation via Paired-Prompt Controls*

**Author:** Manan Gupta, The Harker School (Class of 2027)
**Endorser:** [TBD]
**Date drafted:** 2026-05-02
**Status:** Pre-registration. No experimental data has been examined as of this date.

---

## 1. Research question

When LLMs fail at generating quantum code (Qiskit, OpenQASM), are those failures *quantum-specific* — i.e., attributable to the quantum nature of the task (phase, basis, unitarity, entanglement) — or are they generic code-completion failures (API recall, syntax, indexing) that happen to surface on quantum tasks because quantum APIs are underrepresented in pretraining corpora?

This is a question about LLM cognition, not LLM performance. Answering it requires *isolating the quantum-specific signal from the general code-completion noise*.

## 2. Position relative to existing literature (as of 2026-05-02)

| Existing line of work | Representative paper(s) | Why our project is not redundant |
|---|---|---|
| Quantum-code benchmarks | Qiskit HumanEval (arXiv:2406.14712), QuanBench (2510.16779), QuanBench+ (2604.08570), QCircuitBench (2410.07961) | We do not build a new benchmark; we *augment* existing ones with classical controls and analysis. |
| Agentic / simulator-feedback synthesis | Quasar (2510.00967), Agent-Q (2504.11109), LLM4PQC (2602.09919), test-time learning (2602.03466) | We use a minimal agentic loop only as a closing demonstration, not as the contribution. |
| Generic code-LLM failure modes | "Where Do LLMs Still Struggle?" (2511.04355), "Failure-Aware Enhancements" (2602.02896) | These do not target quantum code. We extend their methodology with a quantum-specific axis. |
| Field review | "Generative AI for Quantum Circuits and Quantum Code" (2603.16216) | Survey, no original taxonomy. We answer one of its open questions. |

**Novelty claim:** to our knowledge, no published work measures the fraction of LLM quantum-code failures that survive a matched classical-code control. The contribution is the controlled measurement and the resulting taxonomy.

## 3. Hypotheses

- **H1 (primary):** ≥ 30% of LLM failures on quantum-code tasks persist after controlling for matched classical-code difficulty. We will reject the null (failures are entirely generic) if a one-sided binomial test yields p < 0.01 at the 30% threshold.
- **H2:** The persistent (quantum-specific) failures cluster into ≤ 6 named categories with inter-rater agreement κ ≥ 0.7.
- **H3:** Simulator-feedback wrapping closes the gap on syntactic and API-recall categories more than on conceptual quantum-specific categories. (Effect-size threshold pre-specified in §6.)

## 4. Method

### 4.1 Source of quantum prompts
We take the Qiskit HumanEval test set (arXiv:2406.14712) as our primary source. If volume permits, we add QuanBench tasks. We do *not* author new quantum prompts.

### 4.2 Construction of classical controls (the novel methodological step)
For each quantum prompt, we author a matched classical-code prompt that:
- Has the same input/output structure (function signature, argument shapes).
- Requires equivalent general-code skills (API recall on a non-quantum library of comparable familiarity, e.g., NumPy linear algebra; matched control flow; matched index arithmetic).
- Strips the quantum-specific element (phase, basis transform, unitarity constraint, entanglement reasoning).

Pairing is documented in `data/prompts/pairings.csv` with a justification column. A second human reader (Manan + endorser or Manan + peer) signs off on each pairing before any model is run. Pairings rejected by either reader are dropped, not reformulated.

### 4.3 Models
≥ 5 models from ≥ 3 providers, including at least one open-weights model for reproducibility. Initial set: Claude Opus 4.7, Claude Sonnet 4.6, GPT-5.2, Gemini, an open-weights model in the 70B class. Decoding: temperature 0.0 for deterministic baseline, temperature 0.7 with 5 samples for variance estimate.

### 4.4 Grading
- **Quantum half:** generated Qiskit code is executed; resulting unitary is compared to canonical solution via `qiskit.quantum_info.Operator.equiv` (exact) and Frobenius distance (continuous). Pass = exact equivalence.
- **Classical half:** unit-test pass rate via the matched test harness.
- **Failure record:** every failed quantum task gets a structured record with model output, error class (runtime / wrong unitary), and a free-text "what went wrong" annotation.

### 4.5 Failure-mode taxonomy (the headline analysis)
Two-coder hand-coding of every quantum failure into a hierarchical scheme:
- **Generic (also fails on classical control):** syntax, API hallucination, indexing, control flow, formatting.
- **Quantum-specific (passes classical control, fails quantum):** phase tracking, basis confusion, unitarity violation, entanglement / multi-qubit reasoning, gate-order non-commutativity.

Codebook drafted before coding; revisions logged. Inter-rater agreement computed on a held-out 30% sample. Disagreements adjudicated by a third coder if available; otherwise discussed and re-coded.

### 4.6 Closing demonstration: minimal agentic loop
A small wrapper that lets the LLM iterate (≤ 5 turns) with simulator feedback. Reported as a single uplift number per category. Explicitly framed as demonstrative, not as a methodological contribution; positioned against Quasar / Agent-Q / LLM4PQC, which already cover the agentic-RL space at greater depth.

## 5. Primary metric and decision rule

**Primary metric:** the **quantum-specificity ratio** = (failures that persist on quantum after passing classical control) / (total quantum failures).

**Decision rule:**
- If ratio ≥ 0.30 with p < 0.01: H1 supported, paper is publishable on its primary claim.
- If ratio < 0.30: paper still publishable, reframed as "LLM quantum-code failures are mostly generic" — a non-trivial negative result.

We commit to publishing in *both* directions to avoid HARKing.

## 6. Pre-specified analyses

- Per-model breakdown of the quantum-specificity ratio.
- Per-task-difficulty stratification.
- Cohen's κ for inter-rater taxonomy agreement.
- For H3: McNemar's test on per-task agentic-loop uplift, stratified by category.
- All sample sizes powered for the κ ≥ 0.7 and ratio ≥ 0.30 thresholds.

## 7. Reproducibility

- All code in `github.com/mnn31/llm4quantum` (private during development; public on submission).
- All LLM responses cached as JSONL.
- All seeds, model versions, API timestamps logged.
- Classical-control prompts released under the same license as the quantum source benchmark.

## 8. Limitations and risks (acknowledged up front)

- Pairing validity is the load-bearing assumption. If classical controls are not difficulty-matched, the ratio is meaningless. Mitigation: independent sign-off, public pairing rationale, sensitivity analysis varying pairing strictness.
- Inter-rater agreement may be low if the codebook is poorly designed. Mitigation: pilot codebook on 10% before full coding.
- Closed-source model behavior may shift mid-study. Mitigation: pin model identifiers + dates; cache raw responses.
- Generalization beyond Qiskit is not claimed without explicit replication on PennyLane / Cirq.

## 9. Author contributions

Manan Gupta: conceptualization, methodology, code, classical-control authoring (primary), data analysis, writing.
[Endorser]: methodology review, classical-control sign-off (secondary reader), endorsement, writing review.

## 10. Pre-registration commitment

This protocol is checked into git on the date above. Any deviation in the final paper will be enumerated in a "Deviations from pre-registration" appendix.

— *End of protocol*
