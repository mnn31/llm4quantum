# LLM4Quantum

**Working title:** *Generic or Quantum-Specific? Why the Control Matters: Difficulty-Matched Probes of LLM Quantum-Code Failures*

**Author:** Manan Gupta, The Harker School
**Status:** Manuscript prepared for submission to *Quantum Machine Intelligence* (Springer Nature). The `paper/` directory holds both the arXiv build and the Springer/QMI submission package (`paper/qmi/`).

## The question

When an LLM fails to generate correct quantum code (Qiskit), is the failure
**quantum-specific** (phase, basis, unitarity, entanglement reasoning) or a
**generic** code-LLM weakness (API recall, indexing, ordering) that happens to
surface on quantum tasks? We probe this with a **paired-prompt** design: every
quantum task is matched with a classical task that needs related general
programming skills but none of the quantum content.

## What we found

**The choice of control determines the answer.** This is the central, and most
honest, result.

- A **structural** control matched on output *shape* (for example "return this
  constant array") passes 99.5% of the time. So whenever a quantum cell fails,
  its structural twin passed almost automatically (71 of 71 observed pairs).
  That 100% is not evidence of quantum-specificity; it just shows the control is
  too easy to fail, so it cannot discriminate.
- A **difficulty-matched** control for the QFT-3 case study tells a different
  story. We use the classical iterative Cooley-Tukey FFT, which needs the same
  ordered composition of non-commuting operations but has no quantum semantics,
  and we grade the intermediate butterfly stages so the easy O(N²) formula
  cannot pass. Under this control, QFT-3 specificity drops to **8 of 16 (50%,
  95% Wilson CI [28, 72])** and splits by model: Claude Haiku 4.5 and GPT-5.4
  Mini fail the QFT while passing the classical ordering task (genuinely
  quantum-specific), whereas Gemini 2.5 Flash-Lite and Llama-3.3-70B fail both
  (generic ordering weakness). The frontier models pass the matched control 4/4,
  so it is fair, not impossibly hard. A cluster bootstrap over models gives a wide
  honest CI of [12, 93]%, and 81% of the QFT-3 failures persist under a reworded
  prompt (so they are not wording artifacts). Robustness: Gemini (the only model
  genuinely reasoning-suppressed) keeps all 6 of its suppressed-budget failures at
  full thinking budget, and models differ in failure rate far beyond chance
  (χ²(8)=77, though that p ignores prompt clustering).

**A framework for when a matched control can exist at all.** Not every quantum
task has a difficulty-matched classical twin.

- *Transferable-difficulty* tasks (QFT, Grover) are hard for a reason that
  survives translation to a classical algorithm. A matched control exists and
  specificity is measurable.
- *Quantum-native-difficulty* tasks (the phase oracles, Toffoli decomposition,
  the Bell sign-flip) have a target that is trivial to write classically, so no
  difficulty-matched control can exist. **44 of the 63 failures (70%) fall here.**
  This is a *scoping* statement, not a specificity result: for these we *cannot
  measure* specificity, and we do **not** claim they are quantum-specific — our own
  independent re-coder labels the Bell-sign-flip family as *generic* wrong-gate
  errors. The honest headline is that the one prompt we *could* control (QFT-3)
  gives 50%, and the rest await better controls.

## Failure-mode taxonomy (real inter-rater reliability)

Of the 73 quantum-half failures, 63 are genuine wrong-unitary errors and 10 are
execution failures (syntax/runtime, several of them completions truncated by an
initial token-budget bug that is now fixed). The cognitive taxonomy covers the
63. The author codes them (heuristic auto-classifier plus manual review), and
independent non-Claude LLM re-coders check reproducibility, blind to the primary
labels. The capable rater (GPT-5.5) reaches **Cohen's κ = 0.68** on the fine
subtypes (a smaller model agrees less, κ = 0.39). Important caveat: this κ is over
*subtypes*; the author coded all 63 failures quantum-specific, so the binary
quantum-specific-vs-generic axis has **no measured reliability** — and the raters
actually disagree there (GPT-5.5 calls the Bell-sign-flip family generic). LLM
raters, not humans; a blind human re-coding is the real next step.

| Code | Subtype | Family |
|---|---|---|
| F2a | Gate-cluster ordering (all H's, then all CPs) | QFT |
| F2b | Reversed iteration direction | QFT |
| F2c | Spurious extra phases | QFT |
| F4a | X-conjugation onto the wrong basis state | phase oracle |
| F4c | Identity-circuit emission | phase oracle |
| F5 | Decomposition recipe error | Toffoli |
| F7 | Missing sign flip (emits \|Φ+⟩ for \|Φ−⟩) | Bell |

## Models (9 paid panel)

Anthropic Claude Opus 4.7 / Sonnet 4.6 / Haiku 4.5; OpenAI GPT-5.5 / GPT-5.4
Mini; Google Gemini 2.5 Flash / Flash-Lite; Qwen2.5-Coder-32B and Llama-3.3-70B
via HuggingFace. A free OpenRouter panel is used for infrastructure testing only
and is excluded from the headline analysis.

## Layout

```
.
├── data/prompts/pilot/    # 12 paired prompts; QFT-3 also has a `classical_stress` matched control
├── src/
│   ├── eval.py            # grader (Operator.equiv / Statevector.equiv, up to global phase)
│   ├── runner.py          # multi-provider runner with sha256 response cache
│   ├── stress.py          # difficulty-matched control runner + analysis
│   ├── analysis.py        # CSV + tables + figures
│   ├── stats.py           # Wilson CI, McNemar, Cohen's + Fleiss' kappa, bootstrap
│   ├── report.py          # single source of truth for the paper's statistics
│   ├── modeling.py        # logistic regression + chi-square (failure structure)
│   ├── ablation.py        # paraphrase-invariance ablation
│   ├── recode.py          # independent cross-provider re-coding (kappa)
│   ├── taxonomy.py        # failure-mode coding helper
│   ├── handcode.py        # heuristic auto-classifier
│   └── agent.py           # closing simulator-feedback demo
├── results/
│   ├── runs/              # cached responses (json, sha256-keyed)
│   ├── tables/ figures/   # generated artifacts (incl. table5/fig5 stress control, table6 stats)
│   ├── taxonomy.json      # primary coder assignments
│   ├── coders.json        # all three raters (for the kappa)
│   └── summary.csv
├── paper/                 # main.tex (builds via tectonic), refs.bib, protocol.md
└── tests/                 # 28 tests: grading, runner/cache, stats, control cheat-resistance
```

## Running

Set keys in `.env` (template at `.env.example`). Then:

```bash
uv venv && source .venv/bin/activate && uv pip install -e .
python -m pytest tests/ -q          # 28 tests
python -m src.runner --paid-only    # greedy + 3 stochastic seeds
python -m src.analysis              # CSV + tables + figures
python -m src.stress                # difficulty-matched control + table5/fig5
python src/handcode.py              # taxonomy first pass
python -m src.report                # all paper statistics -> table6
python -m src.agent --provider anthropic   # agent demo
```

## Reproducibility

- Python env via `uv`. All responses cached at `results/runs/<sha256>.json`; cached cells skip the API.
- Anthropic Claude 4.x deprecated `temperature` (adaptive sampling); nominal seeds are recorded for cache keys.
- Gemini free-tier 429s drop some cells; these are reported as missing data, not imputed.
- Deviations from the pre-registered protocol are enumerated in the paper.
