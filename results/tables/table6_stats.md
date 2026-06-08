# Table 6 — Statistics (reproducible from src/report.py)

## Per-model pass rate, 95% Wilson CI

| Model | Pass/N | Rate | 95% Wilson CI |
|---|---:|---:|---|
| Claude Sonnet 4.6 | 96/96 | 100.0% | [96.2, 100.0] |
| GPT-5.5 | 96/96 | 100.0% | [96.2, 100.0] |
| Claude Opus 4.7 | 94/96 | 97.9% | [92.7, 99.4] |
| Gemini 2.5 Flash | 45/47 | 95.7% | [85.8, 98.8] |
| GPT-5.4 Mini | 87/96 | 90.6% | [83.1, 95.0] |
| Gemini 2.5 Flash-Lite | 42/47 | 89.4% | [77.4, 95.4] |
| Claude Haiku 4.5 | 83/96 | 86.5% | [78.2, 91.9] |
| Qwen2.5-Coder-32B | 76/96 | 79.2% | [70.0, 86.1] |
| Llama-3.3-70B | 71/95 | 74.7% | [65.2, 82.4] |

_(Rule of three: a model at 96/96 has a true failure rate < 3.1% at 95% confidence; '100%' is shorthand for that upper bound, not literal zero.)_

## QFT-3 specificity under the difficulty-matched control

- 8/16 = 50.0%, 95% Wilson CI [28.0, 72.0].
- QFT-3 matched specificity = 8/16 = 50%.
- Cluster bootstrap CI (resampling the 5 models, since cells cluster by model) = [12, 93]%, wider than the naive Wilson interval and the honest one to quote.

## Predictors of failure (inferential)

- Logistic regression of quantum failure on tier, cluster-robust SE by prompt: odds ratio per tier = 1.87 (95% CI [0.90, 3.89], p = 0.092). The tier trend is suggestive but not significant once we account for prompt clustering (only 12 prompts).
- Spearman(tier, failure) at the cell level: ρ = 0.26, p = 3.1e-07.
- Models differ in quantum failure rate well beyond chance: χ²(8) = 77, p = 2.1e-13.

## Agent uplift (pre-registered McNemar + Fisher)

- Agent demo: n=36 cells; recovered (fail->pass) b=2, regressed (pass->fail) c=0.
- McNemar exact two-sided p = **0.500** (the correct paired test; not significant at n=36).
- Minimum detectable effect is large at this n: with 0 regressions, even a perfect 2/2 recovery would not reach p<0.05. The agent result is directional only.

## Taxonomy inter-rater reliability

Raters: primary, coder_gpt5, coder_gpt5mini (over 63 shared cells).

| Pair | Cohen's κ |
|---|---:|
| primary – coder_gpt5 | 0.678 |
| primary – coder_gpt5mini | 0.388 |
| coder_gpt5 – coder_gpt5mini | 0.323 |

**Fleiss' κ across all 3 raters = 0.449** (95% bootstrap CI [0.36, 0.53]).
