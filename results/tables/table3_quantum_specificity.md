# Table 3 — Quantum-specificity ratio (primary metric)

For each model: of its quantum-half failures, what fraction had the matched classical control pass at the same (prompt, seed, temperature)? High ratio = failures are quantum-specific (not generic coding deficits).

| Model | Q-failures (obs. pair) | classical PASS | excl. (ctrl ERR) | specificity |
|---|---:|---:|---:|---:|
| Claude Haiku 4.5 | 13 | 13 | 0 | 100.0% |
| Claude Opus 4.7 | 2 | 2 | 0 | 100.0% |
| GPT-5.4 Mini | 8 | 8 | 0 | 100.0% |
| Gemini 2.5 Flash | 1 | 1 | 1 | 100.0% |
| Gemini 2.5 Flash-Lite | 5 | 5 | 0 | 100.0% |
| Llama-3.3-70B | 23 | 23 | 1 | 100.0% |
| Qwen2.5-Coder-32B | 19 | 19 | 0 | 100.0% |
