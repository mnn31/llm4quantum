# Table 5 — Structural vs. difficulty-matched control (pilot_004_qft3)

The structural control shares the quantum task's output shape; the matched control (FFT butterfly staging) shares its *cognitive* difficulty — producing the correct ordered sequence of non-commuting operations, with no quantum semantics. A quantum failure is only isolated as quantum-specific when the model passes the **matched** control at the same cell.

| Model | Quantum | Structural ctrl | Matched ctrl |
|---|---:|---:|---:|
| Claude Opus 4.7 | 4/4 | 4/4 | 4/4 |
| Claude Sonnet 4.6 | 4/4 | 4/4 | 4/4 |
| GPT-5.5 | 4/4 | 4/4 | 4/4 |
| Gemini 2.5 Flash | 4/4 | 4/4 | 4/4 |
| GPT-5.4 Mini | 2/4 | 4/4 | 4/4 |
| Claude Haiku 4.5 | 1/4 | 4/4 | 4/4 |
| Qwen2.5-Coder-32B | 0/4 | 4/4 | 3/4 |
| Gemini 2.5 Flash-Lite | 0/4 | 4/4 | 0/4 |
| Llama-3.3-70B | 1/4 | 4/4 | 1/4 |
