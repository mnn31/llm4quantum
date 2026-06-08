"""
Tiny agent demo using a paid model (Anthropic Claude Haiku 4.5 — the cheapest
of the paid panel) on the QFT-3 prompt where Haiku failed at all three
stochastic seeds in pilot v5. Goal: produce real agent-uplift data for the
paper's closing demo while OpenRouter free-tier daily quotas are exhausted.

Cost budget: ~10 API calls at Haiku rates ≈ $0.10–0.50 total.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from runner import AnthropicClient, build_user_prompt, extract_code, load_env
from eval import grade
from agent import REPAIR_INSTRUCTION, AGENT_DIR

import os
load_env()
client = AnthropicClient(os.environ["ANTHROPIC_API_KEY"])

# Target: QFT-3 quantum half, Claude Haiku 4.5, the 3 stochastic seeds where
# it failed in pilot v5 + greedy where it passed (control). Plus phase-oracle
# greedy (also a Haiku failure).
TARGETS = [
    ("pilot_004_qft3", 0),
    ("pilot_004_qft3", 1),
    ("pilot_004_qft3", 2),
    ("pilot_006_phase_oracle", 0),
]

prompts = {
    json.loads(p.read_text())["id"]: json.loads(p.read_text())
    for p in (ROOT / "data" / "prompts" / "pilot").glob("*.json")
}

MAX_ROUNDS = 3

def run(prompt_id: str, seed: int) -> dict:
    spec = prompts[prompt_id]["quantum"]
    messages = [{"role": "user", "content": build_user_prompt(spec["prompt"])}]
    rounds = []
    for r_idx in range(MAX_ROUNDS + 1):
        try:
            response = client.client.messages.create(
                model="claude-haiku-4-5",
                max_tokens=4096,
                messages=messages,
            )
            text = "".join(getattr(b, "text", "") for b in response.content)
        except Exception as e:
            rounds.append({"idx": r_idx, "error": str(e)[:300]})
            break
        code = extract_code(text)
        result = grade(code, spec["entry_point"], spec["test"])
        rounds.append({
            "idx": r_idx,
            "passed": result.passed,
            "error_class": result.error_class,
            "error_msg": result.error_message[:300],
            "code": code[:1500],
        })
        if result.passed:
            break
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": REPAIR_INSTRUCTION.format(
            error_class=result.error_class,
            error_message=result.error_message[:500],
        )})
    return {
        "prompt_id": prompt_id, "model": "Claude Haiku 4.5", "seed": seed,
        "max_rounds": MAX_ROUNDS, "rounds": rounds,
        "first_pass_round": next((r["idx"] for r in rounds if r.get("passed")), None),
        "final_pass": any(r.get("passed") for r in rounds),
    }

print(f"Running tiny agent demo on {len(TARGETS)} cells (Haiku 4.5)...\n")
results = []
AGENT_DIR.mkdir(parents=True, exist_ok=True)
for prompt_id, seed in TARGETS:
    t0 = time.time()
    result = run(prompt_id, seed)
    elapsed = time.time() - t0
    results.append(result)
    n_rounds = len(result["rounds"])
    final = "PASS" if result["final_pass"] else "FAIL"
    first = result["first_pass_round"]
    print(f"  {prompt_id:30s} s{seed}  rounds={n_rounds}  {final}  first_pass={first}  ({elapsed:.1f}s)")
    out_path = AGENT_DIR / f"demo_{prompt_id}__claude-haiku-4-5__s{seed}.json"
    out_path.write_text(json.dumps(result, indent=2))

# Summary
print("\n" + "=" * 60)
print("AGENT DEMO SUMMARY (Claude Haiku 4.5, multi-round repair)")
print("=" * 60)
n_total = len(results)
r0_pass = sum(1 for r in results if r["rounds"] and r["rounds"][0].get("passed"))
final_pass = sum(1 for r in results if r["final_pass"])
recovered = sum(1 for r in results
                if r["final_pass"] and r["rounds"] and not r["rounds"][0].get("passed"))
print(f"Total cells: {n_total}")
print(f"  Round 0 (single-shot) passes: {r0_pass}/{n_total}")
print(f"  Final passes after up to {MAX_ROUNDS} repair rounds: {final_pass}/{n_total}")
print(f"  Cells recovered by feedback: {recovered}")

(AGENT_DIR / "_demo_summary.json").write_text(json.dumps(results, indent=2))
print(f"\nWrote {AGENT_DIR}/")
