"""
Thinking-budget ablation.

For the headline run we suppressed hidden reasoning on the reasoning-capable models
(GPT-5.x at reasoning_effort=minimal, Gemini at thinking_budget=0) so the output
budget went to visible code. A fair reviewer asks: did that suppression CAUSE some
of those models' failures? We test it by re-running each reasoning-capable model's
quantum failures with the budget turned UP (GPT reasoning_effort=high, Gemini
thinking_budget=4096), grading with the original test. If the failures persist,
they are not artifacts of budget suppression.

Cached under a `<pid>_fulleffort` prompt id so they never touch the headline tables.

    python -m src.ablation_thinking
"""
from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eval import grade  # noqa: E402
from runner import load_env, build_clients, GenerationCall, PAID_MODELS, run_one  # noqa: E402

PROMPTS_DIR = ROOT / "data" / "prompts" / "pilot"
RUNS = ROOT / "results" / "runs"
# reasoning-capable models whose budget we suppressed in the headline run
REASONING_MODELS = {"GPT-5.4 Mini", "Gemini 2.5 Flash", "Gemini 2.5 Flash-Lite"}


def failures_by_model():
    prompts = {json.loads(p.read_text())["id"]: json.loads(p.read_text())
               for p in PROMPTS_DIR.glob("*.json")}
    out = defaultdict(list)
    for f in glob.glob(str(RUNS / "*__quantum__*.json")):
        d = json.loads(Path(f).read_text())
        if d["display_name"] not in REASONING_MODELS:
            continue
        if d.get("error") or not d.get("extracted_code", "").strip():
            continue
        if d["prompt_id"] not in prompts:
            continue
        spec = prompts[d["prompt_id"]]["quantum"]
        if not grade(d["extracted_code"], spec["entry_point"], spec["test"]).passed:
            out[d["display_name"]].append((d["prompt_id"], float(d["temperature"]), int(d["seed"])))
    return out, prompts


def main():
    load_env()
    clients = build_clients()
    fails, prompts = failures_by_model()
    name_to_spec = {m.display_name: m for m in PAID_MODELS}
    print("Re-running reasoning-model failures at FULL budget:\n")
    persisted = total = 0
    for model_name, cells in sorted(fails.items()):
        m = name_to_spec.get(model_name)
        if not m or m.provider not in clients:
            print(f"  {model_name}: not runnable ({m.provider if m else '?'}); skipping")
            continue
        still = ran = 0
        for (pid, t, s) in cells:
            qspec = prompts[pid]["quantum"]
            kw = {}
            if m.provider == "openai":
                kw["reasoning_effort"] = "high"
            elif m.provider == "gemini":
                kw["thinking_budget"] = 4096
            call = GenerationCall(prompt=qspec["prompt"], model=m, seed=s, temperature=t, **kw)
            rec = run_one(call, f"{pid}_fulleffort", "quantum", clients[m.provider], RUNS)
            if rec.error or not rec.extracted_code.strip():
                continue
            ran += 1
            total += 1
            if not grade(rec.extracted_code, qspec["entry_point"], qspec["test"]).passed:
                still += 1
                persisted += 1
        print(f"  {model_name:24s} suppressed-budget failures {len(cells)}; "
              f"re-ran {ran}; still fail at full budget {still}")
    if total:
        print(f"\nPersistence at full reasoning budget: {persisted}/{total} = "
              f"{persisted/total*100:.0f}% of suppressed-budget failures remain failures.")
    else:
        print("\nNo cells were runnable (likely provider rate limits).")


if __name__ == "__main__":
    main()
