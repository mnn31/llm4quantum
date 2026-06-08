"""
Difficulty-matched ("stress") control runner.

The original `classical` halves in each paired prompt are *structural* controls:
they share the quantum task's output shape and normalization but not its
cognitive difficulty. Empirically they sit at ~99.5% pass, so "model passed
classical, failed quantum" rules out very little — the classical task was never
hard enough to fail on generic grounds.

A `classical_stress` half (where present) fixes that. It is a non-quantum task
that demands the *same* cognitive operation the quantum task's failures actually
stem from — e.g. for QFT-3, producing the correct ordered sequence of staged,
non-commuting butterfly transforms (the classical FFT) rather than a one-shot
formula. If a model passes the stress control but still fails the quantum task,
the quantum failure is isolated to quantum-specific reasoning, not generic
difficulty at ordered composition.

This script runs ONLY the `classical_stress` half (the quantum and structural
halves are already cached by src.runner), grades it, and reports, per model and
per prompt, the stress-control pass rate and the strengthened specificity:
of the model's quantum failures at a cell, did the stress control pass there?

Usage:
    python -m src.stress              # full paid panel
    python -m src.stress --models Qwen2.5-Coder-32B Llama-3.3-70B
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eval import grade  # noqa: E402
from runner import (  # noqa: E402
    GenerationCall, PAID_MODELS, build_clients, cache_path, load_env, run_one,
)

PROMPTS_DIR = ROOT / "data" / "prompts" / "pilot"
RUNS_DIR = ROOT / "results" / "runs"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
STRESS_HALF = "classical_stress"
# Same decoding grid as the main run: greedy + three stochastic seeds.
CELLS = [(0.0, 0), (0.7, 0), (0.7, 1), (0.7, 2)]


def _half_pass_rate(prompt_id: str, half: str) -> dict[str, tuple[int, int]]:
    """model -> (pass, total) for a cached half, re-graded from disk."""
    import glob
    prompts = {json.loads(p.read_text())["id"]: json.loads(p.read_text())
               for p in PROMPTS_DIR.glob("*.json")}
    spec = prompts[prompt_id][half]
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for f in glob.glob(str(RUNS_DIR / f"{prompt_id}__{half}__*.json")):
        d = json.loads(Path(f).read_text())
        if d.get("error") or not d.get("extracted_code", "").strip():
            continue
        out[d["display_name"]][1] += 1
        if grade(d["extracted_code"], spec["entry_point"], spec["test"]).passed:
            out[d["display_name"]][0] += 1
    return {m: (p, t) for m, (p, t) in out.items()}


def prompts_with_stress() -> dict[str, dict]:
    out = {}
    for path in sorted(PROMPTS_DIR.glob("*.json")):
        d = json.loads(path.read_text())
        if STRESS_HALF in d:
            out[d["id"]] = d
    return out


def quantum_fail_cells(prompt_id: str) -> dict[str, set[tuple[float, int]]]:
    """model -> {(temp, seed)} where the quantum half failed (re-graded from cache)."""
    import glob
    prompts = {json.loads(p.read_text())["id"]: json.loads(p.read_text())
               for p in PROMPTS_DIR.glob("*.json")}
    spec = prompts[prompt_id]["quantum"]
    fails: dict[str, set] = defaultdict(set)
    for f in glob.glob(str(RUNS_DIR / f"{prompt_id}__quantum__*.json")):
        d = json.loads(Path(f).read_text())
        if d.get("error") or not d.get("extracted_code", "").strip():
            continue
        if not grade(d["extracted_code"], spec["entry_point"], spec["test"]).passed:
            fails[d["display_name"]].add((float(d["temperature"]), int(d["seed"])))
    return fails


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*", default=None,
                   help="Restrict to these display names (default: full paid panel).")
    args = p.parse_args()

    load_env()
    clients = build_clients()
    models = [m for m in PAID_MODELS if m.provider in clients]
    if args.models:
        models = [m for m in models if m.display_name in args.models]
    if not models:
        print("No runnable models. Check provider keys in .env.")
        sys.exit(1)

    prompts = prompts_with_stress()
    if not prompts:
        print("No prompts carry a `classical_stress` half yet.")
        sys.exit(1)
    print(f"Stress control on {len(prompts)} prompt(s): {list(prompts)}")
    print(f"Panel ({len(models)}): {[m.display_name for m in models]}\n")

    grid: dict[tuple[str, str], dict[tuple[float, int], str]] = defaultdict(dict)
    for pid, d in prompts.items():
        spec = d[STRESS_HALF]
        for model in models:
            for temp, seed in CELLS:
                seeds = [0] if temp == 0.0 else [seed]
                call = GenerationCall(prompt=spec["prompt"], model=model,
                                      seed=seeds[0], temperature=temp)
                rec = run_one(call, pid, STRESS_HALF, clients[model.provider], RUNS_DIR)
                if rec.error:
                    status = "ERR"
                elif not rec.extracted_code.strip():
                    status = "EMPTY"
                else:
                    status = "PASS" if grade(rec.extracted_code, spec["entry_point"],
                                             spec["test"]).passed else "FAIL"
                grid[(pid, model.display_name)][(temp, seed)] = status
                print(f"  {pid:22s} {model.display_name:24s} t={temp:.1f} s={seed} -> {status}")

    # ---- report ----
    print("\n" + "=" * 72)
    print("STRESS-CONTROL PASS RATE  (can the model do the matched non-quantum task?)")
    print("=" * 72)
    for pid in prompts:
        print(f"\n{pid}")
        for model in models:
            cells = grid[(pid, model.display_name)]
            obs = [s for s in cells.values() if s in ("PASS", "FAIL")]
            rate = f"{obs.count('PASS')}/{len(obs)}" if obs else "—"
            print(f"  {model.display_name:24s} stress {rate}")

    print("\n" + "=" * 72)
    print("STRENGTHENED SPECIFICITY  (quantum FAIL at a cell where the stress control PASSED)")
    print("=" * 72)
    for pid in prompts:
        qfails = quantum_fail_cells(pid)
        print(f"\n{pid}")
        tot_q = tot_spec = 0
        for model in models:
            cells = qfails.get(model.display_name, set())
            if not cells:
                continue
            spec_hits = sum(1 for c in cells
                            if grid[(pid, model.display_name)].get(c) == "PASS")
            tot_q += len(cells); tot_spec += spec_hits
            print(f"  {model.display_name:24s} q-fails {len(cells):2d}  "
                  f"stress-PASS-at-same-cell {spec_hits:2d}  "
                  f"({spec_hits/len(cells)*100:.0f}% still quantum-specific)")
        if tot_q:
            print(f"  {'TOTAL':24s} q-fails {tot_q:2d}  stress-PASS {tot_spec:2d}  "
                  f"({tot_spec/tot_q*100:.1f}%)")

    emit_stress_outputs(grid, prompts, models)


def emit_stress_outputs(grid, prompts, models) -> None:
    """Write the structural-vs-matched comparison table and figure used in the
    paper: per model, the quantum-half rate, the structural classical control,
    and the matched stress control."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    order = ["Claude Opus 4.7", "Claude Sonnet 4.6", "GPT-5.5", "Gemini 2.5 Flash",
             "GPT-5.4 Mini", "Claude Haiku 4.5", "Qwen2.5-Coder-32B",
             "Gemini 2.5 Flash-Lite", "Llama-3.3-70B"]
    panel = [m for m in order if any(m == mm.display_name for mm in models)]

    for pid in prompts:
        q = _half_pass_rate(pid, "quantum")
        struct = _half_pass_rate(pid, "classical")

        def rate(d, m):
            p, t = d.get(m, (0, 0))
            return f"{p}/{t}" if t else "—"

        lines = [
            f"# Table 5 — Structural vs. difficulty-matched control ({pid})\n",
            "The structural control shares the quantum task's output shape; the matched "
            "control (FFT butterfly staging) shares its *cognitive* difficulty — producing "
            "the correct ordered sequence of non-commuting operations, with no quantum "
            "semantics. A quantum failure is only isolated as quantum-specific when the "
            "model passes the **matched** control at the same cell.\n",
            "| Model | Quantum | Structural ctrl | Matched ctrl |",
            "|---|---:|---:|---:|",
        ]
        for m in panel:
            cells = grid[(pid, m)]
            obs = [s for s in cells.values() if s in ("PASS", "FAIL")]
            matched = f"{obs.count('PASS')}/{len(obs)}" if obs else "—"
            lines.append(f"| {m} | {rate(q, m)} | {rate(struct, m)} | {matched} |")
        (TABLES_DIR / "table5_stress_control.md").write_text("\n".join(lines) + "\n")

    # figure: grouped bars (quantum / structural / matched) for the first stress prompt
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pid = next(iter(prompts))
    q = _half_pass_rate(pid, "quantum")
    struct = _half_pass_rate(pid, "classical")

    def pct(d, m):
        p, t = d.get(m, (0, 0))
        return p / t * 100 if t else 0.0

    def matched_pct(m):
        obs = [s for s in grid[(pid, m)].values() if s in ("PASS", "FAIL")]
        return obs.count("PASS") / len(obs) * 100 if obs else 0.0

    xs = range(len(panel))
    w = 0.27
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.bar([x - w for x in xs], [pct(q, m) for m in panel], w,
           label="Quantum (QFT-3)", color="#3b6ea5")
    ax.bar(list(xs), [pct(struct, m) for m in panel], w,
           label="Structural control (transcription)", color="#c9b08a")
    ax.bar([x + w for x in xs], [matched_pct(m) for m in panel], w,
           label="Matched control (FFT ordering)", color="#a8443b")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(panel, rotation=30, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Pass rate (%)")
    ax.set_title("QFT-3: the structural control is at ceiling; the matched control "
                 "separates models\n(quantum-specific = passes matched control but fails quantum)")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_stress_control.pdf")
    plt.savefig(FIGURES_DIR / "fig5_stress_control.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
