"""
Analysis pipeline for the paired-prompt benchmark.

Loads every cached run, re-grades it via eval.py, then emits:
  - results/summary.csv   row-per-call: prompt, half, model, temp, seed, grade
  - results/tables/*.md   model-level, tier-level, primary-metric tables
  - results/figures/*.pdf bar chart per model, per tier; failure-mode heatmap

`Quantum-specificity ratio` (the protocol's primary metric): for each model,
of all its quantum failures, what fraction *passed the matched classical
control*? A high ratio means the failures are quantum-specific (not generic
coding deficits).

Usage:
    python -m src.analysis
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eval import grade  # noqa: E402

PROMPTS_DIR = ROOT / "data" / "prompts" / "pilot"
RUNS_DIR = ROOT / "results" / "runs"
SUMMARY_CSV = ROOT / "results" / "summary.csv"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"


def load_prompts() -> dict:
    return {
        json.loads(p.read_text())["id"]: json.loads(p.read_text())
        for p in PROMPTS_DIR.glob("*.json")
    }


PAID_PROVIDERS = {"anthropic", "openai", "gemini", "hf"}


def load_runs(prompts: dict, paid_only: bool = True) -> list[dict]:
    """Load all runs. If paid_only, exclude OpenRouter free-tier infrastructure-
    test cells from the headline analysis (still cached in results/runs/, just
    not in the paper tables)."""
    rows = []
    for f in sorted(RUNS_DIR.glob("*.json")):
        d = json.loads(f.read_text())
        if paid_only and d["provider"] not in PAID_PROVIDERS:
            continue
        pid = d["prompt_id"]
        half = d["half"]
        # Skip cache files that aren't core pilot prompts (e.g. the paraphrase
        # ablation's `*_paraphrase` runs, owned by src/ablation.py).
        if pid not in prompts:
            continue
        # The matched-difficulty `classical_stress` control is reported on its
        # own by src/stress.py; keep it out of the core quantum/classical tables
        # so it can't inflate per-model pass counts.
        if half not in ("quantum", "classical"):
            continue
        spec = prompts[pid][half]
        if d.get("error"):
            status = "ERR"
        elif not d.get("extracted_code", "").strip():
            status = "EMPTY"
        else:
            r = grade(d["extracted_code"], spec["entry_point"], spec["test"])
            status = "PASS" if r.passed else "FAIL"
        rows.append({
            "prompt_id": pid,
            "half": half,
            "tier": prompts[pid]["tier"],
            "category": prompts[pid]["category"],
            "provider": d["provider"],
            "model": d["display_name"],
            "temperature": d["temperature"],
            "seed": d["seed"],
            "status": status,
            "elapsed_seconds": d.get("elapsed_seconds", 0),
        })
    return rows


# ---------- tables ----------

def per_model_summary(rows: list[dict]) -> str:
    by_model = defaultdict(lambda: {"PASS": 0, "FAIL": 0, "ERR": 0, "EMPTY": 0})
    for r in rows:
        by_model[r["model"]][r["status"]] += 1
    lines = ["| Model | Pass | Fail | Err | Empty | Pass-rate (excl ERR) |",
             "|---|---:|---:|---:|---:|---:|"]
    for m in sorted(by_model.keys()):
        c = by_model[m]
        non_err = c["PASS"] + c["FAIL"] + c["EMPTY"]
        rate = c["PASS"] / non_err * 100 if non_err else 0.0
        lines.append(f"| {m} | {c['PASS']} | {c['FAIL']} | {c['ERR']} | {c['EMPTY']} | {rate:.1f}% |")
    return "\n".join(lines)


def per_tier_summary(rows: list[dict]) -> str:
    by_tier = defaultdict(lambda: defaultdict(lambda: {"PASS": 0, "TOTAL": 0}))
    for r in rows:
        if r["status"] == "ERR":
            continue
        by_tier[(r["tier"], r["half"])][r["model"]]["TOTAL"] += 1
        if r["status"] == "PASS":
            by_tier[(r["tier"], r["half"])][r["model"]]["PASS"] += 1
    lines = ["| Tier | Half | " + " | ".join(sorted({m for r in rows for m in [r["model"]]})) + " |"]
    models = sorted({r["model"] for r in rows})
    lines = [
        "| Tier | Half | " + " | ".join(models) + " |",
        "|---|---|" + "|".join(["---:"] * len(models)) + "|",
    ]
    for key in sorted(by_tier.keys()):
        tier, half = key
        cells = []
        for m in models:
            d = by_tier[key].get(m, {"PASS": 0, "TOTAL": 0})
            if d["TOTAL"] == 0:
                cells.append("—")
            else:
                cells.append(f"{d['PASS']}/{d['TOTAL']}")
        lines.append(f"| T{tier} | {half} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def quantum_specificity_ratios(rows: list[dict]) -> str:
    """For each model, compute:
       - total quantum failures
       - of those, how many had the matched classical control pass at greedy?
       Ratio = quantum-specific / total quantum failures.
    """
    by_model_q_failures = defaultdict(list)  # model -> list of (prompt_id, seed, temp)
    classical_pass = defaultdict(set)      # cells where the classical control PASSED
    classical_observed = defaultdict(set)  # cells where it was observed (PASS or FAIL, not ERR)
    for r in rows:
        if r["half"] == "quantum" and r["status"] == "FAIL":
            by_model_q_failures[r["model"]].append((r["prompt_id"], r["seed"], r["temperature"]))
        if r["half"] == "classical" and r["status"] in ("PASS", "FAIL"):
            classical_observed[r["model"]].add((r["prompt_id"], r["seed"], r["temperature"]))
            if r["status"] == "PASS":
                classical_pass[r["model"]].add((r["prompt_id"], r["seed"], r["temperature"]))

    # Specificity must be computed only over OBSERVED matched pairs: a classical
    # cell that 429-errored is missing data, not a classical failure. Counting it
    # as "non-specific" (the old behaviour) understated the ratio.
    lines = ["| Model | Q-failures (obs. pair) | classical PASS | excl. (ctrl ERR) | specificity |",
             "|---|---:|---:|---:|---:|"]
    for m in sorted(by_model_q_failures.keys()):
        fails = by_model_q_failures[m]
        if not fails:
            continue
        observed = [k for k in fails if k in classical_observed[m]]
        excluded = len(fails) - len(observed)
        specific = sum(1 for k in observed if k in classical_pass[m])
        ratio = specific / len(observed) * 100 if observed else float("nan")
        lines.append(f"| {m} | {len(observed)} | {specific} | {excluded} | {ratio:.1f}% |")
    return "\n".join(lines) if len(lines) > 2 else "_(no quantum failures recorded yet)_"


def per_prompt_qft_table(rows: list[dict]) -> str:
    """Special-case: focus table for the QFT-3 quantum prompt — most failure-rich tier."""
    qft_rows = [r for r in rows if r["prompt_id"] == "pilot_004_qft3" and r["half"] == "quantum"]
    if not qft_rows:
        return "_(no QFT-3 data yet)_"
    by_model = defaultdict(dict)  # model -> {(temp, seed): status}
    for r in qft_rows:
        by_model[r["model"]][(r["temperature"], r["seed"])] = r["status"]
    cols = [(0.0, 0), (0.7, 0), (0.7, 1), (0.7, 2)]
    headers = ["greedy", "t=0.7 s0", "t=0.7 s1", "t=0.7 s2"]
    lines = ["| Model | " + " | ".join(headers) + " | rate |",
             "|---|" + "|".join([":-:"] * len(cols)) + "|---:|"]
    for m in sorted(by_model.keys()):
        cells = []
        passes = total = 0
        for temp, seed in cols:
            s = by_model[m].get((temp, seed), "—")
            cells.append({"PASS": "✓", "FAIL": "✗", "ERR": "—", "EMPTY": "∅"}.get(s, s))
            if s in ("PASS", "FAIL", "EMPTY"):
                total += 1
                if s == "PASS":
                    passes += 1
        rate = f"{passes}/{total}" if total else "—"
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {rate} |")
    return "\n".join(lines)


# ---------- figures ----------

def emit_figures(rows: list[dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figures")
        return

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 1: Pass rate per model, split by half
    by_model_half = defaultdict(lambda: {"PASS": 0, "TOTAL": 0})
    for r in rows:
        if r["status"] == "ERR":
            continue
        by_model_half[(r["model"], r["half"])]["TOTAL"] += 1
        if r["status"] == "PASS":
            by_model_half[(r["model"], r["half"])]["PASS"] += 1

    models = sorted({m for (m, _) in by_model_half.keys()})
    fig, ax = plt.subplots(figsize=(11, 5.5))
    width = 0.38
    xs = range(len(models))
    q_rates = []
    c_rates = []
    for m in models:
        q = by_model_half.get((m, "quantum"), {"PASS": 0, "TOTAL": 0})
        c = by_model_half.get((m, "classical"), {"PASS": 0, "TOTAL": 0})
        q_rates.append(q["PASS"] / q["TOTAL"] * 100 if q["TOTAL"] else 0)
        c_rates.append(c["PASS"] / c["TOTAL"] * 100 if c["TOTAL"] else 0)
    ax.bar([x - width/2 for x in xs], q_rates, width, label="Quantum", color="#3b6ea5")
    ax.bar([x + width/2 for x in xs], c_rates, width, label="Classical (control)", color="#a87a3b")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Pass rate (%)")
    ax.set_title("Pass rate per model: quantum vs matched classical control")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_pass_rate_per_model.pdf")
    plt.savefig(FIGURES_DIR / "fig1_pass_rate_per_model.png", dpi=150)
    plt.close()

    # Figure 2: Per-tier quantum pass rate, line per model
    tiers = sorted({r["tier"] for r in rows})
    fig, ax = plt.subplots(figsize=(9, 5))
    for m in models:
        per_tier = []
        for t in tiers:
            sub = [r for r in rows
                   if r["model"] == m and r["tier"] == t and r["half"] == "quantum"
                   and r["status"] != "ERR"]
            if not sub:
                per_tier.append(None)
            else:
                per_tier.append(sum(1 for r in sub if r["status"] == "PASS") / len(sub) * 100)
        # Plot only non-None
        xs_p = [t for t, v in zip(tiers, per_tier) if v is not None]
        ys_p = [v for v in per_tier if v is not None]
        if xs_p:
            ax.plot(xs_p, ys_p, marker="o", label=m)
    ax.set_xlabel("Tier")
    ax.set_ylabel("Quantum-half pass rate (%)")
    ax.set_xticks(tiers)
    ax.set_xticklabels([f"T{t}" for t in tiers])
    ax.set_ylim(-5, 105)
    ax.set_title("Per-tier quantum pass rate by model")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_per_tier_quantum.pdf")
    plt.savefig(FIGURES_DIR / "fig2_per_tier_quantum.png", dpi=150)
    plt.close()


def emit_taxonomy_figure() -> None:
    """Stacked bar: per-model count of each failure subtype on the quantum half."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    tax_path = ROOT / "results" / "taxonomy.json"
    if not tax_path.exists():
        return
    data = json.loads(tax_path.read_text())
    primary = data["coders"].get("primary", {})
    if not primary:
        return

    # Map cell_key -> (model, category)
    runs = load_runs({json.loads(p.read_text())["id"]: json.loads(p.read_text())
                       for p in PROMPTS_DIR.glob("*.json")}, paid_only=True)
    cell_to_model = {}
    for r in runs:
        if r["half"] != "quantum" or r["status"] != "FAIL":
            continue
        key = f"{r['prompt_id']}|{r['model']}|t{r['temperature']:.2f}|s{r['seed']}"
        cell_to_model[key] = r["model"]

    by_model_cat = defaultdict(lambda: defaultdict(int))
    for cell_key, cat in primary.items():
        if cell_key not in cell_to_model:
            continue
        by_model_cat[cell_to_model[cell_key]][cat] += 1

    if not by_model_cat:
        return
    models = sorted(by_model_cat.keys())
    # Pick the categories that appear, ordered by total
    all_cats = defaultdict(int)
    for m, cats in by_model_cat.items():
        for c, n in cats.items():
            all_cats[c] += n
    cat_order = sorted(all_cats.keys(), key=lambda c: -all_cats[c])

    fig, ax = plt.subplots(figsize=(11, 5.5))
    bottom = [0] * len(models)
    palette = plt.get_cmap("tab20").colors
    for i, cat in enumerate(cat_order):
        vals = [by_model_cat[m].get(cat, 0) for m in models]
        ax.bar(models, vals, bottom=bottom,
               label=cat.replace("_", " ").replace("F2 other", "F2 (other)").replace("F4 other", "F4 (other)"),
               color=palette[i % 20])
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel("Quantum-half failures")
    ax.set_title("Failure-mode subtypes per model (paid panel, all tiers)")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_taxonomy_per_model.pdf")
    plt.savefig(FIGURES_DIR / "fig3_taxonomy_per_model.png", dpi=150)
    plt.close()


def emit_agent_figure() -> None:
    """Plot agent uplift: per-round cumulative pass rate."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    summary_path = ROOT / "results" / "agent_runs" / "_summary.json"
    if not summary_path.exists():
        return
    data = json.loads(summary_path.read_text())
    if not data:
        return

    n_total = len(data)
    by_round = [0] * 4
    for r in data:
        first = r.get("first_pass_round")
        if first is None:
            continue
        for i in range(first, 4):
            by_round[i] += 1
    rates = [b / n_total * 100 for b in by_round]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(range(4), rates, color=["#3b6ea5", "#5a8db5", "#7aa9c5", "#9bc4d6"])
    for i, r in enumerate(rates):
        ax.text(i, r + 1, f"{r:.1f}%", ha="center", fontsize=10)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["round 0\n(single-shot)", "after R1", "after R2", "after R3"])
    ax.set_ylabel("Cumulative pass rate (%)")
    ax.set_ylim(0, max(rates) * 1.18 if rates else 100)
    ax.set_title(f"Agent: cumulative pass rate vs.\\ repair-round budget (n = {n_total} cells)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_agent_uplift.pdf")
    plt.savefig(FIGURES_DIR / "fig4_agent_uplift.png", dpi=150)
    plt.close()


# ---------- main ----------

def main():
    prompts = load_prompts()
    rows = load_runs(prompts)
    if not rows:
        print("No runs found. Run `python -m src.runner` first.")
        return

    # CSV
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / "table1_per_model.md").write_text(
        "# Table 1 — Per-model results\n\n" + per_model_summary(rows) + "\n"
    )
    (TABLES_DIR / "table2_per_tier.md").write_text(
        "# Table 2 — Per-tier per-model pass counts (excl. API errors)\n\n" + per_tier_summary(rows) + "\n"
    )
    (TABLES_DIR / "table3_quantum_specificity.md").write_text(
        "# Table 3 — Quantum-specificity ratio (primary metric)\n\n"
        "For each model: of its quantum-half failures, what fraction had the matched "
        "classical control pass at the same (prompt, seed, temperature)? "
        "High ratio = failures are quantum-specific (not generic coding deficits).\n\n"
        + quantum_specificity_ratios(rows) + "\n"
    )
    (TABLES_DIR / "table4_qft3_grid.md").write_text(
        "# Table 4 — QFT-3 quantum half, per-cell\n\n" + per_prompt_qft_table(rows) + "\n"
    )

    emit_figures(rows)
    emit_taxonomy_figure()
    emit_agent_figure()

    print(f"Wrote {SUMMARY_CSV} ({len(rows)} rows).")
    print(f"Wrote tables to {TABLES_DIR}/")
    print(f"Wrote figures to {FIGURES_DIR}/")
    # Quick console dump of headline tables
    print("\n" + "=" * 70)
    print("PER-MODEL SUMMARY")
    print("=" * 70)
    print(per_model_summary(rows))
    print("\n" + "=" * 70)
    print("QUANTUM-SPECIFICITY RATIO (primary metric)")
    print("=" * 70)
    print(quantum_specificity_ratios(rows))
    print("\n" + "=" * 70)
    print("QFT-3 PER-CELL")
    print("=" * 70)
    print(per_prompt_qft_table(rows))


if __name__ == "__main__":
    main()
