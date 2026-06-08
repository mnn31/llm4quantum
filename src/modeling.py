"""
Inferential modeling of the quantum-half failures, beyond per-cell proportions.

We ask two questions the descriptive tables cannot answer on their own:
  1. Does difficulty (tier) predict failure, accounting for the fact that cells
     cluster within prompts? -> logistic regression of fail ~ tier with
     cluster-robust (by prompt) standard errors, plus a Spearman trend check.
  2. Do models differ in failure rate beyond chance? -> chi-square test of
     model x outcome on the quantum half.

Run: python -m src.modeling
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summary.csv"


def _quantum_cells():
    rows = []
    for r in csv.DictReader(SUMMARY.open()):
        if r["half"] != "quantum" or r["status"] == "ERR":
            continue
        rows.append({
            "model": r["model"], "prompt": r["prompt_id"], "tier": int(r["tier"]),
            "fail": 1 if r["status"] == "FAIL" else 0,
        })
    return rows


def run() -> dict:
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy.stats import chi2_contingency, spearmanr

    df = pd.DataFrame(_quantum_cells())
    out = {"n": len(df), "n_fail": int(df.fail.sum())}

    # 1) logistic regression fail ~ tier, cluster-robust SE by prompt
    m = smf.logit("fail ~ tier", data=df).fit(disp=False)
    mc = smf.logit("fail ~ tier", data=df).fit(
        disp=False, cov_type="cluster", cov_kwds={"groups": df["prompt"]})
    coef = mc.params["tier"]
    lo, hi = mc.conf_int().loc["tier"]
    out["tier_or"] = float(np.exp(coef))
    out["tier_or_ci"] = (float(np.exp(lo)), float(np.exp(hi)))
    out["tier_p_clustered"] = float(mc.pvalues["tier"])

    # 2) Spearman trend (tier vs per-cell failure)
    rho, p_rho = spearmanr(df["tier"], df["fail"])
    out["spearman_rho"] = float(rho)
    out["spearman_p"] = float(p_rho)

    # 3) chi-square: model x outcome (do models differ?)
    tab = pd.crosstab(df["model"], df["fail"])
    chi2, p_chi, dof, _ = chi2_contingency(tab)
    out["chi2"] = float(chi2)
    out["chi2_dof"] = int(dof)
    out["chi2_p"] = float(p_chi)

    return out


def main():
    try:
        out = run()
    except Exception as e:
        print(f"modeling failed: {type(e).__name__}: {e}")
        sys.exit(1)
    print(f"Quantum-half cells: n={out['n']}, failures={out['n_fail']}\n")
    print("Logistic regression  fail ~ tier  (cluster-robust SE by prompt):")
    lo, hi = out["tier_or_ci"]
    print(f"  odds ratio per tier = {out['tier_or']:.2f}  95% CI [{lo:.2f}, {hi:.2f}]  "
          f"p = {out['tier_p_clustered']:.4g}")
    print(f"Spearman(tier, fail): rho = {out['spearman_rho']:.3f}, p = {out['spearman_p']:.2g}")
    print(f"Chi-square model x outcome: chi2({out['chi2_dof']}) = {out['chi2']:.1f}, "
          f"p = {out['chi2_p']:.2g}")


if __name__ == "__main__":
    main()
