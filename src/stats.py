"""
Small, dependency-light statistics used by the paper. Every function here is
exercised by tests/test_stats.py against hand-computed or reference values.

We keep these explicit (rather than pulling in statsmodels) so the numbers in
the paper are auditable from ~40 lines of code.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n.

    Preferred over the normal (Wald) interval for small n and proportions near
    0 or 1 — which is exactly our regime (e.g. 8/16, or 96/96).
    """
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test on the discordant pairs of a paired design.

    `b` = count that flipped one way (e.g. fail->pass under the agent),
    `c` = count that flipped the other way (pass->fail). Concordant pairs are
    ignored, as McNemar requires. Returns the exact binomial two-sided p-value.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Cohen's kappa for two raters over paired label sequences a, b."""
    if len(a) != len(b):
        raise ValueError("rater label sequences must be the same length")
    n = len(a)
    if n == 0:
        return float("nan")
    p_o = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    cats = set(ca) | set(cb)
    p_e = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    if p_e == 1.0:
        return float("nan")
    return (p_o - p_e) / (1.0 - p_e)


def fleiss_kappa(items: Sequence[dict]) -> float:
    """Fleiss' kappa for >=2 raters. `items` is a list of per-item category
    -> count dicts (each summing to the same number of raters)."""
    if not items:
        return float("nan")
    cats = sorted({c for it in items for c in it})
    rows = [[it.get(c, 0) for c in cats] for it in items]
    n = sum(rows[0])
    if n < 2:
        return float("nan")
    N = len(rows)
    P_i = [((sum(x * x for x in row) - n) / (n * (n - 1))) for row in rows]
    P_bar = sum(P_i) / N
    col_tot = [sum(row[j] for row in rows) for j in range(len(cats))]
    p_j = [ct / (N * n) for ct in col_tot]
    P_e = sum(pj * pj for pj in p_j)
    if P_e == 1.0:
        return float("nan")
    return (P_bar - P_e) / (1.0 - P_e)


def multirater_table(codings: dict[str, dict[str, str]]) -> list[dict]:
    """Turn {rater_id: {cell_key: label}} into the per-item count dicts Fleiss
    wants, over the cell_keys all raters share."""
    raters = list(codings)
    common = set.intersection(*[set(codings[r]) for r in raters]) if raters else set()
    table = []
    for key in sorted(common):
        c: Counter = Counter(codings[r][key] for r in raters)
        table.append(dict(c))
    return table


def bootstrap_ci(flags: Sequence[int], n_boot: int = 10000, z: float = 1.96,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of a 0/1 sequence (e.g. the
    specificity indicator per failure). Uses a fixed seed for reproducibility."""
    import numpy as np
    arr = np.asarray(flags, dtype=float)
    if arr.size == 0:
        return (0.0, 1.0)
    rng = np.random.RandomState(seed)
    means = arr[rng.randint(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def rule_of_three(n: int) -> float:
    """Upper 95% bound on the true rate when 0 of n events were observed: ~3/n.
    Lets us say 'no failures in 96 trials' implies failure rate < 3.1%, instead
    of pretending the rate is exactly 0."""
    return 3.0 / n if n else 1.0


def cluster_bootstrap_ci(clusters: dict[str, list[int]], n_boot: int = 10000,
                         seed: int = 0) -> tuple[float, float]:
    """Bootstrap CI that resamples whole CLUSTERS (e.g. models), not individual
    cells. The 73 failures are not independent: they cluster by model and prompt,
    so resampling clusters gives an honest interval where naive per-cell bootstrap
    would be too narrow. `clusters` maps a cluster id to its 0/1 indicators."""
    import numpy as np
    keys = list(clusters)
    if not keys:
        return (0.0, 1.0)
    rng = np.random.RandomState(seed)
    stats_ = []
    for _ in range(n_boot):
        picked = [clusters[keys[i]] for i in rng.randint(0, len(keys), size=len(keys))]
        flat = [x for c in picked for x in c]
        if flat:
            stats_.append(sum(flat) / len(flat))
    if not stats_:
        return (0.0, 1.0)
    lo, hi = np.percentile(stats_, [2.5, 97.5])
    return (float(lo), float(hi))


def bootstrap_kappa_ci(items: Sequence[dict], n_boot: int = 5000,
                       seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for Fleiss' kappa, resampling items with
    replacement. `items` is the per-item category-count list fleiss_kappa takes."""
    import numpy as np
    items = list(items)
    if not items:
        return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    ks = []
    for _ in range(n_boot):
        sample = [items[i] for i in rng.randint(0, len(items), size=len(items))]
        k = fleiss_kappa(sample)
        if k == k:  # not nan
            ks.append(k)
    if not ks:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(ks, [2.5, 97.5])
    return (float(lo), float(hi))


__all__ = ["wilson_ci", "mcnemar_exact", "cohen_kappa", "fleiss_kappa",
           "multirater_table", "bootstrap_ci", "rule_of_three",
           "cluster_bootstrap_ci", "bootstrap_kappa_ci"]
