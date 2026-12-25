"""
Honest significance testing for clustered event studies.

Insider buys and earnings events CLUSTER in time (market bottoms, earnings
season), so the trades are NOT independent and a naive t-stat overstates
significance — often badly. This module provides a CLUSTER (block) BOOTSTRAP:
resample whole clusters (e.g. calendar months) with replacement, recompute the
mean each time, and read the p-value and CI off that distribution. It is the
honest answer to "is this mean really > 0, given the events aren't independent?"
"""

from __future__ import annotations

import numpy as np


def cluster_bootstrap(values, cluster_ids, n_boot: int = 2000, seed: int = 0) -> dict:
    """Block bootstrap over clusters. `values` and `cluster_ids` are parallel
    sequences (one per event). Resamples the SET OF CLUSTERS with replacement,
    pools their values, takes the mean. Returns mean, one-sided p(mean<=0),
    95% CI, and the number of distinct clusters (effective independent bets)."""
    # keep cluster ids as hashable Python objects (they may be tuples like
    # (year, month)) — do NOT coerce them into a numpy array.
    pairs = [(float(x), cid) for x, cid in zip(values, cluster_ids) if x == x]
    n = len(pairs)
    if n == 0:
        return {"mean": float("nan"), "p_gt0": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan"),
                "n": 0, "n_clusters": 0}
    by: dict = {}
    for x, cid in pairs:
        by.setdefault(cid, []).append(x)
    clusters = list(by.keys())
    by = {cid: np.asarray(vs, dtype=float) for cid, vs in by.items()}
    rng = np.random.default_rng(seed)
    k = len(clusters)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, k, k)                 # resample clusters w/ replacement
        pooled = np.concatenate([by[clusters[i]] for i in pick])
        means[b] = pooled.mean()
    obs = float(np.mean([p[0] for p in pairs]))
    # one-sided p that the true mean is <= 0 (i.e. signal is not positive)
    p_gt0 = float((means <= 0).mean())
    return {"mean": obs, "p_gt0": p_gt0,
            "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)),
            "n": n, "n_clusters": k}


def is_robust(boot: dict, after_cost: float, min_clusters: int = 8,
              alpha: float = 0.05) -> bool:
    """A result is 'robust' only if: positive after costs, the cluster-bootstrap
    p-value clears alpha, AND there are enough INDEPENDENT clusters to believe it.
    Tiny cluster counts (a few market-bottom episodes) never qualify."""
    return bool(after_cost > 0 and boot.get("n_clusters", 0) >= min_clusters
                and boot.get("p_gt0", 1.0) <= alpha and boot.get("ci_low", -1) > 0)
