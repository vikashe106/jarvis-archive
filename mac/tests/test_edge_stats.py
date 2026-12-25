"""Tests for edge_stats.py — cluster (block) bootstrap significance."""

import numpy as np

import edge_stats as es


def test_empty():
    r = es.cluster_bootstrap([], [])
    assert r["n"] == 0 and r["n_clusters"] == 0


def test_tuple_cluster_ids_work():
    # studies pass (year, month) tuples — must be handled as hashable keys
    r = es.cluster_bootstrap([0.1, 0.2, 0.3],
                             [(2024, 1), (2024, 1), (2025, 5)], seed=0)
    assert r["n"] == 3 and r["n_clusters"] == 2


def test_counts_distinct_clusters():
    r = es.cluster_bootstrap([0.1, 0.2, 0.3, 0.4],
                             ["2020-01", "2020-01", "2021-05", "2022-09"])
    assert r["n"] == 4 and r["n_clusters"] == 3


def test_strong_positive_signal_low_p_many_clusters():
    rng = np.random.default_rng(0)
    vals = list(0.05 + rng.normal(0, 0.01, 60))      # clearly positive
    clusters = [f"m{i}" for i in range(60)]          # 60 independent clusters
    r = es.cluster_bootstrap(vals, clusters, seed=1)
    assert r["p_gt0"] < 0.05 and r["ci_low"] > 0
    assert es.is_robust(r, after_cost=0.04)


def test_zero_mean_noise_not_significant():
    rng = np.random.default_rng(2)
    vals = list(rng.normal(0, 0.05, 80))
    clusters = [f"m{i}" for i in range(80)]
    r = es.cluster_bootstrap(vals, clusters, seed=3)
    assert r["p_gt0"] > 0.10                          # not significantly > 0
    assert not es.is_robust(r, after_cost=r["mean"])


def test_few_clusters_never_robust_even_if_positive():
    # big positive returns but only 3 clusters (e.g. 3 market bottoms) -> NOT robust
    vals = [0.3, 0.4, 0.35, 0.5, 0.45, 0.38]
    clusters = ["2020-03", "2020-03", "2022-06", "2022-06", "2022-10", "2022-10"]
    r = es.cluster_bootstrap(vals, clusters, seed=4)
    assert r["n_clusters"] == 3
    assert not es.is_robust(r, after_cost=0.3)        # too few independent bets
