"""jarvis/statistics/volatility.py against synthetic data with known answers."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from jarvis.statistics import volatility as v


def simulate_garch(n: int, omega: float, alpha: float, beta: float, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    s2 = omega / (1 - alpha - beta)
    out = np.empty(n)
    for t in range(n):
        out[t] = math.sqrt(s2) * rng.standard_normal()
        s2 = omega + alpha * out[t] ** 2 + beta * s2
    return out


def ohlc_paths(days: int, sigma_day: float, *, overnight_sd: float = 0.0, steps: int = 390,
               seed: int = 3) -> pd.DataFrame:
    """Brownian intraday paths with a known daily variance and optional overnight gaps."""
    rng = np.random.default_rng(seed)
    rows, close = [], 100.0
    for _ in range(days):
        open_ = close * math.exp(overnight_sd * rng.standard_normal())
        path = open_ * np.exp(np.cumsum(rng.standard_normal(steps)) * sigma_day / math.sqrt(steps))
        path = np.concatenate([[open_], path])
        rows.append({"open": open_, "high": path.max(), "low": path.min(), "close": path[-1]})
        close = path[-1]
    return pd.DataFrame(rows)


def test_ljung_box_separates_white_noise_from_ar1() -> None:
    rng = np.random.default_rng(1)
    noise = rng.standard_normal(2000)
    ar = np.zeros(2000)
    for t in range(1, 2000):
        ar[t] = 0.5 * ar[t - 1] + noise[t]
    assert v.ljung_box(noise, 10)[1] > 0.01
    assert v.ljung_box(ar, 10)[1] < 1e-10
    assert v.ljung_box(noise[:10], 10) is None


def test_arch_lm_detects_volatility_clustering_only_when_present() -> None:
    iid = np.random.default_rng(2).standard_normal(3000) * 0.01
    garch = simulate_garch(3000, 2e-6, 0.10, 0.85)
    assert v.arch_lm(iid, 5)[1] > 0.01
    assert v.arch_lm(garch, 5)[1] < 1e-6


def test_garch_fit_recovers_known_parameters() -> None:
    r = simulate_garch(6000, 2e-6, 0.08, 0.90, seed=11)
    g = v.fit_garch11(r)
    assert g is not None
    assert g.alpha == pytest.approx(0.08, abs=0.03)
    assert g.beta == pytest.approx(0.90, abs=0.04)
    assert g.persistence < 1 and g.half_life_days > 5


def test_garch_forecasts_mean_revert_and_horizon_sums_them() -> None:
    g = v.Garch11(mu=0, omega=1e-5, alpha=0.1, beta=0.8, sigma2_next=4e-4, loglik=0, n=500)
    path = v.garch_path(g, 200)
    assert path[0] == 4e-4 and all(a > b for a, b in itertools.pairwise(path))
    assert path[-1] == pytest.approx(g.long_run_variance, rel=1e-6)     # 1e-4
    assert v.horizon_variance(g, 5) == pytest.approx(sum(path[:5]))
    # Starting above the long run, the k-day variance is BELOW k x today's variance:
    # the square-root-of-time rule would overstate it.
    assert v.horizon_variance(g, 5) < 5 * g.sigma2_next


def test_garch_refuses_short_or_degenerate_series() -> None:
    assert v.fit_garch11(np.random.default_rng(0).standard_normal(100)) is None
    assert v.fit_garch11(np.zeros(400)) is None


def test_ewma_tracks_a_constant_variance() -> None:
    r = np.random.default_rng(4).standard_normal(5000) * 0.02
    assert v.ewma_variance(r) == pytest.approx(0.0004, rel=0.35)
    assert v.ewma_variance(r[:10]) is None


def test_range_estimators_recover_the_daily_variance() -> None:
    sigma = 0.02
    frame = ohlc_paths(1500, sigma)
    for est in (v.parkinson, v.garman_klass, v.rogers_satchell):
        # Discrete sampling understates the true range slightly (Tsay 3.15.2).
        assert est(frame) == pytest.approx(sigma ** 2, rel=0.12), est.__name__


def test_yang_zhang_includes_the_overnight_gap_and_parkinson_does_not() -> None:
    frame = ohlc_paths(1500, 0.015, overnight_sd=0.015, seed=9)
    total = 0.015 ** 2 * 2
    assert v.yang_zhang(frame) == pytest.approx(total, rel=0.12)
    assert v.parkinson(frame) == pytest.approx(total / 2, rel=0.12)   # misses half


def test_roll_spread_recovers_the_bid_ask_spread() -> None:
    rng = np.random.default_rng(5)
    fundamental = 100 * np.exp(np.cumsum(rng.standard_normal(20000) * 0.0005))
    spread = 0.004
    observed = fundamental * (1 + spread / 2 * rng.choice([-1, 1], size=20000))
    assert v.roll_spread(observed) == pytest.approx(spread, rel=0.15)
    trending = 100 * np.exp(np.cumsum(0.001 + np.zeros(200)) + np.linspace(0, 0.5, 200) ** 2)
    assert v.roll_spread(trending) is None          # positive autocovariance: undefined


def test_var_range_reports_every_method_on_normal_returns() -> None:
    r = np.random.default_rng(6).standard_normal(3000) * 0.01
    out = v.var_range(r, horizon=5, p=0.01)
    expected = 2.326 * math.sqrt(5) * 0.01
    assert set(out) == {"riskmetrics", "garch_normal", "garch_t5", "empirical"}
    assert out["empirical"] == pytest.approx(expected, rel=0.15)
    assert out["riskmetrics"] == pytest.approx(expected, rel=0.4)
    assert v.var_range(r[:40], horizon=5)["empirical"] is None
