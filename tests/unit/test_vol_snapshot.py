"""jarvis/research/vol_snapshot.py: a split must not look like a -90% day."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jarvis.research.vol_snapshot import estimates


def frame_with_split(days: int = 600, split_at: int = 400, sigma: float = 0.02) -> pd.DataFrame:
    rng = np.random.default_rng(8)
    adj = 100 * np.exp(np.cumsum(rng.standard_normal(days) * sigma))
    raw = adj.copy()
    raw[:split_at] *= 10                      # raw prices before a 10:1 split
    start = dt.date(2023, 1, 2)
    return pd.DataFrame({
        "date": [start + dt.timedelta(days=i) for i in range(days)],
        "open": adj, "high": adj * 1.01, "low": adj * 0.99,
        "close": raw, "adj_close": adj,
    })


def test_estimates_use_adjusted_close_across_a_split() -> None:
    e = estimates(frame_with_split())
    true_annual = 0.02 * np.sqrt(252)
    assert e["vol_ewma"] == pytest.approx(true_annual, rel=0.35)
    if e["vol_garch_long_run"] is not None:
        assert e["vol_garch_long_run"] == pytest.approx(true_annual, rel=0.3)
    assert e["var5d_1pct_empirical"] < 0.5    # a raw split would put this near 2.3
    assert e["bar_date"] == "2024-08-23"
