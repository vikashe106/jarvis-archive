"""The two literature features.

What matters is that they are trailing, that they degrade to NaN rather than to
a plausible-looking default, and that idiosyncratic volatility actually removes
the market rather than merely measuring total volatility.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jarvis.research.anomaly_features import (
    IDIO_VOL_WINDOW,
    WEEK_52_SESSIONS,
    idiosyncratic_volatility,
    pct_of_52_week_high,
)


def series(values: np.ndarray, start: dt.date = dt.date(2023, 1, 2)) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [start + dt.timedelta(days=i) for i in range(len(values))],
            "adj_close": values,
        }
    )


# -- 52-week high ------------------------------------------------------------


def test_a_name_at_a_new_high_reads_one() -> None:
    frame = series(np.linspace(10.0, 60.0, 400))
    assert pct_of_52_week_high(frame).iloc[-1] == pytest.approx(1.0)


def test_a_name_well_below_its_high_reads_the_ratio() -> None:
    values = np.concatenate([np.full(300, 100.0), np.full(100, 60.0)])
    frame = series(values)
    assert pct_of_52_week_high(frame).iloc[-1] == pytest.approx(0.6)


def test_the_window_is_trailing_not_centred() -> None:
    """A stock is only 'near its high' relative to highs that have already
    happened. A centred window would encode the future."""
    values = np.concatenate([np.full(300, 50.0), np.full(100, 200.0)])
    frame = series(values)
    result = pct_of_52_week_high(frame)
    # At index 299 the spike has not happened yet, so it is still at its high.
    assert result.iloc[299] == pytest.approx(1.0)


def test_it_is_nan_before_the_window_fills_never_one(tmp_path=None) -> None:
    """A default of 1.0 would put every newly listed name at the top of the
    ranking on its first day."""
    frame = series(np.linspace(10.0, 20.0, 400))
    result = pct_of_52_week_high(frame)
    assert result.iloc[: WEEK_52_SESSIONS - 1].isna().all()
    assert not np.isnan(result.iloc[WEEK_52_SESSIONS - 1])


def test_a_short_history_yields_all_nan() -> None:
    assert pct_of_52_week_high(series(np.full(50, 10.0))).isna().all()


def test_the_ratio_never_exceeds_one() -> None:
    rng = np.random.default_rng(0)
    values = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, 500)))
    result = pct_of_52_week_high(series(values)).dropna()
    assert (result <= 1.0 + 1e-12).all()
    assert (result > 0).all()


def test_an_old_high_stops_counting_once_it_leaves_the_window() -> None:
    """The anchor is the past year's high, not the all-time high."""
    values = np.concatenate([np.full(10, 500.0), np.full(600, 100.0)])
    frame = series(values)
    result = pct_of_52_week_high(frame)
    # Index 251 is the first date whose window is full; it spans 0..251 and so
    # still contains the spike at 0..9.
    assert result.iloc[251] == pytest.approx(0.2)
    # By index 300 the window spans 49..300 and the spike has aged out, so the
    # name is at its own trailing-year high again.
    assert result.iloc[300] == pytest.approx(1.0)
    assert result.iloc[-1] == pytest.approx(1.0)


# -- idiosyncratic volatility ------------------------------------------------


def market_and_asset(
    n: int = 400, beta: float = 1.0, idio: float = 0.0, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """An asset that is exactly beta times the market plus known idio noise."""
    rng = np.random.default_rng(seed)
    market_returns = rng.normal(0, 0.01, n)
    asset_returns = beta * market_returns + rng.normal(0, idio, n)
    dates = [dt.date(2023, 1, 2) + dt.timedelta(days=i) for i in range(n)]
    market = pd.DataFrame(
        {"date": dates, "adj_close": 100 * np.exp(np.cumsum(market_returns))}
    )
    asset = pd.DataFrame(
        {"date": dates, "adj_close": 100 * np.exp(np.cumsum(asset_returns))}
    )
    return asset, market


def test_a_pure_market_clone_has_almost_no_idiosyncratic_volatility() -> None:
    """The whole point: what the market explains is removed by construction."""
    asset, market = market_and_asset(beta=1.0, idio=0.0)
    result = idiosyncratic_volatility(asset, market).dropna()
    assert result.iloc[-1] < 0.0005


def test_a_high_beta_clone_still_has_almost_no_idiosyncratic_volatility() -> None:
    """Total volatility would rank this name as highly volatile. Idiosyncratic
    volatility must not, or it is measuring beta under another name."""
    asset, market = market_and_asset(beta=3.0, idio=0.0)
    result = idiosyncratic_volatility(asset, market).dropna()
    assert result.iloc[-1] < 0.0015


def test_planted_idiosyncratic_noise_is_recovered() -> None:
    asset, market = market_and_asset(beta=1.0, idio=0.02, seed=3)
    result = idiosyncratic_volatility(asset, market).dropna()
    assert result.iloc[-1] == pytest.approx(0.02, rel=0.35)


def test_more_idiosyncratic_noise_ranks_higher() -> None:
    """Cross-sectional ordering is what a screen consumes."""
    estimates = []
    for idio in (0.005, 0.02, 0.05):
        asset, market = market_and_asset(idio=idio, seed=7)
        estimates.append(idiosyncratic_volatility(asset, market).dropna().iloc[-1])
    assert estimates == sorted(estimates)


def test_it_is_nan_before_the_window_fills() -> None:
    asset, market = market_and_asset(idio=0.02)
    result = idiosyncratic_volatility(asset, market)
    assert result.iloc[:IDIO_VOL_WINDOW].isna().all()


def test_it_is_never_negative() -> None:
    """Floating point can push a near-zero residual variance below zero."""
    asset, market = market_and_asset(beta=1.0, idio=0.0)
    result = idiosyncratic_volatility(asset, market).dropna()
    assert (result >= 0).all()


def test_dates_the_market_lacks_are_dropped_not_filled() -> None:
    """Inventing a zero return for a day the name was halted would understate
    its volatility exactly when it was most unusual."""
    asset, market = market_and_asset(n=400, idio=0.02)
    trimmed = market.iloc[:300]
    result = idiosyncratic_volatility(asset, trimmed)
    assert result.iloc[350:].isna().all()
    assert result.iloc[:300].notna().any()


def test_the_result_aligns_with_the_input_frame() -> None:
    asset, market = market_and_asset(n=400, idio=0.02)
    result = idiosyncratic_volatility(asset, market)
    assert len(result) == len(asset)


def test_a_flat_market_does_not_produce_infinities() -> None:
    """A zero-variance market makes beta undefined rather than infinite."""
    n = 300
    dates = [dt.date(2023, 1, 2) + dt.timedelta(days=i) for i in range(n)]
    market = pd.DataFrame({"date": dates, "adj_close": np.full(n, 100.0)})
    rng = np.random.default_rng(1)
    asset = pd.DataFrame(
        {
            "date": dates,
            "adj_close": 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n))),
        }
    )
    result = idiosyncratic_volatility(asset, market)
    assert not np.isinf(result.dropna()).any()
