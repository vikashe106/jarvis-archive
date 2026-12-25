"""Swing features.

The central test is `test_incremental_matches_batch_exactly`. Everything else
here checks a property; that one checks that the two implementations of the same
thing agree, and it is the only defence against research and live trading
silently running on different numbers.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jarvis.research.swing_features import (
    FeatureConfig,
    RollingFeatures,
    compute_features,
    feature_columns,
)


def bars(n: int = 500, seed: int = 0, start: float = 50.0) -> pd.DataFrame:
    """A realistic OHLCV history: drifting random walk with intraday range."""
    rng = np.random.default_rng(seed)
    close = start * np.exp(np.cumsum(rng.normal(0.0004, 0.018, n)))
    span = np.abs(rng.normal(0, 0.012, n)) + 0.003
    return pd.DataFrame(
        {
            "date": [dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(n)],
            "open": close,
            "high": close * (1 + span),
            "low": close * (1 - span),
            "close": close,
            "adj_close": close,
            "volume": rng.integers(500_000, 5_000_000, n).astype("float64"),
        }
    )


# -- the equivalence that matters -------------------------------------------


def test_incremental_matches_batch_exactly() -> None:
    """The scheduler recomputes features every 15 minutes; an incremental path
    that drifts from the batch path means research and live run on different
    numbers while appearing to run on the same features."""
    frame = bars(600)
    batch = compute_features(frame)

    rolling = RollingFeatures()
    rows = [
        rolling.update(r.high, r.low, r.close, r.adj_close, r.volume)
        for r in frame.itertuples()
    ]
    incremental = pd.DataFrame(rows)

    for column in feature_columns():
        a = batch[column].to_numpy(dtype="float64")
        b = incremental[column].to_numpy(dtype="float64")
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"{column}: NaN mask differs"
        mask = ~np.isnan(a)
        np.testing.assert_allclose(
            a[mask], b[mask], rtol=1e-9, atol=1e-9, err_msg=column
        )


def test_incremental_matches_batch_on_a_second_series() -> None:
    """A single seed can agree by luck on a branch that never fired."""
    frame = bars(450, seed=7, start=8.0)
    batch = compute_features(frame)
    rolling = RollingFeatures()
    rows = [
        rolling.update(r.high, r.low, r.close, r.adj_close, r.volume)
        for r in frame.itertuples()
    ]
    incremental = pd.DataFrame(rows)
    for column in feature_columns():
        a = batch[column].to_numpy(dtype="float64")
        b = incremental[column].to_numpy(dtype="float64")
        assert np.array_equal(np.isnan(a), np.isnan(b)), column
        mask = ~np.isnan(a)
        np.testing.assert_allclose(a[mask], b[mask], rtol=1e-9, atol=1e-9, err_msg=column)


# -- warm-up is NaN, never zero ---------------------------------------------


def test_features_are_nan_before_their_window_is_full() -> None:
    """A zero distance-to-200-day reads as 'exactly at the average', which is a
    strong and specific signal. Emitting it during warm-up would put every
    recent listing at the centre of the cross-section."""
    features = compute_features(bars(400))
    assert features["ma_300"].iloc[:299].isna().all()
    assert not np.isnan(features["ma_300"].iloc[299])
    assert features["dist_ma_300_atr"].iloc[:299].isna().all()


def test_a_short_history_produces_no_slow_features_and_does_not_raise() -> None:
    features = compute_features(bars(40))
    assert features["ma_300"].isna().all()
    assert features["ma_20"].notna().any()


def test_an_empty_frame_returns_the_full_column_set() -> None:
    empty = compute_features(pd.DataFrame())
    assert list(empty.columns) == ["date", *feature_columns()]
    assert empty.empty


# -- ATR normalisation -------------------------------------------------------


def test_distance_is_measured_in_atr_not_percent() -> None:
    """3% above the 50-day means something different for a utility and a
    biotech. A percent-distance ranking rediscovers which names are volatile."""
    calm = compute_features(bars(400, seed=1))
    wild = bars(400, seed=1)
    # Same path, four times the intraday range: ATR quadruples, so the same
    # relative position must read as a proportionally smaller ATR distance.
    span = (wild["high"] - wild["close"]) / wild["close"]
    wild["high"] = wild["close"] * (1 + 4 * span)
    wild["low"] = wild["close"] * (1 - 4 * span)
    wide = compute_features(wild)

    a = calm["dist_ma_50_atr"].iloc[-1]
    b = wide["dist_ma_50_atr"].iloc[-1]
    assert abs(b) < abs(a)


def test_a_zero_atr_yields_nan_distance_not_infinity() -> None:
    flat = bars(400)
    # Order matters: set the price first, then derive high and low from it.
    flat["close"] = 50.0
    flat["adj_close"] = 50.0
    flat["high"] = flat["close"]
    flat["low"] = flat["close"]
    features = compute_features(flat)
    assert features["atr"].iloc[-1] == pytest.approx(0.0)
    assert np.isnan(features["dist_ma_50_atr"].iloc[-1])
    assert not np.isinf(features["dist_ma_50_atr"]).any()


def test_atr_includes_the_overnight_gap() -> None:
    """Stops are regular-hours only at this broker, so the gap is the part of
    the risk that cannot be managed and must instead be sized for."""
    frame = bars(100)
    gapped = frame.copy()
    # Move one whole day up 20% without changing its intraday range.
    idx = 60
    for col in ("open", "high", "low", "close", "adj_close"):
        gapped.loc[idx:, col] = gapped.loc[idx:, col] * 1.2

    assert (
        compute_features(gapped)["atr"].iloc[idx]
        > compute_features(frame)["atr"].iloc[idx]
    )


# -- no look-ahead -----------------------------------------------------------


def test_features_never_depend_on_later_bars() -> None:
    """Every normalisation is trailing. A z-score computed against the full
    sample, future included, produces beautiful backtests because the model is
    told at every point how the period turned out."""
    frame = bars(500)
    full = compute_features(frame)
    truncated = compute_features(frame.iloc[:400])

    for column in feature_columns():
        a = full[column].iloc[:400].to_numpy(dtype="float64")
        b = truncated[column].to_numpy(dtype="float64")
        assert np.array_equal(np.isnan(a), np.isnan(b)), column
        mask = ~np.isnan(a)
        np.testing.assert_allclose(a[mask], b[mask], rtol=1e-9, err_msg=column)


# -- individual features behave -----------------------------------------------


def test_the_moving_average_is_the_mean_of_the_window() -> None:
    frame = bars(400)
    features = compute_features(frame)
    expected = frame["adj_close"].iloc[-50:].mean()
    assert features["ma_50"].iloc[-1] == pytest.approx(expected)


def test_a_rising_series_has_positive_slope_and_full_persistence() -> None:
    n = 400
    frame = bars(n)
    frame["adj_close"] = frame["close"] = np.linspace(10.0, 60.0, n)
    frame["high"] = frame["close"] * 1.01
    frame["low"] = frame["close"] * 0.99
    features = compute_features(frame)
    assert features["slope_ma_50"].iloc[-1] > 0
    assert features["above_ma_50_frac"].iloc[-1] == pytest.approx(1.0)
    assert features["ma_stack"].iloc[-1] == pytest.approx(1.0)


def test_a_falling_series_breaks_the_stack() -> None:
    n = 400
    frame = bars(n)
    frame["adj_close"] = frame["close"] = np.linspace(60.0, 10.0, n)
    frame["high"] = frame["close"] * 1.01
    frame["low"] = frame["close"] * 0.99
    features = compute_features(frame)
    assert features["slope_ma_50"].iloc[-1] < 0
    assert features["above_ma_50_frac"].iloc[-1] == pytest.approx(0.0)
    assert features["ma_stack"].iloc[-1] == pytest.approx(0.0)


def test_returns_match_a_direct_computation() -> None:
    frame = bars(400)
    features = compute_features(frame)
    close = frame["adj_close"]
    assert features["ret_20d"].iloc[-1] == pytest.approx(
        close.iloc[-1] / close.iloc[-21] - 1.0
    )


def test_volume_ratio_flags_a_surge_against_the_trailing_median() -> None:
    frame = bars(400)
    frame.loc[frame.index[-1], "volume"] = frame["volume"].median() * 10
    features = compute_features(frame)
    assert features["volume_ratio"].iloc[-1] > 5


def test_dollar_volume_uses_raw_price_not_adjusted() -> None:
    """It is a claim about dollars that changed hands that day, which is a fact
    about the day rather than about later corporate actions."""
    frame = bars(400)
    frame["adj_close"] = frame["close"] * 7  # as a later split would leave it
    features = compute_features(frame)
    expected = frame["close"].iloc[-1] * frame["volume"].iloc[-1]
    assert features["dollar_volume"].iloc[-1] == pytest.approx(expected)


# -- config ------------------------------------------------------------------


def test_warmup_accounts_for_the_slope_lookback() -> None:
    """A 300-day mean exists at bar 300; its 20-day slope needs 20 more."""
    cfg = FeatureConfig()
    assert cfg.warmup == max(cfg.ma_windows) + cfg.slope_window


def test_a_custom_window_set_is_respected() -> None:
    cfg = FeatureConfig(ma_windows=(10, 20), stack_windows=(10, 20))
    features = compute_features(bars(200), cfg)
    assert "ma_10" in features.columns
    assert "ma_300" not in features.columns
    assert list(features.columns) == ["date", *feature_columns(cfg)]
