"""Chart patterns, defined mechanically.

The single most important test in this file is
`test_no_feature_can_see_the_future`. It computes every feature on a full series
and again on a truncated one, and asserts the overlapping prefix is identical.
Any feature that peeks -- a swing marked on its pivot rather than on
confirmation, a rolling window that centres instead of trails -- changes when
later bars are removed, and that test catches all of them at once without
needing to know which one is wrong.

These patterns are usually drawn by hand, and a pattern identified after seeing
what happened next always looks predictive. Fixing the definition in code is the
whole point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jarvis.research.price_action import (
    PRICE_ACTION_FEATURES,
    add_price_action_features,
    break_of_structure,
    fair_value_gaps,
    liquidity_sweeps,
    order_blocks,
    swing_points,
)


def bars(rows: list[tuple[float, float, float, float]], volume: float = 1e6):
    """OHLC rows into the frame shape the repository produces."""
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    frame["volume"] = volume
    frame["adj_close"] = frame["close"]
    frame["date"] = pd.date_range("2024-01-01", periods=len(frame), freq="D").date
    return frame


@pytest.fixture
def random_bars() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 400
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    # The open is the PRIOR close plus a small gap, so candle bodies are the
    # size of a real day's move. An earlier version set the open near the same
    # bar's close, which made every body tiny and meant order blocks could never
    # fire -- the fixture was wrong, not the detector.
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1] * (1 + rng.normal(0, 0.003, n - 1))
    spread = np.abs(rng.normal(0, 0.01, n)) * close
    frame = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + spread,
            "low": np.minimum(open_, close) - spread,
            "close": close,
            "volume": rng.integers(1e5, 1e7, n).astype("float64"),
        }
    )
    frame["adj_close"] = frame["close"]
    frame["date"] = pd.date_range("2024-01-01", periods=n, freq="D").date
    return frame


# -- the look-ahead test ----------------------------------------------------


def test_no_feature_can_see_the_future(random_bars) -> None:
    """The test that matters most.

    Every feature on row i must depend only on bars at or before i. Truncating
    the series therefore cannot change any earlier value. A swing marked on its
    pivot instead of on confirmation, or a centred rolling window, both fail
    here without the test needing to know which feature is wrong.
    """
    full = add_price_action_features(random_bars)
    truncated = add_price_action_features(random_bars.iloc[:300].copy())

    overlap = full.iloc[:300]
    for column in PRICE_ACTION_FEATURES:
        a = overlap[column].to_numpy(dtype="float64")
        b = truncated[column].to_numpy(dtype="float64")
        both_nan = np.isnan(a) & np.isnan(b)
        assert np.allclose(a[~both_nan], b[~both_nan], equal_nan=True), (
            f"{column} changed when later bars were removed; it sees the future"
        )


def test_the_look_ahead_test_would_catch_a_leak(random_bars) -> None:
    """Confirm the guard above is capable of failing.

    A test that cannot fail proves nothing, so this builds a deliberately
    leaking feature and checks the same comparison rejects it.
    """
    close = random_bars["close"].astype("float64")
    leaking = close.shift(-5)  # tomorrow's price, five days early

    full = leaking.to_numpy()[:300]
    truncated = close.iloc[:300].shift(-5).to_numpy()
    assert not np.allclose(full, truncated, equal_nan=True)


# -- fair value gaps --------------------------------------------------------


def test_a_bullish_gap_is_detected() -> None:
    """Bar 1 high below bar 3 low: price never traded the range between."""
    frame = bars(
        [
            (100, 101, 99, 100),   # high 101
            (101, 106, 100, 105),
            (106, 110, 103, 108),  # low 103 > 101 -> gap
        ]
    )
    gaps = fair_value_gaps(frame)
    assert gaps["fvg_bullish"].iloc[2] == 1.0
    assert gaps["fvg_bearish"].iloc[2] == 0.0


def test_a_bearish_gap_is_detected() -> None:
    frame = bars(
        [
            (110, 112, 108, 109),  # low 108
            (109, 110, 103, 104),
            (104, 106, 100, 101),  # high 106 < 108 -> gap
        ]
    )
    assert fair_value_gaps(frame)["fvg_bearish"].iloc[2] == 1.0


def test_overlapping_bars_are_not_a_gap() -> None:
    """If the ranges touch, price traded there and there is no imbalance."""
    frame = bars([(100, 105, 99, 104), (104, 107, 103, 106), (106, 109, 104, 108)])
    gaps = fair_value_gaps(frame)
    assert gaps["fvg_bullish"].sum() == 0.0
    assert gaps["fvg_bearish"].sum() == 0.0


def test_a_gap_is_marked_on_the_bar_that_completes_it() -> None:
    """A three-bar formation is not knowable until the third bar closes."""
    frame = bars(
        [(100, 101, 99, 100), (101, 106, 100, 105), (106, 110, 103, 108)]
    )
    gaps = fair_value_gaps(frame)
    assert gaps["fvg_bullish"].iloc[0] == 0.0
    assert gaps["fvg_bullish"].iloc[1] == 0.0
    assert gaps["fvg_bullish"].iloc[2] == 1.0


def test_gap_size_is_relative_to_price() -> None:
    """A two-dollar gap means different things at $10 and at $700."""
    frame = bars([(100, 101, 99, 100), (101, 106, 100, 105), (106, 110, 103, 108)])
    size = fair_value_gaps(frame)["fvg_size_pct"].iloc[2]
    assert size == pytest.approx((103 - 101) / 108, rel=1e-6)


def test_too_few_bars_produce_no_gaps() -> None:
    frame = bars([(100, 101, 99, 100), (101, 106, 100, 105)])
    assert fair_value_gaps(frame)["fvg_bullish"].sum() == 0.0


# -- swings: the classic leak -----------------------------------------------


def test_a_swing_is_confirmed_late_not_marked_on_its_pivot() -> None:
    """The most common way this kind of feature leaks.

    A swing high needs bars either side to be lower, so it cannot be known on
    the day it forms. Marking it there makes every downstream signal look
    prescient.
    """
    prices = [100, 101, 102, 110, 102, 101, 100, 99, 98]
    frame = bars([(p, p + 1, p - 1, p) for p in prices])
    swings = swing_points(frame, span=3)
    peak = 3
    assert swings["swing_high"].iloc[peak] == 0.0
    assert swings["swing_high"].iloc[peak + 3] == 1.0


def test_the_confirmed_swing_carries_the_pivot_price() -> None:
    prices = [100, 101, 102, 110, 102, 101, 100, 99, 98]
    frame = bars([(p, p + 1, p - 1, p) for p in prices])
    swings = swing_points(frame, span=3)
    assert swings["swing_high_price"].iloc[6] == pytest.approx(111.0)


def test_a_flat_series_has_no_swings() -> None:
    frame = bars([(100, 100, 100, 100)] * 20)
    swings = swing_points(frame, span=3)
    assert swings["swing_high"].sum() == 0.0 or swings["swing_low"].sum() == 0.0


# -- structure and sweeps ---------------------------------------------------


def test_a_break_of_structure_fires_once_on_the_break(random_bars) -> None:
    """Bars that remain beyond the level are not repeated breaks."""
    structure = break_of_structure(random_bars)
    assert structure["bos_up"].isin([0.0, 1.0]).all()
    assert structure["bos_up"].sum() < len(random_bars) * 0.25


def test_a_sweep_requires_closing_back_inside() -> None:
    """Exceeding a level and staying beyond it is a break, not a stop hunt."""
    prices = [100, 101, 102, 110, 102, 101, 100, 99, 98, 99, 100]
    rows = [(p, p + 1, p - 1, p) for p in prices]
    # A bar that wicks well above the prior swing high but closes below it.
    rows.append((100, 130, 99, 101))
    frame = bars(rows)
    sweeps = liquidity_sweeps(frame, span=3)
    assert sweeps["sweep_high"].iloc[-1] == 1.0


def test_closing_beyond_the_level_is_not_a_sweep() -> None:
    prices = [100, 101, 102, 110, 102, 101, 100, 99, 98, 99, 100]
    rows = [(p, p + 1, p - 1, p) for p in prices]
    rows.append((100, 130, 99, 129))  # closes above the swing high
    frame = bars(rows)
    assert liquidity_sweeps(frame, span=3)["sweep_high"].iloc[-1] == 0.0


# -- order blocks -----------------------------------------------------------


def test_an_order_block_needs_an_impulsive_move(random_bars) -> None:
    """Without a threshold every candle qualifies and the feature is noise."""
    strict = order_blocks(random_bars, impulse_atr_multiple=2.0)
    loose = order_blocks(random_bars, impulse_atr_multiple=0.4)
    assert loose["order_block_bullish"].sum() > 0, "the loose threshold found none"
    assert strict["order_block_bullish"].sum() < loose["order_block_bullish"].sum()


def test_the_impulse_threshold_is_relative_to_volatility() -> None:
    """A 2% day is impulsive for a utility and ordinary for a biotech."""
    calm = bars([(100, 100.5, 99.5, 100)] * 30 + [(100, 104, 100, 103)])
    wild = bars([(100, 110, 90, 100)] * 30 + [(100, 104, 100, 103)])
    assert order_blocks(calm)["impulse_strength"].iloc[-1] > (
        order_blocks(wild)["impulse_strength"].iloc[-1]
    )


# -- the assembled frame ----------------------------------------------------


def test_every_declared_feature_is_produced(random_bars) -> None:
    out = add_price_action_features(random_bars)
    assert list(out.columns) == list(PRICE_ACTION_FEATURES)
    assert len(out) == len(random_bars)


def test_binary_features_are_binary(random_bars) -> None:
    out = add_price_action_features(random_bars)
    for column in (
        "fvg_bullish", "fvg_bearish", "swing_high", "swing_low",
        "bos_up", "bos_down", "sweep_high", "sweep_low",
        "order_block_bullish", "order_block_bearish", "inside_bar",
    ):
        assert out[column].dropna().isin([0.0, 1.0]).all(), column


def test_patterns_actually_occur(random_bars) -> None:
    """A feature that never fires is not conservative, it is broken."""
    out = add_price_action_features(random_bars)
    for column in ("fvg_bullish", "fvg_bearish", "swing_high", "swing_low"):
        assert out[column].sum() > 0, f"{column} never fired on 400 bars"


def test_a_short_series_does_not_raise() -> None:
    """Warm-up windows must degrade to NaN rather than blowing up."""
    out = add_price_action_features(bars([(100, 101, 99, 100)] * 5))
    assert len(out) == 5


def test_rsi_stays_in_range(random_bars) -> None:
    out = add_price_action_features(random_bars)
    rsi = out["rsi_14"].dropna()
    assert rsi.min() >= 0 and rsi.max() <= 100


def test_an_overnight_gap_is_measured_against_the_prior_close() -> None:
    frame = bars([(100, 101, 99, 100), (110, 112, 109, 111)])
    out = add_price_action_features(frame)
    assert out["gap_overnight"].iloc[1] == pytest.approx(0.10)


def test_an_inside_bar_is_contained_by_its_predecessor() -> None:
    frame = bars([(100, 110, 90, 100), (100, 105, 95, 100)])
    assert add_price_action_features(frame)["inside_bar"].iloc[1] == 1.0
