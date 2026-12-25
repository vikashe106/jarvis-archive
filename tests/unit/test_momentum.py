"""Cross-sectional momentum replication.

Two tests carry most of the weight. The skip month must actually exclude the
skipped period from the signal, and overlapping holding cohorts must be
averaged rather than summed -- an early version summed them, which levered a
long-only equity book to a market beta of 2.85 and looked like a spectacular
result.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from jarvis.research.momentum import (
    CANONICAL_SPECS,
    MomentumSpec,
    PricePanel,
    run_specification,
)


def make_panel(
    n_days: int = 800,
    n_symbols: int = 120,
    seed: int = 3,
    drift: np.ndarray | None = None,
) -> PricePanel:
    """A synthetic panel with optional per-symbol drift."""
    rng = np.random.default_rng(seed)
    dates = []
    day = dt.date(2018, 1, 1)
    while len(dates) < n_days:
        if day.weekday() < 5:
            dates.append(day)
        day += dt.timedelta(days=1)

    if drift is None:
        drift = np.zeros(n_symbols)
    shocks = rng.normal(0, 0.015, (n_days, n_symbols)) + drift
    adjusted = 100 * np.exp(np.cumsum(shocks, axis=0))
    return PricePanel(
        dates=dates,
        symbols=[f"S{i:03d}" for i in range(n_symbols)],
        adjusted=adjusted,
        raw_close=adjusted.copy(),
        dollar_volume=np.full((n_days, n_symbols), 5e7),
    )


# -- the skip month ---------------------------------------------------------


def test_the_skip_month_excludes_the_skipped_period() -> None:
    """Jegadeesh and Titman skip the most recent month because short-horizon
    reversal runs the other way and contaminates the ranking.

    Built so the last month reverses the earlier trend completely. A spec that
    skips it should rank on the trend; one that does not should rank on the
    reversal, so the two must select different names.
    """
    n_days, n_symbols = 500, 60
    rng = np.random.default_rng(7)
    shocks = rng.normal(0, 0.005, (n_days, n_symbols))
    # First half of the symbols trend up, then crash in the final month.
    shocks[:-21, :30] += 0.004
    shocks[-21:, :30] -= 0.030
    shocks[:-21, 30:] -= 0.004
    shocks[-21:, 30:] += 0.030

    adjusted = 100 * np.exp(np.cumsum(shocks, axis=0))
    dates = []
    day = dt.date(2020, 1, 1)
    while len(dates) < n_days:
        if day.weekday() < 5:
            dates.append(day)
        day += dt.timedelta(days=1)
    panel = PricePanel(
        dates=dates,
        symbols=[f"S{i:03d}" for i in range(n_symbols)],
        adjusted=adjusted,
        raw_close=adjusted.copy(),
        dollar_volume=np.full((n_days, n_symbols), 5e7),
    )

    with_skip = run_specification(
        panel, MomentumSpec(6, skip_months=1), min_names=20
    )
    without_skip = run_specification(
        panel, MomentumSpec(6, skip_months=0), min_names=20
    )
    assert with_skip.has_data and without_skip.has_data
    # The two rank on genuinely different information. They also start on
    # different dates -- skipping a month costs a month of history -- so the
    # comparison is made on the dates they share.
    shared = sorted(set(with_skip.dates) & set(without_skip.dates))
    assert len(shared) > 100
    a = dict(zip(with_skip.dates, with_skip.winners, strict=True))
    b = dict(zip(without_skip.dates, without_skip.winners, strict=True))
    left = np.array([a[d] for d in shared])
    right = np.array([b[d] for d in shared])
    assert not np.allclose(left, right)


def test_the_skip_shortens_the_usable_history() -> None:
    """A longer lookback plus skip needs more history before the first
    formation date."""
    panel = make_panel(n_days=400)
    short = run_specification(panel, MomentumSpec(3, skip_months=1), min_names=20)
    long = run_specification(panel, MomentumSpec(12, skip_months=1), min_names=20)
    assert short.rebalances > long.rebalances


# -- overlapping cohorts ----------------------------------------------------


def test_overlapping_holds_are_averaged_not_summed() -> None:
    """The bug that levered a long-only book threefold.

    With a three-month hold, three formation cohorts are live at once. Summing
    their returns triples the book; the standard construction holds a third in
    each and averages. A one-month hold has a single cohort, so the two specs
    must produce returns of the same order.
    """
    drift = np.linspace(-0.0006, 0.0006, 120)
    panel = make_panel(n_days=900, drift=drift)

    one = run_specification(panel, MomentumSpec(6, hold_months=1), min_names=20)
    three = run_specification(panel, MomentumSpec(6, hold_months=3), min_names=20)
    assert one.has_data and three.has_data

    one_vol = float(np.std(one.winners))
    three_vol = float(np.std(three.winners))
    # Summed cohorts would put this ratio near 3. Averaged, a longer hold is
    # if anything slightly less volatile.
    assert three_vol < one_vol * 1.6


def test_a_single_cohort_hold_is_unaffected() -> None:
    panel = make_panel(n_days=700)
    result = run_specification(panel, MomentumSpec(6, hold_months=1), min_names=20)
    assert result.has_data
    assert float(np.std(result.winners)) < 0.05


# -- construction -----------------------------------------------------------


def test_the_winner_leg_captures_a_planted_trend() -> None:
    """Positive control. Symbols with persistent drift must sort into winners."""
    drift = np.zeros(120)
    drift[:20] = 0.0015  # a strong, persistent uptrend
    panel = make_panel(n_days=900, drift=drift, seed=11)
    result = run_specification(panel, MomentumSpec(6), min_names=20)
    assert result.has_data
    assert float(np.mean(result.winners)) > float(np.mean(result.losers))


def test_noise_produces_no_winner_loser_spread() -> None:
    """Negative control. Without a planted trend the spread must be near zero."""
    panel = make_panel(n_days=900, seed=5)
    result = run_specification(panel, MomentumSpec(6), min_names=20)
    assert result.has_data
    annualised = float(np.mean(result.long_short)) * 252
    assert abs(annualised) < 0.25


def test_three_separate_streams_are_produced() -> None:
    panel = make_panel(n_days=700)
    result = run_specification(panel, MomentumSpec(6), min_names=20)
    assert result.winners.size == result.losers.size == result.long_short.size
    assert np.allclose(result.long_short, result.winners - result.losers)


def test_costs_reduce_the_winner_leg() -> None:
    """Charging nothing is how a high-turnover strategy survives a backtest."""
    panel = make_panel(n_days=700)
    free = run_specification(
        panel, MomentumSpec(6), min_names=20, cost_bps_one_way=0.0
    )
    costly = run_specification(
        panel, MomentumSpec(6), min_names=20, cost_bps_one_way=50.0
    )
    assert float(np.mean(costly.winners)) < float(np.mean(free.winners))


def test_the_loser_leg_is_uncharged() -> None:
    """We cannot trade it, so charging it costs would misstate the academic
    spread we report for replication purposes."""
    panel = make_panel(n_days=700)
    free = run_specification(
        panel, MomentumSpec(6), min_names=20, cost_bps_one_way=0.0
    )
    costly = run_specification(
        panel, MomentumSpec(6), min_names=20, cost_bps_one_way=50.0
    )
    assert np.allclose(free.losers, costly.losers)


# -- filters and edge cases -------------------------------------------------


def test_illiquid_names_are_excluded_at_formation() -> None:
    panel = make_panel(n_days=700)
    panel.dollar_volume[:, :60] = 1.0  # half the panel is untradeable
    result = run_specification(
        panel, MomentumSpec(6), min_names=5, min_dollar_volume=1e6
    )
    assert result.has_data
    assert result.mean_names_held <= 6  # a decile of the 60 that qualify


def test_low_priced_names_are_excluded() -> None:
    panel = make_panel(n_days=700)
    panel.raw_close[:, :60] = 0.50
    result = run_specification(panel, MomentumSpec(6), min_names=5, min_price=5.0)
    assert result.has_data
    assert result.mean_names_held <= 6


def test_too_few_eligible_names_produces_no_data() -> None:
    panel = make_panel(n_days=700, n_symbols=20)
    result = run_specification(panel, MomentumSpec(6), min_names=500)
    assert not result.has_data


def test_an_empty_panel_is_handled() -> None:
    empty = PricePanel([], [], np.empty((0, 0)), np.empty((0, 0)), np.empty((0, 0)))
    result = run_specification(empty, MomentumSpec(6))
    assert not result.has_data
    assert "empty panel" in result.notes


def test_insufficient_history_produces_no_formation_dates() -> None:
    panel = make_panel(n_days=100)
    result = run_specification(panel, MomentumSpec(12), min_names=10)
    assert not result.has_data


# -- the specification grid -------------------------------------------------


def test_the_canonical_grid_is_the_literature_grid() -> None:
    names = {s.name for s in CANONICAL_SPECS}
    assert "12-1m/hold1m" in names   # the classic 12-1
    assert "12m/hold1m" in names     # no-skip contrast
    assert len(CANONICAL_SPECS) == 7


def test_the_grid_is_small_on_purpose() -> None:
    """Every extra cell is another trial against the correction, and a wider
    search does not make a weak result stronger."""
    assert len(CANONICAL_SPECS) <= 10


def test_spec_names_are_unique() -> None:
    names = [s.name for s in CANONICAL_SPECS]
    assert len(names) == len(set(names))


def test_session_conversion_is_consistent() -> None:
    spec = MomentumSpec(12, skip_months=1, hold_months=3)
    assert spec.lookback_sessions == 252
    assert spec.skip_sessions == 21
    assert spec.hold_sessions == 63
