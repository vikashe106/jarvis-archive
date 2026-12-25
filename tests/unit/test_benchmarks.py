"""The benchmark ladder, and the two placebos that answer different questions.

Three studies and two of my own passes were misled by quoting one rung of the
ladder. This module exists so that cannot happen quietly, and these tests pin
the properties that make it worth having.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from jarvis.research.benchmarks import (
    annualise,
    apply_costs,
    block_permutation_drawdown,
    block_permutation_placebo,
    evaluate,
    max_drawdown,
)

DAYS = pd.date_range("2020-01-01", periods=1008, freq="B")


def constant(value: float, n: int = 1008) -> pd.Series:
    return pd.Series([value] * n, index=DAYS[:n])


# -- drawdown ------------------------------------------------------------------


def test_a_rising_series_has_no_drawdown() -> None:
    assert max_drawdown(constant(0.001)) == 0.0


def test_drawdown_is_peak_to_trough_not_start_to_end() -> None:
    """A series that falls and fully recovers still had a drawdown."""
    returns = pd.Series([0.5, -0.5, 1.0])
    assert max_drawdown(returns) < -0.4


def test_an_empty_series_is_not_a_crash() -> None:
    assert max_drawdown(pd.Series(dtype="float64")) == 0.0


# -- annualisation -------------------------------------------------------------


def test_annualisation_is_geometric() -> None:
    """1bp a day for 252 days compounds to more than 252bps."""
    annual, _ = annualise(constant(0.0001, 252))
    assert annual > 0.0001 * 252
    assert abs(annual - ((1.0001**252) - 1.0)) < 1e-9


def test_volatility_is_annualised_by_root_time() -> None:
    rng = np.random.default_rng(1)
    daily = pd.Series(rng.normal(0, 0.01, 2520), index=pd.date_range("2015-01-01", periods=2520, freq="B"))
    _, vol = annualise(daily)
    assert 0.14 < vol < 0.18  # 1% daily -> ~15.9% annual


# -- costs ---------------------------------------------------------------------


def test_holding_still_costs_nothing() -> None:
    weights = pd.DataFrame({"SPY": 1.0, "CASH": 0.0}, index=DAYS[:100])
    returns = pd.DataFrame({"SPY": 0.001, "CASH": 0.0}, index=DAYS[:100])
    net, turnover, drag = apply_costs(weights, returns)
    assert turnover == 0.0
    assert drag == 0.0
    assert abs(net.iloc[-1] - 0.001) < 1e-12


def test_a_round_trip_costs_the_round_trip() -> None:
    """Out and back is one round trip, charged as two one-way legs."""
    w = pd.DataFrame(
        {"SPY": [1.0, 0.0, 1.0], "CASH": [0.0, 1.0, 0.0]}, index=DAYS[:3]
    )
    r = pd.DataFrame({"SPY": 0.0, "CASH": 0.0}, index=DAYS[:3])
    net, _, _ = apply_costs(w, r, round_trip_bps=21.6)
    assert abs(net.sum() + 21.6 / 10000.0) < 1e-12


def test_cash_is_not_charged_twice() -> None:
    """Moving SPY to cash is one sale, not a sale and a purchase."""
    w = pd.DataFrame({"SPY": [1.0, 0.0], "CASH": [0.0, 1.0]}, index=DAYS[:2])
    r = pd.DataFrame({"SPY": 0.0, "CASH": 0.0}, index=DAYS[:2])
    net, _, _ = apply_costs(w, r, round_trip_bps=21.6)
    assert abs(net.sum() + 10.8 / 10000.0) < 1e-12


def test_turnover_scales_the_cost_drag() -> None:
    """The point of the module: the same signal is profitable or ruinous
    depending only on how often it trades."""
    def drag_for(period: int) -> float:
        flags = [(i // period) % 2 for i in range(1008)]
        w = pd.DataFrame(
            {"SPY": [float(f) for f in flags], "CASH": [1.0 - f for f in flags]},
            index=DAYS,
        )
        r = pd.DataFrame({"SPY": 0.0, "CASH": 0.0}, index=DAYS)
        return apply_costs(w, r)[2]

    assert drag_for(5) > 8 * drag_for(60)


# -- the ladder ----------------------------------------------------------------


def test_every_benchmark_is_reported() -> None:
    strategy = constant(0.0005)
    ladder = {"SPY": constant(0.0004), "cash": constant(0.00001)}
    result = evaluate("test", strategy, ladder)
    assert {c.name for c in result.comparisons} == {"SPY", "cash"}


def test_beating_one_rung_does_not_mean_beating_another() -> None:
    """The failure this module exists to prevent."""
    strategy = constant(0.0002)
    result = evaluate(
        "test", strategy, {"SPY": constant(0.0004), "cash": constant(0.00001)}
    )
    assert result.comparison("cash").beats
    assert not result.comparison("SPY").beats


def test_a_benchmark_with_too_little_overlap_is_skipped_not_guessed() -> None:
    result = evaluate("test", constant(0.001), {"short": constant(0.001, 10)})
    assert result.comparison("short") is None


def test_render_names_every_rung() -> None:
    result = evaluate(
        "test", constant(0.0005), {"SPY": constant(0.0004), "cash": constant(0.0)}
    )
    text = result.render()
    assert "SPY" in text and "cash" in text and "maxDD" in text


# -- the two placebos answer different questions -------------------------------


def test_the_return_placebo_is_degenerate_for_a_constant_signal() -> None:
    """Worth pinning because the percentile is misleading here.

    With a constant weight the placebo mean equals the actual exactly -- the
    same returns in a different order have the same average -- so the percentile
    collapses to a tie and reads near zero rather than near a half. The
    meaningful statement is that the placebo finds no difference, which is what
    is asserted; reading the percentile alone would look like a strong
    rejection of a strategy that never made a decision.
    """
    rng = np.random.default_rng(7)
    returns = pd.Series(rng.normal(0.0004, 0.01, 1008), index=DAYS)
    placebo_mean, _ = block_permutation_placebo(constant(1.0), returns, n=200)
    actual = float(returns.mean()) * 252
    assert abs(placebo_mean - actual) < 1e-9


def test_the_return_placebo_detects_perfect_foresight() -> None:
    rng = np.random.default_rng(8)
    returns = pd.Series(rng.normal(0.0, 0.01, 1008), index=DAYS)
    perfect = (returns > 0).astype("float64")
    _, percentile = block_permutation_placebo(perfect, returns, n=200)
    assert percentile > 0.99


def test_the_drawdown_placebo_does_not_reward_never_deciding() -> None:
    """Always-invested has taken no timing decision, so it must not score well.

    On a series with a clustered decline -- which is what real markets have --
    block shuffling breaks the decline apart, so the shuffled paths draw down
    *less* than the true one and an always-invested weight lands low. That is
    the correct answer: there is no timing here to credit.
    """
    returns = pd.Series(0.0006, index=DAYS)
    returns.iloc[400:460] = -0.02  # one sustained decline, as markets have
    _, _, percentile = block_permutation_drawdown(
        constant(1.0), returns, constant(0.0), n=200
    )
    assert percentile < 0.5


def test_the_drawdown_placebo_needs_a_varying_weight_to_mean_anything() -> None:
    """A precondition worth stating, because it decides how to read the number.

    The placebo isolates *timing* only when the weight series varies; with a
    constant weight it degenerates into a comparison between the real return
    ordering and shuffled ones, which is a statement about return clustering
    rather than about skill. On independent returns with no clustering to
    break, shuffling can just as easily create a worse decline as remove one,
    and a constant weight scores high for a reason unrelated to timing.

    This matters for reading the study: real market data *is* clustered, so
    shuffling breaks up genuine crashes and makes the placebo drawdowns milder.
    A rule that still beats them is being held to a harder bar, not an easier
    one.
    """
    rng = np.random.default_rng(9)
    independent = pd.Series(rng.normal(0.0002, 0.012, 1008), index=DAYS)
    _, _, percentile = block_permutation_drawdown(
        constant(1.0), independent, constant(0.0), n=200
    )
    assert percentile > 0.5  # high, and not because anything was timed


def test_the_drawdown_placebo_rewards_real_avoidance() -> None:
    """A schedule that is out of the market exactly during the crash should
    beat schedules with the same exposure placed anywhere else."""
    returns = pd.Series(0.0005, index=DAYS)
    returns.iloc[400:450] = -0.03  # the crash
    weights = pd.Series(1.0, index=DAYS)
    weights.iloc[395:455] = 0.0
    _, _, percentile = block_permutation_drawdown(
        weights, returns, constant(0.0), n=200
    )
    assert percentile > 0.95
