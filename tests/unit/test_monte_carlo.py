"""Monte Carlo robustness simulations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jarvis.research.monte_carlo import (
    MonteCarloSuite,
    bootstrap_equity_paths,
    perturb_costs,
    reshuffle_trades,
    run_suite,
    simulate_missed_fills,
)


@pytest.fixture
def edge_pnls() -> list[float]:
    """200 trade RETURNS at a 55% win rate, +8% / -6%.

    Returns rather than dollars: a compounding strategy makes late trades many
    times larger than early ones, so replaying dollar P&Ls against a fixed base
    produces impossible drawdowns beyond -100%.
    """
    rng = np.random.default_rng(3)
    return np.where(rng.random(200) < 0.55, 0.08, -0.06).tolist()


@pytest.fixture
def returns() -> pd.Series:
    return pd.Series(np.random.default_rng(3).normal(0.0006, 0.011, 1200))


# -- reshuffling ------------------------------------------------------------


def test_reshuffling_preserves_total_return_but_varies_the_path(edge_pnls) -> None:
    """The same trades in a different order sum identically and draw down differently.

    That is the entire point: the backtest's drawdown was a draw from this
    distribution, not a property of the strategy.
    """
    result = reshuffle_trades(edge_pnls, 10_000.0, n_paths=300)
    assert np.ptp(result.total_returns) == pytest.approx(0.0, abs=1e-9)
    assert np.ptp(result.max_drawdowns) > 0.02


def test_the_simulated_worst_drawdown_is_worse_than_the_median(edge_pnls) -> None:
    result = reshuffle_trades(edge_pnls, 10_000.0, n_paths=500)
    assert result.percentile(result.max_drawdowns, 5) < result.percentile(
        result.max_drawdowns, 50
    )


def test_losing_streaks_are_reported(edge_pnls) -> None:
    result = reshuffle_trades(edge_pnls, 10_000.0, n_paths=200)
    assert result.longest_losing_streaks.max() > 1


def test_no_trades_yields_an_empty_result() -> None:
    assert reshuffle_trades([], 10_000.0).n_paths == 0


# -- bootstrap --------------------------------------------------------------


def test_bootstrap_generates_a_spread_of_outcomes(returns) -> None:
    result = bootstrap_equity_paths(returns, 10_000.0, n_paths=300)
    assert result.n_paths == 300
    assert np.ptp(result.total_returns) > 0.1


def test_bootstrap_needs_enough_history() -> None:
    short = pd.Series([0.001] * 10)
    assert bootstrap_equity_paths(short, 10_000.0, block_size=20).n_paths == 0


def test_simulations_are_reproducible(returns) -> None:
    """Two runs of the same robustness check must not disagree."""
    a = bootstrap_equity_paths(returns, 10_000.0, n_paths=100, seed=9)
    b = bootstrap_equity_paths(returns, 10_000.0, n_paths=100, seed=9)
    assert np.allclose(a.total_returns, b.total_returns)


# -- cost perturbation ------------------------------------------------------


def test_worse_fills_reduce_return(edge_pnls) -> None:
    """A strategy that only works at the assumed spread has not been shown to work."""
    base = reshuffle_trades(edge_pnls, 10_000.0, n_paths=200)
    worse = perturb_costs(
        edge_pnls, 10_000.0, extra_cost_bps=200.0, n_paths=200
    )
    assert worse.total_returns[0] < base.total_returns[0]


def test_a_marginal_edge_dies_under_realistic_costs() -> None:
    """The check that matters for a small account paying retail spreads."""
    thin = [0.01] * 60 + [-0.009] * 40  # barely profitable
    killed = perturb_costs(thin, 10_000.0, extra_cost_bps=900.0, n_paths=100)
    assert killed.total_returns[0] < 0
    assert killed.probability_of_loss == 1.0


# -- missed fills -----------------------------------------------------------


def test_missing_fills_changes_outcomes(edge_pnls) -> None:
    result = simulate_missed_fills(edge_pnls, 10_000.0, miss_rate=0.2, n_paths=300)
    assert np.ptp(result.total_returns) > 0


def test_missing_every_fill_leaves_capital_untouched(edge_pnls) -> None:
    result = simulate_missed_fills(edge_pnls, 10_000.0, miss_rate=1.0, n_paths=50)
    assert np.allclose(result.final_equity, 10_000.0)


# -- ruin -------------------------------------------------------------------


def test_risk_of_ruin_is_detected() -> None:
    """A strategy that can halve the account is unrunnable whatever its median."""
    catastrophic = [0.5] * 10 + [-0.6] * 8
    result = reshuffle_trades(catastrophic, 10_000.0, n_paths=300, ruin_threshold=0.5)
    assert result.risk_of_ruin is not None
    assert result.percentile(result.max_drawdowns, 5) < -0.3


def test_probability_of_loss_is_reported(edge_pnls) -> None:
    result = reshuffle_trades(edge_pnls, 10_000.0, n_paths=200)
    assert result.probability_of_loss == 0.0


# -- the suite --------------------------------------------------------------


def test_the_suite_runs_every_perturbation(edge_pnls, returns) -> None:
    suite = run_suite(edge_pnls, returns, 10_000.0, n_paths=200)
    assert len(suite.results) == 4
    assert all(r.n_paths > 0 for r in suite.results)


def test_the_verdict_uses_the_worst_simulation_not_the_average(
    edge_pnls, returns
) -> None:
    """An operator experiences one path and cannot choose which."""
    suite = run_suite(edge_pnls, returns, 10_000.0, n_paths=200)
    worst = min(
        r.percentile(r.max_drawdowns, 5) for r in suite.results if r.max_drawdowns.size
    )
    assert suite.worst_p5_drawdown == pytest.approx(worst)


def test_an_empty_suite_does_not_pass() -> None:
    """Absence of evidence is not robustness."""
    assert MonteCarloSuite(results=[]).survives() is False


def test_a_deep_drawdown_fails_the_suite() -> None:
    """The verdict rests on the daily-return bootstrap, so that is what must
    be ruinous here -- a violent series, not merely a few violent trades."""
    rng = np.random.default_rng(31)
    violent = pd.Series(rng.normal(-0.001, 0.05, 1500))
    suite = run_suite([0.2] * 30, violent, 10_000.0, n_paths=200)
    assert suite.survives(max_ruin=0.05, max_p5_drawdown=0.35) is False


def test_render_includes_a_verdict(edge_pnls, returns) -> None:
    text = run_suite(edge_pnls, returns, 10_000.0, n_paths=100).render()
    assert "VERDICT" in text
    assert "risk of ruin" in text


# -- the bound that was violated --------------------------------------------


def test_no_simulated_path_loses_more_than_everything(edge_pnls, returns) -> None:
    """A long-only position cannot lose more than it cost.

    The original implementation reshuffled absolute dollar P&Ls against a fixed
    starting balance. For a strategy that compounded $10k into $228k, late
    trades were twenty times the size of early ones, so replaying them from a
    $10k base drove simulated equity negative and reported drawdowns of -197%
    and risk of ruin near 100%. Both were artefacts, and both would have
    condemned a strategy on arithmetic rather than evidence.
    """
    suite = run_suite(edge_pnls, returns, 10_000.0, n_paths=300)
    for result in suite.results:
        if not result.n_paths:
            continue
        assert result.max_drawdowns.min() >= -1.0, result.label
        assert result.total_returns.min() >= -1.0, result.label
        assert result.final_equity.min() >= 0.0, result.label


def test_a_compounding_strategy_simulates_sanely() -> None:
    """The exact shape that broke: large positive returns compounding up."""
    big = [0.5] * 40 + [-0.2] * 30
    result = reshuffle_trades(big, 10_000.0, n_paths=200)
    assert result.max_drawdowns.min() >= -1.0
    assert result.final_equity.min() >= 0.0


# -- calibration and path fidelity ------------------------------------------


def test_calibration_reproduces_the_realised_return() -> None:
    """Without an anchor the simulation over- or under-compounds.

    Sequential compounding of trades that actually ran concurrently produced
    returns in the billions of percent; calibrating the weight to the observed
    result removes the free parameter.
    """
    from jarvis.research.monte_carlo import calibrate_position_weight

    rng = np.random.default_rng(5)
    rets = np.where(rng.random(300) < 0.6, 0.09, -0.07)
    target = 4.0  # 400%
    weight = calibrate_position_weight(rets, target)
    reproduced = float(np.prod(1.0 + weight * rets) - 1.0)
    assert reproduced == pytest.approx(target, rel=1e-3)


def test_calibration_caps_at_fully_invested() -> None:
    """An unreachable target must not produce a weight above 100%."""
    from jarvis.research.monte_carlo import calibrate_position_weight

    assert calibrate_position_weight([0.001] * 10, 100.0) <= 1.0


def test_the_verdict_uses_path_faithful_simulations(edge_pnls, returns) -> None:
    """Trade reshuffling understates drawdown for a concurrent portfolio.

    Calibration forces a small per-trade weight, so each reshuffled trade barely
    moves equity. The block bootstrap resamples real daily returns and inherits
    the true sizing, so it is what the drawdown verdict rests on.
    """
    suite = run_suite(
        edge_pnls, returns, 10_000.0, realised_total_return=2.0, n_paths=200
    )
    bootstrap = next(r for r in suite.results if "Block bootstrap" in r.label)
    assert suite.worst_p5_drawdown == pytest.approx(
        bootstrap.percentile(bootstrap.max_drawdowns, 5)
    )
