"""Controls on the factor attribution.

Every rejection this project has recorded now rests on `attribute()`. A strategy
is dismissed because its return is explained by exposures, so if the regression
mis-estimates those exposures the dismissal is worthless -- and the failure mode
is not hypothetical. The slow-trend study first produced a market beta of -0.07
and an R-squared of 0.010 for a long-only equity book, which is impossible; the
cause was a one-day misalignment between returns and factor dates, and it was
caught by the implausibility of the number rather than by any test.

That is a bad way to catch it. These build portfolios whose factor structure is
known by construction and check the regression recovers it, including the
misalignment case, so the bug that got through once cannot get through again.

The controls run in both directions. Recovering a planted alpha matters as much
as recovering a planted beta: a regression that always returns zero alpha would
"reject" everything and look conservative doing it.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jarvis.research.factor_model import FactorSet, attribute

DAYS = 900


@pytest.fixture(scope="module")
def factors() -> pd.DataFrame:
    """Synthetic daily factors with realistic scale and no cross-correlation."""
    rng = np.random.default_rng(11)
    start = dt.date(2020, 1, 1)
    dates = [start + dt.timedelta(days=i) for i in range(DAYS)]
    return pd.DataFrame(
        {
            "date": dates,
            "Mkt-RF": rng.normal(0.0004, 0.011, DAYS),
            "SMB": rng.normal(0.0, 0.005, DAYS),
            "HML": rng.normal(0.0, 0.005, DAYS),
            "RMW": rng.normal(0.0, 0.004, DAYS),
            "CMA": rng.normal(0.0, 0.004, DAYS),
            "Mom": rng.normal(0.0, 0.007, DAYS),
            "RF": np.full(DAYS, 0.00002),
        }
    ).set_index("date")


def build(
    factors: pd.DataFrame,
    *,
    alpha: float = 0.0,
    loadings: dict[str, float] | None = None,
    noise: float = 0.002,
    seed: int = 0,
) -> tuple[list[dt.date], np.ndarray]:
    """A return series with a known alpha and known factor loadings."""
    rng = np.random.default_rng(seed)
    loadings = loadings or {}
    returns = np.full(len(factors), alpha) + factors["RF"].to_numpy()
    for name, beta in loadings.items():
        returns = returns + beta * factors[name].to_numpy()
    returns = returns + rng.normal(0, noise, len(factors))
    return list(factors.index), returns


# -- planted betas are recovered --------------------------------------------


def test_a_planted_market_beta_is_recovered(factors: pd.DataFrame) -> None:
    dates, returns = build(factors, loadings={"Mkt-RF": 1.20})
    result = attribute(returns, dates, FactorSet(factors))
    assert result.betas["Mkt-RF"] == pytest.approx(1.20, abs=0.05)


def test_several_planted_loadings_are_recovered_together(
    factors: pd.DataFrame,
) -> None:
    """The real studies report five or six loadings at once, and a regression
    that recovers one at a time but confuses them jointly would still produce
    confident, wrong verdicts."""
    planted = {"Mkt-RF": 1.10, "SMB": 0.60, "Mom": 0.55, "RMW": -0.70}
    dates, returns = build(factors, loadings=planted)
    result = attribute(returns, dates, FactorSet(factors))
    for name, beta in planted.items():
        assert result.betas[name] == pytest.approx(beta, abs=0.08), name


def test_an_unloaded_factor_reads_near_zero(factors: pd.DataFrame) -> None:
    dates, returns = build(factors, loadings={"Mkt-RF": 1.0})
    result = attribute(returns, dates, FactorSet(factors))
    assert abs(result.betas["HML"]) < 0.15


# -- planted alpha is recovered, in both directions -------------------------


def test_a_planted_positive_alpha_is_found(factors: pd.DataFrame) -> None:
    """A regression that always returns zero alpha would reject everything and
    look conservative doing it."""
    daily = 0.0004  # about 10% a year
    dates, returns = build(factors, alpha=daily, loadings={"Mkt-RF": 1.0})
    result = attribute(returns, dates, FactorSet(factors))
    assert result.alpha == pytest.approx(daily, abs=0.00015)
    assert result.alpha_p < 0.05
    assert result.alpha_is_significant


def test_a_planted_negative_alpha_is_found(factors: pd.DataFrame) -> None:
    daily = -0.0004
    dates, returns = build(factors, alpha=daily, loadings={"Mkt-RF": 1.0})
    result = attribute(returns, dates, FactorSet(factors))
    assert result.alpha == pytest.approx(daily, abs=0.00015)
    assert result.alpha_p < 0.05


def test_pure_factor_exposure_shows_no_alpha(factors: pd.DataFrame) -> None:
    """The case every rejection in this project turns on."""
    dates, returns = build(factors, alpha=0.0, loadings={"Mkt-RF": 1.1, "Mom": 0.5})
    result = attribute(returns, dates, FactorSet(factors))
    assert not result.alpha_is_significant
    low, high = result.alpha_ci
    assert low < 0 < high, "a zero-alpha portfolio must have a CI spanning zero"
    assert "NO ALPHA" in result.verdict()


def test_the_risk_free_rate_is_not_left_in_the_alpha(factors: pd.DataFrame) -> None:
    """Regressing a raw return on excess factors puts the cash rate into the
    intercept, which over a decade is not a small error."""
    dates, returns = build(factors, alpha=0.0, loadings={"Mkt-RF": 1.0})
    result = attribute(returns, dates, FactorSet(factors), returns_are_excess=False)
    assert abs(result.alpha) < 0.00005


# -- the misalignment that actually got through -----------------------------


def test_a_one_day_misalignment_destroys_the_beta_and_is_visible(
    factors: pd.DataFrame,
) -> None:
    """The bug that shipped once, reproduced deliberately.

    A long-only equity book has a market beta near 1. If the returns are shifted
    one day against the factor dates, the beta collapses toward zero and the
    R-squared with it -- which is what "market beta -0.07, R-squared 0.010"
    meant. This test pins the signature so the diagnostic is written down rather
    than depending on someone noticing the number is impossible.
    """
    dates, returns = build(factors, loadings={"Mkt-RF": 1.10}, noise=0.001)

    aligned = attribute(returns, dates, FactorSet(factors))
    assert aligned.betas["Mkt-RF"] == pytest.approx(1.10, abs=0.05)
    assert aligned.r_squared > 0.8

    # Same returns, labelled with the following day's dates.
    misaligned = attribute(returns[:-1], dates[1:], FactorSet(factors))
    assert abs(misaligned.betas["Mkt-RF"]) < 0.2
    assert misaligned.r_squared < 0.2


def test_a_misaligned_series_can_invent_alpha(factors: pd.DataFrame) -> None:
    """Why the misalignment matters rather than merely being untidy: with the
    market exposure regressed away to nothing, the market's own drift has
    nowhere to go but the intercept."""
    dates, returns = build(
        factors, alpha=0.0, loadings={"Mkt-RF": 1.10}, noise=0.0005
    )
    misaligned = attribute(returns[:-1], dates[1:], FactorSet(factors))
    # The true alpha is zero, but the unexplained market drift now sits in it.
    assert misaligned.alpha > 0.0002


# -- degenerate and partial inputs ------------------------------------------


def test_too_few_observations_is_refused_rather_than_estimated(
    factors: pd.DataFrame,
) -> None:
    dates, returns = build(factors)
    result = attribute(returns[:20], dates[:20], FactorSet(factors))
    assert result.n_observations < 30
    assert "UNASSESSABLE" in result.verdict()


def test_dates_missing_from_the_factor_file_are_dropped_in_step(
    factors: pd.DataFrame,
) -> None:
    """Dropping a return without dropping its factor row would misalign every
    subsequent observation, and the regression would still produce a number."""
    dates, returns = build(factors, loadings={"Mkt-RF": 1.10}, noise=0.001)
    extra_dates = [*dates, dt.date(2035, 1, 1), dt.date(2035, 1, 2)]
    extra_returns = np.concatenate([returns, [0.5, -0.5]])

    result = attribute(extra_returns, extra_dates, FactorSet(factors))
    assert result.n_observations == len(dates)
    assert result.betas["Mkt-RF"] == pytest.approx(1.10, abs=0.05)


def test_a_length_mismatch_raises(factors: pd.DataFrame) -> None:
    dates, returns = build(factors)
    with pytest.raises(ValueError, match="returns for"):
        attribute(returns[:-5], dates, FactorSet(factors))
