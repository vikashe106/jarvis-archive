"""Factor attribution.

The tests that matter are the ones that refuse to call exposure alpha. A
regression that reports alpha on a portfolio which is simply levered market
beta would launder every factor tilt in the project into a discovery.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jarvis.research.factor_model import (
    FactorSet,
    attribute,
    newey_west_ols,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(19)


@pytest.fixture
def factors(rng) -> tuple[FactorSet, list[dt.date]]:
    """Three years of synthetic daily factors with a known structure."""
    n = 750
    dates = [dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(n)]
    frame = pd.DataFrame(
        {
            "date": dates,
            "Mkt-RF": rng.normal(0.0004, 0.011, n),
            "SMB": rng.normal(0.0, 0.005, n),
            "HML": rng.normal(0.0, 0.005, n),
            "RMW": rng.normal(0.0, 0.004, n),
            "CMA": rng.normal(0.0, 0.004, n),
            "Mom": rng.normal(0.0, 0.006, n),
            "RF": np.full(n, 0.00008),
        }
    )
    return FactorSet(frame.set_index("date")), dates


# -- the regression itself ---------------------------------------------------


def test_ols_recovers_known_coefficients(rng) -> None:
    n = 500
    X = np.column_stack([np.ones(n), rng.normal(0, 1, n), rng.normal(0, 1, n)])
    truth = np.array([0.5, 2.0, -1.5])
    y = X @ truth + rng.normal(0, 0.1, n)
    coefficients, errors, r_squared, _ = newey_west_ols(y, X)
    assert coefficients == pytest.approx(truth, abs=0.05)
    assert r_squared > 0.95
    assert all(e > 0 for e in errors)


def test_hac_errors_exceed_naive_ones_under_autocorrelation(rng) -> None:
    """The reason Newey-West is the default.

    With autocorrelated residuals the OLS standard error is too small, which
    inflates every t-statistic on alpha. Using it is how a factor loading gets
    published as a discovery.
    """
    n = 600
    X = np.column_stack([np.ones(n), rng.normal(0, 1, n)])
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.85 * noise[i - 1] + rng.normal(0, 0.1)
    y = X @ np.array([0.0, 1.0]) + noise

    _, hac_errors, _, _ = newey_west_ols(y, X, lags=12)
    _, iid_errors, _, _ = newey_west_ols(y, X, lags=0)
    assert hac_errors[0] > iid_errors[0]


def test_too_few_observations_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot fit"):
        newey_west_ols(np.zeros(2), np.ones((2, 3)))


# -- alpha versus exposure ---------------------------------------------------


def test_pure_market_beta_shows_no_alpha(factors, rng) -> None:
    """The central refusal.

    A portfolio that is exactly the market must report no alpha, however large
    its return. Otherwise every index fund in the project becomes a discovery.
    """
    factor_set, dates = factors
    market = factor_set.frame["Mkt-RF"].to_numpy()
    risk_free = factor_set.frame["RF"].to_numpy()
    returns = risk_free + 1.0 * market + rng.normal(0, 0.0005, len(dates))

    result = attribute(returns, dates, factor_set)
    assert not result.alpha_is_significant
    assert result.betas["Mkt-RF"] == pytest.approx(1.0, abs=0.05)
    assert "NO ALPHA" in result.verdict()


def test_a_size_tilt_is_reported_as_a_size_tilt(factors, rng) -> None:
    """A short position in SMB is a factor loading, not skill."""
    factor_set, dates = factors
    market = factor_set.frame["Mkt-RF"].to_numpy()
    smb = factor_set.frame["SMB"].to_numpy()
    risk_free = factor_set.frame["RF"].to_numpy()
    returns = risk_free + market - 0.6 * smb + rng.normal(0, 0.0005, len(dates))

    result = attribute(returns, dates, factor_set)
    assert result.betas["SMB"] == pytest.approx(-0.6, abs=0.1)
    assert "SMB" in result.significant_betas
    assert not result.alpha_is_significant


def test_genuine_alpha_is_detected(factors, rng) -> None:
    """The positive case; without it the refusals prove only pessimism."""
    factor_set, dates = factors
    market = factor_set.frame["Mkt-RF"].to_numpy()
    risk_free = factor_set.frame["RF"].to_numpy()
    # 20 bps a day of return unrelated to any factor.
    returns = risk_free + market + 0.002 + rng.normal(0, 0.0005, len(dates))

    result = attribute(returns, dates, factor_set)
    assert result.alpha == pytest.approx(0.002, abs=0.0005)
    assert result.alpha_is_significant
    assert "POSITIVE ALPHA" in result.verdict()


def test_negative_alpha_is_named_as_such(factors, rng) -> None:
    factor_set, dates = factors
    market = factor_set.frame["Mkt-RF"].to_numpy()
    risk_free = factor_set.frame["RF"].to_numpy()
    returns = risk_free + market - 0.002 + rng.normal(0, 0.0005, len(dates))

    result = attribute(returns, dates, factor_set)
    assert result.alpha_is_significant
    assert "NEGATIVE ALPHA" in result.verdict()


def test_noise_shows_neither_alpha_nor_loading(factors, rng) -> None:
    factor_set, dates = factors
    returns = rng.normal(0.0, 0.01, len(dates))
    result = attribute(returns, dates, factor_set)
    assert not result.alpha_is_significant
    assert "indistinguishable from noise" in result.verdict()


# -- the risk-free trap ------------------------------------------------------


def test_the_risk_free_rate_is_removed_before_regressing(factors, rng) -> None:
    """Regressing a raw return on excess factors puts cash in the intercept.

    Over a decade that is not a rounding error: it is the whole cash rate
    reported as skill.
    """
    factor_set, dates = factors
    market = factor_set.frame["Mkt-RF"].to_numpy()
    risk_free = factor_set.frame["RF"].to_numpy()
    returns = risk_free + market + rng.normal(0, 0.0003, len(dates))

    handled = attribute(returns, dates, factor_set, returns_are_excess=False)
    mishandled = attribute(returns, dates, factor_set, returns_are_excess=True)
    assert abs(handled.alpha) < abs(mishandled.alpha)
    assert mishandled.alpha == pytest.approx(handled.alpha + 0.00008, abs=1e-5)


# -- alignment ---------------------------------------------------------------


def test_dates_without_factor_data_are_dropped_not_misaligned(factors, rng) -> None:
    """Silently dropping one row would shift every later observation.

    The regression would still run and still produce a number.
    """
    factor_set, dates = factors
    extended = [*dates, dt.date(2099, 1, 1), dt.date(2099, 1, 2)]
    returns = rng.normal(0, 0.01, len(extended))

    result = attribute(returns, extended, factor_set)
    assert result.n_observations == len(dates)
    assert any("no factor data" in n for n in result.notes)


def test_a_length_mismatch_is_refused(factors) -> None:
    factor_set, dates = factors
    with pytest.raises(ValueError, match="returns for"):
        attribute(np.zeros(10), dates, factor_set)


def test_too_few_matched_dates_is_unassessable(factors, rng) -> None:
    factor_set, dates = factors
    short = dates[:10]
    result = attribute(rng.normal(0, 0.01, 10), short, factor_set)
    assert "UNASSESSABLE" in result.verdict()
    assert result.n_observations == 10


# -- reporting ---------------------------------------------------------------


def test_the_report_shows_every_factor(factors, rng) -> None:
    factor_set, dates = factors
    text = attribute(
        rng.normal(0, 0.01, len(dates)), dates, factor_set
    ).render()
    for name in ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"):
        assert name in text
    assert "VERDICT" in text


def test_annualisation_uses_the_supplied_frequency(factors, rng) -> None:
    factor_set, dates = factors
    result = attribute(
        rng.normal(0.001, 0.005, len(dates)),
        dates,
        factor_set,
        periods_per_year=252.0,
    )
    assert result.annualised_alpha == pytest.approx(result.alpha * 252.0)


def test_only_strongly_loaded_factors_are_called_significant(factors, rng) -> None:
    factor_set, dates = factors
    market = factor_set.frame["Mkt-RF"].to_numpy()
    risk_free = factor_set.frame["RF"].to_numpy()
    returns = risk_free + market + rng.normal(0, 0.0005, len(dates))
    result = attribute(returns, dates, factor_set)
    assert "Mkt-RF" in result.significant_betas
    assert "Mom" not in result.significant_betas
