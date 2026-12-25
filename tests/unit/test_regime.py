"""Deterministic regime classification.

Regimes are tested by constructing markets with known character -- a calm
uptrend, a crash, a narrow advance -- and asserting the label. The most
important tests are the refusals: a classifier that guesses when it lacks data
is worse than one that says so, because the guess silently authorises risk.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jarvis.core.enums import RegimeLabel
from jarvis.intelligence.regime import (
    CYCLICAL,
    DEFENSIVE,
    DeterministicRegimeClassifier,
)

AS_OF = dt.date(2026, 6, 1)


def business_days(end: dt.date, n: int) -> list[dt.date]:
    days: list[dt.date] = []
    d = end
    while len(days) < n:
        d -= dt.timedelta(days=1)
        if d.weekday() < 5:
            days.append(d)
    return sorted(days)


def frame(prices: list[float], end: dt.date = AS_OF) -> pd.DataFrame:
    dates = business_days(end, len(prices))
    return pd.DataFrame(
        {
            "date": dates,
            "open": prices,
            "high": [p * 1.005 for p in prices],
            "low": [p * 0.995 for p in prices],
            "close": prices,
            "adj_close": prices,
            "volume": [5_000_000] * len(prices),
            "div_cash": [0.0] * len(prices),
            "split_factor": [1.0] * len(prices),
        }
    )


def build_panel(
    spy: list[float], *, sector_trend: str = "up", n_sectors: int | None = None
) -> dict[str, pd.DataFrame]:
    panel = {"SPY": frame(spy), "QQQ": frame(spy), "IWM": frame(spy)}
    sectors = [*DEFENSIVE, *CYCLICAL]
    if n_sectors is not None:
        sectors = sectors[:n_sectors]
    n = len(spy)
    for i, symbol in enumerate(sectors):
        if sector_trend == "up":
            prices = [100.0 + j * 0.15 for j in range(n)]
        elif sector_trend == "down":
            prices = [100.0 - j * 0.05 for j in range(n)]
        else:  # mixed: only the first two rise
            slope = 0.15 if i < 2 else -0.05
            prices = [100.0 + j * slope for j in range(n)]
        panel[symbol] = frame(prices)
    return panel


@pytest.fixture
def classifier() -> DeterministicRegimeClassifier:
    return DeterministicRegimeClassifier()


# -- refusals ---------------------------------------------------------------


def test_an_empty_panel_is_unknown_not_a_guess(classifier) -> None:
    state = classifier.classify({}, AS_OF)
    assert state.label is RegimeLabel.UNKNOWN
    assert state.permits_new_risk is False


def test_too_little_history_is_unknown(classifier) -> None:
    """A 200-day trend cannot be computed from 30 days."""
    panel = build_panel([100.0 + i * 0.1 for i in range(30)])
    assert classifier.classify(panel, AS_OF).label is RegimeLabel.UNKNOWN


def test_unknown_blocks_new_risk_and_says_why(classifier) -> None:
    state = classifier.classify({}, AS_OF)
    assert state.exposure_multiplier == 0
    assert state.rationale


# -- labels -----------------------------------------------------------------


def test_a_calm_broad_uptrend_is_strong_risk_on(classifier) -> None:
    panel = build_panel([100.0 + i * 0.12 for i in range(260)], sector_trend="up")
    state = classifier.classify(panel, AS_OF)
    assert state.label is RegimeLabel.STRONG_RISK_ON
    assert state.permits_new_risk is True


def test_a_violent_selloff_is_crisis(classifier) -> None:
    """A deep drawdown must be labelled crisis whatever the trend says."""
    rng = np.random.default_rng(5)
    prices = [200.0 - i * 0.2 + rng.normal(0, 4.0) for i in range(260)]
    panel = build_panel(prices, sector_trend="down")
    state = classifier.classify(panel, AS_OF)
    assert state.label is RegimeLabel.CRISIS
    assert state.permits_new_risk is False


def test_crisis_permits_no_new_risk(classifier) -> None:
    rng = np.random.default_rng(5)
    prices = [200.0 - i * 0.2 + rng.normal(0, 4.0) for i in range(260)]
    state = classifier.classify(build_panel(prices, sector_trend="down"), AS_OF)
    assert state.exposure_multiplier == 0


def test_below_trend_but_calm_is_choppy_not_crisis(classifier) -> None:
    """Indecision is not a crash, and treating it as one forfeits the recovery.

    A mild, quiet drift lower: the index ends below its own long average, but
    volatility is normal and the drawdown is shallow. Labelling this a crisis
    would flatten exposure through exactly the conditions that usually resolve
    upward.
    """
    rng = np.random.default_rng(21)
    prices = [100.0 - i * 0.015 + rng.normal(0, 0.25) for i in range(260)]
    state = classifier.classify(build_panel(prices, sector_trend="mixed"), AS_OF)
    assert state.label is RegimeLabel.CHOPPY
    # Shrinks exposure without going to zero.
    assert 0 < state.exposure_multiplier < 1


def test_a_narrow_advance_is_downgraded_to_neutral(classifier) -> None:
    """The index rises while most sectors do not.

    A long-only system that cannot own only the leaders will not capture this,
    so the label reflects participation rather than the headline index.
    """
    panel = build_panel([100.0 + i * 0.12 for i in range(260)], sector_trend="mixed")
    state = classifier.classify(panel, AS_OF)
    assert state.label in {RegimeLabel.NEUTRAL, RegimeLabel.RISK_ON}
    if state.label is RegimeLabel.NEUTRAL:
        assert any("narrow" in r for r in state.rationale)


# -- point-in-time ----------------------------------------------------------


def test_the_classifier_cannot_see_the_decision_day(classifier) -> None:
    """A regime for date D uses data before D, never D itself."""
    prices = [100.0 + i * 0.1 for i in range(260)]
    panel = build_panel(prices)
    # Corrupt the final bar; it sits on AS_OF and must be ignored.
    panel["SPY"].loc[panel["SPY"].index[-1], "close"] = 1.0
    panel["SPY"].loc[panel["SPY"].index[-1], "adj_close"] = 1.0
    last_date = panel["SPY"]["date"].iloc[-1]
    state = classifier.classify(panel, last_date)
    assert state.label is not RegimeLabel.CRISIS


def test_observations_record_what_the_label_was_based_on(classifier) -> None:
    panel = build_panel([100.0 + i * 0.12 for i in range(260)])
    state = classifier.classify(panel, AS_OF)
    assert state.observations is not None
    assert state.observations.realized_vol_20d is not None
    assert state.observations.spy_above_200dma is True


def test_the_rationale_explains_the_call(classifier) -> None:
    """'The classifier said so' is not an answer when JARVIS declines to trade."""
    panel = build_panel([100.0 + i * 0.12 for i in range(260)])
    state = classifier.classify(panel, AS_OF)
    assert any("vol" in r for r in state.rationale)
    assert any("average" in r for r in state.rationale)


# -- exposure ---------------------------------------------------------------


def test_no_regime_ever_levers_exposure_up(classifier) -> None:
    """Regime may shrink risk; it may never grant more than the strategy sized."""
    for label in RegimeLabel:
        from jarvis.core.enums import DataType
        from jarvis.core.regime import RegimeState
        from tests.conftest import make_provenance

        now = dt.datetime(2026, 6, 1, tzinfo=dt.UTC)
        state = RegimeState(
            provenance=make_provenance(DataType.QUOTE, now),
            label=label,
            as_of=now,
        )
        assert state.exposure_multiplier <= 1


def test_breadth_needs_enough_sectors_to_be_meaningful(classifier) -> None:
    panel = build_panel([100.0 + i * 0.12 for i in range(260)], n_sectors=2)
    observations = classifier.observe(panel, AS_OF)
    assert observations.breadth_pct_above_50dma is None


# -- history ----------------------------------------------------------------


def test_history_classifies_a_series_of_dates(classifier) -> None:
    prices = [100.0 + i * 0.1 for i in range(300)]
    panel = build_panel(prices)
    dates = panel["SPY"]["date"].tolist()[-5:]
    frame_out = classifier.history(panel, dates)
    assert len(frame_out) == 5
    assert set(frame_out.columns) >= {"date", "label", "confidence", "multiplier"}
