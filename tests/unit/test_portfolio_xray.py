"""Portfolio X-ray arithmetic, checked against answers known by construction."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from jarvis.portfolio.xray import (
    HoldingInput,
    XRayStaleError,
    expected_move,
    min_variance_weights,
    risk_contributions,
    risk_parity_weights,
    xray,
)

DIAG = np.diag([0.04, 0.09, 0.16])  # vols 20%, 30%, 40%, uncorrelated


def test_risk_contributions_sum_to_one_and_split_evenly_when_symmetric():
    rc = risk_contributions(np.full(3, 1 / 3), np.eye(3) * 0.04)
    assert rc.sum() == pytest.approx(1.0)
    assert rc == pytest.approx(np.full(3, 1 / 3))


def test_risk_contribution_of_a_volatile_name_exceeds_its_weight():
    rc = risk_contributions(np.full(3, 1 / 3), DIAG)
    # Uncorrelated: share is w_i^2 var_i / sum, so 4:9:16.
    assert rc == pytest.approx(np.array([4, 9, 16]) / 29)


def test_min_variance_on_uncorrelated_assets_is_inverse_variance():
    w = min_variance_weights(DIAG)
    inv = 1 / np.diag(DIAG)
    assert w == pytest.approx(inv / inv.sum(), abs=1e-4)


def test_equal_risk_on_uncorrelated_assets_is_inverse_volatility():
    w = risk_parity_weights(DIAG)
    inv = 1 / np.sqrt(np.diag(DIAG))
    assert w == pytest.approx(inv / inv.sum(), abs=1e-4)
    assert risk_contributions(w, DIAG) == pytest.approx(np.full(3, 1 / 3), abs=1e-4)


def test_expected_move_scales_with_root_time():
    assert expected_move(16.0, 252) == pytest.approx(0.16)
    assert expected_move(23.81, 1) == pytest.approx(0.2381 / math.sqrt(252))
    assert expected_move(20.0, 21) / expected_move(20.0, 1) == pytest.approx(math.sqrt(21))


def _market(n: int = 200, seed: int = 7) -> tuple[pd.DatetimeIndex, np.ndarray]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-02", periods=n + 1)
    return dates, rng.normal(0.0004, 0.01, n)


def _prices(returns: np.ndarray, dates: pd.DatetimeIndex, start: float = 100.0) -> pd.Series:
    return pd.Series(start * np.concatenate([[1.0], np.cumprod(1 + returns)]), index=dates)


def _book(short_history: int | None = None):
    dates, mkt = _market()
    rng = np.random.default_rng(11)
    closes = pd.DataFrame({
        "SPY": _prices(mkt, dates),
        "LEV": _prices(2 * mkt, dates, 50.0),  # beta exactly 2, correlation 1
        "IDIO": _prices(rng.normal(0, 0.02, len(mkt)), dates, 20.0),
    })
    if short_history:
        new = pd.Series(np.nan, index=dates)
        new.iloc[-short_history:] = np.linspace(10, 11, short_history)
        closes["NEW"] = new
    as_of = dates[-1].date()
    return closes, as_of


def test_beta_and_correlation_are_recovered_exactly():
    closes, as_of = _book()
    rep = xray([HoldingInput("LEV", 1), HoldingInput("IDIO", 1)], 100.0, closes, as_of=as_of)
    lev = next(h for h in rep.holdings if h.symbol == "LEV")
    assert lev.beta == pytest.approx(2.0)
    assert lev.correlation == pytest.approx(1.0)
    idio = next(h for h in rep.holdings if h.symbol == "IDIO")
    assert abs(idio.correlation) < 0.25


def test_weights_include_cash_and_risk_shares_sum_to_one():
    closes, as_of = _book()
    rep = xray([HoldingInput("LEV", 2), HoldingInput("IDIO", 5)], 250.0, closes, as_of=as_of)
    values = {h.symbol: h.value for h in rep.holdings}
    assert values["LEV"] == pytest.approx(2 * closes["LEV"].iloc[-1])
    assert rep.total_value == pytest.approx(250.0 + sum(values.values()))
    assert sum(h.weight for h in rep.holdings) + 250.0 / rep.total_value == pytest.approx(1.0)
    assert sum(h.risk_share for h in rep.holdings) == pytest.approx(1.0)
    # Cash at zero vol: account vol is the sleeve vol scaled by the invested share.
    b = rep.book
    assert b.account_volatility == pytest.approx(b.sleeve_volatility * b.analysed_weight)
    assert b.account_beta == pytest.approx(b.sleeve_beta * b.analysed_weight)


def test_short_history_is_excluded_not_filled():
    closes, as_of = _book(short_history=6)
    rep = xray([HoldingInput("LEV", 1), HoldingInput("IDIO", 1), HoldingInput("NEW", 3)],
               0.0, closes, as_of=as_of)
    new = next(h for h in rep.holdings if h.symbol == "NEW")
    assert not new.analysed and new.risk_share is None and new.beta is None
    assert new.value == pytest.approx(33.0)  # still valued, still in the total
    assert rep.book.excluded_weight == pytest.approx(new.weight)
    assert "NEW" not in rep.correlation
    # The covariance window is not collapsed to the newcomer's six days.
    assert rep.observations > 100


def test_stale_prices_refuse():
    closes, as_of = _book()
    with pytest.raises(XRayStaleError):
        xray([HoldingInput("LEV", 1)], 0.0, closes, as_of=as_of + dt.timedelta(days=14))


def test_no_expected_return_optimiser_is_offered():
    closes, as_of = _book()
    rep = xray([HoldingInput("LEV", 1), HoldingInput("IDIO", 1)], 0.0, closes, as_of=as_of)
    assert set(rep.optimisers) == {"current", "1/N", "min variance", "equal risk"}
    for weights in rep.optimisers.values():
        assert sum(weights.values()) == pytest.approx(1.0)


def test_vix_moves_are_reported_only_when_vix_is_known():
    closes, as_of = _book()
    holdings = [HoldingInput("LEV", 1), HoldingInput("IDIO", 1)]
    without = xray(holdings, 0.0, closes, as_of=as_of)
    assert all("index_pct" not in m for m in without.moves)
    assert "VIX UNKNOWN" in without.render()
    with_vix = xray(holdings, 0.0, closes, as_of=as_of, vix=20.0)
    day = with_vix.moves[0]
    assert day["index_pct"] == pytest.approx(0.2 / math.sqrt(252))
    assert day["account_beta_scaled"] == pytest.approx(
        with_vix.total_value * day["index_pct"] * with_vix.book.account_beta
    )


def test_holding_missing_from_store_uses_broker_price_and_is_excluded():
    closes, as_of = _book()
    rep = xray([HoldingInput("LEV", 1), HoldingInput("IDIO", 1), HoldingInput("ZZZ", 2, 7.5)],
               0.0, closes, as_of=as_of)
    z = next(h for h in rep.holdings if h.symbol == "ZZZ")
    assert z.price_source == "broker" and z.value == pytest.approx(15.0) and not z.analysed


def test_holding_the_benchmark_or_a_reference_does_not_break_the_report():
    closes, as_of = _book()
    closes["REF"] = closes["IDIO"] * 1.0
    rep = xray([HoldingInput("SPY", 1), HoldingInput("LEV", 1), HoldingInput("REF", 1)], 0.0,
               closes, references=("REF",), as_of=as_of)
    spy = next(h for h in rep.holdings if h.symbol == "SPY")
    assert spy.beta == pytest.approx(1.0) and spy.correlation == pytest.approx(1.0)
    lev = next(h for h in rep.holdings if h.symbol == "LEV")
    assert lev.beta == pytest.approx(2.0)
    assert sum(h.risk_share for h in rep.holdings) == pytest.approx(1.0)


def test_excluded_dollars_do_not_have_zero_risk():
    closes, as_of = _book(short_history=6)
    rep = xray([HoldingInput("LEV", 1), HoldingInput("NEW", 3000)],
               10, closes, as_of=as_of, vix=20)
    assert rep.coverage.excluded_priced == pytest.approx(33000)
    assert rep.coverage.dollar_coverage == pytest.approx(1 - 33000 / rep.total_value)
    assert rep.coverage.risk_coverage is None
    assert rep.book.account_beta is rep.book.account_volatility is None
    assert rep.book.sleeve_beta == pytest.approx(2)
    assert not rep.moves and "risk coverage UNKNOWN" in rep.render()


def test_unpriced_holding_never_becomes_a_zero_weight():
    closes, as_of = _book()
    rep = xray([HoldingInput("LEV", 1), HoldingInput("MISSING", 1)], 10,
               closes, as_of=as_of, reported_value=400)
    assert rep.total_value is rep.coverage.dollar_coverage is rep.coverage.unpriced is None
    assert rep.coverage.reported_value == 400 and rep.coverage.unpriced_symbols == ["MISSING"]
    assert not rep.sector_weights and not rep.moves
    assert all(r.weight is None for r in rep.holdings)
    assert rep.to_dict()["book"]["account_volatility"] is None
    assert "Unpriced: MISSING" in rep.render()


def test_reconciliation_includes_other_assets_and_identifies_gap():
    closes, as_of = _book()
    rep = xray([HoldingInput("LEV", 1)], 10, closes, as_of=as_of,
               reported_value=400, other={"Other": 200})
    assert rep.total_value is None
    assert rep.coverage.reconciliation_gap == pytest.approx(210 + closes.LEV.iloc[-1] - 400)
    assert rep.coverage.excluded_priced == pytest.approx(200)
    assert rep.book.account_beta is None and not rep.moves
    assert "broker total $400.00" in rep.render()

def test_unexplained_gap_blocks_risk_even_with_full_price_history():
    closes, as_of = _book()
    marked = 10 + closes.LEV.iloc[-1]
    for gap in (10, -10):
        rep = xray([HoldingInput("LEV", 1)], 10, closes, as_of=as_of, reported_value=marked + gap)
        assert rep.coverage.reconciled_value is rep.coverage.risk_coverage is None
        assert rep.book.account_beta is rep.book.account_volatility is None
        assert rep.book.sleeve_beta == pytest.approx(2)
        assert not rep.moves and "Reconcile marks" in rep.render()
    rep = xray([HoldingInput("LEV", 1)], 10, closes, as_of=as_of, reported_value=round(marked, 2))
    assert rep.coverage.reconciled_value == pytest.approx(marked)
    assert rep.coverage.risk_coverage == 1.0
    assert rep.moves
