"""Screen ranks, correlation-capped selection and the constrained optimizer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jarvis.portfolio.optimize import Constraints, book_stats, max_diversification, shrunk_cov
from jarvis.research.screen import factor_screen, is_ai_tech, select_uncorrelated


def _returns(n=300, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 0.01, n)
    cols = {
        "A": m + rng.normal(0, 0.004, n),        # A and B nearly the same stock
        "B": m + rng.normal(0, 0.004, n),
        "C": rng.normal(0, 0.012, n),            # independent
        "D": -0.5 * m + rng.normal(0, 0.008, n), # hedges the market
        "E": rng.normal(0, 0.02, n),             # independent, volatile
    }
    return pd.DataFrame(cols, index=pd.bdate_range("2025-01-02", periods=n))


@pytest.mark.parametrize("entry,tech", [({"sic": "3674"}, True), ({"sic": "7372"}, True), ({"sic": "3679"}, True),
                                        ({"sector": "Technology", "sic": "9999"}, True), ({"sic": "2834"}, False),
                                        (None, False)])
def test_ai_tech_flag(entry, tech):
    assert is_ai_tech(entry) is tech


def test_selection_skips_a_name_too_correlated_with_one_already_chosen():
    R = _returns()
    ranked = pd.DataFrame({"score": [0.9, 0.8, 0.7, 0.6], "ai_tech": [True, True, True, False]},
                          index=["A", "B", "C", "D"])
    chosen, skipped = select_uncorrelated(ranked, R, quotas={True: 3, False: 1}, threshold=0.7)
    assert chosen == ["A", "C", "D"]
    assert "B" in skipped and skipped["B"].endswith("with A")
    corr = R.corr()
    assert all(abs(corr.loc[a, b]) < 0.7 for i, a in enumerate(chosen) for b in chosen[i + 1:])


def test_exclusions_are_never_chosen():
    R = _returns()
    ranked = pd.DataFrame({"score": [0.9, 0.7], "ai_tech": [True, True]}, index=["A", "C"])
    chosen, _ = select_uncorrelated(ranked, R, quotas={True: 2}, exclude=["a"])
    assert chosen == ["C"]


def test_optimizer_respects_every_constraint_and_beats_equal_weight():
    R = _returns()
    c = Constraints(default_max=0.40, drop_below=0.0)
    c.lower["E"] = 0.10
    c.groups.append((["A", "B"], 0.20, 0.30))
    w, _ = max_diversification(R, c)
    assert w.sum() == pytest.approx(1.0)
    assert (w <= 0.40 + 1e-6).all() and w["E"] >= 0.10 - 1e-6
    assert 0.20 - 1e-6 <= w.reindex(["A", "B"]).fillna(0).sum() <= 0.30 + 1e-6
    eq = pd.Series(1 / len(R.columns), index=R.columns)
    assert book_stats(R, w)["DR"] >= book_stats(R, eq)["DR"] - 1e-9


def test_small_weights_are_dropped_unless_floored():
    R = _returns()
    c = Constraints(default_max=0.6, drop_below=0.15)
    c.lower["B"] = 0.05
    w, _ = max_diversification(R, c)
    assert "B" in w.index and all(x >= 0.15 - 1e-6 or n == "B" for n, x in w.items())


def test_infeasible_bounds_raise():
    with pytest.raises(ValueError):
        max_diversification(_returns(), Constraints(default_max=0.1))


def test_book_stats_by_hand_for_two_uncorrelated_assets():
    rng = np.random.default_rng(9)
    R = pd.DataFrame({"X": rng.normal(0, 0.01, 2000), "Y": rng.normal(0, 0.01, 2000)})
    st = book_stats(R, pd.Series({"X": 0.5, "Y": 0.5}), shrink=0.0)
    assert st["DR"] == pytest.approx(np.sqrt(2), rel=0.05)  # N independent equal-risk assets: sqrt(N)
    assert st["eff_bets"] == pytest.approx(2.0, rel=0.05)


def test_shrinkage_pulls_correlations_toward_their_mean():
    R = _returns()
    raw, shrunk = shrunk_cov(R, 0.0), shrunk_cov(R, 1.0)
    sd = np.sqrt(np.diag(raw))
    corr_shrunk = shrunk / np.outer(sd, sd)
    off = corr_shrunk[np.triu_indices(5, 1)]
    assert np.allclose(off, off[0])  # full shrinkage: every pair at the average correlation


def test_factor_screen_ranks_and_filters():
    dates = pd.bdate_range(end="2026-11-27", periods=300)
    rng = np.random.default_rng(4)

    def bars(drift):
        c = 100 * np.cumprod(1 + rng.normal(drift, 0.01, len(dates)))
        return pd.DataFrame({"date": dates.date, "close": c, "adj_close": c, "volume": 1e6})

    frames = {"SPY": bars(0.0003), "GOOD": bars(0.001), "BAD": bars(-0.001), "THIN": bars(0.001)}
    frames["THIN"]["volume"] = 10  # fails the liquidity rule
    snap = pd.DataFrame({
        "symbol": ["GOOD", "BAD", "THIN"], "reporting_currency": "USD", "completeness": 1.0,
        "return_on_assets": [0.2, 0.01, 0.2], "operating_margin": [0.3, 0.02, 0.3], "accruals": [-0.05, 0.1, -0.05],
        "debt_to_equity": [0.2, 3.0, 0.2], "earnings_yield": [0.08, 0.01, 0.08],
        "operating_cash_flow_yield": [0.1, 0.0, 0.1]})
    out = factor_screen(snap, frames.get, {"GOOD": {"sic": "3674"}}, today="2026-11-29")
    assert list(out.index) == ["GOOD", "BAD"]
    assert out.loc["GOOD", "q"] > out.loc["BAD", "q"] and bool(out.loc["GOOD", "ai_tech"])
