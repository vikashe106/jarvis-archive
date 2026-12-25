"""
Regression tests for the edge-research additions:
  - swing_backtest.backtest_full_score: trail_atr (trailing stop, no intrabar
    look-ahead) and max_hold override.
  - portfolio_sim.simulate: deterministic / order-independent slot selection
    (was hash-seed dependent), and conviction sizing via size_fn (the queue
    now carries the score, which it previously dropped — making size_fn a
    silent no-op).
"""

import numpy as np
import pandas as pd
import pytest

import swing_backtest as bt
import portfolio_sim as psim
import swing_config as scfg

PROF = scfg.SWING_PROFILES["balanced_swing"]


def _trendy(n=320, seed=11):
    idx = pd.date_range("2022-01-01", periods=n, freq="B")
    rng = np.random.default_rng(seed)
    c = pd.Series(100 * np.cumprod(1 + rng.normal(0.002, 0.02, n)), index=idx)
    h = c * (1 + rng.random(n) * 0.015)
    l = c * (1 - rng.random(n) * 0.015)
    v = pd.Series(rng.integers(2e6, 8e6, n), index=idx, dtype=float)
    return pd.DataFrame({"Open": c, "High": h, "Low": l, "Close": c, "Volume": v}), \
        (c * 0.95).reindex(idx).ffill()


def _sim_data(n=340):
    idx = pd.date_range("2021-01-01", periods=n, freq="B")
    def series(drift, vol, s):
        r = np.random.default_rng(s).normal(drift, vol, n)
        c = pd.Series(100 * np.cumprod(1 + r), index=idx)
        return pd.DataFrame({"Open": c, "High": c * (1 + np.abs(r) * .3),
                             "Low": c * (1 - np.abs(r) * .3), "Close": c,
                             "Volume": pd.Series(np.random.default_rng(s).integers(2e6, 9e6, n),
                                                 index=idx, dtype=float)})
    data = {"AAA": series(0.0015, 0.02, 1), "BBB": series(0.0012, 0.022, 2)}
    spy = pd.Series(100 * np.cumprod(1 + np.random.default_rng(9).normal(0.0006, 0.01, n)),
                    index=idx)
    return data, spy


# --- backtest: max_hold + trailing stop -------------------------------------- #
def test_max_hold_caps_holding_period():
    df, spy = _trendy()
    trades = bt.backtest_full_score(df, spy, max_hold=5)
    assert trades, "expected some trades"
    assert max(t["hold"] for t in trades) <= 5


def test_trail_no_stop_on_monotonic_uptrend():
    # Strictly rising prices: the trailing stop ratchets up but the low never
    # falls to it, so there must be ZERO stop exits. Catches an intrabar
    # look-ahead bug (ratcheting on the same bar's high before the stop test
    # would manufacture spurious stop hits).
    n = 300
    idx = pd.date_range("2021-01-01", periods=n, freq="B")
    c = pd.Series(np.linspace(100, 260, n), index=idx)
    df = pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999,
                       "Close": c, "Volume": pd.Series(5e6, index=idx)})
    spy = pd.Series(np.linspace(100, 140, n), index=idx)
    trades = bt.backtest_full_score(df, spy, trail_atr=2.0, atr_target=20.0,
                                    grace_days=0)
    assert all(t["reason"] != "stop" for t in trades)


def test_trail_changes_exit_behavior():
    df, spy = _trendy(seed=7)
    base = bt.backtest_full_score(df, spy)
    trail = bt.backtest_full_score(df, spy, trail_atr=2.0, atr_target=20.0)
    # trailing must actually alter exits (otherwise it's not wired)
    assert [t["ret"] for t in base] != [t["ret"] for t in trail]


def test_trail_default_is_unchanged():
    # trail_atr=None / max_hold=None must reproduce the pre-change behavior
    df, spy = _trendy(seed=3)
    a = bt.backtest_full_score(df, spy)
    b = bt.backtest_full_score(df, spy, trail_atr=None, max_hold=None)
    assert [t["ret"] for t in a] == [t["ret"] for t in b]


# --- portfolio_sim: determinism + conviction sizing -------------------------- #
def test_sim_is_deterministic():
    data, spy = _sim_data()
    a = psim.simulate(data, spy, 1000.0, PROF)
    b = psim.simulate(data, spy, 1000.0, PROF)
    assert a.n_trades == b.n_trades
    assert list(a.equity_curve.values) == list(b.equity_curve.values)


def test_sim_independent_of_tradeable_order():
    # the slot-selection bug made results depend on iteration order; selection
    # is now sorted + score-ranked, so input order cannot change the outcome.
    data, spy = _sim_data()
    a = psim.simulate(data, spy, 1000.0, PROF, tradeable=["AAA", "BBB"])
    b = psim.simulate(data, spy, 1000.0, PROF, tradeable=["BBB", "AAA"])
    assert a.n_trades == b.n_trades
    assert a.end_equity == pytest.approx(b.end_equity)


def test_size_fn_receives_numeric_score():
    # guards the dropped-score bug: the entry queue must carry the score so a
    # conviction size_fn sees a real number, not None.
    data, spy = _sim_data()
    seen = []
    def sz(score=None, base=0.0, **k):
        seen.append(score); return base
    r = psim.simulate(data, spy, 1000.0, PROF, size_fn=sz)
    if r.n_trades > 0:
        assert any(s is not None and not np.isnan(s) for s in seen)


def test_sim_entry_window_blocks_outside():
    # an entry window entirely in the future -> no positions initiated
    data, spy = _sim_data()
    future = pd.Timestamp("2099-01-01")
    r = psim.simulate(data, spy, 1000.0, PROF, entry_lo=future)
    assert r.n_trades == 0
    assert r.end_equity == pytest.approx(1000.0)


def test_sim_entry_window_halves_are_subset_of_full():
    # entries in each calendar half should not exceed entries over the full span
    data, spy = _sim_data()
    full = psim.simulate(data, spy, 1000.0, PROF)
    idx = next(iter(data.values())).index
    mid = idx[len(idx) // 2]
    h1 = psim.simulate(data, spy, 1000.0, PROF, entry_hi=mid)
    h2 = psim.simulate(data, spy, 1000.0, PROF, entry_lo=mid)
    assert h1.n_trades <= full.n_trades
    assert h2.n_trades <= full.n_trades


def test_conviction_sizing_changes_account():
    # halve the risk fraction (not double — flat is already pinned at the
    # max_position_pct cap, so doubling is a no-op; halving drops below it and
    # provably shrinks the position, proving size_fn flows through to sizing).
    data, spy = _sim_data()
    flat = psim.simulate(data, spy, 1000.0, PROF)
    def half(score=None, base=0.0, **k):
        return base * 0.5
    small = psim.simulate(data, spy, 1000.0, PROF, size_fn=half)
    if flat.n_trades > 0:
        assert small.end_equity != pytest.approx(flat.end_equity)
