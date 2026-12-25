"""Tests for final_exam_backtest.py + the pessimistic-fill flags.
Pure/synthetic — no network, no writes to $HOME (write=False)."""

import numpy as np
import pandas as pd
import pytest

import final_exam_backtest as fe
import portfolio_sim as ps
import swing_backtest as bt
import swing_config as scfg

PROF = scfg.SWING_PROFILES["balanced_swing"]


# --- config freeze ----------------------------------------------------------- #
def test_freeze_config_deterministic_and_sensitive():
    c1 = {"grace_days": 5, "trail_atr": 2.0, "syms": ["A", "B"]}
    c2 = {"syms": ["A", "B"], "trail_atr": 2.0, "grace_days": 5}   # reordered
    assert fe.freeze_config(c1) == fe.freeze_config(c2)            # order-independent
    c3 = {**c1, "grace_days": 3}
    assert fe.freeze_config(c1) != fe.freeze_config(c3)            # change -> new version


def test_dry_run_freezes_without_compute():
    cfg = fe._default_config()
    r = fe.run_final_exam(cfg, dry_run=True)
    assert r.model_version and r.windows == {} and r.warnings


# --- metrics panel on a hand-built result ------------------------------------ #
def test_metrics_panel_keys_and_values():
    idx = pd.date_range("2022-01-01", periods=260, freq="B")
    eq = pd.Series(np.linspace(10000, 13000, 260), index=idx)
    spy = pd.Series(np.linspace(10000, 12000, 260), index=idx)
    trades = [{"pnl": 100, "ret": 0.05, "hold": 8}, {"pnl": -40, "ret": -0.02, "hold": 4}]
    r = ps.SimResult(start_capital=10000, end_equity=13000, cagr=0.30, max_dd=-0.05,
                     sharpe=1.5, exposure=float("nan"), n_trades=2, win_rate=0.5,
                     years=1.0, spy_cagr=0.20, alpha_cagr=0.10, equity_curve=eq,
                     spy_curve=spy, trades=trades)
    m = fe.metrics_panel(r, qqq_close=spy)
    for k in ("CAGR", "Sharpe", "Sortino", "Calmar", "profit_factor",
              "alpha_vs_spy", "alpha_vs_qqq", "trades_per_yr"):
        assert k in m
    assert m["profit_factor"] == pytest.approx(100 / 40)
    assert m["Calmar"] == pytest.approx(0.30 / 0.05)


# --- pessimistic fills: can only hurt -------------------------------------- #
def _sim_data(n=420, seed=5):
    idx = pd.date_range("2021-01-01", periods=n, freq="B")
    def series(drift, vol, s):
        r = np.random.default_rng(s).normal(drift, vol, n)
        c = pd.Series(100 * np.cumprod(1 + r), index=idx)
        return pd.DataFrame({"Open": c * (1 + np.random.default_rng(s + 1).normal(0, .01, n)),
                             "High": c * (1 + np.abs(r) * .4), "Low": c * (1 - np.abs(r) * .4),
                             "Close": c, "Volume": pd.Series(5e6, index=idx)})
    data = {"AAA": series(0.0012, 0.025, 1), "BBB": series(0.0010, 0.03, 2)}
    spy = pd.Series(100 * np.cumprod(1 + np.random.default_rng(9).normal(0.0005, 0.01, n)),
                    index=idx)
    return data, spy


def test_portfolio_sim_pessimistic_never_better():
    data, spy = _sim_data()
    normal = ps.simulate(data, spy, 10000.0, PROF, grace_days=0)
    pess = ps.simulate(data, spy, 10000.0, PROF, grace_days=0, pessimistic=True)
    assert pess.end_equity <= normal.end_equity + 1e-6   # gaps only hurt


def test_backtest_pessimistic_never_better():
    data, spy = _sim_data(seed=7)
    df = data["AAA"]
    base = bt.backtest_full_score(df, spy, grace_days=0)
    pess = bt.backtest_full_score(df, spy, grace_days=0, pessimistic=True)
    sum_base = sum(t["ret"] for t in base)
    sum_pess = sum(t["ret"] for t in pess)
    assert sum_pess <= sum_base + 1e-9


# --- end-to-end injected run (no $HOME writes) ------------------------------- #
def test_run_final_exam_injected_structure():
    data, spy = _sim_data(n=600)
    qqq = spy * 1.05
    idx = data["AAA"].index
    third = len(idx) // 3
    cfg = {"signal_name": "test", "syms": ["AAA", "BBB"], "profile": "balanced_swing",
           "grace_days": 5, "trail_atr": 2.0, "atr_target": 20.0, "cost": 0.002,
           "train": (str(idx[0].date()), str(idx[third].date())),
           "val": (str(idx[third].date()), str(idx[2 * third].date())),
           "test": (str(idx[2 * third].date()), str(idx[-1].date())),
           "universe_note": "synthetic", "data_sources": ["synthetic"],
           "exclusions": []}
    r = fe.run_final_exam(cfg, data=data, spy_close=spy, qqq_close=qqq, write=False)
    assert set(r.windows) == {"train", "val", "test"}
    assert "alpha_vs_qqq" in r.windows["test"]
    assert "by_regime" in r.buckets
    assert any("MULTIPLE-TESTING" in w for w in r.warnings)
