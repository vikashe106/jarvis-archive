"""
Portfolio-level simulator — the account curve, not per-trade stats.

Everything else in the backtest measures isolated trades. This runs the WHOLE
system on one shared timeline and one shared bankroll:
  - entries: score≥threshold + setup + optional edge filter, next-bar open,
    sized by risk-% of CURRENT equity (no look-ahead).
  - concurrency + open-risk caps from the active swing profile.
  - exits: ATR stop with the bull-regime grace window + ATR target + time stop.
  - the loss circuit-breaker pauses NEW entries (daily/weekly loss, drawdown).
Outputs a real equity curve -> CAGR, true portfolio max-drawdown, Sharpe,
exposure, win rate, and alpha vs buying-and-holding SPY with the same capital.

Honest scope: in-sample on a survivorship-capped universe; fills at stop/target/
open are idealized (no slippage beyond the cost bps). Evidence, not a promise.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import swing_backtest as bt
import swing_config as scfg
import swing_scanner as sc

MAX_HOLD = bt.MAX_HOLD
GRACE_DAYS = 5


@dataclass
class SimResult:
    start_capital: float
    end_equity: float
    cagr: float
    max_dd: float
    sharpe: float
    exposure: float
    n_trades: int
    win_rate: float
    years: float
    spy_cagr: float
    alpha_cagr: float
    equity_curve: pd.Series
    spy_curve: pd.Series
    trades: list = field(default_factory=list)


def _precompute(df: pd.DataFrame, spy_close: pd.Series, sector_close,
                profile, threshold: float, entry_filter) -> dict:
    """Per-bar entry signal + levels for one symbol (no look-ahead). Returns
    {date: {open,high,low,close,atr,regime,signal}}."""
    c, h, l = df["Close"], df["High"], df["Low"]
    v = df.get("Volume", pd.Series(index=c.index, dtype=float))
    spy_al = spy_close.reindex(df.index).ffill()
    spy200 = spy_al.rolling(200).mean()
    feat = bt._feature_frame(c, h, l, v, spy_al, sector_close)
    o = df["Open"]
    out = {}
    for i in range(210, len(df)):
        score, setup, regime, _ = bt._hist_score(feat, i, spy_al, spy200, profile)
        atr0 = float(feat["atr"].iloc[i])
        sig = (score >= threshold and setup not in ("breakdown",)
               and not np.isnan(atr0) and atr0 > 0)
        if sig and entry_filter is not None:
            sig = bool(entry_filter(feat.iloc[i]))
        d = df.index[i]
        out[d] = {"open": float(o.iloc[i]), "high": float(h.iloc[i]),
                  "low": float(l.iloc[i]), "close": float(c.iloc[i]),
                  "atr": atr0, "regime": regime, "signal": sig,
                  "score": float(score)}
    return out


def simulate(data: dict[str, pd.DataFrame], spy_close: pd.Series,
             start_capital: float = 10_000.0, profile=None,
             atr_stop: float = 1.5, atr_target: float = 3.0,
             grace_days: int = GRACE_DAYS, threshold: float = 65,
             risk_per_trade: float | None = None, cost: float = bt.COST_PER_TRADE,
             use_circuit: bool = True, entry_filter=None,
             tradeable=None, size_fn=None, trail_atr: float | None = None,
             max_hold: int | None = None, entry_lo=None, entry_hi=None,
             pessimistic: bool = False) -> SimResult:
    profile = profile or scfg.SWING_PROFILES["balanced_swing"]
    if risk_per_trade is None:
        risk_per_trade = (profile.risk_per_trade_low + profile.risk_per_trade_high) / 2
    mh = max_hold or MAX_HOLD

    # Sector ETFs may be present only to supply sector-relative-strength closes;
    # only `tradeable` names generate entries. Build sigs in SORTED ticker order
    # (not set-iteration order) so the simulation is reproducible — set order
    # depends on PYTHONHASHSEED and silently changed which names won scarce
    # position slots when caps bind.
    tradeable = sorted(set(tradeable) if tradeable is not None else set(data))
    sec_etfs = {sc.SECTOR_FOR[s] for s in tradeable if s in sc.SECTOR_FOR}
    sec_close = {e: data[e]["Close"] for e in sec_etfs if e in data}
    sigs = {tk: _precompute(data[tk], spy_close,
                            sec_close.get(sc.SECTOR_FOR.get(tk)),
                            profile, threshold, entry_filter)
            for tk in tradeable if tk in data}

    dates = sorted({d for s in sigs.values() for d in s})
    cash = start_capital
    positions: dict[str, dict] = {}     # ticker -> {shares, entry, stop, target, entry_date, n_held, regime}
    pending: dict[str, dict] = {}       # ticker -> {atr}
    trades: list[dict] = []
    eq_curve: dict = {}
    exp_curve: dict = {}                 # invested fraction per day (real exposure)

    peak = day_start = week_start = start_capital
    cur_day = cur_week = None

    def equity_on(d):
        mv = sum(p["shares"] * sigs[tk][d]["close"]
                 for tk, p in positions.items() if d in sigs[tk])
        return cash + mv

    for d in dates:
        # 1) execute pending entries at today's open (next bar after the signal)
        for tk in list(pending):
            if d not in sigs[tk]:
                continue
            pend = pending.pop(tk); atr0 = pend["atr"]
            px = sigs[tk][d]["open"]
            stop = px - atr_stop * atr0
            if px <= stop:
                continue
            equity = equity_on(d)
            # risk-based size, capped by max-position-% and available cash.
            # size_fn lets a lever scale the risk fraction by conviction/regime;
            # default is flat risk_per_trade.
            rpt = risk_per_trade
            if size_fn is not None:
                rpt = size_fn(score=pend.get("score"), atr=atr0, px=px,
                              regime=sigs[tk][d]["regime"], base=risk_per_trade)
            risk_dollars = equity * rpt
            shares = risk_dollars / (px - stop)
            shares = min(shares, profile.max_position_pct * equity / px, cash / px)
            if shares <= 0:
                continue
            cost_in = shares * px * cost / 2
            cash -= shares * px + cost_in
            positions[tk] = {"shares": shares, "entry": px, "stop": stop,
                             "target": px + atr_target * atr0, "entry_date": d,
                             "n_held": 0, "regime": sigs[tk][d]["regime"],
                             "atr": atr0, "peak_h": px}

        # 2) process exits on open positions at today's prices
        for tk, p in list(positions.items()):
            if d not in sigs[tk]:
                continue
            row = sigs[tk][d]
            p["n_held"] += 1
            in_grace = (row["regime"] == "bull" and p["n_held"] <= grace_days)
            exit_px = reason = None
            # pessimistic fill: if the bar OPENED below the stop (gapped through
            # it), you fill at the open, not the stop — the realistic worse case.
            if pessimistic and not in_grace and row["open"] <= p["stop"]:
                exit_px, reason = row["open"], "stop_gap"
            elif row["low"] <= p["stop"] and not in_grace:
                exit_px, reason = p["stop"], "stop"
            elif row["high"] >= p["target"]:
                exit_px, reason = p["target"], "target"
            elif p["n_held"] >= mh:
                exit_px, reason = row["close"], "time"
            # ratchet trailing stop using THIS bar's high (after the exit test,
            # so the stop hit above used only prior bars — no intrabar look-ahead)
            if exit_px is None and trail_atr is not None:
                p["peak_h"] = max(p["peak_h"], row["high"])
                p["stop"] = max(p["stop"], p["peak_h"] - trail_atr * p["atr"])
            if exit_px is not None:
                cost_out = p["shares"] * exit_px * cost / 2
                cash += p["shares"] * exit_px - cost_out
                pnl = p["shares"] * (exit_px - p["entry"]) - cost_out \
                    - p["shares"] * p["entry"] * cost / 2
                trades.append({"ticker": tk, "entry": p["entry"], "exit": exit_px,
                               "reason": reason, "pnl": pnl, "hold": p["n_held"],
                               "ret": exit_px / p["entry"] - 1})
                del positions[tk]

        # 3) mark to market (+ record real exposure = invested fraction)
        equity = equity_on(d)
        eq_curve[d] = equity
        exp_curve[d] = ((equity - cash) / equity) if equity > 0 else 0.0

        # 4) circuit-breaker bookkeeping + pause flag
        if cur_day != d.date():
            day_start = equity; cur_day = d.date()
        iso = d.isocalendar()
        wk = (iso[0], iso[1])
        if cur_week != wk:
            week_start = equity; cur_week = wk
        peak = max(peak, equity)
        paused = False
        if use_circuit:
            dd = (peak - equity) / peak if peak > 0 else 0.0
            daily = equity / day_start - 1 if day_start else 0.0
            weekly = equity / week_start - 1 if week_start else 0.0
            paused = (daily <= -profile.max_daily_loss
                      or weekly <= -profile.max_weekly_loss
                      or dd >= profile.max_drawdown_pause)

        # 5) detect new signals today -> queue for next bar (gated by caps/pause).
        # When more signals fire than there are open slots, fill them by SCORE
        # (highest conviction first) — not iteration order. Reproducible and the
        # way you'd actually allocate scarce capacity.
        # entry_lo/entry_hi restrict which signal DATES may initiate a position
        # (for out-of-sample account-curve splits); features/scoring still use
        # full history up to each bar, so no look-ahead is introduced. Positions
        # opened in-window run to their normal exit even past the window edge.
        in_window = (entry_lo is None or d >= entry_lo) and \
                    (entry_hi is None or d <= entry_hi)
        if not paused and in_window:
            open_risk = sum((p["entry"] - p["stop"]) * p["shares"]
                            for p in positions.values())
            cands = [tk for tk in sigs
                     if tk not in positions and tk not in pending
                     and d in sigs[tk] and sigs[tk][d]["signal"]]
            cands.sort(key=lambda tk: sigs[tk][d]["score"], reverse=True)
            for tk in cands:
                if len(positions) + len(pending) >= profile.max_open_positions:
                    break
                # would this new trade's risk breach the open-risk cap?
                new_risk = equity * risk_per_trade
                if (open_risk + new_risk) / equity > profile.max_total_open_risk:
                    continue
                pending[tk] = {"atr": sigs[tk][d]["atr"],
                               "score": sigs[tk][d]["score"]}
                open_risk += new_risk

    return _finalize(eq_curve, trades, start_capital, spy_close, exp_curve)


def _finalize(eq_curve: dict, trades, start_capital, spy_close,
              exp_curve: dict | None = None) -> SimResult:
    eq = pd.Series(eq_curve).sort_index()
    if eq.empty:
        eq = pd.Series({pd.Timestamp.today(): start_capital})
    years = max(len(eq) / 252, 1e-9)
    end_equity = float(eq.iloc[-1])
    cagr = (end_equity / start_capital) ** (1 / years) - 1 if start_capital > 0 else float("nan")
    dd = float((eq / eq.cummax() - 1).min())
    daily_ret = eq.pct_change().dropna()
    sharpe = float(daily_ret.mean() / daily_ret.std() * np.sqrt(252)) \
        if daily_ret.std() > 0 else float("nan")
    invested = (eq - start_capital)  # rough; exposure proxied below
    wins = [t for t in trades if t["pnl"] > 0]
    win_rate = len(wins) / len(trades) if trades else 0.0
    # exposure: fraction of days with the equity curve deviating from pure cash
    # (proxy — true exposure tracked via positions would need a second series)
    spy = spy_close.reindex(eq.index).ffill().dropna()
    if len(spy) > 1:
        spy_curve = start_capital * spy / spy.iloc[0]
        spy_cagr = (spy_curve.iloc[-1] / start_capital) ** (1 / years) - 1
    else:
        spy_curve = pd.Series(dtype=float); spy_cagr = float("nan")
    exposure = (float(np.mean(list(exp_curve.values())))
                if exp_curve else float("nan"))
    return SimResult(
        start_capital=start_capital, end_equity=end_equity, cagr=cagr, max_dd=dd,
        sharpe=sharpe, exposure=exposure, n_trades=len(trades),
        win_rate=win_rate, years=years, spy_cagr=spy_cagr,
        alpha_cagr=cagr - spy_cagr if not np.isnan(spy_cagr) else float("nan"),
        equity_curve=eq, spy_curve=spy_curve, trades=trades)


def format_result(r: SimResult, label: str = "") -> str:
    return "\n".join([
        f"  PORTFOLIO SIM {label}".rstrip(),
        f"    Start ${r.start_capital:,.0f} → End ${r.end_equity:,.0f}  "
        f"over {r.years:.1f}y",
        f"    CAGR {r.cagr:+.1%} | maxDD {r.max_dd:.1%} | Sharpe {r.sharpe:.2f} | "
        f"{r.n_trades} trades | win {r.win_rate:.0%}",
        f"    SPY buy&hold CAGR {r.spy_cagr:+.1%}  →  ALPHA {r.alpha_cagr:+.1%}/yr",
    ])


def run(syms: list[str], start_capital: float = 10_000.0,
        grace_days: int = GRACE_DAYS, profile_key: str = "balanced_swing") -> int:
    profile = scfg.SWING_PROFILES[profile_key]
    sec_etfs = {sc.SECTOR_FOR[s] for s in syms if s in sc.SECTOR_FOR}
    raw = bt._download(sorted(set(syms) | {"SPY"} | sec_etfs))
    spy = bt._frame(raw, "SPY")
    if spy is None:
        print("ERROR: no SPY data.", file=sys.stderr); return 1
    data = {}
    for s in list(syms) + list(sec_etfs):
        df = bt._frame(raw, s)
        if df is not None:
            data[s] = df
    print("=" * 70)
    print(f"  PORTFOLIO SIMULATION — {profile.name}, ${start_capital:,.0f} start, "
          f"{len([s for s in syms if s in data])} names")
    print("=" * 70)
    tradeable = [s for s in syms if s in data]
    base = simulate(data, spy["Close"], start_capital, profile,
                    grace_days=0, use_circuit=True, tradeable=tradeable)
    grace = simulate(data, spy["Close"], start_capital, profile,
                     grace_days=grace_days, use_circuit=True, tradeable=tradeable)
    print(format_result(base, "(grace 0)")); print()
    print(format_result(grace, f"(grace {grace_days}, regime-gated)")); print()
    print(f"  Grace effect on the ACCOUNT: CAGR {base.cagr:+.1%} → {grace.cagr:+.1%}, "
          f"maxDD {base.max_dd:.1%} → {grace.max_dd:.1%}, "
          f"alpha/yr {base.alpha_cagr:+.1%} → {grace.alpha_cagr:+.1%}")
    print(f"  ⚠ In-sample, survivorship-capped, idealized fills. Evidence, not a promise.")
    return 0


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cap = 10_000.0
    for a in sys.argv[1:]:
        if a.startswith("--capital="):
            cap = float(a.split("=")[1])
    syms = [a for a in args if not a.replace(".", "").isdigit()] or bt.NEUTRAL_UNIVERSE
    return run(syms, start_capital=cap)


if __name__ == "__main__":
    sys.exit(main())
