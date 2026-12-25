"""
Swing-setup backtest — measures whether the momentum entry rule has an edge.

Discipline:
  - Signal on bar t, ENTER at next bar's open (t+1) — no look-ahead.
  - ATR-based initial stop and profit target; max holding period (time stop).
  - Transaction cost + slippage assumption per round trip.
  - Reports win rate, expectancy, profit factor, avg win/loss, max drawdown,
    Sharpe/Sortino.
  - Splits results by market regime (SPY above/below its 200dma at entry).

SURVIVORSHIP BIAS — read this:
  The headline per-trade return is NOT the edge. If you backtest a momentum rule
  on names you already know became mega-caps (NVDA, AAPL, …), almost any "buy
  strength" rule looks great — you're measuring that those stocks went up, not
  that the timing works. Two defenses are built in:
    1. ALPHA vs market: each trade is benchmarked against SPY's return over the
       SAME holding window. Survivorship inflates both legs; the difference
       isolates the timing rule. Alpha ≤ 0 means the rule added nothing over
       simply being in the market those days.
    2. Buy-and-hold of the SAME universe is reported, so you can see whether
       trading beats just owning the names.
  The DEFAULT universe is deliberately broadened to include momentum names that
  BROKE DOWN (NIO, RIVN, PYPL, ROKU, UPST, MRNA, …), not just winners. Residual
  bias remains: names that fully delisted aren't here (yfinance won't serve
  them), so even this understates the true failure rate. Treat results as a
  ceiling on the real edge, not the real edge.

Usage: python3 swing_backtest.py [TICKER ...]   (default: neutral basket)
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

import swing_indicators as ind
import swing_config as scfg
import swing_scanner as sc

COST_PER_TRADE = 0.0010      # 10 bps round-trip slippage+cost assumption
ATR_STOP = 1.5
ATR_TARGET = 3.0
MAX_HOLD = 20                # trading days
RF = 0.04

# Empirical findings the live tools consume (same persist-then-read pattern as
# the calibrated weights file). A `--full` run refreshes both:
#   regime alpha -> market_bias advises "don't churn new swings in this regime"
#   per-name alpha -> the scanner penalizes names whose timing rule loses to B&H
REGIME_ALPHA_FILE = Path.home() / ".swing_regime_alpha.json"
NAME_ALPHA_FILE = Path.home() / ".swing_name_alpha.json"

# Neutral default basket: a deliberate mix of momentum WINNERS and names whose
# momentum FAILED (high-flyers that round-tripped or never recovered), spanning
# many sectors. This is NOT survivorship-free — every name is still listed in
# 2026 — but it breaks the "only test today's mega-caps" cherry-pick. Pass your
# own tickers on the CLI to test a different set.
NEUTRAL_UNIVERSE = [
    # worked (kept trending)
    "NVDA", "AVGO", "META", "MSFT", "AAPL", "GOOGL", "AMZN", "LLY", "COST",
    # faded / round-tripped / broke down (the survivorship antidote)
    "PYPL", "ROKU", "NIO", "RIVN", "UPST", "AFRM", "MRNA", "PINS", "LYFT",
    "DKNG", "SOFI", "COIN", "SNAP", "SHOP", "PLUG", "DIS", "INTC",
    # cyclical / non-tech for breadth
    "XOM", "CVX", "JPM", "CAT", "NKE", "UNH", "ABNB", "UBER",
]


def _download(tickers, years=8):
    end = datetime.today(); start = end - timedelta(days=years * 365)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=False, group_by="ticker")
    return raw


def _frame(raw, sym, min_rows: int = 250):
    """min_rows: minimum bar count to accept (default 250 ≈ 1y, what the backtest
    needs). Lower it for short-lookback callers (e.g. a live position context)."""
    try:
        sub = raw[sym]
        cols = ["Open", "High", "Low", "Close"]
        # Keep Volume — the full-score backtest needs it for the volume component
        # and the liquidity floor (it was silently dropped before, leaving the
        # volume score stuck at its NaN fallback and diverging from the live scan).
        keep = cols + (["Volume"] if "Volume" in sub.columns else [])
        df = sub[keep].dropna(subset=cols)
        return df if len(df) > min_rows else None
    except Exception:
        return None


def _signals(df: pd.DataFrame) -> pd.Series:
    """Long signal: close > 20d high (breakout) while above the 50dma."""
    c = df["Close"]
    sma50 = c.rolling(50).mean()
    high20 = c.rolling(20).max()
    return (c >= high20) & (c > sma50)


def backtest_symbol(df: pd.DataFrame, spy_close: pd.Series) -> list[dict]:
    c, o, h, l = df["Close"], df["Open"], df["High"], df["Low"]
    sig = _signals(df)
    atr_series = pd.Series(index=df.index, dtype=float)
    # rolling ATR(14)
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr_series = tr.ewm(alpha=1/14, adjust=False).mean()
    spy_al = spy_close.reindex(df.index).ffill()
    spy200 = spy_al.rolling(200).mean()

    trades = []
    i = 0
    idx = df.index
    while i < len(idx) - 2:
        if not sig.iloc[i] or np.isnan(atr_series.iloc[i]):
            i += 1; continue
        entry_i = i + 1
        entry = float(o.iloc[entry_i])
        atr0 = float(atr_series.iloc[i])
        if atr0 <= 0:
            i += 1; continue
        stop = entry - ATR_STOP * atr0
        target = entry + ATR_TARGET * atr0
        regime = ("bull" if (not np.isnan(spy200.iloc[i])
                  and spy_al.iloc[i] > spy200.iloc[i])
                  else "bear")
        exit_i, exit_px, reason = None, None, None
        for j in range(entry_i, min(entry_i + MAX_HOLD, len(idx))):
            if float(l.iloc[j]) <= stop:
                exit_i, exit_px, reason = j, stop, "stop"; break
            if float(h.iloc[j]) >= target:
                exit_i, exit_px, reason = j, target, "target"; break
        if exit_i is None:
            exit_i = min(entry_i + MAX_HOLD, len(idx) - 1)
            exit_px = float(c.iloc[exit_i]); reason = "time"
        ret = (exit_px / entry - 1) - COST_PER_TRADE
        # Market-matched benchmark: SPY over the same entry->exit window. Alpha
        # is the survivorship-robust edge (strategy minus just-being-in-market).
        mkt = float(spy_al.iloc[exit_i] / spy_al.iloc[entry_i] - 1) \
            if spy_al.iloc[entry_i] > 0 else np.nan
        trades.append({"entry_date": idx[entry_i], "ret": ret, "reason": reason,
                       "regime": regime, "hold": exit_i - entry_i,
                       "mkt": mkt, "alpha": ret - mkt})
        i = exit_i + 1     # no overlapping trades
    return trades


def stats(trades: list[dict]) -> dict:
    if not trades:
        return {"n": 0}
    rets = np.array([t["ret"] for t in trades])
    wins = rets[rets > 0]; losses = rets[rets <= 0]
    win_rate = len(wins) / len(rets)
    avg_win = wins.mean() if len(wins) else 0.0
    avg_loss = losses.mean() if len(losses) else 0.0
    expectancy = rets.mean()
    pf = (wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf")
    # equity curve (sequential, 1 unit risk each)
    eq = np.cumprod(1 + rets)
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    sharpe = expectancy / rets.std() * np.sqrt(252 / np.mean([t["hold"] for t in trades])) \
        if rets.std() > 0 else float("nan")
    # Mean alpha vs market over matched holding windows (survivorship-robust).
    alphas = np.array([t.get("alpha", np.nan) for t in trades], dtype=float)
    mean_alpha = float(np.nanmean(alphas)) if not np.all(np.isnan(alphas)) else float("nan")
    return {"n": len(trades), "win_rate": win_rate, "expectancy": expectancy,
            "avg_win": avg_win, "avg_loss": avg_loss, "profit_factor": pf,
            "max_dd": dd, "sharpe": sharpe, "alpha": mean_alpha}


def buy_hold(df: pd.DataFrame) -> dict:
    """Buy-and-hold of a single name over the usable test window (first valid
    bar after the 250-bar warmup to the last bar). The honest 'just own it'
    baseline the trading rule must beat to justify the activity."""
    c = df["Close"].dropna()
    if len(c) < 252:
        return {"total": float("nan"), "cagr": float("nan")}
    start = c.iloc[250]
    end = c.iloc[-1]
    total = end / start - 1
    years = (len(c) - 250) / 252
    cagr = (end / start) ** (1 / years) - 1 if years > 0 and start > 0 else float("nan")
    return {"total": float(total), "cagr": float(cagr)}


def _mean_alpha(trades: list[dict]) -> tuple[float, int]:
    al = [t["alpha"] for t in trades
          if not np.isnan(t.get("alpha", np.nan))]
    return (float(np.mean(al)), len(al)) if al else (float("nan"), 0)


def save_regime_alpha(trades: list[dict], path: Path | None = None) -> Path:
    """Persist mean alpha by market regime so market_bias can advise when the
    timing rule historically added nothing (e.g. bull-regime alpha ≈ 0)."""
    path = Path(path or REGIME_ALPHA_FILE)
    by = {}
    for reg in ("bull", "bear"):
        a, n = _mean_alpha([t for t in trades if t.get("regime") == reg])
        if n:
            by[reg] = {"alpha": round(a, 5), "n": n}
    path.write_text(json.dumps(
        {"generated": datetime.now().isoformat(timespec="seconds"),
         "by_regime": by}, indent=2))
    return path


def save_name_alpha(per_name: dict[str, list[dict]], path: Path | None = None) -> Path:
    """Persist mean alpha per ticker so the live scanner can penalize names
    whose swing-timing has historically lost to just holding them."""
    path = Path(path or NAME_ALPHA_FILE)
    names = {}
    for tk, tr in per_name.items():
        a, n = _mean_alpha(tr)
        if n:
            names[tk] = {"alpha": round(a, 5), "n": n}
    path.write_text(json.dumps(
        {"generated": datetime.now().isoformat(timespec="seconds"),
         "names": names}, indent=2))
    return path


# --------------------------------------------------------------------------- #
# Full Swing Setup Score backtest (no look-ahead)
# --------------------------------------------------------------------------- #

def _feature_frame(c: pd.Series, h: pd.Series, l: pd.Series, v: pd.Series,
                   spy: pd.Series, sec: pd.Series | None = None) -> pd.DataFrame:
    """Vectorized point-in-time features mirroring swing_scanner.compute_features
    EXACTLY, one row per bar. Each row uses only data up to that bar (rolling /
    ewm / shift never look forward), so row i == compute_features(slice 0..i).
    Computed once per symbol so scoring every bar stays O(n), not O(n²)."""
    f = pd.DataFrame(index=c.index)
    f["last"] = c
    f["s20"] = c.rolling(20).mean(); f["s50"] = c.rolling(50).mean()
    f["s200"] = c.rolling(200).mean()
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    f["atr"] = atr
    # RSI(14), Wilder
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    # ADX(14)
    up = h.diff(); dn = -l.diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=c.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=c.index)
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    f["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    # MACD histogram
    macd_line = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd_hist"] = macd_line - macd_line.ewm(span=9, adjust=False).mean()
    f["ret5"] = c / c.shift(5) - 1
    f["ret20"] = c / c.shift(20) - 1
    f["ret50"] = c / c.shift(50) - 1
    spy_al = spy.reindex(c.index).ffill()
    f["rs_spy"] = (c / c.shift(63) - 1) - (spy_al / spy_al.shift(63) - 1)
    if sec is not None:
        sec_al = sec.reindex(c.index).ffill()
        f["rs_sec"] = (c / c.shift(21) - 1) - (sec_al / sec_al.shift(21) - 1)
    else:
        f["rs_sec"] = np.nan
    f["vol_ratio"] = v / v.rolling(20).mean()
    f["dist_high"] = c / c.rolling(252, min_periods=1).max() - 1
    f["high20"] = c.rolling(20).max(); f["low10"] = c.rolling(10).min()
    f["avg_dollar_vol"] = (c * v).rolling(20).mean()
    f["above20"] = c > f["s20"]; f["above50"] = c > f["s50"]
    f["above200"] = c > f["s200"]
    f["atr_above_20dma"] = (f["last"] - f["s20"]) / atr
    return f


def _hist_score(feat: pd.DataFrame, i: int, spy_al: pd.Series,
                spy200: pd.Series, profile) -> tuple[float, str, str, dict]:
    """Point-in-time Swing Setup Score at bar i, computed by the SHARED live
    scorer (swing_scanner.score_features) on precomputed features — so the
    backtested score CANNOT diverge from the live score. Returns
    (score, setup, regime, comps). The market-regime component is approximated
    from SPY's own trend (allowed/reduced); VIX/multi-index bias and real-time
    catalysts aren't reconstructable historically, so catalyst stays neutral."""
    row = feat.iloc[i].to_dict()
    if pd.isna(row.get("atr")):
        return 0.0, "n/a", "n/a", {}
    setup, chase = sc.classify_setup(row)
    lvl = sc._structural_levels(row, profile)
    perm = ("allowed" if (not np.isnan(spy200.iloc[i]) and spy_al.iloc[i] > spy200.iloc[i])
            else "reduced")
    regime = "bull" if perm == "allowed" else "bear"
    score, comp, _pen, _notes, _dir = sc.score_features(
        row, setup, chase, lvl, "long", long_permission=perm,
        profile=profile, fresh=True, catalyst=None)
    last = row["last"]
    ext, rs_raw = row["atr_above_20dma"], row["rs_spy"]
    comp = dict(comp)
    comp.update({"rs_raw": 0.0 if np.isnan(rs_raw) else float(rs_raw),
                 "ext": 0.0 if np.isnan(ext) else float(ext),
                 "atr_pct": float(row["atr"] / last) if last else float("nan")})
    return float(score), setup, regime, comp


def backtest_full_score(df: pd.DataFrame, spy_close: pd.Series,
                        sector_close: pd.Series | None = None,
                        threshold: float = 65, cost: float = COST_PER_TRADE,
                        non_overlap: bool = True, profile=None,
                        atr_stop: float = ATR_STOP, atr_target: float = ATR_TARGET,
                        grace_days: int = 0,
                        feat: pd.DataFrame | None = None,
                        spy200: pd.Series | None = None,
                        entry_lo=None, entry_hi=None,
                        entry_filter=None, trail_atr: float | None = None,
                        max_hold: int | None = None,
                        pessimistic: bool = False) -> list[dict]:
    """atr_stop / atr_target: ATR multiples for the bracket.
    grace_days: don't honor the stop for the first N bars after entry (let the
      trade breathe) — targets still fire. `feat`/`spy200` can be passed in
      precomputed so a sweep doesn't recompute the O(n) feature frame per combo.
    entry_lo/entry_hi: only record trades whose ENTRY date falls in [lo, hi]
      (for out-of-sample splits). Features/scoring still use full history up to
      each bar (no look-ahead is introduced).
    entry_filter: optional callable(feat_row) -> bool, an EXTRA gate on top of
      the score/setup gate (for testing candidate edge signals in edge_lab).
    trail_atr: if set, ratchet the stop up to (running high − trail_atr×ATR);
      the ratchet uses PRIOR bars' highs only (checked after the exit test) so
      no intrabar look-ahead is introduced. Never lowers the stop.
    max_hold: override MAX_HOLD time-stop (trading days)."""
    profile = profile or scfg.SWING_PROFILES["balanced_swing"]
    c, o, h, l = df["Close"], df["Open"], df["High"], df["Low"]
    v = df.get("Volume", pd.Series(index=c.index, dtype=float))
    spy_al = spy_close.reindex(df.index).ffill()
    if spy200 is None:
        spy200 = spy_al.rolling(200).mean()
    if feat is None:
        feat = _feature_frame(c, h, l, v, spy_al, sector_close)
    atr_s = feat["atr"]
    # median atr% across the series -> volatility regime split
    med_atr_pct = float((atr_s / c).rolling(20).mean().median())

    trades, i = [], 210
    while i < len(df) - 2:
        score, setup, regime, comps = _hist_score(feat, i, spy_al, spy200, profile)
        if score < threshold or setup in ("breakdown",) or np.isnan(atr_s.iloc[i]):
            i += 1; continue
        if entry_filter is not None and not entry_filter(feat.iloc[i]):
            i += 1; continue
        ei = i + 1
        edate = df.index[ei]
        if (entry_lo is not None and edate < entry_lo) or \
           (entry_hi is not None and edate > entry_hi):
            i += 1; continue
        entry = float(o.iloc[ei]); atr0 = float(atr_s.iloc[i])
        if atr0 <= 0:
            i += 1; continue
        mh = max_hold or MAX_HOLD
        stop = entry - atr_stop * atr0; target = entry + atr_target * atr0
        peak_h = entry
        exit_i = exit_px = reason = None
        for j in range(ei, min(ei + mh, len(df))):
            in_grace = (j - ei) < grace_days
            # exit test uses the stop level established by PRIOR bars (no
            # intrabar look-ahead); the trailing ratchet below runs AFTER.
            # pessimistic: a bar that OPENS below the stop gaps through it and
            # fills at the open (worse than the stop) — realistic worst case.
            if not in_grace and pessimistic and float(o.iloc[j]) <= stop:
                exit_i, exit_px, reason = j, float(o.iloc[j]), "stop_gap"; break
            if not in_grace and float(l.iloc[j]) <= stop:
                exit_i, exit_px, reason = j, stop, "stop"; break
            if float(h.iloc[j]) >= target:
                exit_i, exit_px, reason = j, target, "target"; break
            if trail_atr is not None:
                peak_h = max(peak_h, float(h.iloc[j]))
                stop = max(stop, peak_h - trail_atr * atr0)
        if exit_i is None:
            exit_i = min(ei + mh, len(df) - 1)
            exit_px = float(c.iloc[exit_i]); reason = "time"
        ret = (exit_px / entry - 1) - cost
        mkt = float(spy_al.iloc[exit_i] / spy_al.iloc[ei] - 1) \
            if spy_al.iloc[ei] > 0 else np.nan
        trades.append({
            "ret": ret, "mkt": mkt, "alpha": ret - mkt,
            "score": score, "bucket": "75+" if score >= 75 else "65-74",
            "setup": setup, "regime": regime, "hold": exit_i - ei, "reason": reason,
            "vol_regime": "high_vol" if comps["atr_pct"] > med_atr_pct else "low_vol",
            "rs_bucket": ("rs_strong" if comps["rs_raw"] > 0.05 else
                          "rs_weak" if comps["rs_raw"] < -0.02 else "rs_neutral"),
            "chase": comps["ext"] > 2.0,
            "hold_bucket": ("≤5d" if exit_i - ei <= 5 else
                            "6-10d" if exit_i - ei <= 10 else ">10d"),
            "comps": comps,
        })
        i = exit_i + 1 if non_overlap else i + 1
    return trades


def _grouped(trades, key):
    out = {}
    for t in trades:
        out.setdefault(t[key], []).append(t)
    return out


def run_full_score(syms: list[str], cost: float = COST_PER_TRADE,
                   total_days: int | None = None) -> int:
    # Download names + SPY + the sector ETFs they map to, so the sector
    # component of the score is REAL (not a 0.5 placeholder).
    sec_etfs = {sc.SECTOR_FOR[s] for s in syms if s in sc.SECTOR_FOR}
    raw = _download(sorted(set(syms) | {"SPY"} | sec_etfs))
    spy = _frame(raw, "SPY")
    if spy is None:
        print("ERROR: no SPY data.", file=sys.stderr); return 1
    sec_close = {}
    for e in sec_etfs:
        ef = _frame(raw, e)
        if ef is not None:
            sec_close[e] = ef["Close"]
    all_t, span_days, bh, per_name = [], 0, [], {}
    print("=" * 64)
    print(f"  FULL SWING SETUP SCORE BACKTEST (score ≥65, no look-ahead, "
          f"cost {cost:.2%})")
    print("=" * 64)
    for s in syms:
        df = _frame(raw, s)
        if df is None:
            continue
        sec = sec_close.get(sc.SECTOR_FOR.get(s))
        tr = backtest_full_score(df, spy["Close"], sector_close=sec, cost=cost)
        per_name[s] = tr
        all_t += tr
        span_days = max(span_days, len(df))
        h = buy_hold(df)
        if not np.isnan(h["cagr"]):
            bh.append(h["cagr"])
    if not all_t:
        print("  no trades triggered."); return 0
    a = stats(all_t)
    rets = np.array([t["ret"] for t in all_t])
    downside = rets[rets < 0].std() or np.nan
    avg_hold = float(np.mean([t["hold"] for t in all_t]))
    sortino = rets.mean() / downside * np.sqrt(252 / avg_hold) if downside else float("nan")
    years = max(span_days, 1) / 252
    exposure = sum(t["hold"] for t in all_t) / (span_days * len(syms)) if span_days else 0
    tgt = np.mean([t["reason"] == "target" for t in all_t])
    stp = np.mean([t["reason"] == "stop" for t in all_t])
    print(f"  POOLED: n={a['n']} win={a['win_rate']:.0%} exp={a['expectancy']:+.2%} "
          f"PF={a['profit_factor']:.2f} maxDD={a['max_dd']:.1%} "
          f"Sharpe={a['sharpe']:.2f} Sortino={sortino:.2f}")
    print(f"  avg win {a['avg_win']:+.2%} | avg loss {a['avg_loss']:+.2%} | "
          f"avg hold {avg_hold:.1f}d | exposure {exposure:.0%} | "
          f"~{a['n']/years/len(syms):.0f} trades/yr/name")
    print(f"  target-hit {tgt:.0%} | stop-hit {stp:.0%}")
    # Survivorship-robust read: alpha vs market over matched windows.
    bh_cagr = float(np.mean(bh)) if bh else float("nan")
    print(f"  >> ALPHA vs SPY (matched windows): {a['alpha']:+.2%}/trade  "
          f"|  universe buy&hold: {bh_cagr:+.1%} CAGR")

    def _bygroup(label, key):
        print(f"  By {label}:")
        items = _grouped(all_t, key)
        for b in sorted(items, key=lambda k: -stats(items[k])["expectancy"]):
            st = stats(items[b])
            print(f"    {str(b):<12} n={st['n']:>4} win={st['win_rate']:.0%} "
                  f"exp={st['expectancy']:+.2%} PF={st['profit_factor']:.2f}")

    _bygroup("score bucket", "bucket")
    _bygroup("setup type", "setup")
    _bygroup("market regime", "regime")
    _bygroup("volatility regime", "vol_regime")
    _bygroup("relative strength", "rs_bucket")
    _bygroup("chase flag", "chase")
    _bygroup("holding period", "hold_bucket")

    # Edge verdict is now ALPHA-based, not raw return — raw return is dominated
    # by survivorship (these names mostly went up regardless of the rule).
    edge = ("REAL (beats market timing-matched)" if a["alpha"] > 0
            else "NOT PROVEN (no alpha over market)")
    noisy = "  (small sample — noisy)" if a["n"] < 100 else ""
    b75 = stats(_grouped(all_t, "bucket").get("75+", []))
    b65 = stats(_grouped(all_t, "bucket").get("65-74", []))
    disc = ("75+ outperforms 65-74 ✓" if b75.get("alpha", -9) > b65.get("alpha", 9)
            else "75+ does NOT beat 65-74 on alpha — score needs calibration")
    print(f"\n  Edge: {edge}{noisy}. Discrimination: {disc}.")
    print(f"  ⚠ Survivorship: every name is still listed; fully-delisted "
          f"failures are absent, so this is a CEILING on the real edge, not the "
          f"real edge. Technical-only (no point-in-time catalyst history).")
    rp = save_regime_alpha(all_t); np_ = save_name_alpha(per_name)
    print(f"  Refreshed empirical files → {rp.name}, {np_.name} "
          f"(market_bias + scanner read these on their next run).")
    return 0


def _combo_stats(trades: list[dict]) -> dict:
    """Per-combo summary for the stop/hold sweep."""
    s = stats(trades)
    if not s["n"]:
        return s
    holds = np.array([t["hold"] for t in trades])
    s["stop_pct"] = float(np.mean([t["reason"] == "stop" for t in trades]))
    s["tgt_pct"] = float(np.mean([t["reason"] == "target" for t in trades]))
    s["avg_hold"] = float(holds.mean())
    s["pct_le5"] = float(np.mean(holds <= 5))
    s["pct_gt10"] = float(np.mean(holds > 10))
    return s


def run_sweep(syms: list[str], atr_stops=(1.5, 2.0, 2.5),
              graces=(0, 3, 5), cost: float = COST_PER_TRADE) -> int:
    """Sweep initial-stop width × grace window. The feature frame is computed
    ONCE per symbol and reused across all combos (only the exit simulation
    re-runs), so the whole grid costs barely more than one full backtest.
    Judges combos on ALPHA vs market (survivorship-robust), not raw return."""
    sec_etfs = {sc.SECTOR_FOR[s] for s in syms if s in sc.SECTOR_FOR}
    raw = _download(sorted(set(syms) | {"SPY"} | sec_etfs))
    spy = _frame(raw, "SPY")
    if spy is None:
        print("ERROR: no SPY data.", file=sys.stderr); return 1
    sec_close = {e: _frame(raw, e)["Close"]
                 for e in sec_etfs if _frame(raw, e) is not None}

    # Precompute the (stop-independent) feature frame + spy200 once per symbol.
    prepared = []
    for s in syms:
        df = _frame(raw, s)
        if df is None:
            continue
        sec = sec_close.get(sc.SECTOR_FOR.get(s))
        spy_al = spy["Close"].reindex(df.index).ffill()
        spy200 = spy_al.rolling(200).mean()
        feat = _feature_frame(df["Close"], df["High"], df["Low"],
                              df.get("Volume", pd.Series(index=df.index, dtype=float)),
                              spy_al, sec)
        prepared.append((df, spy["Close"], feat, spy200))

    print("=" * 78)
    print(f"  STOP / HOLD SWEEP — {len(prepared)} names, target {ATR_TARGET}xATR, "
          f"{MAX_HOLD}d max hold, cost {cost:.2%}")
    print(f"  Judged on ALPHA vs SPY (matched windows), SPLIT BY ENTRY REGIME "
          f"(SPY vs 200dma).")
    print("=" * 78)
    print(f"  {'stop':>4} {'grace':>5} {'n':>5} {'ALPHA':>7}    "
          f"{'bull-α':>7} {'(n)':>6}    {'bear-α':>7} {'(n)':>6}   {'stop%':>6}")
    print("  " + "-" * 74)

    results = []
    for astop in atr_stops:
        for g in graces:
            all_t = []
            for df, spyc, feat, spy200 in prepared:
                all_t += backtest_full_score(df, spyc, atr_stop=astop, grace_days=g,
                                             cost=cost, feat=feat, spy200=spy200)
            st = _combo_stats(all_t)
            if not st["n"]:
                continue
            bull = _combo_stats([t for t in all_t if t["regime"] == "bull"])
            bear = _combo_stats([t for t in all_t if t["regime"] == "bear"])
            results.append((astop, g, st, bull, bear))
            tag = "  ← baseline" if (astop == 1.5 and g == 0) else ""
            print(f"  {astop:>4.1f} {g:>5d} {st['n']:>5} {st['alpha']:>+6.2%}    "
                  f"{bull.get('alpha', float('nan')):>+6.2%} {bull.get('n', 0):>6}    "
                  f"{bear.get('alpha', float('nan')):>+6.2%} {bear.get('n', 0):>6}   "
                  f"{st['stop_pct']:>5.0%}{tag}")

    if results:
        # Find the regime-OPTIMAL setting separately — the whole point is that
        # the best bull rule and the best bear rule may differ.
        best_overall = max(results, key=lambda r: r[2]["alpha"])
        best_bull = max(results, key=lambda r: r[3].get("alpha", -9))
        best_bear = max(results, key=lambda r: r[4].get("alpha", -9))
        print("  " + "-" * 74)
        print(f"  Best OVERALL : {best_overall[0]}xATR / grace {best_overall[1]} "
              f"→ {best_overall[2]['alpha']:+.2%}")
        print(f"  Best in BULL : {best_bull[0]}xATR / grace {best_bull[1]} "
              f"→ {best_bull[3]['alpha']:+.2%} bull")
        print(f"  Best in BEAR : {best_bear[0]}xATR / grace {best_bear[1]} "
              f"→ {best_bear[4]['alpha']:+.2%} bear")
        bear_ever_positive = max(r[4].get("alpha", -9) for r in results) > 0
        same_grace = best_bull[1] == best_bear[1]
        if not same_grace:
            print(f"  → VERDICT: bull wants grace {best_bull[1]}, bear wants grace "
                  f"{best_bear[1]} — they DISAGREE, so GATE grace by regime "
                  f"(more grace in bull, less/none in risk-off).")
        else:
            print(f"  → VERDICT: both regimes prefer grace {best_bull[1]}.")
        if not bear_ever_positive:
            print(f"  → Even the bear-optimal combo stays NEGATIVE on alpha — grace "
                  f"only makes bear LESS bad, never good. Best bear defense is still "
                  f"to not initiate (regime gate) rather than to manage exits.")
        bn = sum(r[4].get("n", 0) for r in results) / max(len(results), 1)
        print(f"  ⚠ Bear samples ~{bn:.0f}/combo — bear α is NOISY (this 8yr window "
              f"is mostly bull). In-sample, survivorship ceiling. Confirm "
              f"out-of-sample before changing live levels.")
    return 0


def run_oos(syms: list[str], grace_set=(0, 3, 5), cost: float = COST_PER_TRADE) -> int:
    """Out-of-sample check: split history in half by calendar, and verify the
    bull-regime grace finding replicates in BOTH halves (not just the full
    sample). A finding that only shows up in one half is a curve-fit."""
    sec_etfs = {sc.SECTOR_FOR[s] for s in syms if s in sc.SECTOR_FOR}
    raw = _download(sorted(set(syms) | {"SPY"} | sec_etfs))
    spy = _frame(raw, "SPY")
    if spy is None:
        print("ERROR: no SPY data.", file=sys.stderr); return 1
    sec_close = {e: _frame(raw, e)["Close"]
                 for e in sec_etfs if _frame(raw, e) is not None}
    prepared, lo, hi = [], None, None
    for s in syms:
        df = _frame(raw, s)
        if df is None:
            continue
        sec = sec_close.get(sc.SECTOR_FOR.get(s))
        spy_al = spy["Close"].reindex(df.index).ffill()
        spy200 = spy_al.rolling(200).mean()
        feat = _feature_frame(df["Close"], df["High"], df["Low"],
                              df.get("Volume", pd.Series(index=df.index, dtype=float)),
                              spy_al, sec)
        prepared.append((df, spy["Close"], feat, spy200))
        lo = df.index[0] if lo is None else min(lo, df.index[0])
        hi = df.index[-1] if hi is None else max(hi, df.index[-1])
    mid = lo + (hi - lo) / 2
    halves = [("H1 " + lo.date().isoformat() + ".." + mid.date().isoformat(), lo, mid),
              ("H2 " + mid.date().isoformat() + ".." + hi.date().isoformat(), mid, hi)]

    print("=" * 70)
    print(f"  OUT-OF-SAMPLE CHECK — 1.5xATR, bull-regime alpha by grace, two halves")
    print(f"  Confirms the grace finding isn't a single-period artifact.")
    print("=" * 70)
    bull_by_half = {}
    for label, elo, ehi in halves:
        print(f"  {label}:")
        bulls = {}
        for g in grace_set:
            all_t = []
            for df, spyc, feat, spy200 in prepared:
                all_t += backtest_full_score(df, spyc, atr_stop=1.5, grace_days=g,
                                             cost=cost, feat=feat, spy200=spy200,
                                             entry_lo=elo, entry_hi=ehi)
            bull = _combo_stats([t for t in all_t if t["regime"] == "bull"])
            bulls[g] = bull
            print(f"    grace {g}: bull α {bull.get('alpha', float('nan')):>+6.2%} "
                  f"(n={bull.get('n', 0)})")
        bull_by_half[label] = bulls
    # Verdict: does more grace -> more bull alpha in BOTH halves?
    def monotone(b):
        xs = [b[g].get("alpha", float("nan")) for g in grace_set]
        return all(xs[i] <= xs[i + 1] + 1e-9 for i in range(len(xs) - 1))
    both_mono = all(monotone(b) for b in bull_by_half.values())
    both_help = all(b[grace_set[-1]].get("alpha", -9) > b[grace_set[0]].get("alpha", 9)
                    for b in bull_by_half.values())
    print("  " + "-" * 66)
    if both_help:
        print(f"  ✓ CONFIRMED: higher grace lifts bull alpha in BOTH halves"
              + ("" if not both_mono else " (monotonically)") + ". Out-of-sample.")
    else:
        print(f"  ✗ NOT CONFIRMED: the grace benefit does not hold in both halves "
              f"— likely a single-period artifact. Do NOT wire it live.")
    print(f"  ⚠ Halves are still survivorship-capped; bear too sparse to split.")
    return 0


def main() -> int:
    if "--oos" in sys.argv:
        args = [a for a in sys.argv[1:] if a != "--oos" and not a.startswith("--")]
        return run_oos(args or NEUTRAL_UNIVERSE)
    if "--sweep" in sys.argv:
        args = [a for a in sys.argv[1:] if a != "--sweep" and not a.startswith("--")]
        return run_sweep(args or NEUTRAL_UNIVERSE)
    if "--full" in sys.argv:
        cost = COST_PER_TRADE
        args = [a for a in sys.argv[1:] if a != "--full"]
        for a in list(args):
            if a.startswith("--cost="):
                cost = float(a.split("=")[1]); args.remove(a)
        syms = args or NEUTRAL_UNIVERSE
        return run_full_score(syms, cost=cost)
    syms = sys.argv[1:] or NEUTRAL_UNIVERSE
    raw = _download(sorted(set(syms) | {"SPY"}))
    spy = _frame(raw, "SPY")
    if spy is None:
        print("ERROR: no SPY data (rate limit?).", file=sys.stderr); return 1
    spy_close = spy["Close"]

    all_trades = []
    print("=" * 64)
    print("  SWING BACKTEST — 20d-breakout entry, 1.5xATR stop / 3xATR target")
    print(f"  next-bar entry · {COST_PER_TRADE:.2%} cost · {MAX_HOLD}d max hold")
    print("=" * 64)
    bh = []
    for s in syms:
        df = _frame(raw, s)
        if df is None:
            print(f"  {s}: insufficient data"); continue
        t = backtest_symbol(df, spy_close)
        all_trades += t
        st = stats(t)
        h = buy_hold(df)
        if not np.isnan(h["cagr"]):
            bh.append(h["cagr"])
        if st["n"]:
            print(f"  {s:<6} n={st['n']:>3}  win={st['win_rate']:>5.0%}  "
                  f"exp={st['expectancy']:>+6.2%}  α={st['alpha']:>+6.2%}  "
                  f"PF={st['profit_factor']:>4.2f}  B&H={h['cagr']:>+6.1%}")

    print("\n  POOLED:")
    a = stats(all_trades)
    if a["n"]:
        print(f"    trades {a['n']} | win {a['win_rate']:.0%} | "
              f"expectancy {a['expectancy']:+.2%}/trade | PF {a['profit_factor']:.2f}")
        print(f"    avg win {a['avg_win']:+.2%} | avg loss {a['avg_loss']:+.2%} | "
              f"maxDD {a['max_dd']:.1%} | Sharpe {a['sharpe']:.2f}")
        bh_cagr = float(np.mean(bh)) if bh else float("nan")
        print(f"    >> ALPHA vs SPY (matched windows): {a['alpha']:+.2%}/trade  "
              f"|  universe buy&hold: {bh_cagr:+.1%} CAGR")
        # regime split
        for reg in ("bull", "bear"):
            rt = [t for t in all_trades if t["regime"] == reg]
            rs = stats(rt)
            if rs["n"]:
                print(f"    [{reg}] n={rs['n']} win={rs['win_rate']:.0%} "
                      f"exp={rs['expectancy']:+.2%} α={rs['alpha']:+.2%} "
                      f"PF={rs['profit_factor']:.2f}")
        # Judge edge on ALPHA, not raw return (survivorship dominates raw return).
        edge = ("REAL (positive alpha vs market)" if a["alpha"] > 0
                else "NOT PROVEN (no alpha over market)")
        print(f"\n  Edge: {edge}. Raw per-trade return is inflated by "
              f"survivorship; alpha vs matched-window SPY is the honest read.")
        print(f"  ⚠ Fully-delisted failures aren't in this universe — treat as a "
              f"CEILING on the real edge. Evidence only, not a recommendation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
