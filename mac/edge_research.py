"""
edge_research.py — investigate the four remaining edge levers, then synthesize.

The engagement's honest verdict was: no TECHNICAL-ENTRY alpha (every breakout
filter collapses out-of-sample), and the system underperforms SPY. Four levers
were never falsified and are worth a rigorous look:

    exits     — deepen the one validated finding (grace). Sweep target, time-stop,
                trailing. Per-trade ALPHA + OOS halves, then the account curve.
    sizing    — conviction-weighted risk vs flat. Sizing cannot create alpha (it
                reweights the same signal); it can only lever it. Account curve.
    nontech   — the only unfalsified ALPHA frontier: the earnings calendar
                (post-earnings drift), a non-price signal. Per-trade alpha + OOS.
    regime    — bear is unprofitable; test stricter bull gating + sit-out-bear.
    synth     — combine whatever validated into ONE account-curve run vs SPY.

Every per-trade claim goes through the SAME gauntlet as the rest of the system:
alpha vs SPY over matched windows, split into two calendar halves, "robust" only
if it beats baseline AND is positive in BOTH halves with enough trades. Account
claims use portfolio_sim (one shared bankroll, real drawdown).

Honest scope: in-sample on a survivorship-capped universe; idealized fills.
Evidence, not a promise.

Run:  python3 edge_research.py {exits|sizing|nontech|regime|synth} [--fresh]
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import swing_backtest as bt
import swing_config as scfg
import swing_scanner as sc
import portfolio_sim as ps

PROFILE = scfg.SWING_PROFILES["balanced_swing"]
PREP_CACHE = Path("/tmp/edge_research_prep.pkl")
EARN_CACHE = Path.home() / ".earnings_cache.json"
ROBUST = 0.0005      # worst-half alpha must clear this (same bar as edge_lab)
MIN_N = 150          # below this a per-trade result is thin/noisy


# --------------------------------------------------------------------------- #
# Shared data prep — download + feature frames ONCE, pickled across subcommands
# --------------------------------------------------------------------------- #
def prepare(syms, fresh=False):
    # PREP_CACHE is a self-generated, single-process scratch cache (this script
    # writes and reads it; data is downloaded by us, never user-supplied), so
    # pickle is safe here. Delete it or pass --fresh to rebuild.
    if PREP_CACHE.exists() and not fresh:
        with open(PREP_CACHE, "rb") as f:
            return pickle.load(f)
    sec_etfs = {sc.SECTOR_FOR[s] for s in syms if s in sc.SECTOR_FOR}
    raw = bt._download(sorted(set(syms) | {"SPY"} | sec_etfs))
    spy = bt._frame(raw, "SPY")
    if spy is None:
        raise SystemExit("no SPY data")
    sec_close = {e: bt._frame(raw, e)["Close"]
                 for e in sec_etfs if bt._frame(raw, e) is not None}
    prepared, lo, hi = {}, None, None
    for s in syms:
        df = bt._frame(raw, s)
        if df is None:
            continue
        sec = sec_close.get(sc.SECTOR_FOR.get(s))
        spy_al = spy["Close"].reindex(df.index).ffill()
        spy200 = spy_al.rolling(200).mean()
        v = df.get("Volume", pd.Series(index=df.index, dtype=float))
        feat = bt._feature_frame(df["Close"], df["High"], df["Low"], v, spy_al, sec)
        # SPY 200dma slope (rising = healthier bull) — a stricter regime gate.
        feat["spy200_up"] = (spy200.diff(20) > 0).reindex(feat.index).fillna(False)
        prepared[s] = {"df": df, "feat": feat, "spy200": spy200}
        lo = df.index[0] if lo is None else min(lo, df.index[0])
        hi = df.index[-1] if hi is None else max(hi, df.index[-1])
    bundle = (prepared, spy["Close"], lo, hi)
    with open(PREP_CACHE, "wb") as f:
        pickle.dump(bundle, f)
    return bundle


# --------------------------------------------------------------------------- #
# Per-trade alpha helpers (reuse the engine; frames already precomputed)
# --------------------------------------------------------------------------- #
def _pooled(prepared, spyc, *, elo=None, ehi=None, **kw):
    trades = []
    for p in prepared.values():
        trades += bt.backtest_full_score(
            p["df"], spyc, feat=p["feat"], spy200=p["spy200"],
            entry_lo=elo, entry_hi=ehi, **kw)
    return trades


def _alpha_oos(prepared, spyc, lo, hi, **kw):
    """Returns (full_alpha, n, h1, h2, worst)."""
    mid = lo + (hi - lo) / 2
    full, n = bt._mean_alpha(_pooled(prepared, spyc, **kw))
    h1, _ = bt._mean_alpha(_pooled(prepared, spyc, elo=lo, ehi=mid, **kw))
    h2, _ = bt._mean_alpha(_pooled(prepared, spyc, elo=mid, ehi=hi, **kw))
    return full, n, h1, h2, min(h1, h2)


def _verdict(full, n, h1, h2, worst, base_worst):
    if n < MIN_N:
        return f"thin (n<{MIN_N})"
    if worst > ROBUST and worst > base_worst and h1 > 0 and h2 > 0:
        return "✓ ROBUST"
    if full > 0:
        return "in-sample only"
    return "no edge"


def _alpha_table(prepared, spyc, lo, hi, configs, header):
    """configs: list of (label, kwargs). Prints alpha/OOS table; returns rows."""
    print("=" * 84)
    print(f"  {header}")
    print(f"  ROBUST = worst-half alpha > {ROBUST:+.2%}, both halves > 0, n≥{MIN_N}")
    print("=" * 84)
    print(f"  {'config':<34}{'n':>6}{'alpha':>8}{'H1':>8}{'H2':>8}{'worst':>8}  verdict")
    print("  " + "-" * 80)
    rows = []
    for label, kw in configs:
        full, n, h1, h2, worst = _alpha_oos(prepared, spyc, lo, hi, **kw)
        rows.append((label, n, full, h1, h2, worst, kw))
    base_worst = rows[0][5]
    for label, n, full, h1, h2, worst, kw in rows:
        v = "— baseline —" if label == rows[0][0] else _verdict(full, n, h1, h2, worst, base_worst)
        print(f"  {label:<34}{n:>6}{full:>+7.2%}{h1:>+7.2%}{h2:>+7.2%}{worst:>+7.2%}  {v}")
    print("  " + "-" * 80)
    return rows


# --------------------------------------------------------------------------- #
# Earnings calendar (non-technical signal) — cached, no-look-ahead proximity
# --------------------------------------------------------------------------- #
def _load_earnings(syms, fresh=False):
    cache = {}
    if EARN_CACHE.exists() and not fresh:
        cache = json.loads(EARN_CACHE.read_text())
    changed = False
    import yfinance as yf
    for s in syms:
        if s in cache:
            continue
        try:
            ed = yf.Ticker(s).get_earnings_dates(limit=80)
            dates = [d.isoformat() for d in ed.index] if ed is not None else []
        except Exception:
            dates = []
        cache[s] = dates
        changed = True
    if changed:
        EARN_CACHE.write_text(json.dumps(cache))
    return cache


def _earnings_cols(idx, iso_dates):
    """days_since_earn (past earnings only) + days_to_earn (next scheduled).
    days_since uses only past dates (no look-ahead). days_to uses the next
    scheduled date, which real calendars announce weeks ahead — acceptable for
    a swing horizon; flagged in the writeup."""
    ed = sorted({pd.Timestamp(x).tz_localize(None).normalize() for x in iso_dates})
    eds = np.array([d.value for d in ed]) if ed else np.array([])
    since = np.full(len(idx), np.nan)
    to = np.full(len(idx), np.nan)
    if len(eds):
        for k, d in enumerate(idx):
            dv = pd.Timestamp(d).normalize().value
            pos = np.searchsorted(eds, dv, side="right")  # # earnings <= d
            if pos > 0:
                since[k] = (dv - eds[pos - 1]) / 8.64e13   # ns -> days
            if pos < len(eds):
                to[k] = (eds[pos] - dv) / 8.64e13
    return pd.Series(since, index=idx), pd.Series(to, index=idx)


def _inject_earnings(prepared, fresh=False):
    cache = _load_earnings(list(prepared), fresh=fresh)
    covered = 0
    for s, p in prepared.items():
        dates = cache.get(s, [])
        since, to = _earnings_cols(p["feat"].index, dates)
        p["feat"]["days_since_earn"] = since
        p["feat"]["days_to_earn"] = to
        if since.notna().any():
            covered += 1
    return covered


# --------------------------------------------------------------------------- #
# Account-curve helper (portfolio_sim)
# --------------------------------------------------------------------------- #
def _sim(prepared, spyc, tradeable, **kw):
    data = {s: p["df"] for s, p in prepared.items()}
    return ps.simulate(data, spyc, start_capital=10_000.0, profile=PROFILE,
                       tradeable=tradeable, **kw)


# --------------------------------------------------------------------------- #
# LEVER 1 — exits
# --------------------------------------------------------------------------- #
def lever_exits(prepared, spyc, lo, hi):
    configs = [
        ("baseline (g0 stop1.5 tgt3 h20)", {}),
        ("grace5 (live)", {"grace_days": 5}),
        ("grace5 + target2", {"grace_days": 5, "atr_target": 2.0}),
        ("grace5 + target4", {"grace_days": 5, "atr_target": 4.0}),
        ("grace5 + target6", {"grace_days": 5, "atr_target": 6.0}),
        ("grace5 + maxhold30", {"grace_days": 5, "max_hold": 30}),
        ("grace5 + maxhold40", {"grace_days": 5, "max_hold": 40}),
        ("trail3 (tgt off, g5)", {"grace_days": 5, "trail_atr": 3.0, "atr_target": 20.0}),
        ("trail2 (tgt off, g5)", {"grace_days": 5, "trail_atr": 2.0, "atr_target": 20.0}),
        ("trail3 + maxhold40 g5", {"grace_days": 5, "trail_atr": 3.0,
                                   "atr_target": 20.0, "max_hold": 40}),
    ]
    rows = _alpha_table(prepared, spyc, lo, hi, configs,
                        "LEVER 1 — EXITS (per-trade alpha vs SPY)")
    # account curve: baseline grace5 vs the best robust exit config
    tradeable = list(prepared)
    robust = [r for r in rows[1:] if r[1] >= MIN_N and r[5] > ROBUST
              and r[5] > rows[0][5] and r[3] > 0 and r[4] > 0]
    best = max(robust, key=lambda r: r[5]) if robust else rows[1]  # else grace5
    print(f"\n  Account curve — grace5 baseline vs '{best[0]}':")
    g5 = _sim(prepared, spyc, tradeable, grace_days=5)
    best_kw = {**best[6]}
    best_kw.setdefault("grace_days", 5)
    bestsim = _sim(prepared, spyc, tradeable, **best_kw)
    print(ps.format_result(g5, "(grace5)"))
    print(ps.format_result(bestsim, f"({best[0]})"))
    print(f"\n  → Exits takeaway: {'a robust exit improvement exists' if robust else 'grace5 remains the best validated exit; no target/time/trail variant beats it out-of-sample'}.")


# --------------------------------------------------------------------------- #
# LEVER 2 — sizing
# --------------------------------------------------------------------------- #
def _conviction_size(score=None, base=0.0, **k):
    if score is None:
        return base
    mult = 1.0 + max(0.0, min(1.0, (score - 65) / 20.0))   # 65->1x, 85+->2x
    return base * mult


def lever_sizing(prepared, spyc, lo, hi):
    print("=" * 84)
    print("  LEVER 2 — POSITION SIZING (account curve; sizing levers, can't create alpha)")
    print("=" * 84)
    print("  NOTE: risk-based sizing already vol-targets (shares = risk$/(stop dist),")
    print("  and stop dist = atr_stop×ATR), so dollar risk per trade is already")
    print("  volatility-normalized. The open lever is CONVICTION (more risk on higher")
    print("  scores). Sizing reweights the SAME signal — it can lift raw return and")
    print("  vol together, but cannot manufacture alpha the signal doesn't have.\n")
    tradeable = list(prepared)
    flat = _sim(prepared, spyc, tradeable, grace_days=5)
    conv = _sim(prepared, spyc, tradeable, grace_days=5, size_fn=_conviction_size)
    print(ps.format_result(flat, "(flat risk, grace5)"))
    print(ps.format_result(conv, "(conviction-weighted, grace5)"))
    dlt_a = conv.alpha_cagr - flat.alpha_cagr
    print(f"\n  → Sizing takeaway: conviction sizing moved alpha by {dlt_a:+.1%}/yr "
          f"and Sharpe {flat.sharpe:.2f}→{conv.sharpe:.2f}. "
          f"{'Sharpe held/improved — useful.' if conv.sharpe >= flat.sharpe else 'It levered return AND risk without improving risk-adjusted return — that is leverage, not edge.'}")


# --------------------------------------------------------------------------- #
# LEVER 3 — non-technical (earnings calendar)
# --------------------------------------------------------------------------- #
def _f_pead(r):              # post-earnings drift: reported in last 10 days
    v = r.get("days_since_earn"); return (not np.isnan(v)) and 0 <= v <= 10

def _f_pead_up(r):           # drift + positive short momentum (ride the gap)
    v = r.get("days_since_earn"); m = r.get("ret5")
    return (not np.isnan(v)) and 0 <= v <= 10 and (not np.isnan(m)) and m > 0

def _f_no_imminent(r):       # avoid pre-earnings binary risk (>10d to next)
    v = r.get("days_to_earn"); return np.isnan(v) or v > 10

def _f_pre_earn(r):          # the opposite: enter INTO earnings (drift anticipation)
    v = r.get("days_to_earn"); return (not np.isnan(v)) and 0 < v <= 7


# --- earnings SURPRISE proxy: the price reaction on the report day stands in for
# the (unavailable, paywalled) actual-vs-estimate surprise. A big up-reaction =
# positive surprise; the academic PEAD effect drifts in the surprise direction. -
SURPRISE_RET = 0.04          # ±4% report-day move = a "surprise" proxy


def _inject_earnings_surprise(prepared, fresh=False):
    """Add days_since_pos_surprise / days_since_neg_surprise columns: trading
    days since the most recent earnings whose report-day price reaction exceeded
    ±SURPRISE_RET. Report-day return uses only that day's close vs the prior
    close (no look-ahead). Reaction is sampled on the first trading day on/after
    each earnings date (earnings often print after the close)."""
    cache = _load_earnings(list(prepared), fresh=fresh)
    covered = 0
    for s, p in prepared.items():
        c = p["df"]["Close"]
        ret1 = c.pct_change()
        idx = c.index
        ed = sorted({pd.Timestamp(x).tz_localize(None).normalize()
                     for x in cache.get(s, [])})
        pos, neg = [], []
        for e in ed:
            loc = idx.searchsorted(e)
            for j in (loc, loc + 1):                 # report day or the next bar
                if 0 <= j < len(idx) and not np.isnan(ret1.iloc[j]):
                    if ret1.iloc[j] >= SURPRISE_RET:
                        pos.append(idx[j]); break
                    if ret1.iloc[j] <= -SURPRISE_RET:
                        neg.append(idx[j]); break
        for col, dates in (("days_since_pos_surprise", pos),
                           ("days_since_neg_surprise", neg)):
            arr = np.array(sorted(d.value for d in dates))
            since = np.full(len(idx), np.nan)
            if len(arr):
                for k, d in enumerate(idx):
                    dv = pd.Timestamp(d).normalize().value
                    q = np.searchsorted(arr, dv, side="right")
                    if q > 0:
                        since[k] = (dv - arr[q - 1]) / 8.64e13
            p["feat"][col] = pd.Series(since, index=idx)
        if pos or neg:
            covered += 1
    return covered


def _f_pos_surprise_drift(r):    # PEAD: ride a positive earnings surprise
    v = r.get("days_since_pos_surprise"); return (not np.isnan(v)) and 0 <= v <= 10

def _f_pos_surprise_15d(r):      # slower drift window
    v = r.get("days_since_pos_surprise"); return (not np.isnan(v)) and 0 <= v <= 15

def _f_avoid_neg_surprise(r):    # steer clear of recent negative surprises
    v = r.get("days_since_neg_surprise"); return np.isnan(v) or v > 20


def lever_nontech(prepared, spyc, lo, hi, fresh=False):
    covered = _inject_earnings(prepared, fresh=fresh)
    cov_s = _inject_earnings_surprise(prepared, fresh=fresh)
    print(f"  (earnings calendar {covered}/{len(prepared)}; surprise proxy "
          f"{cov_s}/{len(prepared)} names)\n")
    configs = [
        ("baseline (no earnings gate)", {}),
        ("post-earn drift ≤10d", {"entry_filter": _f_pead}),
        ("post-earn drift + up mom", {"entry_filter": _f_pead_up}),
        ("avoid imminent earnings", {"entry_filter": _f_no_imminent}),
        ("pre-earnings ≤7d", {"entry_filter": _f_pre_earn}),
        ("POS-surprise drift ≤10d", {"entry_filter": _f_pos_surprise_drift}),
        ("POS-surprise drift ≤15d", {"entry_filter": _f_pos_surprise_15d}),
        ("avoid recent NEG surprise", {"entry_filter": _f_avoid_neg_surprise}),
    ]
    rows = _alpha_table(prepared, spyc, lo, hi, configs,
                        "LEVER 3 — NON-TECHNICAL: EARNINGS CALENDAR (per-trade alpha)")
    robust = [r for r in rows[1:] if r[1] >= MIN_N and r[5] > ROBUST
              and r[5] > rows[0][5] and r[3] > 0 and r[4] > 0]
    if robust:
        b = max(robust, key=lambda r: r[5])
        print(f"\n  → Non-technical takeaway: '{b[0]}' shows ROBUST OOS alpha "
              f"(worst-half {b[5]:+.2%}). The earnings calendar adds information "
              f"price did not. Promote to a score component and re-validate live.")
    else:
        print("\n  → Non-technical takeaway: the earnings calendar did NOT produce "
              "robust OOS alpha on this universe. Note thin n for narrow windows; "
              "treat as inconclusive rather than disproven where n<150.")


# --------------------------------------------------------------------------- #
# LEVER 4 — regime
# --------------------------------------------------------------------------- #
def _f_spy200_up(r):
    return bool(r.get("spy200_up"))


def _sitout_bear(score=None, base=0.0, regime=None, **k):
    return 0.0 if regime == "bear" else base


def lever_regime(prepared, spyc, lo, hi):
    configs = [
        ("baseline", {}),
        ("SPY 200dma rising (strict bull)", {"entry_filter": _f_spy200_up}),
        ("SPY 200dma rising + grace5", {"entry_filter": _f_spy200_up, "grace_days": 5}),
    ]
    _alpha_table(prepared, spyc, lo, hi, configs,
                 "LEVER 4 — REGIME TIMING (per-trade alpha)")
    print("\n  Account curve — grace5 vs grace5 + sit-out-bear (size 0 in bear):")
    tradeable = list(prepared)
    g5 = _sim(prepared, spyc, tradeable, grace_days=5)
    sit = _sim(prepared, spyc, tradeable, grace_days=5, size_fn=_sitout_bear)
    print(ps.format_result(g5, "(grace5)"))
    print(ps.format_result(sit, "(grace5 + sit-out-bear)"))
    print(f"\n  → Regime takeaway: sit-out-bear moved alpha {g5.alpha_cagr:+.1%} → "
          f"{sit.alpha_cagr:+.1%}/yr, maxDD {g5.max_dd:.1%} → {sit.max_dd:.1%}. "
          "market_bias already blocks risk-off longs live, so this mostly confirms "
          "'don't trade bear' rather than revealing new edge.")


# --------------------------------------------------------------------------- #
# LEVER 5 — synthesis
# --------------------------------------------------------------------------- #
def lever_synth(prepared, spyc, lo, hi, fresh=False):
    tradeable = list(prepared)
    print("=" * 84)
    print("  SYNTHESIS — combine validated levers into one account curve vs SPY")
    print("=" * 84)
    # What validated: trailing stop (strong), conviction sizing (modest Sharpe).
    # Earnings + regime did NOT, so they are excluded. Layer the survivors onto
    # the grace5 spine and compare to the pre-review and current-live baselines.
    runs = [
        ("grace0 (pre-review)", _sim(prepared, spyc, tradeable, grace_days=0)),
        ("grace5 (current live)", _sim(prepared, spyc, tradeable, grace_days=5)),
        ("grace5 + trail2 (best exit)",
         _sim(prepared, spyc, tradeable, grace_days=5, trail_atr=2.0, atr_target=20.0)),
        ("grace5 + trail2 + conviction (ALL validated)",
         _sim(prepared, spyc, tradeable, grace_days=5, trail_atr=2.0,
              atr_target=20.0, size_fn=_conviction_size)),
    ]
    for lbl, r in runs:
        print(ps.format_result(r, f"({lbl})"))
        print()
    spy_cagr = runs[1][1].spy_cagr
    best = max(runs, key=lambda x: x[1].sharpe)
    print(f"  SPY buy&hold over the same window: CAGR {spy_cagr:+.1%}")
    print(f"  Best by Sharpe: '{best[0]}' — Sharpe {best[1].sharpe:.2f}, "
          f"CAGR {best[1].cagr:+.1%}, alpha {best[1].alpha_cagr:+.1%}/yr.")
    print("  ⚠ In-sample, survivorship-capped, idealized fills. Evidence, not a promise.")


# --------------------------------------------------------------------------- #
def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fresh = "--fresh" in sys.argv
    cmd = args[0] if args else "all"
    syms = bt.NEUTRAL_UNIVERSE
    prepared, spyc, lo, hi = prepare(syms, fresh=fresh)
    print(f"# {len(prepared)} names, {lo.date()} → {hi.date()} "
          f"({(hi - lo).days / 365.25:.1f}y), profile={PROFILE.name}\n")
    if cmd == "exits":
        lever_exits(prepared, spyc, lo, hi)
    elif cmd == "sizing":
        lever_sizing(prepared, spyc, lo, hi)
    elif cmd == "nontech":
        lever_nontech(prepared, spyc, lo, hi, fresh=fresh)
    elif cmd == "regime":
        lever_regime(prepared, spyc, lo, hi)
    elif cmd == "synth":
        lever_synth(prepared, spyc, lo, hi, fresh=fresh)
    else:
        print("usage: edge_research.py {exits|sizing|nontech|regime|synth} [--fresh]")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
