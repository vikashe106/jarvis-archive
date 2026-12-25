"""
Edge lab — systematically hunt for a real entry edge.

The infrastructure is strong but the base rule's alpha over market is ~0. This
harness tests candidate entry FILTERS (extra gates on top of the score≥65 /
setup gate) through the SAME survivorship-honest gauntlet as everything else:
  - alpha vs SPY over matched holding windows (not raw return)
  - split out-of-sample into two calendar halves
  - a candidate "passes" only if it beats the baseline AND is positive in BOTH
    halves (robust), with enough trades to not be noise.

Candidates are grounded in what the backtest already revealed:
  - >10d holds win, ≤5d lose            -> favor setups that tend to run
  - chasing relative strength underperformed -> test rs-neutral, anti-chase
  - the 1.5xATR stop whipsaws            -> favor tight bases / low extension
Run: python3 edge_lab.py [TICKER ...]
"""

from __future__ import annotations

import sys

import numpy as np

import swing_backtest as bt
import swing_scanner as sc

MIN_TRADES = 150          # below this a candidate is "thin" (noisy)
ROBUST_MARGIN = 0.0005    # worst-half alpha must clear this to count as edge


# --- candidate entry filters: callable(feat_row) -> bool --------------------- #
def _num(v):
    return (not isinstance(v, float)) or (not np.isnan(v))


def _baseline(r):
    return True

def _volume_thrust(r):                       # institutional confirmation
    v = r["vol_ratio"]; return _num(v) and v >= 1.5

def _strong_adx(r):                          # only established trends
    a = r["adx"]; return _num(a) and a >= 25

def _not_extended(r):                        # don't chase: near the 20dma
    e = r["atr_above_20dma"]; return _num(e) and e < 1.5

def _near_high(r):                           # buy strength near 52w high
    d = r["dist_high"]; return _num(d) and d > -0.07

def _pullback_uptrend(r):                    # dips in confirmed uptrends
    return bool(r["above50"]) and bool(r["above200"]) and _num(r["rsi"]) \
        and 40 <= r["rsi"] <= 58

def _rs_neutral(r):                          # NOT the hottest name (data hint)
    rs = r["rs_spy"]; return _num(rs) and -0.02 <= rs <= 0.10

def _macd_positive(r):                       # momentum ignition
    m = r["macd_hist"]; return _num(m) and m > 0

def _tight_base(r):                          # coiled: low volatility base
    return _num(r["atr"]) and r["last"] > 0 and (r["atr"] / r["last"]) < 0.03

def _trend_quality(r):                       # combo: strong trend, not extended
    return _strong_adx(r) and _not_extended(r)


CANDIDATES = {
    "baseline": _baseline,
    "volume_thrust": _volume_thrust,
    "strong_adx": _strong_adx,
    "not_extended": _not_extended,
    "near_52w_high": _near_high,
    "pullback_uptrend": _pullback_uptrend,
    "rs_neutral": _rs_neutral,
    "macd_positive": _macd_positive,
    "tight_base": _tight_base,
    "trend_quality(adx+anti-chase)": _trend_quality,
}


def _alpha(trades):
    a, n = bt._mean_alpha(trades)
    return a, n


def run(syms: list[str]) -> int:
    sec_etfs = {sc.SECTOR_FOR[s] for s in syms if s in sc.SECTOR_FOR}
    raw = bt._download(sorted(set(syms) | {"SPY"} | sec_etfs))
    spy = bt._frame(raw, "SPY")
    if spy is None:
        print("ERROR: no SPY data.", file=sys.stderr); return 1
    import pandas as pd
    sec_close = {e: bt._frame(raw, e)["Close"]
                 for e in sec_etfs if bt._frame(raw, e) is not None}
    prepared, lo, hi = [], None, None
    for s in syms:
        df = bt._frame(raw, s)
        if df is None:
            continue
        sec = sec_close.get(sc.SECTOR_FOR.get(s))
        spy_al = spy["Close"].reindex(df.index).ffill()
        spy200 = spy_al.rolling(200).mean()
        feat = bt._feature_frame(df["Close"], df["High"], df["Low"],
                                 df.get("Volume", pd.Series(index=df.index, dtype=float)),
                                 spy_al, sec)
        prepared.append((df, spy["Close"], feat, spy200))
        lo = df.index[0] if lo is None else min(lo, df.index[0])
        hi = df.index[-1] if hi is None else max(hi, df.index[-1])
    mid = lo + (hi - lo) / 2

    def run_candidate(filt, elo=None, ehi=None):
        trades = []
        for df, spyc, feat, spy200 in prepared:
            trades += bt.backtest_full_score(
                df, spyc, feat=feat, spy200=spy200,
                entry_lo=elo, entry_hi=ehi, entry_filter=filt)
        return trades

    print("=" * 82)
    print(f"  EDGE LAB — {len(prepared)} names, alpha vs SPY + out-of-sample halves")
    print(f"  A candidate PASSES only if worst-half alpha > baseline AND both "
          f"halves > {ROBUST_MARGIN:+.2%}, n≥{MIN_TRADES}.")
    print("=" * 82)
    print(f"  {'candidate':<32}{'n':>6}{'alpha':>8}{'H1':>8}{'H2':>8}"
          f"{'worst':>8}  verdict")
    print("  " + "-" * 78)

    base_full, _ = _alpha(run_candidate(_baseline))
    rows = []
    for name, filt in CANDIDATES.items():
        full, n = _alpha(run_candidate(filt))
        h1, _ = _alpha(run_candidate(filt, lo, mid))
        h2, _ = _alpha(run_candidate(filt, mid, hi))
        worst = min(h1, h2)
        rows.append((name, n, full, h1, h2, worst))

    base_worst = next(r[5] for r in rows if r[0] == "baseline")
    # sort by worst-half alpha (robust edge), baseline pinned context
    for name, n, full, h1, h2, worst in sorted(rows, key=lambda x: -x[5]):
        if name == "baseline":
            verdict = "— baseline —"
        elif n < MIN_TRADES:
            verdict = f"thin (n<{MIN_TRADES})"
        elif worst > ROBUST_MARGIN and worst > base_worst and h1 > 0 and h2 > 0:
            verdict = "✓ ROBUST EDGE"
        elif full > base_full:
            verdict = "better full-sample, NOT both halves"
        else:
            verdict = "no improvement"
        print(f"  {name:<32}{n:>6}{full:>+7.2%}{h1:>+7.2%}{h2:>+7.2%}"
              f"{worst:>+7.2%}  {verdict}")

    print("  " + "-" * 78)
    winners = [r for r in rows if r[0] != "baseline" and r[1] >= MIN_TRADES
               and r[5] > ROBUST_MARGIN and r[5] > base_worst
               and r[3] > 0 and r[4] > 0]
    if winners:
        best = max(winners, key=lambda r: r[5])
        print(f"  → Best robust candidate: {best[0]} (worst-half alpha "
              f"{best[5]:+.2%} vs baseline {base_worst:+.2%}). Promote to a score "
              f"filter/component and re-validate.")
    else:
        print(f"  → No candidate beats baseline robustly out-of-sample. The base "
              f"rule's ~0 alpha is not rescued by these filters; either the edge "
              f"is elsewhere (exits, sizing, universe) or this is a learning tool.")
    print(f"  ⚠ In-sample on a survivorship-capped universe; treat winners as "
          f"hypotheses to validate live, not proven alpha.")
    return 0


def main() -> int:
    syms = [a for a in sys.argv[1:] if not a.startswith("--")] or bt.NEUTRAL_UNIVERSE
    return run(syms)


if __name__ == "__main__":
    sys.exit(main())
