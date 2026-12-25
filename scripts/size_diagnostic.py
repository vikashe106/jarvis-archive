"""Does size explain why this universe loses to SPY?

Pre-registered as H-b815f5ff88 with an explicit falsifier: if the base rate for
beating SPY is roughly flat across market-cap deciles -- within about 4
percentage points top to bottom -- then size does NOT explain the shortfall, and
the constraint stands as a property of equal weighting rather than of company
size. That prediction was written before this ran.

Market cap is built from SEC `dei:EntityCommonStockSharesOutstanding` times the
price on the day. Tiingo's own marketCap turned out to cover about four sample
tickers, and this route is better anyway: the shares figure carries a filing
date, so the market cap is point-in-time by construction rather than by trust.

The question matters because three separate feature families have now died
against the same wall -- only 44.4% of this universe beats SPY over a month --
and the fix differs completely depending on the answer. If it is size, trade
larger companies. If it is not, the equal-weight long-only structure itself is
the problem and no feature will rescue it.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from jarvis.research.fundamental_universe import UniverseScreen, classify
from jarvis.research.fundamentals import FundamentalsRepository, TickerMap
from jarvis.statistics.bootstrap import bootstrap_statistic
from jarvis.storage.bars import BarRepository

HORIZON = 21
BENCHMARK = "SPY"
MIN_PRICE = 3.0
DECILES = 10


def build(
    fundamentals: FundamentalsRepository,
    bars: BarRepository,
    tickers: TickerMap,
    start: dt.date,
    end: dt.date,
) -> pd.DataFrame:
    screen = UniverseScreen()
    companies = [
        c for c in (fundamentals.read(k) for k in fundamentals.cached_ciks()) if c
    ]
    by_cik: dict[str, str] = {}
    for symbol in bars.symbols():
        cik = tickers.cik(symbol)
        if cik and cik not in by_cik:
            by_cik[cik] = symbol

    benchmark = bars.read(BENCHMARK, adjustment="split")
    benchmark = benchmark[(benchmark["date"] >= start) & (benchmark["date"] <= end)]
    bench_close = benchmark.set_index("date")["adj_close"].astype("float64")
    bench_forward = bench_close.shift(-HORIZON) / bench_close - 1.0

    # Month-end grid, so observations do not overlap more than they must.
    frame = pd.DataFrame({"date": benchmark["date"]})
    frame["ym"] = [(d.year, d.month) for d in frame["date"]]
    dates = frame.groupby("ym")["date"].max().sort_values().tolist()

    prices: dict[str, pd.Series] = {}
    raw_prices: dict[str, pd.Series] = {}
    for cik, symbol in by_cik.items():
        series = bars.read(symbol, adjustment="split")
        if series.empty:
            continue
        prices[cik] = series.set_index("date")["adj_close"].astype("float64")
        raw_prices[cik] = series.set_index("date")["close"].astype("float64")

    rows: list[dict] = []
    for as_of in dates:
        if as_of not in bench_forward.index or not np.isfinite(bench_forward[as_of]):
            continue
        for company in companies:
            series = prices.get(company.cik)
            if series is None or as_of not in series.index:
                continue
            # Point-in-time universe membership.
            verdict, _ = classify(company, as_of, screen)
            if not screen.admits(verdict):
                continue
            # Tradability uses the RAW price actually paid on the day.
            if float(raw_prices[company.cik][as_of]) < MIN_PRICE:
                continue

            shares = company.first_available("shares_outstanding", as_of)
            if shares is None or shares.value <= 0:
                continue

            price = float(series[as_of])
            position = series.index.get_loc(as_of)
            if position + HORIZON >= len(series):
                continue
            forward = float(series.iloc[position + HORIZON] / price - 1.0)

            rows.append(
                {
                    "date": as_of,
                    "symbol": by_cik[company.cik],
                    "market_cap": float(raw_prices[company.cik][as_of]) * shares.value,
                    "forward": forward,
                    "bench_forward": float(bench_forward[as_of]),
                    "beat_spy": float(forward > bench_forward[as_of]),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2016-01-04")
    parser.add_argument("--end", default="2026-08-31")
    args = parser.parse_args()

    panel = build(
        FundamentalsRepository(Path("data/fundamentals")),
        BarRepository(Path("data/historical")),
        TickerMap.load(Path("data/reference/sec_tickers.json")),
        dt.date.fromisoformat(args.start),
        dt.date.fromisoformat(args.end),
    )
    if panel.empty:
        print("no rows built")
        return 1

    print(f"panel        {len(panel):,} rows")
    print(f"symbols      {panel['symbol'].nunique():,}")
    print(f"dates        {panel['date'].min()} .. {panel['date'].max()}")
    print(f"base rate    {panel['beat_spy'].mean():.1%} beat SPY over {HORIZON} sessions")
    print()

    # Deciles are formed WITHIN each date. A global cut would put 2016 megacaps
    # in a lower bucket than 2026 mid-caps purely because the market grew.
    panel["decile"] = panel.groupby("date")["market_cap"].transform(
        lambda column: pd.qcut(column.rank(method="first"), DECILES, labels=False)
        if column.notna().sum() >= DECILES
        else np.nan
    )
    panel = panel.dropna(subset=["decile"])

    print("BASE RATE BY MARKET-CAP DECILE (within date)")
    print("-" * 72)
    print(f"  {'decile':<8}{'median cap':>16}{'n':>9}{'beats SPY':>12}{'mean excess':>14}")
    summary = []
    for decile, group in panel.groupby("decile"):
        rate = float(group["beat_spy"].mean())
        excess = float((group["forward"] - group["bench_forward"]).mean())
        cap = float(group["market_cap"].median())
        summary.append((int(decile), cap, len(group), rate, excess))
        label = "smallest" if decile == 0 else ("largest" if decile == DECILES - 1 else "")
        print(
            f"  {int(decile) + 1:<8}{cap / 1e9:>14.2f}B{len(group):>9,}"
            f"{rate:>11.1%}{excess:>13.2%}   {label}"
        )

    rates = [s[3] for s in summary]
    spread_pp = (max(rates) - min(rates)) * 100
    top, bottom = rates[-1], rates[0]

    print()
    print("VERDICT AGAINST THE PRE-REGISTERED PREDICTION")
    print("-" * 72)
    print(f"  top decile base rate     {top:.1%}   (needed >= 50.0%)")
    print(f"  bottom decile base rate  {bottom:.1%}")
    print(f"  spread top to bottom     {spread_pp:.1f}pp   (needed >= 8.0pp)")

    # Is the ordering monotone-ish? Spearman against decile rank.
    order = np.corrcoef(np.arange(len(rates)), rates)[0, 1]
    print(f"  correlation with size    {order:+.3f}")

    values = (panel["forward"] - panel["bench_forward"]).to_numpy()
    boot = bootstrap_statistic(
        values, np.mean, method="moving_block", confidence=0.95,
        interval="bca", seed=42,
    )
    print(
        f"  universe mean excess     {values.mean():+.3%} "
        f"CI [{boot.lower:+.3%}, {boot.upper:+.3%}]"
    )

    print()
    supported = top >= 0.50 and spread_pp >= 8.0 and order > 0.5
    if supported:
        print("  SUPPORTED: size explains the shortfall. Larger companies beat")
        print("  SPY at a materially higher rate, so the fix is to trade larger")
        print("  companies rather than to find better features.")
    elif spread_pp < 4.0:
        print("  REFUTED: the base rate is flat across size deciles. The")
        print("  shortfall is a property of equal-weight long-only exposure, not")
        print("  of company size, and no feature set will rescue that structure.")
    else:
        print("  INCONCLUSIVE: there is a size gradient but it does not meet the")
        print("  pre-registered bar. Recorded as such rather than reinterpreted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
