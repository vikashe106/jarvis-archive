"""Is the size finding alpha, or is it a short position in SMB?

An hour ago this project recorded that the largest market-cap decile beats SPY
52.5% of the time with +0.84% monthly excess, and logged it as a supported
hypothesis. Section 46 of the mandate says not to call disguised factor beta
alpha, and "large beats small" is the textbook description of a negative SMB
loading. So the finding gets run through the factor model that did not exist
when it was made.

The portfolio is built honestly: at each month end, hold the top market-cap
decile equal-weight for the next 21 sessions, and compute DAILY returns so the
regression aligns with daily factor data. Regressing 21-day returns on daily
factors would be a units error that still produces a plausible number.

The bottom decile is run too. If the story is size, the two should have opposite
SMB loadings of similar magnitude, and neither should show alpha.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from jarvis.research.factor_model import FactorSet, attribute
from jarvis.research.fundamental_universe import UniverseScreen, classify
from jarvis.research.fundamentals import FundamentalsRepository, TickerMap
from jarvis.storage.bars import BarRepository

HOLD_SESSIONS = 21
DECILES = 10
MIN_PRICE = 3.0
FACTORS_PATH = Path("data/reference/fama_french_daily.parquet")


def build_daily_returns(
    fundamentals: FundamentalsRepository,
    bars: BarRepository,
    tickers: TickerMap,
    start: dt.date,
    end: dt.date,
    decile: int,
) -> tuple[list[dt.date], np.ndarray, int]:
    """Daily equal-weight returns of one market-cap decile, rebalanced monthly."""
    screen = UniverseScreen()
    companies = [
        c for c in (fundamentals.read(k) for k in fundamentals.cached_ciks()) if c
    ]
    by_cik = {}
    for symbol in bars.symbols():
        cik = tickers.cik(symbol)
        if cik and cik not in by_cik:
            by_cik[cik] = symbol

    benchmark = bars.read("SPY", adjustment="split")
    benchmark = benchmark[(benchmark["date"] >= start) & (benchmark["date"] <= end)]
    sessions = benchmark["date"].tolist()

    grid = pd.DataFrame({"date": sessions})
    grid["ym"] = [(d.year, d.month) for d in grid["date"]]
    rebalances = grid.groupby("ym")["date"].max().sort_values().tolist()

    adjusted: dict[str, pd.Series] = {}
    raw: dict[str, pd.Series] = {}
    for cik, symbol in by_cik.items():
        frame = bars.read(symbol, adjustment="split")
        if frame.empty:
            continue
        adjusted[cik] = frame.set_index("date")["adj_close"].astype("float64")
        raw[cik] = frame.set_index("date")["close"].astype("float64")

    session_index = {d: i for i, d in enumerate(sessions)}
    daily: dict[dt.date, list[float]] = {}
    names_used = set()

    for as_of in rebalances:
        if as_of not in session_index:
            continue
        holdings: list[tuple[str, float]] = []
        for company in companies:
            series = adjusted.get(company.cik)
            if series is None or as_of not in series.index:
                continue
            verdict, _ = classify(company, as_of, screen)
            if not screen.admits(verdict):
                continue
            price_raw = float(raw[company.cik][as_of])
            if price_raw < MIN_PRICE:
                continue
            shares = company.first_available("shares_outstanding", as_of)
            if shares is None or shares.value <= 0:
                continue
            holdings.append((company.cik, price_raw * shares.value))

        if len(holdings) < DECILES * 2:
            continue
        holdings.sort(key=lambda pair: pair[1])
        size = len(holdings) // DECILES
        lower, upper = decile * size, (decile + 1) * size
        selected = [cik for cik, _ in holdings[lower:upper]]
        if not selected:
            continue
        names_used.update(selected)

        # Hold for the next HOLD_SESSIONS sessions, equal weight, daily returns.
        begin = session_index[as_of]
        for step in range(1, HOLD_SESSIONS + 1):
            if begin + step >= len(sessions):
                break
            today, yesterday = sessions[begin + step], sessions[begin + step - 1]
            moves = []
            for cik in selected:
                series = adjusted[cik]
                if today in series.index and yesterday in series.index:
                    previous = float(series[yesterday])
                    if previous > 0:
                        moves.append(float(series[today]) / previous - 1.0)
            if moves:
                daily.setdefault(today, []).extend(moves)

    dates = sorted(daily)
    returns = np.array([float(np.mean(daily[d])) for d in dates])
    return dates, returns, len(names_used)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2016-01-04")
    parser.add_argument("--end", default="2026-06-30")
    args = parser.parse_args()

    if not FACTORS_PATH.exists():
        print(f"factor file missing at {FACTORS_PATH}")
        return 1
    frame = pd.read_parquet(FACTORS_PATH).set_index("date")
    factor_set = FactorSet(frame)

    fundamentals = FundamentalsRepository(Path("data/fundamentals"))
    bars = BarRepository(Path("data/historical"))
    tickers = TickerMap.load(Path("data/reference/sec_tickers.json"))
    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)

    for label, decile in (("LARGEST DECILE", DECILES - 1), ("SMALLEST DECILE", 0)):
        print("\n" + "#" * 72)
        print(f"# {label}")
        print("#" * 72)
        dates, returns, names = build_daily_returns(
            fundamentals, bars, tickers, start, end, decile
        )
        if len(dates) < 100:
            print(f"  only {len(dates)} daily observations; skipping")
            continue
        print(f"  {len(dates):,} daily returns, {names} distinct names held")
        result = attribute(returns, dates, factor_set, periods_per_year=252.0)
        print()
        print(result.render())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
