"""The wide refresh set: every SEC-registered stock worth keeping current.

**Why this exists: the bar refresh was a closed loop.** The nightly EODHD refresh
(`run_scheduler.make_price_refresh_job`, `scripts/stage_eodhd_gapfill.py`) fetched
only the names that passed the newest liquid-universe snapshot. A stock outside it
was never refreshed, so its bars froze, so the next quarterly screen marked it
`not_trading`, so it was never refreshed. Measured 2026-12-13: 6,220 SEC-registered
tickers had bars frozen on 2026-09-02, among them AAOI, SNAP, RIG, CRCL and ACHR,
and 1,030 more were too young to have 300 bars and could never mature into the
screen because their history stopped growing.

The SEC fundamentals fetch had the same shape (it fetches the liquid snapshot's
names), and the APEX snapshot scores only companies whose SEC facts are cached,
so APEX's breadth was capped by the same loop.

**What this is not.** It does not change `LiquidityCriteria` or any liquid-universe
snapshot. The registered paper experiment trades only names that pass that screen,
and its thresholds stay where they are. This list decides only which names get
their prices and filings kept CURRENT, so the next screen sees them as they are.

Floors: price >= $3 (the APEX snapshot's own MIN_PRICE) and a 63-session median
dollar volume >= $1M. Recent listings are kept from 20 sessions of history, so an
IPO accumulates bars and can reach the 300-day screen on its own merits.
"""
from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import pandas as pd

from jarvis.storage.bars import BarRepository
from jarvis.storage.liquid_universe import LiquidityCriteria, screen_symbol

FILE = "reference/refresh_candidates.parquet"
MIN_PRICE = 3.0
MIN_DOLLAR_VOLUME = 1_000_000.0
# Bars frozen since 2026-09-02 were ~100 days old when this was written; anything
# older than this is genuinely delisted or renamed, not a victim of the loop.
MAX_AGE_DAYS = 150
REBUILD_AFTER_DAYS = 7


def _criteria() -> LiquidityCriteria:
    return LiquidityCriteria(
        min_price=MIN_PRICE,
        min_dollar_volume=MIN_DOLLAR_VOLUME,
        max_spread_bps=math.inf,
        min_history_days=20,
        min_data_completeness=0.80,
        max_staleness_days=MAX_AGE_DAYS,
    )


def sec_symbols(data: Path) -> set[str]:
    """Tickers in the SEC's own company map (operating filers, not ETFs)."""
    from jarvis.research.fundamentals import TickerMap

    path = data / "reference/sec_tickers.json"
    if not path.exists():
        return set()
    return set(TickerMap.load(path)._by_ticker)


def build(data: Path, today: dt.date) -> pd.DataFrame:
    """Screen every SEC-registered ticker that has a price file. ~2 minutes."""
    bars = BarRepository(data / "historical")
    wanted = sorted(sec_symbols(data) & set(bars.symbols()))
    criteria = _criteria()
    rows = []
    for symbol in wanted:
        try:
            frame = bars.read(symbol, adjustment="split", adjust_ohlc=True)
            raw = bars.read(symbol, adjustment="none")
            frame = frame.assign(raw_close=raw["close"].to_numpy())
        except Exception:  # a corrupt file must not stop the build
            continue
        m = screen_symbol(symbol, frame, today, criteria)
        # Spread is the liquid screen's job; an unmeasurable spread on a young
        # listing must not keep its prices from being refreshed.
        if m.passed or m.reason == "spread_too_wide":
            rows.append((symbol, True, m.last_bar, m.price, m.dollar_volume, m.history_days))
    out = pd.DataFrame.from_records(
        rows, columns=["symbol", "passed", "last_bar", "price", "dollar_volume", "history_days"])
    out["built"] = today.isoformat()
    return out.sort_values("dollar_volume", ascending=False, ignore_index=True)


def load_or_build(data: Path, today: dt.date) -> pd.DataFrame:
    """The cached list, rebuilt when missing or older than a week."""
    path = data / FILE
    if path.exists():
        frame = pd.read_parquet(path)
        built = str(frame["built"].iloc[0]) if len(frame) else ""
        if built and (today - dt.date.fromisoformat(built)).days < REBUILD_AFTER_DAYS:
            return frame
    frame = build(data, today)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)
    return frame


def refresh_symbols(data: Path, today: dt.date) -> list[str]:
    """SPY, then the liquid snapshot's names, then the wide set by dollar volume.

    Order is the budget policy: the refresh stops at its call cap, and the
    liquid names are one session short (one bulk bar, no per-symbol calls), so
    they go first; the catch-up of frozen names then runs largest first and a
    capped night leaves the smallest for the next one.
    """
    liquid: set[str] = set()
    snaps = sorted((data / "reference/liquid_universe").glob("*.parquet"))
    if snaps:
        frame = pd.read_parquet(snaps[-1])
        liquid = {str(s).strip().upper() for s in frame.loc[frame["passed"], "symbol"].dropna()}
    wide = [str(s).strip().upper() for s in load_or_build(data, today)["symbol"]]
    extra = [s for s in dict.fromkeys(wide) if s not in liquid and s != "SPY"]
    return ["SPY", *sorted(liquid - {"SPY"}), *extra]
