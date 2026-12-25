"""Is the paper book working? A scorecard that is allowed to say "not yet".

Every paper entry is a labelled event in the triple-barrier sense: it ends at
its STOP (lower barrier), its TARGET (upper barrier), its TIME STOP (vertical
barrier), or -- a fourth ending this book has and a textbook one does not --
ROTATED out because it left the APEX top-N. Each closed trade is scored in
R-multiples: the move from entry to exit in units of the risk taken at entry,
(exit - entry) / (entry - stop). +2R is a clean target hit, -1R a clean stop.

The statistics are the ones a single number hides without:

  - win rate with a WILSON interval, which widens honestly as the sample
    shrinks (a 60% win rate on 10 trades says almost nothing);
  - mean R with a bootstrap interval once there are enough trades to resample;
  - the same window in SPY for every trade, because a long-only book in a
    rising market "wins" by drift -- the trap the drift-dominated long-vs-short
    result in the source material fell into.

The verdict refuses to call anything below MIN_TRADES. That is not caution for
its own sake: below ~30 closed trades the Wilson interval on a coin flip spans
roughly 33-67%, so any reading is compatible with no edge at all.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MIN_TRADES",
    "ClosedTrade",
    "Scorecard",
    "barrier_of",
    "pair_trades",
    "score",
    "wilson_interval",
]

#: Closed trades required before the scorecard gives a verdict.
MIN_TRADES = 30


def wilson_interval(wins: int, n: int, z: float = 1.959964) -> tuple[float, float] | None:
    """Wilson score interval for a binomial proportion (95% by default)."""
    if n <= 0:
        return None
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def barrier_of(reason: str) -> str:
    """Map an exit reason onto the barrier it represents."""
    r = (reason or "").lower()
    if "target" in r:
        return "target"
    if "time" in r:
        return "time"
    if "stop" in r:
        return "stop"
    return "rotated"


@dataclass(frozen=True)
class ClosedTrade:
    symbol: str
    opened: dt.datetime
    closed: dt.datetime
    entry: float
    exit: float
    stop: float
    reason: str
    conviction: float | None = None
    spy_return: float | None = None

    @property
    def barrier(self) -> str:
        return barrier_of(self.reason)

    @property
    def r_multiple(self) -> float | None:
        risk = self.entry - self.stop
        if risk <= 0:
            return None
        return (self.exit - self.entry) / risk

    @property
    def return_pct(self) -> float:
        return self.exit / self.entry - 1

    @property
    def excess_vs_spy(self) -> float | None:
        return None if self.spy_return is None else self.return_pct - self.spy_return

    @property
    def days_held(self) -> float:
        return (self.closed - self.opened).total_seconds() / 86_400


def _ts(value: str) -> dt.datetime:
    t = dt.datetime.fromisoformat(value)
    return t if t.tzinfo else t.replace(tzinfo=dt.UTC)


def pair_trades(
    events: Iterable[dict[str, Any]],
    spy_at: Any | None = None,
) -> tuple[list[ClosedTrade], list[dict[str, Any]]]:
    """Match each close to the most recent open of the same symbol.

    Returns (closed trades, still-open entries). `spy_at(ts)` returns SPY's
    price at a timestamp, or None; it is optional so the logic is testable.
    """
    open_by_symbol: dict[str, dict[str, Any]] = {}
    closed: list[ClosedTrade] = []
    for e in sorted(events, key=lambda e: e.get("ts", "")):
        symbol = str(e.get("symbol", "")).upper()
        if e.get("event") == "open":
            open_by_symbol[symbol] = e
        elif e.get("event") == "close" and symbol in open_by_symbol:
            o = open_by_symbol.pop(symbol)
            entry = float(e.get("avg_cost") or o.get("entry") or o.get("limit"))
            opened, shut = _ts(o["ts"]), _ts(e["ts"])
            spy = None
            if spy_at is not None:
                a, b = spy_at(opened), spy_at(shut)
                spy = (b / a - 1) if a and b else None
            closed.append(ClosedTrade(
                symbol=symbol, opened=opened, closed=shut, entry=entry,
                exit=float(e.get("exit") or e.get("limit")), stop=float(o["stop"]),
                reason=str(e.get("reason", "")),
                conviction=o.get("conviction"), spy_return=spy,
            ))
    return closed, list(open_by_symbol.values())


@dataclass
class Scorecard:
    n: int
    wins: int
    win_rate: float | None
    win_rate_ci: tuple[float, float] | None
    mean_r: float | None
    mean_r_ci: tuple[float, float] | None
    mean_excess: float | None
    beat_spy: int
    barriers: dict[str, int] = field(default_factory=dict)
    verdict: str = ""

    def render(self) -> str:
        def pct(x):
            return "n/a" if x is None else f"{x:.1%}"

        def ci(c, fmt):
            return "n/a" if c is None else f"[{fmt(c[0])}, {fmt(c[1])}]"

        return "\n".join([
            f"closed trades {self.n}; barriers {self.barriers}",
            f"win rate {pct(self.win_rate)} {ci(self.win_rate_ci, pct)}",
            "mean R " + ("n/a" if self.mean_r is None else f"{self.mean_r:+.2f}")
            + " " + ci(self.mean_r_ci, lambda v: f"{v:+.2f}"),
            f"mean excess vs SPY {pct(self.mean_excess)}; beat SPY {self.beat_spy}/{self.n}",
            f"verdict: {self.verdict}",
        ])


def score(trades: list[ClosedTrade], *, min_trades: int = MIN_TRADES) -> Scorecard:
    """Summarise closed trades, and refuse a verdict on too few of them."""
    rs = [t.r_multiple for t in trades if t.r_multiple is not None]
    n = len(trades)
    wins = sum(1 for t in trades if t.exit > t.entry)
    excess = [t.excess_vs_spy for t in trades if t.excess_vs_spy is not None]
    barriers: dict[str, int] = {}
    for t in trades:
        barriers[t.barrier] = barriers.get(t.barrier, 0) + 1

    mean_r = sum(rs) / len(rs) if rs else None
    mean_r_ci = None
    if len(rs) >= 8:
        import numpy as np

        from jarvis.statistics.bootstrap import bootstrap_statistic, mean_statistic

        # IID across trades: each trade is one outcome. Overlapping holds are
        # correlated through the market, which is why SPY excess is reported
        # beside this and why the verdict waits for MIN_TRADES.
        result = bootstrap_statistic(np.asarray(rs), mean_statistic, method="iid",
                                     interval="bca")
        mean_r_ci = (float(result.lower), float(result.upper))

    if n < min_trades:
        verdict = (f"INSUFFICIENT SAMPLE: {n} of {min_trades} closed trades. "
                   "Nothing here distinguishes the book from luck yet.")
    elif mean_r_ci is not None and mean_r_ci[0] > 0 and excess and sum(excess) / len(excess) > 0:
        verdict = ("POSITIVE on paper: mean R interval excludes zero and the book beat SPY "
                   "on average. Paper evidence only -- not a validated edge.")
    elif mean_r_ci is not None and mean_r_ci[1] < 0:
        verdict = "NEGATIVE: mean R interval is entirely below zero."
    else:
        verdict = "INDISTINGUISHABLE FROM ZERO: the mean R interval spans zero."

    return Scorecard(
        n=n, wins=wins,
        win_rate=wins / n if n else None,
        win_rate_ci=wilson_interval(wins, n),
        mean_r=mean_r, mean_r_ci=mean_r_ci,
        mean_excess=sum(excess) / len(excess) if excess else None,
        beat_spy=sum(1 for x in excess if x > 0),
        barriers=barriers, verdict=verdict,
    )
