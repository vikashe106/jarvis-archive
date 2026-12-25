"""The tradeable universe: which names are liquid enough to swing trade.

`UniverseRepository` answers *what was listed* on a date. This module answers
the harder and more useful question: *what could we actually have traded, and
gotten out of, at a cost that does not eat the edge.*

The distinction is the whole point. A cross-sectional strategy ranking 9,000
listed securities will find its best "opportunities" in names with a 6% spread
and $40,000 of daily volume, because that is where prices move most and where
measurement noise is largest. Those returns are unreachable. Screening for
liquidity before ranking is not a refinement -- it is the difference between a
backtest that describes a strategy and one that describes a data artifact.

Four things here are load-bearing.

**The price floor is applied to RAW close, never adjusted.** This project has
already been bitten: AITX passed a $3 floor at a split-adjusted $470,000 while
it actually traded at $0.0047, because a 1:100,000 reverse split scales history
up by 100,000. A price floor computed on adjusted prices admits precisely the
sub-penny names it exists to exclude, and does so silently. Dollar volume is
raw-times-raw for the same reason: it is a claim about dollars that changed
hands that day, and that is a fact about the day, not about later corporate
actions.

**Spread is estimated, not assumed.** No historical bid/ask is available on this
data plan, so the screen uses the Corwin-Schultz (2012) high-low estimator,
which recovers the effective spread from the fact that the daily high is likelier
to be a buy and the daily low a sell. It is computed on *consistently adjusted*
high and low: a split inside the window would otherwise read as a 50% gap and
mark the most liquid names in the market as untradeable.

**Screening is point-in-time or it is worthless.** Every metric for a snapshot
dated D uses only bars dated on or before D, and the candidate list comes from
`listed_on(D)`, which includes names that later died. A liquid universe built
from today's survivors and applied to 2019 is survivorship bias with an extra
step.

**A name must still be trading.** Requiring a recent bar is what actually
detects a delisting; it is a fact about the data we hold rather than about a
metadata field, and it is the same test in a backtest as it is live.

Corwin, S. and Schultz, P. (2012). "A Simple Way to Estimate Bid-Ask Spreads
from Daily High and Low Prices." Journal of Finance 67(2), 719-759.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "REJECTION_REASONS",
    "LiquidUniverseRepository",
    "LiquidityCriteria",
    "LiquidityMetrics",
    "Snapshot",
    "corwin_schultz_spread",
    "screen_symbol",
]

# Ordered by how cheap they are to evaluate and how fundamental the exclusion
# is. The first reason a name fails is the one recorded, so the ordering
# determines what the rejection histogram means -- and a histogram dominated by
# "no_bars" is telling you about coverage, not about liquidity.
REJECTION_REASONS = (
    "no_bars",
    "not_trading",
    "insufficient_history",
    "incomplete_data",
    "price_too_low",
    "illiquid",
    "spread_too_wide",
)

# One trading year, near enough. Used for the completeness denominator.
TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class LiquidityCriteria:
    """The thresholds, with the reason each exists.

    Defaults are deliberately conservative. A screen that admits 4,000 names is
    not more useful than one admitting 1,200; it is the same 1,200 plus 2,800
    that will fail at the execution stage, after the research has already been
    done on them.
    """

    # Below $5 the effective spread widens sharply and many venues and brokers
    # impose extra handling. This is the classic institutional floor and the
    # reason it survives is that it works.
    min_price: float = 5.0

    # $5m/day means a full position at this account size is a rounding error in
    # the day's volume, and stays one through a drawdown when volume dries up.
    min_dollar_volume: float = 5_000_000.0

    # Round-trip effective spread. Measured implementation shortfall on market
    # orders in this account is 10.87bps mean; a name whose estimated spread is
    # 100bps costs several times that per round trip and needs an edge to match.
    max_spread_bps: float = 100.0

    # The feature family in the swing spec reaches a 300-day moving average. A
    # name without 300 bars cannot produce the features, so admitting it means
    # a panel full of NaN in exactly the slowest, most stable signals.
    min_history_days: int = 300

    # A name that trades 80% of sessions is either halted often or thinly
    # quoted. Either way the next bar is not reliably there when an exit needs
    # it.
    min_data_completeness: float = 0.95

    # How far back the liquidity averages look. A quarter is long enough to
    # survive one quiet month and short enough to notice a name going dark.
    lookback_days: int = 63

    # A bar within this many calendar days of the snapshot, or the name is
    # treated as no longer trading. Covers a long weekend plus a holiday.
    max_staleness_days: int = 7

    def describe(self) -> str:
        return (
            f"price>=${self.min_price:.2f}, "
            f"dollar_vol>=${self.min_dollar_volume / 1e6:.1f}m, "
            f"spread<={self.max_spread_bps:.0f}bps, "
            f"history>={self.min_history_days}d, "
            f"completeness>={self.min_data_completeness:.0%}"
        )


@dataclass(frozen=True)
class LiquidityMetrics:
    """What was measured for one symbol as of one date."""

    symbol: str
    as_of: dt.date
    passed: bool
    reason: str = ""
    last_bar: dt.date | None = None
    price: float = float("nan")
    dollar_volume: float = float("nan")
    spread_bps: float = float("nan")
    history_days: int = 0
    completeness: float = float("nan")


def corwin_schultz_spread(
    high: np.ndarray, low: np.ndarray, close: np.ndarray | None = None
) -> float:
    """Estimate the proportional round-trip effective spread from high/low.

    The intuition: over a single day the high is disproportionately a buy at the
    ask and the low a sell at the bid, so the high-low range contains the spread
    plus the day's volatility. Over two days the volatility component roughly
    doubles while the spread component does not, and the difference identifies
    the spread.

    Returns a proportion (0.01 = 1%), or NaN when there is not enough data.

    Two departures from the naive formula, both from the paper and both
    necessary in practice:

    Overnight moves violate the model's assumption that price is continuous. A
    gap inflates the two-day range without inflating either one-day range, and
    the two-day range enters the estimator negatively, so the bias runs
    *downward*: a name that gaps looks tighter than it is, not wider. That is
    the dangerous direction for a screen, since it admits names rather than
    excluding them. When `close` is supplied the two-day high and low are
    shifted by the gap, so the estimate measures intraday behaviour, which is
    what a spread is. Measured on a simulated 100 bps name:

        overnight sd   unadjusted   adjusted
                0.0%       95.9bps    95.9bps
                0.5%       78.6bps    82.6bps
                1.0%       36.9bps    60.3bps
                2.0%        0.0bps    18.8bps
                3.0%        0.0bps     0.0bps

    The adjustment recovers much of the bias and does not remove it. Past
    roughly 3% daily overnight moves the estimator collapses to zero and reports
    a perfectly tight spread for a name that is nothing of the sort. The screen
    is only safe from this because the price, completeness and dollar-volume
    tests run *first* and remove almost everything that gaps like that; the
    estimator alone must not be trusted as a liquidity filter.

    Individual two-day estimates are frequently negative, because the estimator
    is a difference of noisy quantities and a true spread near zero puts half
    the draws below it. The published method sets each negative daily estimate
    to zero and then averages. **That is not what this does**, and the departure
    is deliberate: zeroing the negatives keeps all the upward noise while
    discarding the downward noise that would have cancelled it, so the average
    inherits a floor equal to the noise scale.

    Measured on simulated intraday GBM with a known spread, 2,000 days:

        true spread   clip-then-mean   mean-then-clip
              0 bps        74.5 bps          0.0 bps
              5 bps        77.3 bps          2.8 bps
             50 bps       103.8 bps         45.1 bps
            100 bps       136.4 bps         92.7 bps

    A 74 bps floor is disqualifying for a screen whose threshold is 100 bps: it
    would exclude the most liquid names in the market while admitting nothing in
    exchange. Averaging the signed estimates and clipping once at the end is
    close to unbiased and also ranks better cross-sectionally (Spearman 0.78
    against 0.69 over 40 simulated names with mixed spreads and volatilities).

    Two limitations remain after that fix, both measured, and both reasons this
    number must not be used as a cost model.

    **It is contaminated by volatility.** The estimator separates spread from
    volatility only in expectation, and at a 63-day window the separation is
    poor. Holding the true spread at 10 bps and varying daily volatility:

        daily vol   mean estimate   sd    fraction reading zero
              1%          10.0bps   9.5              24.5%
              2%          14.0bps  16.3              35.5%
              5%          27.4bps  36.7              44.5%
              8%          41.2bps  56.9              48.0%

    So a name's estimated spread rises in a volatile quarter without its actual
    spread changing. In the built snapshots the median estimate across the same
    ~620 large-cap names is 1.2-4.5 bps in calm quarters and 17.1 bps for the
    window ending 2025-06-30, which spans the April 2025 volatility. That is the
    estimator responding to volatility, not the market's spreads widening
    fourteen-fold. The practical effect on the screen is small -- 13 to 35 names
    per snapshot are rejected on spread -- but it does mean universe membership
    tracks the volatility regime slightly, and that is worth knowing before
    attributing a change in universe composition to anything else.

    **It cannot rank the tight end.** About 45% of the names that pass the
    dollar-volume test estimate to exactly zero, because their true spread is
    small relative to the estimator's noise and the average lands below zero. It
    is a usable backstop for catching the expensive tail and it is not a
    cross-sectional liquidity ranking among liquid names.

    Consequently `spread_bps` is a screen input and nothing else. The cost model
    for sizing and for expectancy is measured implementation shortfall
    (`jarvis/execution/shortfall.py`, 10.87 bps mean on this account), which is
    an observation of our own fills rather than an inference from daily bars.
    """
    high = np.asarray(high, dtype="float64")
    low = np.asarray(low, dtype="float64")
    if high.size < 2 or low.size != high.size:
        return float("nan")

    valid = np.isfinite(high) & np.isfinite(low) & (low > 0) & (high >= low)
    if valid.sum() < 2:
        return float("nan")

    h = np.where(valid, high, np.nan)
    lo = np.where(valid, low, np.nan)

    h_next, l_next = h[1:], lo[1:]
    h_prev, l_prev = h[:-1], lo[:-1]

    if close is not None:
        # Shift day t+1's range by the overnight gap, so the two-day window
        # measures a continuous price path rather than a jump.
        c = np.asarray(close, dtype="float64")[:-1]
        with np.errstate(invalid="ignore"):
            gap_up = np.where(l_next > c, l_next - c, 0.0)
            gap_down = np.where(h_next < c, c - h_next, 0.0)
        h_next = h_next - gap_up + gap_down
        l_next = l_next - gap_up + gap_down

    with np.errstate(divide="ignore", invalid="ignore"):
        beta = np.log(h_prev / l_prev) ** 2 + np.log(h_next / l_next) ** 2
        hi2 = np.maximum(h_prev, h_next)
        lo2 = np.minimum(l_prev, l_next)
        gamma = np.log(hi2 / lo2) ** 2

        k = 3.0 - 2.0 * math.sqrt(2.0)
        alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
        spread = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))

    spread = np.where(np.isfinite(spread), spread, np.nan)
    if bool(np.all(np.isnan(spread))):
        return float("nan")
    # Average signed, then clip once. See the docstring: clipping each estimate
    # first puts a ~74bps floor under the result.
    return float(max(np.nanmean(spread), 0.0))


def screen_symbol(
    symbol: str,
    frame: pd.DataFrame,
    as_of: dt.date,
    criteria: LiquidityCriteria,
) -> LiquidityMetrics:
    """Apply the screen to one symbol's bars as of one date.

    `frame` must carry raw `close`, `volume`, and consistently adjusted `high`,
    `low`, `adj_close` -- i.e. the output of `BarRepository.read(...,
    adjust_ohlc=True)`. Rows after `as_of` are dropped here rather than trusted
    to the caller, because a screen that leaks one day of future data leaks it
    for every symbol on every date and the result still looks entirely
    reasonable.
    """

    def fail(reason: str, **kw: object) -> LiquidityMetrics:
        return LiquidityMetrics(
            symbol=symbol, as_of=as_of, passed=False, reason=reason, **kw
        )

    if frame is None or frame.empty:
        return fail("no_bars")

    hist = frame[frame["date"] <= as_of]
    if hist.empty:
        return fail("no_bars")

    last_bar = hist["date"].iloc[-1]
    if (as_of - last_bar).days > criteria.max_staleness_days:
        return fail("not_trading", last_bar=last_bar, history_days=len(hist))

    if len(hist) < criteria.min_history_days:
        return fail("insufficient_history", last_bar=last_bar, history_days=len(hist))

    # Completeness over the trailing year: how many sessions we actually hold
    # against how many there should have been. Measured against the span we
    # hold rather than a fixed calendar, so a name listed mid-window is not
    # punished for the part of the year it did not exist.
    year = hist.tail(TRADING_DAYS_PER_YEAR)
    span_days = (year["date"].iloc[-1] - year["date"].iloc[0]).days
    expected = max(round(span_days * TRADING_DAYS_PER_YEAR / 365.25), 1)
    completeness = min(len(year) / expected, 1.0)

    window = hist.tail(criteria.lookback_days)
    # Price and dollar volume must be what the stock ACTUALLY cost and traded
    # that day. `adjust_ohlc=True` overwrites `close` with the split-adjusted
    # close, which divides by every LATER split: NVDA on 2016-03-31 read $0.89
    # and $6.8M/day and was excluded; later reverse-splitters were let in.
    # `raw_close` (added by the builder) is the unadjusted print; volume is raw.
    px = window["raw_close"] if "raw_close" in window else window["close"]
    price = float(px.iloc[-1])
    dollar_volume = float(
        (px.astype("float64") * window["volume"].astype("float64")).median()
    )
    common: dict[str, object] = {
        "last_bar": last_bar,
        "price": price,
        "dollar_volume": dollar_volume,
        "history_days": len(hist),
        "completeness": completeness,
    }

    if completeness < criteria.min_data_completeness:
        return fail("incomplete_data", **common)
    if not math.isfinite(price) or price < criteria.min_price:
        return fail("price_too_low", **common)
    if not math.isfinite(dollar_volume) or dollar_volume < criteria.min_dollar_volume:
        return fail("illiquid", **common)

    spread = corwin_schultz_spread(
        window["high"].to_numpy(),
        window["low"].to_numpy(),
        window["adj_close"].to_numpy(),
    )
    spread_bps = spread * 10_000.0 if math.isfinite(spread) else float("nan")
    common["spread_bps"] = spread_bps

    # An unmeasurable spread fails. The alternative -- admitting it -- means the
    # names that pass the screen most easily are the ones we know least about.
    if not math.isfinite(spread_bps) or spread_bps > criteria.max_spread_bps:
        return fail("spread_too_wide", **common)

    return LiquidityMetrics(symbol=symbol, as_of=as_of, passed=True, **common)


@dataclass
class Snapshot:
    """The liquid universe on one date, plus why everything else was excluded.

    The rejection histogram is not decoration. A screen is a research decision
    with a large effect on every downstream result, and the only way to notice
    that a threshold is doing something unintended -- excluding 90% of the
    market, or nothing at all -- is to look at what it removed.
    """

    as_of: dt.date
    criteria: LiquidityCriteria
    symbols: list[str] = field(default_factory=list)
    rejected: dict[str, int] = field(default_factory=dict)
    metrics: pd.DataFrame | None = None
    candidates: int = 0

    @property
    def size(self) -> int:
        return len(self.symbols)

    @property
    def pass_rate(self) -> float:
        return self.size / self.candidates if self.candidates else 0.0

    def render(self) -> str:
        lines = [
            f"LIQUID UNIVERSE  {self.as_of}",
            "=" * 66,
            f"  {self.criteria.describe()}",
            "",
            f"  candidates {self.candidates:>7,}",
            f"  passed     {self.size:>7,}   ({self.pass_rate:.1%})",
            "",
            "  excluded by first failing test:",
        ]
        for reason in REJECTION_REASONS:
            count = self.rejected.get(reason, 0)
            if count:
                lines.append(f"    {reason:<22}{count:>7,}")
        if self.metrics is not None and not self.metrics.empty:
            kept = self.metrics[self.metrics["passed"]]
            if not kept.empty:
                lines += [
                    "",
                    "  of those kept:",
                    f"    median $vol   ${kept['dollar_volume'].median() / 1e6:>8.1f}m",
                    f"    median spread {kept['spread_bps'].median():>8.1f}bps",
                    f"    median price  ${kept['price'].median():>8.2f}",
                ]
        return "\n".join(lines)


class LiquidUniverseRepository:
    """Stores dated liquid-universe snapshots and answers as-of queries.

    Snapshots are immutable once written. A backtest that re-derives the
    universe every run from whatever the screen currently does is not
    reproducible, and worse, silently rewrites its own history when a threshold
    is tuned -- so the file is the record, and re-screening writes a new date
    rather than editing an old one.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, date: dt.date) -> Path:
        return self.root / f"{date:%Y-%m-%d}.parquet"

    def write(self, snapshot: Snapshot) -> Path:
        path = self.path_for(snapshot.as_of)
        frame = snapshot.metrics
        if frame is None:
            frame = pd.DataFrame({"symbol": snapshot.symbols, "passed": True})
        frame = frame.copy()
        tmp = path.with_suffix(".parquet.tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(path)

        meta = self.root / f"{snapshot.as_of:%Y-%m-%d}.json"
        meta.write_text(
            json.dumps(
                {
                    "as_of": str(snapshot.as_of),
                    "criteria": asdict(snapshot.criteria),
                    "candidates": snapshot.candidates,
                    "size": snapshot.size,
                    "rejected": snapshot.rejected,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return path

    def dates(self) -> list[dt.date]:
        out = []
        for path in self.root.glob("*.parquet"):
            try:
                out.append(dt.date.fromisoformat(path.stem))
            except ValueError:
                continue
        return sorted(out)

    def read(self, date: dt.date) -> pd.DataFrame:
        path = self.path_for(date)
        if not path.exists():
            raise FileNotFoundError(f"no liquid-universe snapshot for {date}")
        return pd.read_parquet(path)

    def as_of(self, date: dt.date) -> list[str]:
        """The universe in force on `date`: the latest snapshot at or before it.

        Never the nearest, which could be in the future. A backtest on
        2023-03-15 must use the universe that was knowable then, and rounding to
        the closest snapshot would hand it a membership list reflecting the
        liquidity of April.
        """
        known = self.dates()
        available = [d for d in known if d <= date]
        if not available:
            earliest = min(known) if known else "none"
            raise FileNotFoundError(
                f"no liquid-universe snapshot at or before {date}; "
                f"earliest is {earliest}"
            )
        frame = self.read(available[-1])
        if "passed" in frame.columns:
            frame = frame[frame["passed"]]
        return sorted(frame["symbol"].tolist())

    def turnover(self, first: dt.date, second: dt.date) -> dict[str, object]:
        """How much the universe changed between two snapshots.

        Membership churn is a cost. A name entering is one the strategy may now
        buy with no history of having ranked it; a name leaving may be a
        position needing closure for a reason unrelated to its signal. A screen
        that turns over 40% a month is generating trades by itself.
        """
        a, b = set(self.as_of(first)), set(self.as_of(second))
        entered, exited = b - a, a - b
        return {
            "from": first,
            "to": second,
            "size_from": len(a),
            "size_to": len(b),
            "entered": len(entered),
            "exited": len(exited),
            "retained": len(a & b),
            "turnover": (len(entered) + len(exited)) / max(len(a | b), 1),
            "entered_sample": sorted(entered)[:10],
            "exited_sample": sorted(exited)[:10],
        }
