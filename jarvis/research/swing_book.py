"""Daily equity for the swing labels' next-open to future-open holding rule.

The ranking panel describes eligibility only. Bars must follow positions past
universe removal. Cash earns zero and dividends accrue as cash on the ex date.

Missing prices are never silently dropped and never filled with an invented
return. The default refuses to value a book with any hole. A caller may opt
into an explicit, reported `GapPolicy`:

* a vendor hole of at most `max_stale` sessions carries the last traded close
  as the mark (no return is booked until a real price arrives), and an exit
  whose open is missing waits for the next real open inside that window;
* a held name that stops trading for longer than that is closed at its last
  traded close times `terminal_recovery`, credited as cash on the first missing
  session and held to the slot's exit.

Registered events (`security_events.json`, dated and sourced) end a security
on its documented last trade regardless of policy: bars after it describe a
different instrument (BNKU) or are vendor placeholders. Zero-volume flat rows
that repeat the prior close are placeholders, not trades, and are removed.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from jarvis.paths import data_root
from jarvis.research.security_events import TerminalEvent, registered
from jarvis.storage.bars import BarRepository, apply_close_factor

COST_PER_SIDE = 0.001087


class MissingMark(ValueError):
    """The account cannot be valued without inventing a price."""


@dataclass(frozen=True)
class GapPolicy:
    """How holes in held names are valued. The default refuses all of them."""

    max_stale: int = 0
    terminal_recovery: float | None = None

    def __post_init__(self) -> None:
        if self.max_stale < 0:
            raise ValueError("max_stale must be nonnegative")
        if self.terminal_recovery is not None and not 0 <= self.terminal_recovery <= 1:
            raise ValueError("terminal_recovery must be in [0, 1]")


STRICT = GapPolicy()


def _placeholders(raw: pd.DataFrame) -> np.ndarray:
    if "volume" not in raw:
        return np.zeros(len(raw), dtype=bool)
    return (
        (raw["volume"].fillna(0) <= 0)
        & (raw["open"] == raw["close"])
        & (raw["close"] == raw["close"].shift(1))
        & ((raw["high"] == raw["low"]) if {"high", "low"} <= set(raw) else True)
    ).to_numpy(dtype=bool)


@dataclass
class PriceHistory:
    dates: list[dt.date]
    read: Callable[[str], pd.DataFrame]
    events: dict[str, TerminalEvent] = field(default_factory=dict)
    _cache: dict[str, np.ndarray] = field(default_factory=dict, init=False)

    @classmethod
    def local(cls, panel: pd.DataFrame) -> PriceHistory:
        repo = BarRepository(data_root() / "historical")
        first, last = panel["date"].min(), panel["date"].max()

        def read(symbol: str) -> pd.DataFrame:
            return repo.read(symbol, first, last, adjustment="split")

        sessions = read("SPY")["date"].tolist()
        if not sessions or sessions != sorted(set(panel["date"])):
            raise MissingMark("Ranking dates and local SPY sessions disagree")
        return cls(sessions, read, registered())

    def bars(self, symbol: str) -> np.ndarray:
        """Columns open, close, dividend per adjusted share; NaN where no trade."""
        if symbol not in self._cache:
            raw = self.read(symbol)
            if raw is None or raw.empty or raw["date"].duplicated().any():
                raise MissingMark(f"{symbol} has missing or duplicate history")
            raw = raw.reset_index(drop=True)
            # split_adjust applies splits strictly AFTER a date. Dividends must
            # be expressed in the same share units as adjusted opens and closes.
            frame = apply_close_factor(raw)
            frame["div_cash"] = raw["div_cash"].fillna(0) * raw["adj_close"] / raw["close"]
            dead = ~(raw["close"] > 0).to_numpy() | _placeholders(raw)
            event = self.events.get(symbol.upper())
            if event is not None:
                dead |= (pd.to_datetime(raw["date"]).dt.date > event.last_trade).to_numpy()
            frame.loc[dead, ["open", "close", "div_cash"]] = np.nan
            frame.loc[~(frame["open"] > 0), "open"] = np.nan
            aligned = frame.set_index("date").reindex(self.dates)
            self._cache[symbol] = aligned[["open", "close", "div_cash"]].to_numpy(dtype=float)
        return self._cache[symbol]


@dataclass
class SwingBook:
    dates: list[dt.date]
    gross: np.ndarray
    net: np.ndarray
    entries: int
    exits: int
    skipped_entries: int = 0
    stale_marks: int = 0
    delayed_exits: int = 0
    terminal: list[tuple[str, dt.date, str]] = field(default_factory=list)

    @property
    def open_cohorts(self) -> int:
        return self.entries - self.exits

    def data_report(self) -> str:
        kinds: dict[str, int] = {}
        for _, _, basis in self.terminal:
            kinds[basis] = kinds.get(basis, 0) + 1
        return (f"Data holes: {self.skipped_entries} entries skipped (no open), {self.stale_marks} stale "
                f"marks, {self.delayed_exits} delayed exits, {len(self.terminal)} terminal closes {kinds}.")


@dataclass
class _Path:
    marks: np.ndarray       # per share, at each held close
    income: np.ndarray      # cumulative distributions per share, aligned to marks
    exit_price: float       # per share sale or terminal value; nan if still open
    exit_income: float      # cumulative distributions per share through the exit
    stale: int = 0
    delayed: bool = False
    terminal: tuple[dt.date, str] | None = None


def _valid(x: float) -> bool:
    return bool(np.isfinite(x) and x > 0)


def _walk(symbol: str, b: np.ndarray, dates: list[dt.date], entry: int, held: int, exit_day: int,
          policy: GapPolicy, event: TerminalEvent | None) -> _Path:
    """Value one share bought at the entry open, day by day, under the policy."""
    n = len(dates)
    opens, closes, divs = b[:, 0], b[:, 1], np.nan_to_num(b[:, 2], nan=0.0)
    last = opens[entry]
    marks, income = np.empty(held), np.empty(held)
    cash = 0.0
    stale = 0
    terminal: tuple[dt.date, str] | None = None
    terminal_value = np.nan

    def close_out(t: int) -> float:
        nonlocal terminal
        if event is not None and dates[t] > event.last_trade:
            value = last if event.value_per_share is None else event.value_per_share
            terminal = (dates[t], f"registered {event.kind}" + (" (last close proxy)" if event.value_per_share is None else ""))
            return value
        if policy.terminal_recovery is None:
            raise MissingMark(f"Unresolved holding {symbol} on {dates[t]}")
        terminal = (dates[t], f"unregistered x{policy.terminal_recovery:g}")
        return last * policy.terminal_recovery

    def hole(t: int) -> int:
        k = t
        while k < n and not _valid(closes[k]):
            k += 1
        return k - t

    for k in range(held):
        t = entry + k
        if terminal is not None:
            marks[k], income[k] = terminal_value, cash
            continue
        if k:
            cash += divs[t]
        if _valid(closes[t]):
            last = closes[t]
        elif (event is None or dates[t] <= event.last_trade) and hole(t) <= policy.max_stale:
            stale += 1
        else:
            terminal_value = close_out(t)
            cash -= divs[t] if k else 0.0
            marks[k], income[k] = terminal_value, cash
            continue
        marks[k], income[k] = last, cash

    if exit_day >= n:
        return _Path(marks, income, np.nan, np.nan, stale, False, terminal)
    if terminal is not None:
        return _Path(marks, income, terminal_value, cash, stale, False, terminal)
    cash += divs[exit_day]
    if _valid(opens[exit_day]) and (event is None or dates[exit_day] <= event.last_trade):
        return _Path(marks, income, opens[exit_day], cash, stale, False, None)
    for j in range(1, policy.max_stale + 1):
        t = exit_day + j
        if t < n and _valid(opens[t]) and (event is None or dates[t] <= event.last_trade):
            return _Path(marks, income, opens[t], cash, stale, True, None)
    cash -= divs[exit_day]
    value = close_out(exit_day)
    return _Path(marks, income, value, cash, stale, False, terminal)


def simulate(
    panel: pd.DataFrame, select: Callable[[pd.DataFrame], pd.Index], horizon: int,
    *, prices: PriceHistory | None = None, cost: float = COST_PER_SIDE, policy: GapPolicy = STRICT,
) -> SwingBook:
    """Rotate one of h separately funded sleeves at each open.

    Each starts with 1/h cash. Sell exactly h sessions after buying. Reinvest
    only the cash in that sleeve. The last unfinished cohorts remain marked at
    the final close. The cost model charges each leg on actual traded notional
    (a terminal close-out is charged as a sale, which is conservative).
    """
    if horizon < 1 or not 0 <= cost < 1 or panel.empty:
        raise ValueError("Invalid holding period, cost or empty panel")
    if panel[["date", "symbol"]].isna().any().any() or panel.duplicated(["date", "symbol"]).any():
        raise ValueError("Missing or duplicate ranking keys")
    history = prices or PriceHistory.local(panel)
    dates = history.dates
    if dates != sorted(set(dates)) or sorted(set(panel["date"])) != dates:
        raise MissingMark("Ranking and price dates disagree")
    n = len(dates)
    nav = np.zeros((n, 2))
    capital = np.full((horizon, 2), 1.0 / horizon)
    nav[0] = capital.sum(axis=0)
    for day in range(1, min(horizon, n)):
        nav[day] = (horizon - day) / horizon  # slots that have never traded
    book = SwingBook([], np.empty(0), np.empty(0), 0, 0)
    for i, (_, group) in enumerate(panel.groupby("date", sort=True, observed=True)):
        entry = i + 1
        if entry == n:
            break
        slot = i % horizon
        exit_day = entry + horizon
        end = min(exit_day, n)
        held = end - entry
        names = list(select(group))
        if len(set(names)) != len(names):
            raise ValueError("Duplicate selection")
        paths = []
        for symbol in names:
            b = history.bars(symbol)
            if not _valid(b[entry, 0]) or (
                    (ev := history.events.get(symbol.upper())) is not None and dates[entry] > ev.last_trade):
                if policy == STRICT:
                    raise MissingMark(f"Unresolved holding {symbol} on {dates[entry]}")
                book.skipped_entries += 1  # no trade possible at this open: known at the time
                continue
            path = _walk(symbol, b, dates, entry, held, exit_day, policy, history.events.get(symbol.upper()))
            paths.append((symbol, b[entry, 0], path))
        if not paths:
            nav[entry:end] += capital[slot]
            continue
        book.entries += 1
        invested = capital[slot] / np.array([1.0, 1.0 + cost])
        weight = 1.0 / len(paths)
        per_dollar = np.zeros(held)
        proceeds = income = 0.0
        for symbol, price, path in paths:
            shares = weight / price
            per_dollar += shares * (path.marks + path.income)
            proceeds += shares * path.exit_price
            income += shares * path.exit_income
            book.stale_marks += path.stale
            book.delayed_exits += path.delayed
            if path.terminal is not None:
                book.terminal.append((symbol, *path.terminal))
        nav[entry:end] += per_dollar[:, None] * invested
        if exit_day < n:
            # Income is not a sale; only the price leg pays the exit cost.
            capital[slot] = invested * (proceeds * np.array([1.0, 1.0 - cost]) + income)
            book.exits += 1

    if not np.isfinite(nav).all() or (nav <= 0).any():
        raise MissingMark("Nonpositive or nonfinite portfolio valuation")
    returns = nav[1:] / nav[:-1] - 1
    book.dates, book.gross, book.net = dates[1:], returns[:, 0], returns[:, 1]
    return book


class Membership:
    """Point-in-time universe from dated snapshots: the latest at or before a date.

    The saved panels were built from `liquid_universe_biased_v1`, whose price
    and liquidity screens used later split information (audit A72). Filtering
    the ranking to the rebuilt snapshots removes those rows. It cannot add
    rebuilt members the panel never contained; `absent` counts them.
    """

    def __init__(self, root) -> None:
        from jarvis.storage.liquid_universe import LiquidUniverseRepository

        self.repo = LiquidUniverseRepository(root)
        self.snapshots = self.repo.dates()
        if not self.snapshots:
            raise MissingMark(f"No universe snapshots under {root}")
        self._sets: dict[dt.date, frozenset[str]] = {}

    def at(self, date: dt.date) -> frozenset[str]:
        import bisect

        i = bisect.bisect_right(self.snapshots, date) - 1
        if i < 0:
            raise MissingMark(f"No universe snapshot at or before {date}")
        snap = self.snapshots[i]
        if snap not in self._sets:
            frame = self.repo.read(snap)
            frame = frame[frame["passed"].astype(bool)] if "passed" in frame else frame
            self._sets[snap] = frozenset(frame["symbol"].astype(str))
        return self._sets[snap]

    def restrict(self, panel: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
        keep = np.fromiter((s in self.at(d) for d, s in zip(panel["date"], panel["symbol"], strict=True)),
                           dtype=bool, count=len(panel))
        members = set().union(*(self.at(d) for d in sorted(set(panel["date"]))))
        return panel[keep], {"rows_removed": int((~keep).sum()), "rows_kept": int(keep.sum()),
                             "members_absent_from_panel": len(members - set(panel["symbol"]))}
