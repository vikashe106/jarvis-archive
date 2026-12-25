"""Converting a filing's own currency to USD, at the rate on its filing date.

This closes ledger 46. A foreign private issuer files its financials in its home
currency; `market_cap` is `price * shares` in USD; dividing one by the other
inflates every valuation ratio by the exchange rate. TCOM showed a 124.9%
earnings yield, a 7.1x error, and the same trap reappeared twice more.

It has been worked around three times and never fixed. The workarounds all
DISCARD: `conviction.py` drops market-cap ratios for a non-USD filer, and
`rank_by_value_quality.py` requires USD reporting outright. Both are correct and
both cost the universe roughly 39 names, every Chinese ADR among them, purely
for being denominated in the wrong unit.

**Why this is buildable now and was not before.** Ledger 46 recorded that
repairing it needs an FX series the repo does not hold. That was wrong, and
CURRENT_TASK already corrects it: `FredClient` supports ALFRED vintages and FRED
publishes a daily rate for every currency the screen excludes. Nothing new has
to be bought or wired.

**Each fact converts at ITS OWN filing date, not at today's rate.** A 2019
filing in CNY converted at the 2026 rate is a different kind of wrong from the
one being fixed, and it would look entirely plausible. The whole point of a
point-in-time repository is that a number carries the date it was true.

**Direction is per series and is not guessable.** FRED quotes some pairs as
foreign-per-USD (`DEXCHUS`, 7.1 CNY per USD) and others as USD-per-foreign
(`DEXUSEU`, 1.08 USD per EUR). Dividing where you should multiply produces a
number wrong by the square of the rate, which for CNY is a factor of 50 -- and
it looks like a number, so nothing downstream would question it. The direction
is therefore declared explicitly per series rather than inferred from the id.

**A missing rate yields None, never an approximation.** Markets close, holidays
differ between countries, and a series can be discontinued. Carrying the last
known rate forward a few days is reasonable and is what `MAX_STALE_DAYS`
permits; inventing one beyond that is how a repaired number becomes a worse
number than the one it replaced.

**This does not fix the ADS ratio, and that is a different defect.** A
depositary receipt can represent several ordinary shares, so its share count and
its price refer to different securities. No exchange rate corrects that; see
`jarvis/apex/sharecount.py`, which measures it directly.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

from jarvis.paths import data_root
from typing import Iterable

__all__ = [
    "FX_SERIES",
    "MAX_STALE_DAYS",
    "FxRate",
    "FxTable",
    "load_fx_table",
    "to_usd",
]

CACHE_PATH = data_root() / "reference/fx_rates.json"

#: Most days a rate may be carried forward before it is treated as unknown.
#:
#: Foreign markets close on days the US does not, and vice versa, so an exact
#: date match would fail routinely on perfectly ordinary filings. Four days
#: covers a long weekend on either side. Beyond that the rate is not stale, it
#: is absent, and the honest answer is None.
MAX_STALE_DAYS = 4


@dataclass(frozen=True)
class FxSeries:
    """One FRED series and which way round it is quoted."""

    series_id: str
    #: True when the series is FOREIGN units per USD (DEXCHUS: 7.1 CNY = 1 USD).
    #: False when it is USD per foreign unit (DEXUSEU: 1.08 USD = 1 EUR).
    foreign_per_usd: bool
    label: str


#: The currencies the screen currently discards, each with its FRED series and
#: its direction. Direction is declared, never inferred: `DEXCHUS` and `DEXUSEU`
#: differ by the order of the country codes in the id, which is far too subtle a
#: thing to rest a factor-of-50 error on.
FX_SERIES: dict[str, FxSeries] = {
    "cny": FxSeries("DEXCHUS", True, "Chinese yuan per USD"),
    "twd": FxSeries("DEXTAUS", True, "Taiwan dollar per USD"),
    "cad": FxSeries("DEXCAUS", True, "Canadian dollar per USD"),
    "jpy": FxSeries("DEXJPUS", True, "Japanese yen per USD"),
    "chf": FxSeries("DEXSZUS", True, "Swiss franc per USD"),
    "dkk": FxSeries("DEXDNUS", True, "Danish krone per USD"),
    "inr": FxSeries("DEXINUS", True, "Indian rupee per USD"),
    "hkd": FxSeries("DEXHKUS", True, "Hong Kong dollar per USD"),
    "eur": FxSeries("DEXUSEU", False, "USD per euro"),
    "gbp": FxSeries("DEXUSUK", False, "USD per pound"),
}


@dataclass(frozen=True)
class FxRate:
    """One currency's rate on one date, already oriented as USD per unit."""

    currency: str
    on: dt.date
    usd_per_unit: float
    observed: dt.date
    series_id: str

    @property
    def carried_days(self) -> int:
        """How far the rate was carried forward to reach `on`."""
        return (self.on - self.observed).days


class FxTable:
    """Daily rates, oriented to USD-per-unit at construction.

    Orienting once here rather than at every call site is deliberate: the
    direction mistake is silent and expensive, so it is made in exactly one
    place and tested there.
    """

    def __init__(self, rates: dict[str, dict[dt.date, float]]) -> None:
        self._rates = rates

    @property
    def currencies(self) -> frozenset[str]:
        return frozenset(self._rates)

    def __len__(self) -> int:
        return sum(len(v) for v in self._rates.values())

    def rate(self, currency: str, on: dt.date) -> FxRate | None:
        """USD per unit of `currency` on `on`, carried forward if need be."""
        key = currency.lower()
        if key == "usd":
            return FxRate("usd", on, 1.0, on, "identity")
        series = self._rates.get(key)
        if not series:
            return None
        for back in range(MAX_STALE_DAYS + 1):
            probe = on - dt.timedelta(days=back)
            value = series.get(probe)
            if value:
                return FxRate(key, on, value, probe, FX_SERIES[key].series_id)
        return None

    def to_usd(self, value: float, currency: str, on: dt.date) -> float | None:
        """Convert, or return None. Never approximates."""
        found = self.rate(currency, on)
        if found is None:
            return None
        return value * found.usd_per_unit


def _orient(raw: float, series: FxSeries) -> float | None:
    """Turn a published quote into USD per foreign unit."""
    if raw <= 0:
        return None
    return (1.0 / raw) if series.foreign_per_usd else raw


def load_fx_table(path: Path | str | None = None) -> FxTable:
    """The cached rates, or an empty table.

    Empty means every conversion returns None, which is the behaviour before
    this existed: a non-USD filer's market-cap ratios are discarded rather than
    silently wrong. Degrading to the old, safe answer is the right failure.
    """
    target = Path(path) if path else CACHE_PATH
    if not target.exists():
        return FxTable({})
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return FxTable({})

    rates: dict[str, dict[dt.date, float]] = {}
    for currency, observations in (payload.get("rates") or {}).items():
        if currency not in FX_SERIES:
            continue
        table: dict[dt.date, float] = {}
        for day, value in (observations or {}).items():
            try:
                table[dt.date.fromisoformat(day)] = float(value)
            except (TypeError, ValueError):
                continue
        if table:
            rates[currency] = table
    return FxTable(rates)


def to_usd(
    value: float,
    currency: str,
    on: dt.date,
    table: FxTable | None = None,
) -> float | None:
    """Convenience wrapper over a loaded table."""
    return (table or load_fx_table()).to_usd(value, currency, on)


def save_fx_table(
    rates: dict[str, dict[dt.date, float]],
    path: Path | str | None = None,
) -> int:
    """Persist oriented rates. Values stored are already USD per unit."""
    target = Path(path) if path else CACHE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "oriented": "usd_per_unit",
        "written": dt.date.today().isoformat(),
        "rates": {
            currency: {day.isoformat(): value for day, value in sorted(table.items())}
            for currency, table in rates.items()
        },
    }
    target.write_text(json.dumps(payload), encoding="utf-8")
    return sum(len(v) for v in rates.values())


def orient_observations(
    currency: str, observations: Iterable[tuple[dt.date, object]]
) -> dict[dt.date, float]:
    """Orient a FRED series to USD-per-unit, dropping unusable points.

    FRED publishes a literal `.` for a day a market was shut, which parses to
    None upstream. Those are dropped rather than interpolated; the carry-forward
    in `FxTable.rate` is the only smoothing this module does.
    """
    series = FX_SERIES.get(currency.lower())
    if series is None:
        return {}
    out: dict[dt.date, float] = {}
    for day, raw in observations:
        if raw is None:
            continue
        try:
            oriented = _orient(float(raw), series)
        except (TypeError, ValueError):
            continue
        if oriented:
            out[day] = oriented
    return out
