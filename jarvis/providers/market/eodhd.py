"""EODHD: survivorship-complete daily bars for the raw-price store.

Why this provider exists: the insider-buying study could not price 755 of its
2,000 sampled events because their tickers had delisted, been reused, or never
reached the free feeds. EODHD carries ~60,000 delisted US listings alongside the
live ones, and measured against those 755 events it priced 668 unambiguously
(sample coverage 62% -> 96%). The names a survivorship-biased feed loses are
exactly the ones that make a backtest look better than it was.

**The adjustment seam, again.** `BarRepository` stores RAW prices with
`split_factor` and `div_cash` and derives adjusted series on read. EODHD fits
that design better than Webull does, because its `open/high/low/close` are raw
and splits and dividends come from their own endpoints. But one field breaks
the pattern: EODHD's `volume` is split-ADJUSTED while its `close` is raw.
Verified on AAPL around the 2020-08-31 4:1 split: the 2020-08-28 bar reads
close 499.23 (raw) with volume 187,629,916 (4 x the 46,907,479 shares that
actually traded). Stored as-is, every pre-split dollar-volume figure would be
inflated by the cumulative split ratio, and a $5m/day liquidity screen would
admit names that never traded that much. `to_store_rows` divides volume by the
product of every split after the bar, using ALL of the symbol's splits rather
than only those inside the requested window, since EODHD adjusts for splits
that happen after the window too.

**Reused tickers.** A delisted listing whose ticker was later reissued appears
as `CODE_old` (or `_old1`, `_old2`, ...). `candidate_codes` collects every
listing that ever traded under a ticker and `pick_listing` keeps the one whose
history brackets a given date. Two that both bracket it are reported as
ambiguous rather than guessed: an event matched to the wrong company is worse
than an event left out.

**The overflow sentinel: rows are dropped, not flagged.** For names with huge
cumulative reverse splits EODHD's `adjusted_close` overflows: it reads
999999.9999 and the row's raw `open/high/low/close` read a constant like 0.0016
or 1.5625, with near-zero volume. The raw prices are not independent of the
cap: EODHD derives them from the adjusted value. TNXP's splits after 2019
multiply to 1/640,000, and 999999.9999 / 640,000 = 1.5625 is exactly the close
on every sentinel day of 2019-2021 (XXII, 2015-2023, is sentinel throughout).
So a sentinel day is a day whose real price was ABOVE the cap, and the rows
between sentinels are a sample censored from above.

That decides drop-versus-flag. Flagging would need a column the store does not
have (`normalize_tiingo_rows` would discard it). Dropping only the sentinel rows
would leave interior holes on exactly the high-price days, and
`Coverage.missing_ranges` deliberately treats interior holes as holidays, so
the bias would be permanent and invisible. Instead `to_store_rows` drops every
row on or before the LAST sentinel in the payload and keeps the clean tail. A
dropped stretch then looks like history before the listing, which the store
already models. Splits dated in the dropped stretch are not stamped on the
first kept bar, for the same reason pre-window splits are not.
`get_daily_prices` raises `ProviderBadResponse` (not retryable) when nothing
survives, so a corrupt window is reported, not recorded as answered-and-empty.
`FreeStack._bars_eodhd` refuses any window containing a sentinel and falls
through to the next tier: its caller gets one contiguous series and has no way
to see a truncated start. Known limit: a window lying wholly inside a censored
era that happens to contain no sentinel row is indistinguishable from a clean
one and is stored as-is.

Auth is a query parameter (`api_token`); EODHD offers no header option. The
shared `HttpProvider._get` never puts a URL into an exception, which is what
keeps the token out of tracebacks.

Read-only: nothing here can place an order.
"""

from __future__ import annotations

import bisect
import datetime as dt
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from jarvis.core.enums import Provider
from jarvis.providers.clients import HttpProvider
from jarvis.providers.errors import ProviderBadResponse
from jarvis.providers.health import HealthStatus, ProviderHealth

__all__ = [
    "OVERFLOW_SENTINEL",
    "EodhdClient",
    "ListingMatch",
    "base_ticker",
    "candidate_codes",
    "eod_code",
    "is_overflow",
    "overflow_dates",
    "parse_split_ratio",
    "pick_listing",
    "to_store_rows",
]

EXCHANGE = "US"
# EODHD's adjusted_close caps at 999999.9999; anything at or above this is the
# cap, never a price (see module doc).
OVERFLOW_SENTINEL = 999_999.0
_OLD = re.compile(r"^(?P<base>.+?)(?P<old>_old\d*)?$", re.IGNORECASE)


# -- symbols -----------------------------------------------------------------


def eod_code(symbol: str) -> str:
    """`brk.b` -> `BRK-B.US`; `agc_OLD1` -> `AGC_old1.US`.

    EODHD writes share classes with a hyphen and keeps the `_old` suffix in
    lower case.
    """
    m = _OLD.match(symbol.strip())
    if not m:
        raise ValueError("empty symbol")
    base = m.group("base").upper().replace(".", "-")
    old = (m.group("old") or "").lower()
    return f"{base}{old}.{EXCHANGE}"


def base_ticker(code: str) -> str:
    """The ticker a listing traded under: `FSIC_old2` -> `FSIC`."""
    m = _OLD.match(code.strip().split(".")[0])
    return m.group("base").upper() if m else code.upper()


def candidate_codes(ticker: str, listings: Iterable[Mapping[str, Any]]) -> list[str]:
    """Every listing that ever traded as `ticker`, the current one first.

    `listings` is the concatenation of `list_symbols()` and
    `list_symbols(delisted=True)`.
    """
    want = ticker.strip().upper().replace(".", "-")
    codes = {row["Code"] for row in listings if row.get("Code") and base_ticker(row["Code"]) == want}
    return sorted(codes, key=lambda c: (c.upper() != want, c.upper()))


@dataclass(frozen=True)
class ListingMatch:
    status: str               # "unique" | "ambiguous" | "none"
    codes: tuple[str, ...]

    @property
    def code(self) -> str | None:
        return self.codes[0] if self.status == "unique" else None


def pick_listing(
    histories: Mapping[str, Sequence[dt.date]], on: dt.date, *, bars_after: int = 0
) -> ListingMatch:
    """Which listing was trading on `on`.

    A listing qualifies when it has at least one bar strictly before `on`, a bar
    on or after it, and `bars_after` further bars beyond that one. These are
    the conditions the insider study uses to price an event.
    """
    hits = []
    for code, dates in histories.items():
        ordered = sorted(dates)
        pos = bisect.bisect_left(ordered, on)
        if pos >= 1 and pos + bars_after < len(ordered):
            hits.append(code)
    if len(hits) == 1:
        return ListingMatch("unique", tuple(hits))
    return ListingMatch("ambiguous" if hits else "none", tuple(sorted(hits)))


# -- payload normalisation ---------------------------------------------------


def parse_split_ratio(text: Any) -> float | None:
    """`'4.000000/1.000000'` -> 4.0 (new shares per old share)."""
    try:
        new, old = (float(x) for x in str(text).split("/"))
    except ValueError:
        return None
    if new <= 0 or old <= 0:
        return None
    return new / old


def _num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None  # NaN -> None


def is_overflow(bar: Mapping[str, Any]) -> bool:
    """True when the row carries EODHD's adjusted_close overflow sentinel."""
    adj = _num(bar.get("adjusted_close"))
    return adj is not None and adj >= OVERFLOW_SENTINEL


def overflow_dates(bars: Iterable[Mapping[str, Any]]) -> list[str]:
    """Sorted dates (YYYY-MM-DD) of the rows that carry the sentinel."""
    return sorted(str(b["date"])[:10] for b in bars if b.get("date") and is_overflow(b))


def to_store_rows(
    bars: Sequence[Mapping[str, Any]],
    splits: Sequence[Mapping[str, Any]] = (),
    dividends: Sequence[Mapping[str, Any]] = (),
    *,
    since: dt.date | str | None = None,
) -> list[dict[str, Any]]:
    """EODHD payloads -> rows in the field shape `normalize_tiingo_rows` reads.

    - open/high/low/close: raw, as EODHD sends them.
    - volume: un-adjusted back to shares actually traded (see module doc).
    - splitFactor: the split ratio on the first bar on or after each split's
      ex-date, 1.0 elsewhere. Only splits dated on or after `since` (default:
      the first bar) are placed: an older split belongs to bars outside this
      window, and stamping it on the first bar here would invent a split in
      the store on every incremental fetch.
    - divCash: the UNADJUSTED dividend on its ex-date. EODHD's `value` field is
      split-adjusted; using it would understate pre-split dividends.
    - adjClose: EODHD's own `adjusted_close`, kept only so `verify_adjustment`
      can cross-check the store's derived series at ingest.
    - splitsAfter: product of every split after the bar, window or not. Not
      stored (the store re-derives it from `split_factor`); callers that want a
      split-adjusted close without a store divide `close` by it.

    Rows on or before the last overflow-sentinel row are dropped, the
    sentinel rows and the censored rows between them alike (see module doc);
    an all-sentinel payload yields [].
    """
    rows = sorted((b for b in bars if b.get("date")), key=lambda b: str(b["date"]))
    bad = overflow_dates(rows)
    cut = bad[-1] if bad else None
    if cut is not None:
        rows = [b for b in rows if str(b["date"])[:10] > cut]
    if not rows:
        return []
    dates = [str(b["date"])[:10] for b in rows]

    split_list: list[tuple[str, float]] = []
    for s in splits:
        ratio, day = parse_split_ratio(s.get("split")), s.get("date")
        if ratio and day and ratio != 1.0:
            split_list.append((str(day)[:10], ratio))
    split_list.sort()

    # Ratio applied at each bar: a split whose ex-date falls on a non-session
    # day lands on the next session.
    floor = str(since)[:10] if since is not None else dates[0]
    split_at: dict[int, float] = {}
    for day, ratio in split_list:
        # A split on or before the last sentinel belongs to a dropped bar.
        if day < floor or (cut is not None and day <= cut):
            continue
        i = bisect.bisect_left(dates, day)
        if i < len(dates):
            split_at[i] = split_at.get(i, 1.0) * ratio

    div_at: dict[str, float] = {}
    for d in dividends:
        amount = _num(d.get("unadjustedValue", d.get("value")))
        day = d.get("date")
        if amount is not None and day:
            div_at[str(day)[:10]] = div_at.get(str(day)[:10], 0.0) + amount

    # Product of every split with an ex-date strictly after each bar,
    # including splits after the last bar fetched.
    split_days = [day for day, _ in split_list]
    suffix = [1.0] * (len(split_list) + 1)
    for k in range(len(split_list) - 1, -1, -1):
        suffix[k] = suffix[k + 1] * split_list[k][1]

    out: list[dict[str, Any]] = []
    for i, (bar, day) in enumerate(zip(rows, dates, strict=True)):
        later = suffix[bisect.bisect_right(split_days, day)]
        volume = _num(bar.get("volume"))
        out.append({
            "date": day,
            "open": _num(bar.get("open")),
            "high": _num(bar.get("high")),
            "low": _num(bar.get("low")),
            "close": _num(bar.get("close")),
            "volume": round(volume / later) if volume is not None else None,
            "divCash": div_at.get(day, 0.0),
            "splitFactor": split_at.get(i, 1.0),
            "adjClose": _num(bar.get("adjusted_close")),
            "splitsAfter": later,
        })
    return out


# -- client ------------------------------------------------------------------


class EodhdClient(HttpProvider):
    """Paid EOD history including delisted US listings."""

    provider = Provider.EODHD
    role = "Survivorship-complete daily history (PAID)"
    base_url = "https://eodhd.com/api"
    credential_env_var = "EODHD_API_KEY"

    @property
    def credential(self) -> str | None:
        key = self.settings.eodhd_api_key
        return key.get_secret_value() if key else None

    def _params(self, **extra: Any) -> dict[str, Any]:
        return {"api_token": self.credential, "fmt": "json", **extra}

    async def _list(self, path: str, **params: Any) -> list[dict[str, Any]]:
        """GET a list endpoint; an unknown symbol (404) is an empty answer."""
        try:
            payload, _ = await self._get(path, params=self._params(**params))
        except ProviderBadResponse as exc:
            if exc.detail == "HTTP 404":
                return []
            raise
        if isinstance(payload, dict) and payload.get("error"):
            raise ProviderBadResponse(self.provider, str(payload["error"])[:120])
        if not isinstance(payload, list):
            raise ProviderBadResponse(self.provider, "expected a JSON list")
        return payload

    async def get_bars(
        self, symbol: str, start: dt.date, end: dt.date | None = None
    ) -> list[dict[str, Any]]:
        """EODHD's own daily rows (raw OHLC, split-adjusted volume)."""
        params: dict[str, Any] = {"from": start.isoformat(), "period": "d"}
        if end:
            params["to"] = end.isoformat()
        return await self._list(f"/eod/{eod_code(symbol)}", **params)

    async def get_splits(self, symbol: str) -> list[dict[str, Any]]:
        """Every split on record, unbounded: volume un-adjustment needs them all."""
        return await self._list(f"/splits/{eod_code(symbol)}")

    async def get_dividends(
        self, symbol: str, start: dt.date, end: dt.date | None = None
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"from": start.isoformat()}
        if end:
            params["to"] = end.isoformat()
        return await self._list(f"/div/{eod_code(symbol)}", **params)

    async def get_daily_prices(
        self, symbol: str, start: dt.date, end: dt.date | None = None
    ) -> list[dict[str, Any]]:
        """Store-ready rows; the method `BarRepository.ensure` calls.

        Three requests (bars, splits, dividends). Splits and dividends are only
        requested when bars came back, so a dead symbol costs one call.

        Raises `ProviderBadResponse` (not retryable) when every bar is on or
        before an overflow-sentinel row: returning [] would let the store
        record the window as answered and empty, and never ask again.
        """
        bars = await self.get_bars(symbol, start, end)
        if not bars:
            return []
        bad = overflow_dates(bars)
        if bad and not any(str(b.get("date") or "")[:10] > bad[-1] for b in bars):
            raise ProviderBadResponse(
                self.provider,
                f"{eod_code(symbol)}: {len(bad)} of {len(bars)} bars carry the adjusted_close "
                f"overflow sentinel ({bad[0]}..{bad[-1]}); no clean bars after it",
                retryable=False,
            )
        splits = await self.get_splits(symbol)
        dividends = await self.get_dividends(symbol, start, end)
        return to_store_rows(bars, splits, dividends, since=start)

    async def get_bulk_day(self, day: dt.date) -> list[dict[str, Any]]:
        """Every US listing's raw bar for `day` (code, OHLC, adjusted_close, volume).

        One request, billed at about 100 credits (measured 2026-12-13). The
        extended filter's `prev_close` is NOT used: measured the same day, it is
        returned only when `symbols=` is given (billed per symbol), and it is
        split-adjusted on an ex-date. Callers wanting the previous close fetch
        the previous session's bulk day instead. Callers must check `date`.
        """
        return await self._list(f"/eod-bulk-last-day/{EXCHANGE}", date=day.isoformat())

    async def get_bulk_actions(
        self, day: dt.date
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """(splits, dividends) with an ex-date of `day`, US-wide. Two requests."""
        splits = await self._list(f"/eod-bulk-last-day/{EXCHANGE}", type="splits",
                                  date=day.isoformat())
        dividends = await self._list(f"/eod-bulk-last-day/{EXCHANGE}", type="dividends",
                                     date=day.isoformat())
        return splits, dividends

    async def list_symbols(self, *, delisted: bool = False) -> list[dict[str, Any]]:
        """US listings: `Code`, `Name`, `Exchange`, `Type`, `Isin`, ...

        One request either way. Cache the result: it is ~50k rows live and
        ~60k delisted, and changes slowly.
        """
        params: dict[str, Any] = {"delisted": 1} if delisted else {}
        return await self._list(f"/exchange-symbol-list/{EXCHANGE}", **params)

    async def _probe(self) -> ProviderHealth:
        """Pull one week of SPY bars: proves auth and the data path together.

        Deliberately not `/user`, which would return the account holder's
        name and e-mail to a health report.
        """
        end = dt.date.today()
        bars = await self.get_bars("SPY", end - dt.timedelta(days=10), end)
        if not bars:
            return self._health(HealthStatus.DEGRADED, "authenticated but no SPY bars returned")
        # Only what this probe exercised; splits, dividends and the delisted
        # list are separate endpoints and are not claimed here.
        return self._health(
            HealthStatus.CONNECTED,
            f"SPY bars through {bars[-1].get('date')}",
            capabilities=("daily_eod",),
        )
