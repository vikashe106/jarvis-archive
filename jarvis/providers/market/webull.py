"""Daily bars from the Webull OpenAPI, for a store that holds raw prices.

This exists to replace Tiingo as the daily price feed. It is deliberately NOT a
general Webull client: it fetches daily bars and corporate actions, because that
is what `BarRepository` needs and nothing else here reads market data.

**The adjustment seam is the whole reason this module is careful.**
`BarRepository` stores RAW prices plus `split_factor` and `div_cash`, and derives
the adjusted series on read. That design is load-bearing: `price_metrics` reads
the adjusted close for volatility and the 200-day, while the penny-stock filter
reads the RAW close, because a $3 floor is a statement about the price actually
quoted. Webull's daily bars arrive already adjusted ("previous weight" in the
SDK's wording) and carry no split factor at all.

Writing those straight into the store would put adjusted prices in the `close`
column and leave `split_factor` at 1.0, which reads as "this price was never
adjusted" while holding a price that was. Nothing would raise. This repository
has shipped that class of bug twice -- once in the backtester, once in a
research script that reported +5.7 billion percent per trade -- and both times
it looked fine until someone checked a split name by hand.

**What makes the incremental case safe.** Adjustment is retroactive: a split
rescales history, never the present. So for the most recent session, adjusted
and raw are the same number, and appending today's bar is exact. That is the
supported path here, and `daily_bars` is documented as an APPEND source.

**Backfill is refused rather than approximated.** Pulling years of Webull bars
into this store would import an adjusted history into a raw column, and no flag
on this class can make that correct. The 31,206 symbols already on disk were
backfilled from Tiingo and keep their raw prices; this module extends them
forward. `fetch_splits` exists so that when a split does occur, the factor is
recorded from `get_corp_action` and the existing raw history stays consistent.

**Subscription, not just credentials.** Webull treats an in-app market-data
subscription and an OpenAPI one as separate products, so valid keys with no
OpenAPI entitlement return 403 on the first bars call. `probe()` reports that as
its own status rather than as a generic failure, because the fix differs
completely: one is a typo, the other is a purchase.
"""

from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import pandas as pd

__all__ = [
    "BATCH_SYMBOLS",
    "RATE_LIMIT_PER_MINUTE",
    "WebullError",
    "WebullIpNotAllowed",
    "WebullUnknownSymbols",
    "WebullNotEntitled",
    "WebullMarketData",
    "current_public_ip",
]

#: Webull's published HTTP market-data ceiling: 300 requests per 60 seconds.
RATE_LIMIT_PER_MINUTE = 300

#: Symbols per `get_batch_history_bar` call.
#:
#: MEASURED, not guessed. The SDK documents no ceiling and 50 was a cautious
#: default; the live API rejects it outright with HTTP 417 ILLEGAL_PARAMETER,
#: "symbols size must be between 1 and 20". Every batch failed identically, so
#: this was cheap to find -- but it is the kind of limit that would have looked
#: like an outage rather than a parameter error had the message been vaguer.
#:
#: 20 keeps the full 2,258-name universe at ~113 calls, about 23 seconds against
#: the 300/minute tier.
BATCH_SYMBOLS = 20

#: Most daily bars one call will return. The SDK caps `count` at 1200.
MAX_COUNT = 1200

#: Attempts for an IP_NOT_ALLOWED refusal, which is measurably transient.
#:
#: Retrying an authorisation failure is normally wrong -- it will fail the same
#: way and only spends quota. This one is different, and it was measured rather
#: than assumed: on 2026-09-19, minutes after the address was allowlisted, six
#: identical calls from a verified-stable IP returned OK, OK, REFUSED, REFUSED,
#: OK, OK. The address never changed. Webull's allowlist propagates unevenly
#: across their edge servers, so a refusal is a statement about which server
#: answered, not about whether the address is permitted.
#:
#: Three attempts turns a 33% observed refusal rate into roughly 4%, and an
#: address that is genuinely not on the list still fails -- three times and then
#: loudly, which costs three calls out of a 300/minute budget.
IP_RETRY_ATTEMPTS = 3

#: Seconds between those attempts. Short: this is a different server answering,
#: not a rate limit unwinding, so there is nothing to wait out.
IP_RETRY_BACKOFF = 2.0


class WebullError(RuntimeError):
    """Any failure talking to Webull."""


class WebullNotEntitled(WebullError):
    """Credentials are valid but the OpenAPI market-data subscription is not.

    Kept distinct because an in-app Webull subscription produces exactly this
    and is the most likely way this integration fails on first contact.
    """


class WebullUnknownSymbols(WebullError):
    """One or more symbols are not in the requested category.

    Carries the offending names so a caller can drop them and retry, which
    matters because this arrives as a BATCH failure: one unknown ticker takes
    down the other nineteen with it. Observed live -- ATAI is not in US_STOCK,
    and its batch returned nothing for any of the twenty symbols in it.
    """

    def __init__(self, message: str, symbols: list[str]) -> None:
        super().__init__(message)
        self.symbols = symbols


class WebullIpNotAllowed(WebullError):
    """The request came from an IP the app registration does not permit.

    Webull's app registration carries an IP allowlist, so this arrives as a 401
    alongside genuine auth failures and reads like a bad credential. It is not:
    the signature verified, which is how the request got far enough to be
    rejected on its source address.

    **This one recurs on its own.** A residential connection's address is
    assigned by the ISP and changes on a lease renewal, a router reboot, or an
    outage. Nothing local changes, the allowlist silently stops matching, and an
    unattended scheduler simply stops receiving prices -- which is
    indistinguishable from a quiet market until something checks staleness.
    """


@dataclass
class _Pacer:
    """Keeps calls under the published ceiling without a global scheduler.

    Sleeps only when the window is actually full, so a small fetch pays
    nothing. `monotonic` is injectable for tests.
    """

    per_minute: int = RATE_LIMIT_PER_MINUTE
    _calls: list[float] = field(default_factory=list)

    def wait(self, *, now: float | None = None, sleep=time.sleep) -> None:
        current = time.monotonic() if now is None else now
        self._calls = [t for t in self._calls if current - t < 60.0]
        if len(self._calls) >= self.per_minute:
            pause = 60.0 - (current - self._calls[0])
            if pause > 0:
                sleep(pause)
            current = current + max(pause, 0.0)
            self._calls = [t for t in self._calls if current - t < 60.0]
        self._calls.append(current)


def _chunk(items: Sequence[str], size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield list(items[i : i + size])


class WebullMarketData:
    """Daily bars and corporate actions from the Webull OpenAPI.

    The SDK is imported lazily so that the repository, its tests and every
    command that does not touch Webull keep working when it is not installed.
    """

    def __init__(
        self,
        app_key: str | None = None,
        app_secret: str | None = None,
        region: str | None = None,
        *,
        client: Any | None = None,
        pacer: _Pacer | None = None,
    ) -> None:
        self._injected = client
        self._pacer = pacer or _Pacer()
        if client is None:
            from jarvis.config import Settings

            settings = Settings()
            key = app_key or (
                settings.webull_app_key.get_secret_value()
                if settings.webull_app_key
                else None
            )
            secret = app_secret or (
                settings.webull_app_secret.get_secret_value()
                if settings.webull_app_secret
                else None
            )
            if not key or not secret:
                raise WebullError(
                    "WEBULL_APP_KEY and WEBULL_APP_SECRET are not set; these are "
                    "the OpenAPI credentials from developer.webull.com, which an "
                    "in-app subscription does not provide"
                )
            self._key, self._secret = key, secret
            self._region = region or settings.webull_region
        else:
            self._key = self._secret = ""
            self._region = region or "us"
        self._market = None
        #: Symbols Webull rejected as not in the category, accumulated across
        #: calls so a caller can report them once rather than per batch.
        self.unknown_symbols: list[str] = []

    # -- plumbing ----------------------------------------------------------

    def _client(self):
        if self._injected is not None:
            return self._injected
        if self._market is None:
            try:
                from webull.core.client import ApiClient
                from webull.core.http.initializer.client_initializer import (
                    ClientInitializer,
                )
                from webull.data.quotes.market_data import MarketData
            except ImportError as exc:  # pragma: no cover - env dependent
                raise WebullError(
                    "the Webull SDK is not installed: pip install "
                    "webull-openapi-python-sdk"
                ) from exc

            api_client = ApiClient(self._key, self._secret, self._region)

            # Constructing the client does NOT attach the access token. The SDK
            # keeps a verified token in a file and only puts it on the client
            # inside this initializer, so skipping it sends every request
            # unauthenticated -- which comes back as INVALID_TOKEN and reads
            # exactly like never having run the setup at all. That is precisely
            # what happened on the first run after a successful verification:
            # "Token verified and stored" followed immediately by "no verified
            # access token".
            #
            # Safe to call on every construction. It passes the stored token to
            # create_token, and a token already NORMAL returns straight back
            # without re-verification, so this does not re-trigger the SMS
            # dance. It also refreshes a token approaching expiry, which is what
            # keeps an unattended scheduler alive.
            try:
                ClientInitializer.initializer(api_client)
            except Exception as exc:
                raise (self.classify(exc) or WebullError(str(exc))) from exc

            self._market = MarketData(api_client)
        return self._market

    @staticmethod
    def classify(error: BaseException) -> WebullError | None:
        """Turn an SDK exception into the specific thing that is wrong.

        The SDK raises one exception type for every server refusal, with the
        distinguishing code inside the message. Three of them have completely
        different fixes -- change a value, register an address, buy a
        subscription -- and telling them apart in one place keeps every caller
        from re-parsing the same string.
        """
        text = str(error)
        if "IP_NOT_ALLOWED" in text or "request IP does not match" in text:
            ip = current_public_ip()
            seen = f" This machine's public IPv4 is {ip}." if ip else ""
            return WebullIpNotAllowed(
                "Webull refused the request's source address, not the "
                f"credentials -- the signature verified.{seen} Add it to the IP "
                "allowlist on the app in Webull's API Application Management. "
                "Note api.webull.com is IPv4-only, so an IPv6 address is not "
                "the one to register. A residential address changes on its own, "
                "so expect this to recur."
            )
        if "INVALID_SYMBOL" in text or "does not exist in the category" in text:
            # The message names them in brackets: "... the category. [ATAI]."
            import re

            found = re.findall(r"\[([^\]]+)\]", text)
            names = [
                n.strip().upper()
                for group in found
                for n in group.split(",")
                if n.strip()
            ]
            return WebullUnknownSymbols(
                f"not in the requested category: {', '.join(names) or 'unnamed'}",
                names,
            )
        if "INVALID_TOKEN" in text or "x-access-token" in text:
            return WebullError(
                "no verified access token: run scripts/setup_webull_token.py"
            )
        if "403" in text or "PERMISSION" in text.upper():
            return WebullNotEntitled(
                "Webull returned 403. The credentials worked, so this is the "
                "OpenAPI market-data subscription: an in-app Level 1 or Level 2 "
                "subscription does not carry over to the API."
            )
        return None

    @staticmethod
    def _payload(response: Any) -> Any:
        """Unwrap an SDK response, turning a 403 into the entitlement error."""
        status = getattr(response, "status_code", None)
        if status == 403:
            raise WebullNotEntitled(
                "Webull returned 403 for market data. The credentials worked, so "
                "this is the OpenAPI market-data subscription: an in-app Level 1 "
                "or Level 2 subscription does not carry over to the API."
            )
        if status is not None and status >= 400:
            raise WebullError(f"Webull returned HTTP {status}")
        if hasattr(response, "json"):
            try:
                return response.json()
            except Exception as exc:  # pragma: no cover - defensive
                raise WebullError(f"Webull response was not JSON: {exc}") from exc
        return response

    def _call_with_retry(self, batch: list[str], *, category: str, count: str) -> Any:
        """One batch call, retrying only the refusal that is actually transient.

        Everything else -- a bad token, no entitlement, a malformed request --
        fails identically on a second attempt, so only IP_NOT_ALLOWED is
        retried and the rest are raised on sight.
        """
        last: BaseException | None = None
        batch = list(batch)
        # Dropping unknown symbols must not consume an IP retry: they are
        # different failures with different budgets.
        attempt = -1
        while True:
            attempt += 1
            if attempt >= IP_RETRY_ATTEMPTS:
                break
            self._pacer.wait()
            try:
                return self._client().get_batch_history_bar(
                    symbols=batch,
                    category=category,
                    timespan="D",
                    count=count,
                )
            except WebullError as exc:
                if not isinstance(exc, WebullIpNotAllowed):
                    raise
                last = exc
            except Exception as exc:
                classified = self.classify(exc) or WebullError(str(exc))
                if isinstance(classified, WebullUnknownSymbols):
                    # Drop the named symbols and retry the rest. Without this a
                    # single delisted or mis-categorised ticker costs the whole
                    # batch, which is 20 symbols of a 2,258-name refresh.
                    remaining = [s for s in batch if s.upper() not in classified.symbols]
                    if remaining and len(remaining) < len(batch):
                        self.unknown_symbols.extend(classified.symbols)
                        batch = remaining
                        continue
                    raise classified from exc
                if not isinstance(classified, WebullIpNotAllowed):
                    raise classified from exc
                last = classified
            if attempt < IP_RETRY_ATTEMPTS - 1:
                time.sleep(IP_RETRY_BACKOFF)
        raise WebullIpNotAllowed(
            f"{last} (refused on all {IP_RETRY_ATTEMPTS} attempts, so this is "
            "the allowlist itself rather than propagation lag)"
        )

    # -- bars --------------------------------------------------------------

    def daily_bars(
        self,
        symbols: Sequence[str],
        *,
        count: int = 5,
        category: str = "US_STOCK",
    ) -> dict[str, pd.DataFrame]:
        """Recent daily bars per symbol, as an APPEND source only.

        `count` is deliberately small by default. This extends a raw-price store
        forward a few sessions; it is not a backfill route, because Webull's
        daily bars are already adjusted and this store's `close` column is not.
        See the module docstring.

        Returns a frame per symbol in `BarRepository` schema. `split_factor` is
        1.0 and `div_cash` 0.0 on every row, which is true of the recent
        sessions this fetches and is why the append is exact: adjustment is
        retroactive, so the latest bar is never itself adjusted. A split landing
        in the fetched window is handled by `fetch_splits`, not here.
        """
        if not symbols:
            return {}
        if count > MAX_COUNT:
            raise WebullError(f"count {count} exceeds Webull's maximum of {MAX_COUNT}")

        # Strings, not the SDK's enum members. `BatchHistoricalBarsRequest` puts
        # whatever it is given straight into the JSON body, and an EasyEnum is
        # not serialisable -- passing `Category.US_STOCK` raises TypeError inside
        # the SDK's own encoder, several frames from anything that names it.
        out: dict[str, pd.DataFrame] = {}
        for batch in _chunk(list(symbols), BATCH_SYMBOLS):
            response = self._call_with_retry(
                batch, category=str(category), count=str(count)
            )
            for symbol, frame in self._parse_batch(self._payload(response)).items():
                out[symbol] = frame
        return out

    @staticmethod
    def _parse_batch(payload: Any) -> dict[str, pd.DataFrame]:
        """Shape Webull's batch response into per-symbol BarRepository frames.

        Tolerant of the two container shapes the API uses (a bare list, or a
        dict wrapping one) because the SDK returns whatever the endpoint sent
        and a shape change should degrade to "no bars", not a traceback.
        """
        # The live shape, confirmed 2026-09-19, nests `result` inside `result`:
        #
        #   {"result": [{"symbol": "AAPL",
        #                "result": [{"time": ..., "open": ..., ...}],
        #                "instrument_id": "913256135",
        #                "delay_minutes": 0}]}
        #
        # The other key names below were written from the documentation before
        # a real response was available and none of them matched. They are kept
        # because they cost nothing and a silently-renamed field is how this
        # returns empty instead of raising, but `result` is the real one.
        rows = payload
        if isinstance(payload, dict):
            for key in ("result", "data", "results", "list"):
                if isinstance(payload.get(key), list):
                    rows = payload[key]
                    break
        if not isinstance(rows, list):
            return {}

        out: dict[str, pd.DataFrame] = {}
        for entry in rows:
            if not isinstance(entry, dict):
                continue
            symbol = entry.get("symbol") or entry.get("instrumentSymbol")
            bars = (
                entry.get("result")
                or entry.get("bars")
                or entry.get("data")
                or entry.get("candles")
            )
            if not symbol or not isinstance(bars, list):
                continue
            records = []
            for bar in bars:
                if not isinstance(bar, dict):
                    continue
                stamp = (
                    bar.get("time")
                    or bar.get("tradeTime")
                    or bar.get("timestamp")
                    or bar.get("begins_at")
                    or bar.get("date")
                )
                date = _to_date(stamp)
                if date is None:
                    continue
                try:
                    records.append(
                        {
                            "date": date,
                            "open": float(bar["open"]),
                            "high": float(bar["high"]),
                            "low": float(bar["low"]),
                            "close": float(bar["close"]),
                            "volume": float(bar.get("volume") or 0.0),
                            # True of the recent sessions this fetches, and the
                            # reason the append is exact. Not true of history,
                            # which is why backfill is refused.
                            "div_cash": 0.0,
                            "split_factor": 1.0,
                        }
                    )
                except (KeyError, TypeError, ValueError):
                    continue
            if records:
                out[symbol.upper()] = pd.DataFrame(records).sort_values(
                    "date"
                ).reset_index(drop=True)
        return out

    # -- corporate actions -------------------------------------------------

    def fetch_splits(
        self, instrument_ids: Sequence[str], start: dt.date, end: dt.date
    ) -> dict[str, list[tuple[dt.date, float]]]:
        """Split events per instrument, so a raw store keeps its factors.

        Webull's bars cannot supply this -- they are pre-adjusted and carry no
        factor -- so it comes from the corporate-action endpoint instead. This
        is what lets an appended raw history stay correct across a split.
        """
        if not instrument_ids:
            return {}
        self._pacer.wait()
        response = self._client().get_corp_action(
            instrument_ids=list(instrument_ids),
            event_types=["SPLIT"],
            start_date=start.isoformat(),
            end_date=end.isoformat(),
        )
        payload = self._payload(response)
        rows = payload.get("data", payload) if isinstance(payload, dict) else payload
        out: dict[str, list[tuple[dt.date, float]]] = {}
        if not isinstance(rows, list):
            return out
        for entry in rows:
            if not isinstance(entry, dict):
                continue
            key = str(entry.get("instrumentId") or entry.get("symbol") or "").upper()
            date = _to_date(entry.get("exDate") or entry.get("effectiveDate"))
            ratio = entry.get("splitRatio") or entry.get("ratio")
            if not key or date is None or ratio is None:
                continue
            try:
                out.setdefault(key, []).append((date, float(ratio)))
            except (TypeError, ValueError):
                continue
        return out

    # -- health ------------------------------------------------------------

    def probe(self, symbol: str = "AAPL") -> tuple[bool, str]:
        """One cheap call, reporting entitlement separately from failure."""
        try:
            bars = self.daily_bars([symbol], count=2)
        except WebullNotEntitled as exc:
            return False, f"NOT ENTITLED: {exc}"
        except WebullError as exc:
            return False, f"FAILED: {exc}"
        if symbol.upper() not in bars:
            return False, f"no bars returned for {symbol}"
        return True, f"{len(bars[symbol.upper()])} bars for {symbol}"


def _to_date(value: Any) -> dt.date | None:
    """Webull stamps arrive as ms epochs, ISO strings, or dates. Accept all."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, (int, float)) or (
        isinstance(value, str) and value.isdigit()
    ):
        number = float(value)
        # Milliseconds since epoch if it is too large to be seconds.
        if number > 1e11:
            number /= 1000.0
        return dt.datetime.fromtimestamp(number, tz=dt.timezone.utc).date()
    try:
        return pd.to_datetime(value).date()
    except Exception:
        return None


def current_public_ip(timeout: float = 5.0) -> str | None:
    """This machine's public IPv4, for an error that needs to name it.

    IPv4 specifically: `api.webull.com` publishes no AAAA record, so the
    address Webull sees is always the v4 one, and printing a v6 address in an
    allowlist error would send someone to register the wrong string.

    Best-effort. An error message is not worth an exception, so every failure
    returns None and the message simply omits the address.
    """
    try:
        import httpx

        response = httpx.get("https://api.ipify.org", timeout=timeout)
        text = response.text.strip()
        return text if text and ":" not in text else None
    except Exception:
        return None
