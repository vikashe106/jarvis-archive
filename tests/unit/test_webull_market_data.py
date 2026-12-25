"""The Webull bar feed, tested on the seams that can corrupt the price store.

Every test here runs against an injected fake client. None of them touches the
network or needs a credential, because the things worth pinning are the parsing
and the refusals, not Webull's uptime.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from jarvis.providers.market.webull import (
    BATCH_SYMBOLS,
    IP_RETRY_ATTEMPTS,
    MAX_COUNT,
    WebullError,
    WebullIpNotAllowed,
    WebullMarketData,
    WebullNotEntitled,
    WebullUnknownSymbols,
    _Pacer,
    _to_date,
)
from jarvis.storage.bars import SCHEMA_COLUMNS


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload


class FakeClient:
    """Records what it was asked for and replays a canned payload."""

    def __init__(self, payload=None, status_code=200):
        self.payload = payload if payload is not None else {"data": []}
        self.status_code = status_code
        self.calls: list[dict] = []

    def get_batch_history_bar(self, **kwargs):
        self.calls.append(kwargs)
        return FakeResponse(self.payload, self.status_code)

    def get_corp_action(self, **kwargs):
        self.calls.append(kwargs)
        return FakeResponse(self.payload, self.status_code)


def _bars_payload(symbol="AAPL", rows=2):
    base = dt.date(2026, 9, 17)
    return {
        "data": [
            {
                "symbol": symbol,
                "bars": [
                    {
                        "tradeTime": (base - dt.timedelta(days=i)).isoformat(),
                        "open": 100.0 + i,
                        "high": 101.0 + i,
                        "low": 99.0 + i,
                        "close": 100.5 + i,
                        "volume": 1_000_000 + i,
                    }
                    for i in range(rows)
                ],
            }
        ]
    }


def _feed(payload=None, status_code=200):
    client = FakeClient(payload, status_code)
    return WebullMarketData(client=client), client


def test_bars_come_back_in_the_stores_schema():
    """A frame that does not match SCHEMA_COLUMNS cannot be written at all."""
    feed, _ = _feed(_bars_payload())
    frames = feed.daily_bars(["AAPL"], count=2)

    assert "AAPL" in frames
    frame = frames["AAPL"]
    assert list(frame.columns) == SCHEMA_COLUMNS
    assert len(frame) == 2
    # Sorted ascending, because BarRepository merges on date order.
    assert frame["date"].is_monotonic_increasing


def test_appended_rows_declare_no_adjustment():
    """The append is only exact because these rows are genuinely unadjusted.

    Adjustment is retroactive, so the most recent bars carry no factor. If this
    ever changes, the store would be holding adjusted prices in a raw column.
    """
    feed, _ = _feed(_bars_payload())
    frame = feed.daily_bars(["AAPL"], count=2)["AAPL"]
    assert (frame["split_factor"] == 1.0).all()
    assert (frame["div_cash"] == 0.0).all()


def test_a_403_is_reported_as_an_entitlement_problem():
    """The most likely first failure, and the one with a non-obvious fix.

    Valid keys plus an in-app-only subscription look exactly like this, and
    saying "failed" would send the operator to check a typo instead of a
    purchase.
    """
    feed, _ = _feed({}, status_code=403)
    with pytest.raises(WebullNotEntitled) as caught:
        feed.daily_bars(["AAPL"])
    assert "in-app" in str(caught.value)


def test_other_http_errors_are_not_mistaken_for_entitlement():
    feed, _ = _feed({}, status_code=500)
    with pytest.raises(WebullError) as caught:
        feed.daily_bars(["AAPL"])
    assert not isinstance(caught.value, WebullNotEntitled)


def test_probe_separates_not_entitled_from_broken():
    entitled, _ = _feed(_bars_payload())
    ok, message = entitled.probe("AAPL")
    assert ok and "2 bars" in message

    denied, _ = _feed({}, status_code=403)
    ok, message = denied.probe("AAPL")
    assert not ok and message.startswith("NOT ENTITLED")


def test_backfill_sized_requests_are_refused():
    """Over the documented cap, fail loudly rather than silently truncating."""
    feed, _ = _feed(_bars_payload())
    with pytest.raises(WebullError) as caught:
        feed.daily_bars(["AAPL"], count=MAX_COUNT + 1)
    assert str(MAX_COUNT) in str(caught.value)


def test_symbols_are_batched_under_the_call_limit():
    feed, client = _feed(_bars_payload())
    feed.daily_bars([f"SYM{i}" for i in range(BATCH_SYMBOLS * 2 + 3)], count=1)
    assert len(client.calls) == 3
    assert all(len(c["symbols"]) <= BATCH_SYMBOLS for c in client.calls)


def test_an_empty_shortlist_makes_no_call():
    feed, client = _feed(_bars_payload())
    assert feed.daily_bars([]) == {}
    assert client.calls == []


def test_a_malformed_payload_yields_no_bars_rather_than_raising():
    """A shape change upstream must degrade, not take down a scheduled job."""
    for payload in ({"data": "not a list"}, {"unexpected": 1}, [], {"data": [{}]}):
        feed, _ = _feed(payload)
        assert feed.daily_bars(["AAPL"], count=1) == {}


def test_a_single_bad_bar_does_not_discard_the_good_ones():
    payload = _bars_payload(rows=2)
    payload["data"][0]["bars"].append({"tradeTime": "2026-09-18", "open": "oops"})
    feed, _ = _feed(payload)
    assert len(feed.daily_bars(["AAPL"], count=3)["AAPL"]) == 2


@pytest.mark.parametrize(
    "value,expected",
    [
        ("2026-09-17", dt.date(2026, 9, 17)),
        (1789000000000, dt.datetime.fromtimestamp(1789000000, dt.timezone.utc).date()),
        (dt.date(2026, 9, 17), dt.date(2026, 9, 17)),
        (None, None),
        ("not a date", None),
    ],
)
def test_timestamps_are_accepted_in_every_shape_webull_sends(value, expected):
    assert _to_date(value) == expected


def test_the_pacer_only_sleeps_when_the_window_is_full():
    slept: list[float] = []
    pacer = _Pacer(per_minute=3)
    for i in range(3):
        pacer.wait(now=float(i), sleep=slept.append)
    assert slept == []

    pacer.wait(now=3.0, sleep=slept.append)
    assert len(slept) == 1 and slept[0] == pytest.approx(57.0)


def test_splits_are_read_from_corporate_actions_not_from_bars():
    """The bars cannot carry a factor, so this is the only honest source."""
    payload = {
        "data": [
            {"instrumentId": "AAPL", "exDate": "2026-08-31", "splitRatio": 4.0},
            {"instrumentId": "AAPL", "exDate": "bad", "splitRatio": 2.0},
        ]
    }
    feed, _ = _feed(payload)
    splits = feed.fetch_splits(["AAPL"], dt.date(2026, 1, 1), dt.date(2026, 9, 19))
    assert splits == {"AAPL": [(dt.date(2026, 8, 31), 4.0)]}


def test_missing_credentials_name_the_distinction_that_causes_it(monkeypatch):
    """The error has to say which subscription, or it sends someone to the app.

    Settings is stubbed rather than relying on an empty .env: the first version
    of this test passed only while the developer machine had no Webull
    credentials, and started failing the moment real ones were added. A test
    whose result depends on the operator's .env is testing the .env.
    """

    class NoCredentials:
        webull_app_key = None
        webull_app_secret = None
        webull_region = "us"

    monkeypatch.setattr("jarvis.config.Settings", lambda: NoCredentials())

    with pytest.raises(WebullError) as caught:
        WebullMarketData()
    assert "developer.webull.com" in str(caught.value)


class TestClassify:
    """The three refusals that arrive as one SDK exception type.

    Each has a completely different fix -- register an address, run a setup
    script, buy a subscription -- so collapsing them into "auth failed" sends
    the operator to the wrong place. Real message text from the live API.
    """

    def test_ip_not_allowed_is_not_a_credential_problem(self, monkeypatch):
        monkeypatch.setattr(
            "jarvis.providers.market.webull.current_public_ip", lambda *a, **k: "1.2.3.4"
        )
        error = WebullMarketData.classify(
            Exception(
                "ServerException: HTTP Status: 401, Code: IP_NOT_ALLOWED, "
                "Msg: Access denied. The request IP does not match your "
                "configured settings."
            )
        )
        assert isinstance(error, WebullIpNotAllowed)
        text = str(error)
        # Must say it is NOT the credentials, or the operator re-checks keys.
        assert "not the credentials" in text
        assert "1.2.3.4" in text
        # IPv4-only matters: registering the v6 address would not help.
        assert "IPv4-only" in text

    def test_the_ip_message_survives_a_failed_ip_lookup(self, monkeypatch):
        """An error message is not worth an exception."""
        monkeypatch.setattr(
            "jarvis.providers.market.webull.current_public_ip", lambda *a, **k: None
        )
        error = WebullMarketData.classify(Exception("Code: IP_NOT_ALLOWED"))
        assert isinstance(error, WebullIpNotAllowed)
        assert "allowlist" in str(error)

    def test_invalid_token_points_at_the_setup_script(self):
        error = WebullMarketData.classify(
            Exception("Code: INVALID_TOKEN, Msg: Header x-access-token is missing")
        )
        assert "setup_webull_token.py" in str(error)
        assert not isinstance(error, WebullIpNotAllowed)

    def test_an_unrecognised_error_is_not_guessed_at(self):
        assert WebullMarketData.classify(Exception("something entirely new")) is None


class FlakyClient(FakeClient):
    """Refuses on the first `refusals` calls, exactly as the live API did."""

    def __init__(self, payload, refusals: int):
        super().__init__(payload)
        self.refusals = refusals
        self.attempts = 0

    def get_batch_history_bar(self, **kwargs):
        self.attempts += 1
        if self.attempts <= self.refusals:
            raise Exception(
                "ServerException: HTTP Status: 401, Code: IP_NOT_ALLOWED, "
                "Msg: Access denied. The request IP does not match your "
                "configured settings."
            )
        return super().get_batch_history_bar(**kwargs)


class TestIpRetry:
    """Only IP_NOT_ALLOWED is retried, because only it is actually transient.

    Measured on the live API: six identical calls from a verified-stable IP
    gave OK, OK, REFUSED, REFUSED, OK, OK. Webull's allowlist propagates
    unevenly across edge servers, so a refusal describes which server answered.
    """

    def test_a_transient_refusal_is_ridden_out(self, monkeypatch):
        monkeypatch.setattr("jarvis.providers.market.webull.time.sleep", lambda s: None)
        client = FlakyClient(_bars_payload(), refusals=2)
        feed = WebullMarketData(client=client)

        frames = feed.daily_bars(["AAPL"], count=2)
        assert "AAPL" in frames
        assert client.attempts == 3

    def test_a_genuinely_blocked_address_still_fails(self, monkeypatch):
        """Retrying must not turn a real misconfiguration into silence."""
        monkeypatch.setattr("jarvis.providers.market.webull.time.sleep", lambda s: None)
        monkeypatch.setattr(
            "jarvis.providers.market.webull.current_public_ip", lambda *a, **k: "9.9.9.9"
        )
        client = FlakyClient(_bars_payload(), refusals=99)
        feed = WebullMarketData(client=client)

        with pytest.raises(WebullIpNotAllowed) as caught:
            feed.daily_bars(["AAPL"], count=2)
        assert client.attempts == IP_RETRY_ATTEMPTS
        # The final message must distinguish the two causes.
        assert "all 3 attempts" in str(caught.value)
        assert "rather than propagation lag" in str(caught.value)

    def test_other_failures_are_not_retried(self):
        """A 403 or a bad token fails the same way twice; retrying wastes quota."""
        client = FakeClient({}, status_code=403)
        feed = WebullMarketData(client=client)

        with pytest.raises(WebullNotEntitled):
            feed.daily_bars(["AAPL"], count=2)
        assert len(client.calls) == 1


def test_the_live_response_shape_is_parsed():
    """The real payload nests `result` inside `result`, keyed on `time`.

    Recorded from the live API on 2026-09-19. Every key name written from the
    documentation beforehand was wrong, and the symptom was an empty dict rather
    than an error -- so this pins the shape that actually ships.
    """
    payload = {
        "result": [
            {
                "symbol": "AAPL",
                "instrument_id": "913256135",
                "delay_minutes": 0,
                "result": [
                    {
                        "time": "2026-09-18T04:00:00.000+0000",
                        "open": "337.905000",
                        "close": "336.130000",
                        "high": "338.490000",
                        "low": "332.530000",
                        "volume": "86588203",
                        "trading_session": "",
                    }
                ],
            }
        ]
    }
    feed, _ = _feed(payload)
    frame = feed.daily_bars(["AAPL"], count=1)["AAPL"]
    assert len(frame) == 1
    assert frame["close"].iloc[0] == pytest.approx(336.13)
    assert str(frame["date"].iloc[0]) == "2026-09-18"


class BadSymbolClient(FakeClient):
    """Rejects any batch containing `poison`, exactly as the live API does."""

    def __init__(self, payload, poison: str):
        super().__init__(payload)
        self.poison = poison
        self.batches: list[list[str]] = []

    def get_batch_history_bar(self, **kwargs):
        self.batches.append(list(kwargs["symbols"]))
        if self.poison in kwargs["symbols"]:
            raise Exception(
                "HTTP Status: 417, Code: INVALID_SYMBOL, Msg: The symbols does "
                f"not exist in the category. [{self.poison}]."
            )
        return super().get_batch_history_bar(**kwargs)


class TestUnknownSymbols:
    """One bad ticker must not cost the other nineteen.

    Observed live: ATAI is not in US_STOCK, and its batch returned nothing for
    any of the twenty symbols in it -- 20 of 200 symbols lost to one name.
    """

    def test_the_named_symbol_is_dropped_and_the_rest_retried(self):
        client = BadSymbolClient(_bars_payload(), poison="ATAI")
        feed = WebullMarketData(client=client)

        frames = feed.daily_bars(["AAPL", "ATAI", "MSFT"], count=2)
        assert "AAPL" in frames
        assert client.batches[0] == ["AAPL", "ATAI", "MSFT"]
        assert "ATAI" not in client.batches[1]
        assert feed.unknown_symbols == ["ATAI"]

    def test_a_batch_that_is_entirely_unknown_still_raises(self):
        client = BadSymbolClient(_bars_payload(), poison="ATAI")
        feed = WebullMarketData(client=client)
        with pytest.raises(WebullUnknownSymbols) as caught:
            feed.daily_bars(["ATAI"], count=2)
        assert caught.value.symbols == ["ATAI"]

    def test_the_offending_names_are_parsed_out_of_the_message(self):
        error = WebullMarketData.classify(
            Exception("Code: INVALID_SYMBOL, Msg: ... the category. [ATAI, FOO].")
        )
        assert isinstance(error, WebullUnknownSymbols)
        assert error.symbols == ["ATAI", "FOO"]

    def test_dropping_a_symbol_does_not_consume_an_ip_retry(self, monkeypatch):
        """Different failures, different budgets.

        If a symbol drop spent an IP attempt, a batch with two bad tickers
        would exhaust the retries and fail for the wrong reason.
        """
        monkeypatch.setattr("jarvis.providers.market.webull.time.sleep", lambda s: None)

        class TwoBad(FakeClient):
            def __init__(self, payload):
                super().__init__(payload)
                self.n = 0

            def get_batch_history_bar(self, **kwargs):
                self.n += 1
                for bad in ("AAA", "BBB"):
                    if bad in kwargs["symbols"]:
                        raise Exception(
                            f"Code: INVALID_SYMBOL, Msg: the category. [{bad}]."
                        )
                return super().get_batch_history_bar(**kwargs)

        client = TwoBad(_bars_payload())
        feed = WebullMarketData(client=client)
        frames = feed.daily_bars(["AAA", "BBB", "AAPL"], count=2)
        assert "AAPL" in frames
        assert sorted(feed.unknown_symbols) == ["AAA", "BBB"]


def test_batch_size_matches_the_measured_api_limit():
    """20, not 50. The live API rejects anything larger with HTTP 417."""
    assert BATCH_SYMBOLS == 20
