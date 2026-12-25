"""EODHD provider: symbol handling, the volume seam, and the store round trip.

Offline. Payloads are copied from real EODHD responses (AAPL around its
2020-08-31 4:1 split) so the tests pin the provider's actual conventions, in
particular that `close` arrives RAW while `volume` arrives split-ADJUSTED.
"""

from __future__ import annotations

import datetime as dt
import json

import httpx
import pytest

from jarvis.config import SECRET_FIELDS, Settings
from jarvis.core.enums import Provider
from jarvis.providers.errors import ProviderBadResponse, ProviderTransportError
from jarvis.providers.free_stack import BUDGETS, FreeStack
from jarvis.providers.health import HealthStatus
from jarvis.providers.market.eodhd import (
    EodhdClient,
    base_ticker,
    candidate_codes,
    eod_code,
    parse_split_ratio,
    pick_listing,
    to_store_rows,
)
from jarvis.providers.quota import DEFAULT_BUDGETS, BudgetSpec, RequestBudget
from jarvis.storage.bars import BarRepository

TOKEN = "test-token-not-real"

# Real EODHD /eod rows for AAPL. 2020-08-28 is the last pre-split session.
AAPL_BARS = [
    {"date": "2020-08-27", "open": 508.57, "high": 509.94, "low": 495.33, "close": 500.04,
     "adjusted_close": 121.0599, "volume": 155552384},
    {"date": "2020-08-28", "open": 504.05, "high": 505.77, "low": 498.31, "close": 499.23,
     "adjusted_close": 120.8638, "volume": 187629916},
    {"date": "2020-08-31", "open": 127.58, "high": 131, "low": 126, "close": 129.04,
     "adjusted_close": 124.9626, "volume": 225702688},
    {"date": "2020-09-01", "open": 132.76, "high": 134.8, "low": 130.53, "close": 134.18,
     "adjusted_close": 129.9402, "volume": 152470142},
]
AAPL_SPLITS = [{"date": "2014-06-09", "split": "7.000000/1.000000"},
               {"date": "2020-08-31", "split": "4.000000/1.000000"}]
AAPL_DIVS = [{"date": "2020-08-07", "value": 0.205, "unadjustedValue": 0.82, "currency": "USD"}]


def run_sync(coro):
    """Step a coroutine with no event loop (the suite blocks socket pairs)."""
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("the coroutine awaited real I/O")


def client_with(handler) -> tuple[EodhdClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    settings = Settings(_env_file=None, eodhd_api_key=TOKEN)
    budget = RequestBudget({Provider.EODHD: BudgetSpec(provider=Provider.EODHD)})
    http = httpx.AsyncClient(transport=httpx.MockTransport(record))
    client = EodhdClient(settings, budget, client=http)
    client.max_retries = 0
    return client, seen


def routes(table: dict[str, object]):
    def handler(request: httpx.Request) -> httpx.Response:
        for fragment, payload in table.items():
            if fragment in request.url.path:
                if isinstance(payload, int):
                    return httpx.Response(payload, json={})
                return httpx.Response(200, content=json.dumps(payload))
        return httpx.Response(404, json={})
    return handler


# -- symbols -----------------------------------------------------------------


@pytest.mark.parametrize("symbol,code", [
    ("aapl", "AAPL.US"),
    ("BRK.B", "BRK-B.US"),
    ("AGC_OLD1", "AGC_old1.US"),
    ("fsic_old", "FSIC_old.US"),
])
def test_eod_code(symbol, code) -> None:
    assert eod_code(symbol) == code


def test_reused_ticker_candidates_put_the_live_listing_first() -> None:
    listings = [{"Code": "RDUS_old"}, {"Code": "RDUS"}, {"Code": "RDUSX"}, {"Code": "AGC_old2"},
                {"Code": "AGC_old1"}]
    assert candidate_codes("rdus", listings) == ["RDUS", "RDUS_old"]
    assert candidate_codes("AGC", listings) == ["AGC_old1", "AGC_old2"]
    assert base_ticker("AGC_old2.US") == "AGC"


def test_pick_listing_refuses_to_guess_between_two_live_histories() -> None:
    d = dt.date
    old = [d(2016, 1, 4), d(2016, 1, 5), d(2016, 1, 6), d(2016, 1, 7)]
    new = [d(2021, 3, 1), d(2021, 3, 2), d(2021, 3, 3)]
    match = pick_listing({"X_old": old, "X": new}, d(2016, 1, 5), bars_after=1)
    assert match.status == "unique" and match.code == "X_old"
    # The study's rule: a bar strictly before, and enough bars after.
    assert pick_listing({"X_old": old}, d(2016, 1, 4)).status == "none"
    assert pick_listing({"X_old": old}, d(2016, 1, 6), bars_after=2).status == "none"
    both = pick_listing({"A": old, "B": old}, d(2016, 1, 5))
    assert both.status == "ambiguous" and both.code is None and both.codes == ("A", "B")


# -- the volume seam ---------------------------------------------------------


def test_split_ratio_parsing() -> None:
    assert parse_split_ratio("4.000000/1.000000") == 4.0
    assert parse_split_ratio("1/10") == 0.1          # reverse split
    assert parse_split_ratio("garbage") is None
    assert parse_split_ratio("0/1") is None


def test_close_stays_raw_and_volume_is_unadjusted() -> None:
    rows = {r["date"]: r for r in to_store_rows(AAPL_BARS, AAPL_SPLITS, AAPL_DIVS)}
    pre, ex = rows["2020-08-28"], rows["2020-08-31"]
    assert pre["close"] == 499.23                    # raw, untouched
    # 187,629,916 split-adjusted shares were really 46,907,479 traded.
    assert pre["volume"] == 46_907_479
    assert ex["volume"] == 225_702_688               # on/after the ex-date: already raw
    assert ex["splitFactor"] == 4.0 and pre["splitFactor"] == 1.0
    assert pre["splitsAfter"] == 4.0 and ex["splitsAfter"] == 1.0
    # The 2014 split is before every bar, so it must not touch them.
    assert all(r["splitFactor"] in (1.0, 4.0) for r in rows.values())


def test_splits_after_the_window_still_unadjust_volume() -> None:
    later_split = [{"date": "2022-07-18", "split": "20.000000/1.000000"}]
    rows = to_store_rows(AAPL_BARS[2:], later_split)
    assert all(r["splitsAfter"] == 20.0 for r in rows)
    assert rows[0]["volume"] == round(225_702_688 / 20)
    assert all(r["splitFactor"] == 1.0 for r in rows)  # not inside the window


def test_unadjusted_dividend_is_used() -> None:
    bars = [{"date": "2020-08-06", "close": 455.61, "volume": 1},
            {"date": "2020-08-07", "close": 444.45, "volume": 1}]
    rows = to_store_rows(bars, AAPL_SPLITS, AAPL_DIVS)
    assert rows[1]["divCash"] == 0.82 and rows[0]["divCash"] == 0.0


def test_split_on_a_non_session_day_lands_on_the_next_bar() -> None:
    bars = [{"date": "2021-01-08", "close": 10.0}, {"date": "2021-01-11", "close": 5.0}]
    rows = to_store_rows(bars, [{"date": "2021-01-09", "split": "2/1"}])
    assert [r["splitFactor"] for r in rows] == [1.0, 2.0]


# -- client ------------------------------------------------------------------


def test_store_round_trip_through_bar_repository(tmp_path) -> None:
    client, seen = client_with(routes({"/eod/": AAPL_BARS, "/splits/": AAPL_SPLITS,
                                       "/div/": AAPL_DIVS}))
    store = BarRepository(tmp_path)
    report = run_sync(store.ensure(client, "AAPL", dt.date(2020, 8, 27), dt.date(2020, 9, 1)))
    assert report["status"] == "fetched" and report["added_rows"] == 4

    raw = store.read("AAPL", adjustment="none").set_index("date")
    adj = store.read("AAPL", adjustment="split").set_index("date")
    assert raw.loc[dt.date(2020, 8, 28), "close"] == 499.23
    assert raw.loc[dt.date(2020, 8, 28), "volume"] == 46_907_479
    assert adj.loc[dt.date(2020, 8, 28), "adj_close"] == pytest.approx(499.23 / 4)
    # Raw dollar volume is the liquidity number; check it is not 4x inflated.
    dollar = raw.loc[dt.date(2020, 8, 28), "close"] * raw.loc[dt.date(2020, 8, 28), "volume"]
    assert dollar == pytest.approx(23.4e9, rel=0.01)

    first = seen[0].url
    assert first.path == "/api/eod/AAPL.US"
    assert first.params["from"] == "2020-08-27" and first.params["to"] == "2020-09-01"
    assert first.params["fmt"] == "json" and first.params["api_token"] == TOKEN
    assert [r.url.path for r in seen] == ["/api/eod/AAPL.US", "/api/splits/AAPL.US",
                                         "/api/div/AAPL.US"]


def test_unknown_symbol_is_empty_and_costs_one_call() -> None:
    client, seen = client_with(routes({}))
    assert run_sync(client.get_daily_prices("ZZZZQ", dt.date(2020, 1, 1))) == []
    assert len(seen) == 1


def test_errors_never_carry_the_token() -> None:
    client, _ = client_with(routes({"/eod/": 500}))
    with pytest.raises(ProviderBadResponse) as bad:
        run_sync(client.get_bars("AAPL", dt.date(2020, 1, 1)))
    assert TOKEN not in str(bad.value)

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client, _ = client_with(refuse)
    with pytest.raises(ProviderTransportError) as down:
        run_sync(client.get_bars("AAPL", dt.date(2020, 1, 1)))
    assert TOKEN not in str(down.value) and TOKEN not in repr(down.value)


def test_symbol_lists_request_the_delisted_flag() -> None:
    client, seen = client_with(routes({"/exchange-symbol-list/US": [{"Code": "X_old"}]}))
    assert run_sync(client.list_symbols(delisted=True)) == [{"Code": "X_old"}]
    assert seen[0].url.params["delisted"] == "1"


def test_health_reports_missing_key_and_only_verified_capabilities() -> None:
    bare = EodhdClient(Settings(_env_file=None))
    assert run_sync(bare.health_check()).status == HealthStatus.MISSING

    client, seen = client_with(routes({"/eod/SPY.US": AAPL_BARS}))
    health = run_sync(client.health_check())
    assert health.status == HealthStatus.CONNECTED
    assert health.verified_capabilities == ("daily_eod",)
    assert all("/user" not in r.url.path for r in seen)  # never pulls account PII


# -- wiring ------------------------------------------------------------------


def test_key_is_a_secret_and_budgeted() -> None:
    assert "eodhd_api_key" in SECRET_FIELDS
    assert TOKEN not in repr(Settings(_env_file=None, eodhd_api_key=TOKEN))
    spec = DEFAULT_BUDGETS[Provider.EODHD]
    assert spec.per_day < 100_000 and spec.per_minute < 1_000   # under the published plan
    assert BUDGETS["eodhd"].per_day < 100_000


class FakeHttp:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def __call__(self, url, headers):
        self.calls.append(url)
        for fragment, payload in self.routes.items():
            if fragment in url:
                return 200, json.dumps(payload).encode()
        return 404, b"{}"


def test_free_stack_prefers_eodhd_and_adjusts_for_later_splits(tmp_path) -> None:
    http = FakeHttp({"eodhd.com/api/eod/": AAPL_BARS[2:],
                     "eodhd.com/api/splits/": [{"date": "2022-07-18", "split": "20/1"}]})
    stack = FreeStack({"eodhd": TOKEN, "twelvedata": "k"}, tmp_path, http_get=http)
    series, provider = stack.daily_bars("AAPL", dt.date(2020, 8, 31), dt.date(2020, 9, 1))
    assert provider == "eodhd"
    assert list(series) == pytest.approx([129.04 / 20, 134.18 / 20])
    assert not any("twelvedata" in c for c in http.calls)


def test_free_stack_without_an_eodhd_key_skips_it_silently(tmp_path) -> None:
    http = FakeHttp({"twelvedata": {"values": [{"datetime": "2025-09-02", "close": "10"}]}})
    stack = FreeStack({"twelvedata": "k"}, tmp_path, http_get=http)
    _, provider = stack.daily_bars("TQQQ", dt.date(2025, 9, 1))
    assert provider == "twelvedata"
    assert not any("eodhd" in c for c in http.calls)


def test_split_before_the_window_is_not_stamped_on_its_first_bar() -> None:
    rows = to_store_rows(AAPL_BARS, AAPL_SPLITS)
    assert rows[0]["splitFactor"] == 1.0              # not the 2014 7:1
    # A window starting on a weekend still catches a split dated that weekend.
    bars = [{"date": "2021-01-11", "close": 5.0}]
    split = [{"date": "2021-01-09", "split": "2/1"}]
    assert to_store_rows(bars, split, since=dt.date(2021, 1, 9))[0]["splitFactor"] == 2.0
    assert to_store_rows(bars, split)[0]["splitFactor"] == 1.0


# -- the overflow sentinel ---------------------------------------------------

# Real EODHD /eod rows for TNXP (cumulative reverse splits 1/640,000 after
# 2019): adjusted_close caps at 999999.9999 and the raw close is derived from
# the cap (999999.9999 / 640,000 = 1.5625). Rows between sentinels are real
# but censored from above. 2021-02-17 is the last sentinel.
TNXP_BARS = [
    {"date": "2015-06-01", "open": 0.0016, "high": 0.0016, "low": 0.0016, "close": 0.0016,
     "adjusted_close": 999999.9999, "volume": 0},
    {"date": "2020-01-10", "open": 1.5625, "high": 1.5625, "low": 1.5625, "close": 1.5625,
     "adjusted_close": 999999.9999, "volume": 1},
    {"date": "2020-01-13", "open": 1.5625, "high": 1.5625, "low": 1.41, "close": 1.45,
     "adjusted_close": 928000, "volume": 1},
    {"date": "2020-01-16", "open": 1.39, "high": 1.5625, "low": 1.39, "close": 1.5625,
     "adjusted_close": 999999.9999, "volume": 1},
    {"date": "2021-02-17", "open": 1.5625, "high": 1.5625, "low": 1.5625, "close": 1.5625,
     "adjusted_close": 999999.9999, "volume": 51},
    {"date": "2021-02-18", "open": 1.56, "high": 1.5625, "low": 1.39, "close": 1.46,
     "adjusted_close": 934400, "volume": 59},
    {"date": "2021-02-19", "open": 1.44, "high": 1.54, "low": 1.36, "close": 1.42,
     "adjusted_close": 908800, "volume": 36},
]
TNXP_SPLITS = [{"date": "2019-11-01", "split": "1.000000/10.000000"},
               {"date": "2022-05-17", "split": "1.000000/32.000000"},
               {"date": "2023-05-10", "split": "16.000000/100.000000"},
               {"date": "2024-06-10", "split": "1.000000/32.000000"},
               {"date": "2025-02-05", "split": "1.000000/100.000000"}]
# XXII is sentinel for its whole 2015-2023 history.
XXII_BARS = [
    {"date": "2023-12-28", "open": 0.0185, "high": 0.0185, "low": 0.0185, "close": 0.0185,
     "adjusted_close": 999999.9999, "volume": 0},
    {"date": "2023-12-29", "open": 0.0185, "high": 0.0185, "low": 0.0185, "close": 0.0185,
     "adjusted_close": 999999.9999, "volume": 0},
]


def test_sentinel_rows_and_the_censored_rows_between_them_are_dropped() -> None:
    rows = to_store_rows(TNXP_BARS, TNXP_SPLITS, since=dt.date(2015, 6, 1))
    assert [r["date"] for r in rows] == ["2021-02-18", "2021-02-19"]
    assert rows[0]["close"] == 1.46
    # Volume un-adjusted by the 640,000x of later reverse splits.
    assert rows[0]["volume"] == round(59 / 1.5625e-6)
    # The 2019 split sits in the dropped stretch: not stamped on the first kept bar.
    assert all(r["splitFactor"] == 1.0 for r in rows)
    assert to_store_rows(XXII_BARS) == []


def test_split_after_the_last_sentinel_still_lands_on_the_next_bar() -> None:
    bars = [{"date": "2021-01-08", "close": 1.0, "adjusted_close": 999999.9999},
            {"date": "2021-01-11", "close": 5.0, "adjusted_close": 5.0}]
    weekend = to_store_rows(bars, [{"date": "2021-01-09", "split": "2/1"}],
                            since=dt.date(2021, 1, 1))
    assert [r["splitFactor"] for r in weekend] == [2.0]
    same_day = to_store_rows(bars, [{"date": "2021-01-08", "split": "2/1"}],
                             since=dt.date(2021, 1, 1))
    assert [r["splitFactor"] for r in same_day] == [1.0]


def test_all_sentinel_history_raises_and_is_not_recorded(tmp_path) -> None:
    client, seen = client_with(routes({"/eod/": XXII_BARS, "/splits/": [], "/div/": []}))
    with pytest.raises(ProviderBadResponse) as bad:
        run_sync(client.get_daily_prices("XXII", dt.date(2023, 12, 1)))
    assert "overflow sentinel" in str(bad.value) and not bad.value.retryable
    assert TOKEN not in str(bad.value)
    assert len(seen) == 1                         # no splits/dividends spent on it

    store = BarRepository(tmp_path)
    with pytest.raises(ProviderBadResponse):
        run_sync(store.ensure(client, "XXII", dt.date(2023, 12, 1), dt.date(2023, 12, 29)))
    # Not cached as answered-and-empty, so it is asked again later.
    assert store.coverage("XXII").rows == 0
    assert store.coverage("XXII").missing_ranges(dt.date(2023, 12, 1), dt.date(2023, 12, 29))


def test_store_keeps_only_the_clean_tail(tmp_path) -> None:
    client, _ = client_with(routes({"/eod/": TNXP_BARS, "/splits/": TNXP_SPLITS, "/div/": []}))
    store = BarRepository(tmp_path)
    report = run_sync(store.ensure(client, "TNXP", dt.date(2015, 6, 1), dt.date(2021, 2, 19)))
    assert report["added_rows"] == 2
    raw = store.read("TNXP", adjustment="none")
    assert list(raw["close"]) == [1.46, 1.42]
    assert 1.5625 not in set(raw["close"]) and 0.0016 not in set(raw["close"])


def test_free_stack_falls_through_past_a_sentinel_window(tmp_path) -> None:
    http = FakeHttp({"eodhd.com/api/eod/": TNXP_BARS,
                     "twelvedata": {"values": [{"datetime": "2021-02-18", "close": "1.46"}]}})
    stack = FreeStack({"eodhd": TOKEN, "twelvedata": "k"}, tmp_path, http_get=http)
    _, provider = stack.daily_bars("TNXP", dt.date(2015, 6, 1), dt.date(2021, 2, 19))
    assert provider == "twelvedata"
    assert not any("eodhd.com/api/splits/" in c for c in http.calls)

    alone = FreeStack({"eodhd": TOKEN}, tmp_path / "b",
                      http_get=FakeHttp({"eodhd.com/api/eod/": XXII_BARS}))
    from jarvis.providers.free_stack import ProviderUnavailable
    with pytest.raises(ProviderUnavailable, match="overflow sentinel"):
        alone.daily_bars("XXII", dt.date(2023, 12, 1), dt.date(2023, 12, 29))
