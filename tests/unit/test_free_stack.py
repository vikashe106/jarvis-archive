"""The stacked free-tier layer: budgets, cache, fallback, de-duplication."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from jarvis.providers.free_stack import (
    BUDGETS,
    FreeStack,
    ProviderUnavailable,
    _Meter,
    dedupe_news,
)


def test_meter_enforces_per_minute_and_per_day(tmp_path) -> None:
    m = _Meter(tmp_path / "u.json")
    t0 = 1_000_000.0
    per_min = BUDGETS["massive"].per_minute
    assert all(m.take("massive", t0 + i) for i in range(per_min))
    assert not m.take("massive", t0 + per_min)          # minute full
    assert m.take("massive", t0 + 61 + per_min)         # a minute later: room again
    for i in range(BUDGETS["alphavantage"].per_day):
        m.take("alphavantage", t0 + i * 20)             # spread so per-minute never binds
    assert not m.take("alphavantage", t0 + 10_000)      # daily cap holds


def test_daily_counts_survive_a_restart(tmp_path) -> None:
    path = tmp_path / "u.json"
    m = _Meter(path)
    for i in range(3):
        m.take("fmp", 1_000_000 + i)
    assert _Meter(path).day["fmp"] == 3


def test_dedupe_merges_providers_and_keeps_sentiment() -> None:
    items = [
        {"provider": "finnhub", "headline": "Apple beats on iPhone!", "time": 2, "symbols": ["AAPL"]},
        {"provider": "massive", "headline": "Apple beats on iPhone", "time": 1,
         "symbols": ["AAPL", "MSFT"], "sentiment": 0.5},
        {"provider": "massive", "headline": "Other story", "time": 3, "symbols": []},
    ]
    out = dedupe_news(items)
    assert [n["headline"] for n in out] == ["Other story", "Apple beats on iPhone!"]
    merged = out[1]
    assert merged["providers"] == ["finnhub", "massive"]
    assert merged["sentiment"] == 0.5 and merged["symbols"] == ["AAPL", "MSFT"]


class FakeHttp:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def __call__(self, url, headers):
        self.calls.append(url)
        for fragment, (status, payload) in self.routes.items():
            if fragment in url:
                return status, json.dumps(payload).encode()
        return 404, b"{}"


def test_bars_fall_through_to_the_next_provider(tmp_path) -> None:
    http = FakeHttp({
        "twelvedata": (429, {}),
        "massive.com/v2/aggs": (200, {"results": [{"t": 1_756_684_800_000, "c": 10.0},
                                                  {"t": 1_756_771_200_000, "c": 11.0}]}),
    })
    stack = FreeStack({"twelvedata": "k", "massive": "k"}, tmp_path, http_get=http)
    series, provider = stack.daily_bars("TQQQ", dt.date(2025, 9, 1))
    assert provider == "massive" and list(series) == [10.0, 11.0]
    assert any("twelvedata" in c for c in http.calls)  # tried first, failed, fell through


def test_cache_serves_repeat_calls_without_spending_budget(tmp_path) -> None:
    http = FakeHttp({"most-actives": (200, [{"symbol": "X", "price": 1}]),
                     "biggest": (200, [])})
    stack = FreeStack({"fmp": "k"}, tmp_path, http_get=http)
    stack.movers()
    n = len(http.calls)
    stack.movers()
    assert len(http.calls) == n


def test_missing_key_and_missing_alpaca_secret_are_unavailable(tmp_path) -> None:
    stack = FreeStack({"alpaca_key": "only-half"}, tmp_path, http_get=FakeHttp({}))
    assert not stack.enabled("alpaca")
    with pytest.raises(ProviderUnavailable):
        stack.daily_bars("AAPL", dt.date(2025, 1, 1))
