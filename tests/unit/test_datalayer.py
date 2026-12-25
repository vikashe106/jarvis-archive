"""The shared data layer: freshness, broker fallback, and saying where data came from."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from jarvis.datalayer import DataLayer, available
from jarvis.storage.bars import BarRepository

TODAY = dt.date(2026, 11, 30)  # a Monday


def _write_bars(root, symbol, last: dt.date, n: int = 30):
    dates = pd.bdate_range(end=pd.Timestamp(last), periods=n)
    frame = pd.DataFrame({
        "date": [d.date() for d in dates], "open": 10.0, "high": 11.0, "low": 9.0,
        "close": [10.0 + i * 0.1 for i in range(n)], "volume": 1000,
        "div_cash": 0.0, "split_factor": 1.0,
    })
    path = BarRepository(root / "historical").path_for(symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)


class FakeBroker:
    def __init__(self, series=None, fail=False):
        self.calls = []
        self.series = series or {}
        self.fail = fail

    def __call__(self, symbols, days):
        self.calls.append(list(symbols))
        if self.fail:
            raise ConnectionError("broker down")
        return {s: self.series[s] for s in symbols if s in self.series}


def _broker_series(last=TODAY):
    idx = pd.bdate_range(end=pd.Timestamp(last), periods=20)
    return pd.Series(range(20), index=idx, dtype=float)


def test_fresh_bar_store_is_used_and_named(tmp_path):
    _write_bars(tmp_path, "AAA", dt.date(2026, 11, 27))
    broker = FakeBroker()
    p = DataLayer(tmp_path, settings=object(), broker=broker, today=TODAY).closes("AAA")
    assert p.known and p.source == "bar store close 2026-11-27"
    assert broker.calls == []


def test_stale_store_falls_back_to_the_broker_whole_series(tmp_path):
    _write_bars(tmp_path, "AAA", dt.date(2026, 9, 17))
    broker = FakeBroker({"AAA": _broker_series()})
    p = DataLayer(tmp_path, settings=object(), broker=broker, today=TODAY).closes("AAA")
    assert p.source.startswith("Robinhood daily bars")
    assert p.last_date == TODAY
    assert len(p.series) == 20  # the broker's series, not spliced onto the store's


def test_stale_and_no_broker_is_unknown_with_the_reason(tmp_path):
    _write_bars(tmp_path, "AAA", dt.date(2026, 9, 17))
    p = DataLayer(tmp_path, settings=object(), broker=None, today=TODAY).closes("AAA")
    assert not p.known and "bar store ends 2026-09-17" in p.source and p.last is None


def test_broker_failure_is_a_reason_not_a_crash(tmp_path):
    p = DataLayer(tmp_path, settings=object(), broker=FakeBroker(fail=True), today=TODAY).closes("ZZZ")
    assert not p.known and "ConnectionError" in p.source


def test_closes_many_makes_one_broker_call_for_all_stale_symbols(tmp_path):
    _write_bars(tmp_path, "FRESH", dt.date(2026, 11, 27))
    _write_bars(tmp_path, "OLD", dt.date(2026, 9, 17))
    broker = FakeBroker({"OLD": _broker_series(), "NEW": _broker_series()})
    out = DataLayer(tmp_path, settings=object(), broker=broker, today=TODAY).closes_many(
        ["FRESH", "OLD", "NEW", "GONE"])
    assert broker.calls == [["OLD", "NEW", "GONE"]]
    assert out["FRESH"].source.startswith("bar store")
    assert out["OLD"].source.startswith("Robinhood") and out["NEW"].known
    assert not out["GONE"].known


def test_ohlcv_never_substitutes_a_close_only_series(tmp_path):
    _write_bars(tmp_path, "AAA", dt.date(2026, 9, 17))
    layer = DataLayer(tmp_path, settings=object(), broker=FakeBroker({"AAA": _broker_series()}),
                      today=TODAY)
    assert layer.ohlcv("AAA") is None
    _write_bars(tmp_path, "BBB", dt.date(2026, 11, 27))
    frame = layer.ohlcv("BBB")
    assert {"open", "high", "low", "adj_close", "volume"} <= set(frame.columns)


def test_available_needs_both_bars_and_filings(tmp_path):
    assert not available(tmp_path)
    _write_bars(tmp_path, "SPY", dt.date(2026, 11, 27))
    assert not available(tmp_path)
    (tmp_path / "fundamentals").mkdir()
    assert available(tmp_path)


def test_unknown_ticker_has_no_company(tmp_path):
    assert DataLayer(tmp_path, settings=object(), broker=None, today=TODAY).company("ZZZ") is None


@pytest.mark.parametrize("obs,expected", [([("2026-11-25", 4.85)], (4.85, "FRED DGS10 2026-11-25")),
                                          ([], (None, "UNKNOWN: FRED DGS10 returned nothing"))])
def test_fred_reports_its_date_or_why_not(tmp_path, obs, expected):
    layer = DataLayer(tmp_path, settings=object(), broker=None, today=TODAY)

    class Stack:
        def fred(self, series, start):
            return obs

    layer._stack = Stack()
    assert layer.fred("DGS10") == expected
