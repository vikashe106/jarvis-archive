"""Market context: macro readings and flags, filing events, news tagging, the event log, learning."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from jarvis.research import context as ctx

TODAY = dt.date(2026, 11, 29)


def _obs(values, start="2016-11-01", freq="7D"):
    dates = pd.date_range(start, periods=len(values), freq=freq)
    return [(d.date().isoformat(), float(v)) for d, v in zip(dates, values, strict=True)]


def test_series_summary_percentile_and_three_month_change():
    vals = list(range(1, 521))  # rising for ten years of weekly data
    m = ctx.summarize_series("BAMLH0A0HYM2", _obs(vals), today=TODAY)
    assert m.value == 520 and m.percentile_10y == pytest.approx(1.0, abs=0.01)
    assert m.change_3m == pytest.approx(13, abs=1)  # 13 weeks back
    empty = ctx.summarize_series("VIXCLS", [], today=TODAY)
    assert empty.value is None and empty.note.startswith("UNKNOWN")


def _reading(series, value, pct=None, chg=None):
    label, group = ctx.MACRO_SERIES[series]
    return ctx.MacroReading(series, label, group, value, "2026-11-26", pct, chg)


def test_regime_flags_follow_the_stated_rules():
    calm = [_reading("BAMLH0A0HYM2", 3.0, 0.3, 0.1), _reading("NFCI", -0.5), _reading("VIXCLS", 14.0),
            _reading("T10Y2Y", 0.5), _reading("UMCSENT", 80.0, 0.6), _reading("GDPNOW", 2.5)]
    assert ctx.regime_flags(calm) == ([], "benign")
    stressed = [_reading("BAMLH0A0HYM2", 3.8, 0.97, 1.14), _reading("NFCI", 0.2), _reading("VIXCLS", 26.8)]
    flags, label = ctx.regime_flags(stressed)
    assert label == "stressed" and len(flags) == 3
    watch = [_reading("T10Y2Y", -0.2)]
    assert ctx.regime_flags(watch)[1] == "watch"


SUBMISSIONS = {"cik": "1045810", "filings": {"recent": {
    "form": ["8-K", "4", "8-K", "10-Q", "8-K"],
    "filingDate": ["2026-11-23", "2026-11-22", "2026-11-17", "2026-08-26", "2026-01-02"],
    "acceptanceDateTime": ["2026-11-23T13:57:00.000Z", "2026-11-22T10:00:00.000Z", "2026-11-17T21:00:00.000Z",
                           "2026-08-26T20:00:00.000Z", "2026-01-02T12:00:00.000Z"],
    "items": ["5.02,9.01", "", "4.02", "", "2.02"],
    "accessionNumber": ["0001-26-1", "0001-26-2", "0001-26-3", "0001-26-4", "0001-26-5"]}}}


def test_filing_events_split_items_drop_exhibits_and_flag_red_items():
    ev = ctx.filing_events("NVDA", SUBMISSIONS, since=dt.datetime(2026, 11, 1, tzinfo=dt.UTC))
    kinds = [e.kind for e in ev]
    assert kinds == ["filing:8-K:5.02", "filing:form4", "filing:8-K:4.02"]  # 9.01 dropped, old 8-K excluded
    red = next(e for e in ev if e.kind.endswith("4.02"))
    assert red.materiality == "high" and red.direction == "negative" and red.confirmed
    assert "restatement" in red.title


@pytest.mark.parametrize("headline,kind,direction", [
    ("CF Industries to Acquire Mosaic's Faustina Ammonia Plant", "mna", "unknown"),
    ("Micron raises guidance on record DRAM pricing", "guidance", "positive"),
    ("Analyst downgrades Vistra after weak quarter", "analyst", "negative"),
    ("NVIDIA CEO steps down", "management", "unknown"),
    ("A quiet day for utilities", "other", "unknown"),
])
def test_headline_rules(headline, kind, direction):
    k, _, d = ctx.tag_headline(headline)
    assert k == kind and d == direction


def _item(title, when="2026-11-24T15:00:00+00:00"):
    return {"headline": title, "datetime": when, "source": "Test", "url": "u"}


def test_news_must_name_the_company_and_opinion_is_downgraded():
    names = ctx.aliases_for("CF", "CF INDUSTRIES HOLDINGS, INC.")
    out = ctx.news_events("CF", [_item("Fertilizer stocks rally as ammonia prices rise"),
                                 _item("3 Stocks to Buy Before CF Industries Reports"),
                                 _item("CF Industries to acquire ammonia plant")], [], names)
    assert [e.kind for e in out] == ["news:mention", "news:opinion", "news:mna"]
    assert [e.materiality for e in out] == ["low", "low", "high"]


def test_a_nearby_generic_disclosure_does_not_confirm_a_takeover():
    filing = ctx.Event("CF", "filing:8-K:7.01", "2026-11-24T19:49:00+00:00", "8-K", "SEC", "medium")
    out = ctx.news_events("CF", [_item("CF Industries to acquire ammonia plant")], [filing], ["cf"])
    assert not out[0].confirmed and out[0].related_filing == "SEC"
    late = ctx.news_events("CF", [_item("CF Industries to acquire ammonia plant", "2026-11-27T19:49:00+00:00")],
                           [filing], ["cf"])
    assert not late[0].confirmed and not late[0].related_filing


def test_event_log_appends_only_new_events(tmp_path):
    log = ctx.EventLog(tmp_path / "events.jsonl")
    e = ctx.Event("NVDA", "filing:8-K:5.02", "2026-11-23T13:57:00+00:00", "8-K item 5.02", "SEC", "high")
    assert len(log.add([e], now=dt.datetime(2026, 11, 23, 14, tzinfo=dt.UTC))) == 1
    assert log.add([e]) == []  # second sighting is not new
    rows = ctx.EventLog(tmp_path / "events.jsonl").read()
    assert len(rows) == 1 and rows[0]["first_seen"].startswith("2026-11-23T14")


def test_learn_enters_after_first_seen_and_withholds_small_samples():
    from jarvis.core.clock import trading_days_between
    idx = pd.to_datetime(trading_days_between(dt.date(2026, 1, 2), TODAY)[:120])
    spy = pd.Series(100.0, index=idx)
    stock = pd.Series(np.linspace(100, 160, 120), index=idx)  # steady 0.5/day drift
    closes = {"SPY": spy, "AAA": stock}.get
    events = [{"symbol": "AAA", "kind": "filing:8-K:2.02", "direction": "unknown",
               "time": f"{idx[i].date()}T20:00:00Z", "first_seen": f"{idx[i].date()}T21:00:00+00:00"} for i in range(0, 80, 2)]
    rows = {(r.kind, r.horizon): r for r in ctx.learn(events, closes, horizons=(5,), min_n=30)}
    r = rows[("filing:8-K:2.02", 5)]
    assert r.n == 40 and r.mean_excess > 0 and r.hit_rate == 1.0
    few = ctx.learn(events[:10], closes, horizons=(5,), min_n=30)[0]
    assert few.mean_excess is None and "needs 30" in few.note


def test_watchlist_merges_holdings_pipeline_and_manual_list(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "real/held_symbols.json").write_text(json.dumps({"symbols": ["NVDA", "VOO"]}))
    (tmp_path / "research/notes").mkdir(parents=True)
    (tmp_path / "research/notes/pipeline_2026-11-29.evidence.json").write_text(json.dumps(
        {"items": [{"key": "MU.weight", "value": 0.09}, {"key": "MU.pe", "value": 8.7}, {"key": "VOO.weight", "value": 0.24}]}))
    (tmp_path / "live").mkdir()
    (tmp_path / "live/watchlist.json").write_text(json.dumps(["amd", "NVDA"]))
    assert ctx.watchlist(tmp_path) == ["NVDA", "MU", "AMD"]  # funds left out, duplicates merged


def test_alert_text_lists_high_events_filings_first():
    evs = [ctx.Event("MU", "news:earnings", "2026-11-29T00:37:00+00:00", "Micron results", "News", "high"),
           ctx.Event("NVDA", "filing:8-K:5.02", "2026-11-23T13:57:00+00:00", "8-K item 5.02", "SEC", "high", confirmed=True),
           ctx.Event("CF", "news:analyst", "2026-11-27T12:33:00+00:00", "target change", "News", "medium")]
    text = ctx.alert_text(evs)
    assert text.splitlines()[0].startswith("NVDA [FILED]") and "CF" not in text and "UNVERIFIED" in text
