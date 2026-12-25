"""Market-wide catalyst intake (jarvis/research/market_feeds.py), no network."""

from __future__ import annotations

import datetime as dt
import json
from types import SimpleNamespace

import httpx
import pandas as pd
from pydantic import SecretStr

from jarvis.research import market_feeds as mf
from jarvis.research.context import EventLog
from jarvis.research.universe import research_universe

NOW = dt.datetime(2026, 12, 14, 15, 0, tzinfo=dt.UTC)

ENTRY = """<entry>
<title>{form} - Example Corp ({cik:010d}) ({role})</title>
<link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/{cik}/x-index.htm"/>
<summary type="html">
 &lt;b&gt;Filed:&lt;/b&gt; 2026-12-14 &lt;b&gt;AccNo:&lt;/b&gt; {acc} &lt;b&gt;Size:&lt;/b&gt; 1 KB
{items}</summary>
<updated>{updated}</updated>
<id>urn:tag:sec.gov,2008:accession-number={acc}</id>
</entry>"""


def entry(cik=12345, acc="0000012345-26-000001", form="8-K", role="Filer",
          items=("2.02", "9.01"), updated="2026-12-14T09:30:00-05:00") -> str:
    lines = "".join(f"&lt;br&gt;Item {i}: text\n" for i in items)
    return ENTRY.format(cik=cik, acc=acc, form=form, role=role, items=lines, updated=updated)


def feed(*entries: str) -> str:
    return "<feed>" + "".join(entries) + "</feed>"


SECTORS = {
    "AAA": {"cik": "0000012345", "name": "Alpha Widgets Inc."},
    "BBB": {"cik": "0000054321", "name": "Beta Holdings Corp"},
    "CCC": {"cik": "0000099999", "name": "Gamma Tools"},
}
CIKS = mf.cik_map(SECTORS)


# -- SEC feed parsing -------------------------------------------------------------


def test_8k_items_map_like_the_per_company_path() -> None:
    events, unmapped = mf.parse_sec_current(feed(entry()), CIKS, {"AAA"})
    assert unmapped == 0
    assert [(e.symbol, e.kind, e.materiality, e.confirmed) for e in events] == [
        ("AAA", "filing:8-K:2.02", "high", True)]          # 9.01 (exhibits) dropped
    assert events[0].source == "SEC EDGAR 0000012345-26-000001"
    assert events[0].time == "2026-12-14T14:30:00+00:00"


def test_red_flag_item_is_negative() -> None:
    events, _ = mf.parse_sec_current(feed(entry(items=("4.02",))), CIKS, {"AAA"})
    assert events[0].direction == "negative"


def test_names_outside_the_universe_and_unknown_ciks_are_counted_not_kept() -> None:
    events, unmapped = mf.parse_sec_current(
        feed(entry(), entry(cik=77777, acc="0000077777-26-000001")), CIKS, {"BBB"})
    assert events == [] and unmapped == 1


def test_only_8k_filer_rows() -> None:
    page = feed(entry(form="10-Q"), entry(role="Subject"), entry(form="8-K/A", acc="0000012345-26-000002"))
    events, _ = mf.parse_sec_current(page, CIKS, {"AAA"})
    assert [e.source[-1] for e in events] == ["2"]


def test_share_classes_both_get_the_filing() -> None:
    ciks = mf.cik_map({"GOOG": {"cik": "1652044"}, "GOOGL": {"cik": "0001652044"}})
    events, _ = mf.parse_sec_current(feed(entry(cik=1652044)), ciks, {"GOOG", "GOOGL"})
    assert sorted(e.symbol for e in events) == ["GOOG", "GOOGL"]


def test_rotation_walks_the_whole_list_and_wraps() -> None:
    state: dict = {}
    names = list("ABCDE")
    assert mf.rotate(names, state, "k", 2) == ["A", "B"]
    assert mf.rotate(names, state, "k", 2) == ["C", "D"]
    assert mf.rotate(names, state, "k", 2) == ["E", "A"]
    assert mf.rotate([], state, "k", 2) == []


# -- earnings direction from numbers --------------------------------------------------


def _row(eps_a, eps_e, rev_a=None, rev_e=None, symbol="AAA", date="2026-12-10", hour="amc"):
    return {"symbol": symbol, "date": date, "hour": hour, "quarter": 4, "year": 2026,
            "epsActual": eps_a, "epsEstimate": eps_e, "revenueActual": rev_a, "revenueEstimate": rev_e}


def _direction(*row_args, **row_kw) -> str | None:
    ev = mf.earnings_events([_row(*row_args, **row_kw)], {"AAA"}, since=dt.date(2026, 12, 1))
    return ev[0].direction if ev else None


def test_beat_on_both_lines_is_positive() -> None:
    assert _direction(1.05, 1.00, 101, 100) == "positive"


def test_miss_on_both_lines_is_negative() -> None:
    assert _direction(0.90, 1.00, 99, 100) == "negative"
    # COST 2026-12-10 missed both, but EPS by only -1.8%: inside the threshold.
    assert _direction(4.93, 5.0201, 75_767, 75_976) == "unknown"


def test_mixed_or_small_or_incomplete_results_stay_unknown() -> None:
    assert _direction(3.91, 3.8908, 35_442, 35_588) == "unknown"   # AVGO: tiny beat, revenue miss
    assert _direction(1.01, 1.00, 101, 100) == "unknown"            # beat under 2%
    assert _direction(1.10, 1.00, None, None) == "unknown"          # no revenue estimate
    assert _direction(1.10, 1.00, 99, 100) == "unknown"             # EPS beat, revenue miss


def test_negative_estimates_use_their_magnitude() -> None:
    assert _direction(-0.40, -0.50, 101, 100) == "positive"         # loss narrower than expected


def test_unreported_outside_universe_or_old_rows_are_skipped() -> None:
    assert _direction(None, 1.00, 1, 1) is None
    assert _direction(1.10, 1.00, 1, 1, symbol="ZZZ") is None
    assert _direction(1.10, 1.00, 1, 1, date="2026-11-01") is None


def test_report_time_follows_the_session() -> None:
    bmo = mf.earnings_events([_row(1.1, 1, 1, 1, hour="bmo")], {"AAA"}, since=dt.date(2026, 12, 1))
    amc = mf.earnings_events([_row(1.1, 1, 1, 1, hour="amc")], {"AAA"}, since=dt.date(2026, 12, 1))
    assert bmo[0].time == "2026-12-10T12:00:00+00:00" and amc[0].time == "2026-12-10T21:05:00+00:00"


# -- one pass, every source mocked ---------------------------------------------------


def settings(**over):
    base = dict(sec_user_agent="test agent test@example.com",
                massive_api_key=SecretStr("m"), alpaca_api_key=SecretStr("a"),
                alpaca_api_secret=SecretStr("s"), finnhub_api_key=SecretStr("f"),
                eodhd_api_key=SecretStr("e"))
    base.update(over)
    return SimpleNamespace(**base)


def handler(fail: set[str] = frozenset()):
    calls: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        calls.append(host)
        if host in fail:
            return httpx.Response(503)
        if host == "www.sec.gov":
            return httpx.Response(200, text=feed(entry(updated="2026-12-14T09:55:00-05:00")))
        if host == "api.massive.com":
            return httpx.Response(200, json={"results": [
                {"title": "Beta Holdings beats estimates, raises outlook", "article_url": "u1",
                 "publisher": {"name": "Wire"}, "published_utc": "2026-12-14T14:40:00Z",
                 "tickers": ["BBB", "ZZZ"]}]})
        if host == "data.alpaca.markets":
            return httpx.Response(200, json={"news": [
                {"headline": "Gamma Tools wins order from Navy", "url": "u2", "source": "benzinga",
                 "created_at": "2026-12-14T14:45:00Z", "symbols": ["CCC"]}], "next_page_token": None})
        if host == "finnhub.io" and request.url.path.endswith("/calendar/earnings"):
            return httpx.Response(200, json={"earningsCalendar": [
                {"symbol": "AAA", "date": "2026-12-14", "hour": "bmo", "quarter": 4, "year": 2026,
                 "epsActual": 1.10, "epsEstimate": 1.00, "revenueActual": 105.0, "revenueEstimate": 100.0}]})
        if host == "finnhub.io":
            return httpx.Response(200, json=[])
        if host == "eodhd.com" and "s" not in request.url.params:
            return httpx.Response(200, json=[
                {"title": "BBB-B announces special dividend", "link": "https://x/1",
                 "date": "2026-12-14T15:00:00+00:00", "symbols": ["BBB.US", "ZZZ.LSE"]}])
        if host == "eodhd.com":
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    return handle, calls


def run(tmp_path, *, fail=frozenset(), cfg=None):
    data = tmp_path / "data"
    (data / "reference").mkdir(parents=True, exist_ok=True)
    (data / "reference/sectors.json").write_text(json.dumps(SECTORS), encoding="utf-8")
    handle, calls = handler(set(fail))
    health: dict = {}
    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        events, new = mf.collect_market(
            data, cfg or settings(), ["AAA", "BBB", "CCC"], log=EventLog(data / "live/catalysts.jsonl"),
            state_path=data / "live/state.json", health=health, http=http, now=lambda: NOW)
    return events, new, health["market"], calls, data


def test_one_pass_reads_every_source_and_classifies(tmp_path) -> None:
    _, new, report, _, _ = run(tmp_path)
    got = {(e.symbol, e.kind, e.materiality, e.direction) for e in new}
    assert ("AAA", "filing:8-K:2.02", "high", "unknown") in got
    assert ("BBB", "news:guidance", "high", "positive") in got
    assert ("CCC", "news:deal_product", "medium", "positive") in got
    assert ("AAA", "earnings:surprise", "high", "positive") in got
    assert set(report["ok"]) == {"sec_8k_feed", "massive", "alpaca", "earnings_calendar",
                                 "finnhub", "eodhd_wide", "eodhd_news"}
    assert report["universe"] == 3 and report["sec_filings"] == 1


def test_eodhd_symbols_keep_us_universe_listings_only() -> None:
    assert mf._eodhd_symbols(["BRK-B.US", "AAPL.US", "AAPL.LSE", "ZZZ.US"], {"BRK.B", "AAPL"}) == ["AAPL", "BRK.B"]


def test_second_pass_logs_nothing_new(tmp_path) -> None:
    run(tmp_path)
    _, new, _, _, _ = run(tmp_path)
    assert new == []


def test_a_failed_source_is_named_and_the_rest_still_run(tmp_path) -> None:
    _, new, report, _, _ = run(tmp_path, fail={"www.sec.gov"})
    assert report["failed"] == {"sec_8k_feed": "HTTPStatusError"}
    assert not [e for e in new if e.kind.startswith("filing:")]
    assert {e.symbol for e in new} == {"AAA", "BBB", "CCC"}   # AAA via the earnings calendar


def test_failure_reports_never_carry_urls_or_keys(tmp_path) -> None:
    _, _, report, _, _ = run(tmp_path, fail={"eodhd.com", "api.massive.com"})
    assert "api_token" not in json.dumps(report) and "apiKey" not in json.dumps(report)


def test_checkpoint_holds_when_the_wide_feeds_fail(tmp_path) -> None:
    _, _, _, _, data = run(tmp_path, fail={"www.sec.gov", "data.alpaca.markets"})
    assert "checkpoint" not in json.loads((data / "live/state.json").read_text())
    run(tmp_path)
    assert json.loads((data / "live/state.json").read_text())["checkpoint"] == NOW.isoformat()


def test_missing_keys_skip_sources_without_network(tmp_path) -> None:
    cfg = settings(massive_api_key=None, alpaca_api_key=None, finnhub_api_key=None,
                   eodhd_api_key=None, sec_user_agent=None)
    _, new, report, calls, _ = run(tmp_path, cfg=cfg)
    assert calls == [] and new == [] and report["ok"] == []


# -- the universe ------------------------------------------------------------------


def test_universe_is_watchlist_first_then_liquid_by_dollar_volume(tmp_path, monkeypatch) -> None:
    from jarvis.research import context

    data = tmp_path / "data"
    (data / "reference/liquid_universe").mkdir(parents=True)
    pd.DataFrame({"symbol": ["LOW", "HIGH", "OUT", "HELD"], "passed": [True, True, False, True],
                  "dollar_volume": [1e6, 9e9, 5e9, 2e6]}).to_parquet(
        data / "reference/liquid_universe/2026-06-30.parquet")
    monkeypatch.setattr(context, "watchlist", lambda _: ["HELD", "EXTRA"])
    assert research_universe(data) == ["HELD", "EXTRA", "HIGH", "LOW"]
    assert research_universe(data, limit=3) == ["HELD", "EXTRA", "HIGH"]
