"""Offline acceptance of the catalyst -> brief -> outcome path."""
import asyncio
import datetime as dt
import json
import socket
import sqlite3
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from jarvis.apex.optionsfeed import OptionSurface, _usable_quote, record_surface
from jarvis.core.clock import trading_days_between
from jarvis.execution.journal import ShadowJournal
from jarvis.research import context as ctx
from jarvis.research import followup as fu
from jarvis.storage.event_archive import ArchivedEvent, EventArchive
from scripts import collect_events, run_scheduler

SEEN = dt.datetime.fromisoformat("2026-01-06T01:00:00+00:00")
NOW = dt.datetime.fromisoformat("2026-02-10T23:00:00+00:00")
DAYS = trading_days_between(dt.date(2026, 1, 6), NOW.date())
BARS = {s: {day: 100.0 + (i if s == "AAA" else 0) for i, day in enumerate(DAYS)}
        for s in ("AAA", "SPY")}
EVENT = {"id": "example", "symbol": "AAA", "kind": "filing:8-K:4.02",
         "title": "SYNTHETIC restatement", "time": "2026-01-05T23:00:00+00:00",
         "source": "synthetic fixture", "first_seen": SEEN.isoformat(), "materiality": "high"}

# Captured at import, before the autouse `no_network` fixture replaces it.
_REAL_CONNECT = socket.socket.connect


def _self_pipe(family=socket.AF_INET, type=socket.SOCK_STREAM, proto=0):
    """The stdlib Windows `socketpair` fallback, connecting only to the loopback
    listener it has just created. An asyncio event loop needs this self-pipe on
    Windows; on macOS/Linux `socketpair` is native and never calls connect."""
    lsock = socket.socket(family, type, proto)
    try:
        lsock.bind(("127.0.0.1", 0))
        lsock.listen(1)
        csock = socket.socket(family, type, proto)
        try:
            _REAL_CONNECT(csock, lsock.getsockname())
            ssock, _ = lsock.accept()
        except BaseException:
            csock.close()
            raise
    finally:
        lsock.close()
    return ssock, csock


@pytest.fixture
def event_loop_self_pipe(monkeypatch):
    """Let `asyncio.run` build its loop on Windows. Outbound sockets stay blocked."""
    if sys.platform == "win32":
        monkeypatch.setattr(socket, "socketpair", _self_pipe)


def test_the_self_pipe_fixture_still_blocks_the_network(event_loop_self_pipe):
    async def nothing():
        return 7

    assert asyncio.run(nothing()) == 7
    with pytest.raises(AssertionError, match="network access attempted"):
        socket.create_connection(("192.0.2.1", 443))
    with socket.socket() as s, pytest.raises(AssertionError, match="network access attempted"):
        s.connect(("192.0.2.1", 443))


def test_frozen_observations_no_time_travel_and_retry(tmp_path):
    path = tmp_path / "events.sqlite3"
    malformed = {**EVENT, "id": "bad", "first_seen": ""}
    rows = [EVENT, malformed, EVENT]
    assert fu.update(path, rows, SEEN, BARS.get) == dict(new=2, measured=0, pending_or_missing=3)
    assert fu.update(path, rows, NOW, BARS.get)["measured"] == 3
    assert fu.update(path, rows, NOW, BARS.get)["measured"] == 0
    with sqlite3.connect(path) as db:
        saved = json.loads(db.execute("SELECT body FROM outcomes WHERE h=5").fetchone()[0])
        assert saved["entry"] == "2026-01-06" and saved["end"] == "2026-01-13"
        assert saved["excess"] == pytest.approx(0.05 - 21.6 / 10000)
    assert "REJECTED" in fu.review(path) and "INVESTIGATING" in fu.review(path)


def test_missing_endpoint_is_not_replaced_by_later_bar():
    subset = {k: v for k, v in BARS["AAA"].items() if k != DAYS[1]}
    assert fu.observation(SEEN, "AAA", {"AAA": subset, "SPY": BARS["SPY"]}.get, 1, NOW) is None
    assert fu.observation(SEEN, "AAA", BARS.get, 1, SEEN) is None


def test_shadow_outcome_idempotent_and_never_realized(tmp_path):
    journal = ShadowJournal(tmp_path)
    decision = dict(proposal_id="p1", symbol="AAA", strategy_id="fixture", kind="decision",
                    note="scheduled shadow run", submission_state="NOT_SENT", at=SEEN.isoformat())
    journal.path_for(SEEN.date()).write_text("\n".join(map(json.dumps, [
        decision, {**decision, "proposal_id": "real", "note": "manual"},
        {**decision, "proposal_id": "sent", "submission_state": "CONFIRMED"}]))+"\n")
    assert run_scheduler.reconcile_shadow(journal, BARS.get, NOW) == 3
    assert run_scheduler.reconcile_shadow(journal, BARS.get, NOW) == 0
    results = [r for r in journal.read_all() if r["kind"] == "outcome"]
    assert all(r["proposal_id"] == "p1" and r["realised_return"] is None for r in results)


def test_context_counts_names_once_and_requires_receipt():
    series = {s: pd.Series(list(prices.values()), index=pd.to_datetime(DAYS)) for s, prices in BARS.items()}
    assert not ctx.learn([{**EVENT, "first_seen": None}], series.get)
    r = ctx.learn([EVENT]*30, series.get, horizons=(1,), min_n=1)[0]
    assert r.n == 1 and r.ci95 is None
    assert r.mean_excess == pytest.approx(0.01-0.00216)
    assert ctx.regime_flags([])[1] == "unknown"


def test_archive_bad_clocks_and_missing_dates_cannot_clear_live_gate(tmp_path):
    store = EventArchive(tmp_path)
    store.write([ArchivedEvent("test", f"event {i}", SEEN, stamp)
                 for i, stamp in enumerate((None, SEEN + dt.timedelta(days=1), SEEN))])
    report = store.coverage()
    assert report.live_captured == 1 and report.timing_unknown == 2
    assert not report.meets_gate(min_days=1, min_items=1)


def test_feed_outage_vs_quiet_session(tmp_path, monkeypatch, capsys, event_loop_self_pipe):
    async def failed(*args):
        raise TimeoutError("secret-should-not-appear")

    async def quiet(*args):
        return []

    monkeypatch.setattr(sys, "argv", ["collect_events.py"])
    monkeypatch.setattr(collect_events, "get_settings", lambda: None)
    monkeypatch.setattr(collect_events, "ARCHIVE_ROOT", tmp_path)
    for name in ("from_tiingo", "from_finnhub", "from_marketaux"):
        monkeypatch.setattr(collect_events, name, failed)
    assert asyncio.run(collect_events.main()) != 0
    assert "secret-should-not-appear" not in capsys.readouterr().out
    monkeypatch.setattr(collect_events, "from_finnhub", quiet)
    assert asyncio.run(collect_events.main()) == 0
    assert "finnhub=0" in capsys.readouterr().out


def test_distinct_accessions_survive_same_minute():
    a = ctx.Event("AAA", "filing:form4", SEEN.isoformat(), "same title", "SEC EDGAR A", "low")
    b = ctx.Event("AAA", "filing:form4", SEEN.isoformat(), "same title", "SEC EDGAR B", "low")
    assert a.id != b.id


def test_scheduler_replays_missed_briefs_and_unavailable_data(tmp_path, monkeypatch):
    monkeypatch.setattr(run_scheduler, "REPO", tmp_path)
    monkeypatch.setattr(run_scheduler, "JOURNAL_DIR", tmp_path / "shadow")
    monkeypatch.setattr(run_scheduler, "utc_now", lambda: NOW)
    monkeypatch.setattr(fu, "daily_bars", lambda _: lambda _: None)
    log = tmp_path / "data/live/catalysts.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text(json.dumps(EVENT)+"\n")
    job = run_scheduler.make_followup_job()
    assert "SPY bars UNKNOWN" in job.run()
    monkeypatch.setattr(fu, "daily_bars", lambda _: BARS.get)
    job = run_scheduler.make_followup_job()
    assert "'measured': 3" in job.run()
    assert "'measured': 0" in job.run()


def test_catalyst_scheduler_collects_and_deduplicates_without_any_network(
        tmp_path, monkeypatch, event_loop_self_pipe):
    import jarvis.datalayer
    import jarvis.providers.clients

    class Fixture:
        def __init__(self, settings):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def get_submissions(self, cik):
            return {"cik": "00001", "filings": {"recent": {
                "form": ["8-K"], "accessionNumber": ["fixture"],
                "acceptanceDateTime": [(dt.datetime.now(dt.UTC)-dt.timedelta(hours=1)).isoformat()],
                "items": ["4.02"]}}}

    data = tmp_path / "data"
    stack = SimpleNamespace(news=lambda *a, **kw: dict(items=[], providers_used=["fixture"]))
    layer = SimpleNamespace(data=data, stack=stack, cik=lambda _: "00001")
    monkeypatch.setattr(jarvis.datalayer, "DataLayer", lambda *args: layer)
    monkeypatch.setattr(jarvis.providers.clients, "SecEdgarClient", Fixture)
    monkeypatch.setattr(ctx, "watchlist", lambda _: ["AAA"])
    monkeypatch.setattr(ctx, "macro_panel", lambda _: [])
    monkeypatch.setattr(run_scheduler, "REPO", tmp_path)
    monkeypatch.setattr(run_scheduler, "get_settings", lambda: None)
    monkeypatch.setattr(run_scheduler, "configured_channels", lambda: [])
    job = run_scheduler.make_catalyst_job()
    assert "1 new events" in job.run()
    assert "0 new events" in job.run()
    assert "INVESTIGATING" in fu.review(data/"research/events.sqlite3")


def test_estimate_change_and_reversion_preserve_first_knowledge(tmp_path):
    path = tmp_path / "sample.sqlite3"
    a = [dict(date="2026-12-31", horizon="annual", eps="1")]
    b = [dict(date="2026-12-31", horizon="annual", eps="2")]
    for i, observations in enumerate((a, a, b, a)):
        t = (SEEN + dt.timedelta(hours=i)).isoformat()
        assert fu.save_estimates(path, "AAA", observations, t, "test") == (i != 1)
    with pytest.raises(ValueError, match="out-of-order"):
        fu.save_estimates(path, "AAA", b, SEEN.isoformat(), "test")


def test_same_day_surface_changes_survive_without_inflating_daily_rank(tmp_path):
    path = tmp_path / "rank.parquet"
    for value in (0.3, 0.4):
        record_surface([OptionSurface("AAA", SEEN.date(), atm_iv=value)], path)
    assert list(pd.read_parquet(path).atm_iv) == [0.4]
    rows = [json.loads(line) for line in path.with_suffix(".observations.jsonl").read_text().splitlines()]
    assert [r["atm_iv"] for r in rows] == [0.3, 0.4]
    assert all(r["flow"] == "UNKNOWN" for r in rows)
    assert _usable_quote(dict(mark_price=20, bid_price=3, ask_price=4, open_interest=100)) is None


def test_research_readback_rotation_and_abstention(tmp_path):
    path = tmp_path / "events.sqlite3"
    symbols = [f"X{i}" for i in range(49)]
    assert [fu.next_symbol(path, symbols, "estimates") for _ in range(50)] == [*symbols, "X0"]
    assert "UNKNOWN" in fu.review(path)
    fu.save_estimates(path, "AAA", [dict(date="2026-12-31", horizon="annual")], SEEN.isoformat(), "test")
    assert "AAA | test" in fu.review(path)
    journal = ShadowJournal(tmp_path / "shadow")
    assert journal.record_abstention("abc", "AAA", "xyz", "unknown")
    assert not journal.record_abstention("abc", "AAA", "xyz", "unknown")
    assert journal.stats().blocked == 1


def test_archive_bad_clocks_and_missing_spy_bar(tmp_path):
    store = EventArchive(tmp_path)
    store.write([ArchivedEvent("test", f"event {i}", SEEN, stamp)
                 for i, stamp in enumerate((None, SEEN + dt.timedelta(days=1), SEEN))])
    assert len(store.available_at(NOW)) == 1
    bars = {s: dict(prices) for s, prices in BARS.items()}
    del bars["SPY"][DAYS[1]]
    assert not ctx.learn([EVENT], bars.get, horizons=(1,))
    assert not ctx.learn([{**EVENT, "time": "2026-01-05"}], BARS.get)


def test_overnight_research_store_and_recovery(tmp_path, event_loop_self_pipe):
    from jarvis.research.capture import closing_bars

    async def fetch(symbol, start, end):
        return [dict(date=str(d), close=v, adjClose=v, volume=99, splitFactor=1, divCash=0,
                     high=v, low=v, open=v) for d, v in BARS[symbol].items()]

    client = SimpleNamespace(get_daily_prices=fetch)
    with pytest.raises(RuntimeError, match="unavailable"):
        asyncio.run(closing_bars(client, tmp_path, ["BAD"], NOW))
    assert "fresh=2" in asyncio.run(closing_bars(client, tmp_path, ["AAA"], NOW))
    assert not (tmp_path / "historical/daily/AAA.parquet").exists()
    result = fu.observation(SEEN, "AAA", fu.daily_bars(tmp_path), 1, NOW)
    assert result["source"].startswith("EODHD")
    assert result["excess"] == pytest.approx(.01 - .00216)


def test_quote_and_chain_separate_from_order_flow(monkeypatch, tmp_path):
    from jarvis.apex import optionsfeed
    from jarvis.research import capture

    clock = dt.datetime(2026, 1, 6, 15, 0, tzinfo=dt.UTC)
    monkeypatch.setattr(capture, "utc_now", lambda: clock)
    monkeypatch.setattr(optionsfeed, "surface_for",
                        lambda *args, **kw: OptionSurface("AAA", clock.date(), atm_iv=.4))
    quote = dict(symbol="AAA", venue_last_trade_time=clock.isoformat(), bid_price=99, ask_price=101,
                 state="active", last_trade_price=100)
    client = SimpleNamespace(get_equity_quotes=lambda _: {"results": [{"quote": quote}]})
    assert "surfaces=1" in capture.activity(client, "AAA", tmp_path, 15)
    quote["venue_last_trade_time"] = (clock - dt.timedelta(seconds=16)).isoformat()
    with pytest.raises(ValueError, match="stale"):
        capture.activity(client, "AAA", tmp_path, 15)
    assert json.loads((tmp_path / "research/activity/quotes.jsonl").read_text())["flow"] == "UNKNOWN"


def test_prior_expectation_must_precede_publication(tmp_path):
    path = tmp_path / "events.sqlite3"
    assert fu.save_estimates(path, "AAA", [dict(date="2026-12-31", horizon="annual")],
                             "2026-01-05T22:00:00Z", "pre")
    assert fu.save_estimates(path, "AAA", [dict(date="2026-12-31", horizon="annual")],
                             "2026-01-05T23:30:00Z", "post")
    fu.update(path, [EVENT], SEEN)
    with sqlite3.connect(path) as db:
        brief = json.loads(db.execute("SELECT body FROM briefs").fetchone()[0])
    assert brief["expectations"]["source"] == "pre"
    assert brief["expectations"]["surprise"] == "UNKNOWN"
