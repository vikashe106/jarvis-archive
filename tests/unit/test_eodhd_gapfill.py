"""EODHD gap-fill into staging: fixture payloads only, no network."""
from __future__ import annotations

import datetime as dt
import hashlib

import pandas as pd
import pytest

from jarvis.core.clock import ET, trading_days_between
from jarvis.storage.gapfill import (
    BulkNotPublished,
    gap_fill,
    index_bulk,
    last_completed_session,
    overlap_start,
    refresh,
    validate_bulk_row,
)
from scripts import stage_eodhd_gapfill as script
from tests.unit.test_research_followup import (
    event_loop_self_pipe,  # noqa: F401  (fixture)
)

LAST = dt.date(2026, 12, 10)
END = dt.date(2026, 12, 11)


def price(day: dt.date) -> float:
    return 100.0 + day.toordinal() % 17


def store_frame(start: dt.date, last: dt.date) -> pd.DataFrame:
    days = trading_days_between(start, last)
    return pd.DataFrame({
        "date": days,
        "open": [price(d) for d in days],
        "high": [price(d) + 1 for d in days],
        "low": [price(d) - 1 for d in days],
        "close": [price(d) for d in days],
        "volume": [1_000_000.0] * len(days),
        "div_cash": [0.0] * len(days),
        "split_factor": [1.0] * len(days),
    })


def eod_bars(start: dt.date, end: dt.date, *, split_on: dt.date | None = None) -> list[dict]:
    out = []
    for d in trading_days_between(start, end):
        close = price(d) / (2 if split_on and d >= split_on else 1)
        adj = close / (2 if split_on and d < split_on else 1)
        # EODHD volume is split-ADJUSTED: pre-split rows carry 2x the shares.
        vol = 1_000_000 * (2 if split_on and d < split_on else 1)
        out.append({"date": d.isoformat(), "open": close, "high": close + 1, "low": close - 1,
                    "close": close, "adjusted_close": adj, "volume": vol})
    return out


class FakeEodhd:
    def __init__(self, bars: dict[str, list[dict]], splits=None, fail: set[str] = frozenset()):
        self.bars, self.splits, self.fail = bars, splits or {}, fail
        self.calls: list[str] = []

    async def get_bars(self, symbol, start, end=None):
        self.calls.append(f"eod {symbol}")
        if symbol in self.fail:
            raise RuntimeError("https://eodhd.com/api/eod/X?api_token=SECRET")
        return [b for b in self.bars.get(symbol, [])
                if start.isoformat() <= b["date"] <= (end or END).isoformat()]

    async def get_splits(self, symbol):
        self.calls.append(f"splits {symbol}")
        return self.splits.get(symbol, [])

    async def get_dividends(self, symbol, start, end=None):
        self.calls.append(f"div {symbol}")
        return []


class FakeBulk(FakeEodhd):
    """Adds EODHD's bulk day and bulk corporate actions."""

    def __init__(self, bars, bulk_rows, *, prior_rows=None, splits_today=(), divs_today=(),
                 **kw):
        super().__init__(bars, **kw)
        self.bulk_rows, self.splits_today, self.divs_today = bulk_rows, splits_today, divs_today
        # Default: EODHD's previous-session raw close agrees with the store.
        self.prior_rows = prior_rows

    async def get_bulk_day(self, day):
        self.calls.append(f"bulk eod {day}")
        prior = self.prior_rows
        if prior is None:
            prior = [bulk_row(r["code"], day=LAST) for r in self.bulk_rows]
        return [r for r in [*self.bulk_rows, *prior] if r["date"] == day.isoformat()]

    async def get_bulk_actions(self, day):
        self.calls.append("bulk actions")
        return list(self.splits_today), list(self.divs_today)


def bulk_row(code="AAA", day=END, prev=None, **over):
    close = price(day)
    row = {"code": code, "date": day.isoformat(), "open": close, "high": close + 1,
           "low": close - 1, "close": close, "adjusted_close": close,
           "prev_close": price(LAST) if prev is None else prev, "volume": 1_234_567}
    return {**row, **over}


def step(coro):
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("the coroutine awaited real I/O")


@pytest.fixture
def roots(tmp_path):
    store, staging = tmp_path / "data/historical/daily", tmp_path / "staging"
    store.mkdir(parents=True)
    return store, staging


def put(store, symbol, frame):
    path = store / f"{symbol}.parquet"
    frame.to_parquet(path, index=False)
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(client, symbols, store, staging, max_calls=1000):
    """Step the coroutine with no event loop: the suite blocks socket pairs,
    which a Windows ProactorEventLoop needs, and the fake does no real I/O."""
    coro = gap_fill(client, symbols, store, staging, END, max_calls=max_calls)
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("the coroutine awaited real I/O")


def test_stages_only_the_missing_session_and_never_touches_the_store(roots):
    store, staging = roots
    path = put(store, "AAA", store_frame(dt.date(2026, 11, 2), LAST))
    before = digest(path)
    client = FakeEodhd({"AAA": eod_bars(overlap_start(LAST), END)})

    report = run(client, ["AAA"], store, staging)

    (result,) = report.results
    assert (result.status, result.rows_added, result.calls) == ("STAGED", 1, 3)
    staged = pd.read_parquet(staging / "daily/AAA.parquet")
    assert list(staged["date"]) == [END]
    assert digest(path) == before


def test_a_second_run_is_idempotent_and_spends_no_calls(roots):
    store, staging = roots
    put(store, "AAA", store_frame(dt.date(2026, 11, 2), LAST))
    client = FakeEodhd({"AAA": eod_bars(overlap_start(LAST), END)})
    run(client, ["AAA"], store, staging)
    client.calls.clear()

    report = run(client, ["AAA"], store, staging)

    assert report.results[0].status == "ALREADY_STAGED"
    assert client.calls == []


def test_a_current_symbol_costs_nothing(roots):
    store, staging = roots
    put(store, "AAA", store_frame(dt.date(2026, 11, 2), END))
    client = FakeEodhd({})
    assert run(client, ["AAA"], store, staging).results[0].status == "CURRENT"
    assert client.calls == []


@pytest.mark.parametrize("mutate,reason", [
    (lambda b: [x for x in b if x["date"] != "2026-12-09"], "missing sessions"),
    (lambda b: b[:-1], "missing sessions"),
    (lambda b: [{**x, "adjusted_close": 999999.9999} if x["date"] == "2026-12-08" else x
                for x in b], "overflow sentinel"),
    # A self-consistent vendor answer that disagrees with what the store holds.
    (lambda b: [{**x, "close": x["close"] * 1.02, "adjusted_close": x["close"] * 1.02}
                if x["date"] == "2026-12-09" else x for x in b], "overlap close disagrees"),
    (lambda b: [{**x, "close": 0.0, "adjusted_close": 0.0} if x["date"] == "2026-12-11" else x
                for x in b], "non-positive"),
    (lambda b: [{**x, "close": float("nan")} if x["date"] == "2026-12-11" else x
                for x in b], "unparseable"),
    (lambda b: [x for x in b if x["date"] > "2026-12-10"], "gap"),
])
def test_invalid_windows_are_rejected_and_nothing_is_staged(roots, mutate, reason):
    store, staging = roots
    put(store, "AAA", store_frame(dt.date(2026, 11, 2), LAST))
    client = FakeEodhd({"AAA": mutate(eod_bars(overlap_start(LAST), END))})

    (result,) = run(client, ["AAA"], store, staging).results

    assert result.status == "REJECTED"
    assert reason in result.reason
    assert not (staging / "daily/AAA.parquet").exists()


def test_a_split_on_the_new_session_keeps_raw_close_and_unadjusts_volume(roots):
    store, staging = roots
    put(store, "AAA", store_frame(dt.date(2026, 11, 2), LAST))
    client = FakeEodhd({"AAA": eod_bars(overlap_start(LAST), END, split_on=END)},
                       splits={"AAA": [{"date": END.isoformat(), "split": "2.000000/1.000000"}]})

    (result,) = run(client, ["AAA"], store, staging).results

    assert result.status == "STAGED"
    row = pd.read_parquet(staging / "daily/AAA.parquet").iloc[0]
    assert row["split_factor"] == 2.0
    assert row["close"] == pytest.approx(price(END) / 2)  # raw, not back-adjusted
    assert row["volume"] == 1_000_000  # shares traded


def test_provider_errors_are_reported_without_their_message(roots):
    store, staging = roots
    put(store, "AAA", store_frame(dt.date(2026, 11, 2), LAST))
    (result,) = run(FakeEodhd({}, fail={"AAA"}), ["AAA"], store, staging).results
    assert (result.status, result.reason) == ("REJECTED", "RuntimeError")
    assert "SECRET" not in repr(result)


def test_the_call_budget_bounds_the_run(roots):
    store, staging = roots
    for s in ("AAA", "BBB"):
        put(store, s, store_frame(dt.date(2026, 11, 2), LAST))
    client = FakeEodhd({s: eod_bars(overlap_start(LAST), END) for s in ("AAA", "BBB")})

    report = run(client, ["AAA", "BBB"], store, staging, max_calls=4)

    assert [r.status for r in report.results] == ["STAGED", "SKIPPED"]
    assert report.results[1].reason == "call budget reached"
    assert report.calls == 3


def test_symbols_without_history_are_not_backfilled(roots):
    store, staging = roots
    client = FakeEodhd({"NEW": eod_bars(overlap_start(LAST), END)})
    (result,) = run(client, ["NEW"], store, staging).results
    assert (result.status, result.reason) == ("SKIPPED", "no stored history")
    assert client.calls == []


@pytest.mark.parametrize("now_et,expected", [
    (dt.datetime(2026, 12, 13, 12, 0), dt.date(2026, 12, 11)),  # Sunday
    (dt.datetime(2026, 12, 11, 15, 0), dt.date(2026, 12, 10)),  # Friday, before close
    (dt.datetime(2026, 12, 11, 16, 30), dt.date(2026, 12, 11)),  # Friday, after close
])
def test_last_completed_session(now_et, expected):
    now = now_et.replace(tzinfo=ET).astimezone(dt.UTC)
    assert last_completed_session(now) == expected


def test_bulk_appends_one_session_with_no_per_symbol_calls(roots):
    store, staging = roots
    put(store, "AAA", store_frame(dt.date(2026, 11, 2), LAST))
    client = FakeBulk({}, [bulk_row()])
    report = step(gap_fill(client, ["AAA"], store, staging, END, max_calls=100,
                           bulk=index_bulk(client.bulk_rows, END)))
    (result,) = report.results
    assert (result.status, result.rows_added) == ("APPENDED", 1)
    assert client.calls == [] and report.calls == 0
    row = pd.read_parquet(staging / "daily/AAA.parquet").iloc[0]
    assert (row["date"], row["close"], row["volume"]) == (END, price(END), 1_234_567.0)
    assert (row["div_cash"], row["split_factor"]) == (0.0, 1.0)


@pytest.mark.parametrize("over,reason", [
    (dict(prev_close=price(LAST) * 1.02), "prev_close disagrees"),
    (dict(prev_close=None), "no prev_close"),
    (dict(adjusted_close=999999.9999), "adjusted close"),
    (dict(close=-1.0), "non-positive"),
    (dict(high=1.0), "bracket"),
    (dict(date="2026-12-10"), "not for the target session"),
    (dict(volume="n/a"), "invalid volume"),
])
def test_an_unsafe_bulk_bar_is_refused(over, reason):
    frame, why = validate_bulk_row(bulk_row(**over), price(LAST), END)
    assert frame is None and reason in why


def test_an_unsafe_bulk_bar_falls_back_to_the_validated_window(roots):
    store, staging = roots
    put(store, "AAA", store_frame(dt.date(2026, 11, 2), LAST))
    client = FakeBulk({"AAA": eod_bars(overlap_start(LAST), END)},
                      [bulk_row(prev=price(LAST) * 1.02)])
    (result,) = step(gap_fill(client, ["AAA"], store, staging, END, max_calls=100,
                              bulk=index_bulk(client.bulk_rows, END))).results
    assert result.status == "STAGED" and result.calls == 3
    assert "prev_close" in result.bulk_reason


@pytest.mark.parametrize("action", ["split", "dividend"])
def test_a_corporate_action_day_never_takes_the_bulk_bar(roots, action):
    store, staging = roots
    put(store, "AAA", store_frame(dt.date(2026, 11, 2), LAST))
    acts = [{"code": "AAA", "date": END.isoformat()}]
    client = FakeBulk({"AAA": eod_bars(overlap_start(LAST), END)}, [bulk_row()],
                      splits_today=acts if action == "split" else (),
                      divs_today=acts if action == "dividend" else ())
    now = dt.datetime(2026, 12, 11, 19, 0, tzinfo=ET).astimezone(dt.UTC)
    client.bulk_rows.append(bulk_row("SPY"))
    put(store, "SPY", store_frame(dt.date(2026, 11, 2), LAST))
    report = step(refresh(client, ["AAA"], store, staging, now, max_calls=100))
    (result,) = report.results
    assert result.status == "STAGED"
    assert "eod AAA" in client.calls


def test_a_symbol_more_than_one_session_short_uses_the_window(roots):
    store, staging = roots
    put(store, "AAA", store_frame(dt.date(2026, 11, 2), dt.date(2026, 12, 8)))
    client = FakeBulk({"AAA": eod_bars(overlap_start(dt.date(2026, 12, 8)), END)}, [bulk_row()])
    (result,) = step(gap_fill(client, ["AAA"], store, staging, END, max_calls=100,
                              bulk=index_bulk(client.bulk_rows, END))).results
    assert (result.status, result.rows_added) == ("STAGED", 3)


def test_refresh_writes_nothing_until_eodhd_has_published_the_session(roots):
    store, staging = roots
    put(store, "SPY", store_frame(dt.date(2026, 11, 2), LAST))
    client = FakeBulk({}, [], prior_rows=[bulk_row("SPY", day=LAST)])
    now = dt.datetime(2026, 12, 11, 19, 0, tzinfo=ET).astimezone(dt.UTC)
    with pytest.raises(BulkNotPublished):
        step(refresh(client, ["SPY"], store, staging, now, max_calls=100))
    assert not (staging / "daily").exists() or not any((staging / "daily").glob("*.parquet"))
    assert client.calls == [f"bulk eod {END}"]


def test_refresh_checks_continuity_against_the_previous_sessions_raw_close(roots):
    """A store whose last close is not EODHD's raw close for that day (e.g. a
    dividend-adjusted value written by an earlier vendor) never gets a bulk bar."""
    store, staging = roots
    for s in ("SPY", "AAA"):
        put(store, s, store_frame(dt.date(2026, 11, 2), LAST))
    window = [{**b, "close": b["close"] * 1.03, "adjusted_close": b["close"] * 1.03}
              if b["date"] == LAST.isoformat() else b for b in eod_bars(overlap_start(LAST), END)]
    client = FakeBulk({"AAA": window},
                      [bulk_row("SPY"), bulk_row("AAA")],
                      prior_rows=[bulk_row("SPY", day=LAST),
                                  bulk_row("AAA", day=LAST, close=price(LAST) * 1.03)])
    now = dt.datetime(2026, 12, 11, 19, 0, tzinfo=ET).astimezone(dt.UTC)
    report = step(refresh(client, ["SPY", "AAA"], store, staging, now, max_calls=100))
    spy, aaa = report.results
    assert spy.status == "APPENDED"
    assert aaa.status == "REJECTED" and "prev_close" in aaa.bulk_reason
    assert aaa.reason == "overlap close disagrees with store"


def test_refresh_into_the_store_itself_appends_in_place(roots):
    store, _ = roots
    put(store, "SPY", store_frame(dt.date(2026, 11, 2), LAST))
    client = FakeBulk({}, [bulk_row("SPY")])
    now = dt.datetime(2026, 12, 11, 19, 0, tzinfo=ET).astimezone(dt.UTC)
    report = step(refresh(client, ["SPY"], store, store.parent, now, max_calls=100))
    assert report.results[0].status == "APPENDED" and report.bulk_calls == 4
    stored = pd.read_parquet(store / "SPY.parquet")
    assert max(stored["date"]) == END and len(stored) == len(trading_days_between(
        dt.date(2026, 11, 2), END))


def _job_world(tmp_path, monkeypatch, bulk_rows):
    from jarvis.providers.market import eodhd
    from scripts import run_scheduler

    data = tmp_path / "data"
    store = data / "historical/daily"
    store.mkdir(parents=True)
    put(store, "SPY", store_frame(dt.date(2026, 11, 2), LAST))
    (data / "reference/liquid_universe").mkdir(parents=True)
    pd.DataFrame({"symbol": ["SPY"], "passed": [True]}).to_parquet(
        data / "reference/liquid_universe/2026-06-30.parquet")
    fake = FakeBulk({}, bulk_rows)
    fake.credential = "fixture"

    class Client:
        def __init__(self, settings):
            pass

        async def __aenter__(self):
            return fake

        async def __aexit__(self, *a):
            pass

    monkeypatch.setenv("JARVIS_DATA_ROOT", str(data))
    monkeypatch.setattr(eodhd, "EodhdClient", Client)
    monkeypatch.setattr(run_scheduler, "get_settings", lambda: None)
    monkeypatch.setattr(run_scheduler, "utc_now",
                        lambda: dt.datetime(2026, 12, 11, 23, 0, tzinfo=ET).astimezone(dt.UTC))
    return run_scheduler.make_price_refresh_job(), data


def test_the_price_refresh_job_reports_and_records_a_manifest(
        tmp_path, monkeypatch, event_loop_self_pipe):  # noqa: F811
    job, data = _job_world(tmp_path, monkeypatch, [bulk_row("SPY")])
    note = job.run()
    assert "bulk=1" in note and "calls=0+4bulk" in note
    assert (data / "live/gapfill_runs.jsonl").exists()


def test_the_price_refresh_job_fails_loudly_when_eodhd_is_not_ready(
        tmp_path, monkeypatch, event_loop_self_pipe):  # noqa: F811
    job, _ = _job_world(tmp_path, monkeypatch, [])
    with pytest.raises(BulkNotPublished):
        job.run()


def test_the_script_refuses_a_staging_folder_inside_the_data_folder(tmp_path):
    data = tmp_path / "data"
    assert script.refuses_staging(data / "historical", data)
    assert script.refuses_staging(data, data)
    assert script.refuses_staging(tmp_path, data)
    assert not script.refuses_staging(tmp_path / "staging", data)
