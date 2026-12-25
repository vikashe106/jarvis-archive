import datetime as dt
import json
import sqlite3
from decimal import Decimal

import pandas as pd
import pytest

from jarvis.research.opportunity_outcomes import track
from jarvis.research.quote_audit import compare

T = dt.datetime(2026, 12, 14, 16, tzinfo=dt.UTC)
NOW = T + dt.timedelta(minutes=20)
ROW = dict(symbol="ABC", ts=T.isoformat(), quote=dict(
    feed="iex", checked_at=T.isoformat(), received_at=T.isoformat(), quote_at=T.isoformat(),
    bid=98, ask=102))
EXPORT = dict(symbol="ABC", start=(T - dt.timedelta(seconds=15)).isoformat(), end=T.isoformat(),
              feed="sip", complete=True, retrieved_at=NOW.isoformat(),
              quotes=[dict(t=T.isoformat(), bp=99.9, ap=100.1),
                      dict(t=(T - dt.timedelta(seconds=2)).isoformat(), bp=98, ap=102)])


def test_matching_uses_latest_prior_quote():
    report = compare(ROW, EXPORT, NOW, Decimal(50))
    assert report["status"] == "wide_only_iex"
    assert report["sip_bps"] == 20 and report["iex_bps"] == 400
    assert compare(ROW, None, T, 50)["status"] == "await_delay"
    assert compare(ROW, None, NOW, 50)["status"] == "needs_sip"
    assert compare({}, None, NOW, 50)["status"] == "legacy_no_snapshot"


@pytest.mark.parametrize("changes", [
    dict(symbol="OTHER"), dict(feed="iex"), dict(complete=False), dict(next_page_token="more"),
    dict(retrieved_at=T.isoformat()), dict(quotes=[dict(t=T.isoformat(), bp=101, ap=99)]),
    dict(quotes=[dict(t="2026-12-14T16:00:00.000000001Z", bp=99, ap=100)]),
])
def test_reject_invalid_evidence(changes):
    assert compare(ROW, dict(EXPORT, **changes), NOW, 50)["status"] == "invalid_evidence"


def test_equal_horizon_pairs_need_no_submission_and_both_windows():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE observations(study,observation,category,event_id,payload)")
    db.execute("INSERT INTO observations VALUES('s','event/a','event','a',?)", (json.dumps(dict(symbol="AAA")),))
    db.execute("INSERT INTO observations VALUES('s','assignment/a','intake','a',?)",
               (json.dumps(dict(at=T.isoformat(), control_slot=(T + dt.timedelta(days=1)).isoformat())),))
    db.commit()

    class Repo:
        def read(self, symbol, start, end, adjustment):
            dates = [start] if start == end else [start, end]
            return pd.DataFrame(dict(date=dates, open=100, low=95, high=110, div_cash=0,
                                     close=105 if symbol == "AAA" and start.day == 15 else 100, split_factor=1))

    report = track(db, "s", Repo(), T + dt.timedelta(days=1, hours=6))
    assert report["exploratory_equal_horizon_pairs"][1]["complete"] == 0
    assert report["standard_policy"]["structural_blocks"]
    report = track(db, "s", Repo(), T + dt.timedelta(days=2, hours=6))
    pair = report["exploratory_equal_horizon_pairs"][1]
    assert pair["complete"] == pair["assigned"] == 1
    assert pair["mean_net_difference"] > .04
    db.close()
