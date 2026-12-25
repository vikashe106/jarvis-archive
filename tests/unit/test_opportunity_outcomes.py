import datetime as dt
import json
import sqlite3

import pandas as pd
import pytest

from jarvis.research.opportunity_outcomes import COST_PER_SIDE, measure, sessions, track

STAMP = dt.datetime(2026, 12, 14, 16, tzinfo=dt.UTC)
DAYS = sessions(STAMP)


def bars():
    return pd.DataFrame(dict(date=DAYS[:2], open=[100., 50.], close=[100., 51.],
                             high=[102., 55.], low=[95., 48.], split_factor=[1., 2.], div_cash=[8., 1.]))


def test_costs_splits_and_dividends():
    value = measure(bars(), DAYS[:2])
    c = COST_PER_SIDE
    assert value["net"] == pytest.approx((51 * (1 - c) + 1) / (50 * (1 + c)) - 1)
    assert value["worst"] == pytest.approx(95 * (1 - c) / (100 * (1 + c)) - 1)
    assert value["best"] == pytest.approx((55 * (1 - c) + 1) / (50 * (1 + c)) - 1)
    assert measure(bars().iloc[1:], DAYS[:2]) is None
    assert measure(bars().assign(high=999999.9999), DAYS[:2]) is None


def test_open_cutoff_holiday_and_weekend():
    morning = dt.datetime(2026, 12, 24, 14, 25, tzinfo=dt.UTC)
    assert sessions(morning)[0] == morning.date()
    assert sessions(morning + dt.timedelta(seconds=1))[0] == dt.date(2026, 12, 28)


def test_first_refusal_only_matured_bars_and_revisions():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE observations(study,observation,category,event_id,payload)")
    db.execute("INSERT INTO observations VALUES('s','event/a','event','a',?)", (json.dumps(dict(symbol="AAA")),))
    for ts in [STAMP + dt.timedelta(days=1), STAMP]:
        db.execute("INSERT INTO observations VALUES('s','r','refusal','a',?)",
                   (json.dumps(dict(sleeve="alert", ts=ts.isoformat(), blockers=["quote is stale"])),))
    db.commit()

    class Repo:
        frame = bars()

        def read(self, symbol, start, end, adjustment):
            assert start == DAYS[0] and end == DAYS[0] and adjustment == "none"
            return self.frame.iloc[:1]

    repo = Repo()
    at_close = dt.datetime(2026, 12, 15, 21, tzinfo=dt.UTC)
    assert track(db, "s", repo, at_close)["horizons"]["alert"][1] == {"pending": 1}
    now = at_close + dt.timedelta(minutes=1)
    for _ in range(2):
        result = track(db, "s", repo, now)
        assert result["first_blockers"]["alert"] == {"stale_quote": 1}
        assert result["measured_by_blocker"]["alert"][1]["stale_quote"]["mean_vs_spy"] == 0
        assert result["horizons"]["alert"][2] == {"pending": 1}
        assert db.execute("SELECT COUNT(*) FROM forward_outcomes").fetchone() == (1,)
    repo.frame.loc[0, "close"] = 101
    with pytest.raises(ValueError, match="Changed historical"):
        track(db, "s", repo, now)
    db.close()
