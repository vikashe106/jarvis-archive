"""Tests for earnings_revision_engine.py. Pure/injected (no network).
Emphasis on the honesty guarantees: current-only data is never marked
historically backtestable, and unavailable data is labelled, not faked."""

import pandas as pd
import pytest

import earnings_revision_engine as ere
import valuation as val


def test_score_net_up_beats_net_down():
    up, _, _ = ere.score_revisions(30, 2, 0.12, 5.0, None)
    dn, _, _ = ere.score_revisions(2, 30, 0.12, 5.0, None)
    assert up > dn


def test_score_unavailable_when_no_revision_data():
    score, dq, _ = ere.score_revisions(None, None, None, None, None)
    assert dq == "unavailable" and score == 0.0


def test_sue_needs_history_and_handles_zero_std():
    assert ere._sue_from_surprises([5.0, 4.0]) is None          # too few
    assert ere._sue_from_surprises([5, 5, 5, 5]) is None        # zero dispersion
    z = ere._sue_from_surprises([10.0, 2.0, 1.0, 3.0, 2.0])     # latest=10 vs ~2
    assert z is not None and z > 0


def test_classify_pead():
    assert ere._classify_pead(None, None, None, None) == "unavailable"
    assert ere._classify_pead(30, 8.0, 5, 1) == "watch"          # window passed
    assert ere._classify_pead(5, 8.0, 5, 1) == "yes"            # fresh + beat + up
    assert ere._classify_pead(5, -6.0, 1, 5) == "no"           # fresh miss


def _fund(up=20, dn=3, growth=0.10):
    info = {"currentPrice": 100.0, "freeCashflow": 1e9, "marketCap": 5e10,
            "sharesOutstanding": 5e8, "beta": 1.1}
    growth_df = pd.DataFrame({"stockTrend": [growth, 0.11]}, index=["+1y", "LTG"])
    rev_df = pd.DataFrame({"upLast30days": [up], "downLast30days": [dn]}, index=["0y"])
    return val.fetch_fundamentals("X", info=info, growth_df=growth_df, revisions_df=rev_df)


def _earnings(days_ago, surprises):
    # most recent first; build a DatetimeIndex of past quarters
    idx = pd.to_datetime([pd.Timestamp.now() - pd.Timedelta(days=days_ago + 91 * i)
                          for i in range(len(surprises))])
    return pd.DataFrame({"EPS Estimate": [1.0] * len(surprises),
                         "Reported EPS": [1.0 + s / 100 for s in surprises],
                         "Surprise(%)": surprises}, index=idx)


def test_analyze_current_snapshot_only_flag():
    f = _fund(up=25, dn=2)
    ed = _earnings(5, [8.0, 3.0, 2.0, 4.0, 1.0])
    s = ere.analyze("X", f=f, earnings_dates=ed)
    assert s.data_quality == "ok"
    assert s.backtestable == "current_snapshot_only"     # NEVER point_in_time
    assert s.pead_candidate == "yes"                      # fresh + beat + net-up
    assert s.days_since_earnings == 5 and s.latest_surprise_pct == 8.0


def test_analyze_never_marks_backtestable_as_pit():
    f = _fund()
    s = ere.analyze("X", f=f, earnings_dates=None)        # no earnings history
    assert s.backtestable in ("current_snapshot_only", "unavailable")


def test_analyze_explains_data_need():
    s = ere.analyze("X", f=_fund(), earnings_dates=None)
    assert any("point-in-time" in e.lower() for e in s.explanation)
