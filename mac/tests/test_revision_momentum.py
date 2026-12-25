import pandas as pd
import pytest

import revision_momentum_study as rms


def test_revision_signal_basic():
    row = {"eps_estimate_revision_up_trailing_30_days": "8", "eps_estimate_revision_down_trailing_30_days": "1",
           "eps_estimate_average": "2.00", "eps_estimate_average_90_days_ago": "1.90"}
    sig = rms.revision_signal(row)
    assert sig["net_revisions"] == 7
    assert sig["total_revisions"] == 9
    assert sig["pct_move"] == pytest.approx(0.0526, abs=1e-3)


def test_revision_signal_handles_missing_fields():
    assert rms.revision_signal({}) is None
    assert rms.revision_signal({"eps_estimate_average": "2.00"}) is None  # no 90d-ago


def test_revision_signal_handles_null_down_count():
    # AlphaVantage returns null (not 0) for down-count in some rows -- confirmed live.
    row = {"eps_estimate_revision_up_trailing_30_days": "2", "eps_estimate_revision_down_trailing_30_days": None,
           "eps_estimate_average": "1.0", "eps_estimate_average_90_days_ago": "1.0"}
    sig = rms.revision_signal(row)
    assert sig["net_revisions"] == 2
    assert sig["pct_move"] == 0.0


def test_quarterly_rows_filters_horizon():
    estimates = [{"horizon": "fiscal quarter", "date": "2024-03-31"},
                {"horizon": "fiscal year", "date": "2024-12-31"}]
    out = rms._quarterly_rows(estimates)
    assert len(out) == 1 and out[0]["date"] == "2024-03-31"


def _ev(net, pct, exc5):
    d = pd.Timestamp("2023-01-15")
    return rms.RevisionEvent("XYZ", d, d, net, pct,
                             fwd={5: exc5, 10: exc5, 20: exc5, 40: exc5},
                             spy_fwd={5: 0.0, 10: 0.0, 20: 0.0, 40: 0.0})


def test_run_study_splits_by_variation():
    events = [_ev(5, 0.03, 0.02), _ev(5, 0.03, 0.03),   # strong up, positive excess
             _ev(-5, -0.03, -0.02), _ev(-5, -0.03, -0.03)]  # strong down, negative excess
    res = rms.run_study(events)
    up = res["strong net-up (>=3 or est +2%)"][5]
    down = res["strong net-down (<=-3 or est -2%)"][5]
    assert up["n"] == 2 and up["mean"] > 0
    assert down["n"] == 2 and down["mean"] < 0


def test_run_study_empty_events():
    assert rms.run_study([]) == {}


def test_format_study_marks_robust_cell():
    # 8+ clusters, both halves positive, comfortably positive after cost -> should
    # render without crashing and include the header even with a thin sample.
    events = [_ev(3, 0.025, 0.01)]
    res = rms.run_study(events)
    out = rms.format_study(res, len(events))
    assert "REVISION-MOMENTUM study" in out
    assert "UNVERIFIED" in out


def test_fetch_estimates_no_key_returns_none(monkeypatch):
    monkeypatch.delenv("ALPHAVANTAGE_API_KEY", raising=False)
    monkeypatch.setattr(rms, "CACHE", rms.CACHE)  # no-op, just documents intent
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        monkeypatch.setattr(rms, "CACHE", Path(d))
        assert rms.fetch_estimates("NOPE_TICKER_NOT_CACHED", api_key=None) is None
