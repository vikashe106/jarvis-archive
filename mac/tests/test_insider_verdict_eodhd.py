"""Tests for insider_verdict_eodhd's pure logic. No network."""

import pandas as pd
import pytest

import insider_verdict_eodhd as ve


def frame(dates, adj, close=None, volume=None):
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    return pd.DataFrame({"adj": adj, "close": close or adj,
                         "volume": volume or [1000] * len(adj)}, index=idx)


CAL = pd.bdate_range("2020-01-01", periods=30)


def test_clean_ticker():
    assert ve.clean_ticker("NYSE:brk.b") == "BRK-B"
    assert ve.clean_ticker('"NHF"') == "NHF"
    assert ve.clean_ticker("(CALX)") == "CALX"
    assert ve.clean_ticker("CRDA CRDB") == "CRDA"


def test_candidate_index_groups_old_listings_under_the_ticker():
    idx = ve.candidate_index([{"Code": "RDUS", "Exchange": "NASDAQ"}],
                             [{"Code": "RDUS_old", "Exchange": "NASDAQ"},
                              {"Code": "AGC_old1", "Exchange": "NYSE"}])
    assert {l.code for l in idx["RDUS"]} == {"RDUS", "RDUS_old"}
    assert idx["AGC"][0].delisted and idx["AGC"][0].exchange == "NYSE"


def test_choose_listing_needs_a_bar_before_and_refuses_ties():
    a = frame(CAL[:10], [10.0] * 10)
    b = frame(CAL[5:20], [5.0] * 15)
    assert ve.choose_listing({"A": a, "B": b}, CAL[3]) == ("priced", "A")
    assert ve.choose_listing({"A": a, "B": b}, CAL[7]) == ("ambiguous", None)
    assert ve.choose_listing({"A": a}, CAL[0]) == ("no_bars_at_date", None)
    assert ve.choose_listing({"A": a}, CAL[15]) == ("no_bars_at_date", None)


def test_horizon_inside_history_uses_the_bar_at_exit():
    df = frame(CAL, [10.0 + i for i in range(30)])
    out = ve.horizon_returns(df, CAL, CAL[2], (5, 10), dlret=None)
    assert out[5] == (pytest.approx(17 / 12 - 1), False)
    assert out[10] == (pytest.approx(22 / 12 - 1), False)


def test_delisted_name_exits_at_last_close_compounded_with_dlret():
    df = frame(CAL[:8], [10.0, 10, 10, 10, 9, 8, 6, 5])
    out = ve.horizon_returns(df, CAL, CAL[2], (3, 10), dlret=-0.30)
    assert out[3] == (pytest.approx(8 / 10 - 1), False)          # before the last bar
    assert out[10] == (pytest.approx(0.5 * 0.7 - 1), True)       # -50% then -30% DLRET


def test_still_trading_name_does_not_get_a_fake_delisting():
    df = frame(CAL[:8], [10.0] * 8)
    assert 10 not in ve.horizon_returns(df, CAL, CAL[2], (10,), dlret=None)


def test_missing_days_are_bridged_by_the_last_trade_not_skipped():
    gappy = frame([CAL[0], CAL[1], CAL[2], CAL[9], CAL[20]], [10.0, 10, 10, 12, 15])
    out = ve.horizon_returns(gappy, CAL, CAL[1], (5,), dlret=None)
    assert out[5] == (pytest.approx(10 / 10 - 1), False)          # last trade on/before exit


def test_delisting_classification():
    calm = frame(pd.bdate_range("2020-01-01", periods=80), [20.0] * 80)
    assert ve.delisting_return(calm, "NYSE") == ("non-distress", 0.0)
    crash = frame(pd.bdate_range("2020-01-01", periods=80), [20.0] * 70 + [8.0] * 10)
    assert ve.delisting_return(crash, "NYSE") == ("distress", -0.30)
    assert ve.delisting_return(crash, "NASDAQ") == ("distress", -0.55)
    penny = frame(pd.bdate_range("2020-01-01", periods=80), [0.9] * 80)
    assert ve.delisting_return(penny, "OTC") == ("distress", -0.55)


def test_benchmark_uses_the_same_calendar():
    spy = pd.Series([100.0 + i for i in range(30)], index=CAL)
    out = ve.bench_returns(spy, CAL[2], CAL, (5, 40))
    assert out == {5: pytest.approx(107 / 102 - 1)}


def test_data_defects_are_caught():
    ok = frame(CAL[:10], [10.0] * 10)
    assert ve.data_defect(ok, 2) is None
    sentinel = frame(CAL[:10], [10.0] * 5 + [999999.9999] * 5)
    assert ve.data_defect(sentinel, 2) == "adj_close_sentinel"
    stale = frame(CAL[:10], [10.0] * 10, volume=[0] + [500] * 9)
    assert ve.data_defect(stale, 0) == "no_trade_on_entry_bar"
