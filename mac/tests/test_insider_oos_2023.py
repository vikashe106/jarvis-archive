"""Tests for the pre-registered insider out-of-sample test. No network."""

from types import SimpleNamespace

import pandas as pd

import cost_model as cm
import insider_edge_study2 as s2
import insider_oos_2023 as oos
import insider_verdict_eodhd as ve


def ev(value=150_000, defect=None, adv=5e6, price=20.0, year=2024, fwd=0.03, spy=0.01):
    return SimpleNamespace(value=value, defect=defect, cost=cm.quote(adv, price),
                           fdate=pd.Timestamp(f"{year}-03-15"),
                           fwd={10: fwd}, bench_fwd={10: {"SPY": spy}})


def test_window_is_the_registered_one():
    assert oos.QUARTERS[0] == (2023, 1) and oos.QUARTERS[-1] == (2026, 3)
    assert len(oos.QUARTERS) == 15
    assert oos.HORIZON == 10 and oos.ALPHA == 0.05


def test_pass_rule_is_strict_on_p_and_needs_a_positive_mean():
    assert oos.verdict({"p": 0.049, "net_spy": 0.004}) == "PASS"
    assert oos.verdict({"p": 0.05, "net_spy": 0.004}) == "FAIL"
    assert oos.verdict({"p": 0.01, "net_spy": 0.0}) == "FAIL"
    assert oos.verdict({"p": 0.01, "net_spy": -0.01}) == "FAIL"
    assert oos.verdict(None) == "FAIL"


def test_missing_quarters_flags_a_failed_download():
    raw = [{"filing_date": "2023-02-01"}, {"filing_date": "2023-12-31"}]
    assert oos.missing_quarters(raw, [(2023, 1), (2023, 2), (2023, 4)]) == [(2023, 2)]
    assert oos.quarter_of("2026-09-30") == (2026, 3)


def test_cell_needs_clean_tradable_and_large():
    assert oos.in_cell(ev())
    assert not oos.in_cell(ev(value=99_999))
    assert not oos.in_cell(ev(defect="no_trade_on_entry_bar"))
    assert not oos.in_cell(ev(adv=500_000))          # ADV < $1M
    assert not oos.in_cell(ev(price=0.80))           # raw close < $1
    assert oos.is_large({"value": 100_000}) and not oos.is_large({"value": 99_000})


def test_by_year_nets_spy_and_cost():
    a, b = ev(year=2023, fwd=0.05, spy=0.01), ev(year=2024, fwd=0.0, spy=0.02)
    out = oos.by_year([a, b])
    rt = cm.quote(5e6, 20.0).round_trip
    assert out[2023] == (1, 0.04 - rt)
    assert out[2024][0] == 1 and abs(out[2024][1] - (-0.02 - rt)) < 1e-12


def test_sec_bulk_urls_try_the_new_path_too():
    urls = s2.bulk_urls(2026, 3)
    assert urls[0].endswith("/structureddata/data/insider-transactions-data-sets/2026q3_form345.zip")
    assert "/datastandardsinnovation/" in urls[1] and urls[1].endswith("2026q3_form345.zip")


def test_bars_cache_is_separate_per_window():
    assert ve._bars_file("AAPL").parent.name == "eod"
    assert ve._bars_file("AAPL", oos.SUBDIR).parent.name == "eod_oos2023"


def test_entry_index_lag_moves_one_bar_and_stops_at_the_end():
    idx = pd.bdate_range("2024-01-01", periods=6)          # Mon 1 Jan .. Mon 8 Jan
    df = pd.DataFrame({"adj": [1.0] * 6, "close": [1.0] * 6, "volume": [1] * 6}, index=idx)
    assert ve.entry_index(df, idx[1]) == 1
    assert ve.entry_index(df, idx[1], lag=1) == 2
    assert ve.entry_index(df, pd.Timestamp("2024-01-06"), lag=0) == 5   # Saturday -> Monday
    assert ve.entry_index(df, idx[5], lag=1) is None
