"""Historical bar storage: adjustment maths, caching, and merge semantics.

All offline. The adjustment tests use synthetic corporate actions with
hand-checkable arithmetic, because "it matches the provider" is a useful
cross-check at ingest but a circular one in a test.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from jarvis.storage.bars import (
    BarRepository,
    Coverage,
    normalize_tiingo_rows,
    split_adjust,
    total_return_adjust,
    verify_adjustment,
)


def frame_from(rows: list[tuple]) -> pd.DataFrame:
    """(date, close, div_cash, split_factor) -> storage frame."""
    return pd.DataFrame(
        {
            "date": [r[0] for r in rows],
            "open": [r[1] for r in rows],
            "high": [r[1] for r in rows],
            "low": [r[1] for r in rows],
            "close": [r[1] for r in rows],
            "volume": [1000] * len(rows),
            "div_cash": [r[2] for r in rows],
            "split_factor": [r[3] for r in rows],
        }
    )


# -- split adjustment -------------------------------------------------------


def test_split_adjustment_removes_the_artificial_gap() -> None:
    """A 2:1 split halves the price; back-adjustment must make it continuous."""
    frame = frame_from(
        [
            (dt.date(2026, 1, 2), 100.0, 0.0, 1.0),
            (dt.date(2026, 1, 5), 102.0, 0.0, 1.0),
            (dt.date(2026, 1, 6), 51.0, 0.0, 2.0),  # 2:1 split
            (dt.date(2026, 1, 7), 52.0, 0.0, 1.0),
        ]
    )
    adj = split_adjust(frame)
    # Pre-split prices divide by 2; post-split are unchanged.
    assert adj.iloc[0] == pytest.approx(50.0)
    assert adj.iloc[1] == pytest.approx(51.0)
    assert adj.iloc[2] == pytest.approx(51.0)
    assert adj.iloc[3] == pytest.approx(52.0)


def test_split_adjustment_compounds_multiple_splits() -> None:
    """Two 2:1 splits mean the earliest price divides by 4."""
    frame = frame_from(
        [
            (dt.date(2026, 1, 2), 400.0, 0.0, 1.0),
            (dt.date(2026, 1, 5), 200.0, 0.0, 2.0),
            (dt.date(2026, 1, 6), 100.0, 0.0, 2.0),
        ]
    )
    adj = split_adjust(frame)
    assert adj.iloc[0] == pytest.approx(100.0)
    assert adj.iloc[1] == pytest.approx(100.0)
    assert adj.iloc[2] == pytest.approx(100.0)


def test_no_corporate_actions_leaves_prices_untouched() -> None:
    frame = frame_from(
        [
            (dt.date(2026, 1, 2), 100.0, 0.0, 1.0),
            (dt.date(2026, 1, 5), 101.0, 0.0, 1.0),
        ]
    )
    adj = split_adjust(frame)
    assert adj.iloc[0] == pytest.approx(100.0)
    assert adj.iloc[1] == pytest.approx(101.0)


# -- dividend / total-return adjustment ------------------------------------


def test_dividend_adjustment_lowers_pre_ex_dates() -> None:
    """A $1 dividend on a $100 prior close scales earlier prices by 0.99."""
    frame = frame_from(
        [
            (dt.date(2026, 1, 2), 100.0, 0.0, 1.0),
            (dt.date(2026, 1, 5), 100.0, 1.0, 1.0),  # ex-dividend
            (dt.date(2026, 1, 6), 100.0, 0.0, 1.0),
        ]
    )
    adj = total_return_adjust(frame)
    assert adj.iloc[0] == pytest.approx(99.0, rel=1e-6)
    assert adj.iloc[1] == pytest.approx(100.0)
    assert adj.iloc[2] == pytest.approx(100.0)


def test_total_return_combines_splits_and_dividends() -> None:
    frame = frame_from(
        [
            (dt.date(2026, 1, 2), 100.0, 0.0, 1.0),
            (dt.date(2026, 1, 5), 100.0, 1.0, 1.0),  # dividend
            (dt.date(2026, 1, 6), 50.0, 0.0, 2.0),   # then a 2:1 split
        ]
    )
    adj = total_return_adjust(frame)
    # 100 * 0.99 / 2
    assert adj.iloc[0] == pytest.approx(49.5, rel=1e-6)
    assert adj.iloc[2] == pytest.approx(50.0)


def test_adjustment_survives_a_zero_prior_close() -> None:
    """Bad data must not produce inf or NaN in a price series."""
    frame = frame_from(
        [
            (dt.date(2026, 1, 2), 0.0, 0.0, 1.0),
            (dt.date(2026, 1, 5), 100.0, 1.0, 1.0),
        ]
    )
    adj = total_return_adjust(frame)
    assert adj.notna().all()
    assert not adj.isin([float("inf"), float("-inf")]).any()


# -- provider cross-check ---------------------------------------------------


def test_verify_adjustment_accepts_a_matching_provider_series() -> None:
    frame = frame_from(
        [
            (dt.date(2026, 1, 2), 100.0, 0.0, 1.0),
            (dt.date(2026, 1, 5), 51.0, 0.0, 2.0),
        ]
    )
    rows = [
        {"date": "2026-01-02T00:00:00.000Z", "adjClose": 50.0},
        {"date": "2026-01-05T00:00:00.000Z", "adjClose": 51.0},
    ]
    ok, detail = verify_adjustment(frame, rows)
    assert ok, detail


def test_verify_adjustment_flags_a_systematic_mismatch() -> None:
    """A derivation bug must be caught at ingest, not discovered in a backtest."""
    frame = frame_from(
        [
            (dt.date(2026, 1, 2), 100.0, 0.0, 1.0),
            (dt.date(2026, 1, 5), 51.0, 0.0, 2.0),
        ]
    )
    rows = [
        {"date": "2026-01-02T00:00:00.000Z", "adjClose": 999.0},
        {"date": "2026-01-05T00:00:00.000Z", "adjClose": 999.0},
    ]
    ok, _ = verify_adjustment(frame, rows)
    assert ok is False


# -- coverage ---------------------------------------------------------------


def test_untouched_symbol_reports_the_whole_range_missing() -> None:
    cov = Coverage("X", None, None, 0, None)
    assert cov.missing_ranges(dt.date(2026, 1, 1), dt.date(2026, 2, 1)) == [
        (dt.date(2026, 1, 1), dt.date(2026, 2, 1))
    ]


def test_requested_range_prevents_a_permanent_head_gap() -> None:
    """The regression: 1 January is a holiday, so no bar exists at the start.

    Computing gaps from the data range would reopen that one-day hole on every
    call and re-fetch forever. Gaps come from the requested range instead.
    """
    cov = Coverage(
        symbol="AAPL",
        start=dt.date(2014, 1, 2),   # first actual bar
        end=dt.date(2026, 8, 31),
        rows=3184,
        fetched_at=None,
        requested_start=dt.date(2014, 1, 1),  # what we asked for
        requested_end=dt.date(2026, 8, 31),
    )
    assert cov.missing_ranges(dt.date(2014, 1, 1), dt.date(2026, 8, 31)) == []


def test_widening_the_range_fetches_only_the_new_span() -> None:
    cov = Coverage(
        symbol="AAPL",
        start=dt.date(2014, 1, 2),
        end=dt.date(2026, 8, 31),
        rows=3184,
        fetched_at=None,
        requested_start=dt.date(2014, 1, 1),
        requested_end=dt.date(2026, 8, 31),
    )
    gaps = cov.missing_ranges(dt.date(2010, 1, 1), dt.date(2026, 9, 30))
    assert gaps == [
        (dt.date(2010, 1, 1), dt.date(2013, 12, 31)),
        (dt.date(2026, 9, 1), dt.date(2026, 9, 30)),
    ]


# -- normalisation ----------------------------------------------------------


def test_tiingo_rows_normalise_and_drop_derived_columns() -> None:
    """Adjusted values are not stored; they are recomputed on read."""
    rows = [
        {
            "date": "2026-01-02T00:00:00.000Z",
            "open": 99.0,
            "high": 101.0,
            "low": 98.0,
            "close": 100.0,
            "volume": 12345,
            "adjClose": 50.0,
            "divCash": 0.0,
            "splitFactor": 1.0,
        }
    ]
    frame = normalize_tiingo_rows(rows)
    assert list(frame.columns) == [
        "date", "open", "high", "low", "close", "volume", "div_cash", "split_factor"
    ]
    assert "adjClose" not in frame.columns
    assert frame.iloc[0]["close"] == 100.0


def test_missing_split_factor_defaults_to_one() -> None:
    rows = [{"date": "2026-01-02T00:00:00.000Z", "close": 100.0}]
    frame = normalize_tiingo_rows(rows)
    assert frame.iloc[0]["split_factor"] == 1.0
    assert frame.iloc[0]["div_cash"] == 0.0


def test_empty_payload_yields_an_empty_frame() -> None:
    assert normalize_tiingo_rows([]).empty


# -- repository round trip --------------------------------------------------


def test_write_then_read_round_trips(tmp_path) -> None:
    repo = BarRepository(tmp_path)
    frame = frame_from(
        [
            (dt.date(2026, 1, 2), 100.0, 0.0, 1.0),
            (dt.date(2026, 1, 5), 101.0, 0.0, 1.0),
        ]
    )
    assert repo.write("TEST", frame) == 2
    out = repo.read("TEST")
    assert len(out) == 2
    assert "adj_close" in out.columns


def test_rewriting_the_same_rows_adds_nothing(tmp_path) -> None:
    repo = BarRepository(tmp_path)
    frame = frame_from([(dt.date(2026, 1, 2), 100.0, 0.0, 1.0)])
    repo.write("TEST", frame)
    assert repo.write("TEST", frame) == 0
    assert len(repo.read("TEST")) == 1


def test_adjustment_is_computed_before_slicing(tmp_path) -> None:
    """Slicing first would drop the later split that makes earlier prices comparable."""
    repo = BarRepository(tmp_path)
    repo.write(
        "TEST",
        frame_from(
            [
                (dt.date(2026, 1, 2), 100.0, 0.0, 1.0),
                (dt.date(2026, 1, 5), 102.0, 0.0, 1.0),
                (dt.date(2026, 1, 6), 51.0, 0.0, 2.0),  # split AFTER the slice
            ]
        ),
    )
    sliced = repo.read("TEST", end=dt.date(2026, 1, 5), adjustment="split")
    assert len(sliced) == 2
    # Still divided by the later split, because adjustment saw the full history.
    assert sliced.iloc[0]["adj_close"] == pytest.approx(50.0)


def test_raw_adjustment_returns_unmodified_close(tmp_path) -> None:
    repo = BarRepository(tmp_path)
    repo.write(
        "TEST",
        frame_from(
            [
                (dt.date(2026, 1, 2), 100.0, 0.0, 1.0),
                (dt.date(2026, 1, 5), 51.0, 0.0, 2.0),
            ]
        ),
    )
    out = repo.read("TEST", adjustment="none")
    assert out.iloc[0]["adj_close"] == 100.0


def test_unknown_adjustment_is_rejected(tmp_path) -> None:
    repo = BarRepository(tmp_path)
    repo.write("TEST", frame_from([(dt.date(2026, 1, 2), 100.0, 0.0, 1.0)]))
    with pytest.raises(Exception, match="unknown adjustment"):
        repo.read("TEST", adjustment="magic")


def test_recording_a_requested_range_widens_it(tmp_path) -> None:
    repo = BarRepository(tmp_path)
    repo.write("TEST", frame_from([(dt.date(2026, 1, 2), 100.0, 0.0, 1.0)]))
    repo.record_requested("TEST", dt.date(2026, 1, 1), dt.date(2026, 1, 31))
    repo.record_requested("TEST", dt.date(2025, 1, 1), dt.date(2026, 1, 15))
    cov = repo.coverage("TEST")
    assert cov.requested_start == dt.date(2025, 1, 1)
    assert cov.requested_end == dt.date(2026, 1, 31)


def test_reading_an_unknown_symbol_returns_empty_not_an_error(tmp_path) -> None:
    assert BarRepository(tmp_path).read("NOPE").empty
