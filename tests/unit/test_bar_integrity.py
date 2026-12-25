"""Gaps, placeholders, ticker reuse and terminal events, valued by hand."""

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from jarvis.research.bar_integrity import (
    affected_label_rows,
    flat_zero_volume_runs,
    session_gaps,
    suspected_identity_change,
    unexplained_jumps,
)
from jarvis.research.security_events import REGISTRY, TerminalEvent, load
from jarvis.research.swing_book import GapPolicy, MissingMark, PriceHistory, simulate
from jarvis.storage.bars import split_adjust

DAYS = [dt.date(2026, 12, 1) + dt.timedelta(days=i) for i in range(8)]


def frame(opens, closes, volume=1000.0):
    f = pd.DataFrame({"date": DAYS[:len(opens)], "open": opens, "high": closes, "low": closes,
                      "close": closes, "volume": volume, "split_factor": 1.0, "div_cash": 0.0})
    f["high"] = f[["open", "close"]].max(axis=1)
    f["low"] = f[["open", "close"]].min(axis=1)
    f["adj_close"] = split_adjust(f)
    return f


def book(f, horizon=3, policy=GapPolicy(), events=None, start=0):
    panel = pd.DataFrame({"date": DAYS, "symbol": "Z"})
    rows = f.dropna(subset=["close"])
    history = PriceHistory(DAYS, lambda s: rows, events or {})
    return simulate(panel, lambda g: pd.Index(["A"]) if g["date"].iloc[0] == DAYS[start] else pd.Index([]),
                    horizon, prices=history, cost=0.0, policy=policy)


def position(b, horizon):
    """Value path of the one funded sleeve, per dollar invested (others hold cash)."""
    nav = np.cumprod(1 + b.gross)
    return nav * horizon - (horizon - 1)


# --------------------------------------------------------------------- calendar checks

def test_gaps_are_counted_in_exchange_sessions():
    sessions = DAYS
    gaps = session_gaps([DAYS[0], DAYS[1], DAYS[4], DAYS[5]], sessions)
    assert [(g.after, g.resume, g.missing_sessions, g.position) for g in gaps] == [(DAYS[1], DAYS[4], 2, 1)]
    assert session_gaps(DAYS, sessions) == []


def test_label_rows_crossing_a_gap():
    dates = [DAYS[0], DAYS[1], DAYS[2], DAYS[6], DAYS[7]]
    gaps = session_gaps(dates, DAYS)
    # gap after position 2: rows t in [2-h, 2] enter or exit across it
    assert affected_label_rows(dates, gaps, 1) == [DAYS[1], DAYS[2]]
    assert affected_label_rows(dates, gaps, 5) == dates[:3]


def test_placeholders_and_missing_splits():
    f = frame([10, 10, 12, 12, 12, 12], [10, 12, 12, 12, 12, 12])
    f.loc[2:, "volume"] = 0
    assert flat_zero_volume_runs(f) == [(DAYS[2], DAYS[5], 4)]
    g = frame([10, 10, 1, 1], [10, 10, 1, 1])
    assert unexplained_jumps(g) == [(DAYS[2], pytest.approx(-0.9))]
    g.loc[2, "split_factor"] = 10.0
    assert unexplained_jumps(g) == []


def test_identity_change_screen_needs_a_long_gap_and_a_break():
    n = 60
    days = list(pd.bdate_range("2024-01-01", periods=n).date)
    f = pd.DataFrame({"date": days, "open": 36.0, "close": 36.0, "volume": 200_000.0})
    f.loc[30:, ["open", "close"]] = 25.0
    f.loc[30:, "volume"] = 1_500.0
    sessions = days[:30] + list(pd.bdate_range(days[30], periods=1).date)
    gaps = session_gaps(days, sessions + list(pd.bdate_range("2024-01-01", periods=n + 40).date))
    assert gaps == []  # contiguous on its own calendar
    cal = list(pd.bdate_range("2024-01-01", periods=n + 40).date)
    moved = f.copy()
    moved.loc[30:, "date"] = cal[60:90]
    [gap] = session_gaps(moved["date"].tolist(), cal)
    assert gap.missing_sessions == 30
    assert suspected_identity_change(moved, gap)
    flat = moved.copy()
    flat.loc[30:, ["open", "close"]] = 36.0
    flat.loc[30:, "volume"] = 200_000.0
    assert not suspected_identity_change(flat, gap)


# --------------------------------------------------------------------- registry

def test_registry_loads_and_requires_sources(tmp_path):
    events = load()
    assert events["BNKU"].last_trade == dt.date(2024, 7, 24)
    assert events["BNKU"].settlement == dt.date(2024, 7, 25)
    assert {"BNKU", "BNKD", "NRGU", "NRGD"} <= set(events)
    raw = json.loads(REGISTRY.read_text(encoding="utf-8"))
    raw["events"][0]["source"] = "memory"
    bad = tmp_path / "e.json"
    bad.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="openable source"):
        load(bad)
    raw["events"][0]["source"] = "https://x"
    raw["events"].append(dict(raw["events"][0]))
    bad.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="One terminal event"):
        load(bad)


# --------------------------------------------------------------------- valuation

def test_strict_default_still_refuses_a_hole():
    f = frame([10] * 8, [10, 11, np.nan, 12, 12, 12, 12, 12])
    with pytest.raises(MissingMark, match="Unresolved holding A"):
        book(f)


def test_stale_mark_books_no_return_until_a_real_price():
    f = frame([10] * 8, [10, 11, np.nan, 12, 12, 12, 12, 12])
    f.loc[4, "open"] = 12
    b = book(f, policy=GapPolicy(max_stale=1))
    # entry open day 1 at 10; closes 11, (stale 11), 12; exit open day 4 = 12
    assert position(b, 3)[:4] == pytest.approx([1.1, 1.1, 1.2, 1.2])  # day 2 stale
    assert position(b, 3)[-1] == pytest.approx(1.2)
    assert b.stale_marks == 1 and not b.terminal


def test_delayed_exit_uses_the_next_real_open_within_the_window():
    f = frame([10, 10, 10, 10, np.nan, 13, 13, 13], [10] * 8)
    f.loc[4, "close"] = 10
    b = book(f, policy=GapPolicy(max_stale=1))
    assert b.delayed_exits == 1
    assert position(b, 3)[-1] == pytest.approx(1.3)
    with pytest.raises(MissingMark):
        book(f)


def test_unregistered_terminal_requires_an_explicit_recovery():
    f = frame([10] * 8, [10, 10, 11, np.nan, np.nan, np.nan, np.nan, np.nan])
    with pytest.raises(MissingMark, match="Unresolved holding A"):
        book(f, policy=GapPolicy(max_stale=1))
    for recovery in (1.0, 0.3):
        b = book(f, policy=GapPolicy(max_stale=1, terminal_recovery=recovery))
        assert [(s, d) for s, d, _ in b.terminal] == [("A", DAYS[3])]
        assert position(b, 3)[-1] == pytest.approx(1.1 * recovery)


def test_registered_ticker_reuse_ends_the_old_security_even_when_strict():
    """BNKU: the file continues with a different, cheaper security after a gap.
    Without the event the old holding would be marked on the new one's price."""
    f = frame([36.0] * 8, [36.0, 36.13, 36.13, 25.0, 24.0, 23.0, 22.0, 21.0])
    f.loc[1, "open"] = 36.0
    event = TerminalEvent("A", "issuer_call", DAYS[2], DAYS[3], None, "https://example.test")
    b = book(f, horizon=4, events={"A": event})
    assert [(s, d) for s, d, _ in b.terminal] == [("A", DAYS[3])]
    assert "last close proxy" in b.terminal[0][2]
    assert position(b, 4)[-1] == pytest.approx(36.13 / 36.0)
    valued = TerminalEvent("A", "merger_cash", DAYS[2], DAYS[3], 40.0, "https://example.test")
    assert position(book(f, horizon=4, events={"A": valued}), 4)[-1] == pytest.approx(40 / 36)


def test_placeholder_rows_are_not_trades():
    f = frame([10.0, 10, 11, 11, 11, 11, 11, 11], [10.0, 10, 11, 11, 11, 11, 11, 11])
    f.loc[3:, "volume"] = 0  # vendor forward-fill after the last trade on day 2
    with pytest.raises(MissingMark):
        book(f, horizon=4)
    b = book(f, horizon=4, policy=GapPolicy(terminal_recovery=1.0))
    assert [(s, d) for s, d, _ in b.terminal] == [("A", DAYS[3])]
    assert position(b, 4)[-1] == pytest.approx(1.1)


def test_entry_without_an_open_is_skipped_only_under_an_explicit_policy():
    f = frame([10, np.nan, 10, 10, 10, 10, 10, 10], [10] * 8)
    with pytest.raises(MissingMark):
        book(f)
    b = book(f, policy=GapPolicy(max_stale=1))
    assert b.skipped_entries == 1 and b.entries == 0
    assert b.gross == pytest.approx(np.zeros(7))


def test_panel_labels_never_span_a_missing_session():
    """The positional label for a row before a hole used a far later exit (BNKU)."""
    from jarvis.research.swing_panel import PanelConfig, build_labels

    cal = list(pd.bdate_range("2025-01-01", periods=12).date)
    have = cal[:4] + cal[8:]  # four sessions missing after position 3
    f = pd.DataFrame({"date": have, "open": [100.0, 100, 100, 100, 50, 50, 50, 50],
                      "adj_close": [100.0, 100, 100, 100, 50, 50, 50, 50]})
    cfg = PanelConfig(horizons=(2,))
    old = build_labels(f, cal[-1], cfg)
    assert old["fwd_ret_2d"].iloc[1] == pytest.approx(-0.5)  # spliced across the hole
    new = build_labels(f, cal[-1], cfg, sessions=cal)
    # row 0 enters at position 1 and exits at 3, before the hole
    assert list(new["exit_kind_2d"].iloc[:4]) == ["normal", "gap", "gap", "gap"]
    assert new["fwd_ret_2d"].iloc[1:4].isna().all()
    assert new["fwd_ret_2d"].iloc[4] == pytest.approx(0.0)  # after the hole, a normal label


def test_membership_uses_the_latest_snapshot_at_or_before_each_date(tmp_path):
    from jarvis.research.swing_book import Membership

    for day, names in [("2025-03-31", ["A", "B"]), ("2025-06-30", ["B", "C"])]:
        pd.DataFrame({"symbol": ["A", "B", "C"], "passed": [s in names for s in "ABC"]}).to_parquet(
            tmp_path / f"{day}.parquet")
    m = Membership(tmp_path)
    assert m.at(dt.date(2025, 6, 29)) == {"A", "B"}  # never the nearer future snapshot
    assert m.at(dt.date(2025, 6, 30)) == {"B", "C"}
    with pytest.raises(MissingMark):
        m.at(dt.date(2025, 1, 1))
    panel = pd.DataFrame({"date": [dt.date(2025, 4, 1)] * 3 + [dt.date(2025, 7, 1)] * 3,
                          "symbol": ["A", "B", "C"] * 2})
    kept, counts = m.restrict(panel)
    assert list(zip(kept["date"], kept["symbol"], strict=True)) == [
        (dt.date(2025, 4, 1), "A"), (dt.date(2025, 4, 1), "B"),
        (dt.date(2025, 7, 1), "B"), (dt.date(2025, 7, 1), "C")]
    assert counts["rows_removed"] == 2


def test_clean_bars_drops_successor_rows_and_vendor_fills_only():
    from jarvis.research.bar_integrity import clean_bars

    f = frame([10, 10, 11, 11, 11, 11, 11, 11], [10, 10, 11, 11, 11, 11, 11, 11])
    f.loc[3:, "volume"] = 0  # trailing forward-fill after the last trade on day 2
    out, counts = clean_bars(f)
    assert out["date"].tolist() == DAYS[:3] and counts == {"after_terminal": 0, "placeholders": 5}
    out, counts = clean_bars(frame([10.0] * 8, [10.0] * 8), last_trade=DAYS[4])
    assert out["date"].iloc[-1] == DAYS[4] and counts["after_terminal"] == 3
    # two zero-volume days are below the run length: kept, prices untouched
    g = frame([10.0] * 8, [10.0] * 8)
    g.loc[2:3, "volume"] = 0
    out, counts = clean_bars(g)
    assert len(out) == 8 and counts["placeholders"] == 0


def test_dollar_volume_is_actual_turnover_across_a_reverse_split():
    from jarvis.research.bar_integrity import volume_in_adjusted_shares
    from jarvis.storage.bars import apply_close_factor, split_adjust

    # 1-for-10 reverse split on day 2: price 1 -> 10, shares traded 1,000 -> 100.
    raw = pd.DataFrame({
        "date": DAYS[:4], "open": [1.0, 1.0, 10.0, 10.0], "high": [1.0, 1.0, 10.0, 10.0],
        "low": [1.0, 1.0, 10.0, 10.0], "close": [1.0, 1.0, 10.0, 10.0],
        "volume": [1000.0, 1000.0, 100.0, 100.0], "split_factor": [1.0, 1.0, 0.1, 1.0],
    })
    raw["adj_close"] = split_adjust(raw)
    out = apply_close_factor(volume_in_adjusted_shares(raw))
    assert (out["close"] * out["volume"]).tolist() == pytest.approx([1000.0] * 4)
    # without the volume step, pre-split turnover is inflated tenfold
    naive = apply_close_factor(raw)
    assert (naive["close"] * naive["volume"]).iloc[0] == pytest.approx(10_000.0)
