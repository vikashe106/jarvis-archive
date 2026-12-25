"""The catalyst timing experiment's rules (jarvis/apex/catalyst_paper.py)."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from jarvis.apex.catalyst_paper import (
    STRATEGY_IDS,
    CatalystPolicy,
    bars_fresh,
    bars_missing,
    build_entry_proposal,
    control_slot,
    conviction,
    conviction_shares,
    count_sources,
    due_for_entry,
    entry_window_closed,
    fix_levels,
    intake,
    is_active,
    session_slots,
    settle,
    signal_session,
    size_signal,
    time_stop,
)
from jarvis.core.clock import ET
from jarvis.core.enums import RegimeLabel

P = CatalystPolicy()
MON = dt.date(2026, 12, 14)
START = dt.datetime(2026, 12, 13, tzinfo=dt.UTC)


def et(day: dt.date, h: int, m: int = 0) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(h, m), tzinfo=ET).astimezone(dt.UTC)


def event(eid="e1", symbol="TEST", *, materiality="high", direction="positive",
          seen=None, lag=dt.timedelta(hours=2)) -> dict:
    seen = seen or et(MON, 10)
    return {"id": eid, "symbol": symbol, "kind": "news:earnings", "materiality": materiality,
            "direction": direction, "first_seen": seen.isoformat(),
            "time": (seen - lag).isoformat() if lag is not None else None,
            "title": "Test beats estimates", "url": "https://example.com/x"}


# -- calendar -------------------------------------------------------------------


def test_session_slots_every_ten_minutes_until_thirty_before_close() -> None:
    slots = session_slots(MON, P)
    assert slots[0] == et(MON, 9, 40) and slots[-1] == et(MON, 15, 30)
    assert len(slots) == 36
    assert session_slots(dt.date(2026, 12, 13), P) == []      # Sunday
    assert session_slots(dt.date(2026, 12, 25), P) == []      # Christmas


def test_early_close_day_has_fewer_slots() -> None:
    eve = dt.date(2026, 12, 24)                                # 13:00 close
    assert session_slots(eve, P)[-1] == et(eve, 12, 30)


@pytest.mark.parametrize("seen, expected", [
    (et(MON, 10), MON),                                        # during the session
    (et(MON, 7), MON),                                         # pre-market
    (et(MON, 15, 45), dt.date(2026, 12, 15)),                  # after the last slot
    (et(dt.date(2026, 12, 12), 11), MON),                      # Saturday
    (et(dt.date(2026, 12, 25), 9), dt.date(2026, 12, 28)),     # holiday
])
def test_signal_session(seen, expected) -> None:
    assert signal_session(seen, P) == expected


def test_control_slot_is_deterministic_and_inside_the_next_two_sessions() -> None:
    a = control_slot("evt-123", MON, P)
    assert a == control_slot("evt-123", MON, P)
    allowed = set(session_slots(dt.date(2026, 12, 15), P)) | set(session_slots(dt.date(2026, 12, 16), P))
    days = set()
    for i in range(300):
        slot = control_slot(f"evt-{i}", MON, P)
        assert slot in allowed
        days.add(slot.astimezone(ET).date())
    assert days == {dt.date(2026, 12, 15), dt.date(2026, 12, 16)}


def test_time_stop_is_the_last_slot_five_sessions_on() -> None:
    assert time_stop(MON, P) == et(dt.date(2026, 12, 21), 15, 30)
    # Across Christmas: Tue 22 Dec -> 23, 24, 28, 29, 30.
    assert time_stop(dt.date(2026, 12, 22), P) == et(dt.date(2026, 12, 30), 15, 30)


def test_bar_freshness_counts_completed_sessions_only() -> None:
    fri, thu = dt.date(2026, 12, 11), dt.date(2026, 12, 10)
    assert bars_missing(fri, MON) == 0                         # weekend is not a session
    assert bars_missing(thu, MON) == 1                         # Friday missing
    assert bars_fresh(dt.date(2026, 12, 8), MON, P)            # Wed..Fri missing: 3
    assert not bars_fresh(dt.date(2026, 12, 7), MON, P)        # 4 missing
    assert not bars_fresh(dt.date(2026, 9, 17), MON, P)        # the September stragglers
    assert not bars_fresh(None, MON, P)


# -- intake ---------------------------------------------------------------------


def test_intake_takes_only_positive_high_or_medium_after_the_start() -> None:
    events = [
        event("a", "AAA"),
        event("b", "BBB", materiality="medium"),
        event("c", "CCC", materiality="low"),
        event("d", "DDD", direction="negative"),
        event("e", "EEE", direction="unknown"),
        event("f", "FFF", seen=START - dt.timedelta(minutes=1)),
        event("g", "not a ticker!"),
    ]
    fresh, suppressed = intake(events, {}, start=START, policy=P)
    assert [s["symbol"] for s in fresh] == ["AAA", "BBB"]
    assert suppressed == []
    s = fresh[0]
    assert s["status"] == {"alert": "PENDING", "control": "PENDING"}
    assert s["alert_session"] == MON.isoformat() and s["levels"] is None
    assert s["control_slot"] == control_slot("a", MON, P).isoformat()


def test_only_liquid_universe_names_are_taken() -> None:
    fresh, _ = intake([event("a", "AAA"), event("b", "BBB")], {}, start=START, policy=P,
                      universe={"BBB"})
    assert [s["symbol"] for s in fresh] == ["BBB"]


def test_old_news_and_undated_news_are_suppressed_not_dropped() -> None:
    fresh, suppressed = intake([
        event("ok", "AAA", lag=dt.timedelta(hours=23)),
        event("old", "BBB", lag=dt.timedelta(hours=25)),
        event("undated", "CCC", lag=None),
    ], {}, start=START, policy=P)
    assert [s["signal_id"] for s in fresh] == ["ok"]
    reasons = {s["signal_id"]: s["reason"] for s in suppressed}
    assert "after publication" in reasons["old"]
    assert "unknown" in reasons["undated"]


def test_one_active_signal_per_symbol_across_both_sleeves() -> None:
    first, _ = intake([event("a")], {}, start=START, policy=P)
    known = {first[0]["signal_id"]: first[0]}
    later = event("b", seen=et(MON, 11))
    fresh, suppressed = intake([later], known, start=START, policy=P)
    assert fresh == [] and suppressed[0]["signal_id"] == "b"
    # Still active while ONE sleeve holds it.
    known["a"]["status"] = {"alert": "CLOSED", "control": "SENT"}
    assert intake([later], known, start=START, policy=P)[0] == []
    known["a"]["status"] = {"alert": "CLOSED", "control": "SKIPPED: stays in cash"}
    assert not is_active(known["a"])
    fresh, _ = intake([later], known, start=START, policy=P)
    assert [s["signal_id"] for s in fresh] == ["b"]


def test_two_events_for_one_symbol_in_one_batch_keep_the_earliest() -> None:
    fresh, suppressed = intake([event("late", seen=et(MON, 12)), event("early", seen=et(MON, 10))],
                               {}, start=START, policy=P)
    assert [s["signal_id"] for s in fresh] == ["early"]
    assert [s["signal_id"] for s in suppressed] == ["late"]


def test_known_events_are_not_taken_twice() -> None:
    first, _ = intake([event("a")], {}, start=START, policy=P)
    again, suppressed = intake([event("a")], {"a": first[0]}, start=START, policy=P)
    assert again == [] and suppressed == []


# -- windows --------------------------------------------------------------------


def _signal(**over) -> dict:
    s = intake([event("a")], {}, start=START, policy=P)[0][0]
    s.update(over)
    return s


def test_alert_window_is_the_alert_session_from_first_sight() -> None:
    s = _signal()
    assert not due_for_entry(s, "alert", et(MON, 9, 59), P)
    assert due_for_entry(s, "alert", et(MON, 10, 0), P)
    assert due_for_entry(s, "alert", et(MON, 15, 30), P)
    assert not due_for_entry(s, "alert", et(MON, 15, 31), P)
    assert entry_window_closed(s, "alert", et(MON, 15, 31), P)


def test_control_window_opens_at_its_slot_only() -> None:
    s = _signal()
    slot = dt.datetime.fromisoformat(s["control_slot"])
    assert not due_for_entry(s, "control", slot - dt.timedelta(minutes=1), P)
    assert due_for_entry(s, "control", slot, P)
    assert not due_for_entry(s, "control", et(MON, 10), P)      # never in the alert session


def test_a_sleeve_that_already_entered_is_not_due() -> None:
    s = _signal()
    s["status"]["alert"] = "SENT"
    assert not due_for_entry(s, "alert", et(MON, 10), P)
    assert not entry_window_closed(s, "alert", et(MON, 16), P)


def test_settle_moves_each_sleeve_by_what_the_account_shows() -> None:
    s = _signal()
    s["status"]["alert"] = "SENT"
    assert settle(s, "alert", held=False, pending_buy=True, now=et(MON, 10, 5), policy=P) is None
    assert settle(s, "alert", held=True, pending_buy=False, now=et(MON, 10, 5), policy=P) == "HELD"
    assert settle(s, "alert", held=True, pending_buy=False, now=et(MON, 11), policy=P) is None
    assert settle(s, "alert", held=False, pending_buy=False, now=et(MON, 11), policy=P) == "CLOSED"
    assert is_active(s)                       # control is still PENDING
    s["status"]["control"] = "CLOSED"
    assert not is_active(s)


def test_unfilled_entry_retries_inside_the_window_and_skips_after() -> None:
    s = _signal()
    s["status"]["alert"] = "SENT"
    assert settle(s, "alert", held=False, pending_buy=False, now=et(MON, 10, 20), policy=P) == "PENDING"
    s["status"]["alert"] = "SENT"
    assert settle(s, "alert", held=False, pending_buy=False, now=et(MON, 15, 45),
                  policy=P).startswith("SKIPPED")


def test_pending_past_its_window_is_skipped() -> None:
    s = _signal()
    assert settle(s, "alert", held=False, pending_buy=False, now=et(MON, 15, 45),
                  policy=P) == "SKIPPED: entry window passed"
    assert s["status"]["control"] == "PENDING"


def test_held_keeps_the_symbol_active() -> None:
    s = _signal()
    s["status"] = {"alert": "HELD", "control": "SKIPPED: stays in cash"}
    assert is_active(s)


# -- levels and proposals -------------------------------------------------------


def test_levels_need_volatility() -> None:
    assert fix_levels(_signal(), Decimal("100"), None, et(MON, 10), P) is None
    assert fix_levels(_signal(), Decimal("100"), 0.0, et(MON, 10), P) is None
    lv = fix_levels(_signal(), Decimal("100"), 0.40, et(MON, 10), P)
    assert Decimal(lv["stop"]) < Decimal("100") < Decimal(lv["target"])


def test_both_sleeves_use_the_same_shared_levels() -> None:
    s = _signal()
    s["levels"] = fix_levels(s, Decimal("100"), 0.40, et(MON, 10), P)
    a, _ = build_entry_proposal(s, "alert", price=Decimal("100"), regime=RegimeLabel.UNKNOWN,
                                now=et(MON, 10), policy=P)
    c, _ = build_entry_proposal(s, "control", price=Decimal("103"), regime=RegimeLabel.UNKNOWN,
                                now=et(dt.date(2026, 12, 15), 11), policy=P)
    assert a.exit_plan == c.exit_plan
    assert a.signal.strategy_id == STRATEGY_IDS["alert"]
    assert c.signal.strategy_id == STRATEGY_IDS["control"]
    assert a.signal.catalyst_event_ids == ("a",)
    assert "ASSUMED" in a.signal.rationale


def test_control_below_the_shared_stop_stays_in_cash() -> None:
    s = _signal()
    s["levels"] = fix_levels(s, Decimal("100"), 0.40, et(MON, 10), P)
    stop = Decimal(s["levels"]["stop"])
    proposal, why = build_entry_proposal(s, "control", price=stop, regime=RegimeLabel.UNKNOWN,
                                         now=et(MON, 10), policy=P)
    assert proposal is None and "stays in cash" in why


def test_no_proposal_without_levels() -> None:
    proposal, why = build_entry_proposal(_signal(), "alert", price=Decimal("100"),
                                         regime=RegimeLabel.UNKNOWN, now=et(MON, 10), policy=P)
    assert proposal is None and "no shared stop" in why

# -- conviction sizing ------------------------------------------------------------


def test_conviction_parts_and_weights() -> None:
    sig = {"kind": "earnings:surprise", "materiality": "high", "sources": 3}
    score, parts = conviction(sig, 0.75, P)
    assert parts == {"event": 1.0, "corroboration": 1.0, "apex": 1.0} and score == 1.0
    score, parts = conviction({"kind": "news:analyst", "materiality": "medium", "sources": 1}, 0.5, P)
    assert parts["event"] == pytest.approx(1 / 3) and parts["corroboration"] == 0 and parts["apex"] == 0
    assert score == pytest.approx(0.4 / 3, abs=1e-4)


def test_missing_apex_is_excluded_not_imputed() -> None:
    sig = {"kind": "news:mna", "materiality": "high", "sources": 2}
    score, parts = conviction(sig, None, P)
    assert parts["apex"] is None
    assert score == pytest.approx((0.4 * 2 / 3 + 0.3 * 0.5) / 0.7, abs=1e-4)
    assert conviction(sig, float("nan"), P)[1]["apex"] is None


def test_shares_scale_with_conviction_and_respect_the_cap() -> None:
    base = Decimal("10000")
    low = conviction_shares(base_equity=base, price=Decimal("100"), stop=Decimal("90"), score=0.0, policy=P)
    high = conviction_shares(base_equity=base, price=Decimal("100"), stop=Decimal("90"), score=1.0, policy=P)
    assert (low, high) == (5, 15)                     # $50 and $150 risked over a $10 stop
    tight = conviction_shares(base_equity=base, price=Decimal("100"), stop=Decimal("99"), score=1.0, policy=P)
    assert tight == 15                                # 150 by risk, capped at 15% of $10k = 15 shares
    assert conviction_shares(base_equity=base, price=Decimal("100"), stop=Decimal("100"), score=1, policy=P) == 0
    assert conviction_shares(base_equity=base, price=Decimal("2000"), stop=Decimal("1900"), score=0, policy=P) == 0


def test_size_signal_fixes_one_share_count_for_both_sleeves() -> None:
    sig = {"kind": "news:guidance", "materiality": "high", "sources": 1,
           "levels": {"reference_price": "50", "stop": "46", "target": "58", "volatility": 0.3}}
    levels = size_signal(sig, apex_score=None, base_equity=Decimal("10000"), policy=P)
    # (0.4 x 2/3 + 0.3 x 0) / 0.7 = 0.381; $100 x 0.881 risked over a $4 stop = 22 shares.
    assert levels["conviction"] == pytest.approx(0.381, abs=1e-3) and levels["shares"] == 22
    assert sig["levels"]["shares"] == 22              # stored on the signal both sleeves read
    assert levels["conviction_parts"]["apex"] is None and levels["sources"] == 1


def test_sources_are_counted_point_in_time_when_shares_are_fixed() -> None:
    sig = {"symbol": "AAA", "first_seen": et(MON, 8).isoformat()}
    evs = [event("a", "AAA", seen=et(MON, 8)), event("b", "AAA", seen=et(MON, 9)),
           event("c", "AAA", seen=et(MON, 9, 30)), event("d", "AAA", seen=et(MON, 11)),
           event("e", "BBB", seen=et(MON, 9)), event("f", "AAA", seen=et(MON, 9), direction="negative"),
           event("g", "AAA", seen=et(MON - dt.timedelta(days=2), 9))]
    for e, src in zip(evs, ["Reuters", "Benzinga", "reuters", "Dow Jones", "WSJ", "CNBC", "AP"], strict=True):
        e["source"] = src
    # By 10:00: Reuters and Benzinga (case-folded duplicate, other symbol,
    # negative, too-old and not-yet-seen events excluded).
    assert count_sources(evs, sig, until=et(MON, 10), policy=P) == 2
    assert count_sources(evs, sig, until=et(MON, 12), policy=P) == 3
    assert count_sources([], sig, until=et(MON, 12), policy=P) == 1


def test_intake_requires_admissible_public_time_and_unique_source_identity():
    now = et(MON, 10)
    early = event("a", lag=dt.timedelta(seconds=-1))
    future = event("b", seen=now + dt.timedelta(minutes=2))
    good = event("c")
    fresh, suppressed = intake([early, future, good, good], {}, start=START, policy=P, as_of=now)
    assert [r["signal_id"] for r in fresh] == ["c"]
    assert [r["signal_id"] for r in suppressed] == ["a"]
    fresh, suppressed = intake([good, dict(good, symbol="OTHER"), event("d", "BBB")],
                               {}, start=START, policy=P, as_of=now)
    assert [r["signal_id"] for r in fresh] == ["d"]
    assert [(s["signal_id"], s["reason"]) for s in suppressed] == [("c", "conflicting catalyst identity")]


@pytest.mark.parametrize("state", ["HELD", "PENDING", "SENT"])
def test_pending_buy_prevents_premature_terminal_state(state):
    signal = _signal()
    signal["status"]["alert"] = state
    assert settle(signal, "alert", held=False, pending_buy=True, now=et(MON, 15), policy=P) is None
    assert signal["status"]["alert"] == state


def test_control_cannot_create_or_replace_the_alert_reference():
    signal = _signal()
    assert not bars_fresh(MON, MON, P)
    assert not bars_fresh(MON + dt.timedelta(days=1), MON, P)
    delayed = dt.datetime.fromisoformat(signal["control_slot"])
    assert fix_levels(signal, Decimal("100"), .4, delayed, P) is None
    signal["levels"] = fix_levels(signal, Decimal("100"), .4, et(MON, 10), P)
    assert signal["levels"]
    assert fix_levels(signal, Decimal("110"), .4, et(MON, 11), P) is None


def test_old_or_undated_trade_cannot_borrow_quote_time(fresh_quote, now):
    from jarvis.apex.catalyst_paper import timely_trade

    fresh = fresh_quote.model_copy(update={"last_trade_time": now})
    assert timely_trade(fresh, fresh.symbol, now)
    for when in (None, now + dt.timedelta(seconds=1), now - dt.timedelta(seconds=20)):
        quote = fresh.model_copy(update={"last_trade_time": when})
        assert not timely_trade(quote, quote.symbol, now)
