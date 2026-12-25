"""The paper scorecard: Wilson intervals, R-multiples, pairing, and a verdict
that refuses to speak on too few trades."""

from __future__ import annotations

import datetime as dt

import pytest

from jarvis.apex.scorecard import (
    MIN_TRADES,
    ClosedTrade,
    barrier_of,
    pair_trades,
    score,
    wilson_interval,
)

T0 = dt.datetime(2026, 9, 23, 14, tzinfo=dt.UTC)


def _trade(entry, exit_, stop, reason="stop hit", spy=0.0, day=0):
    return ClosedTrade(symbol="X", opened=T0 + dt.timedelta(days=day),
                       closed=T0 + dt.timedelta(days=day + 5), entry=entry,
                       exit=exit_, stop=stop, reason=reason, spy_return=spy)


def test_wilson_matches_known_values() -> None:
    lo, hi = wilson_interval(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)
    assert wilson_interval(0, 0) is None


def test_wilson_narrows_with_sample() -> None:
    small, large = wilson_interval(6, 10), wilson_interval(600, 1000)
    assert (small[1] - small[0]) > 5 * (large[1] - large[0])


def test_r_multiple_is_move_over_risk() -> None:
    assert _trade(100, 90, 90).r_multiple == pytest.approx(-1.0)
    assert _trade(100, 120, 90).r_multiple == pytest.approx(2.0)
    assert _trade(100, 105, 100).r_multiple is None  # no risk defined


@pytest.mark.parametrize("reason,barrier", [
    ("stop hit", "stop"), ("target hit", "target"), ("time stop", "time"),
    ("fell out of APEX top-N", "rotated"),
])
def test_exit_reasons_map_to_barriers(reason, barrier) -> None:
    assert barrier_of(reason) == barrier


def test_pairing_uses_the_matching_open_and_avg_cost() -> None:
    events = [
        {"event": "open", "symbol": "AAA", "ts": "2026-09-01T14:00:00+00:00", "limit": "10.05", "stop": "9"},
        {"event": "open", "symbol": "BBB", "ts": "2026-09-01T14:01:00+00:00", "limit": "20", "stop": "18"},
        {"event": "close", "symbol": "AAA", "ts": "2026-09-05T14:00:00+00:00", "exit": "11",
         "avg_cost": "10.00", "reason": "fell out of APEX top-N"},
    ]
    spy = {"2026-09-01": 100.0, "2026-09-05": 101.0}
    closed, still_open = pair_trades(events, spy_at=lambda t: spy.get(f"{t:%Y-%m-%d}"))
    assert [t.symbol for t in closed] == ["AAA"] and [o["symbol"] for o in still_open] == ["BBB"]
    t = closed[0]
    assert t.entry == 10.0 and t.r_multiple == pytest.approx(1.0)
    assert t.excess_vs_spy == pytest.approx(0.10 - 0.01)


def test_no_verdict_below_the_minimum_sample() -> None:
    wins = [_trade(100, 120, 90, "target hit", day=i) for i in range(MIN_TRADES - 1)]
    card = score(wins)
    assert card.verdict.startswith("INSUFFICIENT SAMPLE")
    assert card.win_rate == 1.0  # the number is shown; the verdict is withheld


def test_verdicts_once_the_sample_is_large_enough() -> None:
    good = [_trade(100, 120 if i % 3 else 90, 90, day=i, spy=0.0) for i in range(40)]
    assert score(good).verdict.startswith("POSITIVE")
    bad = [_trade(100, 90 if i % 4 else 105, 90, day=i) for i in range(40)]
    assert score(bad).verdict.startswith("NEGATIVE")
    flat = [_trade(100, 110 if i % 2 else 90, 90, day=i) for i in range(40)]
    assert score(flat).verdict.startswith("INDISTINGUISHABLE")


def test_positive_r_that_trails_spy_is_not_called_positive() -> None:
    # Every trade gains, but SPY gained more over the same window: drift, not skill.
    drift = [_trade(100, 120 if i % 3 else 90, 90, day=i, spy=0.30) for i in range(40)]
    assert not score(drift).verdict.startswith("POSITIVE")
