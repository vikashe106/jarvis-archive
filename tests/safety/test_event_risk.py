"""Earnings and unverified-news blackouts.

`block_entry_hours_before_earnings: 24` and `block_on_unverified_high_severity:
true` sat in risk_policy.yaml since the first commit with nothing reading
either.

Earnings are the defining risk of a 2-20 day hold. A report inside the holding
period is a coin flip on a number nobody in this system has an opinion about, it
routinely gaps 10-20% overnight, and stops at this broker are regular-hours
only -- so the position is unprotected across exactly the moment that matters.
"""

from __future__ import annotations

import datetime as dt

from jarvis.core.enums import TradingMode
from jarvis.risk.manager import RiskManager
from jarvis.risk.policy import EventPolicy, RiskPolicy

NOW = dt.datetime(2026, 11, 19, 15, 0, tzinfo=dt.UTC)  # 10:00 ET, mid-session


def manager(**event_kw) -> RiskManager:
    policy = RiskPolicy.load()
    if event_kw:
        policy = policy.model_copy(update={"events": EventPolicy(**event_kw)})
    return RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=None
    )


def hours(n: float) -> dt.datetime:
    return NOW + dt.timedelta(hours=n)


# -- the earnings window -----------------------------------------------------


def test_earnings_inside_the_window_block_an_entry() -> None:
    assert manager()._earnings_blackout(hours(6), NOW) is not None


def test_earnings_just_inside_the_window_still_block() -> None:
    assert manager()._earnings_blackout(hours(23.9), NOW) is not None


def test_earnings_beyond_the_window_do_not_block() -> None:
    assert manager()._earnings_blackout(hours(30), NOW) is None


def test_a_past_report_does_not_block() -> None:
    """The risk is holding *through* the report. Yesterday's is information the
    market already has."""
    assert manager()._earnings_blackout(hours(-2), NOW) is None
    assert manager()._earnings_blackout(hours(-200), NOW) is None


def test_an_unknown_earnings_date_does_not_block() -> None:
    """Deliberate and uncomfortable, so it is tested explicitly rather than
    left implicit. No earnings feed is wired in yet, and refusing every entry
    whose date is unknown would block everything rather than enforce
    anything."""
    assert manager()._earnings_blackout(None, NOW) is None


def test_zero_hours_disables_the_window() -> None:
    off = manager(block_entry_hours_before_earnings=0)
    assert off._earnings_blackout(hours(1), NOW) is None


def test_a_wider_policy_blocks_further_out() -> None:
    wide = manager(block_entry_hours_before_earnings=72)
    assert wide._earnings_blackout(hours(48), NOW) is not None


def test_a_naive_earnings_timestamp_is_refused_rather_than_assumed() -> None:
    """`ensure_aware` raises rather than guessing a timezone, and that is the
    right behaviour here: an earnings time silently assumed to be UTC when it
    was Eastern is off by five hours, which is the difference between blocking
    an entry and holding through the report. Two timezone bugs have already been
    found in this project by taking that seriously."""
    import pytest

    naive = dt.datetime(2026, 11, 19, 21, 0)
    with pytest.raises(ValueError, match="timezone-aware"):
        manager()._earnings_blackout(naive, NOW)


def test_the_reason_says_why_not_just_that() -> None:
    reason = manager()._earnings_blackout(hours(6), NOW)
    assert "24h blackout" in reason
    assert "regular-hours only" in reason


def test_the_shipped_policy_carries_the_documented_window() -> None:
    events = RiskPolicy.load().events
    assert events.block_entry_hours_before_earnings == 24
    assert events.block_on_unverified_high_severity is True


# -- the gate consults both --------------------------------------------------


def test_the_entry_gate_consults_event_risk(
    policy, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    decision = RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=None
    ).evaluate_entry(
        entry_signal, strategy, portfolio, regime, fresh_quote, now=now
    )
    assert "event_risk" in decision.limits_consulted


def test_an_entry_before_earnings_is_refused(
    policy, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    decision = RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=None
    ).evaluate_entry(
        entry_signal,
        strategy,
        portfolio,
        regime,
        fresh_quote,
        next_earnings_at=now + dt.timedelta(hours=6),
        now=now,
    )
    assert decision.is_rejected
    assert any("earnings" in r for r in decision.reasons)


def test_an_unverified_high_severity_story_refuses_an_entry(
    policy, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    """Entering on an unconfirmed report is taking a position on whether the
    report is true, which is a different trade from the one proposed."""
    decision = RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=None
    ).evaluate_entry(
        entry_signal,
        strategy,
        portfolio,
        regime,
        fresh_quote,
        unverified_high_severity=True,
        now=now,
    )
    assert decision.is_rejected
    assert any("unverified" in r for r in decision.reasons)


def test_the_default_is_no_event_block(
    policy, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    """A gate that rejected everything by default would be useless. The absence
    of event data must not itself be a refusal here -- that is recorded as a
    data gap, not enforced as a policy."""
    decision = RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=None
    ).evaluate_entry(
        entry_signal, strategy, portfolio, regime, fresh_quote, now=now
    )
    assert not any("earnings" in r for r in decision.reasons)
    assert not any("unverified" in r for r in decision.reasons)


def test_no_event_parameter_can_bypass_a_check() -> None:
    import inspect

    parameters = set(inspect.signature(RiskManager.evaluate_entry).parameters)
    assert not parameters & {"force", "override", "bypass", "skip_event_checks"}
