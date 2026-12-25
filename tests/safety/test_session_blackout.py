"""The opening and closing blackout windows.

`no_entry_first_minutes: 5` and `no_entry_last_minutes: 10` have been in
risk_policy.yaml since the first commit and nothing read them. They are the
widest-spread windows of the day -- the open is price discovery after an
overnight of accumulated orders, the close is the auction -- and on an account
whose entire research problem is a 5.5bps gap between edge and cost, paying an
auction spread to be five minutes earlier is the wrong trade.
"""

from __future__ import annotations

import datetime as dt

from jarvis.core.clock import ET
from jarvis.risk.manager import RiskManager
from jarvis.risk.policy import RiskPolicy, SessionPolicy


def at(year: int, month: int, day: int, hour: int, minute: int) -> dt.datetime:
    return dt.datetime(year, month, day, hour, minute, tzinfo=ET).astimezone(dt.UTC)


def manager(**session_kw) -> RiskManager:
    policy = RiskPolicy.load()
    if session_kw:
        policy = policy.model_copy(
            update={"sessions": SessionPolicy(**session_kw)}
        )
    return RiskManager(policy)


# A normal Thursday, and the half-day after Thanksgiving 2026 (closes 13:00 ET).
NORMAL = (2026, 11, 19)
HALF_DAY = (2026, 11, 27)


# -- the windows bite --------------------------------------------------------


def test_the_first_minutes_are_blacked_out() -> None:
    assert manager()._session_blackout(at(*NORMAL, 9, 32)) is not None


def test_the_last_minutes_are_blacked_out() -> None:
    assert manager()._session_blackout(at(*NORMAL, 15, 55)) is not None


def test_the_middle_of_the_session_is_clear() -> None:
    for hour, minute in ((9, 36), (12, 0), (15, 45)):
        assert manager()._session_blackout(at(*NORMAL, hour, minute)) is None


def test_the_boundary_opens_exactly_when_the_policy_says() -> None:
    """09:34:59 is inside the five-minute window; 09:35:00 is not."""
    built = manager()
    assert built._session_blackout(at(*NORMAL, 9, 34)) is not None
    assert built._session_blackout(at(*NORMAL, 9, 35)) is None


def test_the_closing_boundary_matches_the_policy() -> None:
    built = manager()
    assert built._session_blackout(at(*NORMAL, 15, 50)) is None
    assert built._session_blackout(at(*NORMAL, 15, 51)) is not None


# -- half-days, which is why the window is not a clock constant --------------


def test_the_close_blackout_tracks_an_early_close() -> None:
    """The market shuts at 13:00 ET after Thanksgiving. A hard-coded 15:50
    cutoff would sit almost three hours after the close and gate nothing."""
    built = manager()
    assert built._session_blackout(at(*HALF_DAY, 12, 55)) is not None
    assert built._session_blackout(at(*HALF_DAY, 12, 45)) is None


def test_past_the_close_is_not_reported_as_the_blackout() -> None:
    """It is closed, not "within the last ten minutes". The session check
    already refuses it, and reporting the wrong cause would corrupt the audit
    trail, whose purpose is the most fundamental reason a trade did not
    happen."""
    assert manager()._session_blackout(at(*HALF_DAY, 15, 55)) is None


def test_a_non_trading_day_defers_to_the_session_check() -> None:
    """Thanksgiving Day itself. Returning a blackout reason here would report
    the wrong cause for a market that is simply shut."""
    assert manager()._session_blackout(at(2026, 11, 26, 12, 0)) is None


def test_a_weekend_defers_to_the_session_check() -> None:
    assert manager()._session_blackout(at(2026, 11, 21, 12, 0)) is None


# -- the policy is the source of the numbers --------------------------------


def test_a_wider_policy_blacks_out_more() -> None:
    wide = manager(no_entry_first_minutes=30, no_entry_last_minutes=30)
    # 09:59 is inside a 30-minute window from the 09:30 open; 10:00 is exactly
    # the boundary and therefore outside it.
    assert wide._session_blackout(at(*NORMAL, 9, 59)) is not None
    assert wide._session_blackout(at(*NORMAL, 10, 0)) is None
    assert wide._session_blackout(at(*NORMAL, 15, 40)) is not None


def test_zero_minutes_disables_a_window() -> None:
    """An operator who sets it to zero means it, and the check must not invent
    a floor."""
    off = manager(no_entry_first_minutes=0, no_entry_last_minutes=0)
    assert off._session_blackout(at(*NORMAL, 9, 30)) is None
    assert off._session_blackout(at(*NORMAL, 15, 59)) is None


def test_the_shipped_policy_carries_the_documented_windows() -> None:
    sessions = RiskPolicy.load().sessions
    assert sessions.no_entry_first_minutes == 5
    assert sessions.no_entry_last_minutes == 10


def test_the_reason_names_the_window_and_why() -> None:
    opening = manager()._session_blackout(at(*NORMAL, 9, 32))
    closing = manager()._session_blackout(at(*NORMAL, 15, 55))
    assert "first 5 minutes" in opening and "widest spreads" in opening
    assert "last 10 minutes" in closing and "auction" in closing


# -- it blocks entries and only entries -------------------------------------


def test_the_blackout_is_consulted_on_the_entry_path() -> None:
    import inspect

    source = inspect.getsource(RiskManager.evaluate_entry)
    assert "_session_blackout" in source


def test_the_blackout_is_not_consulted_on_any_exit_path() -> None:
    """A window that blocked exits would trap a position through the close,
    which is when overnight gap risk is taken on."""
    import inspect

    from jarvis.execution.engine import DecisionEngine

    assert "_session_blackout" not in inspect.getsource(DecisionEngine.evaluate_exit)
