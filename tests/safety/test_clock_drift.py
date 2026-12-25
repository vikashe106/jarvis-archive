"""Clock drift, the freshness limit that undermines the other three.

`max_clock_drift_seconds: 30` was the last unread field in risk_policy.yaml.
Quote age, portfolio age and regime age are all computed as `now - timestamp`
against the local clock. If that clock is wrong they are all wrong together,
and the dangerous direction is silent: a slow clock makes a stale quote look
fresh, so a trade is priced off a quote that has already moved.
"""

from __future__ import annotations

import datetime as dt
import inspect

import pytest

from jarvis.core.clock import clock_drift_seconds, parse_http_date
from jarvis.core.enums import TradingMode
from jarvis.risk.manager import RiskManager
from jarvis.risk.policy import RiskPolicy

SERVER = dt.datetime(2026, 9, 5, 15, 0, 0, tzinfo=dt.UTC)


def manager() -> RiskManager:
    return RiskManager(
        RiskPolicy.load(), trading_mode=TradingMode.LIVE, live_capital_limit=None
    )


# -- reading the server's clock ----------------------------------------------


def test_an_http_date_parses_to_utc() -> None:
    assert parse_http_date("Sat, 05 Sep 2026 15:00:00 GMT") == SERVER


def test_a_header_without_an_offset_is_read_as_utc() -> None:
    """The one place a naive timestamp may be assumed rather than refused: RFC
    9110 mandates GMT, so the format itself specifies the zone. Everywhere else
    in this project a naive datetime raises."""
    parsed = parse_http_date("Sat, 05 Sep 2026 15:00:00")
    assert parsed is not None and parsed.tzinfo is not None


def test_a_missing_or_malformed_header_is_none_not_an_error() -> None:
    """A broker that omits `Date` must not take the risk gate down with it."""
    for value in (None, "", "nonsense", "Sat, 99 Xxx 2026"):
        assert parse_http_date(value) is None


# -- the drift itself ----------------------------------------------------------


def test_a_fast_local_clock_is_positive() -> None:
    local = SERVER + dt.timedelta(seconds=45)
    assert clock_drift_seconds(SERVER, local) == 45.0


def test_a_slow_local_clock_is_negative() -> None:
    """The sign is kept because the two directions are not equally dangerous."""
    local = SERVER - dt.timedelta(seconds=45)
    assert clock_drift_seconds(SERVER, local) == -45.0


def test_no_server_time_means_no_measurement() -> None:
    assert clock_drift_seconds(None) is None


def test_a_naive_server_time_is_refused() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        clock_drift_seconds(dt.datetime(2026, 9, 5, 15, 0), SERVER)


# -- the gate ------------------------------------------------------------------


def test_the_gate_consults_drift() -> None:
    source = inspect.getsource(RiskManager.evaluate_entry)
    assert "max_clock_drift_seconds" in source
    assert "clock_drift" in source


def test_both_directions_breach_the_limit() -> None:
    """Checked on the absolute value. A fast clock only blocks trading, but a
    limit that ignored it would be silently one-sided."""
    source = inspect.getsource(RiskManager.evaluate_entry)
    assert "abs(clock_drift_seconds)" in source


def test_the_reason_reports_the_direction() -> None:
    source = inspect.getsource(RiskManager.evaluate_entry)
    assert "ahead of" in source and "behind" in source


def test_unknown_drift_does_not_block() -> None:
    """No request has been made yet, or the server sent no `Date`. Refusing
    then would be refusing for lack of a measurement rather than because of
    one -- and it would block every entry on a cold start."""
    source = inspect.getsource(RiskManager.evaluate_entry)
    assert "if clock_drift_seconds is not None:" in source


def test_the_shipped_policy_carries_a_drift_limit() -> None:
    freshness = RiskPolicy.load().freshness
    assert freshness.max_clock_drift_seconds == 30
    # A drift limit at or above the quote-age limit could never bind before the
    # quote itself was refused, which would make it decorative.
    assert freshness.max_clock_drift_seconds > freshness.max_quote_age_seconds


# -- the client measures it ----------------------------------------------------


def test_the_client_records_drift_from_every_response() -> None:
    from jarvis.providers.broker import mcp_client

    source = inspect.getsource(mcp_client.RobinhoodMcpClient._post)
    assert "parse_http_date" in source
    assert 'headers.get("date")' in source


def test_drift_is_measured_before_an_error_is_raised() -> None:
    """A 4xx or 5xx still carries a `Date`, and a broker erroring is exactly
    when knowing the clock is wrong would be useful. Measuring after the raise
    would discard it."""
    from jarvis.providers.broker import mcp_client

    source = inspect.getsource(mcp_client.RobinhoodMcpClient._post)
    assert source.index("parse_http_date") < source.index("status_code >= 400")


def test_the_client_exposes_drift_without_a_request() -> None:
    from jarvis.providers.broker.mcp_client import RobinhoodMcpClient

    assert isinstance(
        inspect.getattr_static(RobinhoodMcpClient, "clock_drift"), property
    )


def test_measuring_the_clock_costs_no_extra_call() -> None:
    """RFC 9110 requires `Date` on every response. A risk check that needed its
    own network call to a time service would fail whenever that service did."""
    from jarvis.providers.broker import mcp_client

    source = inspect.getsource(mcp_client.RobinhoodMcpClient._post)
    assert "ntp" not in source.lower()
    assert source.count("self.http.post") == 2  # the request and its 401 retry
