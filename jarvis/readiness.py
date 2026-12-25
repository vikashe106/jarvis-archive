"""Local account-monitor and paper warnings. Never grants authorization."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from jarvis.core.clock import is_regular_hours, to_et
from jarvis.research.freshness import Check, monitor_checks
from jarvis.risk.breakers import RiskState
from jarvis.risk.loss_limits import (
    EquityMarks,
    LossDataError,
    LossLimitMonitor,
    LossStatus,
    latest_external_flow,
)
from jarvis.risk.policy import RiskPolicy


def _monitor_checks(data: Path, now: dt.datetime) -> list[Check]:
    live = data / "live"
    try:
        saved = json.loads((live / "scheduler_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    jobs = saved.get("jobs") if isinstance(saved, dict) else None
    return monitor_checks(jobs if isinstance(jobs, dict) else {}, now)


def loss_reading(data: Path, now: dt.datetime) -> tuple[LossStatus, str]:
    """Recheck persisted evidence independently of the scheduler's success flag."""
    path = data / "live/equity_marks.json"
    try:
        marks = EquityMarks.load_live(path, now)
        if is_regular_hours(now) and to_et(marks.observed_at).date() != to_et(now).date():
            raise LossDataError("Awaiting the first loss observation of this session.")
        assessment = marks.assess(LossLimitMonitor(RiskPolicy.load().loss_limits))
        if assessment.status is LossStatus.UNKNOWN:
            raise LossDataError("Incomplete loss assessment.")
        return assessment.status, (
            f"Last raw balance comparison at {marks.observed_at.isoformat()}. "
            f"Day {assessment.daily_pct:+.2%}, week {assessment.weekly_pct:+.2%}, "
            f"drawdown {assessment.drawdown_pct:+.2%} from {marks.peak_at.isoformat()}. "
            "Transfers are not performance-adjusted."
        )
    except LossDataError as exc:
        return LossStatus.UNKNOWN, f"Current loss UNKNOWN. {exc}"
    except (OSError, ValueError, TypeError, ArithmeticError):
        return LossStatus.UNKNOWN, "Current loss UNKNOWN. Cannot validate the measurement."


def _monitor_report(data: Path, now: dt.datetime) -> tuple[list[str], LossStatus]:
    """Entry vetoes. A recorded success alone cannot establish a valid loss basis."""
    checks = _monitor_checks(data, now)
    warnings = [
        f"{c.name.removeprefix('job ')} {c.detail} (last completed check {c.as_of or 'unknown'})"
        for c in checks if not c.ok
    ]
    status, detail = loss_reading(data, now)
    if status is not LossStatus.WITHIN_LIMITS:
        warnings.append(detail)
    if warnings:
        warnings.insert(0, "Account monitoring degraded. Current loss and protection are unverified.")

    return warnings, status


def account_monitor_warnings(data: Path, now: dt.datetime) -> list[str]:
    return _monitor_report(data, now)[0]


def readiness_warnings(data: Path, now: dt.datetime) -> list[str]:
    """Report independent blockers even if an earlier veto applies."""
    from jarvis.apex.catalyst_paper import STRATEGY_VERSION, CatalystPolicy

    warnings, status = _monitor_report(data, now)
    if status is LossStatus.UNKNOWN:
        try:
            flow = latest_external_flow(data / "real", now)
            if flow:
                warnings.append(
                    f"Latest possible external transfer on {flow.date()}. "
                    "Reconcile with statements before interpreting balance changes as losses."
                )
        except LossDataError:
            message = "Transfer records unavailable or invalid."
            if f"Current loss UNKNOWN. {message}" not in warnings:
                warnings.append(message)
    path = data / "live/risk_state.json"
    try:
        state = RiskState.model_validate_json(path.read_bytes())
        if not {"manual_halt", "trips"} <= state.model_fields_set:
            raise ValueError("incomplete risk state")
        if state.manual_halt:
            warnings.append("Manual halt active.")
        for trip in state.active_trips(now):
            warnings.append(f"Active breaker {trip.reason.value}, triggered {trip.tripped_at.isoformat()}.")
        if state.new_risk_blocked(now):
            warnings.append("Shared risk state blocks both catalyst paper sleeves.")
        elif status is LossStatus.UNKNOWN:
            warnings.append("No active breaker recorded. Loss recovery has not been verified.")
        elif status is LossStatus.BREACHED:
            warnings.append("A measured loss exceeds policy without an active breaker. Review risk state.")
    except (OSError, ValueError, TypeError):
        warnings.append("Risk state unavailable. Entry eligibility unknown.")

    try:
        minimum = RiskPolicy.load().per_trade.min_expected_edge_bps
        gross = CatalystPolicy().assumed_edge_bps
        if gross < minimum:
            warnings.append(
                f"Timing study fails the standard policy even with zero costs. Assumed gross "
                f"{gross:g} bps is below the required net {minimum:g} bps. "
                "Verify any paper-only settings in the run record."
            )
    except (OSError, ValueError):
        warnings.append("Paper study policy unavailable. Feasibility unknown.")
    if STRATEGY_VERSION == "1":
        warnings.append(
            "Paper timing v1 audit A35: the reviewer did not receive the cited event. "
            "Verify the evidence handoff before interpreting results."
        )
    return warnings
