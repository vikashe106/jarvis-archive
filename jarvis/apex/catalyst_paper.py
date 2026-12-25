"""The catalyst timing experiment's rules, as pure functions.

Question (docs/PAPER_TIMING_EXPERIMENT.md): when `catalyst_watch` flags a
positive high- or medium-materiality event, does entering at the next runner
cycle earn more than entering the same name at a random later time?

Two paper sleeves trade the same signal stream:

  - **alert** enters in the alert's own session (the first runner cycle at or
    after the alert, regular hours only);
  - **control** enters at ONE randomly drawn 10-minute slot in the next
    `control_sessions` regular sessions after the alert's session.

Everything that is not the entry time is shared, so the paired difference is
the value of timing: the stop and target are fixed ONCE, from the live price at
the first in-session cycle after the alert, and both sleeves exit at the same
time stop. If the price is already at or below the shared stop when the control
slot arrives, the control stays in cash -- which is what a delayed entry with
the same stop would actually have done -- and that pair counts with a control
return of zero.

The control slot is drawn deterministically from a hash of the event id and a
fixed salt, at intake, and written to the append-only signal log before either
sleeve acts. It cannot be redrawn after the price moves, and anyone can
recompute it.

Nothing here measures an edge, sizes a position, or touches a broker. The
`expected_edge_bps` on each signal is the ASSUMED edge from `SizingPolicy`,
labelled as such, exactly as APEX paper does (CLAUDE.md, APEX rule 1).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from typing import Any

from jarvis.apex.exits import ExitPolicy, plan_exit
from jarvis.apex.sizing import SizingPolicy
from jarvis.core.clock import (
    ET,
    is_trading_day,
    next_trading_day,
    regular_close_time,
    to_et,
    trading_days_between,
)
from jarvis.core.enums import (
    DataType,
    Provider,
    RegimeLabel,
    Severity,
    SignalDirection,
    VerificationLevel,
)
from jarvis.core.events import EventSource, MarketEvent
from jarvis.core.market import Quote
from jarvis.core.provenance import Provenance
from jarvis.core.signals import ExitPlan, TradeProposal, TradeSignal

__all__ = [
    "SLEEVES",
    "STRATEGY_IDS",
    "STRATEGY_VERSION",
    "CatalystPolicy",
    "bars_fresh",
    "bars_missing",
    "build_entry_proposal",
    "control_slot",
    "due_for_entry",
    "entry_feasibility",
    "entry_window_closed",
    "evidence_for_review",
    "fix_levels",
    "intake",
    "is_active",
    "session_slots",
    "settle",
    "signal_session",
    "time_stop",
    "timely_trade",
]

STRATEGY_VERSION = "1"
SLEEVES = ("alert", "control")
STRATEGY_IDS = {"alert": "catalyst_alert_paper", "control": "catalyst_control_paper"}
#: Changing the salt redraws every control slot: that is a new experiment.
SLOT_SALT = "jarvis-catalyst-control-slot-v1"

#: Per-sleeve states. PENDING waits for its entry window; SENT has a resting
#: entry order; HELD has a position; CLOSED is out; SKIPPED never entered (the
#: reason follows a colon).
ACTIVE_STATES = frozenset({"PENDING", "SENT", "HELD"})

_SYMBOL = re.compile(r"^[A-Z][A-Z.\-]{0,9}$")


@dataclass(frozen=True)
class CatalystPolicy:
    """Every knob of the experiment. Changing one after registration is a new
    hypothesis, not a tweak."""

    materialities: frozenset[str] = frozenset({"high", "medium"})
    direction: str = "positive"
    #: An event first seen this long after it was published is old news, not
    #: an alert. 7 of the 38 qualifying rows of 2026-11-29..12-13 were.
    max_alert_lag: dt.timedelta = dt.timedelta(hours=24)
    #: Daily bars may lag today by at most this many completed sessions before
    #: their volatility may set a stop (safety invariant 10).
    max_bar_age_sessions: int = 3
    #: Sessions from the alert session to the shared time stop.
    holding_sessions: int = 5
    #: The control slot is drawn over this many sessions after the alert session.
    control_sessions: int = 2
    slot_minutes: int = 10
    first_slot: dt.time = dt.time(9, 40)
    #: The last slot (and the time stop) sits this long before the close, so a
    #: refused order still has cycles left to retry in.
    close_margin: dt.timedelta = dt.timedelta(minutes=30)
    max_positions: int = 8
    invested_fraction: float = 0.95
    #: Conviction sizing (operator decision 2026-12-13). Each signal risks
    #: `risk_per_trade` of the experiment's base equity at its stop, scaled by
    #: 0.5 + conviction (0.5x to 1.5x), capped at `max_position_fraction` of
    #: base equity. The share count is fixed ONCE per signal, so both sleeves
    #: hold the same number of shares and timing stays the only difference.
    risk_per_trade: float = 0.01
    max_position_fraction: float = 0.15
    conviction_weights: tuple[tuple[str, float], ...] = (
        ("event", 0.4), ("corroboration", 0.3), ("apex", 0.3))
    #: An APEX score older than this is treated as missing, not used.
    apex_max_age: dt.timedelta = dt.timedelta(days=3)
    #: The stated conviction behind the ASSUMED edge. Not a measurement.
    assumed_conviction: float = 0.75
    collar: float = 0.002
    sizing: SizingPolicy = field(default_factory=SizingPolicy)

    @property
    def assumed_edge_bps(self) -> Decimal:
        annual = self.sizing.assumed_edge(self.assumed_conviction)
        return Decimal(str(round(annual * self.holding_sessions / 252 * 10_000, 2)))

    @property
    def exits(self) -> ExitPolicy:
        # Stop width scales with the holding period it has to survive.
        return ExitPolicy(holding_days=self.holding_sessions)


# -- the calendar --------------------------------------------------------------


def _at(day: dt.date, clock: dt.time) -> dt.datetime:
    return dt.datetime.combine(day, clock, tzinfo=ET).astimezone(dt.UTC)


def _last_slot(day: dt.date, policy: CatalystPolicy) -> dt.datetime:
    return _at(day, regular_close_time(day)) - policy.close_margin


def session_slots(day: dt.date, policy: CatalystPolicy) -> list[dt.datetime]:
    """The 10-minute entry slots of one regular session, in UTC."""
    if not is_trading_day(day):
        return []
    slot, last = _at(day, policy.first_slot), _last_slot(day, policy)
    out = []
    while slot <= last:
        out.append(slot)
        slot += dt.timedelta(minutes=policy.slot_minutes)
    return out


def signal_session(first_seen: dt.datetime, policy: CatalystPolicy) -> dt.date:
    """The session the alert sleeve enters in: the alert's own trading day if
    it arrived before that day's last slot, otherwise the next trading day."""
    local = to_et(first_seen)
    day = local.date()
    if is_trading_day(day) and first_seen <= _last_slot(day, policy):
        return day
    return next_trading_day(day)


def _sessions_after(day: dt.date, n: int) -> list[dt.date]:
    out, d = [], day
    for _ in range(n):
        d = next_trading_day(d)
        out.append(d)
    return out


def control_slot(event_id: str, alert_session: dt.date, policy: CatalystPolicy) -> dt.datetime:
    """One slot, uniform over the next `control_sessions` sessions, drawn from
    a hash of the event id. Deterministic: the same event always gets the same
    slot, and nothing that happens to the price afterwards can change it."""
    slots = [s for d in _sessions_after(alert_session, policy.control_sessions)
             for s in session_slots(d, policy)]
    seed = int(hashlib.sha256(f"{SLOT_SALT}|{event_id}".encode()).hexdigest(), 16)
    return random.Random(seed).choice(slots)


def time_stop(alert_session: dt.date, policy: CatalystPolicy) -> dt.datetime:
    """Shared by both sleeves: the last slot of the session `holding_sessions`
    after the alert session."""
    return _last_slot(_sessions_after(alert_session, policy.holding_sessions)[-1], policy)


# -- intake --------------------------------------------------------------------


def _parse(stamp: Any) -> dt.datetime | None:
    try:
        at = dt.datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return at.astimezone(dt.UTC) if at.tzinfo else None


def is_active(signal: dict) -> bool:
    return any(signal["status"].get(s, "").split(":")[0] in ACTIVE_STATES for s in SLEEVES)


def _evidence_hash(row: dict) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def evidence_for_review(signal: dict, events: Iterable[dict], now: dt.datetime) -> list[MarketEvent]:
    """Bind a cited row to exactly what was recorded at intake. Never upgrade headlines."""
    from jarvis.research.context import Event

    rows = [r for r in events if isinstance(r, dict) and r.get("id") == signal["signal_id"]]
    if len(rows) != 1 or _evidence_hash(rows[0]) != signal.get("evidence_hash"):
        return []
    row = rows[0]
    try:
        event = Event(**{k: v for k, v in row.items() if k != "id"})
        published, seen = _parse(event.time), _parse(event.first_seen)
        if (not published or not seen or not published <= seen <= now
                or published != _parse(signal["published"]) or seen != _parse(signal["first_seen"])
                or event.id != signal["signal_id"] or event.symbol != signal["symbol"]
                or event.kind != signal["kind"] or event.materiality != signal["materiality"]
                or event.title[:200] != signal["title"] or event.url != signal["url"]
                or event.direction != "positive" or not event.source.strip()):
            return []
        provider = Provider.INTERNAL
        verification = VerificationLevel.UNVERIFIED
        kind = DataType.NEWS
        if event.kind.startswith("filing:"):
            kind = DataType.FILING
            accession = re.fullmatch(r"SEC EDGAR (\d{10}-\d{2}-\d{6})", event.source)
            if accession and re.fullmatch(
                r"https://www\.sec\.gov/Archives/edgar/data/\d+/" + accession[1].replace("-", "") + "/",
                event.url,
            ):
                provider = Provider.SEC_EDGAR
                if event.confirmed is True:
                    verification = VerificationLevel.PRIMARY_CONFIRMED
        elif event.kind == "earnings:surprise":
            kind = DataType.EARNINGS
        return [MarketEvent(
            event_id=event.id, headline=event.title, published_at=published, ingested_at=seen,
            tickers=(event.symbol,), severity=Severity(event.materiality), verification=verification,
            provenance=Provenance(provider=provider, data_type=kind, symbol=event.symbol,
                                  event_time=published, publication_time=published, retrieval_time=seen),
            sources=(EventSource(provider=provider, source_name=event.source, url=event.url,
                                 published_at=published, seen_at=seen),),
        )]
    except (KeyError, TypeError, ValueError, AttributeError):
        return []


def intake(events: Iterable[dict], known: dict[str, dict], *, start: dt.datetime,
           policy: CatalystPolicy, universe: set[str] | None = None,
           as_of: dt.datetime | None = None) -> tuple[list[dict], list[dict]]:
    """New signals from catalyst events, plus the qualifying events suppressed.

    An event qualifies if its materiality and direction match the policy, it
    was first seen at or after the experiment start, and it is not already
    known. A symbol takes at most one active signal: a second event while an
    earlier signal for the same name is still pending or held in EITHER sleeve
    is suppressed, so the two sleeves always face the same set of signals.
    """
    active_symbols = {s["symbol"] for s in known.values() if is_active(s)}
    fresh: list[dict] = []
    suppressed: list[dict] = []
    rows = {}
    conflicts = set()
    for ev in events:
        if (not isinstance(ev, dict) or not isinstance(ev.get("id"), str)
                or not ev["id"] or ev["id"] in known):
            continue
        if str(ev.get("materiality")) not in policy.materialities:
            continue
        if str(ev.get("direction")) != policy.direction:
            continue
        seen = _parse(ev.get("first_seen"))
        symbol = str(ev.get("symbol") or "").upper()
        if seen is None or seen < start or (as_of is not None and seen > as_of) or not _SYMBOL.match(symbol):
            continue
        if universe is not None and symbol not in universe:
            continue  # only names that passed the liquid-universe screen are tradable
        # Quarantine both versions without interrupting other signals or exit checks.
        if rows.setdefault(ev["id"], (seen, symbol, ev))[2] != ev:
            conflicts.add(ev["id"])
    for seen, symbol, ev in sorted(rows.values(), key=lambda r: (r[0], r[2]["id"])):
        published = _parse(ev.get("time"))
        base = {"signal_id": ev["id"], "symbol": symbol, "kind": ev.get("kind"),
                "materiality": ev.get("materiality"), "first_seen": seen.isoformat(),
                "published": published.isoformat() if published else None,
                "title": str(ev.get("title") or "")[:200], "url": ev.get("url") or ""}
        if ev["id"] in conflicts:
            suppressed.append({**base, "reason": "conflicting catalyst identity"})
            continue
        if published is None:
            suppressed.append({**base, "reason": "no publication time, so its lag is unknown"})
            continue
        if published > seen:
            suppressed.append({**base, "reason": "publication after first sighting"})
            continue
        if seen - published > policy.max_alert_lag:
            suppressed.append({**base, "reason": f"first seen {seen - published} after publication"})
            continue
        if symbol in active_symbols:
            suppressed.append({**base, "reason": "an earlier signal for this symbol is still active"})
            continue
        session = signal_session(seen, policy)
        fresh.append({
            **base,
            "evidence_hash": _evidence_hash(ev),
            "alert_session": session.isoformat(),
            "control_slot": control_slot(ev["id"], session, policy).isoformat(),
            "time_stop": time_stop(session, policy).isoformat(),
            "levels": None,
            "status": {"alert": "PENDING", "control": "PENDING"},
        })
        active_symbols.add(symbol)
    return fresh, suppressed


# -- levels and entry windows ---------------------------------------------------


def bars_missing(last_bar: dt.date, today: dt.date) -> int:
    """Completed sessions after `last_bar` and before `today` with no bar."""
    return len([d for d in trading_days_between(last_bar + dt.timedelta(days=1), today)
                if d < today])


def bars_fresh(last_bar: dt.date | None, today: dt.date, policy: CatalystPolicy) -> bool:
    return (last_bar is not None and last_bar < today and is_trading_day(last_bar)
            and bars_missing(last_bar, today) <= policy.max_bar_age_sessions)


def timely_trade(quote: Quote | None, symbol: str, now: dt.datetime) -> bool:
    """Verify the dated trade separately from the quote envelope."""
    if (quote is None or quote.symbol != symbol or quote.last_trade_price is None
            or quote.last_trade_time is None or quote.last_trade_price != quote.effective_price
            or quote.last_trade_price <= 0):
        return False
    provenance = quote.provenance
    rule = provenance.policy()
    return rule is not None and all(
        dt.timedelta(0) <= now - stamp <= rule.max_age
        for stamp in (quote.last_trade_time, provenance.event_time, provenance.retrieval_time)
    )


def fix_levels(signal: dict, price: Decimal, volatility: float | None, now: dt.datetime,
               policy: CatalystPolicy) -> dict | None:
    """The shared stop and target, from the live price at the first in-session
    cycle after the alert. None (and the signal unchanged) without volatility."""
    if (signal.get("levels") or not due_for_entry(signal, "alert", now, policy)
            or volatility is None or not math.isfinite(volatility) or volatility <= 0
            or not price.is_finite() or price <= 0):
        return None
    levels = plan_exit(signal["symbol"], entry=float(price), volatility=volatility,
                       policy=policy.exits)
    if levels is None:
        return None
    cents = Decimal("0.01")
    return {
        "reference_price": str(price),
        "stop": str(Decimal(str(levels.stop)).quantize(cents, rounding=ROUND_HALF_UP)),
        "target": str(Decimal(str(levels.target)).quantize(cents, rounding=ROUND_HALF_UP)),
        "volatility": volatility,
        "fixed_at": now.isoformat(),
    }


def _window(signal: dict, sleeve: str, policy: CatalystPolicy) -> tuple[dt.datetime, dt.datetime]:
    if sleeve == "alert":
        day = dt.date.fromisoformat(signal["alert_session"])
        opens = max(_at(day, policy.first_slot), _parse(signal["first_seen"]) or _at(day, policy.first_slot))
    else:
        opens = _parse(signal["control_slot"])
        day = to_et(opens).date()
    return opens, _last_slot(day, policy)


def due_for_entry(signal: dict, sleeve: str, now: dt.datetime, policy: CatalystPolicy) -> bool:
    """True while this sleeve's entry window is open and it has not entered."""
    if signal["status"].get(sleeve) != "PENDING":
        return False
    opens, closes = _window(signal, sleeve, policy)
    return opens <= now <= closes


def entry_window_closed(signal: dict, sleeve: str, now: dt.datetime, policy: CatalystPolicy) -> bool:
    return signal["status"].get(sleeve) == "PENDING" and now > _window(signal, sleeve, policy)[1]


def settle(signal: dict, sleeve: str, *, held: bool, pending_buy: bool,
           now: dt.datetime, policy: CatalystPolicy) -> str | None:
    """Advance one sleeve's state from what its paper account shows. Returns
    the new state, or None when nothing changed.

      SENT    -> HELD     the entry filled (fully or partly)
      SENT    -> PENDING  the order went unfilled and was cancelled, window open
      SENT    -> SKIPPED  the same, window closed
      HELD    -> CLOSED   the position is gone (an exit filled)
      PENDING -> SKIPPED  the entry window closed without an entry
    """
    state = signal["status"].get(sleeve, "")
    new: str | None = None
    if state == "SENT":
        if held:
            new = "HELD"
        elif not pending_buy:
            closes = _window(signal, sleeve, policy)[1]
            new = "PENDING" if now <= closes else "SKIPPED: entry order did not fill"
    elif state == "HELD" and not held and not pending_buy:
        new = "CLOSED"
    elif state == "PENDING" and not pending_buy and now > _window(signal, sleeve, policy)[1]:
        new = "SKIPPED: entry window passed"
    if new is None or new == state:
        return None
    signal["status"][sleeve] = new
    return new


# -- conviction sizing ------------------------------------------------------------


def _event_part(signal: dict) -> float:
    """Results judged on reported numbers beat headlines; high beats medium."""
    if signal.get("kind") == "earnings:surprise":
        return 1.0
    return {"high": 2 / 3, "medium": 1 / 3}.get(str(signal.get("materiality")), 0.0)


def count_sources(events: Iterable[dict], signal: dict, *, until: dt.datetime,
                  policy: CatalystPolicy) -> int:
    """Distinct sources reporting a qualifying event on the name, known by `until`.

    Counted when the shares are fixed, not at intake: the signal fires on the
    FIRST event, when by construction nothing has corroborated it yet. The
    window runs from 24 hours before that first sighting to `until`, and only
    events first seen by `until` count, so the count is point-in-time.
    """
    first = _parse(signal.get("first_seen"))
    if first is None:
        return 1
    seen_sources = set()
    for ev in events:
        if not isinstance(ev, dict) or str(ev.get("symbol") or "").upper() != signal.get("symbol"):
            continue
        if str(ev.get("materiality")) not in policy.materialities or str(ev.get("direction")) != policy.direction:
            continue
        at = _parse(ev.get("first_seen"))
        published = _parse(ev.get("time"))
        if not at or not published or not dt.timedelta(0) <= at - published <= policy.max_alert_lag:
            continue
        source = str(ev.get("source") or "").strip()
        if at is not None and source and first - dt.timedelta(hours=24) <= at <= until:
            seen_sources.add(source.lower())
    return max(1, len(seen_sources))


def _corroboration_part(sources: int) -> float:
    """Independent sources reporting a positive event on the name within 24 hours."""
    return 0.0 if sources <= 1 else 0.5 if sources == 2 else 1.0


def _apex_part(score: float | None) -> float | None:
    """The APEX composite, 0.5 (neutral) -> 0 up to 0.75 -> 1. None stays None."""
    if score is None or not math.isfinite(score):
        return None
    return min(1.0, max(0.0, (score - 0.5) / 0.25))


def conviction(signal: dict, apex_score: float | None, policy: CatalystPolicy) -> tuple[float, dict]:
    """Deterministic conviction in [0, 1] and its parts.

    A missing part (no fresh APEX score) is EXCLUDED and the remaining weights
    renormalised. It is never imputed: a neutral 0.5 would look like evidence.
    No language model contributes to any part (safety invariant 4).
    """
    parts = {"event": _event_part(signal),
             "corroboration": _corroboration_part(int(signal.get("sources") or 1)),
             "apex": _apex_part(apex_score)}
    weights = dict(policy.conviction_weights)
    used = {k: v for k, v in parts.items() if v is not None}
    total = sum(weights[k] for k in used)
    score = sum(weights[k] * v for k, v in used.items()) / total if total else 0.0
    return round(score, 4), parts


def conviction_shares(*, base_equity: Decimal, price: Decimal, stop: Decimal, score: float,
                      policy: CatalystPolicy) -> int:
    """Whole shares: risk budget / distance to stop, capped by position size."""
    if price <= stop or price <= 0 or base_equity <= 0:
        return 0
    budget = base_equity * Decimal(str(policy.risk_per_trade)) * Decimal(str(0.5 + score))
    by_risk = budget / (price - stop)
    by_cap = base_equity * Decimal(str(policy.max_position_fraction)) / price
    return int(min(by_risk, by_cap).to_integral_value(rounding=ROUND_DOWN))


def size_signal(signal: dict, *, apex_score: float | None, base_equity: Decimal,
                policy: CatalystPolicy) -> dict:
    """Add conviction and the shared share count to a signal's fixed levels."""
    levels = signal["levels"]
    score, parts = conviction(signal, apex_score, policy)
    shares = conviction_shares(base_equity=base_equity, price=Decimal(levels["reference_price"]),
                               stop=Decimal(levels["stop"]), score=score, policy=policy)
    levels.update({"conviction": score, "conviction_parts": parts, "shares": shares,
                   "sources": int(signal.get("sources") or 1), "apex_score": apex_score,
                   "base_equity": str(base_equity)})
    return levels


def entry_feasibility(policy: CatalystPolicy, hard_policy: Any, risk_state: Any = None,
                      now: dt.datetime | None = None) -> list[str]:
    """Reasons NO entry can pass the RiskManager under this run's policies.

    Empty means an entry is possible in principle; it never means one will
    pass. Checks only what holds for every signal and every quote:

      - the assumed gross edge against the net minimum. Round-trip costs are
        never negative, so a zero-spread quote is the best case (audit A15).
        Pass the hard policy the runner actually loaded: a paper-only overlay
        that lowers the minimum (operator file) is then reflected here;
      - a manual halt or active breaker in the shared risk state (audit A03).

    Reporting only. The RiskManager still decides each entry; nothing here can
    approve one, and nothing reads this to loosen a limit.
    """
    reasons: list[str] = []
    minimum = Decimal(str(hard_policy.per_trade.min_expected_edge_bps))
    gross = policy.assumed_edge_bps
    if gross < minimum:
        reasons.append(
            f"assumed gross edge {gross} bps is below the required net {minimum} bps even at "
            "zero cost, so the RiskManager refuses every entry"
        )
    if risk_state is not None:
        at = now or dt.datetime.now(dt.UTC)
        try:
            if risk_state.manual_halt:
                reasons.append("manual halt active in the shared risk state")
            for trip in risk_state.active_trips(at):
                reasons.append(f"active breaker {trip.reason.value} since {trip.tripped_at.isoformat()}")
        except (AttributeError, TypeError, ValueError):
            reasons.append("shared risk state unreadable; entry eligibility unknown")
    return reasons


def build_entry_proposal(signal: dict, sleeve: str, *, price: Decimal, regime: RegimeLabel,
                         now: dt.datetime, policy: CatalystPolicy) -> tuple[TradeProposal | None, str]:
    """A gate-ready entry proposal at the SHARED levels, or (None, why)."""
    levels = signal.get("levels")
    if not levels:
        return None, "no shared stop yet (no volatility or no in-session price)"
    stop, target = Decimal(levels["stop"]), Decimal(levels["target"])
    if price <= stop:
        return None, f"price {price} at or below the shared stop {stop}; stays in cash"
    if price >= target:
        return None, f"price {price} already at or above the shared target {target}"
    exit_plan = ExitPlan(
        stop_price=stop, target_price=target,
        time_stop=_parse(signal["time_stop"]),
        invalidation_note="shared stop, target and time stop of the paired timing experiment",
    )
    edge = policy.assumed_edge_bps
    signal_obj = TradeSignal(
        strategy_id=STRATEGY_IDS[sleeve],
        strategy_version=STRATEGY_VERSION,
        symbol=signal["symbol"],
        direction=SignalDirection.LONG,
        signal_time=now,
        expected_edge_bps=edge,
        expected_downside_bps=Decimal(str(round(float((price - stop) / price) * 10_000, 2))),
        confidence=Decimal(str(policy.assumed_conviction)),
        horizon=dt.timedelta(days=round(policy.holding_sessions * 7 / 5)),
        reference_price=price,
        exit_plan=exit_plan,
        regime_at_signal=regime,
        catalyst_event_ids=(signal["signal_id"],),
        features={"volatility": float(levels["volatility"])},
        model_version="catalyst-timing-v1",
        rationale=(
            f"{sleeve} sleeve of the catalyst timing experiment: {signal['materiality']} "
            f"{signal['kind']} event first seen {signal['first_seen']}. Edge {edge}bps over "
            f"{policy.holding_sessions} sessions is ASSUMED (conviction "
            f"{policy.assumed_conviction} x max_assumed_edge), not measured."
        ),
    )
    return TradeProposal(signal=signal_obj, exit_plan=exit_plan, shadow=False), ""
