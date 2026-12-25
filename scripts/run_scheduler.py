"""Run the monitoring loop.

Wires the real jobs and drives them on a clock. This process CANNOT trade: it
holds no broker write client, no ExecutionEngine, and the MCP client it does
hold is constructed with `allow_writes=False`, so a write tool raises
`McpWriteBlocked` before it reaches the network.

`--once` runs a single pass and exits, which is the form to put behind Task
Scheduler. `--cycles N` runs N passes with real sleeping, for watching it work.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from decimal import Decimal

from jarvis.apex.datafeed import input_fingerprint, scan_inputs
from jarvis.apex.holdings import read_positions
from jarvis.apex.notify import configured_channels, send_all
from jarvis.apex.scan import (
    ScanState,
    diff_against,
    rank,
    score_row,
    scoring_fingerprint,
)
from jarvis.config import get_settings
from jarvis.core.clock import utc_now
from jarvis.execution.engine import DecisionEngine
from jarvis.execution.exit_plans import ExitPlanStore
from jarvis.execution.exit_proposals import proposal_from_decision
from jarvis.execution.journal import ShadowJournal
from jarvis.execution.monitor import PositionMonitor, PositionView, Urgency
from jarvis.providers.broker.adapter import RobinhoodBroker
from jarvis.providers.broker.earnings import parse_earnings_calendar
from jarvis.providers.broker.mcp_client import RobinhoodMcpClient
from jarvis.providers.broker.oauth import RobinhoodOAuthClient
from jarvis.risk.breakers import DEFAULT_STATE_PATH, RiskState
from jarvis.risk.loss_limits import EquityMarks, LossLimitMonitor, LossStatus
from jarvis.risk.manager import RiskManager
from jarvis.risk.policy import RiskPolicy
from jarvis.scheduler.cadence import AfterClose, BeforeClose, Every
from jarvis.scheduler.loop import ScheduledJob, Scheduler
from jarvis.storage.event_archive import EventArchive

ZERO = Decimal("0")

REPO = Path(__file__).resolve().parent.parent
ARCHIVE = REPO / "data/events/event_archive"
STATE = REPO / "data/live/scheduler_state.json"
APEX_STATE = REPO / "data/live/apex_scan_state.json"
EXIT_PLANS = REPO / "data/live/exit_plans.jsonl"
JOURNAL_DIR = REPO / "data/shadow"
EQUITY_MARKS = REPO / "data/live/equity_marks.json"


def _agentic_account(client: RobinhoodMcpClient) -> str | None:
    accounts = client.get_accounts() or {}
    rows = (accounts.get("data") or accounts).get("accounts", [])
    agentic = [r for r in rows if r.get("agentic_allowed")]
    return agentic[0]["account_number"] if agentic else None


def make_reconcile_job() -> ScheduledJob:
    """Compare the book against the broker and flag unprotected positions."""

    def run() -> str:
        oauth = RobinhoodOAuthClient()
        with RobinhoodMcpClient(oauth, allow_writes=False) as client:
            number = _agentic_account(client)
            if number is None:
                return "no agentic account"
            broker = RobinhoodBroker(client, number)
            portfolio = broker.get_portfolio()
            orders = broker.get_open_orders()

        protected = {o.symbol for o in orders if o.side.value.lower() == "sell"}
        unprotected = [p.symbol for p in portfolio.positions if p.symbol not in protected]
        note = f"${portfolio.total_value:,.2f}, {len(portfolio.positions)} positions"
        if unprotected:
            note += f"; UNPROTECTED: {', '.join(sorted(unprotected))}"
        return note

    return ScheduledJob(
        "reconcile", 300.0, run, market_hours_only=True, cadence=Every(300.0)
    )


def make_breaker_job() -> ScheduledJob:
    """Report circuit-breaker state. Reads only; never clears anything.

    Loads from the canonical path rather than constructing a fresh state. A
    bare `RiskState()` starts clean, so this job reported "new risk
    blocked=False" no matter what the operator had set -- and a clean state is
    indistinguishable from a healthy one in the output.
    """

    def run() -> str:
        state = RiskState.load_default()
        blocked = state.new_risk_blocked()
        reasons = state.blocking_reasons()
        return f"new risk blocked={blocked}" + (
            f" ({'; '.join(reasons)})" if reasons else ""
        )

    return ScheduledJob(
        "circuit_breakers", 300.0, run, market_hours_only=False, cadence=Every(300.0)
    )


def make_autonomy_job() -> ScheduledJob:
    """Assert the three authorisations are still where we left them."""

    def run() -> str:
        settings = get_settings()
        enabled = settings.autonomous_trading_enabled
        limit = settings.live_capital_limit_usd
        return f"autonomy={enabled} capital_limit={limit or 0}"

    return ScheduledJob(
        "autonomy_check", 600.0, run, market_hours_only=False, cadence=Every(600.0)
    )


def make_event_job() -> ScheduledJob:
    """Collect news. Runs regardless of market hours.

    A missed run here is permanently unrecoverable -- no provider will sell us
    their 2026 feed in 2030 -- which is why it is the one job that never skips.
    """

    def run() -> str:
        before = EventArchive(ARCHIVE).coverage().total_items
        result = subprocess.run(
            [sys.executable, str(REPO / "scripts/collect_events.py")],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=str(REPO),
        )
        if result.returncode != 0:
            raise RuntimeError((result.stderr or result.stdout)[-200:])
        after = EventArchive(ARCHIVE).coverage()
        return f"+{after.total_items - before} items, {after.total_items:,} total"

    return ScheduledJob(
        "collect_events", 900.0, run, market_hours_only=False, cadence=Every(900.0)
    )


def make_loss_limit_job() -> ScheduledJob:
    """Measure the account against the loss limits and trip breakers.

    The loss section of risk_policy.yaml -- a 3% daily limit, 6% weekly, 15%
    drawdown, five consecutive losses -- was entirely unenforced. The breaker
    reasons existed, their self-expiry rules existed, and nothing ever measured
    a loss. This is the part that fires them.

    It runs on the fast clock during market hours because a daily loss limit
    that is checked once at the close is a limit that has already been breached
    by the time it is noticed.

    Tripping is the only thing it does to risk state. Clearing is the operator's
    act or the calendar's, and a monitor that could clear what it set would let
    the account oscillate in and out of trading during exactly the conditions
    that tripped it.
    """

    def run() -> str:
        oauth = RobinhoodOAuthClient()
        with RobinhoodMcpClient(oauth, allow_writes=False) as client:
            number = _agentic_account(client)
            if number is None:
                return "no agentic account"
            portfolio = RobinhoodBroker(client, number).get_portfolio(
                with_positions=False
            )

        now = utc_now()
        marks = EquityMarks.load(EQUITY_MARKS).observe(portfolio.total_value, now)
        marks.save()

        monitor = LossLimitMonitor(limits=RiskPolicy.load().loss_limits)
        assessment = monitor.assess(
            equity_now=portfolio.total_value,
            equity_session_start=marks.session_start,
            equity_week_start=marks.week_start,
            equity_peak=marks.peak,
        )

        if assessment.status is LossStatus.BREACHED:
            state = RiskState.load_default()
            added = LossLimitMonitor.apply(assessment, state, now=now)
            if added:
                state.save(DEFAULT_STATE_PATH)
            return (
                f"BREACH: {'; '.join(assessment.reasons)}"
                f" ({added} breaker(s) newly tripped)"
            )

        def pct(value) -> str:
            return f"{float(value) * 100:+.2f}%" if value is not None else "?"

        return (
            f"{assessment.status.value.lower()}: day {pct(assessment.daily_pct)}, "
            f"week {pct(assessment.weekly_pct)}, "
            f"drawdown {pct(assessment.drawdown_pct)}"
        )

    return ScheduledJob(
        "loss_limits", 300.0, run, market_hours_only=True, cadence=Every(300.0)
    )


def make_monitor_job() -> ScheduledJob:
    """Evaluate every open position against its exit plan.

    Runs on the fast clock because a breached stop is a loss growing in real
    time, and reports rather than acts: this process holds no ExecutionEngine
    and the monitor itself has no broker.

    Plans come from `ExitPlanStore`, which an operator writes. A position with
    no plan on record still comes back ESCALATE rather than being closed: the
    positions in this account were opened before JARVIS existed and it has no
    record of why, and a fault in plan loading must not be able to liquidate a
    book.
    """

    def run() -> str:
        oauth = RobinhoodOAuthClient()
        with RobinhoodMcpClient(oauth, allow_writes=False) as client:
            number = _agentic_account(client)
            if number is None:
                return "no agentic account"
            broker = RobinhoodBroker(client, number)
            portfolio = broker.get_portfolio()
            symbols = [p.symbol for p in portfolio.positions]
            quotes = broker.get_quotes(symbols) if symbols else {}

        now = utc_now()
        views = [
            PositionView(
                symbol=p.symbol,
                quantity=p.quantity,
                entry_price=p.average_buy_price or ZERO,
                entry_time=now,
                last_price=(
                    quotes[p.symbol].last_trade_price if p.symbol in quotes else None
                ),
                last_price_time=now if p.symbol in quotes else None,
            )
            for p in portfolio.positions
        ]
        store = ExitPlanStore(EXIT_PLANS)
        plans = store.all_current()
        decisions = PositionMonitor().evaluate_all(views, plans, now)
        exits = [d for d in decisions if d.should_exit]
        escalations = [d for d in decisions if d.urgency is Urgency.ESCALATE]

        # Walk any real exit through the gates and journal it. Escalations are
        # deliberately NOT converted: a position with no plan on record is
        # unprotected and needs a human, and closing it because the system has
        # no record of why it was opened would let a plan-loading fault
        # liquidate the book.
        journalled = 0
        if exits:
            engine = DecisionEngine(RiskManager(RiskPolicy.load()))
            journal = ShadowJournal(JOURNAL_DIR)
            by_symbol = {v.symbol: v for v in views}
            for decision in exits:
                proposal = proposal_from_decision(
                    decision,
                    by_symbol[decision.symbol],
                    strategy_id="position_monitor",
                    plan=plans.get(decision.symbol),
                    now=now,
                )
                if proposal is None or decision.symbol not in quotes:
                    continue
                outcome = engine.evaluate_exit(
                    proposal, portfolio, quotes[decision.symbol], now=now
                )
                journal.record_decision(outcome, note="monitor exit, shadow")
                journalled += 1

        note = f"{len(views)} positions"
        if escalations:
            note += f"; NO EXIT PLAN: {', '.join(d.symbol for d in escalations)}"
        if exits:
            note += "; EXIT: " + ", ".join(
                f"{d.symbol} ({d.reason.value if d.reason else '?'})" for d in exits
            )
            note += f"; {journalled} journalled"
        return note

    return ScheduledJob(
        "position_monitor", 300.0, run, market_hours_only=True, cadence=Every(300.0)
    )


def make_eod_job() -> ScheduledJob:
    """Pre-close check: is the book in a state we are willing to hold overnight?

    Runs in the last fifteen minutes rather than on an interval, because the
    question only has an answer near the close and the answer stops being
    actionable the moment the bell rings. Stops are regular-hours only at this
    broker, so anything unprotected at 16:00 stays unprotected through the gap
    -- and the gap is the part of swing risk that cannot be managed after the
    fact, only sized for.

    Reports. It does not act: this process holds no ExecutionEngine.
    """

    def run() -> str:
        oauth = RobinhoodOAuthClient()
        with RobinhoodMcpClient(oauth, allow_writes=False) as client:
            number = _agentic_account(client)
            if number is None:
                return "no agentic account"
            broker = RobinhoodBroker(client, number)
            portfolio = broker.get_portfolio()
            orders = broker.get_open_orders()

        protected = {o.symbol for o in orders if o.side.value.lower() == "sell"}
        unprotected = sorted(
            p.symbol for p in portfolio.positions if p.symbol not in protected
        )
        note = f"holding {len(portfolio.positions)} overnight"
        if unprotected:
            note += f"; NO STOP THROUGH THE GAP: {', '.join(unprotected)}"
        return note

    return ScheduledJob("eod_gap_check", 0.0, run, cadence=BeforeClose(minutes_before=15))


def make_overnight_job() -> ScheduledJob:
    """Bring the bar store up to date after the close, from Webull.

    Deliberately after the session rather than during it. Fetching a partial
    bar for today and storing it beside completed ones would put a
    half-formed day into every moving average, and nothing downstream could
    tell which rows were affected.

    **Two passes, and the second one is the one that was missing.**
    `backfill_bars.py` without a flag selects only tickers the store does NOT
    hold, so this job could add new names and could never make the existing ones
    current. Measured 2026-09-17: four consecutive successful runs of this job,
    and SPY, QQQ, AAPL, RKLB and VST all still ended on 2026-09-04. Thirteen days
    stale, no error reported, every moving average downstream quietly wrong.

    The refresh pass is bounded to the liquid universe. Bringing all 31,206 held
    symbols to today is 31,206 provider calls spent largely on delisted shells,
    and a name that cannot be ranked does not need a current price.
    """

    def run() -> str:
        # The refresh pass runs on WEBULL now. Tiingo is cancelled, and this is
        # the pass that has to keep working -- extending held symbols by the few
        # sessions they are short. Verified live: 2,573 rows across 2,059
        # symbols in ~2 minutes, the universe ending at 0 sessions behind.
        #
        # It APPENDS and refuses to backfill. Webull's daily bars are already
        # adjusted and carry no split factor, which is identical to the raw
        # close for recent sessions and wrong for older ones on any name that
        # has split. refresh_bars_webull.py enforces that boundary rather than
        # trusting it.
        result = subprocess.run(
            [sys.executable, str(REPO / "scripts/refresh_bars_webull.py")],
            capture_output=True,
            text=True,
            timeout=3600,
            cwd=str(REPO),
        )
        text = (result.stdout or "") + (result.stderr or "")
        if result.returncode not in (0, 1):
            raise RuntimeError(text[-200:])

        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        appended = next((ln for ln in lines if ln.startswith("appended")), "no output")
        fresh = next((ln for ln in lines if ln.startswith("freshness")), "")

        # A partial failure is reported, not raised: some symbols failing is
        # normal (delisted, mis-categorised) and must not mark the job failed
        # and stop the rest of the night's work.
        note = f"{appended[:70]}"
        if fresh:
            note += f" | {fresh[:60]}"
        return note

    return ScheduledJob("overnight_bars", 0.0, run, cadence=AfterClose(minutes_after=30))


def make_fundamentals_refresh_job() -> ScheduledJob:
    """Re-fetch filings for the names most likely to be ranked.

    `fetch_fundamentals.py` skips any CIK it already holds, which is right for
    backfilling and means the cache can never learn that a company filed again.
    Nothing scheduled re-fetched anything, so every cached document was frozen
    at whatever quarter it was first downloaded and would have drifted one
    filing further behind every three months without failing.

    That is the same shape as the bar store sitting thirteen days stale across
    four successful runs, and it would have been just as invisible: a scorecard
    built on last quarter's balance sheet produces a confident ranking and no
    error.

    **Bounded to the top 500 by dollar volume, and the tail does go stale.**
    A full refresh is 2,673 multi-megabyte documents, roughly ten gigabytes of
    SEC traffic, to learn that most of them have not filed. The names that can
    actually be ranked are the liquid ones, so those are the ones kept current.
    Widening the bound is a deliberate decision about bandwidth, not an
    oversight.

    Weekly rather than daily: filings arrive quarterly, so polling faster than
    the thing changes is waste.
    """

    def run() -> str:
        universe = _latest_universe_parquet()
        command = [
            sys.executable,
            str(REPO / "scripts/fetch_fundamentals.py"),
            "--refresh",
            "--symbols",
            "500",
            # The coverage report streams every cached document. Interactively
            # that is informative; here it is minutes of work nothing reads,
            # and it is what failed this job on its first run.
            "--no-report",
        ]
        if universe:
            command += ["--universe", str(universe)]
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=7200, cwd=str(REPO)
        )
        if result.returncode != 0:
            raise RuntimeError((result.stderr or result.stdout)[-200:])
        lines = [
            line
            for line in (result.stdout or "").splitlines()
            if line.startswith("fetched")
        ]
        return lines[-1][:90] if lines else "refreshed"

    return ScheduledJob(
        "fundamentals_refresh",
        0.0,
        run,
        market_hours_only=False,
        cadence=Every(7 * 24 * 3600.0),
    )


def make_snapshot_job() -> ScheduledJob:
    """Rebuild the APEX fundamental snapshot after the close.

    Once a day, after the session, for the same reason the bar refresh runs
    then: the snapshot prices every name at its last close, and rebuilding it
    mid-session would stamp a half-formed day onto a file the scan reads as
    settled.

    This is the job that keeps breadth current. The scan reads whatever the
    snapshot holds, so a snapshot that stops being rebuilt is a scan that
    silently stops seeing new filings while continuing to report a confident
    ranking over stale ones -- which is the same failure mode as the bar store
    freezing for thirteen days, and would be just as invisible.

    ~15 minutes on 2,673 cached CIKs. It writes through a staging file, so a
    run killed halfway cannot leave the scan reading a truncated snapshot.
    """

    def run() -> str:
        result = subprocess.run(
            [sys.executable, str(REPO / "scripts/build_apex_snapshot.py")],
            capture_output=True,
            text=True,
            timeout=5400,
            cwd=str(REPO),
        )
        if result.returncode != 0:
            raise RuntimeError((result.stderr or result.stdout)[-200:])
        lines = [x for x in (result.stdout or "").splitlines() if x.startswith("rows")]
        return lines[-1][:80] if lines else "rebuilt"

    return ScheduledJob("apex_snapshot", 0.0, run, cadence=AfterClose(minutes_after=75))


def _latest_universe_parquet() -> Path | None:
    """Newest liquid-universe snapshot, or None if none has been built."""
    folder = REPO / "data/reference/liquid_universe"
    candidates = sorted(folder.glob("*.parquet")) if folder.exists() else []
    return candidates[-1] if candidates else None


def make_shadow_job() -> ScheduledJob:
    """Run the decision pipeline in shadow and journal every outcome.

    After the close, because the cross-section it ranks is built from completed
    daily bars and ranking a half-formed day would put a partial bar into every
    moving average.

    This is the record the strategy lifecycle requires before anything can be
    promoted, and it is the one thing here that cannot be reconstructed later:
    by the time a strategy is ready, the market has moved and every judgement
    about what the system "would have done" is made by someone who already knows
    the answer.
    """

    def run() -> str:
        result = subprocess.run(
            [sys.executable, str(REPO / "scripts/run_shadow_decisions.py")],
            capture_output=True,
            text=True,
            timeout=900,
            cwd=str(REPO),
        )
        if result.returncode != 0:
            raise RuntimeError((result.stderr or result.stdout)[-200:])
        lines = [ln for ln in (result.stdout or "").splitlines() if "decisions" in ln]
        return lines[-1].strip() if lines else "shadow run complete"

    return ScheduledJob(
        "shadow_decisions", 0.0, run, cadence=AfterClose(minutes_after=45)
    )


#: Days of earnings calendar to fetch.
#:
#: 31, because that is the API's hard maximum. The job asked for 40 and every
#: call raised "days must be a non-zero value between -31 and 31" -- so on top
#: of the dict-return bug that aborted the tick, this job could never have
#: succeeded even once. It has reported nothing since registration.
#:
#: 31 still satisfies the constraint 40 was chosen for. The holding-period check
#: caps at `max_earnings_horizon_days` = 20, so a report cannot fall inside a
#: permitted hold while sitting outside a 31-day window. The margin is 11 days
#: rather than 20, which is why this is a named constant carrying the
#: dependency rather than a literal someone can raise back to 40.
EARNINGS_WINDOW_DAYS = 31


def make_earnings_job() -> ScheduledJob:
    """Keep the earnings calendar current for the entry gate.

    The blackout reads a calendar; a calendar nobody refreshes goes stale and
    the check silently stops refusing anything. That is precisely the failure
    this session spent its time removing, so the feed does not ship without the
    job that maintains it.

    Runs once a day after the close. A report date moves on the order of weeks,
    so polling it during the session would spend calls to learn nothing, and the
    window fetched is EARNINGS_WINDOW_DAYS -- wider than the 20-day cap on the
    holding-period check, so a report can never fall inside a permitted hold
    while sitting outside the fetched window.
    """

    def run() -> str:
        # A STRING, like every other job. This returned a dict, and the result
        # printer sliced it -- detail[:110] raises KeyError on a dict, inside
        # the callback that also saves state. The run was never recorded and the
        # tick aborted, so apex_snapshot (registered after this) never ran
        # either. Both showed 0 runs and 0 failures for a fortnight.
        #
        # Swallowing the broker error into a return value also hid it: a failed
        # fetch reported as an ordinary result rather than a failure, so
        # consecutive_failures never rose and nothing was ever marked degraded.
        # It raises now, which is what the framework expects.
        with RobinhoodMcpClient(RobinhoodOAuthClient(), allow_writes=False) as c:
            payload = c.get_earnings_calendar(days=EARNINGS_WINDOW_DAYS)

        calendar = parse_earnings_calendar(payload)
        path = REPO / "data/reference/earnings_calendar.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        return f"{len(calendar)} symbols, {calendar.skipped} skipped -> {path.name}"

    return ScheduledJob(
        "earnings_calendar",
        86400.0,
        run,
        market_hours_only=False,
        cadence=AfterClose(minutes_after=60),
    )


def _held_convictions(
    scored: dict[str, float | None],
) -> tuple[dict[str, float | None], str]:
    """The operator's live positions, mapped to this run's conviction.

    Returns (held, note). `held` maps each held symbol to its conviction, or to
    None where the name could not be scored -- an ETF has no filings, so VOO
    will always be None, and `thesis_break` treats None as "not a break" rather
    than as deterioration.

    **A broker failure returns an empty map AND a note, never a quiet {}.**
    Those look identical to `diff_against`, which would report no thesis breaks
    either way, and "the broker was unreachable" must not be indistinguishable
    from "nothing is breaking down". The note is carried into the job's result
    line so a persistent outage is visible in the scheduler log rather than
    presenting as a run of healthy, quiet scans.

    Read-only by construction: `allow_writes=False` makes a write tool raise
    before it reaches the network.
    """
    positions, _total, note = read_positions()
    if note:
        return {}, f"{note}; exit checks skipped"
    if not positions:
        return {}, "no open positions"
    return {symbol: scored.get(symbol) for symbol, _qty in positions}, ""


def make_apex_scan_job() -> ScheduledJob:
    """Rank the universe on the conviction scorecard and alert on transitions.

    Every thirty minutes, and NOT market-hours-only: the scorecard runs off
    filings and daily bars, so a scan at 9pm sees exactly what a scan at 2pm saw
    and the operator is more likely to read it. Nothing here is time-sensitive
    in the way a quote is.

    **This job invokes no language model.** That is what makes forty-eight runs
    a day affordable, and it is also what lets the result influence a position
    at all -- safety invariant 4 prohibits an LLM output from becoming an
    executable order, and `jarvis.apex.conviction` is deterministic Python for
    exactly that reason.

    It ranks and it notifies. It does not size, order, or write an exit plan.
    The operator narrowed autonomy to research, and this is the whole of it.
    """

    def run() -> str:
        previous = ScanState.load(APEX_STATE)
        channels = configured_channels()

        # The universe build is deliberately NOT done here. It is a separate,
        # slower job with its own cadence, and a scan that silently rebuilt its
        # own universe would make every run's results depend on how long the
        # last one took.
        # Decline to re-derive a ranking that cannot have moved.
        #
        # A full scan is 27 seconds, 27 of which is reading 2,263 parquet files.
        # Across a weekend that is 44 minutes of disk work producing an
        # identical answer every time, because daily bars only advance after a
        # trading close. The fingerprint costs 52ms.
        #
        # Holdings are checked too and NOT skipped on: a new position is new
        # information even when the market data is not, since buying a name at
        # conviction 0.1 is an immediate thesis break.
        current_inputs = input_fingerprint()
        held_now, broker_note = _held_convictions({})
        held_symbols = sorted(held_now)

        if (
            previous.inputs
            and previous.inputs == current_inputs
            and previous.fingerprint == scoring_fingerprint()
            and (broker_note or previous.held == held_symbols)
        ):
            # The skip is correct and its old wording was dangerous: it read
            # exactly the same on a Sunday as it did six weeks after a feed
            # stopped answering. Freshness is appended so the two cannot be
            # confused -- this is the ONE path where nothing else would notice,
            # because a skipped scan sends no digest at all.
            stale = ""
            try:
                from jarvis.apex.freshness import measure

                report = measure([c.symbol for c in previous.conviction][:25] or ["SPY"])
                if report.verdict != "FRESH":
                    stale = (
                        f" | PRICES {report.verdict}: median "
                        f"{report.median_sessions} sessions behind"
                    )
            except Exception as exc:
                stale = f" | freshness unknown: {str(exc)[:60]}"
            return (
                f"inputs unchanged ({current_inputs}); ranking cannot have "
                f"moved, skipped | {len(held_symbols)} held{stale}"
            )

        rows, universe_size = scan_inputs()
        scores = [score_row(symbol, row) for symbol, row in rows]
        ranked, _unscored = rank(scores)

        # Option surfaces for the top of the ranking, then re-score on all six
        # dimensions. Too expensive for 2,258 names -- several broker calls
        # each -- and pointless below the floor, where nothing is ever read.
        # Failure is total: a shortlist half-scored on six dimensions and half
        # on five would be ordered by which names the fetch happened to reach.
        option_notes: list[str] = []
        try:
            from jarvis.apex.optionsfeed import ENRICH_TOP_N, enrich

            wide, _ = rank(scores, max_surfaced=ENRICH_TOP_N)
            by_symbol = dict(rows)
            spots = {
                c.symbol: float(by_symbol[c.symbol]["price"])
                for c in wide
                if by_symbol.get(c.symbol, {}).get("price")
            }
            with RobinhoodMcpClient(RobinhoodOAuthClient(), allow_writes=False) as oc:
                columns, option_notes, _ = enrich(
                    [c.symbol for c in wide], spots, oc
                )
            if columns:
                rows = [
                    (sym, {**row, **columns[sym]} if sym in columns else row)
                    for sym, row in rows
                ]
                scores = [score_row(sym, row) for sym, row in rows]
                ranked, _unscored = rank(scores)
        except Exception as exc:
            option_notes = [f"option surfaces unavailable: {str(exc)[:120]}"]

        # Exits, not just entries. The operator asked to be told when to leave a
        # position as well as when to take one, and `thesis_break` can only run
        # against names actually held.
        scored_by_symbol = {s.symbol: (s.composite if s.scored else None) for s in scores}
        held = {sym: scored_by_symbol.get(sym) for sym in held_symbols}
        # EVERY scored name, not just the surfaced ones. Passing only `ranked`
        # -- which is what persisting the result used to amount to -- makes
        # "was this below the floor last time" unanswerable, because everything
        # stored is above it by construction.
        result = diff_against(
            previous,
            ranked,
            held=held,
            scored={s.symbol: s.composite for s in scores if s.scored},
        )
        result.universe_size = universe_size
        result.scored_count = sum(1 for s in scores if s.scored)
        result.inputs = current_inputs
        result.held = held_symbols

        # The share count behind every surfaced name, checked against the
        # security that actually trades. This is the push the operator reads on
        # a phone, so a name whose market cap is wrong by 3.9x has to carry that
        # on its face -- there is no scorecard to inspect from a lecture.
        # Shortlist only: ~25 calls against a 60/minute tier, seconds.
        try:
            from jarvis.apex.sharecount import audit as share_audit
            from jarvis.apex.sharecount import notes_for as share_notes

            result.notes.extend(share_notes(share_audit([c.symbol for c in result.ranked])))
        except Exception as exc:
            result.notes.append(f"share count could not be verified: {exc}")

        # Price age, on the digest that reaches a phone. A ranking built on
        # frozen prices has to say so where it is actually read.
        try:
            from jarvis.apex.freshness import measure as fresh_measure
            from jarvis.apex.freshness import notes_for as fresh_notes

            result.notes.extend(
                fresh_notes(fresh_measure([c.symbol for c in result.ranked]))
            )
        except Exception as exc:
            result.notes.append(f"price freshness could not be determined: {exc}")

        result.notes.extend(option_notes)

        # State is saved AFTER the send, never before, and this is the order the
        # docstring on save_state asks for. Saving first consumes the transition:
        # if the process dies or every channel fails between scanning and
        # alerting, the baseline has already advanced, the crossing is never
        # re-detected, and the one run that mattered is the one that went
        # missing. Saving after means a failure costs a duplicate alert next run
        # rather than a silent miss, which is the right way round.
        suffix = f" | {broker_note}" if broker_note else f" | {len(held)} held"

        if not result.worth_sending:
            result.save_state(APEX_STATE)
            return (
                f"scanned {result.scored_count}/{result.universe_size}, "
                f"nothing new (silent){suffix}"
            )

        summary = (
            f"{len(result.new_candidates)} new, {len(result.broken)} broken; "
            f"top {result.ranked[0].symbol} at {result.ranked[0].conviction:.2f}"
            if result.ranked
            else f"{len(result.broken)} broken"
        )
        sent = send_all("APEX scan", result.digest(), summary=summary)

        # Advance the baseline unless there was something to say and no channel
        # managed to say it.
        #
        # Getting this wrong in either direction is bad and both are silent.
        # Never saving here means the same transition is re-sent every thirty
        # minutes forever, because the baseline never learns the crossing
        # happened -- which is what this code did until it was measured rather
        # than assumed. Always saving means a delivery failure consumes the
        # crossing and the one alert that mattered is the one that never
        # arrived. Saving on delivery costs a duplicate on a flaky channel,
        # which is the survivable direction.
        #
        # With no channels configured at all the scan is deliberately silent, so
        # that is not a delivery failure and the baseline still advances --
        # otherwise an unconfigured install would hoard every transition it ever
        # saw and deliver the lot on the day a topic is finally set.
        delivered = any(r.sent for r in sent)
        if delivered or not channels:
            result.save_state(APEX_STATE)
            baseline_note = ""
        else:
            baseline_note = " | BASELINE HELD: nothing delivered, will retry"

        return (
            f"{summary} | "
            + "; ".join(r.render() for r in sent)
            + ("" if channels else " | no channels configured")
            + baseline_note
            + suffix
        )

    return ScheduledJob(
        "apex_scan", 1800.0, run, market_hours_only=False, cadence=Every(1800.0)
    )


def make_catalyst_job() -> ScheduledJob:
    """Filings and news for the watchlist every ten minutes; alert on new material events.

    Watchlist: real holdings, the latest pipeline book, and data/live/watchlist.json.
    Every event is appended to data/live/catalysts.jsonl with the time JARVIS
    first saw it, which is what `jarvis context --learn` later measures. Alerts
    go only for NEW high-materiality events (an 8-K item such as 2.02, 5.02,
    1.01 or a red flag like 4.02; or a tagged news headline, marked CONFIRMED
    or UNVERIFIED). The macro regime is read at most every six hours (FRED's
    cache) and alerts when its label changes.

    No language model, no broker, no order path: it reads SEC EDGAR and the free
    news stack and writes a log. Runs around the clock, because filings and
    news arrive after the close.
    """
    from jarvis.datalayer import DataLayer
    from jarvis.research import context as ctx

    log_path = REPO / "data/live/catalysts.jsonl"
    macro_state = REPO / "data/live/macro_state.json"

    def run() -> str:
        layer = DataLayer(REPO / "data", get_settings())
        symbols = ctx.watchlist(REPO / "data")
        if not symbols:
            return "no watchlist (run jarvis xray or jarvis pipeline)"
        _, new = ctx.collect(layer, get_settings(), symbols, days=2, log=ctx.EventLog(log_path))
        parts = [f"{len(symbols)} symbols, {len(new)} new events"]
        high = [e for e in new if e.materiality == "high"]
        if high and configured_channels():
            sent = send_all("JARVIS catalyst", ctx.alert_text(high),
                            summary=f"{len(high)} new material event(s)")
            parts.append("; ".join(r.render() for r in sent))
        try:
            label_before = json.loads(macro_state.read_text(encoding="utf-8")).get("label")
        except (OSError, ValueError):
            label_before = None
        flags, label = ctx.regime_flags(ctx.macro_panel(layer.stack))
        macro_state.write_text(json.dumps({"label": label, "flags": flags,
                                           "at": utc_now().isoformat(timespec="seconds")}), encoding="utf-8")
        parts.append(f"macro {label}")
        if label_before and label != label_before and configured_channels():
            send_all("JARVIS macro regime", f"{label_before} -> {label}\n" + "\n".join(flags),
                     summary=f"macro regime now {label}")
        return " | ".join(parts)

    return ScheduledJob("catalyst_watch", 600.0, run, market_hours_only=False, cadence=Every(600.0))


def make_signal_lab_job() -> ScheduledJob:
    """Test pre-registered hypotheses from hypotheses/ after the close. Never trades.

    Runs `run_signal_lab.py nightly` as a subprocess, after `overnight_bars`
    (30m) has brought the store current. The lab registers new specs -- at most
    MAX_NEW_HYPOTHESES_PER_WEEK in any rolling week, because each one is a trial
    that raises the corrected bar for every result after it -- runs registered
    specs that have no result yet, and appends one research_ledger.jsonl entry
    per run. A spec runs once; a re-run is a re-roll and is refused.

    The script imports nothing from the execution, broker or APEX layers
    (tests/safety/test_signal_lab_cannot_trade.py checks the import closure), and
    it never writes strategy_registry.yaml: a passing spec earns a ledger entry
    saying so, and adoption stays a human edit.
    """

    def run() -> str:
        result = subprocess.run(
            [sys.executable, str(REPO / "scripts/run_signal_lab.py"), "nightly"],
            capture_output=True,
            text=True,
            timeout=5400,
            cwd=str(REPO),
        )
        if result.returncode != 0:
            raise RuntimeError((result.stderr or result.stdout)[-200:])
        lines = [x.strip() for x in (result.stdout or "").splitlines()[1:] if x.strip()]
        tested = [x for x in lines if x.startswith("TESTED")]
        return (tested[-1] if tested else (lines[-1] if lines else "no specs"))[:110]

    return ScheduledJob("signal_lab", 0.0, run, cadence=AfterClose(minutes_after=150))


def build() -> Scheduler:
    return Scheduler(
        [
            make_autonomy_job(),
            make_breaker_job(),
            make_reconcile_job(),
            make_loss_limit_job(),
            make_monitor_job(),
            make_event_job(),
            make_earnings_job(),
            make_eod_job(),
            make_overnight_job(),
            make_shadow_job(),
            make_fundamentals_refresh_job(),
            make_snapshot_job(),
            make_apex_scan_job(),
            make_catalyst_job(),
            make_signal_lab_job(),
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="one pass, then exit")
    parser.add_argument("--cycles", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=60.0)
    args = parser.parse_args()

    scheduler = build()
    # Restore timing so `--once` behaves like a scheduler rather than a loop
    # with amnesia. Without it every invocation sees every job as never-run:
    # the after-close bar refresh would fire every five minutes all night and
    # the event collector would spend several times its API budget.
    scheduler.load_state(STATE)
    print(f"scheduler starting {utc_now():%Y-%m-%d %H:%M:%S} UTC")
    print(f"jobs: {', '.join(j.name for j in scheduler.jobs)}")
    print("this process cannot place orders: no ExecutionEngine, writes blocked\n")

    def checkpoint(result: Any) -> None:
        """Persist after every job, not once at the end of the process.

        A long job that outlives its invocation used to discard the whole pass:
        see Scheduler.tick. Saving here costs one small JSON write per job and
        means a kill loses at most the job it interrupted.
        """
        mark = {"OK": "ok  ", "FAILED": "FAIL", "SKIPPED_MARKET_CLOSED": "skip"}
        print(
            f"  [{mark.get(str(result.status), '?')}] {result.name:<18} "
            f"{result.duration_seconds:5.2f}s  {result.detail[:110]}",
            flush=True,
        )
        scheduler.save_state(STATE)

    passes = 1 if args.once else max(args.cycles, 1)
    for i in range(passes):
        for _result in scheduler.tick(on_result=checkpoint):
            pass
        if i + 1 < passes:
            time.sleep(args.sleep)

    scheduler.save_state(STATE)
    print()
    print(scheduler.health().render())
    print()
    print(f"state: {STATE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
