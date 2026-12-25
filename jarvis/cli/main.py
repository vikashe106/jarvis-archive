"""JARVIS command line.

Kept deliberately small. The CLI is an operator tool: it reports state and
operates the kill switch. It cannot place an order, promote a strategy without
an explicit human flag, or raise a risk limit.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import sys
import textwrap
from itertools import pairwise

from jarvis import __version__
from jarvis.config import get_settings
from jarvis.core.enums import TradingMode
from jarvis.providers.registry import run_health_checks
from jarvis.risk.breakers import DEFAULT_STATE_PATH, RiskState, state_write_lock
from jarvis.risk.policy import RiskPolicy

# One canonical location, defined next to the state it describes. The CLI
# used to spell this out alone, which is how every other consumer ended up
# reading a different (empty) state.
STATE_PATH = DEFAULT_STATE_PATH


def _banner(text: str) -> str:
    return f"\n{text}\n{'=' * len(text)}"


def cmd_health(_: argparse.Namespace) -> int:
    settings = get_settings()
    report = asyncio.run(run_health_checks(settings))
    print(report.render())
    return 0


def cmd_status(_: argparse.Namespace) -> int:
    settings = get_settings()
    policy = RiskPolicy.load()
    state = RiskState.load(STATE_PATH)

    print(_banner("JARVIS status"))
    print(f"version            {__version__}")
    summary = settings.safe_summary()
    width = max(len(k) for k in summary) + 2
    for key, value in summary.items():
        print(f"{key:<{width}}{value}")

    from jarvis.readiness import loss_reading, readiness_warnings
    from jarvis.risk.loss_limits import LossStatus

    print(_banner("Risk"))
    print(f"state file         {STATE_PATH}")
    now = dt.datetime.now(dt.UTC)
    status, observation = loss_reading(STATE_PATH.parent.parent, now)
    if status is LossStatus.WITHIN_LIMITS:
        print(f"  {observation}")
    for warning in readiness_warnings(STATE_PATH.parent.parent, now):
        print(f"  WARNING: {warning}")
    print(f"policy version     {policy.version} (checksum {policy.checksum()})")
    print(f"manual halt        {state.manual_halt}")
    active = state.active_trips()
    print(f"active breakers    {len(active)}")
    for reason in state.blocking_reasons():
        print(f"  - {reason}")
    for event in state.cleared_trips[-3:]:
        print(f"historical         {event.trip.reason.value} triggered {event.trip.tripped_at.isoformat()}, "
              f"reset {event.cleared_at.isoformat()}")

    mode = settings.trading_mode
    print(_banner("Autonomy configuration only (not authorization to trade)"))
    print(f"trading mode       {mode}")
    if mode is not TradingMode.LIVE:
        print("live trading is NOT active because:")
        for blocker in settings.autonomy_blockers():
            print(f"  - {blocker}")
        if not settings.autonomy_blockers():
            print("  - (no configuration blockers; see risk state above)")
    return 0


def cmd_stop_trading(args: argparse.Namespace) -> int:
    with state_write_lock(STATE_PATH):
        state = RiskState.load(STATE_PATH)
        state.halt(args.reason or "operator stop via CLI", by="operator")
        state.save(STATE_PATH)
    print("TRADING HALTED. No new entry decision will be approved.")
    print("Exits remain permitted. Check monitor health separately.")

    # Said explicitly because the earlier wording implied more than the halt
    # does. The flag stops JARVIS from *deciding* to enter; it does not reach
    # an order already resting at the broker, and a limit buy placed before the
    # halt can still fill after it. `jarvis.risk.kill_switch` decides which
    # resting orders should go, but nothing on this path submits cancellations.
    policy = RiskPolicy.load().kill_switch
    if policy.cancel_open_entry_orders:
        print()
        print("CHECK RESTING ORDERS. The halt blocks new decisions, not orders")
        print("already working at the broker. Review open buy orders in the app;")
        print("policy says to cancel JARVIS's own, and to leave protective stops")
        print("and anything JARVIS did not place exactly where they are.")
    if policy.liquidate_positions:
        print()
        print("NOTE: liquidate_positions is set, but no tested liquidation path")
        print("exists and none will be improvised. Positions are untouched.")

    print(f"\nstate: {STATE_PATH}")
    return 0


def cmd_resume_trading(_: argparse.Namespace) -> int:
    with state_write_lock(STATE_PATH):
        state = RiskState.load(STATE_PATH)
        state.resume(actor="operator")
        state.save(STATE_PATH)
    remaining = state.blocking_reasons()
    print("Manual halt lifted.")
    if remaining:
        print("New risk is still blocked by:")
        for reason in remaining:
            print(f"  - {reason}")
    return 0


def cmd_policy(_: argparse.Namespace) -> int:
    policy = RiskPolicy.load()
    print(policy.model_dump_json(indent=2))
    return 0


def cmd_universe(args: argparse.Namespace) -> int:
    from jarvis.storage.universe import UniverseError, UniverseRepository

    settings = get_settings()
    repo = UniverseRepository(settings.data_dir / "normalized")

    if args.universe_command == "refresh":
        print("downloading supported-ticker list...")
        stats = repo.refresh()
        print(f"total rows        {stats.total:,}")
        print(f"tradeable (US)    {stats.tradeable:,}")
        print(f"  still listed    {stats.live:,}")
        print(f"  delisted        {stats.dead:,}  ({stats.dead_fraction:.1%})")
        print(
            "\nThe delisted share is the size of the survivorship problem: a "
            "universe built from live names alone discards that fraction of "
            "everything that ever traded."
        )
        return 0

    try:
        if args.universe_command == "stats":
            stats = repo.stats()
            print(
                f"tradeable {stats.tradeable:,}  live {stats.live:,}  "
                f"delisted {stats.dead:,} ({stats.dead_fraction:.1%})"
            )
        elif args.universe_command == "on":
            date = dt.date.fromisoformat(args.date)
            names = repo.listed_on(date)
            print(f"{len(names):,} securities listed on {date}")
            print(", ".join(names[: args.limit]))
            warning = repo.research_floor_warning(date)
            if warning:
                print(f"\nWARNING: {warning}")
    except UniverseError as exc:
        print(f"error: {exc}")
        return 1
    return 0


def cmd_liquid(args: argparse.Namespace) -> int:
    """The tradeable universe: what could actually have been bought and sold."""
    from jarvis.storage.liquid_universe import LiquidUniverseRepository

    settings = get_settings()
    store = LiquidUniverseRepository(settings.data_dir / "reference/liquid_universe")
    dates = store.dates()
    if not dates:
        print("no liquid-universe snapshots yet")
        print("build them with scripts/build_liquid_universe.py --quarterly")
        return 1

    if args.liquid_command == "dates":
        for date in dates:
            print(f"  {date}   {len(store.as_of(date)):,} names")
        return 0

    if args.liquid_command == "on":
        date = dt.date.fromisoformat(args.date)
        names = store.as_of(date)
        print(f"{len(names):,} names in the liquid universe in force on {date}")
        print(", ".join(names[: args.limit]))
        return 0

    if args.liquid_command == "turnover":
        print(f"  {'period':<26}{'size':>7}{'in':>7}{'out':>7}{'churn':>9}")
        for first, second in pairwise(dates):
            t = store.turnover(first, second)
            print(
                f"  {first} -> {second}  {t['size_to']:>5,}"
                f"{t['entered']:>7,}{t['exited']:>7,}{t['turnover']:>8.1%}"
            )
        print()
        print("  Churn is a cost. A name entering is one the strategy may now")
        print("  buy with no history of having ranked it; a name leaving may be")
        print("  a position needing closure for a reason unrelated to its signal.")
        return 0
    return 0


def cmd_exits(args: argparse.Namespace) -> int:
    """Exit plans on record, and which held names have none."""
    from decimal import Decimal

    from jarvis.core.signals import ExitPlan
    from jarvis.execution.exit_plans import ExitPlanStore, PlanAuthorityError

    settings = get_settings()
    store = ExitPlanStore(settings.data_dir / "live/exit_plans.jsonl")

    if args.exits_command == "set":
        try:
            plan = ExitPlan(
                stop_price=Decimal(args.stop) if args.stop else None,
                target_price=Decimal(args.target) if args.target else None,
                is_long=True,
                invalidation_note=args.note,
            )
            record = store.set_plan(args.symbol, plan, actor="operator", note=args.note)
        except (PlanAuthorityError, ValueError) as exc:
            print(f"refused: {exc}")
            return 1
        print(f"recorded for {record.symbol}: stop {record.plan.stop_price}")
        print("Stops may only ratchet from here. Tightening is allowed;")
        print("loosening and removal are refused.")
        return 0

    if args.exits_command == "history":
        rows = store.history(args.symbol)
        if not rows:
            print(f"no plan ever recorded for {args.symbol.upper()}")
            return 0
        for record in rows:
            print(
                f"  {record.at:%Y-%m-%d %H:%M}  stop {record.plan.stop_price}"
                f"  by {record.actor}  {record.note}"
            )
        return 0

    print(store.render())
    return 0


def cmd_journal(_: argparse.Namespace) -> int:
    """What the system decided, and where each decision stopped."""
    from jarvis.execution.journal import ShadowJournal

    settings = get_settings()
    journal = ShadowJournal(settings.data_dir / "shadow")
    stats = journal.stats()
    print(stats.render())
    if stats.decisions == 0:
        print()
        print("  No decisions recorded yet. Run scripts/run_shadow_decisions.py,")
        print("  or let the scheduler do it 45 minutes after the close.")
    return 0


def cmd_research(_: argparse.Namespace) -> int:
    """The research record: everything tested, including what failed."""
    from jarvis.research.ledger import ResearchLedger

    ledger = ResearchLedger()
    entries = ledger.read_all()
    summary = ledger.summary()
    print("RESEARCH LEDGER")
    print("=" * 62)
    print(f"  entries {len(entries):,}")
    for verdict, count in sorted(summary.items(), key=lambda kv: -kv[1]):
        print(f"    {verdict:<26}{count:>5}")
    adopted = [e for e in entries if e.get("adopt")]
    print()
    print(f"  adopted {len(adopted)}")
    if not adopted:
        print("  Nothing has been adopted. Every family tested so far has been")
        print("  rejected, which is a finding rather than a gap -- an edge that")
        print("  is not there cannot be found by looking harder.")
    print()
    print("  most recent:")
    for entry in entries[-5:]:
        verdict = str(entry.get("verdict", "?"))
        print(f"    [{verdict:<24}] {str(entry.get('hypothesis', ''))[:70]}")
    return 0


def cmd_apex(args: argparse.Namespace) -> int:
    """Run the conviction scan on demand and print it.

    Reads the same inputs the scheduled `apex_scan` job reads and prints the
    same digest, but does NOT write the scan state. Inspecting the ranking must
    not consume a transition: if this saved state, running it by hand would mark
    every current name as seen and the next scheduled run would go quiet about
    exactly the names the operator had just been looking at.
    """
    from jarvis.apex.datafeed import describe_source, scan_inputs
    from jarvis.apex.scan import APEX_STATE_PATH, ScanState, diff_against, rank, score_row

    print(_banner("APEX conviction scan"))
    # Which fundamentals file was read, stated rather than inferred: the
    # snapshot and the research panel can differ in breadth by a factor of ten,
    # and a ranking that did not say which it came from is unreadable evidence.
    print(f"  source: {describe_source()}")
    rows, universe = scan_inputs(limit=args.limit or None)
    scores = [score_row(symbol, row) for symbol, row in rows]
    ranked, _unscored = rank(scores, floor=args.floor)

    # Second pass: the option surface is far too expensive to fetch for 2,258
    # names (several broker calls each), so it is fetched for the top of the
    # ranking and those names are re-scored on all six dimensions. Enriching a
    # wider band than is surfaced keeps a name from being pushed out by
    # evidence its neighbour was never offered.
    option_notes: list[str] = []
    if not args.no_options:
        scores, ranked, option_notes = _enrich_with_options(
            scores, rows, ranked, floor=args.floor
        )

    previous = ScanState.load(APEX_STATE_PATH)
    result = diff_against(
        previous,
        ranked,
        floor=args.floor,
        scored={s.symbol: s.composite for s in scores if s.scored},
    )
    result.universe_size = universe
    result.scored_count = sum(1 for s in scores if s.scored)

    # Verify the share count behind the surfaced names, unless told not to.
    # Only the shortlist: see jarvis/apex/sharecount.py on why the full
    # universe is not worth 38 minutes of a 60-call/minute tier.
    if not args.no_share_check:
        result.notes.extend(_share_count_notes([c.symbol for c in result.ranked]))

    # How old are the prices this ranking was computed on? Silent when current.
    result.notes.extend(_freshness_notes([c.symbol for c in result.ranked]))
    result.notes.extend(option_notes)

    print(result.digest(top=args.top))

    if args.explain:
        print()
        print(_banner(f"why {args.explain.upper()} scores what it does"))
        for scored_one in scores:
            if scored_one.symbol.upper() == args.explain.upper():
                print(scored_one.render())
                break
        else:
            print(f"  {args.explain.upper()} is not in the scored universe")

    if args.holdings:
        _print_holdings_review(scores, rows)

    if args.size:
        volatility = {sym: row.get("volatility") for sym, row in rows}
        prices = {sym: row.get("price") for sym, row in rows}
        _print_sized_book(ranked, volatility, prices, capital=args.size, top=args.top)
    return 0


def _share_count_notes(symbols: list[str]) -> list[str]:
    """Flag surfaced names whose market cap rests on the wrong share count.

    Wrapped rather than called inline so that an audit failure degrades to a
    note instead of taking down a scan. The audit already returns UNCHECKED on
    a dead provider; this catches the rarer case of it failing to return.
    """
    if not symbols:
        return []
    try:
        from jarvis.apex.sharecount import audit, notes_for

        return notes_for(audit(symbols))
    except Exception as exc:  # pragma: no cover - defensive
        return [f"share count could not be verified for the shortlist: {exc}"]


def _enrich_with_options(scores, rows, ranked, *, floor):
    """Re-score the top of the ranking with its option surface.

    Returns (scores, ranked, notes). Failure is total rather than partial: if
    the broker is unreachable the ORIGINAL ranking is returned untouched, since
    a shortlist half-scored on six dimensions and half on five would be
    ordered by which names the fetch happened to reach.
    """
    from jarvis.apex.scan import rank, score_row

    if not ranked:
        return scores, ranked, []
    try:
        from jarvis.apex.optionsfeed import ENRICH_TOP_N, enrich
        from jarvis.providers.broker.mcp_client import RobinhoodMcpClient
        from jarvis.providers.broker.oauth import RobinhoodOAuthClient

        # Rank WITHOUT the surfacing cap to find the enrichment band. `rank`
        # truncates to MAX_SURFACED (25), so slicing its output to 40 silently
        # yields 25 and the cushion this function claims to keep would not
        # exist -- the first version of this did exactly that.
        wide, _ = rank(scores, floor=floor, max_surfaced=ENRICH_TOP_N)
        wanted = [c.symbol for c in wide]
        by_symbol = dict(rows)
        spots = {
            s: float(by_symbol[s]["price"])
            for s in wanted
            if by_symbol.get(s, {}).get("price")
        }
        with RobinhoodMcpClient(RobinhoodOAuthClient(), allow_writes=False) as client:
            columns, notes, _ = enrich(wanted, spots, client)

        if not columns:
            return scores, ranked, notes

        enriched_rows = [
            (symbol, {**row, **columns[symbol]} if symbol in columns else row)
            for symbol, row in rows
        ]
        rescored = [score_row(symbol, row) for symbol, row in enriched_rows]
        reranked, _ = rank(rescored, floor=floor)
        return rescored, reranked, notes
    except Exception as exc:  # pragma: no cover - defensive
        return scores, ranked, [f"option surfaces unavailable: {str(exc)[:120]}"]


def _freshness_notes(symbols: list[str]) -> list[str]:
    """Say how stale the prices are, so silence cannot mean two things.

    Wrapped like the share-count check: a freshness probe failing must not take
    down the thing it was added to make trustworthy.
    """
    if not symbols:
        return []
    try:
        from jarvis.apex.freshness import measure, notes_for

        return notes_for(measure(symbols))
    except Exception as exc:  # pragma: no cover - defensive
        return [f"price freshness could not be determined: {exc}"]


def _print_holdings_review(scores, rows) -> None:
    """What to do with what is already owned.

    The scan answers "what should I buy". This answers the other half the
    operator asked for and the one a scan cannot: a position you already hold is
    not a candidate, it is a decision to keep or close, and the question is
    whether you would open it again today.

    Read-only throughout. It reads positions, it does not reconcile them, and it
    writes no exit plan -- `ExitPlanStore` is the place intentions are recorded
    and doing it from a status command would make an inspection into a
    commitment.
    """
    from jarvis.apex.holdings import read_positions, review_positions
    from jarvis.apex.sleeves import Holding, review

    print()
    print(_banner("holdings"))

    positions, total, note = read_positions()
    if note:
        print(f"  {note}; cannot read positions")
        return
    if not positions:
        print("  no open positions")
        return

    by_symbol = {s.symbol: s for s in scores}
    convictions = {
        sym: (x.composite if x.scored else None) for sym, x in by_symbol.items()
    }
    reviews = review_positions(positions, convictions, dict(rows))
    for item in reviews:
        print(item.render())

    invested = sum(r.value for r in reviews if r.value is not None)
    cash = max(total - invested, 0.0)

    print()
    allocation = review(
        [Holding(r.symbol, r.value) for r in reviews if r.value is not None],
        cash_usd=cash,
    )
    print(allocation.render())


def _print_sized_book(ranked, volatility, prices, *, capital: float, top: int) -> None:
    """Turn the ranking into dollars, stops and targets.

    This is the only place the whole chain runs in the order a decision runs:
    conviction -> size -> stop -> sleeve -> hard policy. Every piece existed and
    nothing composed them, so the scan could say WHAT and never how much.

    It deliberately reports rather than acts. Nothing here writes an exit plan,
    reserves capital, or touches the broker, and `reconcile_with_hard_policy`
    prints what `config/risk_policy.yaml` would refuse instead of quietly
    trimming the book to fit -- clipping would hide the operator's own
    aggression setting from them, and raising a limit would violate invariant 7.
    """
    from decimal import Decimal

    from jarvis.apex.exits import gap_exposure, plan_exit, risk_scaled_size
    from jarvis.apex.sizing import reconcile_with_hard_policy, size_book

    shortlist = ranked[:top]
    if not shortlist:
        print()
        print(_banner("sizing"))
        print("  nothing cleared the floor, so there is nothing to size")
        return

    # Volatility comes from the scan rows, not from the crowding dimension.
    #
    # The crowding SCORE is a normalised 0-1 reading that folds volatility and
    # beta together, and it runs roughly INVERSE to volatility: a 94%-vol name
    # scores 0.00 and a 25%-vol name scores high. So confusing the two does not
    # oversize the volatile names, which is the intuitive guess -- it mangles
    # the quiet ones, sizing a 25%-vol stock as though it were an 85%-vol one,
    # while the volatile names hit the zero-volatility guard and vanish. Both
    # failures are silent. The raw figure is right there in the row the
    # scorecard was built from.
    rows = [
        (c.symbol, c.conviction, float(volatility[c.symbol]), 1.0)
        for c in shortlist
        if volatility.get(c.symbol) is not None
    ]
    if not rows:
        print()
        print(_banner("sizing"))
        print("  no volatility available for the shortlist, so nothing is sizeable")
        return

    book = size_book(rows, capital_usd=capital, check_hard_policy=False)

    print()
    print(_banner(f"Research targets on ${capital:,.2f} (before stop and whole-share checks)"))
    print(book.render())

    print()
    hard = RiskPolicy.load()
    limits = hard.per_trade
    nav = Decimal(str(capital))
    budget = nav * limits.max_risk_pct
    refusals = reconcile_with_hard_policy(book, policy=hard)
    print(_banner("stops and targets"))
    for position in book.held:
        # A missing last close disqualifies a whole-share calculation.
        entry = prices.get(position.symbol)
        price = Decimal(str(entry)) if entry is not None else Decimal(0)
        if not price.is_finite() or price <= 0:
            refusals.append(f"{position.symbol}: no valid price to check whole shares")
            continue
        levels = plan_exit(
            position.symbol,
            entry=float(price),
            volatility=position.volatility,
        )
        if levels is None or not 0 < levels.stop_pct < 1:
            refusals.append(f"{position.symbol}: no valid stop")
            continue
        risk_size = risk_scaled_size(capital, levels.stop_pct, max_risk_pct=float(limits.max_risk_pct))
        _daily, gap_note = gap_exposure(levels.stop_pct, position.volatility)
        target = Decimal(str(position.notional_usd))
        distance = Decimal(str(levels.stop_pct))
        loss = target * distance
        shares = int(min(target, nav * limits.max_position_pct) // price)
        shares = min(shares, int(budget // (price * distance)))
        if loss > budget:
            refusals.append(f"{position.symbol}: planned stop loss ${loss:,.2f} exceeds ${budget:,.2f}")
        if shares < 1 or shares * price < limits.min_position_notional_usd:
            shares = 0
            refusals.append(f"{position.symbol}: no whole-share fit within target and risk limits")
        elif price * shares != target:
            refusals.append(f"{position.symbol}: exact target requires fractional shares or exceeds limits")
        print(
            f"  {position.symbol:<6} last ${price:9,.2f}  "
            f"stop ${levels.stop:9,.2f} ({levels.stop_pct:5.1%})  "
            f"target ${levels.target:9,.2f} ({levels.target_pct:+5.1%})"
        )
        print(
            f"         Stop budget ${budget:,.2f} supports up to ${risk_size:,.2f}. "
            f"Whole shares under target and limits: {shares}. "
            f"Modeled loss at stop: ${shares * price * distance:,.2f}."
        )
        # Print the sentence `gap_exposure` returns rather than a paraphrase.
        # The paraphrase that stood here read "a one-day gap is 2.0% at one
        # sigma and passes straight through the stop", which says that a 2.0%
        # move breaches an 18.3% stop. It does not. The point is that stops on
        # this account are regular-hours only, so an overnight gap bypasses the
        # stop MECHANISM whatever its size -- a claim about execution, not
        # magnitude. Dropping the premise inverted it into a false and
        # frightening one.
        for line in textwrap.wrap(gap_note, width=96):
            print(f"         {line}")

    print()
    print(_banner("hard policy"))
    if refusals:
        print("  Infeasible as sized:")
        for refusal in refusals:
            print(f"    - {refusal}")
    print("  Research only. No approval. Existing exposure, beta, clusters and fills are unchecked.")

    print()
    print(
        "  Sizes assume the conviction score is worth "
        f"{book.held[0].assumed_edge / max(book.held[0].conviction, 1e-9):.1%}/yr "
        "at conviction 1.0. That assumption is the operator's, not a measurement."
        if book.held
        else "  nothing held"
    )


def cmd_broker(args: argparse.Namespace) -> int:
    from jarvis.providers.broker.mcp_client import RobinhoodMcpClient
    from jarvis.providers.broker.oauth import OAuthError, RobinhoodOAuthClient

    oauth = RobinhoodOAuthClient()

    if args.broker_command == "status":
        status = oauth.status()
        print(_banner("Robinhood MCP authorization"))
        width = max(len(k) for k in status) + 2
        for key, value in status.items():
            print(f"{key:<{width}}{value}")
        if not status["authorized"]:
            print("\nNot authorized. Run: jarvis broker authorize")
        return 0

    try:
        if args.broker_command == "authorize":
            print(_banner("Authorizing JARVIS with Robinhood"))
            print(
                "This is a one-time browser authorization. JARVIS never sees "
                "your password, PIN, or MFA code -- you authorize on "
                "Robinhood's own site, and it issues a token.\n"
                "Tokens are stored in the Windows Credential Manager, not in "
                "this repository.\n"
            )
            oauth.authorize()
            print("\nAuthorized. Tokens stored in the OS keyring.")
            print(
                "Autonomous trading remains DISABLED; this only establishes "
                "the read connection."
            )

        elif args.broker_command == "test":
            with RobinhoodMcpClient(oauth, allow_writes=False) as client:
                tools = client.list_tools()
                print(f"connected. {len(tools)} tools exposed.")
                accounts = client.get_accounts() or {}
                # Every MCP payload is wrapped in a `data` envelope.
                rows = (accounts.get("data") or accounts).get("accounts", [])
                print(f"\n{len(rows)} account(s):")
                for row in rows:
                    number = row.get("account_number", "")
                    agentic = row.get("agentic_allowed")
                    label = row.get("nickname") or row.get("brokerage_account_type", "")
                    marker = "  <- JARVIS may trade this" if agentic else ""
                    print(f"  ****{number[-4:]}  {label:<12} agentic={agentic}{marker}")

        elif args.broker_command == "reconcile":
            settings = get_settings()
            account = getattr(args, "account", None) or settings.robinhood_account_number
            if not account:
                print(
                    "ROBINHOOD_ACCOUNT_NUMBER is not set in .env.\n"
                    "Set it to the agentic account so JARVIS knows which one to "
                    "read. Run `jarvis broker test` to see which that is."
                )
                return 1

            from jarvis.execution.reconciliation import Reconciler
            from jarvis.providers.broker.adapter import RobinhoodBroker

            state = RiskState.load(STATE_PATH)
            initial_trips = len(state.trips)
            with RobinhoodMcpClient(oauth, allow_writes=False) as client:
                broker = RobinhoodBroker(client, account)
                portfolio, report = Reconciler(broker, state).reconcile()
            # Never hold the writer lock across a network call or replace a
            # concurrent halt with the snapshot used for reconciliation.
            new_trips = state.trips[initial_trips:]
            with state_write_lock(STATE_PATH):
                state = RiskState.load(STATE_PATH)
                if new_trips:
                    state.trips.extend(new_trips)
                    state.updated_at = dt.datetime.now(dt.UTC)
                    state.save(STATE_PATH)

            print(_banner("Broker reconciliation"))
            print(report.render())

            print(_banner("Portfolio"))
            print(f"total value     ${portfolio.total_value:,.2f}")
            print(f"equity          ${portfolio.equity_value:,.2f}")
            print(f"cash            ${portfolio.cash:,.2f}")
            print(f"buying power    ${portfolio.buying_power:,.2f}")
            print(f"reconciled      {portfolio.reconciled}")
            if portfolio.positions:
                print("\npositions:")
                for p in portfolio.positions:
                    cost = f"@ {p.average_buy_price}" if p.average_buy_price else ""
                    print(
                        f"  {p.symbol:<8} {p.quantity:>14} {cost:<16}"
                        f" sellable {p.sellable_quantity}"
                    )

            limit = settings.effective_capital_limit
            print(
                f"\ndeployable under the capital limit: "
                f"${portfolio.deployable_capital(settings.live_capital_limit_usd):,.2f}"
                f"  (limit ${limit:,.2f})"
            )
            if state.new_risk_blocked():
                print("\nNew risk is BLOCKED:")
                for reason in state.blocking_reasons():
                    print(f"  - {reason}")
            return 0 if report.ok else 1

        elif args.broker_command == "logout":
            oauth.store.delete_tokens()
            print("Stored tokens deleted. Re-run `jarvis broker authorize` to reconnect.")

    except OAuthError as exc:
        print(f"error: {exc}")
        return 1
    return 0


def cmd_fundamentals(args: argparse.Namespace) -> int:
    """SEC figures, checked against a second free source. Reads only."""
    import json
    from dataclasses import asdict
    from pathlib import Path

    from jarvis.apex.datafeed import REPO
    from jarvis.research.crosscheck import Checker

    data = Path(args.data) if args.data else REPO / "data"
    symbols = [s.upper() for s in args.symbols]
    if args.held or not symbols:
        try:
            symbols += json.loads((data / "real/held_symbols.json").read_text(encoding="utf-8"))["symbols"]
        except (OSError, ValueError, KeyError):
            print("No held_symbols.json yet: run `jarvis xray` once, or name the tickers.")
            return 1
    symbols = list(dict.fromkeys(symbols))

    checker = Checker(data, get_settings(), refresh=not args.no_refresh)
    results = []
    print(_banner("Fundamentals, SEC first, cross-checked"))
    for symbol in symbols:
        print()
        result = checker.check(symbol)
        if isinstance(result, str):
            print(result)
            continue
        print(result.render())
        results.append(result)

    if args.json and results:
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps([asdict(r) for r in results], indent=1, default=str),
                          encoding="utf-8")
        print(f"\nwritten: {target}")
    return 0


def cmd_value(args: argparse.Namespace) -> int:
    """Reverse DCF, sensitivity grid and comps. Reads filings, bars and FRED only."""
    from pathlib import Path

    from jarvis.apex.datafeed import REPO
    from jarvis.providers.etf_sectors import fund_sector
    from jarvis.research.valuation_run import render, run_valuation

    symbol = args.symbol.upper()
    if fund_sector(symbol):
        print(f"{symbol} is a fund: a DCF needs one company's cash flows.")
        return 1
    from jarvis.datalayer import DataLayer

    run = run_valuation(
        symbol, DataLayer(Path(args.data) if args.data else REPO / "data", get_settings()),
        peers=[p.strip() for p in args.peers.split(",") if p.strip()] or None,
        growth=args.growth, discount=args.discount, rf=args.rf, erp=args.erp,
    )
    if isinstance(run, str):
        print(run)
        return 1
    print(render(run))
    return 0


def cmd_note(args: argparse.Namespace) -> int:
    """Research notes whose every number traces to an evidence file."""
    import json
    from pathlib import Path

    from jarvis.apex.datafeed import REPO
    from jarvis.research import note

    data = Path(getattr(args, "data", "") or REPO / "data")

    if args.note_command == "check":
        target = Path(args.file)
        text = target.read_text(encoding="utf-8")
        ev_path = Path(args.evidence) if args.evidence else None
        if ev_path is None:
            named = note.evidence_path_from(text)
            if not named:
                print("No `Evidence:` line in the note; pass --evidence.")
                return 2
            ev_path = Path(named) if Path(named).is_absolute() else target.parent / Path(named).name
        evidence = json.loads(ev_path.read_text(encoding="utf-8"))
        findings, checked, exempt = note.check(text, evidence)
        print(_banner(f"Fabrication check: {target.name}"))
        print(f"  evidence      {ev_path} ({len(evidence['items'])} figures)")
        print(f"  numbers       {checked} checked, {len(findings)} unsupported")
        print(f"  exemptions   {exempt} (mark individual claims explicitly)")
        for f in findings:
            print(f"\n  line {f.line}: unsupported claim or changed evidence {f.token!r}")
            print(f"    {f.text[:160]}")
        print("\n  PASS: checked claims match the bundle. Legacy evidence may lack provenance." if not findings
              else "\n  FAIL: verify each claim and its binding to the evidence")
        return 0 if not findings else 1

    # --- new
    from jarvis.research.crosscheck import Checker
    from jarvis.research.valuation_run import run_valuation

    symbol = args.symbol.upper()
    settings = get_settings()
    cross = Checker(data, settings).check(symbol)
    if isinstance(cross, str):
        print(cross)
        return 1
    from jarvis.datalayer import DataLayer

    valuation = run_valuation(
        symbol, DataLayer(data, settings),
        peers=[p.strip() for p in args.peers.split(",") if p.strip()] or None,
    )
    if isinstance(valuation, str):
        print(valuation)
        return 1

    # Never resurrect a sold position by searching progressively older reports.
    position = None
    for path in sorted((data / "research").glob("xray*.json"), key=lambda p: p.stat().st_mtime,
                       reverse=True):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            break
        if report.get("as_of") != dt.date.today().isoformat():
            break
        row = next((h for h in report.get("holdings", []) if h.get("symbol") == symbol), None)
        if row:
            position = {**row, "_source": f"jarvis xray, as of {report.get('as_of')} ({path.name})"}
        break

    today = dt.date.today().isoformat()
    evidence = note.build_evidence(symbol, valuation=valuation, crosscheck=cross, position=position)
    if position is None:
        evidence["not_checked"].append("position UNKNOWN: no current X-ray evidence for this symbol")
        note.bind_evidence(evidence, as_of=today)
    out_dir = Path(args.out) if args.out else data / "research/notes"
    ev_path = out_dir / f"{symbol}_{today}.evidence.json"
    md_path = out_dir / f"{symbol}_{today}.md"
    if md_path.exists() and not args.force:
        print(f"{md_path} exists; it may hold your writing. Pass --force to replace it.")
        print(f"existing evidence preserved: {ev_path}")
        return 1
    note.write_bundle(evidence, ev_path)
    md_path.write_text(note.skeleton(evidence, ev_path.name, title_date=today), encoding="utf-8")
    findings, checked, _ = note.check(md_path.read_text(encoding="utf-8"), evidence)
    print(f"note      {md_path}")
    print(f"evidence  {ev_path} ({len(evidence['items'])} figures)")
    print(f"self-check: {checked} numbers, {len(findings)} unsupported")
    for f in findings:
        print(f"  line {f.line}: {f.token!r}  {f.text[:120]}")
    return 0 if not findings else 1


def cmd_holdings(args: argparse.Namespace) -> int:
    """Review every holding against its evidence. Reads only; recommends nothing."""
    import json
    from pathlib import Path

    from jarvis.apex.datafeed import REPO
    from jarvis.datalayer import DataLayer
    from jarvis.portfolio.holdings_review import review, to_markdown
    from jarvis.providers.etf_sectors import fund_sector
    from jarvis.research import note
    from jarvis.research.crosscheck import Checker
    from jarvis.research.valuation_run import run_valuation

    data = Path(args.data) if args.data else REPO / "data"
    src = data / "research" / f"xray_latest_{args.account[-4:]}.json"
    if not src.exists():
        print(f"No X-ray for ****{args.account[-4:]} yet. Run: jarvis xray --account {args.account}")
        return 1
    report = json.loads(src.read_text(encoding="utf-8"))
    age = (dt.date.today() - dt.date.fromisoformat(report["as_of"])).days
    if age > args.max_age and not args.allow_stale:
        print(f"refused: the X-ray is {age} days old (limit {args.max_age}); positions may have "
              f"changed. Run `jarvis xray --account {args.account}` first.")
        return 2

    settings = get_settings()
    layer = DataLayer(data, settings)
    checker = Checker(data, settings)

    def valuation(sym: str):
        return run_valuation(sym, layer, comps=not args.no_comps)

    print(_banner(f"Holdings review: ****{args.account[-4:]}, X-ray as of {report['as_of']}"))
    reviews, evidence = review(report, crosscheck=checker.check, valuation=valuation,
                               is_fund=fund_sector)
    today = dt.date.today().isoformat()
    out_dir = data / "research" / "notes"
    ev_path = out_dir / f"holdings_{args.account[-4:]}_{today}.evidence.json"
    md_path = out_dir / f"holdings_{args.account[-4:]}_{today}.md"
    note.write_bundle(evidence, ev_path)
    text = to_markdown(reviews, ev_path.name, account=f"****{args.account[-4:]}",
                       as_of=report["as_of"], total=report.get("total_value"))
    md_path.write_text(text, encoding="utf-8")
    for r in reviews:
        print(f"\n  {r.symbol}")
        for f in r.facts:
            print(f"    {f}")
        for p in r.prompts:
            print(f"    REVIEW: {p}")
        for u in r.unchecked:
            print(f"    not checked: {u}")
    findings, checked, _ = note.check(text, evidence)
    print(f"\n  written: {md_path}")
    print(f"  self-check: {checked} numbers, {len(findings)} unsupported")
    for f in findings:
        print(f"    line {f.line}: {f.token!r}  {f.text[:120]}")
    print("  Prompts are questions for you at stated thresholds, not recommendations.")
    return 0 if not findings else 1


def cmd_refdata(args: argparse.Namespace) -> int:
    """Reference datasets from named external sources: fetch on demand, read from cache."""
    import json
    from pathlib import Path

    from jarvis.apex.datafeed import REPO
    from jarvis.providers import damodaran, jkp

    ref = (Path(args.data) if args.data else REPO / "data") / "reference"
    if args.refdata_command == "refresh":
        print(_banner("Refreshing reference data"))
        try:
            d = damodaran.refresh(ref)
            print(f"  Damodaran: US ERP {d['erp']:.2%} ({d['erp_updated']}), "
                  f"{len(d['industries'])} industries ({d['industries_updated']})")
        except Exception as exc:  # one source failing must not hide the other
            print(f"  Damodaran: failed ({type(exc).__name__}: {str(exc)[:80]}); cache unchanged")
        try:
            m = jkp.refresh(ref)
            print(f"  JKP: {len(m['themes'])} themes, {m['first']} to {m['last']} ({m['rows']:,} days)")
        except Exception as exc:
            print(f"  JKP: failed ({type(exc).__name__}: {str(exc)[:80]}); cache unchanged")
        return 0
    print(_banner("Reference data"))
    d = damodaran.load(ref)
    print("  Damodaran: " + (f"US ERP {d['erp']:.2%} ({d['erp_updated']}); {len(d['industries'])} industries "
                             f"({d['industries_updated']}); fetched {d['fetched']}" if d else
                             "not fetched (run: jarvis refdata refresh)"))
    try:
        m = json.loads((ref / jkp.META).read_text(encoding="utf-8"))
        print(f"  JKP: {len(m['themes'])} themes to {m['last']}; fetched {m['fetched']}; {m['citation']}")
    except (OSError, ValueError):
        print("  JKP: not fetched (run: jarvis refdata refresh)")
    return 0


def cmd_benford(args: argparse.Namespace) -> int:
    """Benford's-law screen on each company's newest 10-K. A prompt to read, not a verdict."""
    from pathlib import Path

    from jarvis.apex.datafeed import REPO
    from jarvis.datalayer import DataLayer
    from jarvis.research.benford import screen_filing

    layer = DataLayer(Path(args.data) if args.data else REPO / "data", get_settings())
    print(_banner("Benford first-digit screen (Nigrini MAD bands)"))
    for sym in [s.upper() for s in args.symbols]:
        company = layer.company(sym)
        if company is None:
            print(f"\n{sym}: no SEC filings available: UNKNOWN")
            continue
        result, source = screen_filing(company)
        print(f"\n{sym}  {company.name}  ({source or 'no filing'})")
        print(result.render())
    print("\nA nonconforming filing is a reason to read its notes closely, not evidence of fraud.")
    return 0


def _layer(args: argparse.Namespace):
    from pathlib import Path

    from jarvis.apex.datafeed import REPO
    from jarvis.datalayer import DataLayer

    return DataLayer(Path(args.data) if getattr(args, "data", "") else REPO / "data", get_settings())


def cmd_screen(args: argparse.Namespace) -> int:
    """Factor screen over the universe; with --deep, the six-part score on the top names."""
    import json

    import pandas as pd

    from jarvis.providers import damodaran
    from jarvis.research.screen import deep_score, factor_screen

    layer = _layer(args)
    sectors = json.loads((layer.data / "reference/sectors.json").read_text(encoding="utf-8"))
    snap = pd.read_parquet(layer.data / "panels/apex_snapshot.parquet")

    def frames(sym):
        f = layer.bars.read(sym, adjustment="total_return")
        return None if f is None or f.empty else f

    scr = factor_screen(snap, frames, sectors, today=layer.today)
    pick = scr[scr.ai_tech] if args.tech else scr[~scr.ai_tech] if args.non_tech else scr
    pick = pick[pick.dollar_vol_m >= args.min_dollar_vol]
    print(_banner(f"Factor screen: {len(scr)} names pass the universe rules"))
    from jarvis.research import unified_universe as _uu

    _cov = _uu.coverage({str(s).upper().replace(".", "-") for s in snap["symbol"]})
    if _cov["total"]:
        print(f"Shared universe: {_cov['total']} names in scope, {_cov['screenable']} have data here, "
              f"{len(_cov['missing'])} need a price backfill before they can be screened.")
    cols = ["sector", "composite", "q", "v", "m", "lb", "mom_12_1", "beta", "vol", "dd_52w", "above_sma200"]
    if not args.deep:
        print(pick[cols].head(args.top).round(2).to_string())
        print("\nRanks of evidence, not forecasts. Add --deep for valuation, filings and downside.")
        return 0
    level, _ = layer.fred("DGS10")
    deep = deep_score(list(pick.index[: args.top * 2]) + [s.upper() for s in args.include], scr, layer,
                      sectors=sectors, damo=damodaran.load(layer.data / "reference"),
                      rf=level / 100 if level is not None else None)
    dcols = ["sector", "score", "n_components", "not_priced_in", "safety_margin", "cheap_vs_peers", "quality",
             "trend", "downside", "pe", "fcf_yield", "implied", "rev_cagr", "mom", "beta", "dd52"]
    print(deep[dcols].head(args.top).round(2).to_string())
    print("\nScore = mean of six ranks within this list; implied = growth the price needs (reverse DCF).")
    return 0


def cmd_optimize(args: argparse.Namespace) -> int:
    """Max-diversification weights for named symbols under stated constraints."""
    import pandas as pd

    from jarvis.portfolio.optimize import Constraints, book_stats, max_diversification

    layer = _layer(args)
    names = [s.upper() for s in args.symbols]
    priced = layer.closes_many(names, days=800)
    missing = [n for n in names if not priced[n].known]
    if missing:
        print("no current prices for: " + ", ".join(missing))
        return 1
    returns = pd.DataFrame({n: priced[n].series for n in names}).pct_change(fill_method=None).dropna().tail(252)
    c = Constraints(default_max=args.max_weight, drop_below=args.min_weight)
    for spec in args.floor:
        sym, _, w = spec.partition("=")
        c.lower[sym.upper()] = float(w)
    if args.tech:
        tech = [s.upper() for s in args.tech.split(",")]
        c.groups.append((tech, args.tech_min, args.tech_max))
    w, msg = max_diversification(returns, c)
    st = book_stats(returns, w)
    print(_banner("Maximum-diversification weights"))
    for n, x in w.items():
        print(f"  {n:<6}{x:7.1%}   risk share {st['risk_share'][n]:6.1%}")
    print(f"\n  vol {st['vol']:.1%} | DR {st['DR']:.2f} | effective bets {st['eff_bets']:.1f} | "
          f"max pair correlation {st['max_pair_corr']:.2f} ({st['max_pair'][0]}/{st['max_pair'][1]}) | "
          f"window {st['window'][0]}..{st['window'][1]} | solver: {msg}")
    return 0


def cmd_pipeline(args: argparse.Namespace) -> int:
    """The whole process, end to end, ending in a fabrication-checked report."""
    from jarvis.portfolio.pipeline import PipelineOptions, run_pipeline
    from jarvis.research import note

    layer = _layer(args)
    opts = PipelineOptions(tech_min=args.tech_min, tech_max=args.tech_max, n_tech=args.n_tech,
                           n_nontech=args.n_nontech, corr_threshold=args.max_corr,
                           account_value=args.account_value or None,
                           include=tuple(s.strip().upper() for s in args.include.split(",") if s.strip()),
                           exclude=tuple(s.strip().upper() for s in args.exclude.split(",") if s.strip()))
    print(_banner("JARVIS pipeline: screen -> score -> verify -> select -> optimize -> report"))
    res = run_pipeline(layer, get_settings(), opts)
    out = layer.data / "research" / "notes"
    stamp = layer.today.isoformat()
    ev_path, md_path = out / f"pipeline_{stamp}.evidence.json", out / f"pipeline_{stamp}.md"
    note.write_bundle(res.evidence, ev_path)
    report = res.report.replace("{EVIDENCE}", ev_path.name)
    md_path.write_text(report, encoding="utf-8")
    findings, checked, _ = note.check(report, res.evidence)
    print()
    print(report)
    print(f"\nwritten: {md_path}\nfabrication check: {checked} numbers, {len(findings)} unsupported")
    for f in findings:
        print(f"  line {f.line}: {f.token!r}  {f.text[:120]}")
    return 0 if not findings else 1


def cmd_context(args: argparse.Namespace) -> int:
    """Macro regime, filing catalysts and tagged news; --learn reports what events led to."""
    from jarvis.research import context as ctx

    layer = _layer(args)
    log = ctx.EventLog(layer.data / "live/catalysts.jsonl")
    from jarvis.research import followup

    if getattr(args, "briefs", False):
        print(followup.review(layer.data / "research/events.sqlite3"))
        return 0
    if args.learn:
        events = log.read()
        print(_banner(f"What logged events led to: {len(events)} events"))

        rows = ctx.learn(events, followup.daily_bars(layer.data))
        if not rows:
            print("  nothing old enough to measure yet; events need at least one later session")
        for r in rows:
            stats = (f"mean excess {r.mean_excess:+.2%}, hit rate {r.hit_rate:.0%}" if r.mean_excess is not None else "")
            if r.ci95 is not None:
                stats += f", 95% block interval {r.ci95[0]:+.2%} to {r.ci95[1]:+.2%}"
            print(f"  {r.kind:<26}{r.direction:<10}{r.horizon:>3}d  n={r.n:<5}{stats}  {r.note}")
        print("\nSPY excess from next US session close, less 21.6 bp modeled round trip. Pre-tax. Below 30 observations: no statistics.")
        return 0
    if not args.no_macro:
        panel = ctx.macro_panel(layer.stack, today=layer.today)
        flags, label = ctx.regime_flags(panel)
        print(_banner(f"Macro regime: {label}"))
        for m in panel:
            val = "UNKNOWN" if m.value is None else f"{m.value:,.2f}"
            pct = "" if m.percentile_10y is None else f"{m.percentile_10y:.0%} of 10y"
            chg = "" if m.change_3m is None else f"3m {m.change_3m:+,.2f}"
            print(f"  {m.label:<52}{val:>12}  {m.date:<11}{pct:>11}  {chg:<14}{m.note}")
        for f in flags:
            print(f"  FLAG: {f}")
        print("  Source: FRED (St. Louis Fed). Rules are stated with each flag; none is a forecast.")
    symbols = [s.upper() for s in args.symbols] or ctx.watchlist(layer.data)
    if not symbols:
        return 0
    events, new = ctx.collect(layer, get_settings(), symbols, days=args.days, log=log)
    print(_banner(f"Catalysts, last {args.days} days: {len(symbols)} symbols, {len(events)} events ({len(new)} new)"))
    order = {"high": 0, "medium": 1, "low": 2}
    for e in sorted(events, key=lambda e: (order[e.materiality], e.symbol, e.time), reverse=False):
        if e.materiality == "low" and not args.all:
            continue
        tag = "FILED" if e.kind.startswith("filing") else "UNVERIFIED"
        print(f"  {e.symbol:<6}{e.materiality:<7}{tag:<11}{e.direction:<9}{e.time[:16].replace('T', ' ')}  {e.title[:100]}")
    print("\nHeadlines remain unverified. A nearby filing is a lead for review.")
    return 0


def _find_vix(payload: object) -> tuple[float, str] | None:
    """The VIX value and venue timestamp anywhere in an index-quote payload."""
    if isinstance(payload, dict):
        if str(payload.get("symbol", "")).upper() == "VIX" and payload.get("value"):
            try:
                return float(payload["value"]), str(payload.get("venue_timestamp", ""))
            except (TypeError, ValueError):
                return None
        payload = list(payload.values())
    if isinstance(payload, list):
        for item in payload:
            found = _find_vix(item)
            if found:
                return found
    return None


def _read_vix() -> tuple[float | None, str]:
    """VIX from the broker's index quotes, read-only. Never guessed."""
    from jarvis.providers.broker.mcp_client import RobinhoodMcpClient
    from jarvis.providers.broker.oauth import RobinhoodOAuthClient

    try:
        with RobinhoodMcpClient(RobinhoodOAuthClient(), allow_writes=False) as client:
            found = _find_vix(client.call_tool("get_index_quotes", {"symbols": ["VIX"]}))
    except Exception as exc:  # the report is still useful without it
        return None, f"unavailable ({type(exc).__name__})"
    if not found:
        return None, "unavailable (no VIX in the broker's reply)"
    return found[0], f"Robinhood index quote {found[1]}"


def cmd_xray(args: argparse.Namespace) -> int:
    """Risk X-ray of a real account. Reads the broker and the bar store only."""
    import json
    from pathlib import Path

    import pandas as pd

    from jarvis.apex.datafeed import PRICES
    from jarvis.apex.real_book import (
        find_fidelity_csv,
        parse_fidelity_csv,
        read_robinhood,
    )
    from jarvis.apex.sizing import load_sectors
    from jarvis.portfolio.xray import HoldingInput, XRayStaleError, xray
    from jarvis.providers.etf_sectors import fund_sector

    bars_root = Path(args.bars) if args.bars else PRICES.parent
    refs = tuple(s.strip().upper() for s in args.refs.split(",") if s.strip())

    accounts = [a for a in read_robinhood() if a.holdings]

    # Fidelity has no API: its holdings come from the positions CSV the
    # operator downloads. The quantities are as of that file, so an old file
    # describes an old book, and is refused like a stale price would be.
    fidelity_csv = find_fidelity_csv([Path.home() / "Downloads", bars_root.parent / "real"])
    fidelity_note = ""
    if fidelity_csv is not None:
        exported = dt.date.fromtimestamp(fidelity_csv.stat().st_mtime)
        age = (dt.date.today() - exported).days
        if age > args.max_holdings_age and not args.allow_stale_holdings:
            fidelity_note = (
                f"Fidelity skipped: the newest export ({fidelity_csv.name}) is {age} days old, "
                f"so its quantities may not be what is held now. Download a fresh positions "
                f"CSV from Fidelity into Downloads, or pass --allow-stale-holdings."
            )
        else:
            for acct in parse_fidelity_csv(fidelity_csv.read_text(encoding="utf-8-sig"),
                                           as_of=f"export {exported} ({age} days old)"):
                if acct.holdings:
                    accounts.append(acct)
    if fidelity_note and (not args.account or args.account[-4:] not in
                          {a.number[-4:] for a in accounts}):
        print(fidelity_note)

    if args.account:
        accounts = [a for a in accounts if a.number.endswith(args.account[-4:])]
    if not accounts:
        print("No account with holdings matched.")
        return 1

    # Record what is actually held, so the nightly bar refresh keeps these
    # symbols current. It used to cover only the scored universe and the paper
    # books, which is how GOOG, VOO and SMH went 52 sessions stale unnoticed.
    held = bars_root.parent / "real" / "held_symbols.json"
    try:
        held.parent.mkdir(parents=True, exist_ok=True)
        held.write_text(json.dumps({
            "updated": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "symbols": sorted({h.symbol for a in accounts for h in a.holdings}),
        }, indent=1), encoding="utf-8")
    except OSError:
        pass  # a convenience for the refresh job, never a reason to fail the report

    from jarvis.datalayer import DataLayer

    layer = DataLayer(bars_root.parent)
    company_sectors = load_sectors()
    if args.vix:
        vix, vix_source = args.vix, "supplied on the command line"
    else:
        vix, vix_source = _read_vix()

    exit_code = 0
    book: list[dict] = []
    for account in accounts:
        symbols = sorted({h.symbol for h in account.holdings} | {args.benchmark, *refs})
        # The nightly refresh covers the scored universe, not this account, so a
        # holding's stored series can be weeks old. The data layer takes those
        # from the broker instead -- the whole series, never a splice of two
        # sources -- in one call for every stale symbol.
        priced = layer.closes_many(symbols)
        closes = {s: p.series for s, p in priced.items() if p.known}
        labels = {s: ("Robinhood" if p.source.startswith("Robinhood") else "bar store")
                  for s, p in priced.items() if p.known}
        stale = sorted(s for s, p in priced.items() if p.known and p.source.startswith("Robinhood"))
        gone = sorted(s for s, p in priced.items() if not p.known)
        broker_note = f"; no current prices for {', '.join(gone)}" if gone else ""
        if args.benchmark not in closes:
            print(f"refused: no current prices for the benchmark {args.benchmark} "
                  f"({priced[args.benchmark].source})")
            exit_code = 2
            continue
        sectors = {
            h.symbol: fund_sector(h.symbol)
            or company_sectors.get(h.symbol, ("UNKNOWN", ""))[0]
            or "UNKNOWN"
            for h in account.holdings
        }

        print(_banner(f"Portfolio X-ray: {account.broker} {account.name} {account.number}"))
        try:
            report = xray(
                [HoldingInput(h.symbol, h.quantity, h.last_price) for h in account.holdings],
                account.cash,
                pd.DataFrame(closes),
                reported_value=account.reported_value, other=account.other,
                benchmark=args.benchmark,
                references=refs,
                sectors=sectors,
                window=args.window,
                vix=vix,
                vix_source=vix_source,
                series_labels=labels,
                sources={
                    "positions and cash": (f"Robinhood, read-only, {account.as_of}" if account.broker == "Robinhood"
                                           else f"Fidelity positions CSV, {account.as_of}"),
                    "prices": f"local bar store {bars_root} (total-return adjusted)"
                    + (f"; Robinhood daily bars (adjusted) for {', '.join(sorted(stale))}"
                       if stale else "") + broker_note,
                    "sectors": "SEC SIC codes; curated fund list for ETFs",
                },
            )
        except XRayStaleError as exc:
            print(f"refused: {exc}")
            exit_code = 2
            continue
        print(report.render())
        # The latest report per account is always kept: `jarvis note` and
        # `jarvis holdings` read position size and risk share from it.
        latest = bars_root.parent / "research" / f"xray_latest_{account.number[-4:]}.json"
        try:
            latest.parent.mkdir(parents=True, exist_ok=True)
            latest.write_text(json.dumps(report.to_dict(), indent=1, default=str), encoding="utf-8")
        except OSError:
            pass
        costs = {x.symbol: x.avg_cost for x in account.holdings}
        book.append({
            "broker": account.broker, "name": account.name, "number": account.number,
            "as_of": account.as_of, "cash": account.cash, "total_value": report.total_value,
            "reported_value": account.reported_value, "other": account.other,
            "positions": [
                {"symbol": h.symbol, "quantity": h.quantity, "average_cost": costs.get(h.symbol),
                 "price": h.price, "price_source": h.price_source, "value": h.value,
                 "weight": h.weight}
                for h in report.holdings
            ],
        })
        if args.json:
            target = Path(args.json)
            if len(accounts) > 1:
                target = target.with_name(f"{target.stem}_{account.number[-4:]}{target.suffix}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(report.to_dict(), indent=1, default=str), encoding="utf-8")
            print(f"\nwritten: {target}")

    # The real book, for every tool that sizes against it (the Mac evaluator's
    # bankroll and open risk read it through jarvis_bridge). Account numbers are
    # already masked. Written whole, so one run's accounts are never mixed with
    # an older run's.
    if book:
        path = bars_root.parent / "real" / "book.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "written": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "accounts": book,
            }, indent=1, default=str), encoding="utf-8")
        except OSError:
            pass
    return exit_code


def build_parser() -> argparse.ArgumentParser:
    # Imported here rather than at module scope: the CLI keeps startup fast
    # with lazy imports, and this is the only parser default that needs one.
    from jarvis.apex.scan import SCAN_FLOOR

    parser = argparse.ArgumentParser(
        prog="jarvis", description="JARVIS quantitative trading platform"
    )
    parser.add_argument("--version", action="version", version=f"jarvis {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="probe every data provider").set_defaults(
        func=cmd_health
    )
    sub.add_parser("status", help="show autonomy, risk, and config state").set_defaults(
        func=cmd_status
    )
    sub.add_parser("policy", help="print the active risk policy").set_defaults(
        func=cmd_policy
    )

    stop = sub.add_parser("stop-trading", help="kill switch: block all new entries")
    stop.add_argument("--reason", default="", help="recorded with the halt")
    stop.set_defaults(func=cmd_stop_trading)

    resume = sub.add_parser("resume-trading", help="lift a manual halt (operator only)")
    resume.set_defaults(func=cmd_resume_trading)

    universe = sub.add_parser("universe", help="point-in-time security universe")
    universe_sub = universe.add_subparsers(dest="universe_command", required=True)
    universe_sub.add_parser("refresh", help="download the supported-ticker list")
    universe_sub.add_parser("stats", help="live vs delisted counts")
    on = universe_sub.add_parser("on", help="securities listed on a given date")
    on.add_argument("date", help="YYYY-MM-DD")
    on.add_argument("--limit", type=int, default=40, help="tickers to print")
    universe.set_defaults(func=cmd_universe)

    liquid = sub.add_parser("liquid", help="the tradeable (liquid) universe")
    liquid_sub = liquid.add_subparsers(dest="liquid_command", required=True)
    liquid_sub.add_parser("dates", help="snapshot dates and their sizes")
    liquid_on = liquid_sub.add_parser("on", help="the universe in force on a date")
    liquid_on.add_argument("date")
    liquid_on.add_argument("--limit", type=int, default=40)
    liquid_sub.add_parser("turnover", help="membership churn between snapshots")
    liquid.set_defaults(func=cmd_liquid)

    exits = sub.add_parser("exits", help="exit plans on record (operator-only)")
    exits_sub = exits.add_subparsers(dest="exits_command", required=True)
    exits_sub.add_parser("list", help="plans in force")
    exits_set = exits_sub.add_parser("set", help="record or tighten a plan")
    exits_set.add_argument("symbol")
    exits_set.add_argument("--stop", help="stop price; may only ratchet")
    exits_set.add_argument("--target", default="")
    exits_set.add_argument("--note", default="")
    exits_hist = exits_sub.add_parser("history", help="every version for a symbol")
    exits_hist.add_argument("symbol")
    exits.set_defaults(func=cmd_exits)

    sub.add_parser(
        "journal", help="shadow decisions and where each one stopped"
    ).set_defaults(func=cmd_journal)

    sub.add_parser(
        "research", help="the research ledger, rejections included"
    ).set_defaults(func=cmd_research)

    broker = sub.add_parser("broker", help="Robinhood MCP connection (read-only)")
    broker_sub = broker.add_subparsers(dest="broker_command", required=True)
    broker_sub.add_parser(
        "authorize", help="one-time browser authorization (no password shared)"
    )
    broker_sub.add_parser("status", help="show authorization state")
    broker_sub.add_parser("test", help="list tools and accounts, read-only")
    reconcile = broker_sub.add_parser(
        "reconcile", help="verify broker state and print the portfolio"
    )
    reconcile.add_argument(
        "--account", help="account number; defaults to ROBINHOOD_ACCOUNT_NUMBER"
    )
    broker_sub.add_parser("logout", help="delete stored tokens")
    broker.set_defaults(func=cmd_broker)

    xr = sub.add_parser(
        "xray",
        help="risk X-ray of the real account: weight vs risk share, beta, "
        "correlation, optimiser comparison, expected move. Read-only.",
    )
    xr.add_argument("--account", default="", help="last 4 digits (default: every account with holdings)")
    xr.add_argument("--benchmark", default="SPY")
    xr.add_argument("--refs", default="QQQ,SMH,XLU", help="extra ETFs to correlate against")
    xr.add_argument("--window", type=int, default=126, help="trading days of history (default ~6 months)")
    xr.add_argument("--vix", type=float, default=0.0, help="use this VIX instead of reading the broker")
    xr.add_argument("--bars", default="", help="bar store root (default data/historical)")
    xr.add_argument("--json", default="", help="also write the full report to this path")
    xr.add_argument("--max-holdings-age", type=int, default=7,
                    help="days a Fidelity positions export stays usable (default 7)")
    xr.add_argument("--allow-stale-holdings", action="store_true",
                    help="analyse an older Fidelity export anyway; its age is printed")
    xr.set_defaults(func=cmd_xray)

    fu = sub.add_parser(
        "fundamentals",
        help="SEC financials cross-checked against a free vendor, with citations",
    )
    fu.add_argument("symbols", nargs="*", help="tickers (default: --held)")
    fu.add_argument("--held", action="store_true",
                    help="every symbol in data/real/held_symbols.json (written by xray)")
    fu.add_argument("--data", default="", help="data root (default ./data)")
    fu.add_argument("--no-refresh", action="store_true",
                    help="use the cached SEC filings even when a newer period exists")
    fu.add_argument("--json", default="", help="also write the results to this path")
    fu.set_defaults(func=cmd_fundamentals)

    va = sub.add_parser(
        "value",
        help="reverse DCF, sensitivity grid and comparables from SEC filings (no fair-value guess)",
    )
    va.add_argument("symbol")
    va.add_argument("--peers", default="", help="comma list (default: same SIC code, nearest revenue)")
    va.add_argument("--growth", type=float, default=None,
                    help="central year-1 FCF growth, e.g. 0.10 (default: 3-yr revenue CAGR, capped)")
    va.add_argument("--discount", type=float, default=None, help="override the CAPM discount rate")
    va.add_argument("--rf", type=float, default=None, help="override the risk-free rate (FRED DGS10)")
    va.add_argument("--erp", type=float, default=None, help="equity risk premium ASSUMPTION (default 0.05)")
    va.add_argument("--data", default="", help="data root (default ./data)")
    va.set_defaults(func=cmd_value)

    nt = sub.add_parser("note", help="research notes whose every number traces to evidence")
    nt_sub = nt.add_subparsers(dest="note_command", required=True)
    nt_new = nt_sub.add_parser("new", help="build the evidence file and a note skeleton")
    nt_new.add_argument("symbol")
    nt_new.add_argument("--peers", default="", help="comma list for the comps table")
    nt_new.add_argument("--out", default="", help="folder (default data/research/notes)")
    nt_new.add_argument("--force", action="store_true", help="replace today's note if it exists")
    nt_new.add_argument("--data", default="", help="data root (default ./data)")
    nt_check = nt_sub.add_parser("check", help="fail if any number lacks evidence")
    nt_check.add_argument("file")
    nt_check.add_argument("--evidence", default="", help="evidence JSON (default: the note's Evidence line)")
    nt.set_defaults(func=cmd_note)

    ho = sub.add_parser("holdings", help="review each holding against its evidence (read-only)")
    ho.add_argument("--account", default="0001", help="last 4 digits of the X-rayed account")
    ho.add_argument("--no-comps", action="store_true", help="skip the peer table (faster)")
    ho.add_argument("--max-age", type=int, default=1, help="days the X-ray stays usable")
    ho.add_argument("--allow-stale", action="store_true")
    ho.add_argument("--data", default="", help="data root (default ./data)")
    ho.set_defaults(func=cmd_holdings)

    rd = sub.add_parser("refdata", help="Damodaran cost of capital and JKP factors (cached)")
    rd_sub = rd.add_subparsers(dest="refdata_command", required=True)
    rd_sub.add_parser("refresh", help="download both and rebuild the cache")
    rd_sub.add_parser("status", help="what is cached and how old")
    rd.add_argument("--data", default="", help="data root (default ./data)")
    rd.set_defaults(func=cmd_refdata)

    bf = sub.add_parser("benford", help="Benford first-digit screen on each company's newest 10-K")
    bf.add_argument("symbols", nargs="+")
    bf.add_argument("--data", default="", help="data root (default ./data)")
    bf.set_defaults(func=cmd_benford)

    sc = sub.add_parser("screen", help="factor screen; --deep adds valuation, filings and downside")
    sc.add_argument("--top", type=int, default=25)
    sc.add_argument("--deep", action="store_true")
    sc.add_argument("--tech", action="store_true", help="AI/tech names only")
    sc.add_argument("--non-tech", action="store_true", help="non-tech names only")
    sc.add_argument("--min-dollar-vol", type=float, default=20.0, help="$M median daily volume")
    sc.add_argument("--include", nargs="*", default=[], help="extra symbols to deep-score")
    sc.add_argument("--data", default="")
    sc.set_defaults(func=cmd_screen)

    op = sub.add_parser("optimize", help="max-diversification weights for given symbols")
    op.add_argument("symbols", nargs="+")
    op.add_argument("--max-weight", type=float, default=0.09)
    op.add_argument("--min-weight", type=float, default=0.04)
    op.add_argument("--floor", nargs="*", default=[], help="SYM=weight minimums, e.g. VOO=0.24")
    op.add_argument("--tech", default="", help="comma list forming the tech group")
    op.add_argument("--tech-min", type=float, default=0.5)
    op.add_argument("--tech-max", type=float, default=0.6)
    op.add_argument("--data", default="")
    op.set_defaults(func=cmd_optimize)

    pl = sub.add_parser("pipeline", help="full run: screen, score, verify, select, optimize, checked report")
    pl.add_argument("--tech-min", type=float, default=0.50)
    pl.add_argument("--tech-max", type=float, default=0.60)
    pl.add_argument("--n-tech", type=int, default=11)
    pl.add_argument("--n-nontech", type=int, default=8)
    pl.add_argument("--max-corr", type=float, default=0.70)
    pl.add_argument("--account-value", type=float, default=0.0)
    pl.add_argument("--include", default="", help="comma list always scored")
    pl.add_argument("--exclude", default="", help="comma list never chosen")
    pl.add_argument("--data", default="")
    pl.set_defaults(func=cmd_pipeline)

    cx = sub.add_parser("context", help="macro regime, filing catalysts and tagged news; --learn for outcomes")
    cx.add_argument("symbols", nargs="*", help="default: holdings, the latest pipeline book, data/live/watchlist.json")
    cx.add_argument("--days", type=int, default=7)
    cx.add_argument("--no-macro", action="store_true")
    cx.add_argument("--all", action="store_true", help="include low-materiality events")
    cx.add_argument("--briefs", action="store_true", help="recent evidence, estimates and outcomes")
    cx.add_argument("--learn", action="store_true", help="forward returns after each logged event type")
    cx.add_argument("--data", default="")
    cx.set_defaults(func=cmd_context)

    apex = sub.add_parser(
        "apex", help="run the conviction scan now and print the ranking"
    )
    apex.add_argument("--top", type=int, default=15, help="names to list")
    apex.add_argument(
        "--floor",
        type=float,
        default=SCAN_FLOOR,
        help="minimum conviction to surface (default is p90 of the measured "
        "distribution; see jarvis/apex/scan.py)",
    )
    apex.add_argument("--limit", type=int, default=0, help="cap names scored (0 = all)")
    apex.add_argument(
        "--no-options",
        action="store_true",
        help="skip fetching option surfaces for the shortlist. They are several "
        "broker calls per name and fill the sixth scorecard dimension; skip "
        "only when offline or when the broker is down.",
    )
    apex.add_argument(
        "--no-share-check",
        action="store_true",
        help="skip verifying the surfaced names' share counts against the "
        "listed security. The check is ~25 API calls and catches multi-class "
        "filers whose market cap is wrong by 2-4x; skip it only when offline.",
    )
    apex.add_argument(
        "--explain", default="", help="print the full decomposed scorecard for one symbol"
    )
    apex.add_argument(
        "--holdings",
        action="store_true",
        help="review current positions: conviction, thesis-break verdict, stop "
        "level and sleeve balance. Reads the broker; places nothing.",
    )
    apex.add_argument(
        "--size",
        type=float,
        default=0.0,
        metavar="CAPITAL",
        help="also size the shortlist against this much capital, with stops, "
        "targets and the hard-policy check. Reports only; places nothing.",
    )
    apex.set_defaults(func=cmd_apex)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
