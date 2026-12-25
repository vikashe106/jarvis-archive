"""Catalyst timing experiment on two Alpaca PAPER accounts.

    .\\.venv\\Scripts\\python.exe scripts\\run_paper_catalyst.py                     # plan only
    .\\.venv\\Scripts\\python.exe scripts\\run_paper_catalyst.py --execute --hypothesis H-...

Rules: jarvis/apex/catalyst_paper.py. Design and success criteria:
docs/PAPER_TIMING_EXPERIMENT.md. Paper only, structurally: orders go through
`ExecutionEngine` in PAPER mode, which calls nothing but a verified
`AlpacaPaperBroker`, and that broker talks only to Alpaca's paper host.

Each run (a scheduled task every 10 minutes in regular hours):

  1. Intake: read data/live/catalysts.jsonl; every new positive high- or
     medium-materiality event becomes a signal, with its control slot drawn
     from a hash of the event id and appended to signals.jsonl before any
     sleeve acts on it.
  2. In session: fix each new signal's SHARED stop and target from the live
     price (once), then, for each sleeve:
       - settle orders the last runs left unfinished (the order ledger);
       - cancel and later re-send JARVIS's own entry orders unfilled after
         10 minutes;
       - stop / target / time-stop check on every held name;
       - enter every signal whose window is open for this sleeve, through the
         full DecisionEngine gate walk and the RiskManager's hard limits.
  3. Journal everything under data/paper/catalyst/, submitted or not.

`--execute` refuses unless `--hypothesis` names a PRE_REGISTERED entry in
hypothesis_registry.jsonl for this experiment: the rules are fixed before the
first paper order, not after the first result.

Not wired into the scheduler, deliberately: safety invariant 5 says the
scheduler may never reach order placement. Run it from its own task.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as dt
import importlib.util
import json
import os
import sys
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FEATURE_FAMILY = "catalyst_entry_timing"


def _apex_runner():
    """The APEX paper runner's helpers (regime, liquidity, journals)."""
    spec = importlib.util.spec_from_file_location("run_paper_apex", REPO / "scripts" / "run_paper_apex.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: Exit codes. The heartbeat is healthy only on EXIT_OK.
EXIT_OK = 0
EXIT_DEGRADED = 2      # refused, damaged input, an account or sleeve failed: see the log
EXIT_BUSY = 3          # another runner holds the lock; this run did nothing
EXIT_INFEASIBLE = 4    # monitoring ran, but no entry can pass the hard gates
EXIT_NOTES = {
    EXIT_DEGRADED: "degraded or refused; see the run log",
    EXIT_INFEASIBLE: "monitoring ran; entries cannot pass the hard gates under this policy",
}


def _append(path: Path, event: dict) -> None:
    """Append one journal event, durably. A torn last line left by a killed
    process is closed first, so this event is never glued onto it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torn = False
    if path.exists() and path.stat().st_size:
        with path.open("rb") as fh:
            fh.seek(-1, 2)
            torn = fh.read(1) != b"\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(("\n" if torn else "") + json.dumps(event, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _quote_diagnostic(quote, checked_at: dt.datetime) -> dict:
    """Separate venue age at receipt from local processing time."""
    if quote is None:
        return {"feed": "iex", "checked_at": checked_at.isoformat(), "missing": True}
    received = quote.provenance.retrieval_time
    event = quote.provenance.event_time
    trade = quote.last_trade_time
    return {
        "feed": "iex", "checked_at": checked_at.isoformat(), "received_at": received.isoformat(),
        "quote_at": event.isoformat(), "trade_at": trade.isoformat() if trade else None,
        "quote_age_at_receipt_s": (received - event).total_seconds(),
        "trade_age_at_receipt_s": (received - trade).total_seconds() if trade else None,
        "processing_s": (checked_at - received).total_seconds(),
        "bid": quote.bid, "ask": quote.ask, "last": quote.last_trade_price,
        "spread_bps": quote.spread_bps, "crossed": quote.is_crossed,
    }


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(value, indent=2, default=str))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _load_sleeve_state(root: Path) -> dict:
    """A sleeve's saved stops. Only a cache: every run rebuilds the rules from
    the order ledger, so a lost or damaged file cannot strand a position. A
    damaged file is copied aside once for inspection, never silently reused."""
    path = root / "paper_state.json"
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(state, dict) and isinstance(state.get("stops", {}), dict):
            return state
        raise ValueError("unexpected shape")
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        keep = root / "paper_state.damaged.json"
        if not keep.exists():
            with contextlib.suppress(OSError):
                keep.write_bytes(path.read_bytes())
        print("  saved sleeve state unreadable; stops rebuilt from the order ledger")
        return {}


def _resume_study(root: Path, now: dt.datetime, *, repair: bool = False) -> tuple[dict, dict]:
    """The saved experiment and its signals, or ({}, {}) before the first run.

    A crash between appending to signals.jsonl and rewriting signals.json
    leaves the checkpoint behind the journal. That is recovered by replaying
    the journal, and the replay is accepted only if the strict reader then
    reconciles it. Anything else raises: the runner never starts a new
    history over a damaged one.
    """
    from jarvis.apex.timing_coverage import read_study, replay_journal

    try:
        empty = not any(root.iterdir())
    except FileNotFoundError:
        empty = True
    if empty:
        return {}, {}
    errors = (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError)
    try:
        config, signals, _, _ = read_study(root, now)
        return config, signals
    except errors as first:
        # Only the crash case is repaired: a readable checkpoint that is behind
        # its journal. A missing checkpoint is not an interrupted write
        # (writes are atomic replaces), so it stays a refusal.
        if not (root / "signals.json").exists():
            raise
        try:
            candidate = replay_journal(root)
            config, signals, _, _ = read_study(root, now, signals=candidate)
        except errors:
            raise first from None
    print("recovered: signals checkpoint brought up to its journal")
    if repair:
        _write_json(root / "signals.json", signals)
    return config, signals


def _policy_digest(hard_policy) -> str:
    """Short fingerprint of the hard policy a decision ran under."""
    import hashlib

    return hashlib.sha256(hard_policy.model_dump_json().encode()).hexdigest()[:16]


def _events(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if not rows or any(not isinstance(row, dict) or not row.get("id") for row in rows):
        raise ValueError("Invalid catalyst log")
    return rows


def _last_bar(prices_root: Path, symbol: str) -> dt.date | None:
    """Date of the newest stored daily bar, or None when there is none."""
    from jarvis.storage.bars import BarRepository

    try:
        frame = BarRepository(prices_root).read(symbol, adjustment="split")
    except (OSError, ValueError, KeyError):
        return None
    if frame is None or frame.empty or "date" not in frame.columns:
        return None
    return dt.date.fromisoformat(str(frame["date"].iloc[-1])[:10])


def _apex_score(data_root: Path, symbol: str, now: dt.datetime, max_age: dt.timedelta) -> float | None:
    """The latest APEX scan's composite for `symbol`, or None when absent or stale."""
    state = _read_json(data_root / "live/apex_scan_state.json", {})
    try:
        as_of = dt.datetime.fromisoformat(str(state.get("as_of")))
    except ValueError:
        return None
    if as_of.tzinfo is None or not dt.timedelta(0) <= now - as_of <= max_age:
        return None
    value = (state.get("conviction") or {}).get(symbol)
    return float(value) if isinstance(value, int | float) else None


def check_registration(registry_path: Path, hypothesis_id: str | None) -> str | None:
    """None when execution may proceed, else why not."""
    from jarvis.research.hypothesis_registry import HypothesisRegistry

    if not hypothesis_id:
        return "--execute needs --hypothesis: register the experiment before the first paper order"
    found = HypothesisRegistry(registry_path).get(hypothesis_id)
    if found is None:
        return f"{hypothesis_id} is not in {registry_path.name}"
    if found.feature_family != FEATURE_FAMILY:
        return f"{hypothesis_id} is not the catalyst timing experiment ({found.feature_family})"
    if str(found.status) != "PRE_REGISTERED":
        return f"{hypothesis_id} is {found.status}; the experiment is over or was abandoned"
    return None


async def run(args) -> int:
    """One pass. An --execute pass holds the single-runner lock throughout:
    a second concurrent runner does nothing and says so (EXIT_BUSY)."""
    from jarvis.execution.runner_lock import RunnerBusy, exclusive_runner

    if not args.execute:
        return await _run(args)
    try:
        lock = exclusive_runner(args.data_root / "paper" / "catalyst.runner.lock")
        lock.__enter__()
    except RunnerBusy as exc:
        print(f"REFUSED: {exc}; this run did nothing")
        return EXIT_BUSY
    try:
        return await _run(args)
    finally:
        lock.__exit__(None, None, None)


async def _run(args) -> int:
    from jarvis.apex.catalyst_paper import (
        SLEEVES,
        STRATEGY_IDS,
        STRATEGY_VERSION,
        CatalystPolicy,
        bars_fresh,
        build_entry_proposal,
        count_sources,
        due_for_entry,
        entry_feasibility,
        evidence_for_review,
        fix_levels,
        intake,
        is_active,
        settle,
        size_signal,
        timely_trade,
    )
    from jarvis.apex.paper import build_exit_proposal, limit_order
    from jarvis.config import Settings
    from jarvis.core.clock import current_session, utc_now
    from jarvis.core.enums import MarketSession, OrderSide, StrategyState
    from jarvis.core.portfolio import with_reservations
    from jarvis.core.strategy import StrategyDefinition
    from jarvis.decision.assurance import DecisionAssuranceReviewer
    from jarvis.execution.engine import (
        DecisionEngine,
        ExecutionEngine,
        ExecutionMode,
        SubmissionRefused,
        paper_quantity,
        paper_waives_review,
    )
    from jarvis.execution.journal import ShadowJournal
    from jarvis.execution.order_ledger import UNKNOWN_GRACE, OrderLedger
    from jarvis.intelligence.regime import CYCLICAL, DEFENSIVE
    from jarvis.providers.broker.alpaca_paper import (
        AlpacaPaperBroker,
        alpaca_quotes,
    )
    from jarvis.providers.broker.earnings import load_calendar
    from jarvis.risk.breakers import RiskState
    from jarvis.risk.manager import RiskManager
    from jarvis.risk.policy import RiskPolicy

    apex = _apex_runner()
    if args.env_file:
        from dotenv import load_dotenv

        load_dotenv(args.env_file, override=False)
    settings = Settings()
    policy = CatalystPolicy()
    data_root: Path = args.data_root
    apex._rebind_data_root(data_root)
    prices_root = data_root / "historical"
    root = data_root / "paper" / "catalyst"
    now = utc_now()
    today = now.date()
    session = current_session(now)

    # Anything that makes a NEW entry unsafe or invalid turns entries off for
    # this run and is reported; it never stops the checks on positions the
    # experiment already holds (audit A52). `problems` makes the run non-zero.
    problems: list[str] = []
    entries_off: list[str] = []

    def degrade(why: str, *, entries: bool = True) -> None:
        print(f"{'REFUSED' if entries else 'WARNING'}: {why}")
        problems.append(why)
        if entries:
            entries_off.append(why)

    registered = True
    if args.execute:
        why = check_registration(REPO / "hypothesis_registry.jsonl", args.hypothesis)
        if why:
            registered = False
            degrade(f"{why}; no enrollment or entries, held positions still checked")

    # -- brokers --------------------------------------------------------------
    brokers: dict[str, AlpacaPaperBroker | None] = {}
    for sleeve in SLEEVES:
        try:
            brokers[sleeve] = AlpacaPaperBroker.from_settings(settings, sleeve)
        except Exception as exc:  # refusal or outage: never fatal to the other sleeve
            brokers[sleeve] = None
            if args.execute:
                # Both sleeves enter or neither: a one-sided entry breaks the pairing.
                degrade(f"{sleeve} paper account unavailable ({type(exc).__name__}); no entries in either sleeve")
            else:
                print(f"{sleeve}: no paper account ({type(exc).__name__}); planning without one")
    if (args.execute and None not in brokers.values()
            and brokers["alert"].account_id == brokers["control"].account_id):
        print("REFUSED: both sleeves reach the same paper account")
        return EXIT_DEGRADED

    # -- experiment record ----------------------------------------------------
    experiment_path = root / "experiment.json"
    study_ok = True
    try:
        experiment, signals = _resume_study(root, now, repair=args.execute)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError):
        # Preserve the damaged files for recovery. Held positions are still
        # checked from the order ledger, with no signal to size, restore or enter.
        degrade("inconsistent experiment records; intake and entries disabled")
        study_ok = False
        experiment, signals = {}, {}
    if study_ok and not experiment and args.execute and (not registered or None in brokers.values()):
        # Never start the clock, or fix the sizing base, without both accounts
        # and a live registration.
        degrade("the experiment cannot start without its registration and both paper accounts")
        study_ok = False
    if study_ok and not experiment:
        values = [b.portfolio().total_value for b in brokers.values() if b is not None]
        base = min(values) if values else Decimal(str(args.preview_value))
        experiment = {
            "start": now.isoformat(),
            "hypothesis": args.hypothesis,
            # Sizing base: the SMALLER account at the start, fixed for the
            # whole experiment so both sleeves size identically and no
            # sleeve's P&L feeds back into its own position sizes.
            "base_equity": str(base.quantize(Decimal("0.01"), ROUND_DOWN)),
            "policy": {k: str(v) for k, v in vars(policy).items()},
            "strategy_version": STRATEGY_VERSION,
        }
        if args.execute:
            _write_json(experiment_path, experiment)
            print(f"experiment started {experiment['start']} under {args.hypothesis}")
    elif study_ok and args.execute and experiment.get("hypothesis") != args.hypothesis:
        registered = False
        degrade(f"this experiment runs under {experiment.get('hypothesis')}, not {args.hypothesis}; "
                "no enrollment or entries, held positions still checked")
    start = dt.datetime.fromisoformat(experiment["start"]) if study_ok else now
    if args.since is not None:
        if args.execute:
            print("REFUSED: --since is for plan-only previews; the experiment's start is fixed")
            return EXIT_DEGRADED
        start = args.since
        print(f"preview: signals since {start.isoformat()}")
    base_equity = Decimal(experiment["base_equity"]) if study_ok else Decimal(0)

    # -- intake ---------------------------------------------------------------
    signals_path = root / "signals.json"
    log_path = root / "signals.jsonl"
    from jarvis.research.universe import liquid_names

    inputs_ok = study_ok
    events, tradable = [], set()
    if study_ok:
        try:
            tradable = set(liquid_names(data_root))
            if not tradable:
                raise ValueError("No liquid universe")
            events = _events(args.catalysts)
        except (OSError, ValueError, TypeError, KeyError):
            degrade("missing or damaged catalyst inputs; intake and entries disabled")
            inputs_ok = False
    # Enrollment (new signals, new shared levels) needs a live registration too.
    enroll = inputs_ok and registered
    fresh, suppressed = intake(events if enroll else [], signals, start=start, policy=policy,
                               universe=tradable, as_of=now)
    for s in fresh:
        signals[s["signal_id"]] = s
        print(f"new signal {s['symbol']} ({s['materiality']} {s['kind']}): alert session "
              f"{s['alert_session']}, control slot {s['control_slot']}")
    for s in suppressed:
        # Kept, so it is logged once and never becomes a signal later: its
        # moment has passed by the time the reason for suppressing it clears.
        signals[s["signal_id"]] = {**s, "status": {"alert": "SUPPRESSED", "control": "SUPPRESSED"}}
        print(f"suppressed {s['symbol']}: {s['reason']}")
    if args.execute:
        for s in fresh:
            _append(log_path, {"event": "intake", "at": now.isoformat(), **s})
        for s in suppressed:
            _append(log_path, {"event": "suppressed", "at": now.isoformat(), **s})
        if fresh or suppressed:
            _write_json(signals_path, signals)

    def log(event: str, signal: dict, **extra) -> None:
        if args.execute:
            _append(log_path, {"event": event, "at": utc_now().isoformat(),
                               "signal_id": signal["signal_id"], "symbol": signal["symbol"], **extra})

    active = [s for s in signals.values() if is_active(s)]
    print(f"{len(active)} active signal(s); sizing base ${base_equity}, "
          f"{policy.risk_per_trade:.1%} risk x (0.5 + conviction), cap {policy.max_position_fraction:.0%}")
    # The policy this run's RiskManager will apply, and whether ANY entry can
    # pass it. Reported every run, in and out of session, so a structurally
    # blocked experiment never looks like a healthy, quiet one (audit A15/A03).
    hard_policy = RiskPolicy.load()
    risk_state = RiskState.load_default()
    digest = _policy_digest(hard_policy)
    infeasible = entry_feasibility(policy, hard_policy, risk_state, now)
    args.infeasible = infeasible
    for why in infeasible:
        print(f"INFEASIBLE: {why}")

    def outcome_code() -> int:
        if problems:
            return EXIT_DEGRADED
        return EXIT_INFEASIBLE if infeasible else EXIT_OK

    if session is not MarketSession.REGULAR:
        print(f"market session is {session}; paper orders are regular-hours only")
        return outcome_code()

    def quotes(symbols):
        return alpaca_quotes(sorted(set(symbols)), settings)

    def record_gap(signal, sleeve, stage, quote, checked_at):
        if args.execute:
            try:
                _append(root / "quote_gaps.jsonl", {
                    "signal_id": signal["signal_id"], "symbol": signal["symbol"],
                    "sleeve": sleeve, "stage": stage, **_quote_diagnostic(quote, checked_at),
                })
            except OSError:
                print("WARNING: quote diagnostic unavailable, continuing position checks")

    # -- shared levels, once per signal ---------------------------------------
    from jarvis.apex.datafeed import price_metrics

    for s in active if enroll else []:
        if s.get("levels") or not due_for_entry(s, "alert", utc_now(), policy):
            continue
        last_bar = _last_bar(prices_root, s["symbol"])
        if not bars_fresh(last_bar, today, policy):
            # Stale data never sets a stop (invariant 10). The signal waits;
            # if its window closes first, it is logged as skipped.
            print(f"  {s['symbol']}: daily bars end {last_bar}; too stale to set a stop, waits")
            continue
        try:
            vol = price_metrics(s["symbol"], prices_dir=prices_root / "daily",
                                sessions={last_bar}).get("volatility")
        except Exception as exc:
            print(f"  {s['symbol']}: no volatility ({type(exc).__name__}); waits")
            continue
        quote = quotes([s["symbol"]]).get(s["symbol"])
        fixed_at = utc_now()
        if not timely_trade(quote, s["symbol"], fixed_at):
            record_gap(s, "shared", "reference", quote, fixed_at)
            print(f"  {s['symbol']}: no current dated trade; levels wait")
            continue
        levels = fix_levels(s, quote.last_trade_price, vol, fixed_at, policy)
        if levels:
            levels.update(price_at=quote.last_trade_time.isoformat(),
                          received_at=quote.provenance.retrieval_time.isoformat(),
                          source=quote.provenance.provider.value, last_bar=last_bar.isoformat())
            s["levels"] = levels
            s["sources"] = count_sources(events, s, until=fixed_at, policy=policy)
            size_signal(s, apex_score=_apex_score(data_root, s["symbol"], fixed_at, policy.apex_max_age),
                        base_equity=base_equity, policy=policy)
            log("levels", s, **levels)
            if args.execute:
                _write_json(signals_path, signals)
            print(f"  {s['symbol']}: shared stop {levels['stop']}, target {levels['target']} "
                  f"from {levels['reference_price']}; conviction {levels['conviction']} "
                  f"{levels['conviction_parts']} -> {levels['shares']} shares in each sleeve")

    calendar = load_calendar()
    regime_symbols = ["SPY", "QQQ", "IWM", *DEFENSIVE, *CYCLICAL]
    regime = None
    if inputs_ok:
        try:
            regime = apex.classify_regime(prices_root, today, quotes(regime_symbols))
            print(f"regime: {regime.label}, as of {regime.provenance.event_time:%H:%M:%S} UTC")
        except Exception as exc:  # entries need it; exits do not
            degrade(f"regime unavailable ({type(exc).__name__}); no entries this run")

    async def sleeve_pass(sleeve: str) -> None:
        """Reconcile, protect and (if allowed) enter in one paper account.

        Ownership comes from the order ledger's confirmed fills, per signal,
        never from symbol membership: the experiment manages exactly the
        shares it bought, and leaves anything else in the account alone.
        """
        nonlocal regime
        broker = brokers[sleeve]
        if args.execute and broker is None:
            print("  UNMONITORED: no verified paper account; its positions get no stop check this run")
            return
        sleeve_root = root / sleeve
        state = _load_sleeve_state(sleeve_root)
        stops: dict = state.setdefault("stops", {})
        sleeve_off = list(entries_off)
        if broker is not None:
            portfolio = broker.portfolio().model_copy(update={"account_number": broker.account_id})
            open_legs = broker.open_order_legs()
        else:
            portfolio = apex._notional_portfolio(Decimal(str(args.preview_value)))
            open_legs = []
        held_qty = {p.symbol: p.quantity for p in portfolio.positions}
        sellable = {p.symbol: min(p.quantity, p.shares_available_for_sells
                                  if p.shares_available_for_sells is not None else p.quantity)
                    for p in portfolio.positions}

        ledger = OrderLedger(sleeve_root)
        journal = ShadowJournal(sleeve_root / "journal")
        executor = ExecutionEngine(
            ExecutionMode.PAPER if args.execute else ExecutionMode.SHADOW,
            entry_store=sleeve_root / "entry-intents.sqlite3",
            journal=journal.record_decision,
        )
        if broker is not None and args.execute:
            unresolved = ledger.reconcile(broker)
            if unresolved:
                # Not a healthy run: an order's fate is unknown (a lost reply,
                # a crash after reserving, or a broker order that differs).
                sleeve_off.append(f"{len(unresolved)} order(s) unresolved at the broker")
                degrade(f"{sleeve}: {len(unresolved)} order(s) unresolved at the broker "
                        f"({', '.join(o.state for o in unresolved)}); no entries until reconciled",
                        entries=False)
            # A crash or timeout between the durable entry reservation and its
            # acknowledgement leaves a PENDING row that freezes entries. Settle
            # it from the broker's record, never from one empty lookup.
            stuck = executor.entries.resolve(broker.account_id, broker.order_detail, utc_now(), UNKNOWN_GRACE)
            if stuck:
                sleeve_off.append(f"{stuck} entry reservation(s) unresolved")
                degrade(f"{sleeve}: {stuck} entry reservation(s) not yet found at the broker; "
                        "no entries until resolved", entries=False)

        # Cancel this experiment's own resting orders unfilled for 10 minutes
        # (entries are retried; a latched exit is re-sent at a fresh price).
        # Orders not in this sleeve's ledger are never touched.
        if broker is not None and args.execute:
            ours = set(ledger.orders())
            cutoff = utc_now() - dt.timedelta(minutes=apex.REPRICE_AFTER_MINUTES)
            cancelled = False
            for leg in open_legs:
                ref, placed = str(leg.get("client_order_id") or ""), leg.get("place_time")
                if ref not in ours or not placed:
                    continue
                if dt.datetime.fromtimestamp(int(placed) / 1000, tz=dt.UTC) > cutoff:
                    continue
                try:
                    broker.cancel(ref)
                    cancelled = True
                    print(f"  cancelled stale {leg.get('side')} {leg.get('symbol')}")
                except Exception as exc:  # pragma: no cover - network dependent
                    print(f"  could not cancel {leg.get('symbol')}: {type(exc).__name__}")
            if cancelled:
                open_legs = broker.open_order_legs()

        def resting(side: str) -> set[str]:
            return {str(leg.get("symbol") or "").upper() for leg in open_legs
                    if str(leg.get("side", "")).upper() == side}

        pending_buys = resting("BUY") | {o.symbol for o in ledger.pending("BUY")}
        pending_sells = resting("SELL") | {o.symbol for o in ledger.pending("SELL")}
        all_books = ledger.books()
        books = {sid: b for sid, b in all_books.items() if sid}
        if "" in all_books and not all_books[""].flat:
            degrade(f"{sleeve}: orders without a signal id are open or filled; reconcile by hand")
            sleeve_off.append("unattributed orders")
        print(f"account ${portfolio.total_value:,.2f}, cash ${portfolio.cash:,.2f}, "
              f"held {dict(sorted(held_qty.items())) or 'none'}, pending buys {sorted(pending_buys) or 'none'}")

        # Ownership: the account against this experiment's confirmed fills.
        owned_by_symbol: dict[str, Decimal] = {}
        for b in books.values():
            owned_by_symbol[b.symbol] = owned_by_symbol.get(b.symbol, Decimal(0)) + Decimal(str(b.owned))
        for symbol in sorted(set(held_qty) | {s for s, q in owned_by_symbol.items() if q}):
            have, ours_qty = held_qty.get(symbol, Decimal(0)), owned_by_symbol.get(symbol, Decimal(0))
            if have > ours_qty:
                print(f"  {symbol}: {have} held, {ours_qty} opened by this experiment; "
                      f"the other {have - ours_qty} are not managed here")
            elif have < ours_qty:
                degrade(f"{sleeve} {symbol}: fills say {ours_qty} owned but the account holds {have}; "
                        "exits capped at the account's shares, entries held")
                sleeve_off.append(f"{symbol} shortfall")

        # Lifecycle, per signal, from its own orders and fills.
        for s in signals.values():
            sid, symbol = s["signal_id"], s["symbol"]
            current = s["status"].get(sleeve)
            if current not in ("PENDING", "SENT", "HELD"):
                continue
            book = books.get(sid)
            if current == "PENDING" and book is not None and book.entry_attempted:
                # The SENT record was lost (crash, torn journal line); the
                # order ledger proves an entry left. Restore it, never resend.
                s["status"][sleeve] = current = "SENT"
                log("status", s, sleeve=sleeve, state="SENT", recovered="order ledger")
                print(f"  {symbol}: {sleeve} -> SENT (recovered from the order ledger)")
            if book is None and current in ("SENT", "HELD") and held_qty.get(symbol):
                degrade(f"{sleeve} {symbol}: signal is {current} but no order of it is in the ledger; "
                        "left as is until reconciled by hand")
                sleeve_off.append(f"{symbol} unreconciled")
                continue
            if book is not None and book.working_sell:
                continue  # an exit is working; settle when it finishes
            new = settle(s, sleeve, held=bool(book and book.owned > 0),
                         pending_buy=bool(book and book.working_buy > 0), now=utc_now(), policy=policy)
            if new:
                log("status", s, sleeve=sleeve, state=new)
                print(f"  {symbol}: {sleeve} -> {new}")

        decisions = DecisionEngine(
            RiskManager(hard_policy, risk_state, live_capital_limit=portfolio.total_value),
            reviewer=DecisionAssuranceReviewer(hard_policy),
        )
        strategy_id = STRATEGY_IDS[sleeve]

        async def submit(outcome, intent, measurement, broker=broker, ledger=ledger, executor=executor) -> bool:
            if not args.execute:
                print(f"    plan only: would send {intent.side} {intent.quantity} {intent.symbol} @ {intent.limit_price}")
                return False
            cid = broker.order_payload(intent)["client_order_id"]
            ledger.reserve(cid, intent.symbol, "BUY" if intent.side is OrderSide.BUY else "SELL",
                           float(intent.quantity), float(intent.limit_price), reason=str(intent.reason or ""),
                           measurement={**measurement, "policy_digest": digest})
            try:
                await executor.submit(outcome, intent, broker.send)
            except SubmissionRefused as exc:
                ledger.mark(cid, "NOT_SENT", note=f"refused: {exc}"[:200])
                print(f"    refused: {exc}")
                return False
            except Exception as exc:
                # May have reached the broker. Never retried: the next run
                # reconciles it, and entries in this sleeve stop now.
                ledger.mark(cid, "UNKNOWN", note=f"send raised {type(exc).__name__}")
                sleeve_off.append("a send outcome is unknown")
                degrade(f"{sleeve} {intent.side} {intent.symbol}: send outcome unknown "
                        f"({type(exc).__name__}); reconciled next run, never resent", entries=False)
                return False
            ledger.mark(cid, "SUBMITTED")
            print(f"    SENT {intent.side} {intent.quantity} {intent.symbol} @ {intent.limit_price}")
            return True

        # The rule protecting each owned position: from the entry's own ledger
        # record (independent of signals.json and paper_state.json), else from
        # the signal's shared levels. A saved stop whose signal owns nothing is
        # stale (an unfilled or finished entry) and is dropped (audit A54).
        rules: dict[str, dict] = {}
        for sid, book in books.items():
            if book.owned <= 0:
                continue
            levels = (signals.get(sid) or {}).get("levels")
            rule = book.rule or (levels and {"stop": levels["stop"], "target": levels["target"],
                                             "time_stop": signals[sid]["time_stop"], "signal_id": sid})
            if not rule:
                degrade(f"{sleeve} {book.symbol}: {book.owned} shares owned with no recoverable stop; "
                        "protect by hand")
                continue
            rules[sid] = rule
        for symbol, rule in list(stops.items()):
            if rule.get("signal_id") not in rules:
                print(f"  {symbol}: saved stop of {rule.get('signal_id')} owns no shares; dropped")
        stops.clear()
        stops.update({books[sid].symbol: rule for sid, rule in rules.items()})

        print("stop check")
        for sid, rule in sorted(rules.items(), key=lambda kv: books[kv[0]].symbol):
            book = books[sid]
            symbol = book.symbol
            if book.working_sell or symbol in resting("SELL"):
                print(f"  {symbol}: exit order working")
                continue
            can_sell = min(Decimal(str(book.owned)), sellable.get(symbol, Decimal(0)))
            quote = quotes([symbol]).get(symbol)
            if quote is None or quote.effective_price is None:
                degrade(f"{sleeve} {symbol}: no quote; stop, target and time stop unchecked", entries=False)
                continue
            price = quote.effective_price
            # An exit, once triggered, stays due until the position is flat:
            # a rebound must not cancel a stop that already fired (audit A55).
            trigger = book.exit_reason or (
                "stop hit" if price <= Decimal(rule["stop"])
                else "target hit" if price >= Decimal(rule["target"])
                else "time stop" if utc_now() >= dt.datetime.fromisoformat(rule["time_stop"]) else None)
            print(f"  {symbol}: {book.owned} owned, {price} vs stop {rule['stop']} / target {rule['target']}"
                  + (f" -> {trigger}" + (" (latched)" if book.exit_reason else "") if trigger else " ok"))
            if not trigger:
                continue
            proposal = build_exit_proposal(symbol, price, trigger, utc_now(), strategy_id=strategy_id)
            outcome = decisions.evaluate_exit(proposal, portfolio, quote, now=utc_now())
            # Never more than the experiment owns or the account will release.
            qty = min(outcome.final_quantity or Decimal("0"), can_sell).to_integral_value(rounding=ROUND_DOWN)
            if qty <= 0 or outcome.blockers:
                degrade(f"{sleeve} {symbol}: exit due ({trigger}) but held: "
                        f"{list(outcome.blockers) or 'zero sellable quantity'}", entries=False)
                continue
            intent = limit_order(symbol, OrderSide.SELL, qty, bid=quote.bid, ask=quote.ask,
                                 last=price, collar=policy.collar, client_ref_id=outcome.client_ref_id,
                                 reason=f"exit: {trigger}", strategy_id=strategy_id)
            # Submission is an attempt. The rule stays until fills make it flat.
            await submit(outcome, intent, {
                "signal_id": sid, "sleeve": sleeve, "trigger": trigger,
                "bid": quote.bid, "ask": quote.ask, "quote_at": quote.provenance.event_time,
            })
        if args.execute:
            _write_json(sleeve_root / "paper_state.json", state)

        # Entries.
        due = [s for s in signals.values() if enroll and due_for_entry(s, sleeve, utc_now(), policy)]
        print(f"entries: {len(due)} due")
        if sleeve_off and due:
            print(f"  HELD: no new entries this run ({'; '.join(dict.fromkeys(sleeve_off))})")
            due = []
        if (sleeve_root / apex.PAUSE_FILE).exists() and due:
            print("  PAUSED: no new entries (see PAUSED.json)")
            due = []
        strategy = StrategyDefinition(
            strategy_id=strategy_id, version=STRATEGY_VERSION,
            name=f"Catalyst timing ({sleeve}, paper)", state=StrategyState.SHADOW,
            capital_limit_usd=portfolio.total_value, max_positions=policy.max_positions,
        )
        # Capacity already spoken for: resting buys at their limit, plus ledger
        # buys the broker is not (yet) listing. Entry gates see the book WITH them.
        reserved: list[tuple[str, Decimal, Decimal]] = []
        if broker is not None and due:
            seen_cids: set[str] = set()
            for leg in open_legs:
                seen_cids.add(str(leg.get("client_order_id") or ""))
                if str(leg.get("side", "")).upper() != "BUY":
                    continue
                left = Decimal(str(leg.get("total_quantity") or 0)) - Decimal(str(leg.get("filled_quantity") or 0))
                if left > 0 and leg.get("limit_price"):
                    reserved.append((str(leg["symbol"]), left, Decimal(str(leg["limit_price"]))))
            for o in ledger.pending("BUY"):
                if o.client_order_id not in seen_cids and o.unfilled > 0 and o.limit_price:
                    reserved.append((o.symbol, Decimal(str(o.unfilled)), Decimal(str(o.limit_price))))
        for s in due:
            symbol = s["symbol"]
            if sleeve_off:  # a send outcome became unknown during this pass
                print(f"  HELD: remaining entries stop ({sleeve_off[-1]})")
                break
            if symbol in held_qty or symbol in pending_buys or symbol in pending_sells:
                print(f"  {symbol}: already held or pending in {sleeve}")
                continue
            quote = quotes([symbol]).get(symbol)
            checked_at = utc_now()
            if not due_for_entry(s, sleeve, checked_at, policy):
                continue
            if not timely_trade(quote, symbol, checked_at):
                record_gap(s, sleeve, "entry", quote, checked_at)
                print(f"  {symbol}: no current dated trade; retried next run")
                continue
            proposal, why = build_entry_proposal(s, sleeve, price=quote.effective_price,
                                                 regime=regime.label, now=utc_now(), policy=policy)
            if proposal is None:
                print(f"  {symbol}: {why}")
                if "no shared stop" not in why and args.execute:
                    s["status"][sleeve] = f"SKIPPED: {why}"
                    log("status", s, sleeve=sleeve, state=s["status"][sleeve])
                continue
            # The shared share count, fixed when the levels were set. The risk
            # manager below may cut it (sector, industry, cluster, exposure
            # limits); nothing here can raise it.
            size = Decimal(int(s["levels"].get("shares") or 0))
            review_ok, review_warnings = False, ("no paper broker",)
            if broker is not None and size > 0:
                review_ok, review_warnings = broker.preview(limit_order(
                    symbol, OrderSide.BUY, size, bid=quote.bid, ask=quote.ask,
                    last=quote.effective_price, collar=policy.collar,
                    client_ref_id=proposal.proposal_id, reason="preview", strategy_id=strategy_id))
            elif size <= 0:
                review_warnings = ("conviction sizing gives zero whole shares (stop too wide or price too high)",)
            # Do disk reads and regime refresh before starting the final quote clock.
            volume = apex.avg_dollar_volume(prices_root, symbol)
            evidence = evidence_for_review(s, events, utc_now())
            if (utc_now() - regime.provenance.event_time).total_seconds() > 10:
                regime = apex.classify_regime(prices_root, today, quotes(regime_symbols))
            quote = quotes([symbol]).get(symbol)
            checked_at = utc_now()
            if not due_for_entry(s, sleeve, checked_at, policy):
                continue
            if not timely_trade(quote, symbol, checked_at):
                record_gap(s, sleeve, "review", quote, checked_at)
                continue
            if not Decimal(s["levels"]["stop"]) < quote.effective_price < Decimal(s["levels"]["target"]):
                print(f"  {symbol}: crossed a shared level during review, entry withheld")
                continue
            outcome = decisions.evaluate_entry(
                proposal, strategy, with_reservations(portfolio, reserved), regime, quote, risk_state,
                avg_dollar_volume=volume,
                broker_review_ok=review_ok, broker_review_warnings=review_warnings,
                events=evidence,
                earnings_calendar=calendar, now=utc_now(),
            )
            if outcome.review is not None and outcome.review.critical_findings:
                print("    review: " + "; ".join(str(f) for f in outcome.review.critical_findings)
                      + (" (waived for paper)" if paper_waives_review(outcome.review) else ""))
            qty = min(paper_quantity(outcome), size).to_integral_value(rounding=ROUND_DOWN)
            print(f"  {symbol}: risk-approved {paper_quantity(outcome)}, conviction-sized {size} -> {qty}  "
                  f"{outcome.blockers or 'cleared'}")
            if qty <= 0:
                if args.execute:
                    # Name the rule that refused, not just the stage, so a
                    # structural block is visible in the record (audit A15).
                    risk = outcome.risk_decision
                    apex._log_refusal(sleeve_root, {"ts": utc_now().isoformat(), "sleeve": sleeve,
                                                    "signal_id": s["signal_id"], "symbol": symbol,
                                                    "quote": _quote_diagnostic(quote, checked_at),
                                                    "blockers": list(outcome.blockers),
                                                    "risk_reasons": list(risk.reasons) if risk else [],
                                                    "failed_stages": [
                                                        f"{r.stage}: {r.reason}"[:300]
                                                        for r in outcome.ledger.results if not r.passed],
                                                    "policy_digest": digest})
                continue
            intent = limit_order(symbol, OrderSide.BUY, qty, bid=quote.bid, ask=quote.ask,
                                 last=quote.effective_price, collar=policy.collar,
                                 client_ref_id=outcome.client_ref_id,
                                 reason=f"entry: catalyst {sleeve}", strategy_id=strategy_id)
            checked_at = utc_now()
            if not due_for_entry(s, sleeve, checked_at, policy):
                continue
            if not timely_trade(quote, symbol, checked_at):
                record_gap(s, sleeve, "submission_check", quote, checked_at)
                continue
            # The stop, target and time stop travel with the order in the
            # append-only ledger, so the position stays protected even if
            # signals.json and paper_state.json are both lost.
            rule = {"stop": s["levels"]["stop"], "target": s["levels"]["target"],
                    "time_stop": s["time_stop"], "signal_id": s["signal_id"]}
            if await submit(outcome, intent, {
                "signal_id": s["signal_id"], "sleeve": sleeve,
                "bid": quote.bid, "ask": quote.ask, "quote_at": quote.provenance.event_time,
                "stop": rule["stop"], "target": rule["target"], "time_stop": rule["time_stop"],
            }):
                reserved.append((symbol, qty, intent.limit_price))
                s["status"][sleeve] = "SENT"
                stops[symbol] = rule
                log("status", s, sleeve=sleeve, state="SENT", limit=str(intent.limit_price), qty=str(qty))
                if args.execute:
                    _write_json(sleeve_root / "paper_state.json", state)
                    _write_json(signals_path, signals)
        if args.execute:
            _write_json(sleeve_root / "paper_state.json", state)

    for sleeve in SLEEVES:
        print(f"\n== {sleeve} ==")
        try:
            await sleeve_pass(sleeve)
        except Exception as exc:
            # One account's failure must not take the other's checks with it.
            # Entries in later sleeves stop too, so the pairing is not skewed.
            degrade(f"{sleeve} pass failed ({type(exc).__name__}: {str(exc)[:160]})")

    if args.execute and study_ok:
        _write_json(signals_path, signals)
    print("\ndone" if args.execute else "\nplan only; nothing sent")
    return outcome_code()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--execute", action="store_true",
                        help="send orders to the two Alpaca PAPER accounts (default: plan only)")
    parser.add_argument("--hypothesis", default=None,
                        help="the PRE_REGISTERED hypothesis id this experiment runs under")
    parser.add_argument("--data-root", type=Path, default=REPO / "data")
    parser.add_argument("--catalysts", type=Path, default=None,
                        help="catalyst log (default: <data-root>/live/catalysts.jsonl)")
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--since", type=lambda s: dt.datetime.fromisoformat(s).astimezone(dt.UTC),
                        default=None, help="plan only: preview signals since this ISO time")
    parser.add_argument("--preview-value", type=float, default=10_000,
                        help="notional book for a plan-only run without paper accounts")
    args = parser.parse_args()
    args.catalysts = args.catalysts or args.data_root / "live" / "catalysts.jsonl"
    os.environ.setdefault("JARVIS_DATA_ROOT", str(args.data_root))
    from jarvis.heartbeat import beat

    try:
        code = asyncio.run(run(args))
    except BaseException as exc:
        if args.execute:
            beat("paper_catalyst", ok=False, note=f"{type(exc).__name__}: {exc}")
        raise
    # A refused concurrent launch did nothing; the run holding the lock beats.
    # An infeasible design is NOT healthy: the job runs but can never trade.
    if args.execute and code != EXIT_BUSY:
        note = f"exit {code}" + (f": {EXIT_NOTES[code]}" if code in EXIT_NOTES else "")
        if code == EXIT_INFEASIBLE and getattr(args, "infeasible", None):
            note += f" ({'; '.join(args.infeasible)})"
        beat("paper_catalyst", ok=code == EXIT_OK, note=note[:500])
    return code


if __name__ == "__main__":
    raise SystemExit(main())
