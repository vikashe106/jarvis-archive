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


def _append(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, default=str) + "\n")


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _events(path: Path) -> list[dict]:
    out = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return out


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
    if as_of.tzinfo is None or now - as_of > max_age:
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
    from jarvis.apex.catalyst_paper import (
        SLEEVES,
        STRATEGY_IDS,
        STRATEGY_VERSION,
        CatalystPolicy,
        bars_fresh,
        build_entry_proposal,
        count_sources,
        due_for_entry,
        fix_levels,
        intake,
        is_active,
        settle,
        size_signal,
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
    from jarvis.execution.order_ledger import OrderLedger
    from jarvis.intelligence.regime import CYCLICAL, DEFENSIVE
    from jarvis.providers.broker.alpaca_paper import (
        AlpacaPaperBroker,
        PaperAccountRefused,
        alpaca_quotes,
    )
    from jarvis.providers.broker.earnings import load_calendar
    from jarvis.risk.breakers import RiskState
    from jarvis.risk.manager import RiskManager
    from jarvis.risk.policy import load_paper_policy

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

    if args.execute:
        why = check_registration(REPO / "hypothesis_registry.jsonl", args.hypothesis)
        if why:
            print(f"REFUSED: {why}")
            return 2

    # -- brokers --------------------------------------------------------------
    brokers: dict[str, AlpacaPaperBroker | None] = {}
    for sleeve in SLEEVES:
        try:
            brokers[sleeve] = AlpacaPaperBroker.from_settings(settings, sleeve)
        except PaperAccountRefused as exc:
            if args.execute:
                print(f"REFUSED: {sleeve}: {exc}")
                return 2
            print(f"{sleeve}: no paper account ({exc}); planning without one")
            brokers[sleeve] = None
    if args.execute and brokers["alert"].account_id == brokers["control"].account_id:
        print("REFUSED: both sleeves reach the same paper account")
        return 2

    # -- experiment record ----------------------------------------------------
    experiment_path = root / "experiment.json"
    experiment = _read_json(experiment_path, {})
    if not experiment:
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
    elif args.execute and experiment.get("hypothesis") != args.hypothesis:
        print(f"REFUSED: this experiment runs under {experiment.get('hypothesis')}, not {args.hypothesis}")
        return 2
    start = dt.datetime.fromisoformat(experiment["start"])
    if args.since is not None:
        if args.execute:
            print("REFUSED: --since is for plan-only previews; the experiment's start is fixed")
            return 2
        start = args.since
        print(f"preview: signals since {start.isoformat()}")
    base_equity = Decimal(experiment["base_equity"])

    # -- intake ---------------------------------------------------------------
    signals_path = root / "signals.json"
    log_path = root / "signals.jsonl"
    signals: dict[str, dict] = _read_json(signals_path, {})
    from jarvis.research.universe import liquid_names

    tradable = set(liquid_names(data_root))
    if not tradable:
        print("REFUSED: no liquid-universe snapshot; nothing is tradable")
        return 2
    events = list(_events(args.catalysts))
    fresh, suppressed = intake(events, signals, start=start, policy=policy,
                               universe=tradable)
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
    if session is not MarketSession.REGULAR:
        print(f"market session is {session}; paper orders are regular-hours only")
        return 0

    def quotes(symbols):
        return alpaca_quotes(sorted(set(symbols)), settings)

    # -- shared levels, once per signal ---------------------------------------
    from jarvis.apex.datafeed import price_metrics

    for s in active:
        if s.get("levels") or not (due_for_entry(s, "alert", now, policy)
                                   or due_for_entry(s, "control", now, policy)):
            continue
        quote = quotes([s["symbol"]]).get(s["symbol"])
        last_bar = _last_bar(prices_root, s["symbol"])
        if not bars_fresh(last_bar, today, policy):
            # Stale data never sets a stop (invariant 10). The signal waits;
            # if its window closes first, it is logged as skipped.
            print(f"  {s['symbol']}: daily bars end {last_bar}; too stale to set a stop, waits")
            continue
        try:
            vol = price_metrics(s["symbol"]).get("volatility")
        except Exception as exc:
            print(f"  {s['symbol']}: no volatility ({type(exc).__name__}); waits")
            continue
        if quote is None or quote.effective_price is None:
            print(f"  {s['symbol']}: no quote; levels wait")
            continue
        levels = fix_levels(s, quote.effective_price, vol, now, policy)
        if levels:
            s["levels"] = levels
            s["sources"] = count_sources(events, s, until=now, policy=policy)
            size_signal(s, apex_score=_apex_score(data_root, s["symbol"], now, policy.apex_max_age),
                        base_equity=base_equity, policy=policy)
            log("levels", s, **levels)
            print(f"  {s['symbol']}: shared stop {levels['stop']}, target {levels['target']} "
                  f"from {levels['reference_price']}; conviction {levels['conviction']} "
                  f"{levels['conviction_parts']} -> {levels['shares']} shares in each sleeve")

    # Paper only: the operator's overrides in config/risk_policy_paper.yaml,
    # limited to PAPER_OVERRIDABLE. Live order paths load RiskPolicy directly.
    hard_policy, overrides = load_paper_policy()
    for name, value in overrides.items():
        print(f"paper policy override: {name} = {value} (live keeps risk_policy.yaml)")
    risk_state = RiskState.load_default()
    calendar = load_calendar()
    regime_symbols = ["SPY", "QQQ", "IWM", *DEFENSIVE, *CYCLICAL]
    regime = apex.classify_regime(prices_root, today, quotes(regime_symbols))
    print(f"regime: {regime.label}, as of {regime.provenance.event_time:%H:%M:%S} UTC")

    for sleeve in SLEEVES:
        print(f"\n== {sleeve} ==")
        broker = brokers[sleeve]
        sleeve_root = root / sleeve
        state = apex._load_state(sleeve_root)
        stops: dict = state.setdefault("stops", {})
        if broker is not None:
            portfolio = broker.portfolio().model_copy(update={"account_number": broker.account_id})
            pending_buys, pending_sells = broker.pending_symbols("BUY"), broker.pending_symbols("SELL")
        else:
            portfolio = apex._notional_portfolio(Decimal(str(args.preview_value)))
            pending_buys, pending_sells = set(), set()
        held = {p.symbol for p in portfolio.positions}

        ledger = OrderLedger(sleeve_root)
        unresolved = ledger.reconcile(broker) if (broker is not None and args.execute) else []
        pending_buys |= {o.symbol for o in ledger.pending("BUY")}
        print(f"account ${portfolio.total_value:,.2f}, cash ${portfolio.cash:,.2f}, held {sorted(held) or 'none'}, "
              f"pending buys {sorted(pending_buys) or 'none'}")

        # Reprice: cancel JARVIS's own orders unfilled for 10 minutes.
        if broker is not None and args.execute:
            cutoff = utc_now() - dt.timedelta(minutes=apex.REPRICE_AFTER_MINUTES)
            for leg in broker.open_order_legs():
                ref, placed = str(leg.get("client_order_id") or ""), leg.get("place_time")
                if not ref.startswith("jarvis-") or not placed:
                    continue
                if dt.datetime.fromtimestamp(int(placed) / 1000, tz=dt.UTC) > cutoff:
                    continue
                try:
                    broker.cancel(ref)
                    print(f"  cancelled stale {leg.get('side')} {leg.get('symbol')}")
                except Exception as exc:  # pragma: no cover - network dependent
                    print(f"  could not cancel {leg.get('symbol')}: {type(exc).__name__}")
            pending_buys = broker.pending_symbols("BUY") | {o.symbol for o in ledger.pending("BUY")}
            pending_sells = broker.pending_symbols("SELL")

        # Advance each signal's state for this sleeve from the account.
        for s in signals.values():
            if s["status"].get(sleeve) not in ("PENDING", "SENT", "HELD"):
                continue
            new = settle(s, sleeve, held=s["symbol"] in held, pending_buy=s["symbol"] in pending_buys,
                         now=utc_now(), policy=policy)
            if new:
                log("status", s, sleeve=sleeve, state=new)
                print(f"  {s['symbol']}: {sleeve} -> {new}")

        decisions = DecisionEngine(
            RiskManager(hard_policy, risk_state, live_capital_limit=portfolio.total_value),
            reviewer=DecisionAssuranceReviewer(hard_policy),
        )
        journal = ShadowJournal(sleeve_root / "journal")
        executor = ExecutionEngine(
            ExecutionMode.PAPER if args.execute else ExecutionMode.SHADOW,
            entry_store=sleeve_root / "entry-intents.sqlite3",
            journal=journal.record_decision,
        )
        strategy_id = STRATEGY_IDS[sleeve]

        async def submit(outcome, intent, broker=broker, ledger=ledger, executor=executor) -> bool:
            if not args.execute:
                print(f"    plan only: would send {intent.side} {intent.quantity} {intent.symbol} @ {intent.limit_price}")
                return False
            cid = broker.order_payload(intent)["client_order_id"]
            ledger.reserve(cid, intent.symbol, "BUY" if intent.side is OrderSide.BUY else "SELL",
                           float(intent.quantity), float(intent.limit_price), reason=str(intent.reason or ""))
            try:
                await executor.submit(outcome, intent, broker.send)
            except SubmissionRefused as exc:
                ledger.mark(cid, "NOT_SENT", note=f"refused: {exc}"[:200])
                print(f"    refused: {exc}")
                return False
            except Exception as exc:
                ledger.mark(cid, "UNKNOWN", note=f"send raised {type(exc).__name__}")
                raise
            ledger.mark(cid, "SUBMITTED")
            print(f"    SENT {intent.side} {intent.quantity} {intent.symbol} @ {intent.limit_price}")
            return True

        # Every held position JARVIS opened keeps a stop; restore a lost one
        # from the signal's shared levels.
        for symbol in sorted(held - set(stops) - pending_sells):
            owner = next((s for s in signals.values() if s["symbol"] == symbol
                          and s["status"].get(sleeve) in ("SENT", "HELD") and s.get("levels")), None)
            if owner is None:
                print(f"  {symbol}: held but not opened by this experiment; left alone")
                continue
            stops[symbol] = {"stop": owner["levels"]["stop"], "target": owner["levels"]["target"],
                             "time_stop": owner["time_stop"], "signal_id": owner["signal_id"]}
            print(f"  {symbol}: stop restored from the shared levels")

        print("stop check")
        for symbol in sorted((held & set(stops)) - pending_sells):
            quote = quotes([symbol]).get(symbol)
            if quote is None or quote.effective_price is None:
                print(f"  {symbol}: no quote")
                continue
            rule = stops[symbol]
            price = quote.effective_price
            why = ("stop hit" if price <= Decimal(rule["stop"])
                   else "target hit" if price >= Decimal(rule["target"])
                   else "time stop" if utc_now() >= dt.datetime.fromisoformat(rule["time_stop"]) else None)
            print(f"  {symbol}: {price} vs stop {rule['stop']} / target {rule['target']}"
                  + (f" -> {why}" if why else " ok"))
            if not why:
                continue
            proposal = build_exit_proposal(symbol, price, why, utc_now(), strategy_id=strategy_id)
            outcome = decisions.evaluate_exit(proposal, portfolio, quote, now=utc_now())
            qty = (outcome.final_quantity or Decimal("0")).to_integral_value(rounding=ROUND_DOWN)
            if qty <= 0 or outcome.blockers:
                print(f"    exit held: {outcome.blockers or 'zero quantity'}")
                continue
            intent = limit_order(symbol, OrderSide.SELL, qty, bid=quote.bid, ask=quote.ask,
                                 last=price, collar=policy.collar, client_ref_id=outcome.client_ref_id,
                                 reason=f"exit: {why}", strategy_id=strategy_id)
            position = portfolio.position(symbol)
            if await submit(outcome, intent):
                apex._log_trade(sleeve_root, {
                    "event": "close", "sleeve": sleeve, "signal_id": rule.get("signal_id"),
                    "symbol": symbol, "ts": utc_now().isoformat(), "qty": str(qty),
                    "exit": str(intent.limit_price), "reason": why,
                    "avg_cost": str(position.average_buy_price) if position else None,
                })
                stops.pop(symbol, None)
        if args.execute:
            apex._save_state(sleeve_root, state)

        # Entries.
        due = [s for s in signals.values() if due_for_entry(s, sleeve, utc_now(), policy)]
        print(f"entries: {len(due)} due")
        if unresolved and due:
            print(f"  HELD: {len(unresolved)} order(s) unresolved; no new entries this run")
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
            for leg in broker.open_order_legs():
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
            if symbol in held or symbol in pending_buys:
                print(f"  {symbol}: already held or pending in {sleeve}")
                continue
            quote = quotes([symbol]).get(symbol)
            if quote is None or quote.effective_price is None:
                print(f"  {symbol}: no quote; retried next run")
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
            quote = quotes([symbol]).get(symbol, quote)
            if (utc_now() - regime.provenance.event_time).total_seconds() > 10:
                regime = apex.classify_regime(prices_root, today, quotes(regime_symbols))
            outcome = decisions.evaluate_entry(
                proposal, strategy, with_reservations(portfolio, reserved), regime, quote, risk_state,
                avg_dollar_volume=apex.avg_dollar_volume(prices_root, symbol),
                broker_review_ok=review_ok, broker_review_warnings=review_warnings,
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
                    apex._log_refusal(sleeve_root, {"ts": utc_now().isoformat(), "sleeve": sleeve,
                                                    "signal_id": s["signal_id"], "symbol": symbol,
                                                    "blockers": list(outcome.blockers)})
                continue
            intent = limit_order(symbol, OrderSide.BUY, qty, bid=quote.bid, ask=quote.ask,
                                 last=quote.effective_price, collar=policy.collar,
                                 client_ref_id=outcome.client_ref_id,
                                 reason=f"entry: catalyst {sleeve}", strategy_id=strategy_id)
            if await submit(outcome, intent):
                reserved.append((symbol, qty, intent.limit_price))
                s["status"][sleeve] = "SENT"
                stops[symbol] = {"stop": s["levels"]["stop"], "target": s["levels"]["target"],
                                 "time_stop": s["time_stop"], "signal_id": s["signal_id"]}
                apex._log_trade(sleeve_root, {
                    "event": "open", "sleeve": sleeve, "signal_id": s["signal_id"], "symbol": symbol,
                    "ts": utc_now().isoformat(), "qty": str(qty), "limit": str(intent.limit_price),
                    "quote_bid": str(quote.bid), "quote_ask": str(quote.ask),
                    "stop": s["levels"]["stop"], "target": s["levels"]["target"],
                    "time_stop": s["time_stop"], "regime": str(regime.label),
                })
                log("status", s, sleeve=sleeve, state="SENT", limit=str(intent.limit_price), qty=str(qty))
                # Saved per order: a crash later must not lose the stop.
                apex._save_state(sleeve_root, state)
                _write_json(signals_path, signals)
        if args.execute:
            apex._save_state(sleeve_root, state)

    if args.execute:
        _write_json(signals_path, signals)
    print("\ndone" if args.execute else "\nplan only; nothing sent")
    return 0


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
    if args.execute:
        beat("paper_catalyst", ok=code == 0, note=f"exit {code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
