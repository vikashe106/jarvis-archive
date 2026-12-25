"""Rebalance the Webull PAPER account to the APEX top-N shortlist.

    .\\.venv\\Scripts\\python.exe scripts\\run_paper_apex.py            # plan only
    .\\.venv\\Scripts\\python.exe scripts\\run_paper_apex.py --execute  # send paper orders

Paper only, and structurally so. Orders go through `ExecutionEngine` in PAPER
mode, which will call nothing but a `WebullPaperBroker` -- and that broker
refuses to construct unless every account its keys can see is a paper account.
The market-data keys (WEBULL_APP_*) are used for quotes only.

What each run does (the task runs it every 15 minutes, 09:45-15:45 ET):

  1. Refuse outside regular hours. Cancel JARVIS's own limit orders that have
     rested unfilled for 10 minutes, so they are re-sent at a fresh quote.
  2. Stop check on every held name: exit on stop or time stop.
  3. First run of the day: rank the universe with the APEX scorecard, drop
     names the scan flags (share-count mismatch/unverified, stale bars), take
     the top N, sell what left the list, buy what joined it. The target list
     is cached for the day.
  4. Later runs (`--intraday`): retry today's targets not yet held or pending
     -- typically names refused on a stale quote. The ranking is NOT re-run:
     it reads filings and daily closes, which do not move intraday, and
     trading a list that has not changed only pays the spread again.
  5. Every entry walks the full `DecisionEngine` gate sequence and the
     `RiskManager`'s hard limits; the RiskManager's size wins.
  6. Journal every decision to data/paper/, submitted or not.

Not wired into the scheduler, deliberately: safety invariant 5 says the
scheduler may never reach order placement. Run it from its own task.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import sys
from decimal import Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

STATE_FILE = "paper_state.json"
#: Unfilled JARVIS limit orders older than this are cancelled and, for buys,
#: re-sent at a fresh quote in the same run.
REPRICE_AFTER_MINUTES = 10
MAX_SESSIONS_BEHIND = 2


def _dec(value) -> Decimal | None:
    try:
        return None if value in (None, "") else Decimal(str(value))
    except Exception:
        return None


def _load_state(root: Path) -> dict:
    try:
        return json.loads((root / STATE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


TRADES_FILE = "trades.jsonl"


def _log_trade(root: Path, event: dict) -> None:
    """Append one open/close event to the trade ledger the scorecard reads.
    Append-only: a scorecard rebuilt from it cannot quietly forget a loser."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / TRADES_FILE).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, default=str) + "\n")


PAUSE_FILE = "PAUSED.json"
REFUSALS_FILE = "refusals.jsonl"


def _log_refusal(root: Path, event: dict) -> None:
    """Every entry that was wanted but not sent, with why. Read by the weekly
    review (scripts/paper_review.py); append-only like the trade ledger."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / REFUSALS_FILE).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, default=str) + "\n")


def _save_state(root: Path, state: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / STATE_FILE).write_text(json.dumps(state, indent=2), encoding="utf-8")


def _notional_portfolio(value: Decimal):
    from jarvis.core.clock import current_session, utc_now
    from jarvis.core.enums import DataType, Provider
    from jarvis.core.portfolio import PortfolioState
    from jarvis.core.provenance import Provenance

    now = utc_now()
    return PortfolioState(
        provenance=Provenance(provider=Provider.INTERNAL, data_type=DataType.PORTFOLIO,
                              event_time=now, retrieval_time=now,
                              market_session=current_session(now)),
        account_number="NOTIONAL", total_value=value, cash=value,
        buying_power=value, reconciled=True, positions=(),
    )


def _rebind_data_root(data_root: Path) -> None:
    """Point the APEX datafeed at another checkout's data (worktree runs)."""
    from jarvis.apex import datafeed

    datafeed.PANEL = data_root / "panels/fundamental_panel.parquet"
    datafeed.BETAS = data_root / "reference/betas.json"
    datafeed.SNAPSHOT = data_root / "panels/apex_snapshot.parquet"
    datafeed.PRICES = data_root / "historical/daily"

    from jarvis.apex import sharecount

    sharecount.FUNDAMENTALS = data_root / sharecount.FUNDAMENTALS.relative_to(REPO / "data")
    sharecount.TICKER_MAP = data_root / sharecount.TICKER_MAP.relative_to(REPO / "data")


def rank_universe() -> tuple[list[tuple[str, float]], dict[str, dict]]:
    from jarvis.apex.datafeed import scan_inputs
    from jarvis.apex.scan import rank, score_row

    rows, _ = scan_inputs()
    scores = [score_row(symbol, row) for symbol, row in rows]
    ranked, _ = rank(scores, max_surfaced=None)
    return [(c.symbol, float(c.conviction)) for c in ranked], dict(rows)


def flag_names(symbols: list[str], prices_root: Path) -> dict[str, str]:
    """Names the scan itself would warn about. Fail closed: an audit that
    cannot run flags everything it was asked about."""
    from jarvis.apex.freshness import measure
    from jarvis.apex.sharecount import Verdict, audit

    flagged: dict[str, str] = {}
    try:
        for check in audit(symbols):
            if check.verdict is Verdict.MISMATCH:
                flagged[check.symbol] = f"share count mismatch {check.ratio:.3f}"
            elif check.verdict is not Verdict.AGREES:
                flagged[check.symbol] = "share count unverified"
    except Exception as exc:  # pragma: no cover - network dependent
        return {s: f"share-count audit failed: {type(exc).__name__}" for s in symbols}
    report = measure(symbols, prices_dir=prices_root)
    for entry in report.entries:
        if entry.sessions_behind is None or entry.sessions_behind > MAX_SESSIONS_BEHIND:
            flagged.setdefault(
                entry.symbol, f"price {entry.sessions_behind} sessions stale"
            )
    return flagged


def classify_regime(prices_root: Path, today: dt.date, live: dict):
    """The deterministic regime, with TODAY's live price as the last point.

    The classifier reads closes strictly before `as_of`, so classifying as of
    tomorrow with a live bar appended for today makes the reading current. Its
    provenance is stamped with the OLDEST live quote behind it -- the honest
    age of the reading -- never with a clock time the data does not support.
    Without live prices for every input the regime is left as the classifier
    made it, and the RiskManager's freshness limit will refuse it. That limit
    (`max_regime_age_seconds`) is operator-only and is not relaxed here.
    """
    import pandas as pd

    from jarvis.core.clock import current_session, utc_now
    from jarvis.core.enums import DataType, Provider
    from jarvis.core.provenance import Provenance
    from jarvis.intelligence.regime import (
        CYCLICAL,
        DEFENSIVE,
        DeterministicRegimeClassifier,
    )
    from jarvis.storage.bars import BarRepository

    repo = BarRepository(prices_root)
    symbols = ["SPY", "QQQ", "IWM", *DEFENSIVE, *CYCLICAL]
    panel = {s: repo.read(s, adjustment="split") for s in symbols}
    missing = [s for s in symbols if s not in live or live[s].effective_price is None]
    if missing:
        print(f"regime: no live price for {missing}; using closes only")
        return DeterministicRegimeClassifier().classify(panel, today)

    # Appending today's live price to a series that stops sessions ago computes
    # the regime across a hole. From 2026-09-18 to 24 every input ended on the
    # 17th and the regime was read anyway. Refuse instead: the closes-only
    # read carries old provenance, so the RiskManager's freshness limit blocks
    # new entries (exits do not consult it).
    from jarvis.core.clock import trading_days_between

    gaps = {}
    for symbol in symbols:
        frame = panel[symbol]
        last = frame["date"].iloc[-1] if not frame.empty else None
        if last is not None and not isinstance(last, dt.date):
            last = pd.Timestamp(last).date()
        missed = (len(trading_days_between(last + dt.timedelta(days=1), today - dt.timedelta(days=1)))
                  if last is not None else None)
        if missed is None or missed > MAX_SESSIONS_BEHIND:
            gaps[symbol] = "no history" if missed is None else f"{missed} sessions missing"
    if gaps:
        print(f"regime: REFUSED, daily bars stale for {gaps}; run scripts/refresh_bars_webull.py")
        return DeterministicRegimeClassifier().classify(panel, today)

    for symbol in symbols:
        frame = panel[symbol]
        price = float(live[symbol].effective_price)
        if not frame.empty and frame["date"].iloc[-1] >= today:
            frame = frame[frame["date"] < today]
        row = pd.DataFrame([{"date": today, "close": price, "adj_close": price}])
        panel[symbol] = pd.concat([frame, row], ignore_index=True)
    state = DeterministicRegimeClassifier().classify(panel, today + dt.timedelta(days=1))
    oldest = min(live[s].provenance.event_time for s in symbols)
    return state.model_copy(update={
        "as_of": oldest,
        "provenance": Provenance(
            provider=Provider.INTERNAL, data_type=DataType.QUOTE,
            event_time=oldest, retrieval_time=utc_now(),
            market_session=current_session(oldest),
        ),
    })


def avg_dollar_volume(prices_root: Path, symbol: str, days: int = 20) -> Decimal | None:
    from jarvis.storage.bars import BarRepository

    frame = BarRepository(prices_root).read(symbol, adjustment="none")
    if frame.empty or "volume" not in frame:
        return None
    tail = frame.tail(days)
    return Decimal(str(round(float((tail["close"] * tail["volume"]).mean()), 2)))


_MARKET_CLIENTS: dict[str, object] = {}


def webull_quotes(symbols: list[str], settings, token_dir: Path):
    """Live quotes from the MARKET-DATA keys. Read-only; no trade client here."""
    from webull.core.client import ApiClient
    from webull.core.http.initializer.client_initializer import ClientInitializer
    from webull.data.quotes.market_data import MarketData

    from jarvis.core.clock import current_session, utc_now
    from jarvis.core.enums import DataType, Provider
    from jarvis.core.market import Quote
    from jarvis.core.provenance import Provenance

    # One client per run. Initialising calls Webull's token-config endpoint,
    # and doing it per quote drew HTTP 429 on the first dry run -- on the same
    # key pair the scheduler's price feed depends on.
    market = _MARKET_CLIENTS.get(str(token_dir))
    if market is None:
        client = ApiClient(
            settings.webull_app_key.get_secret_value(),
            settings.webull_app_secret.get_secret_value(),
            settings.webull_region,
        )
        client.set_token_dir(str(token_dir))
        ClientInitializer.initializer(client)
        market = _MARKET_CLIENTS[str(token_dir)] = MarketData(client)
    quotes: dict[str, Quote] = {}
    for i in range(0, len(symbols), 20):
        try:
            response = market.get_snapshot(",".join(symbols[i:i + 20]), "US_STOCK")
        except Exception as exc:
            # No quote is a skipped name, never a guessed price.
            print(f"  quotes unavailable for {symbols[i:i + 20]}: {type(exc).__name__}")
            continue
        if response.status_code != 200:
            continue
        for row in response.json() or []:
            millis = row.get("quote_time") or row.get("last_trade_time")
            at = (
                dt.datetime.fromtimestamp(millis / 1000, tz=dt.UTC)
                if millis else utc_now()
            )
            symbol = str(row["symbol"]).upper()
            quotes[symbol] = Quote(
                provenance=Provenance(
                    provider=Provider.WEBULL,
                    data_type=DataType.QUOTE,
                    symbol=symbol,
                    event_time=at,
                    retrieval_time=utc_now(),
                    market_session=current_session(at),
                ),
                symbol=symbol,
                bid=_dec(row.get("bid")),
                ask=_dec(row.get("ask")),
                last_trade_price=_dec(row.get("price")),
                last_trade_time=at,
                previous_close=_dec(row.get("pre_close")),
            )
    return quotes


async def run(args) -> int:
    from jarvis.apex.paper import (
        STRATEGY_ID,
        STRATEGY_VERSION,
        PaperPolicy,
        RebalancePlan,
        build_entry_proposal,
        build_exit_proposal,
        limit_order,
        plan_rebalance,
        whole_shares,
    )
    from jarvis.config import Settings
    from jarvis.core.clock import current_session, utc_now
    from jarvis.core.enums import MarketSession, OrderSide, StrategyState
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
    from jarvis.providers.broker.earnings import load_calendar
    from jarvis.providers.broker.webull_paper import (
        PaperAccountRefused,
        WebullPaperBroker,
    )
    from jarvis.risk.breakers import RiskState
    from jarvis.risk.manager import RiskManager
    from jarvis.risk.policy import RiskPolicy

    if args.env_file:
        # Every Settings() in the process -- including ones deep inside the
        # share-count audit -- must see the same file, so load it into the
        # environment rather than passing it to one constructor.
        from dotenv import load_dotenv

        load_dotenv(args.env_file, override=False)
    settings = Settings()
    sleeve = args.sleeve.strip().lower()
    if args.account_class:
        settings = settings.model_copy(update={"webull_paper_account_class": args.account_class.upper()})
    if sleeve != "apex" and settings.webull_paper_account_class == Settings().webull_paper_account_class:
        # A second strategy in APEX's account would mix the two books and make
        # both scorecards meaningless.
        print(f"REFUSED: sleeve {sleeve!r} needs its own paper account (--account-class)")
        return 2
    basket = [x.strip().upper() for x in (args.basket or "").split(",") if x.strip()]
    data_root = args.data_root
    _rebind_data_root(data_root)
    prices_root = data_root / "historical"
    journal_root = data_root / "paper" if sleeve == "apex" else data_root / "paper" / "sleeves" / sleeve
    strategy_id = STRATEGY_ID if sleeve == "apex" else f"{sleeve}_paper"
    print(f"sleeve {sleeve} | account class {settings.webull_paper_account_class}"
          + (f" | fixed basket {basket}" if basket else " | APEX ranking"))
    now = utc_now()
    today = now.date()

    session = current_session(now)
    if session is not MarketSession.REGULAR and args.execute:
        print(f"market session is {session}; paper orders are regular-hours only")
        return 0

    state = _load_state(journal_root)
    stops: dict = state.setdefault("stops", {})

    risk_state = RiskState.load_default()
    if risk_state.new_risk_blocked(now):
        print("a halt or circuit breaker is active: no new paper entries (exits still run)")

    # Fails closed if the keys reach anything but one paper account.
    try:
        broker = WebullPaperBroker.from_settings(settings)
        portfolio = broker.portfolio().model_copy(update={"account_number": broker.account_id})
    except PaperAccountRefused as exc:
        if args.execute:
            print(f"REFUSED: {exc}")
            return 2
        # Plan-only preview without a paper account: a notional empty book, so
        # the ranking and the risk gate can be inspected. Nothing can be sent --
        # there is no broker object to send to.
        print(f"no paper account ({exc}); previewing on a notional "
              f"${args.preview_value:,.0f} empty book")
        broker = None
        portfolio = _notional_portfolio(Decimal(str(args.preview_value)))
    held = {p.symbol for p in portfolio.positions}
    # A resting order is a position in waiting. Counting pending buys as held
    # stops a second run from buying the same name twice while the first
    # order is still unfilled; pending sells are not re-sent either.
    pending_buys = broker.pending_symbols("BUY") if broker else set()
    pending_sells = broker.pending_symbols("SELL") if broker else set()
    # Durable order lifecycle: settle every order the last runs left unfinished
    # BEFORE acting. Unresolved orders hold new entries (never exits), and an
    # unresolved buy counts as pending so it is not sent a second time.
    from jarvis.execution.order_ledger import OrderLedger

    ledger = OrderLedger(journal_root)
    journal_failed = False

    def journal_call(operation, *values, **kwargs):
        # Auxiliary paper records cannot trap risk. Any failure freezes buys
        # for this pass. The engine also requires its own durable entry store.
        nonlocal journal_failed
        try:
            return operation(*values, **kwargs)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            journal_failed = True
            print(f"paper journal unavailable ({type(exc).__name__}); new entries held")
            return None

    unresolved = []
    if broker is not None and args.execute:
        unresolved = journal_call(ledger.reconcile, broker) or []
    pending_buys |= {o.symbol for o in journal_call(ledger.pending, "BUY") or []}
    if unresolved:
        print(f"orders unresolved: {[(o.symbol, o.side, o.state) for o in unresolved]} -- entries held")
    print(f"paper account: value ${portfolio.total_value:,.2f}, cash ${portfolio.cash:,.2f}, "
          f"{len(held)} positions, pending buys {sorted(pending_buys) or 'none'}, "
          f"pending sells {sorted(pending_sells) or 'none'}")

    policy = PaperPolicy(top_n=args.top)

    # Reprice: cancel JARVIS's own limit orders that have rested unfilled past
    # REPRICE_AFTER_MINUTES. Only orders whose client id JARVIS minted -- an
    # order placed by hand in the account is never touched. A cancelled buy is
    # re-sent at a fresh quote by the entry pass below; a cancelled stop exit
    # is re-sent by the stop check.
    if broker is not None and args.execute:
        cutoff = utc_now() - dt.timedelta(minutes=REPRICE_AFTER_MINUTES)
        cancelled = []
        for leg in broker.open_order_legs():
            ref = str(leg.get("client_order_id") or "")
            placed = leg.get("place_time")
            if not ref.startswith("jarvis-") or not placed:
                continue
            if dt.datetime.fromtimestamp(int(placed) / 1000, tz=dt.UTC) > cutoff:
                continue
            try:
                broker.cancel(ref)
                cancelled.append(f"{leg.get('side')} {leg.get('symbol')}")
            except Exception as exc:  # pragma: no cover - network dependent
                print(f"  could not cancel {leg.get('symbol')}: {type(exc).__name__}")
        if cancelled:
            print(f"repriced (cancelled stale): {cancelled}")
            pending_buys = broker.pending_symbols("BUY")
            pending_sells = broker.pending_symbols("SELL")

    hard_policy = RiskPolicy.load()
    # The real reviewer. Without one, `unavailable_review` blocks every entry
    # ("no reviewer configured") -- which is correct for a missing reviewer and
    # is NOT the validation finding PAPER may waive.
    decisions = DecisionEngine(
        RiskManager(hard_policy, risk_state, live_capital_limit=portfolio.total_value),
        reviewer=DecisionAssuranceReviewer(hard_policy),
    )
    journal = journal_call(ShadowJournal, journal_root / "journal")
    executor = ExecutionEngine(
        ExecutionMode.PAPER if args.execute else ExecutionMode.SHADOW,
        entry_store=journal_root / "entry-intents.sqlite3",
        journal=journal.record_decision if journal else None,
    )
    sent = 0

    async def submit(outcome, intent) -> bool:
        nonlocal sent, portfolio
        if not args.execute:
            print(f"    plan only: would send {intent.side} {intent.quantity} "
                  f"{intent.symbol} @ {intent.limit_price}")
            return False
        cid = WebullPaperBroker.order_payload(intent)["client_order_id"]
        journal_call(ledger.reserve, cid, intent.symbol, "BUY" if intent.side is OrderSide.BUY else "SELL",
                       float(intent.quantity), float(intent.limit_price), reason=str(intent.reason or ""))
        if journal_failed and not outcome.is_exit:
            return False
        try:
            result = await executor.submit(outcome, intent, broker.send)
        except SubmissionRefused as exc:
            journal_call(ledger.mark, cid, "NOT_SENT", note=f"refused: {exc}"[:200])
            print(f"    refused: {exc}")
            return False
        except Exception as exc:
            # The call may have reached the broker. UNKNOWN makes the next run
            # look it up before sending anything new.
            journal_call(ledger.mark, cid, "UNKNOWN", note=f"send raised {type(exc).__name__}")
            raise
        journal_call(ledger.mark, cid, "SUBMITTED")
        sent += 1
        print(f"    SENT {intent.side} {intent.quantity} {intent.symbol} @ "
              f"{intent.limit_price} ({result['client_order_id'][:8]})")
        # Re-read the account so the next name is gated against a book that
        # includes this one; otherwise sector and gross limits are each
        # checked against the pre-run state and can be overrun. The order is
        # already SENT: a failed re-read must not stop the caller recording its
        # stop (a timeout here left WB unprotected on 2026-09-24). The stale
        # book only makes later gates stricter-or-equal on cash, and the next
        # run re-reads it anyway.
        try:
            portfolio = broker.portfolio().model_copy(update={"account_number": broker.account_id})
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"    account re-read failed after send ({type(exc).__name__}); continuing")
        return True

    async def sell_all(symbol: str, reason: str) -> bool:
        quote = webull_quotes([symbol], settings, args.market_token_dir).get(symbol)
        if quote is None or quote.effective_price is None:
            print(f"  {symbol}: no quote; left for the next run")
            return False
        proposal = build_exit_proposal(symbol, quote.effective_price, reason, utc_now(),
                                       strategy_id=strategy_id)
        outcome = decisions.evaluate_exit(proposal, portfolio, quote, now=utc_now())
        qty = (outcome.final_quantity or Decimal("0")).to_integral_value(rounding="ROUND_DOWN")
        print(f"  {symbol}: sell {qty} ({reason})  {outcome.blockers or 'cleared'}")
        if qty <= 0 or outcome.blockers:
            return False
        intent = limit_order(
            symbol, OrderSide.SELL, qty, bid=quote.bid, ask=quote.ask,
            last=quote.effective_price, collar=policy.collar,
            client_ref_id=outcome.client_ref_id, reason=f"exit: {reason}", strategy_id=strategy_id,
        )
        position = portfolio.position(symbol)
        ok = await submit(outcome, intent)
        if ok:
            # Exit logged at the LIMIT: a conservative fill (the fill can only
            # be at or better than it), so the scorecard cannot flatter itself.
            journal_call(_log_trade, journal_root, {
                "event": "close", "symbol": symbol, "ts": utc_now().isoformat(),
                "qty": str(qty), "exit": str(intent.limit_price), "reason": reason,
                "avg_cost": str(position.average_buy_price) if position else None,
            })
        return ok

    # Every held position must carry a stop. One without (an order sent in a
    # run that then crashed) gets it back: from its logged open if there is
    # one, otherwise recomputed from its average cost with the same exit rules.
    from jarvis.apex.exits import plan_exit

    opens = {}
    trades_path = journal_root / TRADES_FILE
    if trades_path.exists():
        for line in (journal_call(trades_path.read_text, encoding="utf-8") or "").splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("event") == "open" and ev.get("stop"):
                opens[ev["symbol"]] = ev
    cached_vol = (state.get("plan") or {}).get("volatility") or {}
    for symbol in sorted(held - set(stops) - pending_sells):
        rec = opens.get(symbol)
        if rec:
            stops[symbol] = {"stop": rec["stop"], "target": rec.get("target"),
                             "time_stop": rec["time_stop"]}
            print(f"  {symbol}: had no stop; restored from its logged entry ({rec['stop']})")
            continue
        pos = portfolio.position(symbol)
        vol = cached_vol.get(symbol)
        cost = pos.average_buy_price if pos else None
        levels = (plan_exit(symbol, entry=float(cost), volatility=vol, policy=policy.exits)
                  if cost and vol else None)
        if levels is None:
            print(f"  {symbol}: UNPROTECTED -- no stop, no logged entry, no volatility to rebuild one")
            continue
        cents = Decimal("0.01")
        stops[symbol] = {
            "stop": str(Decimal(str(levels.stop)).quantize(cents)),
            "target": str(Decimal(str(levels.target)).quantize(cents)),
            "time_stop": (utc_now() + dt.timedelta(days=round(policy.holding_days * 7 / 5))).isoformat(),
        }
        if args.execute:
            journal_call(_log_trade, journal_root, {"event": "open", "symbol": symbol, "ts": utc_now().isoformat(),
                                      "qty": str(pos.quantity), "entry": str(cost), **stops[symbol],
                                      "backfilled": True, "reason": "stop rebuilt after a crashed run"})
        print(f"  {symbol}: had no stop; rebuilt from avg cost {cost}: stop {stops[symbol]['stop']}, "
              f"target {stops[symbol]['target']}")

    # Stops, EVERY run, before the cadence gate. The RiskManager sized each
    # position on its stop; a stop looked at only weekly would make that
    # sizing a fiction.
    print("\nstop check")
    for symbol in sorted((held & set(stops)) - pending_sells):
        quote = webull_quotes([symbol], settings, args.market_token_dir).get(symbol)
        if quote is None or quote.effective_price is None:
            print(f"  {symbol}: no quote")
            continue
        stop = Decimal(stops[symbol]["stop"])
        target = Decimal(stops[symbol]["target"]) if stops[symbol].get("target") else None
        expired = utc_now() >= dt.datetime.fromisoformat(stops[symbol]["time_stop"])
        # All three barriers of the exit plan: stop, target, time.
        why = ("stop hit" if quote.effective_price <= stop
               else "target hit" if target is not None and quote.effective_price >= target
               else "time stop" if expired else None)
        print(f"  {symbol}: price {quote.effective_price}, stop {stop}, target {target}"
              + (f" -> {why}" if why else " ok"))
        if why and await sell_all(symbol, why):
            stops.pop(symbol, None)
            held.discard(symbol)
    for symbol in set(stops) - held - pending_buys:
        stops.pop(symbol, None)  # neither held nor pending: nothing to protect
    if args.execute:
        journal_call(_save_state, journal_root, state)

    last = state.get("last_rebalance")
    rebalance_due = args.force or not last or dt.date.fromisoformat(last) < today
    cached = state.get("plan") or {}
    if rebalance_due:
        if basket:
            # Fixed basket: the same sizing, stops and gates as APEX; only the
            # selection differs. Every name gets the same stated conviction.
            from jarvis.apex.datafeed import price_metrics

            ranked = [(sym, args.basket_conviction) for sym in basket]
            rows = {sym: price_metrics(sym) for sym in basket}
        else:
            ranked, rows = rank_universe()
        shortlist = [s for s, _ in ranked[: policy.top_n * 3]]
        # The share-count audit drives its own event loop, which cannot start
        # inside this one; a worker thread gives it a clean one.
        flagged = await asyncio.to_thread(flag_names, shortlist, prices_root)
        # Only names that were audited are eligible.
        plan = plan_rebalance(ranked[: len(shortlist)], flagged, held | pending_buys,
                              portfolio.total_value, policy)
        plan.sells = [s for s in plan.sells if s in held and s not in pending_sells]
        # Cached so the intraday runs retry TODAY's targets without re-ranking:
        # the ranking reads filings and daily closes, which do not move intraday.
        state["plan"] = {
            "date": today.isoformat(),
            "targets": plan.targets,
            "excluded": plan.excluded,
            "target_notional": str(plan.target_notional),
            "volatility": {s: (rows.get(s) or {}).get("volatility") for s, _ in plan.targets},
        }
    elif args.intraday and cached.get("date") == today.isoformat():
        targets = [(s, float(c)) for s, c in cached["targets"]]
        have = held | pending_buys
        plan = RebalancePlan(
            targets=targets, excluded=cached.get("excluded", {}), sells=[],
            buys=[(s, c) for s, c in targets if s not in have],
            holds=sorted(have & {s for s, _ in targets}),
            target_notional=Decimal(cached["target_notional"]),
        )
        rows = {s: {"volatility": v} for s, v in cached.get("volatility", {}).items()}
        if not plan.buys:
            print("intraday: every target held or pending; nothing to retry")
            if args.execute:
                journal_call(_save_state, journal_root, state)
            return 0
        print("intraday retry of today's targets")
    else:
        print(f"rebalance not due (last {last}); pass --intraday to retry today's targets")
        return 0
    print(plan.render())

    from jarvis.intelligence.regime import CYCLICAL, DEFENSIVE

    regime_symbols = ["SPY", "QQQ", "IWM", *DEFENSIVE, *CYCLICAL]
    quotes = webull_quotes(
        sorted({*plan.sells, *(s for s, _ in plan.buys), *regime_symbols}),
        settings, args.market_token_dir,
    )
    regime = classify_regime(prices_root, today, quotes)
    print(f"regime: {regime.label} (exposure x{regime.exposure_multiplier}), "
          f"as of {regime.provenance.event_time:%H:%M:%S} UTC")
    strategy = StrategyDefinition(
        strategy_id=strategy_id,
        version=STRATEGY_VERSION,
        name="APEX top-N (paper)",
        state=StrategyState.SHADOW,
        capital_limit_usd=portfolio.total_value,
        max_positions=policy.top_n,
    )
    calendar = load_calendar()

    print("\nexits")
    for symbol in plan.sells:
        if await sell_all(symbol, "fell out of APEX top-N"):
            stops.pop(symbol, None)
            journal_call(_save_state, journal_root, state)

    if journal_failed:
        print("Paper exits evaluated. New entries held for reconciliation.")
        return 2

    print("\nentries")
    pause = journal_root / PAUSE_FILE
    if pause.exists():
        # Set by the weekly review when a pre-set failure line is crossed. Only
        # new risk stops: stops, targets and time stops above still run. Only
        # the operator resumes (deletes the file).
        try:
            why = json.loads(pause.read_text(encoding="utf-8")).get("reason", "")
        except (OSError, ValueError):
            why = ""
        print(f"  PAUSED: no new entries ({why or 'see ' + str(pause)})")
        plan.buys = []
    # Capacity already spoken for: resting opening orders (remaining quantity at
    # their limit) plus every buy sent in this pass. Entry gates see the book
    # WITH these (with_reservations); exits above always used the real book.
    from jarvis.core.portfolio import with_reservations

    if unresolved and plan.buys:
        print(f"  HELD: {len(unresolved)} order(s) unresolved at the broker; no new entries this run")
        plan.buys = []
    reserved: list[tuple[str, Decimal, Decimal]] = []
    seen_cids: set[str] = set()
    if broker is not None and plan.buys:
        for leg in broker.open_order_legs():
            seen_cids.add(str(leg.get("client_order_id") or ""))
            if str(leg.get("side", "")).upper() != "BUY":
                continue
            left = (_dec(leg.get("total_quantity")) or Decimal("0")) - (_dec(leg.get("filled_quantity")) or Decimal("0"))
            price = _dec(leg.get("limit_price"))
            if left > 0 and price:
                reserved.append((str(leg["symbol"]), left, price))
        # Ledger buys the broker is not (yet) listing as open: reserve them too.
        for o in ledger.pending("BUY"):
            if o.client_order_id not in seen_cids and o.unfilled > 0 and o.limit_price:
                reserved.append((o.symbol, Decimal(str(o.unfilled)), Decimal(str(o.limit_price))))
    for symbol, conviction in plan.buys:
        quote = quotes.get(symbol)
        if quote is None or quote.effective_price is None:
            print(f"  {symbol}: no quote")
            continue
        vol = (rows.get(symbol) or {}).get("volatility")
        proposal = build_entry_proposal(
            symbol, conviction, price=quote.effective_price, volatility=vol,
            regime=regime.label, policy=policy, now=now, strategy_id=strategy_id,
        )
        if proposal is None:
            print(f"  {symbol}: no volatility, so no stop; skipped")
            continue
        # Webull's own preview is the BROKER_REVIEW gate, run at the
        # equal-weight size -- the largest this strategy would ever send.
        equal_weight = whole_shares(plan.target_notional, quote.effective_price)
        review_ok, review_warnings = False, ("nothing to review: zero shares",)
        if broker is None:
            review_warnings = ("no paper broker: Webull preview not run",)
        elif equal_weight > 0:
            review_ok, review_warnings = broker.preview(limit_order(
                symbol, OrderSide.BUY, equal_weight, bid=quote.bid, ask=quote.ask,
                last=quote.effective_price, collar=policy.collar,
                client_ref_id=proposal.proposal_id, reason="preview", strategy_id=strategy_id,
            ))
        # Re-read the quote immediately before the gates: the preview above
        # takes time, and the freshness budget for a quote is seconds.
        quote = webull_quotes([symbol], settings, args.market_token_dir).get(symbol, quote)
        # The regime read has the same 15 s budget; on a long buy list the last
        # names were refused for a regime read made at the start of the pass
        # (2026-09-24). Re-read it, from fresh quotes, when it is getting old.
        if (utc_now() - regime.provenance.event_time).total_seconds() > 10:
            regime = classify_regime(prices_root, today,
                                     webull_quotes(regime_symbols, settings, args.market_token_dir))
        committed = with_reservations(portfolio, reserved)
        outcome = decisions.evaluate_entry(
            proposal, strategy, committed, regime, quote, risk_state,
            avg_dollar_volume=avg_dollar_volume(prices_root, symbol),
            broker_review_ok=review_ok,
            broker_review_warnings=review_warnings,
            earnings_calendar=calendar,
            now=utc_now(),
        )
        # PAPER's view of the size: the RiskManager's, when the reviewer's
        # only objection is the missing validation record (see engine.py).
        approved = paper_quantity(outcome)
        if outcome.review is not None and outcome.review.critical_findings:
            print("    review: " + "; ".join(str(f) for f in outcome.review.critical_findings)
                  + (" (waived for paper)" if paper_waives_review(outcome.review) else ""))
        qty = min(approved, equal_weight).to_integral_value(rounding="ROUND_DOWN")
        stop = proposal.signal.exit_plan.stop_price
        print(f"  {symbol} {conviction:.2f}: risk-approved {approved}, equal-weight "
              f"{equal_weight} -> {qty}  stop {stop}  "
              f"{outcome.blockers or 'cleared'}")
        if qty <= 0 and args.execute:
            _log_refusal(journal_root, {"ts": utc_now().isoformat(), "symbol": symbol,
                                        "conviction": conviction, "blockers": list(outcome.blockers)})
        if qty > 0:
            intent = limit_order(
                symbol, OrderSide.BUY, qty, bid=quote.bid, ask=quote.ask,
                last=quote.effective_price, collar=policy.collar,
                client_ref_id=outcome.client_ref_id,
                reason=f"entry: {sleeve} {conviction:.2f}", strategy_id=strategy_id,
            )
            if await submit(outcome, intent):
                reserved.append((symbol, qty, intent.limit_price))
                # Recorded on send, checked every run from now on.
                plan_exit = proposal.signal.exit_plan
                stops[symbol] = {
                    "stop": str(stop),
                    "target": str(plan_exit.target_price),
                    "time_stop": plan_exit.time_stop.isoformat(),
                }
                _log_trade(journal_root, {
                    "event": "open", "symbol": symbol, "ts": utc_now().isoformat(),
                    "qty": str(qty), "limit": str(intent.limit_price),
                    "stop": str(stop), "target": str(plan_exit.target_price),
                    "time_stop": plan_exit.time_stop.isoformat(),
                    "conviction": conviction, "regime": str(regime.label),
                })
                # Saved per order: a crash later in the run must not leave a
                # position without its stop. It did once, on 2026-09-23.
                _save_state(journal_root, state)

    # Refused entries are retried by the intraday runs, so the day's rebalance
    # counts as done once the full pass has run.
    if args.execute and rebalance_due:
        state["last_rebalance"] = today.isoformat()
    if args.execute:
        state["last_sent"] = sent
    if args.execute:
        _save_state(journal_root, state)
    print(f"\n{sent} paper order(s) sent" if args.execute else "\nplan only; nothing sent")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--execute", action="store_true",
                        help="send orders to the PAPER account (default: plan only)")
    parser.add_argument("--force", action="store_true",
                        help="re-rank and rebalance now, even if today's is done")
    parser.add_argument("--intraday", action="store_true",
                        help="between rebalances: retry today's unfilled targets")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--sleeve", default="apex",
                        help="strategy name; anything but 'apex' keeps its own state and needs its own account")
    parser.add_argument("--account-class", default=None,
                        help="sandbox account class for this sleeve, e.g. INDIVIDUAL_MARGIN")
    parser.add_argument("--basket", default=None,
                        help="comma-separated fixed targets instead of the APEX ranking")
    parser.add_argument("--basket-conviction", type=float, default=0.75)
    parser.add_argument("--data-root", type=Path, default=REPO / "data")
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--preview-value", type=float, default=100_000,
                        help="notional book size for a plan-only run without a paper account")
    parser.add_argument("--market-token-dir", type=Path, default=REPO / "conf")
    args = parser.parse_args()
    # Every data path in the package resolves through JARVIS_DATA_ROOT (jarvis/paths.py);
    # set it before any jarvis module is imported.
    os.environ.setdefault("JARVIS_DATA_ROOT", str(args.data_root))
    from jarvis.heartbeat import beat

    job = "paper_trade" if args.sleeve == "apex" else f"paper_trade_{args.sleeve}"
    try:
        code = asyncio.run(run(args))
    except BaseException as exc:
        if args.execute:
            beat(job, ok=False, note=f"{type(exc).__name__}: {exc}")
        raise
    if args.execute:
        beat(job, ok=code == 0, note=f"exit {code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
