"""
Swing trade proposal generator.

Turns a scored SwingCandidate into a structured, risk-defined proposal:
entry zone, stop, targets, R:R, position size (risk-based), max $ risk, time
stop, what-invalidates-it, why-NOT-to-take-it, data freshness, and a hard
"human approval required / execution disabled" footer.

Rules baked in:
  - Risk per trade comes from the active swing profile (scaled by conviction).
  - Position size = allowed $ risk / distance-to-stop, capped by max position
    and liquidity. Stale data or a no-trade verdict -> size 0 (watchlist only).
  - Never recommends a market buy after an extended move ("missed/late").
  - Never widens a stop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import swing_config as scfg
from swing_scanner import SwingCandidate
from swing_config import HORIZONS

HYPOTHETICAL = "HYPOTHETICAL research only — caller-supplied capital"


@dataclass
class TradeProposal:
    ticker: str
    verdict: str                    # PROPOSE | WATCH | NO-TRADE | LATE
    direction: str
    setup_type: str
    market_bias: str
    entry_zone: tuple[float, float]
    stop: float
    target1: float
    target2: float
    trailing_stop_rule: str
    time_stop_days: int
    risk_reward: float
    shares: float
    position_dollars: float
    max_dollar_risk: float
    do_not_buy_above: float
    why_it_works: list[str]
    what_invalidates: list[str]
    why_not: list[str]
    data_fresh: bool
    score: float
    capital_source: str = HYPOTHETICAL
    verdict_detail: str = ""        # fine-grained category (see _classify)
    wait_conditions: list = field(default_factory=list)
    approval: str = ("HUMAN APPROVAL REQUIRED. Execution disabled. Main accounts "
                     "are manual-only; sandbox is isolated and approval-gated.")


# Human-readable headline per fine-grained category.
VERDICT_HEADLINES = {
    "CAPITAL_UNKNOWN": "Account capital UNKNOWN — sizing withheld",
    "HIGH_CONVICTION": "High-conviction setup",
    "GOOD_SETUP": "Good setup",
    "PROPOSE_MODERATE": "Tradable but moderate — confirm before sizing up",
    "LATE_CHASE": "Good setup but LATE — wait for a pullback",
    "BAD_ENTRY": "Good stock, bad entry — extended above base",
    "WATCH_PULLBACK": "Watch, not yet — needs confirmation",
    "WEAK_RR": "Momentum OK but risk/reward too weak",
    "EARNINGS_RISK": "Setup valid but earnings risk too high",
    "OPEN_RISK_BLOCKED": "Setup valid but risk budget is full",
    "CIRCUIT_PAUSED": "Trading paused — loss circuit-breaker tripped",
    "STALE_DATA": "Data stale — research-only, no buy-now",
    "SHORT_RESEARCH": "Short idea — research-only (borrow not checked)",
    "NO_SETUP": "No clean setup",
}


def _classify(cand, verdict, profile, open_risk_state, circuit_state=None):
    cat = getattr(cand, "catalyst", None)
    earn_risk = bool(cat and getattr(cat, "earnings_risk_window", False))
    if circuit_state is not None and circuit_state.paused:
        return "CIRCUIT_PAUSED"
    if open_risk_state is not None and open_risk_state.new_trade_permission == "blocked":
        return "OPEN_RISK_BLOCKED"
    if not cand.fresh:
        return "STALE_DATA"
    if cand.direction == "short":
        return "SHORT_RESEARCH"
    if cand.direction == "avoid":
        return "NO_SETUP"
    if earn_risk and not profile.allow_earnings_trades:
        return "EARNINGS_RISK"
    if not np.isnan(cand.risk_reward) and cand.risk_reward < profile.min_risk_reward:
        return "WEAK_RR"
    if cand.last > cand.do_not_buy_above:
        return "LATE_CHASE"
    if cand.chase_risk:
        return "BAD_ENTRY"
    if verdict == "PROPOSE":
        return ("HIGH_CONVICTION" if cand.score >= 85 else
                "GOOD_SETUP" if cand.score >= 75 else "PROPOSE_MODERATE")
    if cand.direction == "watch" or cand.score < 65:
        return "WATCH_PULLBACK"
    return "WATCH_PULLBACK"


def _wait_conditions(detail, cand, profile):
    """What would need to happen for this to become a valid trade."""
    lo, hi = cand.entry_zone
    cat = getattr(cand, "catalyst", None)
    ed = getattr(cat, "earnings_date", None) if cat else None
    W = {
        "LATE_CHASE": [f"Buy only on a pullback/retest into {lo}–{hi}.",
                       "Or a fresh consolidation breakout above resistance on volume."],
        "BAD_ENTRY": ["Wait for a tighter base or pullback toward the 20-day MA.",
                      f"Re-enter only inside {lo}–{hi} (don't chase)."],
        "WATCH_PULLBACK": ["Buy only if price holds above the 20-day MA and "
                           "momentum confirms (RSI>50, MACD>0).",
                           "Or breaks resistance with above-average volume."],
        "WEAK_RR": [f"Buy only if R:R improves to ≥{profile.min_risk_reward} — "
                    f"needs entry nearer support ({cand.stop}) or a higher target.",
                    "A pullback toward support would fix the math."],
        "EARNINGS_RISK": [f"Buy only AFTER earnings passes"
                          + (f" ({ed})." if ed else "."),
                          "Or enable an earnings-trade profile with smaller size."],
        "OPEN_RISK_BLOCKED": ["Free up risk budget (close/trim an open position) "
                              "before adding new risk."],
        "CIRCUIT_PAUSED": ["Resume only after the loss window resets (next "
                           "day/week) or drawdown recovers above the pause line. "
                           "No new entries while the breaker is tripped."],
        "STALE_DATA": ["Re-run with fresh data before any buy-now decision."],
        "NO_SETUP": ["Wait for a valid structure (breakout or pullback within an "
                     "uptrend) and relative strength to turn positive."],
        "SHORT_RESEARCH": ["Confirm bearish market+sector, add a hard stop, and "
                           "source real borrow availability before acting."],
    }
    return W.get(detail, [])


def _risk_fraction(profile: scfg.SwingProfile, score: float) -> float:
    lo, hi = profile.risk_per_trade_low, profile.risk_per_trade_high
    if score >= 85:
        return hi
    if score >= 75:
        return (lo + hi) / 2
    return lo


def build_proposal(cand: SwingCandidate, bankroll: float | None,
                   profile: scfg.SwingProfile | None = None,
                   market_bias_label: str = "",
                   open_risk_state=None,
                   circuit_state=None, *, capital_source: str = HYPOTHETICAL) -> TradeProposal:
    profile = profile or scfg.get_active_swing_profile()
    why, inval, whynot = [], [], []

    # --- Circuit-breaker gate (highest priority; a tripped loss limit pauses
    #     ALL new entries regardless of how good the setup looks) ---
    circuit_paused = circuit_state is not None and circuit_state.paused
    if circuit_paused:
        whynot.append("Loss circuit-breaker TRIPPED — no new entries: "
                      + "; ".join(circuit_state.reasons))

    # --- Open-risk gate (checked next; can block or shrink any new trade) ---
    risk_mult = 1.0
    if open_risk_state is not None:
        risk_mult = open_risk_state.size_multiplier
        if open_risk_state.new_trade_permission == "blocked":
            whynot.append("Open-risk cap reached — no new trades: "
                          + "; ".join(open_risk_state.reasons))
        elif open_risk_state.new_trade_permission == "reduced":
            whynot.append(f"Open risk elevated — size reduced x{risk_mult:.2f}.")

    # --- Decide verdict ---
    verdict = "PROPOSE"
    if cand.direction == "short":
        # Research-only this build: long-style sizing/levels don't apply, and
        # broker borrow availability is not wired. Document, don't fake.
        verdict = "WATCH"
        whynot.append("SHORT is research-only: borrow availability not checked "
                      "(assume hard-to-borrow), short sizing/levels need broker "
                      "data. Size 0.")
        why.append("Bearish/relative-weakness alignment flagged the short idea.")
    if circuit_paused:
        verdict = "NO-TRADE"
    elif open_risk_state is not None and open_risk_state.new_trade_permission == "blocked":
        verdict = "NO-TRADE"
    elif cand.direction == "avoid":
        verdict = "NO-TRADE"; whynot.append("Setup is a breakdown/avoid.")
    elif not cand.fresh:
        verdict = "NO-TRADE"; whynot.append("Data is stale — no buy-now framing.")
    elif cand.direction == "watch" or cand.score < 65:
        verdict = "WATCH"
        whynot.append(f"Score {cand.score} below propose threshold (65) "
                      f"or setup not confirmed.")
    elif not np.isnan(cand.risk_reward) and cand.risk_reward < profile.min_risk_reward:
        verdict = "NO-TRADE"
        whynot.append(f"R:R {cand.risk_reward} below profile min "
                      f"{profile.min_risk_reward}.")
    # Late / chase guard
    if cand.last > cand.do_not_buy_above:
        verdict = "LATE" if verdict == "PROPOSE" else verdict
        whynot.append(f"Price {cand.last} above do-not-buy {cand.do_not_buy_above} "
                      f"— wait for pullback/retest.")
    if cand.chase_risk:
        whynot.append("Extended above base — chase risk.")

    invalid_capital = (bankroll is None or isinstance(bankroll, bool)
                       or not np.isfinite(bankroll) or bankroll <= 0)
    if invalid_capital:
        verdict = "NO-TRADE"
        capital_source = "UNKNOWN"
        whynot.append("Account capital UNKNOWN or invalid — no sizing.")

    # --- Position sizing (only if proposing) ---
    risk_per_share = cand.last - cand.stop if not np.isnan(cand.stop) else float("nan")
    shares = pos_dollars = max_risk = 0.0
    if verdict == "PROPOSE" and risk_per_share and risk_per_share > 0:
        frac = _risk_fraction(profile, cand.score)
        allowed_risk = bankroll * frac * risk_mult     # open-risk multiplier
        shares = allowed_risk / risk_per_share
        pos_dollars = shares * cand.last
        cap = profile.max_position_pct * bankroll
        if pos_dollars > cap:
            shares = cap / cand.last
            pos_dollars = shares * cand.last
        max_risk = shares * risk_per_share
        shares = round(shares, 4)
        pos_dollars = round(pos_dollars, 2)
        max_risk = round(max_risk, 2)
    else:
        whynot = whynot or ["Sizing withheld until verdict is PROPOSE."]

    # --- Narrative ---
    if cand.direction == "long":
        why.append(f"Trend-aligned ({cand.setup_type}); market bias "
                   f"{market_bias_label or cand.direction}.")
    if not np.isnan(cand.rel_strength) and cand.rel_strength > 0:
        why.append(f"Positive relative strength vs SPY ({cand.rel_strength:+.2f}).")
    if not np.isnan(cand.adx) and cand.adx > 20:
        why.append(f"ADX {cand.adx:.0f} confirms trend.")
    if not np.isnan(cand.risk_reward):
        why.append(f"R:R {cand.risk_reward} to target 1.")

    inval.append(f"Close below stop {cand.stop} (thesis invalid; do NOT widen).")
    inval.append("Loss of relative strength vs SPY/sector.")
    inval.append("Market regime flips to risk-off.")

    detail = _classify(cand, verdict, profile, open_risk_state, circuit_state)
    if invalid_capital:
        detail = "CAPITAL_UNKNOWN"
    waits = _wait_conditions(detail, cand, profile)

    horizon = HORIZONS["standard_swing"]
    return TradeProposal(
        ticker=cand.ticker, verdict=verdict, direction=cand.direction,
        setup_type=cand.setup_type, market_bias=market_bias_label,
        entry_zone=cand.entry_zone, stop=cand.stop, target1=cand.target1,
        target2=cand.target2,
        trailing_stop_rule="After T1: trail under rising 10-day low / 1.5*ATR.",
        time_stop_days=horizon[1], risk_reward=cand.risk_reward,
        shares=shares, position_dollars=pos_dollars, max_dollar_risk=max_risk,
        do_not_buy_above=cand.do_not_buy_above, why_it_works=why,
        what_invalidates=inval, why_not=whynot, data_fresh=cand.fresh,
        capital_source=capital_source, score=cand.score, verdict_detail=detail, wait_conditions=waits,
    )


def live_bankroll(path=None) -> float | None:
    """Only a dated, identified broker snapshot can supply manual sizing.

    The P&L file can aggregate accounts and lacks broker provenance. It is
    never a substitute for the account snapshot, even if recently rewritten.
    """
    import jarvis_bridge
    book = jarvis_bridge.real_book(path=path)
    return book["bankroll"] if book else None


def assess_candidate(cand, explicit, profile, bias):
    """Resolve capital and positions together after scanning, at decision time."""
    import jarvis_bridge
    book = jarvis_bridge.real_book()
    source = HYPOTHETICAL
    bankroll = explicit
    if explicit is None and book:
        bankroll, source = book["bankroll"], book["source"]
    ors, cs = assemble_gates(bankroll, profile, bias, book=book)
    proposal = build_proposal(cand, bankroll, profile, bias, ors, cs, capital_source=source)
    return proposal, ors, cs


def assemble_gates(bankroll: float | None, profile: scfg.SwingProfile | None = None,
                   market_bias_label: str = "bullish",
                   journal_df=None, fetch_corr: bool = True, *, book=None):
    """Build the open-risk and circuit-breaker gates a proposal must respect,
    from real state: open positions (journaled taken=yes) with correlation
    prices, and the loss circuit-breaker. Network/file failures degrade
    gracefully (the gate is simply less informed, never fabricated).
    Returns (open_risk_state, circuit_state)."""
    import open_risk as orisk
    import circuit_breaker as cb
    profile = profile or scfg.get_active_swing_profile()
    if bankroll is None or isinstance(bankroll, bool) or not np.isfinite(bankroll) or bankroll <= 0:
        return orisk.aggregate([], 0, profile, market_bias_label), cb.evaluate(None, None, None, profile)
    # The real book first, when this machine has a current one: the journal
    # only knows trades someone remembered to mark "taken".
    if journal_df is None:
        if book is None:
            import jarvis_bridge
            book = jarvis_bridge.real_book()
        if book:
            positions = [orisk.OpenPosition(p["ticker"], float(p["average_cost"] or p["price"] or 0),
                                            None, p["shares"], source="robinhood_ro")
                         for p in book["positions"]]
            tickers = [p.ticker for p in positions]
            try:
                prices = orisk.fetch_prices(tickers) if fetch_corr and tickers else None
            except Exception:
                prices = None
            ors = orisk.aggregate(positions, bankroll, profile, market_bias_label, prices=prices)
            ors.reasons.append(f"positions from {book['source']}; stops are not known to JARVIS")
            return ors, cb.from_state(profile=profile)
    try:
        import swing_journal as sj
        jdf = journal_df if journal_df is not None else sj.load_journal()
        tickers = []
        if jdf is not None and not jdf.empty:
            taken = jdf[jdf.get("taken", "").astype(str).str.lower() == "yes"]
            tickers = [t for t in taken["ticker"].dropna().unique()]
        prices = orisk.fetch_prices(tickers) if (fetch_corr and tickers) else None
        ors = orisk.from_journal_taken(bankroll, profile, market_bias_label,
                                       prices=prices, df=jdf)
    except Exception:
        ors = orisk.aggregate([], bankroll, profile, market_bias_label)
    cs = cb.from_state(profile=profile)
    return ors, cs


def format_proposal(p: TradeProposal) -> str:
    headline = VERDICT_HEADLINES.get(p.verdict_detail, p.verdict_detail)
    L = ["=" * 68,
         f"  TRADE PROPOSAL — {p.ticker}   [{p.verdict}]   score {p.score}",
         f"  >> {headline}",
         f"  Capital: {p.capital_source}",
         "=" * 68,
         f"  Direction: {p.direction}   Setup: {p.setup_type}   "
         f"Market: {p.market_bias}",
         f"  Entry zone : {p.entry_zone[0]} – {p.entry_zone[1]}   "
         f"(do-not-buy-above {p.do_not_buy_above})",
         f"  Stop       : {p.stop}   |   R:R {p.risk_reward}",
         f"  Target 1   : {p.target1}   Target 2: {p.target2}",
         f"  Trailing   : {p.trailing_stop_rule}",
         f"  Time stop  : {p.time_stop_days} trading days",
         f"  Size       : {p.shares} sh  ${p.position_dollars}  "
         f"(max risk ${p.max_dollar_risk})"]
    if p.why_it_works:
        L.append("  Why it works:")
        L += [f"    + {x}" for x in p.why_it_works]
    L.append("  What invalidates it:")
    L += [f"    - {x}" for x in p.what_invalidates]
    if p.why_not:
        L.append("  Why NOT to take it:")
        L += [f"    ! {x}" for x in p.why_not]
    if p.wait_conditions:
        L.append("  Buy only if (wait conditions):")
        L += [f"    → {x}" for x in p.wait_conditions]
    L.append(f"  Data fresh: {p.data_fresh}")
    if p.verdict == "PROPOSE" and p.capital_source != HYPOTHETICAL:
        L.append(f"  Before approving: python conviction_check.py {p.ticker} "
                 "--reason ... --invalidation ... --feel ...")
    L.append(f"  {p.approval}")
    return "\n".join(L)


def _parse_args(argv: list[str]) -> tuple[str | None, float | None, scfg.SwingProfile | None]:
    """Parse CLI args. Returns (ticker | None, bankroll, profile | None).

    Accepted forms:
      trade_proposal.py                              → full scan, top result
      trade_proposal.py AAPL                         → score AAPL with current account
      trade_proposal.py AAPL 37.23                   → score AAPL, hypothetical $37.23
      trade_proposal.py AAPL 37.23 speculative_sandbox
    """
    args = [a for a in argv if a not in ("-h", "--help")]
    ticker = args[0].upper() if args else None
    bankroll = None  # resolve only after the scan
    if len(args) > 1:
        try:
            bankroll = float(args[1])
        except ValueError:
            bankroll = 0.0  # invalid explicit amount cannot select live sizing
    profile = scfg.SWING_PROFILES.get(args[2]) if len(args) > 2 else None
    return ticker, bankroll, profile


if __name__ == "__main__":
    import sys
    import swing_scanner as sc

    if "-h" in sys.argv or "--help" in sys.argv:
        print("Usage: trade_proposal.py [TICKER [BANKROLL [PROFILE]]]")
        print(f"Profiles: {', '.join(scfg.SWING_PROFILES)}")
        sys.exit(0)

    ticker, bankroll, profile = _parse_args(sys.argv[1:])

    if ticker:
        print(f"Scoring {ticker}...")
        cands, bias = sc.scan(watchlist=[ticker], with_catalysts=1)
        if not cands:
            print(f"No usable data for {ticker} — delisted or insufficient history.")
            sys.exit(1)
    else:
        print("Running full scan...")
        cands, bias = sc.scan()
        if not cands:
            print("Scan returned no candidates.")
            sys.exit(1)

    # Wire the live risk gates: open-risk (with correlation) + circuit-breaker.
    proposal, ors, cs = assess_candidate(cands[0], bankroll, profile, bias.bias)
    import open_risk as _or, circuit_breaker as _cb
    print(_or.format_state(ors))
    print(_cb.format_state(cs))
    print()
    print(format_proposal(proposal))
