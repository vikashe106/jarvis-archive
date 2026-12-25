"""
Sandbox pre-execution checklist and approval-block generator.

The ONLY account that can receive orders is SANDBOX_ACCOUNT (agentic_allowed=True,
nickname "Agentic"). This module validates a proposed order against sandbox
risk rules and generates a human-readable approval block that Claude presents
before placing anything.

The actual broker calls (review_equity_order, place_equity_order) are made
by Claude in-session via the Robinhood MCP — not by this module. This module
handles: pre-trade validation, approval-block generation, and post-fill journal
logging.

Hard rules baked in:
  - Only SANDBOX_ACCOUNT ever receives an order.
  - Size is capped at max(buying_power, max_position_pct × bankroll).
  - Every order gets a UUID ref_id for idempotency.
  - Entry = limit order (whole shares) OR fractional market (regular hours only).
  - Stop = separate GTC stop_market placed after entry confirms.
  - Journal entry written before order is placed (intent log), updated after fill.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime

import swing_config as scfg

from jarvis_accounts import RH_SANDBOX_ACCOUNT, require

SANDBOX_ACCOUNT = RH_SANDBOX_ACCOUNT   # the ONLY account Claude may place orders on (~/.jarvis.env)


@dataclass
class PreExecutionResult:
    ok: bool
    ticker: str
    side: str                       # "buy" | "sell"
    order_type: str                 # "market" (fractional) | "limit" (whole)
    shares: float
    entry_limit: float | None       # None for market orders
    stop: float
    target1: float
    target2: float
    risk_reward: float
    max_dollar_risk: float
    buying_power: float
    ref_id: str
    blocked_reason: str = ""
    warnings: list[str] = field(default_factory=list)


def pre_check(
    ticker: str,
    side: str,
    shares_raw: float,          # from trade_proposal
    entry_price: float,         # current ask / mid
    stop: float,
    target1: float,
    target2: float,
    risk_reward: float,
    buying_power: float,
    profile: scfg.SwingProfile | None = None,
    circuit_state=None,
    prefer_whole_shares: bool = True,
) -> PreExecutionResult:
    """Validate a proposed order against sandbox risk rules.

    Returns PreExecutionResult with ok=False and blocked_reason if any hard
    constraint is violated; otherwise ok=True with final share count and
    order type determined.

    prefer_whole_shares: when the risk-sized position rounds down to >= 1
    whole share, size DOWN to that whole-share count instead of buying the
    exact fractional amount. Robinhood cannot hold a GTC stop on a fractional
    position (confirmed live 2026-06-13 — see position_review.py), so a
    fractional buy leaves the position with a MONITORED-only stop that
    depends on someone actually checking it. Flooring to a whole share costs
    a little precision on the risk-based size (always smaller, never larger
    — conservative) in exchange for a real broker-side stop. Only falls back
    to fractional when the stock's price is too high for the allocated
    dollar risk to reach even 1 whole share.
    """
    profile = profile or scfg.SWING_PROFILES["speculative_sandbox"]
    warnings: list[str] = []

    # Hard guards
    # Loss circuit-breaker takes precedence over everything: if a daily/weekly
    # loss or drawdown limit is tripped, no order is allowed through.
    if circuit_state is not None and circuit_state.paused:
        return PreExecutionResult(ok=False, ticker=ticker, side=side,
            order_type="", shares=0, entry_limit=None, stop=stop,
            target1=target1, target2=target2, risk_reward=risk_reward,
            max_dollar_risk=0, buying_power=buying_power,
            ref_id=str(uuid.uuid4()),
            blocked_reason="Loss circuit-breaker tripped — "
                           + "; ".join(circuit_state.reasons))

    if entry_price <= 0:
        return PreExecutionResult(ok=False, ticker=ticker, side=side,
            order_type="", shares=0, entry_limit=None, stop=stop,
            target1=target1, target2=target2, risk_reward=risk_reward,
            max_dollar_risk=0, buying_power=buying_power,
            ref_id=str(uuid.uuid4()),
            blocked_reason="Entry price ≤ 0 — fetch a live quote first.")

    if stop >= entry_price and side == "buy":
        return PreExecutionResult(ok=False, ticker=ticker, side=side,
            order_type="", shares=0, entry_limit=None, stop=stop,
            target1=target1, target2=target2, risk_reward=risk_reward,
            max_dollar_risk=0, buying_power=buying_power,
            ref_id=str(uuid.uuid4()),
            blocked_reason=f"Stop ${stop:.2f} ≥ entry ${entry_price:.2f} — invalid.")

    if risk_reward < profile.min_risk_reward:
        warnings.append(f"R:R {risk_reward:.2f} < profile min {profile.min_risk_reward} "
                        f"— proceeding at your explicit request.")

    # Size: cap at (buying power) AND (max_position_pct × buying_power)
    max_by_position = profile.max_position_pct * buying_power / entry_price
    max_by_bp = buying_power / entry_price
    shares = min(shares_raw, max_by_position, max_by_bp)
    shares = round(shares, 6)

    if shares <= 0:
        return PreExecutionResult(ok=False, ticker=ticker, side=side,
            order_type="", shares=0, entry_limit=None, stop=stop,
            target1=target1, target2=target2, risk_reward=risk_reward,
            max_dollar_risk=0, buying_power=buying_power,
            ref_id=str(uuid.uuid4()),
            blocked_reason="Position size rounds to 0 — insufficient buying power.")

    whole_floor = int(shares)
    if prefer_whole_shares and whole_floor >= 1 and abs(shares - whole_floor) > 0.001:
        warnings.append(
            f"Sized down from {shares:.4f} to {whole_floor} whole share(s) so "
            f"a real GTC stop can be placed — Robinhood can't hold a stop on "
            f"fractional shares."
        )
        shares = float(whole_floor)

    position_dollars = round(shares * entry_price, 6)
    if position_dollars > buying_power + 0.01:  # half-cent tolerance for float drift
        return PreExecutionResult(ok=False, ticker=ticker, side=side,
            order_type="", shares=0, entry_limit=None, stop=stop,
            target1=target1, target2=target2, risk_reward=risk_reward,
            max_dollar_risk=0, buying_power=buying_power,
            ref_id=str(uuid.uuid4()),
            blocked_reason=f"Position ${position_dollars:.2f} exceeds buying "
                           f"power ${buying_power:.2f}.")

    max_dollar_risk = shares * abs(entry_price - stop)

    # Order type: fractional market if shares are non-integer; limit otherwise.
    whole_shares = int(shares)
    is_fractional = abs(shares - whole_shares) > 0.001
    if is_fractional:
        order_type = "market"        # fractional only on market/regular_hours
        entry_limit = None
        warnings.append(
            "Fractional shares → market order (regular hours only). Robinhood "
            "CANNOT hold a GTC stop on this position — the stop is MONITORED "
            "only. You must check it and sell manually if price closes "
            "through the stop; nothing enforces it automatically."
        )
    else:
        order_type = "limit"
        entry_limit = round(entry_price * 1.001, 2)  # marketable limit: ask + 0.1%
        shares = float(whole_shares)

    if side == "buy" and buying_power - position_dollars < 1.00:
        warnings.append("< $1.00 cash remaining after fill — no room for a stop order.")

    return PreExecutionResult(
        ok=True, ticker=ticker, side=side, order_type=order_type,
        shares=shares, entry_limit=entry_limit,
        stop=round(stop, 2), target1=round(target1, 2), target2=round(target2, 2),
        risk_reward=risk_reward, max_dollar_risk=round(max_dollar_risk, 2),
        buying_power=buying_power, ref_id=str(uuid.uuid4()), warnings=warnings,
    )


def format_approval_block(r: PreExecutionResult) -> str:
    """Generate the human-readable block Claude shows before placing the order."""
    lines = [
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        f"  SANDBOX ORDER — PENDING YOUR APPROVAL",
        f"  Account: Agentic (••••{SANDBOX_ACCOUNT[-4:]})",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        f"  Ticker  : {r.ticker}",
        f"  Side    : {r.side.upper()}",
        f"  Shares  : {r.shares}  ({r.order_type} order)",
    ]
    if r.entry_limit:
        lines.append(f"  Limit   : ${r.entry_limit:.2f}  (marketable)")
    else:
        lines.append(f"  Type    : market (fractional, regular hours)")
    if r.order_type == "limit":
        stop_line = f"  Stop    : ${r.stop:.2f}  (GTC stop-market — placed automatically after fill via build_stop_order())"
    else:
        stop_line = f"  Stop    : ${r.stop:.2f}  (⚠ MONITORED ONLY — no broker-side stop on fractional shares; must be sold manually)"
    lines += [
        stop_line,
        f"  Target1 : ${r.target1:.2f}",
        f"  Target2 : ${r.target2:.2f}",
        f"  R:R     : {r.risk_reward:.2f}",
        f"  Max $risk: ${r.max_dollar_risk:.2f}",
        f"  Buying power remaining: ${r.buying_power:.2f}",
    ]
    if r.warnings:
        lines.append("")
        for w in r.warnings:
            lines.append(f"  ⚠  {w}")
    lines += [
        "",
        "  Reply 'execute' / 'approved' / 'go' to place.",
        "  Any other reply cancels.",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
    ]
    return "\n".join(lines)


def is_approval(text: str) -> bool:
    """Return True if the user's reply is an unambiguous execution approval."""
    t = text.strip().lower()
    return any(t.startswith(w) for w in (
        "execute", "approved", "go", "yes go", "place it", "place the",
        "do it", "confirm", "yes, execute", "yes execute",
    ))


def build_stop_order(r: PreExecutionResult, account_number: str = SANDBOX_ACCOUNT) -> dict | None:
    """Build the place_equity_order kwargs for the protective stop that must
    follow a filled entry.

    Only meaningful for whole-share fills (r.order_type == "limit") — Robinhood
    cannot hold a GTC stop_market on a fractional position, so this returns
    None for fractional fills. The caller (Claude, in-session) must treat a
    None return as a signal to fall back to manual/monitored tracking instead
    of silently skipping stop protection, which is what happened live on
    2026-06-11 (MRVL/LRCX/FTNT bought fractional, no stop ever followed up).
    """
    if r.order_type != "limit" or not r.ok:
        return None
    require(account_number, "RH_SANDBOX_ACCOUNT")
    return {
        "account_number": account_number,
        "symbol": r.ticker,
        "side": "sell" if r.side == "buy" else "buy",
        "type": "stop_market",
        "stop_price": f"{r.stop:.2f}",
        "quantity": f"{int(r.shares)}",
        "time_in_force": "gtc",
        "ref_id": str(uuid.uuid4()),
    }


def format_fill_log(r: PreExecutionResult, fill_price: float,
                    fill_time: str = "") -> str:
    fill_time = fill_time or datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    cost = round(r.shares * fill_price, 2)
    return (f"FILL  {fill_time}  {r.ticker}  {r.side.upper()}  "
            f"{r.shares} sh @ ${fill_price:.2f}  (${cost:.2f})  "
            f"stop=${r.stop:.2f}  ref={r.ref_id[:8]}")


if __name__ == "__main__":
    # Demo
    r = pre_check("SMH", "buy", 0.25, 240.0, 232.0, 264.0, 280.0, 3.0, 37.23)
    if r.ok:
        print(format_approval_block(r))
    else:
        print(f"BLOCKED: {r.blocked_reason}")
