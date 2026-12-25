"""
Core/satellite capital-allocation policy for the Robinhood Agentic sandbox
(account RH_SANDBOX_ACCOUNT) -- the only account real money trades through.

Why 80% core / 20% satellite, not an arbitrary split: core_overlay_sim.py's
own recommend() -- backed by this project's edge research (edge_research.py,
final_exam_backtest.py) -- found no active-sleeve weight above ~20% beats a
passive core on Calmar/Sharpe, because no technical entry signal has shown
OOS alpha. The core is the safety net; the satellite is where high-upside
swing/momentum bets are allowed to run, sized against the SATELLITE dollars
only, never the whole account.

Reuses terminal.drift_report for the actual band math (same 5/25 rule
already used for the taxable/Roth accounts) instead of a second
implementation.
"""

from __future__ import annotations

CORE_TICKER = "VOO"
CORE_PCT = 0.80


def core_weight(total_equity: float, core_value: float) -> float:
    return core_value / total_equity if total_equity > 0 else 0.0


def core_drift(total_equity: float, core_value: float,
               core_pct: float = CORE_PCT) -> dict:
    """5/25-band drift check for the passive core sleeve. Returns the single
    drift_report row for CORE_TICKER (ticker/current/target/drift/action/side)."""
    import terminal
    w = core_weight(total_equity, core_value)
    rows = terminal.drift_report({CORE_TICKER: w}, {CORE_TICKER: core_pct})
    return rows[0]


def satellite_bankroll(total_equity: float, core_value: float) -> float:
    """Dollars actually available for swing sizing -- the core sleeve is
    off-limits to trade_proposal/sandbox_executor by design. Use THIS, not
    raw account equity, as the `bankroll` argument to build_proposal() /
    pre_check() -- otherwise a "4% risk" high-conviction trade silently means
    4% of the WHOLE account instead of 4% of the intended 20% sleeve."""
    return max(0.0, total_equity - core_value)


def exclude_core(positions: list, core_ticker: str = CORE_TICKER) -> list:
    """Filter a positions list (dicts with a 'ticker' key, or objects with a
    .ticker attribute -- e.g. open_risk.OpenPosition) to drop the passive
    core holding before it reaches open_risk.aggregate(). The core has no
    stop by design and must never trip the "unknown stop -> reduced" gate or
    be double-counted as swing risk."""
    out = []
    for p in positions:
        tk = p.get("ticker") if isinstance(p, dict) else getattr(p, "ticker", None)
        if tk != core_ticker:
            out.append(p)
    return out


def format_core_status(total_equity: float, core_value: float,
                       core_pct: float = CORE_PCT) -> str:
    d = core_drift(total_equity, core_value, core_pct)
    sat = satellite_bankroll(total_equity, core_value)
    lines = [f"  CORE ({CORE_TICKER}): {d['current']:.1%} of account "
            f"(target {d['target']:.0%}, 5/25 band)"]
    if d["action"] == "hold":
        lines.append("  -> within band, no core rebalance needed.")
    elif d["side"] == "add":
        lines.append(f"  -> BUY MORE {CORE_TICKER} (drift {d['drift']:+.1%} below target).")
    else:
        lines.append(f"  -> TRIM {CORE_TICKER} (drift {d['drift']:+.1%} above target).")
    lines.append(f"  Satellite (active sleeve): ${sat:,.2f} "
                f"({1 - d['current']:.1%} of account) -- this is the swing bankroll, "
                f"not total account equity.")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_core_status(2038.39, 1500.0))
    print()
    print(format_core_status(2038.39, 1900.0))
