"""
Account P&L state — the real-equity feed for the circuit-breaker and the live
bankroll.

Writes ~/.swing_pnl_state.json with:
  current_equity     -> trade_proposal.live_bankroll (no more phantom $10k)
  day_start_equity / week_start_equity / peak_equity
                     -> circuit_breaker.from_state (daily/weekly loss, drawdown)

Claude fetches equity via the Robinhood MCP (READ-ONLY: get_portfolio /
get_accounts) and calls update(); this module owns the file bookkeeping (roll
the day/week references on calendar boundaries, ratchet the peak) so it is
reproducible and testable. Nothing here trades or contacts the broker.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

STATE_FILE = Path.home() / ".swing_pnl_state.json"


def read(path: Path | None = None) -> dict:
    try:
        return json.loads((path or STATE_FILE).read_text())
    except Exception:
        return {}


def _iso_week(d: date) -> str:
    c = d.isocalendar()
    return f"{c[0]}-{c[1]:02d}"


def update(current_equity: float, path: Path | None = None,
           today: date | None = None) -> dict:
    """Record current equity, rolling the day/week start references on calendar
    boundaries and ratcheting the peak. The first call seeds every reference to
    the current equity (zero P&L, zero drawdown) — an honest cold start."""
    path = Path(path or STATE_FILE)
    today = today or date.today()
    s = read(path)
    prev_equity = s.get("current_equity", current_equity)

    if s.get("date") != today.isoformat():          # new day (or first run)
        s["day_start_equity"] = prev_equity
    if s.get("iso_week") != _iso_week(today):        # new ISO week (or first run)
        s["week_start_equity"] = prev_equity

    s["current_equity"] = float(current_equity)
    s["peak_equity"] = max(float(s.get("peak_equity", current_equity)),
                           float(current_equity))
    s["date"] = today.isoformat()
    s["iso_week"] = _iso_week(today)
    s["updated"] = datetime.now().isoformat(timespec="seconds")
    path.write_text(json.dumps(s, indent=2))
    return s


def format_state(s: dict) -> str:
    if not s:
        return "  P&L state: empty (run pnl_state.update with current equity)."
    eq = s.get("current_equity")
    day = s.get("day_start_equity"); wk = s.get("week_start_equity")
    pk = s.get("peak_equity")
    def pct(start):
        return f"{(eq / start - 1):+.2%}" if start else "n/a"
    dd = (pk - eq) / pk if pk else 0.0
    return (f"  Equity ${eq:,.2f} | day {pct(day)} | week {pct(wk)} | "
            f"drawdown {dd:.1%} (peak ${pk:,.2f}) | as of {s.get('date')}")


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        s = update(float(args[0]))
        print("Updated P&L state:")
    else:
        s = read()
    print(format_state(s))
