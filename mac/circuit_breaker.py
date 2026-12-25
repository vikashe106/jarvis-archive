"""
Loss circuit-breaker enforcement.

Every swing profile carries max_daily_loss / max_weekly_loss / max_drawdown_pause
(swing_config.py), but until now nothing CHECKED them — they were decorative.
This module turns them into an actual gate: when realized losses breach a
profile limit, new entries are paused (verdict NO-TRADE / sandbox order blocked).

Discipline mirrored from the rest of the tool:
  - Pure `evaluate(...)` works on already-computed P&L fractions (fully testable).
  - `from_equity(...)` derives those fractions from equity snapshots.
  - `from_state(...)` reads ~/.swing_pnl_state.json (which Claude can write from
    the broker MCP). If the file is ABSENT, the breaker is honest: it does NOT
    fabricate a P&L, does NOT auto-pause, but flags itself `incomplete` so the
    proposal layer can warn "breakers are blind." Same pattern as the Robinhood
    read-only export in open_risk.py.

Nothing here trades.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import swing_config as scfg

STATE_FILE = Path.home() / ".swing_pnl_state.json"


@dataclass
class CircuitState:
    paused: bool
    daily_pnl_frac: float | None
    weekly_pnl_frac: float | None
    drawdown_frac: float | None
    triggers: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    incomplete: bool = False
    as_of: str = ""


def evaluate(daily_pnl_frac: float | None,
             weekly_pnl_frac: float | None,
             drawdown_frac: float | None,
             profile: scfg.SwingProfile | None = None) -> CircuitState:
    """Trip the breaker on any breached limit.

    Sign conventions:
      daily_pnl_frac / weekly_pnl_frac: signed fraction of bankroll
        (negative = loss). Tripped when loss >= the profile limit.
      drawdown_frac: POSITIVE fraction below peak equity (0.12 = 12% down).
        Tripped when drawdown >= max_drawdown_pause.
    Any None input is simply not evaluated (not a trip), and marks `incomplete`.
    """
    profile = profile or scfg.get_active_swing_profile()
    triggers, reasons = [], []
    incomplete = False

    if daily_pnl_frac is None:
        incomplete = True
    elif daily_pnl_frac <= -profile.max_daily_loss:
        triggers.append("daily_loss")
        reasons.append(f"daily P&L {daily_pnl_frac:+.1%} ≤ -{profile.max_daily_loss:.1%} "
                       f"daily-loss limit")

    if weekly_pnl_frac is None:
        incomplete = True
    elif weekly_pnl_frac <= -profile.max_weekly_loss:
        triggers.append("weekly_loss")
        reasons.append(f"weekly P&L {weekly_pnl_frac:+.1%} ≤ -{profile.max_weekly_loss:.1%} "
                       f"weekly-loss limit")

    if drawdown_frac is None:
        incomplete = True
    elif drawdown_frac >= profile.max_drawdown_pause:
        triggers.append("drawdown")
        reasons.append(f"drawdown {drawdown_frac:.1%} ≥ {profile.max_drawdown_pause:.1%} "
                       f"pause threshold")

    paused = bool(triggers)
    if paused:
        reasons.insert(0, "TRADING PAUSED — loss circuit-breaker tripped:")
    elif incomplete:
        reasons.append("P&L inputs incomplete — breaker could not fully evaluate.")
    return CircuitState(
        paused=paused, daily_pnl_frac=daily_pnl_frac,
        weekly_pnl_frac=weekly_pnl_frac, drawdown_frac=drawdown_frac,
        triggers=triggers, reasons=reasons, incomplete=incomplete,
        as_of=datetime.now().date().isoformat(),
    )


def from_equity(current_equity: float, day_start_equity: float | None = None,
                week_start_equity: float | None = None,
                peak_equity: float | None = None,
                profile: scfg.SwingProfile | None = None) -> CircuitState:
    """Derive the P&L fractions from equity snapshots, then evaluate."""
    def frac(start):
        return (current_equity / start - 1) if start and start > 0 else None
    daily = frac(day_start_equity)
    weekly = frac(week_start_equity)
    dd = ((peak_equity - current_equity) / peak_equity
          if peak_equity and peak_equity > 0 and current_equity < peak_equity
          else (0.0 if peak_equity else None))
    return evaluate(daily, weekly, dd, profile)


def from_state(path: Path | None = None,
               profile: scfg.SwingProfile | None = None) -> CircuitState:
    """Read ~/.swing_pnl_state.json. Accepts either precomputed fractions
    (daily_pnl_frac/weekly_pnl_frac/drawdown_frac) or equity snapshots
    (current_equity/day_start_equity/week_start_equity/peak_equity).

    File ABSENT -> not paused, flagged incomplete (breaker is blind, says so).
    """
    path = Path(path or STATE_FILE)
    if not path.exists():
        st = evaluate(None, None, None, profile)
        st.reasons = [f"P&L state unavailable ({path.name}) — circuit-breaker not "
                      f"evaluated. Not auto-paused; write daily/weekly P&L there "
                      f"(Claude can export from the broker MCP) to enable it."]
        st.incomplete = True
        return st
    try:
        d = json.loads(path.read_text())
    except Exception as e:
        st = evaluate(None, None, None, profile)
        st.reasons = [f"P&L state parse error: {e}"]
        st.incomplete = True
        return st
    if "current_equity" in d:
        return from_equity(
            float(d["current_equity"]),
            d.get("day_start_equity"), d.get("week_start_equity"),
            d.get("peak_equity"), profile)
    return evaluate(d.get("daily_pnl_frac"), d.get("weekly_pnl_frac"),
                    d.get("drawdown_frac"), profile)


def format_state(s: CircuitState) -> str:
    head = ("⛔ PAUSED" if s.paused else
            "… incomplete" if s.incomplete else "✓ clear")
    L = [f"  CIRCUIT BREAKER: {head}  (as of {s.as_of})"]
    for r in s.reasons:
        L.append(f"    - {r}")
    return "\n".join(L)


if __name__ == "__main__":
    prof = scfg.get_active_swing_profile()
    print(format_state(from_state(profile=prof)))
    print()
    # Demo trip
    print(format_state(evaluate(-0.04, -0.01, 0.05, prof)))
