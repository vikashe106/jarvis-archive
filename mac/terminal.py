"""
The daily decision orchestrator — the "PM" that turns the whole stack into one
end-of-day answer to: should I hold? reallocate? how much into name X?

It chains the desks in dependency order: live state -> regime -> risk posture ->
drift/rebalance -> (on demand) single-name evaluation + RISK-BUDGET sizing ->
governance gate -> one memo, each line carrying a confidence + the standing
no-validated-edge caveat. Decisions are logged for live-forward evidence.

Honesty design (this is the whole point):
  - Hold/rebalance answers are HIGH confidence (drift vs targets + regime + risk).
  - "How much into X" returns a RISK BUDGET, never an expected-return claim — the
    system has no validated entry edge, and the memo says so every time.
  - Anything wanting to raise size must be ADOPTED by research_governance. Today
    nothing is, so single-name answers are capped to the small active sleeve.

Pure functions (`risk_budget`, `drift_report`, `build_memo`, `log_decision`) are
unit-tested. `run()` gathers live inputs defensively (one bad lens never kills
the memo), and is fed live portfolio state by Claude via Robinhood MCP.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

DECISION_LOG = Path.home() / ".decision_journal.csv"
HARD_SINGLE_CAP = 0.25          # the account-wide single-position cap (never exceed)
SLEEVE_CAP = 0.15               # active sleeve ceiling until live-forward evidence
DRIFT_ABS = 0.05                # 5pp absolute  } the 5/25 rebalancing band
DRIFT_REL = 0.25                # 25% relative  }


@dataclass
class RiskBudget:
    ticker: str
    risk_pct: float            # fraction of bankroll risked at the stop
    dollars_at_risk: float
    shares: float
    position_pct: float        # resulting position as fraction of bankroll
    position_dollars: float
    stop_price: float
    capped_by: str             # what bound the size (risk / max_position / 25% / sleeve)
    note: str = ("RISK BUDGET — not an expected-return claim. No validated entry "
                 "edge supports going larger.")


def risk_budget(bankroll: float, price: float, atr: float, *,
                risk_per_trade: float = 0.0075, max_position_pct: float = 0.15,
                stop_mult: float = 1.5) -> RiskBudget:
    """How much to put into a name, sized by RISK (not conviction). shares =
    risk$ / stop-distance, then capped by max_position_pct, the 25% hard cap, and
    the sleeve ceiling. Returns 0 size if inputs are unusable."""
    if price <= 0 or atr <= 0 or bankroll <= 0:
        return RiskBudget("?", risk_per_trade, 0, 0, 0, 0, 0, "invalid inputs (no size)")
    stop_dist = stop_mult * atr
    dollars_at_risk = risk_per_trade * bankroll
    shares = dollars_at_risk / stop_dist
    pos_dollars = shares * price
    pos_pct = pos_dollars / bankroll
    cap_pct, capped_by = min(max_position_pct, HARD_SINGLE_CAP, SLEEVE_CAP), "risk"
    if pos_pct > cap_pct:
        capped_by = ("25% hard cap" if cap_pct == HARD_SINGLE_CAP else
                     "sleeve ceiling" if cap_pct == SLEEVE_CAP else "max_position")
        pos_pct = cap_pct
        pos_dollars = cap_pct * bankroll
        shares = pos_dollars / price
        dollars_at_risk = shares * stop_dist          # actual risk after the cap
    return RiskBudget("?", risk_per_trade, dollars_at_risk, shares, pos_pct,
                      pos_dollars, price - stop_dist, capped_by)


def drift_report(weights: dict, targets: dict) -> list[dict]:
    """Per-name drift vs target with the 5/25 action band. weights/targets are
    {ticker: fraction}. Action = REBALANCE only if drift >= 5pp absolute OR
    >= 25% relative (prefer new-cash fixes over taxable sells — flagged)."""
    out = []
    for t in sorted(set(weights) | set(targets)):
        cur, tgt = weights.get(t, 0.0), targets.get(t, 0.0)
        d = cur - tgt
        rel = abs(d) / tgt if tgt > 0 else (1.0 if cur > 0 else 0.0)
        act = "REBALANCE" if (abs(d) >= DRIFT_ABS or rel >= DRIFT_REL) else "hold"
        out.append({"ticker": t, "current": cur, "target": tgt, "drift": d,
                    "action": act, "side": ("trim" if d > 0 else "add") if act == "REBALANCE" else ""})
    return out


def sector_concentration(positions, sector_of, threshold: float = 0.40) -> dict:
    """Equity-weighted exposure by sector + flags for any sector over `threshold`.
    positions: [{'ticker','value'}]; sector_of: ticker->sector (or None)."""
    total = sum(p["value"] for p in positions) or 1.0
    by: dict = {}
    for p in positions:
        sec = sector_of(p["ticker"]) or "other"
        by[sec] = by.get(sec, 0.0) + p["value"]
    weights = {s: v / total for s, v in by.items()}
    flags = [f"sector concentration: {s} is {w:.0%} of equity (> {threshold:.0%})"
             for s, w in sorted(weights.items(), key=lambda x: -x[1]) if w > threshold]
    return {"weights": weights, "flags": flags}


def build_memo(*, state_line: str, regime: str, regime_ok: bool, risk_line: str,
               drift: list[dict], adopted_signals: list[str],
               named: dict | None = None, flags: list | None = None,
               holds: list[dict] | None = None,
               core_line: str | None = None) -> str:
    """Assemble the end-of-day memo from already-computed inputs (pure)."""
    L = [f"=== DAILY DECISION MEMO  {datetime.now():%Y-%m-%d %H:%M} ===",
         state_line, f"REGIME: {regime}  ({'risk-on permitted' if regime_ok else 'RISK-OFF / no new buys'})",
         f"RISK: {risk_line}", ""]
    if core_line:
        L.append("CORE / SATELLITE:")
        L.append(core_line)
        L.append("")
    if flags:
        L.append("RISK FLAGS:")
        L += [f"    ⚠ {f}" for f in flags]
        L.append("")
    if holds:
        L.append("HOLDINGS REVIEW:")
        for h in holds:
            L.append(f"    {h['ticker']:<6} {h['weight']:>5.1%}  {h.get('unreal','')}  "
                     f"→ {h['note']}")
        L.append("")
    # hold vs rebalance (high confidence)
    acts = [d for d in drift if d["action"] == "REBALANCE"]
    if not acts:
        L.append("PORTFOLIO: HOLD — within the 5/25 rebalance band. [confidence: HIGH]")
    else:
        L.append("PORTFOLIO: REBALANCE — drifted beyond the 5/25 band: [confidence: HIGH]")
        for d in acts:
            L.append(f"    {d['side'].upper()} {d['ticker']}: {d['current']:.0%} "
                     f"vs target {d['target']:.0%} (drift {d['drift']:+.0%})")
        L.append("    (prefer new-cash fixes over taxable sells where possible.)")
    # single-name answer (low confidence on timing — risk-budget only)
    if named:
        rb = named["budget"]
        L += ["", f"NAME: {named['ticker']} — {named['verdict']}  [confidence: "
              f"{named.get('confidence', 'LOW on entry timing')}]",
              f"    {named.get('context', '')}"]
        if not regime_ok:
            L.append("    regime is RISK-OFF → no new entry regardless of the name.")
        elif rb.shares > 0:
            L.append(f"    IF you act: risk {rb.risk_pct:.2%} = ${rb.dollars_at_risk:,.0f}, "
                     f"~{rb.shares:.2f} sh, position {rb.position_pct:.0%} "
                     f"(${rb.position_dollars:,.0f}), stop ${rb.stop_price:.2f}. "
                     f"Capped by: {rb.capped_by}.")
        L.append(f"    {rb.note}")
    # governance footer (the honesty anchor)
    L += ["", f"ADOPTED edge signals: {adopted_signals or 'NONE'} — "
          "no validated entry alpha, so single-name calls are risk-managed bets, "
          "not predictions. Insider buying = watchlist context only."]
    return "\n".join(L)


def log_decision(memo: str, summary: str, path: Path = DECISION_LOG) -> None:
    """Append the day's decision for live-forward evidence + later reconciliation."""
    new = not path.exists()
    try:
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["ts", "summary", "memo"])
            w.writerow([datetime.now().isoformat(), summary, memo.replace("\n", " | ")])
    except Exception:
        pass


def _safe(fn, default):
    try:
        return fn()
    except Exception as e:
        return default


def suggest_stop(ticker: str, stop_mult: float = 1.5):
    """Suggest a protective ATR stop for an EXISTING holding (which may have none).
    Returns (stop_price, atr, current, risk_pct) or None. Network at the edge via
    position_review.fetch_position_context; honest None if data is unavailable."""
    try:
        import position_review as pr
        ctx = pr.fetch_position_context(ticker)
        if not ctx or not ctx.get("atr") or not ctx.get("current"):
            return None
        cur, atr = ctx["current"], ctx["atr"]
        stop = cur - stop_mult * atr
        return stop, atr, cur, (cur - stop) / cur if cur > 0 else None
    except Exception:
        return None


def run(state, targets: dict | None = None, named: dict | None = None,
        equity_positions: list[dict] | None = None, with_stops: bool = False,
        core_value: float | None = None) -> str:
    """LIVE orchestration: persist canonical state, gather regime + risk + drift/
    concentration defensively (one bad lens never kills the memo), build the memo,
    and log the decision. `state` is a daily_state.PortfolioState; Claude feeds it
    from Robinhood MCP. `equity_positions` = [{'ticker','value','weight','unreal'}].
    `core_value` = current dollar value of the sandbox_core.CORE_TICKER (VOO)
    holding, when the account runs the 80/20 core/satellite split -- when
    provided, the memo reports core drift + the satellite bankroll available
    for swing sizing (see sandbox_core.py)."""
    import daily_state as ds
    import research_governance as rg
    ds.write_state(state)

    # regime
    mb = _safe(lambda: __import__("market_bias").fetch(), None)
    regime = getattr(mb, "bias", "unknown")
    regime_ok = regime in ("bullish", "neutral")

    # circuit / bankroll
    cb = _safe(lambda: __import__("circuit_breaker").from_state(), None)
    bankroll = getattr(state, "total_equity", 0.0)
    risk_line = (f"circuit {'PAUSED' if getattr(cb,'paused',False) else 'clear'}; "
                 f"bankroll ${bankroll:,.2f}")

    # concentration (over equity positions)
    flags, holds = [], []
    eqp = equity_positions or []
    if eqp:
        sg = _safe(lambda: __import__("swing_config").SECTOR_GROUP, {})
        conc = sector_concentration(eqp, lambda t: sg.get(t), threshold=0.40)
        flags += conc["flags"]
        for p in sorted(eqp, key=lambda x: -x.get("value", 0)):
            ss = suggest_stop(p["ticker"]) if with_stops else None
            if ss:
                stop, _atr, cur, riskpct = ss
                note = (f"HOLD; SET STOP ~${stop:.2f} (−{riskpct:.0%} from ${cur:.2f}, "
                        f"1.5×ATR)" if regime_ok else
                        f"regime risk-off — protect: stop ~${stop:.2f}")
            else:
                note = ("hold (discretionary; NO STOP SET — set one)" if regime_ok
                        else "regime risk-off — tighten/derisk")
            holds.append({"ticker": p["ticker"], "weight": p.get("weight", 0),
                          "unreal": p.get("unreal", ""), "note": note})

    drift = drift_report({p["ticker"]: p.get("weight", 0) for p in eqp}, targets) if targets else []

    core_line = None
    if core_value is not None and bankroll > 0:
        core_line = _safe(lambda: __import__("sandbox_core")
                          .format_core_status(bankroll, core_value), None)

    memo = build_memo(state_line=__import__("daily_state").format_state(state).split("\n")[1].strip(),
                      regime=regime, regime_ok=regime_ok, risk_line=risk_line,
                      drift=drift, adopted_signals=rg.adopted_signals(),
                      named=named, flags=flags, holds=holds, core_line=core_line)
    log_decision(memo, f"regime={regime}; bankroll=${bankroll:,.0f}; "
                 f"positions={[p['ticker'] for p in eqp]}")
    return memo


def main() -> int:
    # offline demo of the memo assembly (live run is fed by MCP state + market_bias)
    import research_governance as rg
    drift = drift_report({"QQQ": 0.30, "VTV": 0.20, "SGOV": 0.10},
                         {"QQQ": 0.25, "VTV": 0.25, "VBR": 0.20, "XLE": 0.15, "SGOV": 0.15})
    rb = risk_budget(1000, 50, 2.0)
    named = {"ticker": "NVDA", "verdict": "WATCH, not buy",
             "context": "regime ok, valuation rich, no validated entry edge", "budget": rb}
    memo = build_memo(state_line="PORTFOLIO @ demo: $1,000 equity, 70% invested",
                      regime="bullish", regime_ok=True,
                      risk_line="circuit clear; open-risk 8% of budget",
                      drift=drift, adopted_signals=rg.adopted_signals(), named=named)
    print(memo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
