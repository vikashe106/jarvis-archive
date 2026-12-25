"""
Local swing alerts — research signals, never trades.

Detects state changes worth a look and writes them to a markdown report + CSV
log. Idempotent: each alert has a signature (keyed to the trading day) and is
not repeated within the same day. Optional macOS banner via osascript.

Triggers:
  - fresh setup crossing score >= 75 (actionable)
  - high-conviction setup >= 85
  - watchlist -> actionable upgrade (was <65, now >=65, fresh)
  - market bias flipped vs last run
  - open-risk now blocks new trades
  - journal proposals ready for outcome evaluation

No email/SMS. No trade execution. Run: python3 swing_alerts.py [--notify]
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import date, datetime
from pathlib import Path

STATE_FILE = Path.home() / ".swing_alerts_state.json"
LOG_FILE = Path.home() / "swing_alerts_log.csv"
REPORT_FILE = Path.home() / "swing_alerts_report.md"

ACTIONABLE = 65
GOOD = 75
HIGH = 85


def _load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text())
    except Exception:
        return {"date": "", "seen": [], "last_bias": "", "last_scores": {}}


def _save_state(s: dict) -> None:
    STATE_FILE.write_text(json.dumps(s))


def detect(cands, bias_label: str, open_risk_state=None,
           outcomes_pending: int = 0, state: dict | None = None) -> list[dict]:
    """Detect new (unseen) alerts. When `state` is injected (tests / embedded
    use) this is PURE — no disk write; only the live path (state=None, loaded
    from disk) persists the updated state."""
    injected = state is not None
    today = date.today().isoformat()
    state = state if state is not None else _load_state()
    if state.get("date") != today:
        # new day resets the seen-set but keeps last_bias/scores for flip detect
        state = {"date": today, "seen": [], "last_bias": state.get("last_bias", ""),
                 "last_scores": state.get("last_scores", {})}
    seen = set(state.get("seen", []))
    last_scores = state.get("last_scores", {})
    alerts = []

    def add(kind, ticker, msg):
        sig = f"{today}:{kind}:{ticker}"
        if sig not in seen:
            seen.add(sig)
            alerts.append({"ts": datetime.now().isoformat(timespec="seconds"),
                           "kind": kind, "ticker": ticker, "message": msg})

    for c in cands:
        if not getattr(c, "fresh", True):
            continue
        prev = last_scores.get(c.ticker, 0)
        if c.score >= HIGH and c.direction == "long":
            add("high_conviction", c.ticker,
                f"{c.ticker} high-conviction {c.score} ({c.setup_type})")
        elif c.score >= GOOD and c.direction == "long":
            add("actionable", c.ticker,
                f"{c.ticker} actionable {c.score} ({c.setup_type})")
        if prev < ACTIONABLE <= c.score:
            add("upgrade", c.ticker,
                f"{c.ticker} upgraded watch→actionable ({prev:.0f}→{c.score:.0f})")

    if state.get("last_bias") and state["last_bias"] != bias_label:
        add("bias_flip", "MARKET",
            f"Market bias flipped {state['last_bias']} → {bias_label}")

    if open_risk_state is not None and open_risk_state.new_trade_permission == "blocked":
        add("open_risk_block", "RISK", "Open-risk cap reached — new trades blocked")

    if outcomes_pending > 0:
        add("outcomes_ready", "JOURNAL",
            f"{outcomes_pending} journal proposal(s) ready for outcome eval")

    # persist updated state
    state["seen"] = list(seen)
    state["last_bias"] = bias_label
    state["last_scores"] = {c.ticker: float(c.score) for c in cands}
    if not injected:                 # only the live path persists; tests stay pure
        _save_state(state)
    return alerts


def write_outputs(alerts: list[dict]) -> None:
    if not alerts:
        return
    new = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ts", "kind", "ticker", "message"])
        if new:
            w.writeheader()
        for a in alerts:
            w.writerow(a)
    lines = [f"# Swing alerts — {date.today().isoformat()}", ""]
    lines += [f"- **{a['kind']}** · {a['ticker']} — {a['message']}" for a in alerts]
    REPORT_FILE.write_text("\n".join(lines))


def notify_macos(alerts: list[dict]) -> None:
    if not alerts:
        return
    import subprocess
    title = "Swing Alerts"
    body = f"{len(alerts)} new: " + "; ".join(a["ticker"] for a in alerts[:5])
    try:
        subprocess.run(["osascript", "-e",
                        f'display notification "{body}" with title "{title}"'],
                       check=False, timeout=5)
    except Exception:
        pass


def detect_stops(
    positions: list[dict],
    live_prices: dict[str, float],
    warn_pct: float = 0.015,
) -> list[dict]:
    """Pure function: check open positions against their stop levels.

    Fires stop_breach when price ≤ stop (exit immediately).
    Fires stop_warn when price is within warn_pct of stop (heads-up).
    Stateless — always fires when condition is true so breaches are never
    silently missed regardless of how many times the script is run.

    positions : list of {"ticker": str, "stop": float, "entry_price": float|None}
    live_prices: ticker -> current price
    """
    alerts = []
    ts = datetime.now().isoformat(timespec="seconds")
    for pos in positions:
        ticker = pos.get("ticker")
        stop = pos.get("stop")
        if not ticker or stop is None:
            continue
        price = live_prices.get(ticker)
        if not price or price <= 0:
            continue
        stop = float(stop)
        if price <= stop:
            alerts.append({
                "ts": ts, "kind": "stop_breach", "ticker": ticker,
                "message": (f"{ticker} STOP BREACH — price ${price:.2f} ≤ stop "
                            f"${stop:.2f}  [tell Claude: 'sell {ticker}']"),
            })
        elif price <= stop * (1 + warn_pct):
            pct_away = (price / stop - 1) * 100
            alerts.append({
                "ts": ts, "kind": "stop_warn", "ticker": ticker,
                "message": (f"{ticker} approaching stop — ${price:.2f}  "
                            f"stop ${stop:.2f}  ({pct_away:.1f}% away)"),
            })
    return alerts


def _open_positions(jdf) -> list[dict]:
    """Extract open positions (taken=yes, no outcome recorded) from a journal df."""
    import pandas as pd
    if jdf is None or jdf.empty:
        return []
    outcome_col = jdf.get("outcome", pd.Series(dtype=str))
    open_mask = (jdf["taken"] == "yes") & (
        outcome_col.isna() | (outcome_col.astype(str).str.strip() == "")
    )
    positions = []
    for _, row in jdf[open_mask].iterrows():
        raw_stop = row.get("stop")
        if not pd.notna(raw_stop):
            continue
        raw_ep = row.get("entry_price")
        ep = float(raw_ep) if pd.notna(raw_ep) and str(raw_ep).strip() not in ("", "nan") else None
        positions.append({"ticker": row["ticker"], "stop": float(raw_stop), "entry_price": ep})
    return positions


def _fetch_prices(tickers: list[str]) -> dict[str, float]:
    """Fetch the most recent close for each ticker via yfinance."""
    if not tickers:
        return {}
    import yfinance as yf
    data = yf.download(tickers, period="2d", progress=False, threads=False,
                       auto_adjust=True)
    prices: dict[str, float] = {}
    try:
        closes = data["Close"]
        for t in tickers:
            try:
                col = closes[t] if t in closes.columns else closes
                prices[t] = float(col.dropna().iloc[-1])
            except Exception:
                pass
    except Exception:
        pass
    return prices


def run(notify: bool = False) -> list[dict]:
    import swing_scanner as sc
    import open_risk as orisk
    import swing_journal as sj
    import trade_proposal as tp
    cands, bias = sc.scan(with_catalysts=4)
    ors = orisk.from_journal_taken(tp.live_bankroll() or 0.0)
    jdf = sj.load_journal()
    pending = 0 if jdf.empty else len(jdf)
    alerts = detect(cands, bias.bias, ors, pending)

    # Stop monitoring — fires unconditionally so breaches are never suppressed
    positions = _open_positions(jdf)
    if positions:
        live = _fetch_prices([p["ticker"] for p in positions])
        alerts += detect_stops(positions, live)

    write_outputs(alerts)
    if notify:
        notify_macos(alerts)
    return alerts


if __name__ == "__main__":
    alerts = run(notify="--notify" in sys.argv)
    if alerts:
        print(f"{len(alerts)} new alert(s):")
        for a in alerts:
            print(f"  [{a['kind']}] {a['message']}")
    else:
        print("No new alerts (or all already seen today).")
