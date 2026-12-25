"""E6: what real fills actually cost, measured against the SIP quote. Read-only.

    python scripts/measure_real_fills.py

Pulls every filled equity order from the operator's Robinhood accounts through
the read-only client, and matches each EXECUTION to the consolidated (SIP) best
bid/offer in force at that moment (Alpaca historical quotes, free tier):

    effective cost (bps) = side x (fill price - mid) / mid x 1e4     (+ = paid)
    quoted half-spread   = (ask - bid) / 2 / mid x 1e4
    arrival shortfall    = side x (fill - mid at order creation) / mid  (immediate orders only)

Nothing is dropped for being inconvenient: an execution with no quote within
QUOTE_WINDOW before it is kept as "unmatched", never guessed. Sandbox fills are
never mixed in (they are simulated). Output: data/research/fills/fills.jsonl
(one row per execution) and summary.json. The pooled 21.6 bps round-trip
baseline stays in force until a pre-registered comparison says otherwise.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DATA = Path(r"C:\Users\you\jarvis\data")
OUT = DATA / "research" / "fills"
QUOTE_WINDOW = dt.timedelta(seconds=5)


def _alpaca_headers() -> dict[str, str]:
    from dotenv import dotenv_values

    v = dotenv_values(DATA.parent / ".env")
    return {"APCA-API-KEY-ID": v["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": v["ALPACA_API_SECRET"]}


def quote_before(symbol: str, ts: dt.datetime, h: dict) -> dict | None:
    """Last SIP quote at or before ts (within QUOTE_WINDOW)."""
    q = {"start": (ts - QUOTE_WINDOW).isoformat().replace("+00:00", "Z"),
         "end": ts.isoformat().replace("+00:00", "Z"), "feed": "sip", "limit": 10000}
    url = f"https://data.alpaca.markets/v2/stocks/{urllib.parse.quote(symbol)}/quotes?" + urllib.parse.urlencode(q)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as r:
                time.sleep(0.35)
                rows = json.loads(r.read()).get("quotes") or []
                rows = [x for x in rows if x.get("bp") and x.get("ap") and x["ap"] >= x["bp"] > 0]
                return rows[-1] if rows else None
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503):
                time.sleep(5 * (attempt + 1))
                continue
            return None
        except (urllib.error.URLError, TimeoutError):
            time.sleep(5 * (attempt + 1))
    return None


def main() -> int:
    from jarvis.providers.broker.mcp_client import RobinhoodMcpClient
    from jarvis.providers.broker.oauth import RobinhoodOAuthClient

    h = _alpaca_headers()
    rows = []
    with RobinhoodMcpClient(RobinhoodOAuthClient(), allow_writes=False) as client:
        payload = client.get_accounts() or {}
        for a in (payload.get("data") or payload).get("accounts", []):
            num = str(a.get("account_number") or "")
            body = client.get_equity_orders(num) or {}
            body = body.get("data") or body
            for o in body.get("orders", []):
                if str(o.get("state", "")).lower() != "filled":
                    continue
                side = 1 if o.get("side") == "buy" else -1
                created = dt.datetime.fromisoformat(o["created_at"].replace("Z", "+00:00"))
                for ex in o.get("executions") or []:
                    ts = dt.datetime.fromisoformat(ex["timestamp"].replace("Z", "+00:00"))
                    price, qty = float(ex["price"]), float(ex["quantity"])
                    qt = quote_before(o["symbol"], ts, h)
                    row = {"account": "••••" + num[-4:], "symbol": o["symbol"], "side": o["side"],
                           "type": o.get("type"), "agent": o.get("placed_agent"), "hours": o.get("market_hours"),
                           "qty": qty, "price": price, "notional": round(qty * price, 4), "ts": ts.isoformat(),
                           "created": created.isoformat(), "matched": qt is not None}
                    if qt:
                        mid = (qt["bp"] + qt["ap"]) / 2
                        row.update(bid=qt["bp"], ask=qt["ap"], quote_ts=qt["t"],
                                   eff_cost_bps=round(side * (price - mid) / mid * 1e4, 3),
                                   half_spread_bps=round((qt["ap"] - qt["bp"]) / 2 / mid * 1e4, 3))
                    if o.get("trigger") == "immediate" and (ts - created) < dt.timedelta(minutes=5):
                        qa = quote_before(o["symbol"], created, h)
                        if qa:
                            m0 = (qa["bp"] + qa["ap"]) / 2
                            row["arrival_shortfall_bps"] = round(side * (price - m0) / m0 * 1e4, 3)
                    rows.append(row)
                    print(f"{row['symbol']:6} {row['side']:4} {row['type']:6} {row['agent'] or '':5} "
                          f"{row.get('eff_cost_bps', 'unmatched')}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fills.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    m = [r for r in rows if r["matched"]]
    eff = np.array([r["eff_cost_bps"] for r in m]) if m else np.array([])
    w = np.array([r["notional"] for r in m]) if m else np.array([])
    summary = {
        "measured_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "executions": len(rows), "matched": len(m), "unmatched": len(rows) - len(m),
        "eff_cost_bps": None if not m else {
            "mean": round(float(eff.mean()), 3), "median": round(float(np.median(eff)), 3),
            "p90": round(float(np.percentile(eff, 90)), 3), "max": round(float(eff.max()), 3),
            "notional_weighted": round(float((eff * w).sum() / w.sum()), 3) if w.sum() else None},
        "dollars_paid_vs_mid": round(float(sum(r["eff_cost_bps"] / 1e4 * r["notional"] for r in m)), 4),
        "round_trip_equivalent_bps": None if not m else round(2 * float(eff.mean()), 3),
        "baseline_round_trip_bps": 21.6,
        "note": "one-way effective cost vs the SIP mid at execution; fractional/DRIP included and tagged",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
