"""External cash flows, so money moved in or out is never counted as P&L.

The real-money recorder writes one snapshot per account every 5 minutes. From
two consecutive snapshots of the same account:

    cash change explained by trades = -sum(change in shares x price)
    residual                        = cash change - explained

A residual of FLOW_MIN or more is an EXTERNAL flow (deposit if positive,
withdrawal if negative) and is taken out of performance. A smaller one is
income (dividend, interest) or a fee, which ARE performance and stay in. When
positions also changed, the trade price and the snapshot price differ, so the
threshold widens by 2% of the traded notional and the flow is marked approx.

Detection is automatic but not infallible (a large dividend reads as a
deposit; a deposit spent in the same 5 minutes is partly hidden). Any flow can
be reclassified in data/real/flows_overrides.json: {"<id>": "income" |
"deposit" | "withdrawal" | "transfer" | "ignore"}. Transfers between the
operator's own accounts appear as a withdrawal in one and a deposit in the
other, and cancel in the consolidated view.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

FLOW_MIN = 25.0
# "tracking_start": an account that enters the tracker with money already in it
# (newly connected, or un-hidden). Its value arrives in one step and is not a gain.
EXTERNAL = {"deposit", "withdrawal", "transfer", "tracking_start"}


def detect(prev: dict, cur: dict, ts: str) -> list[dict]:
    """prev/cur: {account: {"cash": float, "pos": {symbol: [qty, price]}}}."""
    out = []
    for acct, c in cur.items():
        p = prev.get(acct)
        if not p:
            continue
        dcash = float(c.get("cash") or 0) - float(p.get("cash") or 0)
        explained, notional = 0.0, 0.0
        for sym in set(c.get("pos", {})) | set(p.get("pos", {})):
            q1, px1 = (c.get("pos", {}).get(sym) or [0.0, None])
            q0, px0 = (p.get("pos", {}).get(sym) or [0.0, None])
            dq = float(q1) - float(q0)
            if abs(dq) < 1e-9:
                continue
            px = px1 or px0 or 0.0
            explained -= dq * float(px)
            notional += abs(dq * float(px))
        residual = dcash - explained
        if abs(residual) < 0.01:
            continue
        threshold = FLOW_MIN + 0.02 * notional
        if abs(residual) >= threshold:
            kind = "deposit" if residual > 0 else "withdrawal"
        else:
            kind = "income" if residual > 0 else "fee"
        out.append({"id": f"{ts}|{acct}", "ts": ts, "account": acct, "amount": round(residual, 2),
                    "kind": kind, "auto": True, "approx": notional > 0})
    return out


def new_accounts(prev: dict, values: dict, ts: str) -> list[dict]:
    """Accounts in `values` ({account: value}) that the previous snapshot did not
    have. Each one's value is an external inflow, so connecting or un-hiding an
    account never shows up as a day's profit."""
    out = []
    for acct, value in values.items():
        if acct in prev or abs(float(value or 0)) < 1.0:
            continue
        out.append({"id": f"{ts}|{acct}|tracking_start", "ts": ts, "account": acct,
                    "amount": round(float(value), 2), "kind": "tracking_start", "auto": True, "approx": False})
    return out


def load(real_dir: Path) -> list[dict]:
    """All flows with overrides applied; only EXTERNAL ones affect P&L."""
    path = real_dir / "flows.jsonl"
    if not path.exists():
        return []
    try:
        overrides = json.loads((real_dir / "flows_overrides.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        overrides = {}
    rows, seen = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("id") in seen:
            continue  # a re-import of the same flow changes nothing
        seen.add(r.get("id"))
        kind = overrides.get(r.get("id"), r.get("kind"))
        if kind == "ignore":
            continue
        r["kind"] = kind
        r["external"] = kind in EXTERNAL
        rows.append(r)
    return rows


def external_between(flows: list[dict], start: dt.datetime, end: dt.datetime, accounts=None) -> float:
    """Net external flow into the accounts in (start, end]."""
    total = 0.0
    for f in flows:
        if not f.get("external"):
            continue
        if accounts is not None and f["account"] not in accounts:
            continue
        t = dt.datetime.fromisoformat(f["ts"])
        if start < t <= end:
            total += float(f["amount"])
    return total
