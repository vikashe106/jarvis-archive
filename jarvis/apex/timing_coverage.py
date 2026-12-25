"""Local collection diagnostics for H-e993e7f5df. No inference from order intents."""

from __future__ import annotations

import datetime as dt
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from jarvis.apex.catalyst_paper import (
    SLEEVES,
    STRATEGY_VERSION,
    CatalystPolicy,
    _window,
    control_slot,
    signal_session,
    time_stop,
)


def _instant(value: str) -> dt.datetime:
    stamp = dt.datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("Missing timezone")
    return stamp


def _records(path: Path, torn: list[int] | None = None):
    """Rows of an append-only JSONL file.

    A process killed mid-append leaves an unparseable fragment; the appenders
    start the next event on a fresh line, so the fragment can sit mid-file.
    Its event never reached the checkpoint (the journal is written first), so
    it is skipped and COUNTED in `torn` -- never silently. Without `torn`
    every line must parse.
    """
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                if torn is None:
                    raise
                torn.append(number)
                continue
            if not isinstance(row, dict):
                raise ValueError("Invalid event")
            yield row


def replay_journal(root: Path) -> dict:
    """The signals checkpoint brought up to date from signals.jsonl.

    The runner appends every change to the journal BEFORE it rewrites the
    checkpoint, so a crash between the two leaves the checkpoint behind, never
    ahead. Replaying the journal onto the checkpoint recovers the state the
    run had reached. The result is only a candidate: callers validate it with
    `read_study(..., signals=candidate)` before trusting or saving it.
    """
    path = root / "signals.json"
    signals = json.loads(path.read_bytes()) if path.exists() else {}
    if not isinstance(signals, dict):
        raise ValueError("Invalid checkpoint")
    for row in _records(root / "signals.jsonl", torn=[]):
        sid, event = row["signal_id"], row["event"]
        body = {k: v for k, v in row.items() if k not in {"event", "at"}}
        if event == "intake":
            signals.setdefault(sid, body)
        elif event == "suppressed":
            signals.setdefault(sid, {**body, "status": {s: "SUPPRESSED" for s in SLEEVES}})
        elif event == "levels":
            signal = signals[sid]
            if not signal.get("levels"):
                levels = {k: v for k, v in body.items() if k not in {"signal_id", "symbol"}}
                signal["levels"] = levels
                if "sources" in levels:
                    signal["sources"] = levels["sources"]
        elif event == "status":
            signals[sid]["status"][row["sleeve"]] = row["state"]
        else:
            raise ValueError("Unexpected event")
    return signals


def fill_totals(path: Path, sleeve: str, intake: dict) -> dict:
    """Reconcile order-level cumulative quantity and cash. Never infer executions.

    An average fill price is sufficient for gross cash, not for spread at
    execution. Repeated snapshots replace totals instead of adding shares.
    """
    reservations, latest, owners = {}, {}, {}
    for row in _records(path, torn=[]):
        cid = row["cid"]
        if row["state"] == "RESERVED":
            meta = row["measurement"]
            sid = meta["signal_id"]
            size = Decimal(str(row["quantity"]))
            if (not cid or cid in reservations or meta["sleeve"] != sleeve
                    or intake[sid]["event"] != "intake" or intake[sid]["symbol"] != row["symbol"]
                    or row["side"] not in {"BUY", "SELL"} or not size.is_finite() or size <= 0):
                raise ValueError("Unmatched reservation")
            reservations[cid] = (sid, row["symbol"], row["side"], size)
            continue
        sid, symbol, side, size = reservations[cid]
        if "filled_quantity" not in row:
            if row["state"] in {"PARTIAL", "FILLED"}:
                raise ValueError("Missing fill quantity")
            continue
        qty = Decimal(str(row["filled_quantity"]))
        previous, _ = latest.get(cid, (Decimal(0), Decimal(0)))
        if (not qty.is_finite() or qty < previous or qty > size
                or (row["state"] == "FILLED" and qty != size)):
            raise ValueError("Inconsistent cumulative quantity")
        if not qty:
            continue
        obs = row["observation"]
        order_id = obs["order_id"]
        avg = Decimal(str(obs["filled_avg_price"]))
        if (not order_id or owners.setdefault(order_id, cid) != cid
                or obs["client_order_id"] != cid or obs["symbol"] != symbol or obs["side"] != side
                or Decimal(str(obs["total_quantity"])) != size
                or Decimal(str(obs["filled_quantity"])) != qty
                or not avg.is_finite() or avg <= 0):
            raise ValueError("Fill identity, quantity or price mismatch")
        if cid in latest and latest[cid][0] == qty and latest[cid][1] != qty * avg:
            raise ValueError("Conflicting fill prices")
        latest[cid] = qty, qty * avg

    totals = {}
    for cid, (qty, cash) in latest.items():
        sid, _, side, _ = reservations[cid]
        lot = totals.setdefault(sid, {"BUY": Decimal(0), "SELL": Decimal(0), "cash": Decimal(0)})
        lot[side] += qty
        lot["cash"] += cash if side == "SELL" else -cash
    if any(lot["SELL"] > lot["BUY"] for lot in totals.values()):
        raise ValueError("Unmatched exit")
    return totals


def read_study(root: Path, now: dt.datetime, signals: dict | None = None) -> tuple[dict, dict, dict, dict]:
    """Read the fixed experiment and reconcile its checkpoint with the event log.

    `signals` validates a candidate checkpoint (from `replay_journal`) in
    place of the saved one.
    """
    policy = CatalystPolicy()
    config = json.loads((root / "experiment.json").read_bytes())
    start_at = _instant(config["start"])
    base = Decimal(config["base_equity"])
    if not base.is_finite() or base <= 0 or not config["hypothesis"] or start_at > now:
        raise ValueError("Invalid study header")
    saved = dict(config["policy"])
    # The v1 writer serialized a frozenset with process-dependent iteration order.
    if (policy.materialities == {"medium", "high"} and saved.get("materialities") in
            ("frozenset({'medium', 'high'})", "frozenset({'high', 'medium'})")):
        saved["materialities"] = str(policy.materialities)
    if (str(config["strategy_version"]) != STRATEGY_VERSION
            or saved != {k: str(v) for k, v in vars(policy).items()}):
        raise ValueError("Study policy mismatch")

    names = {p.name for p in root.iterdir()}
    if signals is None:
        signals = json.loads((root / "signals.json").read_bytes()) if "signals.json" in names else {}
        if "signals.jsonl" in names and "signals.json" not in names:
            raise ValueError("Event log without checkpoint")
    if not isinstance(signals, dict) or (not signals and any(
        (root / sleeve / "orders.jsonl").exists() for sleeve in SLEEVES
    )):
        raise ValueError("Missing study checkpoint")
    intake, levels, states = {}, {}, {}
    last = None
    torn: list[int] = []
    records = _records(root / "signals.jsonl", torn) if "signals.jsonl" in names else ()
    for row in records:
        sid, event, stamp = row["signal_id"], row["event"], _instant(row["at"])
        last = max(last or stamp, stamp)
        if stamp > now or signals[sid]["symbol"] != row["symbol"]:
            raise ValueError("Inconsistent event")
        if event in {"intake", "suppressed"} and sid not in intake:
            intake[sid] = row
        elif event == "levels" and sid in intake and sid not in levels:
            levels[sid] = {k: v for k, v in row.items()
                           if k not in {"signal_id", "symbol", "event", "at"}}
        elif event == "status" and sid in intake and row["sleeve"] in SLEEVES:
            states[sid, row["sleeve"]] = row["state"]
        else:
            raise ValueError("Duplicate or unexpected event")
    if set(signals) != set(intake):
        raise ValueError("Unreconciled signals")

    counts = {s: Counter() for s in SLEEVES}
    assigned = suppressed = bad_reference = instant_slots = undocumented = unbound = 0
    for sid, record in intake.items():
        signal = signals[sid]
        if signal["signal_id"] != sid:
            raise ValueError("Inconsistent identity")
        if record["event"] == "suppressed":
            if any(signal["status"][s] != "SUPPRESSED" or (sid, s) in states for s in SLEEVES) or sid in levels:
                raise ValueError("Invalid suppression")
            suppressed += 1
            continue
        assigned += 1
        if signal.get("evidence_hash") != record.get("evidence_hash"):
            raise ValueError("Changed intake evidence")
        unbound += int(not record.get("evidence_hash"))
        if any(signal[k] != record[k] for k in ("alert_session", "control_slot", "first_seen", "time_stop")):
            raise ValueError("Assignment changed")
        seen = _instant(record["first_seen"])
        day = signal_session(seen, policy)
        if (not start_at <= seen <= _instant(record["at"]) or day.isoformat() != record["alert_session"]
                or control_slot(sid, day, policy) != _instant(record["control_slot"])
                or time_stop(day, policy) != _instant(record["time_stop"])):
            raise ValueError("Assignment cannot be reproduced")
        if levels.get(sid) != signal["levels"]:
            raise ValueError("Levels differ")
        start, end = _window(signal, "alert", policy)
        if sid in levels:
            fixed = _instant(levels[sid]["fixed_at"])
            bad_reference += int(fixed > now or not start <= fixed <= end)
            undocumented += int(not all(levels[sid].get(k) for k in
                                        ("price_at", "received_at", "last_bar", "source")))
        elif now > end:
            bad_reference += 1
        for sleeve in SLEEVES:
            opens, closes = _window(signal, sleeve, policy)
            instant_slots += int(sleeve == "control" and opens == closes)
            state = signal["status"][sleeve]
            if state != states.get((sid, sleeve), "PENDING"):
                raise ValueError("Unreconciled status")
            if state == "PENDING":
                key = "missed" if now > closes else "waiting" if now < opens else "in_window"
            elif state in {"SKIPPED: entry window passed", "SKIPPED: entry order did not fill"}:
                key = "missed"
            elif state.startswith("SKIPPED: price ") and any(
                term in state for term in ("below the shared stop", "above the shared target")
            ):
                key = "barrier_skip"
            elif state in {"SENT", "HELD", "CLOSED"}:
                key = "unverified"
            else:
                raise ValueError("Unknown status")
            counts[sleeve][key] += 1

    return config, signals, intake, {
        "assigned": assigned, "suppressed": suppressed, "sleeves": counts, "unbound": unbound,
        "undocumented": undocumented, "reference_issues": bad_reference, "instant_slots": instant_slots,
        "last_record": last.isoformat() if last else None, "torn_records": len(torn),
    }


def _read(root: Path, now: dt.datetime) -> dict:
    config, _, intake, report = read_study(root, now)
    # Recovery can inspect surviving rows. Coverage requires a complete journal.
    if report.get("torn_records"):
        raise ValueError("Incomplete signal journal")
    if config["hypothesis"] != "H-e993e7f5df":
        raise ValueError("Different study")
    counts = report["sleeves"]
    last = _instant(report["last_record"]) if report["last_record"] else None
    for sleeve in SLEEVES:
        ledger = root / sleeve / "orders.jsonl"
        if ledger.is_file():
            totals = fill_totals(ledger, sleeve, intake)
            counts[sleeve]["filled"] = len(totals)
            counts[sleeve]["open_shares"] = float(sum(t["BUY"] - t["SELL"] for t in totals.values()))
        path = root / sleeve / "refusals.jsonl"
        refused = set()
        if not path.is_file():
            counts[sleeve]["refused"] = None
            continue
        for row in _records(path):
            sid = row["signal_id"]
            stamp = _instant(row["ts"])
            if (row["sleeve"] != sleeve or intake[sid]["event"] != "intake"
                    or row["symbol"] != intake[sid]["symbol"] or stamp > now):
                raise ValueError("Unmatched refusal")
            last = max(last or stamp, stamp)
            refused.add(sid)
        counts[sleeve]["refused"] = len(refused)
    report["last_record"] = last.isoformat() if last else None
    return report


def timing_coverage(root: Path, now: dt.datetime) -> dict:
    """Return only aggregates. A partial write or incompatible run invalidates the view."""
    try:
        return _read(root, now)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError):
        return {"error": "Timing records missing or inconsistent. Coverage unavailable."}
