"""Offline retrospective spread comparisons. No live feed or execution imports."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from jarvis.research.opportunities import instant, rows
from jarvis.risk.policy import RiskPolicy

AGE = dt.timedelta(seconds=15)
DELAY = dt.timedelta(minutes=15)


def spread(bid, ask):
    b, a = Decimal(str(bid)), Decimal(str(ask))
    if not b.is_finite() or not a.is_finite() or not 0 < b < a:
        raise ValueError("Invalid, locked or crossed market")
    return (a - b) * 20000 / (a + b)


def compare(row, history, now, limit):
    """Use only the last consolidated quote at or before the original check."""
    q = row.get("quote")
    if not q:
        return {"status": "legacy_no_snapshot"}
    try:
        checked = instant(q["checked_at"])
        received = instant(q["received_at"])
        at = instant(q["quote_at"])
        if q["feed"] != "iex" or not at <= received <= checked <= instant(row["ts"]) <= now:
            raise ValueError("Invalid IEX chronology")
        iex = spread(q["bid"], q["ask"])
        if checked - at > AGE:
            return {"status": "stale_iex"}
        if checked + DELAY > now:
            return {"status": "await_delay"}
        window = dict(symbol=row["symbol"], start=(checked - AGE).isoformat(), end=checked.isoformat())
        result = dict(iex_bps=float(iex), window=window, status="needs_sip")
        if history is None:
            return result
        # Require a complete export for this exact interval, including all pages.
        if (history["feed"] != "sip" or history["symbol"] != row["symbol"]
                or instant(history["start"]) != checked - AGE or instant(history["end"]) != checked
                or history["complete"] is not True or history.get("next_page_token")
                or not checked + DELAY <= instant(history["retrieved_at"]) <= now):
            raise ValueError("Unverified SIP coverage")
        quotes = history["quotes"]
        if not isinstance(quotes, list):
            raise ValueError("Invalid quote list")
        if not quotes:
            return dict(result, status="no_recent_sip")
        # Preserve nanoseconds for ordering. Python datetime truncates at microseconds.
        def stamp(item):
            import pandas as pd

            value = pd.Timestamp(item["t"])
            if value.tzinfo is None or not checked - AGE <= value <= checked:
                raise ValueError("Quote outside audit interval")
            return value

        latest = max(map(stamp, quotes))
        final = [x for x in quotes if stamp(x) == latest]
        if len(final) != 1 or final[0].get("S", row["symbol"]) != row["symbol"]:
            raise ValueError("Ambiguous SIP identity")
        sip = spread(final[0]["bp"], final[0]["ap"])
        status = ("wide_only_iex" if iex > limit >= sip else "wide_both" if min(iex, sip) > limit
                  else "wide_only_sip" if sip > limit else "within_both")
        return dict(result, status=status, sip_bps=float(sip), sip_at=latest.isoformat())
    except (KeyError, ValueError, TypeError, ArithmeticError, AttributeError):
        return {"status": "invalid_evidence"}


def audit(root, now):
    study = root / "paper/catalyst"
    base = root / "research/quote_audit"
    limit = Decimal(str(RiskPolicy.load().liquidity.max_spread_bps))
    data = {}
    path = base / "sip.jsonl"
    if path.exists():
        for item in rows(path):
            key = item["symbol"], instant(item["end"])
            if key in data:
                raise ValueError("Duplicate export")
            data[key] = item
    report = {"as_of": now.isoformat(), "standard_limit_bps": float(limit), "sleeves": {}}
    for sleeve in ("alert", "control"):
        path = study / sleeve / "refusals.jsonl"
        if not path.exists():
            report["sleeves"][sleeve] = None
            continue
        first = {}
        for row in rows(path):
            sid = row["signal_id"]
            at = instant(row["ts"])
            if row["sleeve"] != sleeve or at > now:
                raise ValueError("Invalid refusal")
            if sid not in first or at < instant(first[sid]["ts"]):
                first[sid] = row
        results = []
        for sid, row in first.items():
            result = compare(row, None, now, limit)
            if result["status"] == "needs_sip":
                export = data.get((row["symbol"], instant(result["window"]["end"])))
                result = compare(row, export, now, limit)
            results.append(dict(signal_id=sid, symbol=row["symbol"], **result))
        report["sleeves"][sleeve] = dict(counts=Counter(r["status"] for r in results), records=results)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    report = audit(root, dt.datetime.now(dt.UTC))
    output = root / "research/quote_audit"
    output.mkdir(parents=True, exist_ok=True)
    name = report["as_of"].replace(":", "-") + ".json"
    with (output / name).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print({k: v and v["counts"] for k, v in report["sleeves"].items()})


if __name__ == "__main__":
    main()

