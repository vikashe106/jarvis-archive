"""Read one current, explicitly identified manual account from the X-ray export."""

import datetime as dt
import json
import math
from pathlib import Path

from jarvis.risk.policy import RiskPolicy

MANUAL_ACCOUNT = "0001"  # manual research only, never an execution identity


def current(timestamp: str, max_age: float | None = None) -> bool:
    limit = RiskPolicy.load().freshness.max_portfolio_age_seconds
    if max_age is not None:
        limit = min(limit, max_age)
    age = (dt.datetime.now(dt.UTC) - dt.datetime.fromisoformat(timestamp)).total_seconds()
    return 0 <= age <= limit


def read_account(path: Path, *, suffix: str = MANUAL_ACCOUNT,
                 max_age: float | None = None) -> dict | None:
    """A new file timestamp cannot refresh the underlying account snapshot."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not current(data["written"], max_age) or len(suffix) != 4 or not suffix.isdigit():
            return None
        account, = (a for a in data["accounts"] if a["broker"] == "Robinhood"
                    and a["number"] == "****" + suffix)
        if not current(account["as_of"], max_age):
            return None
        if not isinstance(account["positions"], list) or account.get("other"):
            return None
        for key in ("reported_value", "total_value"):
            value = account[key]
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                return None
        if not math.isclose(account["reported_value"], account["total_value"],
                            rel_tol=0, abs_tol=0.01000001):
            return None
        for p in account["positions"]:
            if not p["symbol"] or not math.isfinite(p["quantity"]) or p["quantity"] <= 0:
                return None
            if not math.isfinite(p["price"]) or p["price"] <= 0:
                return None
        return account
    except (OSError, KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return None
