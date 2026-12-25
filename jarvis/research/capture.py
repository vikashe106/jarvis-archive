"""Read-only collection for event research. No account state or order tools."""
from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path

from jarvis.core.clock import (
    is_regular_hours,
    regular_session_window,
    to_et,
    trading_days_between,
    utc_now,
)


async def closing_bars(client, data: Path, symbols, now):
    """Isolated EODHD history. Never overwrite the operational bar store."""
    from jarvis.storage.bars import (
        BarRepository,
        normalize_tiingo_rows,
        verify_adjustment,
    )

    end = to_et(now).date()
    session = regular_session_window(end)
    if session is None or session.end > now:
        raise ValueError("session not complete")
    start = end - dt.timedelta(days=60)
    store = BarRepository(data / "research/eodhd")
    accepted = []
    missing = []
    for symbol in dict.fromkeys(["SPY", *symbols]):
        if not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", symbol):
            missing.append("invalid symbol")
            continue
        try:
            rows = await client.get_daily_prices(symbol, start, end)
            frame = normalize_tiingo_rows(rows)
            if (frame.empty or len(rows) != len(frame) or frame.date.min() < start
                    or list(frame.date) != trading_days_between(frame.date.min(), end)
                    or not all(math.isfinite(r.get("adjClose") or 0) and (r.get("adjClose") or 0) > 0 for r in rows)
                    or not all(math.isfinite(x) and x > 0 for x in frame.close)
                    or not verify_adjustment(frame, rows)[0]):
                missing.append(symbol)
                continue
            store.write(symbol, frame)
            accepted.append(symbol)
        except Exception:
            missing.append(symbol)  # never expose provider exceptions or request URLs
    receipt = data / "research/eodhd/receipts.jsonl"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.open("a", encoding="utf-8") as out:
        out.write(json.dumps(dict(source="EODHD eod/splits/div", as_of=str(end),
                                  observed_at=utc_now().isoformat(), accepted=accepted,
                                  missing=missing)) + "\n")
    if "SPY" not in accepted or (symbols and len(accepted) == 1 and set(symbols) != {"SPY"}):
        raise RuntimeError("EODHD benchmark or watchlist unavailable")
    return f"EODHD research {end} fresh={len(accepted)} unavailable={len(missing)} | broad store freshness UNKNOWN"


def activity(client, symbol, data, max_age):
    """One underlying quote and optional surface. No reconstructed trade tape."""
    from jarvis.apex.optionsfeed import record_surface, surface_for
    from jarvis.research.followup import _instant

    payload = client.get_equity_quotes([symbol])
    now = utc_now()
    if not is_regular_hours(now):
        raise ValueError("outside regular session")
    quote, = [r["quote"] for r in (payload.get("data") or payload)["results"]
              if r["quote"].get("symbol") == symbol]
    last = _instant(quote["venue_last_trade_time"])
    if not 0 <= (now - last).total_seconds() <= max_age or quote.get("state") != "active":
        raise ValueError("stale or inactive equity")
    bid, ask, spot = (float(quote[k]) for k in ("bid_price", "ask_price", "last_trade_price"))
    if not (0 < bid <= ask and spot > 0 and math.isfinite(ask) and math.isfinite(spot)):
        raise ValueError("invalid equity quote")
    folder = data / "research/activity"
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "quotes.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(dict(symbol=symbol, source="Robinhood get_equity_quotes",
                                  received_at=now.isoformat(), last_trade_at=last.isoformat(),
                                  bid=bid, ask=ask, spot=spot, quote_time=None, flow="UNKNOWN")) + "\n")
    surface = surface_for(symbol, spot, client, as_of=to_et(now).date())
    finished = utc_now()
    if not is_regular_hours(finished) or (finished - last).total_seconds() > max_age:
        return "quote recorded | surface UNKNOWN (stale underlying)"
    count = record_surface([surface], folder / "iv.parquet")
    return f"quote recorded | surfaces={count} | flow UNKNOWN"
