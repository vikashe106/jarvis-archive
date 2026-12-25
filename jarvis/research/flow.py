"""Order flow and options flow from free daily sources, stored for research.

What this collects, after each close:

  FINRA Reg SHO daily short volume   every US symbol, free, no key
      Short-sale volume reported to FINRA's facilities (off-exchange) as a
      share of the volume reported there. Market makers short to fill buy
      orders, so the LEVEL is ~40-50% on an ordinary day and means little;
      the change against the symbol's own history is the candidate signal.
  Cboe daily market statistics       market-wide put/call ratios, free
  Alpaca options snapshots           per underlying, free indicative feed
      Call and put contract volume, premium traded, and near-the-money IV.
      These are VOLUMES, not signed flow: the feed does not say whether a
      buyer or a seller initiated each trade.

What this is NOT. Nothing here is an order input. CLAUDE.md requires a
pre-registered hypothesis, a placebo and correction for multiple testing
before a feature may influence a trade; until then these files are evidence
for research and for the operator to read. Each row carries `available_at`,
the first moment it could have been known, so a backtest can use it
point-in-time: FINRA posts the day's file in the evening, so a day's short
volume is usable from the NEXT session's open, never during its own.

Intraday order flow (trade-by-trade buy/sell imbalance) is not here. Alpaca's
free trade feed is IEX only, a few percent of volume; a signed-flow estimate
from it would describe IEX, not the market. That needs the paid SIP feed.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from jarvis.core.clock import ET

__all__ = [
    "FINRA_SHORT",
    "aggregate_option_snapshots",
    "backfill_finra",
    "collect_daily",
    "finra_short_volume",
    "flow_features",
    "parse_finra",
]

FINRA_SHORT = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{ymd}.txt"
CBOE_DAILY = "https://cdn.cboe.com/data/us/options/market_statistics/daily/{iso}_daily_options"
ALPACA_OPTIONS = "https://data.alpaca.markets/v1beta1/options/snapshots/{symbol}"
#: Underlyings read each evening, most liquid first. Each costs 1-3 requests on
#: a 200-request-a-minute free tier.
OPTIONS_NAMES = 250
OPTIONS_MAX_PAGES = 4
OPTIONS_HORIZON_DAYS = 60
#: Seconds between Alpaca requests: keeps a 250-name pass under 200 a minute.
ALPACA_PAUSE = 0.32
_OCC = re.compile(r"^(?P<root>[A-Z.]+)(?P<exp>\d{6})(?P<cp>[CP])(?P<strike>\d{8})$")


def _available_at(day: dt.date) -> str:
    """Daily files post in the evening; usable from the next session's open."""
    return dt.datetime.combine(day, dt.time(18, 0), tzinfo=ET).astimezone(dt.UTC).isoformat()


# -- FINRA short volume ---------------------------------------------------------------


def parse_finra(text: str, day: dt.date) -> pd.DataFrame:
    rows = []
    for line in text.splitlines()[1:]:
        parts = line.split("|")
        if len(parts) < 5 or not parts[0].isdigit():
            continue  # trailer or malformed
        try:
            short, exempt, total = float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError:
            continue
        if total <= 0:
            continue
        rows.append({"date": day.isoformat(), "symbol": parts[1].upper(), "short_volume": short,
                     "short_exempt_volume": exempt, "finra_volume": total,
                     "short_ratio": short / total, "available_at": _available_at(day)})
    return pd.DataFrame(rows)


def finra_short_volume(http: httpx.Client, day: dt.date) -> pd.DataFrame | None:
    """One day's file for every symbol, or None when FINRA has not posted it (403/404)."""
    r = http.get(FINRA_SHORT.format(ymd=day.strftime("%Y%m%d")))
    if r.status_code in (403, 404):
        return None
    r.raise_for_status()
    return parse_finra(r.text, day)


# -- Cboe market-wide put/call ---------------------------------------------------------


def cboe_ratios(http: httpx.Client, day: dt.date) -> dict | None:
    r = http.get(CBOE_DAILY.format(iso=day.isoformat()))
    if r.status_code in (403, 404):
        return None
    r.raise_for_status()
    ratios = {}
    for row in r.json().get("ratios", []):
        try:
            ratios[str(row["name"]).lower().replace(" ", "_").replace("/", "_")] = float(row["value"])
        except (KeyError, TypeError, ValueError):
            continue
    return {"date": day.isoformat(), "available_at": _available_at(day), "source": "Cboe", **ratios}


# -- Alpaca options activity -----------------------------------------------------------


def aggregate_option_snapshots(underlying: str, snaps: dict[str, dict], day: dt.date) -> dict | None:
    """Per-underlying totals for contracts that traded on `day`."""
    call_v = put_v = call_prem = put_prem = 0.0
    traded = 0
    atm: tuple[float, float] | None = None  # (|delta - 0.5|, iv)
    for occ, s in snaps.items():
        m = _OCC.match(occ)
        if not m:
            continue
        bar = s.get("dailyBar") or {}
        if str(bar.get("t", ""))[:10] != day.isoformat():
            continue
        vol = float(bar.get("v") or 0)
        if vol <= 0:
            continue
        traded += 1
        premium = vol * float(bar.get("vw") or bar.get("c") or 0) * 100
        if m["cp"] == "C":
            call_v += vol
            call_prem += premium
            expiry = dt.datetime.strptime(m["exp"], "%y%m%d").date()
            delta, iv = (s.get("greeks") or {}).get("delta"), s.get("impliedVolatility")
            if 7 <= (expiry - day).days <= 45 and delta is not None and iv:
                gap = abs(float(delta) - 0.5)
                if atm is None or gap < atm[0]:
                    atm = (gap, float(iv))
        else:
            put_v += vol
            put_prem += premium
    if traded == 0:
        return None
    return {"date": day.isoformat(), "symbol": underlying, "call_volume": call_v, "put_volume": put_v,
            "put_call_volume": put_v / call_v if call_v else math.nan,
            "call_premium": call_prem, "put_premium": put_prem, "contracts_traded": traded,
            "atm_call_iv": atm[1] if atm else math.nan, "source": "Alpaca indicative (delayed)",
            "available_at": _available_at(day)}


def _options_for(http: httpx.Client, headers: dict, symbol: str, day: dt.date) -> dict | None:
    snaps: dict[str, dict] = {}
    token = None
    for _ in range(OPTIONS_MAX_PAGES):
        params: dict[str, Any] = {"feed": "indicative", "limit": 1000,
                                  "expiration_date_lte": (day + dt.timedelta(days=OPTIONS_HORIZON_DAYS)).isoformat()}
        if token:
            params["page_token"] = token
        r = http.get(ALPACA_OPTIONS.format(symbol=symbol), params=params, headers=headers)
        if r.status_code == 404:
            return None  # no listed options
        if r.status_code == 429:
            raise RuntimeError("Alpaca options rate limit")
        r.raise_for_status()
        body = r.json()
        snaps.update(body.get("snapshots") or {})
        token = body.get("next_page_token")
        time.sleep(ALPACA_PAUSE)
        if not token:
            break
    return aggregate_option_snapshots(symbol, snaps, day)


# -- the nightly pass ------------------------------------------------------------------


def collect_daily(root: Path, day: dt.date, *, settings: Any, names: Iterable[str],
                  http: httpx.Client | None = None, log=print) -> dict:
    """Write FINRA, Cboe and options files for `day` under `root`. Returns a report.

    A source that fails is named and the others still run. Files are written
    once per day; a rerun overwrites the same day (same inputs, same file).
    """
    root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"date": day.isoformat(), "ok": [], "failed": {}}
    own = http is None
    client = http or httpx.Client(timeout=60, headers={"User-Agent": "jarvis-research"})
    try:
        try:
            frame = finra_short_volume(client, day)
            if frame is None:
                report["failed"]["finra_short"] = "not posted yet"
            else:
                (root / "finra_short").mkdir(exist_ok=True)
                frame.to_parquet(root / f"finra_short/{day.isoformat()}.parquet", index=False)
                report["ok"].append("finra_short")
                report["finra_symbols"] = len(frame)
        except Exception as exc:
            report["failed"]["finra_short"] = type(exc).__name__

        try:
            ratios = cboe_ratios(client, day)
            if ratios is None:
                report["failed"]["cboe"] = "not posted yet"
            else:
                path = root / "cboe_ratios.jsonl"
                kept = [ln for ln in (path.read_text(encoding="utf-8").splitlines() if path.exists() else [])
                        if json.loads(ln).get("date") != day.isoformat()]
                path.write_text("\n".join([*kept, json.dumps(ratios)]) + "\n", encoding="utf-8")
                report["ok"].append("cboe")
                report["cboe_total_put_call"] = ratios.get("total_put_call_ratio")
        except Exception as exc:
            report["failed"]["cboe"] = type(exc).__name__

        key, secret = getattr(settings, "alpaca_api_key", None), getattr(settings, "alpaca_api_secret", None)
        if key is None or secret is None:
            key, secret = (getattr(settings, "alpaca_paper_api_key", None),
                           getattr(settings, "alpaca_paper_api_secret", None))
        if key is None or secret is None:
            report["failed"]["options"] = "no Alpaca data key"
        else:
            headers = {"APCA-API-KEY-ID": key.get_secret_value(), "APCA-API-SECRET-KEY": secret.get_secret_value()}
            rows, errors = [], 0
            for sym in list(names)[:OPTIONS_NAMES]:
                try:
                    row = _options_for(client, headers, sym, day)
                except RuntimeError:
                    errors += 1
                    break  # rate limited: keep what we have
                except Exception:
                    errors += 1
                    continue
                if row:
                    rows.append(row)
            if rows:
                (root / "options").mkdir(exist_ok=True)
                pd.DataFrame(rows).to_parquet(root / f"options/{day.isoformat()}.parquet", index=False)
                report["ok"].append("options")
            else:
                report["failed"]["options"] = f"no rows ({errors} errors)"
            report["options_names"] = len(rows)
            report["options_errors"] = errors
    finally:
        if own:
            client.close()
    log(f"flow {day}: ok={report['ok']} failed={report['failed']}")
    return report


def backfill_finra(root: Path, end: dt.date, sessions: int, *, http: httpx.Client) -> int:
    """Fetch FINRA files for the `sessions` trading days before `end` that are missing.

    FINRA keeps every past day's file, so the short-ratio baseline need not
    wait a month to accumulate. Options snapshots cannot be backfilled this
    way; their baseline builds one session at a time.
    """
    from jarvis.core.clock import trading_days_between

    folder = root / "finra_short"
    folder.mkdir(parents=True, exist_ok=True)
    days = trading_days_between(end - dt.timedelta(days=sessions * 2 + 10), end - dt.timedelta(days=1))
    written = 0
    for day in days[-sessions:]:
        path = folder / f"{day.isoformat()}.parquet"
        if path.exists():
            continue
        frame = finra_short_volume(http, day)
        if frame is not None and not frame.empty:
            frame.to_parquet(path, index=False)
            written += 1
    return written


# -- features for research --------------------------------------------------------------


def _history(folder: Path, day: dt.date, lookback: int) -> pd.DataFrame:
    files = sorted(p for p in folder.glob("*.parquet") if p.stem <= day.isoformat())[-(lookback + 1):]
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True) if files else pd.DataFrame()


def flow_features(root: Path, day: dt.date, *, lookback: int = 20, min_history: int = 10) -> pd.DataFrame:
    """Each symbol's flow on `day` against its own trailing `lookback` days.

    z-scores are None (NaN) below `min_history` prior observations: a feed
    that started yesterday has no baseline, and a z-score on three points
    would be noise dressed as a measurement.
    """
    out: dict[str, dict] = {}

    def zs(frame: pd.DataFrame, value: str, name: str) -> None:
        if frame.empty or value not in frame:
            return
        for sym, g in frame.groupby("symbol"):
            g = g.sort_values("date")
            today = g[g["date"] == day.isoformat()]
            past = g[g["date"] < day.isoformat()][value].dropna().tail(lookback)
            if today.empty:
                continue
            x = float(today[value].iloc[-1])
            row = out.setdefault(sym, {"symbol": sym})
            row[name] = x
            sd = float(past.std()) if len(past) >= min_history else 0.0
            row[f"{name}_z"] = (x - float(past.mean())) / sd if sd > 0 else math.nan

    zs(_history(root / "finra_short", day, lookback), "short_ratio", "short_ratio")
    opt = _history(root / "options", day, lookback)
    if not opt.empty:
        opt = opt.assign(options_volume=opt["call_volume"] + opt["put_volume"])
        zs(opt, "options_volume", "options_volume")
        zs(opt, "put_call_volume", "put_call_volume")
        zs(opt, "atm_call_iv", "atm_call_iv")
    return pd.DataFrame(list(out.values()))
