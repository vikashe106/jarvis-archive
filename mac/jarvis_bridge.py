"""
Bridge from the Mac tools to the JARVIS data layer, when this machine has it.

The Mac stack reads yfinance, an unofficial scrape with no citation. On the
Windows host the same repository also holds the JARVIS bar store and the SEC
filing cache, and those are the project's sourced data. This module lets the Mac
tools use them there without depending on them anywhere else:

  available()      True only when the `jarvis` package imports AND its data
                   folder has a bar store and filings. On a Mac with only this
                   folder it is False and every caller keeps its old source.
  history()        OHLCV from the bar store in this stack's column format.
  sec_overlay()    filing-based fundamentals, each with its source, to replace
                   the yfinance fields that have a primary source.

Never raises into a caller: any failure means "not available here", and the
caller falls back. Never touches the broker.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_LAYER = None
_TRIED = False


def _layer():
    global _LAYER, _TRIED
    if _TRIED:
        return _LAYER
    _TRIED = True
    try:
        if str(_REPO) not in sys.path:
            sys.path.append(str(_REPO))
        from jarvis.datalayer import DataLayer, available as _available
        if _available(_REPO / "data"):
            # No broker fallback from the Mac tools: they are research scripts,
            # and a stale bar store should send them to their own sources.
            _LAYER = DataLayer(_REPO / "data", broker=None)
    except Exception:
        _LAYER = None
    return _LAYER


def available() -> bool:
    return _layer() is not None


def history(ticker: str, start=None, end=None):
    """Daily OHLCV (Open/High/Low/Close/Volume, DatetimeIndex), total-return
    adjusted on every column, or None when the bar store has no current series."""
    layer = _layer()
    if layer is None:
        return None
    try:
        import pandas as pd
        frame = layer.ohlcv(ticker)
        if frame is None or frame.empty:
            return None
        out = pd.DataFrame({
            "Open": frame["open"].astype(float).values,
            "High": frame["high"].astype(float).values,
            "Low": frame["low"].astype(float).values,
            "Close": frame["adj_close"].astype(float).values,
            "Volume": frame["volume"].astype(float).values,
        }, index=pd.to_datetime(frame["date"]))
        if start is not None:
            out = out[out.index >= pd.Timestamp(start)]
        if end is not None:
            out = out[out.index <= pd.Timestamp(end)]
        return out if len(out) else None
    except Exception:
        return None


def sec_overlay(ticker: str) -> dict | None:
    """Fields with a primary source: {field: (value, source)}, or None.

    Only what a filing or the bar store actually states is returned. A field
    the filing does not carry is left out, so the caller keeps its own value
    for it -- labelled as that source, not as SEC.
    """
    layer = _layer()
    if layer is None:
        return None
    try:
        from jarvis.research import dcf
        company = layer.company(ticker)
        if company is None:
            return None
        priced = layer.closes(ticker, broker=False)
        price = dcf.Sourced(priced.last, priced.source)
        inp = dcf.inputs_from_filings(ticker.upper(), company, price)
        if inp.currency != "USD":
            return None  # a non-USD filer's figures beside a USD price mislead
        out: dict[str, tuple[float, str]] = {}

        def put(field: str, s) -> None:
            if s is not None and s.value is not None:
                out[field] = (float(s.value), f"SEC: {s.source}")

        put("fcf", inp.fcf if inp.fcf.known else None)
        put("operating_cf", inp.ocf_ttm)
        put("total_debt", inp.debt)
        put("total_cash", inp.cash)
        put("shares", inp.shares)
        if priced.known:
            out["price"] = (float(priced.last), f"JARVIS {priced.source}")
            if inp.shares.known:
                out["market_cap"] = (priced.last * inp.shares.value,
                                     "JARVIS price x SEC diluted shares")
        if inp.net_income_ttm.known and inp.revenue_ttm.known and inp.revenue_ttm.value:
            out["profit_margin"] = (inp.net_income_ttm.value / inp.revenue_ttm.value,
                                    "SEC: TTM net income / TTM revenue")
        bench = layer.closes("SPY", broker=False)
        if priced.known and bench.known:
            beta = dcf.weekly_beta(priced.series, bench.series)
            if beta.known:
                out["beta"] = (beta.value, f"JARVIS {beta.source}")
        return out or None
    except Exception:
        return None


def real_book(max_age_days: float | None = None, broker: str = "Robinhood", path=None,
              account: str = "0001") -> dict | None:
    """One manual account, capped by the hard portfolio freshness limit."""
    if broker != "Robinhood":
        return None
    try:
        if str(_REPO) not in sys.path:
            sys.path.append(str(_REPO))
        from jarvis.portfolio.capital import read_account
        path = Path(path) if path else _REPO / "data" / "real" / "book.json"
        a = read_account(path, suffix=account,
                         max_age=max_age_days * 86400 if max_age_days is not None else None)
        if a is None:
            return None
        positions = [{"ticker": p["symbol"], "shares": float(p["quantity"]),
                      "average_cost": p.get("average_cost"), "price": p["price"]}
                     for p in a["positions"]]
        return {"bankroll": float(a["reported_value"]), "positions": positions,
                "source": f"Robinhood {a['number']} via jarvis xray, as of {a['as_of']}"}
    except Exception:
        return None
