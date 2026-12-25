"""Equity screen: a broad factor pass, a deep six-part score, correlation-capped picks.

Three stages, each with its rules fixed in code before any result is seen:

1. **Factor screen** over the APEX snapshot universe (USD reporters, at least
   80% complete, current prices, 260 sessions, $20M median daily dollar volume).
   Equal-weight mean of four percentile ranks:
     quality   ROA, operating margin, -accruals, -debt/equity  (Asness, Frazzini, Pedersen)
     value     earnings yield, operating-cash-flow yield
     momentum  12-1 month total return                         (Jegadeesh, Titman)
     low beta  -beta against SPY, 252 daily returns            (Frazzini, Pedersen)

2. **Deep score** on a candidate list, mean of six ranks within that list
   (at least four must be computable):
     not_priced_in   3-year revenue CAGR minus the growth the price implies
     safety_margin   zero-growth DCF value / price
     cheap_vs_peers  earnings yield / its sector's median in the factor screen
     quality         the factor screen's quality rank
     trend           12-1 month momentum
     downside        low 1-year volatility and a shallow fall from the 52-week high
   The DCF uses `valuation_run.discount_rate`, the same rule as `jarvis value`.

3. **Selection** walks down the deep score and skips any stock whose daily
   return correlation with one already chosen is at or above the threshold.

Nothing here is a forecast. The research programme found no validated return
edge; this ranks evidence and controls concentration.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["deep_score", "factor_screen", "is_ai_tech", "select_uncorrelated"]

TRADING_DAYS = 252
DEEP_COMPONENTS = ("not_priced_in", "safety_margin", "cheap_vs_peers", "quality", "trend", "downside")


def is_ai_tech(entry: dict | None) -> bool:
    """Semis 3674, computers 357x, components 367x, comm equipment 366x,
    software/services 737x, or the SEC sector 'Technology'."""
    e = entry or {}
    sic = str(e.get("sic") or "")
    return sic[:3] in ("357", "367", "366", "737") or sic == "3674" or e.get("sector") == "Technology"


def _rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True)


def factor_screen(snapshot: pd.DataFrame, frames: Any, sectors: dict, *, today: dt_date_like = None,
                  min_dollar_vol: float = 20e6, min_sessions: int = 260, max_lag: int = 3) -> pd.DataFrame:
    """`frames(symbol)` returns a bar frame with date, close, volume, adj_close (or None)."""
    today = pd.Timestamp(today or pd.Timestamp.today().normalize())
    snap = snapshot[(snapshot.reporting_currency == "USD") & (snapshot.completeness >= 0.8)].copy()
    spy = frames("SPY")
    spy_r = pd.Series(spy["adj_close"].values, index=pd.to_datetime(spy["date"])).pct_change().dropna().tail(TRADING_DAYS)
    rows = []
    for sym in snap.symbol:
        f = frames(sym)
        if f is None or len(f) < min_sessions:
            continue
        idx = pd.to_datetime(f["date"])
        if np.busday_count(idx.iloc[-1].date(), today.date()) > max_lag:
            continue
        dv = float((f["close"] * f["volume"]).tail(60).median())
        if not dv or dv < min_dollar_vol:
            continue
        c = pd.Series(f["adj_close"].astype(float).values, index=idx)
        r = c.pct_change().dropna()
        j = pd.concat([r, spy_r], axis=1, join="inner").dropna()
        beta = float(np.cov(j.iloc[:, 0], j.iloc[:, 1])[0, 1] / j.iloc[:, 1].var()) if len(j) > 200 else np.nan
        e = sectors.get(sym) or {}
        rows.append(dict(symbol=sym, dollar_vol_m=dv / 1e6,
                         mom_12_1=c.iloc[-22] / c.iloc[-253] - 1 if len(c) >= 253 else np.nan,
                         beta=beta, vol=float(r.tail(TRADING_DAYS).std() * math.sqrt(TRADING_DAYS)),
                         above_sma200=bool(c.iloc[-1] > c.tail(200).mean()),
                         dd_52w=float(c.iloc[-1] / c.tail(TRADING_DAYS).max() - 1),
                         sector=e.get("sector") or "UNKNOWN", name=e.get("name", ""), ai_tech=is_ai_tech(e)))
    if not rows:
        return pd.DataFrame()
    df = snap.merge(pd.DataFrame(rows), on="symbol")
    df["q"] = pd.concat([_rank(df.return_on_assets), _rank(df.operating_margin), _rank(-df.accruals),
                         _rank(-df.debt_to_equity)], axis=1).mean(axis=1)
    df["v"] = pd.concat([_rank(df.earnings_yield), _rank(df.operating_cash_flow_yield)], axis=1).mean(axis=1)
    df["m"] = _rank(df.mom_12_1)
    df["lb"] = _rank(-df.beta)
    df["composite"] = df[["q", "v", "m", "lb"]].mean(axis=1)
    return df.sort_values("composite", ascending=False).set_index("symbol")


dt_date_like = Any


def deep_score(symbols: Iterable[str], screen: pd.DataFrame, layer: Any, *, sectors: dict,
               damo: dict | None, rf: float | None, min_components: int = 4) -> pd.DataFrame:
    """Six-part score for `symbols`, using filings, prices and the shared discount rule."""
    from jarvis.research import dcf
    from jarvis.research.valuation_run import discount_rate

    sec_med_ey = screen.groupby("sector").earnings_yield.median() if not screen.empty else pd.Series(dtype=float)
    spy = layer.closes("SPY")
    rows: dict[str, dict] = {}
    for n in dict.fromkeys(s.upper() for s in symbols):
        p = layer.closes(n)
        if not p.known or len(p.series) < 200:
            continue
        company = layer.company(n)
        if company is None:
            continue
        inp = dcf.inputs_from_filings(n, company, dcf.Sourced(p.last, p.source),
                                      split_events=layer.split_events(n), price_date=p.last_date)
        if inp.currency != "USD":
            continue
        s = p.series
        r = s.pct_change().dropna().tail(TRADING_DAYS)
        beta_w = dcf.weekly_beta(s, spy.series) if spy.known else dcf.Sourced(None, "UNKNOWN")
        disc, _, _, _ = discount_rate(layer, n, beta_w, rf=rf, damo=damo, sectors=sectors)
        mult = dcf.multiples(inp)
        sector = (screen.sector.get(n) if n in screen.index else None) or (sectors.get(n) or {}).get("sector") or "UNKNOWN"
        row = dict(sector=sector, ai_tech=is_ai_tech(sectors.get(n)), price=p.last, price_source=p.source,
                   vol=float(r.std() * math.sqrt(TRADING_DAYS)), dd52=float(s.iloc[-1] / s.tail(TRADING_DAYS).max() - 1),
                   mom=float(s.iloc[-22] / s.iloc[-253] - 1) if len(s) >= 253 else np.nan,
                   beta=beta_w.value, discount=disc.value, discount_source=disc.source,
                   rev_cagr=inp.revenue_cagr.value, pe=mult.pe, fcf_yield=mult.fcf_yield,
                   net_margin=mult.net_margin, mcap_b=(inp.market_cap.value or 0) / 1e9,
                   ttm_to=str(dcf.latest_period_end(inp.revenue_ttm)),
                   q=screen.q.get(n, np.nan) if n in screen.index else np.nan)
        ey = 1 / mult.pe if mult.pe else None
        row["value_vs_peers"] = ey / sec_med_ey[sector] if ey and sector in sec_med_ey and sec_med_ey[sector] else np.nan
        fcf, nd, sh = inp.fcf.value, inp.net_debt.value, inp.shares.value
        d = disc.value
        if None not in (fcf, nd, sh, d) and fcf > 0 and d > dcf.DEFAULT_TERMINAL_GROWTH:
            ig = dcf.implied_growth(p.last, fcf, d, net_debt=nd, shares=sh)
            bear = dcf.dcf_value(fcf, 0.0, d, net_debt=nd, shares=sh)
            g0 = min(max(inp.revenue_cagr.value or 0, 0), dcf.GROWTH_CAP)
            row.update(implied=ig, bear=bear, base=dcf.dcf_value(fcf, g0, d, net_debt=nd, shares=sh),
                       safety=bear / p.last,
                       not_priced=(inp.revenue_cagr.value - ig) if (ig is not None and inp.revenue_cagr.known) else np.nan)
        rows[n] = row
    df = pd.DataFrame(rows).T
    if df.empty:
        return df
    for c in ("vol", "dd52", "mom", "beta", "not_priced", "safety", "value_vs_peers", "q", "pe", "fcf_yield",
              "implied", "rev_cagr", "net_margin", "price", "discount", "bear", "base", "mcap_b"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    comp = pd.DataFrame({"not_priced_in": _rank(df.not_priced), "safety_margin": _rank(df.safety),
                         "cheap_vs_peers": _rank(df.value_vs_peers), "quality": _rank(df.q),
                         "trend": _rank(df.mom), "downside": (_rank(-df.vol) + _rank(df.dd52)) / 2})
    df = df.join(comp)
    df["n_components"] = comp.notna().sum(axis=1)
    df["score"] = comp.mean(axis=1)
    df["ai_tech"] = df["ai_tech"].astype(bool)
    return df[df.n_components >= min_components].sort_values("score", ascending=False)


def select_uncorrelated(ranked: pd.DataFrame, returns: pd.DataFrame, *, quotas: dict[bool, int],
                        threshold: float = 0.70, exclude: Iterable[str] = ()) -> tuple[list[str], dict[str, str]]:
    """Walk down `ranked` (by score), filling `quotas` {is_tech: count}, skipping a
    name correlated at or above `threshold` with one already chosen."""
    corr = returns.corr()
    chosen: list[str] = []
    skipped: dict[str, str] = {}
    banned = {x.upper() for x in exclude}
    for want_tech, k in quotas.items():
        got = 0
        for n in ranked.index:
            if got >= k or n in banned or bool(ranked.loc[n, "ai_tech"]) != want_tech or n not in corr:
                continue
            clash = [m for m in chosen if m in corr and abs(corr.loc[n, m]) >= threshold]
            if clash:
                skipped[n] = f"correlation {corr.loc[n, clash[0]]:.2f} with {clash[0]}"
                continue
            chosen.append(n)
            got += 1
    return chosen, skipped
