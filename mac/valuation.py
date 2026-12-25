"""
Individual-stock fundamentals + valuation snapshot (free, via yfinance).

Fills a gap the swing tools never covered: the swing score is technical + catalyst
only. This adds the quality / valuation / analyst-estimate lens for a name.

Honesty, same as the rest of the stack:
  - The interpretive flags (cheap/rich, high/low quality) are HEURISTIC context,
    not alpha. We found no reliable predictive edge in technicals; fundamentals
    are a sanity/quality overlay, not a forecast.
  - The ONE component with documented factor backing is EPS-estimate REVISION
    momentum (analysts revising estimates up tends to precede drift). It's
    surfaced explicitly and labelled.
  - Network only at the edge: pass info/growth_df/revisions_df to compute purely
    (testable without a fetch).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Fundamentals:
    ticker: str
    price: float | None
    market_cap: float | None
    trailing_pe: float | None
    forward_pe: float | None
    peg: float | None
    pb: float | None
    profit_margin: float | None
    operating_margin: float | None
    roe: float | None
    revenue_growth: float | None
    earnings_growth: float | None
    beta: float | None
    fcf: float | None
    operating_cf: float | None
    total_debt: float | None
    total_cash: float | None
    shares: float | None
    target_mean: float | None
    target_high: float | None
    target_low: float | None
    recommendation: str | None
    eps_up_30d: int | None      # analyst EPS-estimate revisions, last 30d
    eps_down_30d: int | None
    ltg: float | None           # long-term growth estimate (fraction)
    fwd1y_growth: float | None   # next-year growth estimate (fraction)
    price_freshness: str | None = None   # set when a real-time price overrode yfinance's delayed one
    # field -> where it came from. Empty means every field is yfinance's. On the
    # Windows host, fields with a primary source are replaced by SEC filings and
    # the JARVIS bar store (see jarvis_bridge.py) and say so here.
    sources: dict | None = None


def _num(v):
    try:
        f = float(v)
        return f if f == f else None      # filter NaN
    except (TypeError, ValueError):
        return None


def fetch_fundamentals(ticker: str, info: dict | None = None,
                       growth_df=None, revisions_df=None,
                       realtime: bool = False) -> Fundamentals | None:
    """Build a Fundamentals snapshot. Pass info/growth_df/revisions_df to compute
    without network (tests); otherwise they're fetched from yfinance.

    realtime=True overrides the (delayed) yfinance price with the paid real-time
    Webull price when available (via price_source.current_price), and records
    price_freshness so nothing presents a delayed print as live. Kept OPT-IN and
    default False so bulk callers (the universe batch) stay on the fast batched
    path — real-time is for interactive single-name tools where a human is about
    to act."""
    live = info is None  # only live calls get the SEC overlay; tests stay pure
    if info is None:
        try:
            import yfinance as yf
            t = yf.Ticker(ticker)
            info = t.info
            try:
                growth_df = t.growth_estimates
            except Exception:
                growth_df = None
            try:
                revisions_df = t.eps_revisions
            except Exception:
                revisions_df = None
        except Exception:
            info = {}
    if not info and not (live and _overlay_available()):
        return None
    info = info or {}

    ltg = fwd1y = None
    if growth_df is not None and not getattr(growth_df, "empty", True):
        col = "stockTrend" if "stockTrend" in growth_df.columns else growth_df.columns[0]
        if "LTG" in growth_df.index:
            ltg = _num(growth_df.loc["LTG", col])
        if "+1y" in growth_df.index:
            fwd1y = _num(growth_df.loc["+1y", col])

    eps_up = eps_down = None
    if revisions_df is not None and not getattr(revisions_df, "empty", True):
        # use the current fiscal year ('0y') row when present, else the first row
        row = "0y" if "0y" in revisions_df.index else revisions_df.index[0]
        if "upLast30days" in revisions_df.columns:
            eps_up = _num(revisions_df.loc[row, "upLast30days"])
        if "downLast30days" in revisions_df.columns:
            eps_down = _num(revisions_df.loc[row, "downLast30days"])

    g = info.get
    price = _num(g("currentPrice")) or _num(g("regularMarketPrice"))
    price_freshness = None
    if realtime:
        try:
            import price_source
            rp = price_source.current_price(ticker)
            if rp.price is not None:
                price = rp.price
                price_freshness = rp.freshness
        except Exception:
            pass
    f = Fundamentals(
        ticker=ticker.upper(),
        price=price,
        market_cap=_num(g("marketCap")),
        trailing_pe=_num(g("trailingPE")), forward_pe=_num(g("forwardPE")),
        peg=_num(g("pegRatio") or g("trailingPegRatio")), pb=_num(g("priceToBook")),
        profit_margin=_num(g("profitMargins")), operating_margin=_num(g("operatingMargins")),
        roe=_num(g("returnOnEquity")), revenue_growth=_num(g("revenueGrowth")),
        earnings_growth=_num(g("earningsGrowth")), beta=_num(g("beta")),
        fcf=_num(g("freeCashflow")), operating_cf=_num(g("operatingCashflow")),
        total_debt=_num(g("totalDebt")), total_cash=_num(g("totalCash")),
        shares=_num(g("sharesOutstanding")),
        target_mean=_num(g("targetMeanPrice")), target_high=_num(g("targetHighPrice")),
        target_low=_num(g("targetLowPrice")), recommendation=g("recommendationKey"),
        eps_up_30d=None if eps_up is None else int(eps_up),
        eps_down_30d=None if eps_down is None else int(eps_down),
        ltg=ltg, fwd1y_growth=fwd1y, price_freshness=price_freshness)
    return _apply_overlay(f) if live else f


def _overlay_available() -> bool:
    try:
        import jarvis_bridge
        return jarvis_bridge.available()
    except Exception:
        return False


def _apply_overlay(f: Fundamentals) -> Fundamentals | None:
    """Replace yfinance fields that have a primary source with SEC / bar-store
    figures, and record every field's source. A real-time Webull price, when it
    answered, is kept: it is fresher than any close."""
    try:
        import jarvis_bridge
        overlay = jarvis_bridge.sec_overlay(f.ticker)
    except Exception:
        overlay = None
    sources = {}
    if overlay:
        for field, (value, source) in overlay.items():
            if field == "price" and f.price_freshness and "webull" in f.price_freshness:
                continue
            setattr(f, field, value)
            sources[field] = source
            if field == "price":
                f.price_freshness = source
    yf_fields = [k for k in ("trailing_pe", "forward_pe", "peg", "pb", "operating_margin", "roe",
                             "revenue_growth", "earnings_growth", "target_mean", "recommendation",
                             "eps_up_30d", "ltg", "fwd1y_growth") if getattr(f, k) is not None]
    for k in yf_fields:
        sources.setdefault(k, "yfinance (unofficial, uncited)")
    f.sources = sources or None
    if f.price is None and not overlay:
        return None
    return f


def assess(f: Fundamentals) -> list[str]:
    """Heuristic context flags (NOT alpha). The revision line is the only one with
    factor backing and is labelled as such."""
    out = []
    # valuation
    if f.peg is not None:
        if f.peg < 1:
            out.append(f"PEG {f.peg:.2f} (<1) — cheap relative to its growth")
        elif f.peg > 2.5:
            out.append(f"PEG {f.peg:.2f} (>2.5) — rich relative to its growth")
        else:
            out.append(f"PEG {f.peg:.2f} — fair-ish vs growth")
    if f.forward_pe and f.trailing_pe and f.forward_pe < f.trailing_pe:
        out.append(f"forward P/E {f.forward_pe:.0f} < trailing {f.trailing_pe:.0f} — "
                   "earnings expected to grow")
    # quality
    if f.roe is not None and f.roe > 0.20:
        out.append(f"ROE {f.roe:.0%} (>20%) — high quality / capital-efficient")
    if f.profit_margin is not None and f.profit_margin > 0.15:
        out.append(f"net margin {f.profit_margin:.0%} — strong profitability")
    # balance sheet
    if f.total_cash is not None and f.total_debt is not None:
        net = f.total_cash - f.total_debt
        out.append(f"net {'cash' if net >= 0 else 'debt'} "
                   f"${abs(net) / 1e9:.1f}B")
    # cash generation
    if f.fcf is not None:
        if f.fcf <= 0:
            out.append("⚠ negative/▼ free cash flow — DCF not meaningful")
        elif f.market_cap:
            out.append(f"FCF yield {f.fcf / f.market_cap:.1%}")
    # analyst targets
    if f.target_mean and f.price:
        out.append(f"analyst mean target {f.target_mean / f.price - 1:+.0%} vs price "
                   f"({f.recommendation})")
    # EPS revisions — the factor-backed signal
    if f.eps_up_30d is not None and f.eps_down_30d is not None:
        net = f.eps_up_30d - f.eps_down_30d
        tag = "net UP" if net > 0 else "net DOWN" if net < 0 else "flat"
        out.append(f"★ EPS revisions 30d: {f.eps_up_30d}↑ / {f.eps_down_30d}↓ "
                   f"({tag}) — revision momentum is the one factor-backed signal here")
    return out


def format_fundamentals(f: Fundamentals) -> str:
    if f is None:
        return "  (fundamentals unavailable)"
    L = [f"  FUNDAMENTALS — {f.ticker}"]
    if f.price:
        fresh = f"  [{f.price_freshness}]" if f.price_freshness else ""
        L.append(f"  Price ${f.price:,.2f}{fresh} | mkt cap "
                 f"${(f.market_cap or 0) / 1e9:,.0f}B | beta {f'{f.beta:.2f}' if f.beta else 'n/a'}")
    pe_t = f"{f.trailing_pe:.1f}" if f.trailing_pe else "n/a"
    pe_f = f"{f.forward_pe:.1f}" if f.forward_pe else "n/a"
    L.append(f"  P/E {pe_t} trail / {pe_f} fwd | "
             f"rev growth {f.revenue_growth:.0%}" if f.revenue_growth is not None
             else f"  P/E {pe_t} trail / {pe_f} fwd")
    if f.sources:
        sec = sorted(k for k, v in f.sources.items() if not v.startswith("yfinance"))
        yf = sorted(k for k, v in f.sources.items() if v.startswith("yfinance"))
        if sec:
            L.append(f"  Sourced (SEC filings / JARVIS bar store): {', '.join(sec)}")
        if yf:
            L.append(f"  yfinance only (unofficial, uncited): {', '.join(yf)}")
    L.append("  Reads:")
    L += [f"    - {x}" for x in assess(f)]
    L.append("  ⚠ Heuristic context, not a forecast. Only the ★ revision line has "
             "factor backing.")
    return "\n".join(L)


def main() -> int:
    import sys
    tk = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    print(format_fundamentals(fetch_fundamentals(tk)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
