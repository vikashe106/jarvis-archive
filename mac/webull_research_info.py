#!/usr/bin/env python3
"""
webull_research_info.py — Webull-native research (analyst, profile, movers) + fallback.

These Webull endpoints are LIVE without the quote subscription (verified 2026-06-14):
    get_analyst_rating, get_analyst_target_price, get_company_profile,
    get_most_active, get_gainers_losers
Claude fetches the MCP text; these functions parse it into structured, source-labeled
data. Price/sector/mktcap fall back to yfinance; insider context reuses insider_signal.

NEWS: no Webull MCP news tool exists → desktop-only. `news()` returns a manual-capture
stub, never fabricated headlines.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field


def _num(s):
    try:
        return float(str(s).replace(",", "").strip())
    except Exception:
        return None


def _row(text: str, label: str):
    # (?<![A-Za-z] ) rejects a label that is the tail of a longer one
    #   ("Buy" inside "Strong Buy", "Volume" inside "Relative Volume").
    # value terminates at a 2+-space gap (next inline field), newline, or end —
    #   so multi-field lines like "Volume: X  Turnover: Y" parse cleanly.
    m = re.search(rf"(?<![A-Za-z] ){re.escape(label)}\s*:?\s*([^\n]*?)(?:\s{{2,}}|\n|$)", text)
    return m.group(1).strip() if m else None


# --------------------------------------------------------------------------- #
# Parsers for the LIVE Webull text formats
# --------------------------------------------------------------------------- #
def parse_analyst_rating(text: str) -> dict:
    """Webull get_analyst_rating text → dict + bullishness score 0-100."""
    g = lambda lbl: _num(_row(text, lbl))
    d = {
        "total": g("Total Analysts"),
        "strong_buy": g("Strong Buy"),
        "buy": g("Buy"),
        "hold": g("Hold"),
        "sell": g("Sell"),
        "under_perform": g("Under Perform"),
        "effective": _row(text, "Effective Since"),
        "source": "webull",
    }
    tot = d["total"] or 0
    if tot:
        # weighted: strong_buy=1, buy=.75, hold=.5, underperform=.25, sell=0
        sb, b, h, up, se = (d[k] or 0 for k in ("strong_buy", "buy", "hold", "under_perform", "sell"))
        d["consensus_score"] = round((sb * 1 + b * .75 + h * .5 + up * .25 + se * 0) / tot * 100, 1)
    else:
        d["consensus_score"] = None
    return d


def parse_analyst_target(text: str) -> dict:
    g = lambda lbl: _num(_row(text, lbl))
    return {"mean": g("Mean"), "median": g("Median"), "high": g("High"),
            "low": g("Low"), "currency": _row(text, "Currency"), "source": "webull"}


def parse_company_profile(text: str) -> dict:
    return {
        "name": _row(text, "Company Name"),
        "exchange": _row(text, "Exchange"),
        "ceo": _row(text, "CEO"),
        "employees": _num(_row(text, "Employees")),
        "established": _row(text, "Established"),
        "industries": _row(text, "Industries"),
        "source": "webull",
    }


_MOVER_BLOCK = re.compile(
    r"([A-Z\.]{1,6})\s*-\s*(.+?)\s*\(instrument_id:\s*(\d+)\)(.*?)(?=\n\s*[A-Z\.]{1,6}\s*-\s|\Z)",
    re.S)


def parse_movers(text: str) -> list[dict]:
    """Webull get_most_active / get_gainers_losers text → list of dicts."""
    out = []
    for sym, name, iid, body in _MOVER_BLOCK.findall(text):
        out.append({
            "symbol": sym, "name": name.strip(), "instrument_id": iid,
            "price": _num(_row(body, "Price")),
            "change_ratio": _num(_row(body, "Change Ratio")),
            "volume": _num(_row(body, "Volume")),
            "relvol_10d": _num(_row(body, "Relative Volume 10d")),
            "amplitude": _num(_row(body, "Amplitude")),
            "market_value": _num(_row(body, "Market Value")),
            "exchange": _row(body, "Exchange"),
            "source": "webull",
        })
    return out


def filter_movers(movers: list[dict], min_price=5.0, min_dollar_vol=10_000_000,
                  max_amplitude=0.40) -> tuple[list[dict], list[dict]]:
    """Apply liquidity / anti-pump filters. Returns (kept, rejected_with_reason)."""
    kept, rej = [], []
    for m in movers:
        p, v, amp = m.get("price"), m.get("volume"), m.get("amplitude")
        dollar_vol = (p or 0) * (v or 0)
        why = []
        if p is None or p < min_price:
            why.append(f"price ${p} < ${min_price}")
        if dollar_vol < min_dollar_vol:
            why.append(f"$vol ${dollar_vol/1e6:.1f}M < ${min_dollar_vol/1e6:.0f}M")
        if amp is not None and amp > max_amplitude:
            why.append(f"amplitude {amp:.0%} > {max_amplitude:.0%} (pump-like)")
        (rej if why else kept).append({**m, "reject_reason": "; ".join(why)} if why else m)
    return kept, rej


# --------------------------------------------------------------------------- #
# Per-candidate research bundle
# --------------------------------------------------------------------------- #
@dataclass
class ResearchBundle:
    symbol: str
    profile: dict | None = None
    rating: dict | None = None
    target: dict | None = None
    insider: dict | None = None
    yf: dict | None = None
    upside_to_mean: float | None = None
    upside_to_median: float | None = None
    sources: list = field(default_factory=list)
    caveats: list = field(default_factory=list)


def research_bundle(symbol: str, *, profile_text=None, rating_text=None,
                    target_text=None, last_price=None, with_insider=True) -> ResearchBundle:
    rb = ResearchBundle(symbol)
    if profile_text:
        rb.profile = parse_company_profile(profile_text); rb.sources.append("webull:profile")
    if rating_text:
        rb.rating = parse_analyst_rating(rating_text); rb.sources.append("webull:rating")
    if target_text:
        rb.target = parse_analyst_target(target_text); rb.sources.append("webull:target")

    # price for upside math: prefer passed-in, else yfinance
    px = last_price
    if px is None:
        try:
            import yfinance as yf
            px = float(yf.Ticker(symbol).fast_info.last_price)
            rb.yf = {"last_price": px}; rb.sources.append("yfinance:price")
        except Exception:
            rb.caveats.append("no price available for upside calc")
    if px and rb.target:
        if rb.target.get("mean"):
            rb.upside_to_mean = round((rb.target["mean"] - px) / px * 100, 1)
        if rb.target.get("median"):
            rb.upside_to_median = round((rb.target["median"] - px) / px * 100, 1)

    if with_insider:
        try:
            import insider_signal as ins
            s = ins.analyze(symbol)
            rb.insider = {"score": s.score, "buys": s.open_market_buys,
                          "buyers": s.distinct_buyers, "cluster": s.cluster,
                          "value": s.total_buy_value, "senior": s.most_senior_buyer}
            rb.sources.append("edgar:insider")
        except Exception as e:
            rb.caveats.append(f"insider unavailable: {type(e).__name__}")
    return rb


def news(symbol: str) -> dict:
    """No Webull MCP news tool exists. Return a manual-capture stub — never fabricate."""
    return {"symbol": symbol, "status": "desktop_only", "headlines": [],
            "caveat": "No programmatic Webull news. Paste desktop headlines via "
                      "webull_desktop_research_workflow; or use yfinance/AV news, labeled."}


def format_bundle(rb: ResearchBundle) -> str:
    L = [f"  RESEARCH: {rb.symbol}"]
    if rb.profile:
        L.append(f"    {rb.profile.get('name')} | {rb.profile.get('industries')} | CEO {rb.profile.get('ceo')}")
    if rb.rating and rb.rating.get("consensus_score") is not None:
        r = rb.rating
        L.append(f"    Analysts {r['total']:.0f}: SB{r['strong_buy']:.0f}/B{r['buy']:.0f}/"
                 f"H{r['hold']:.0f}/S{r['sell']:.0f}  consensus {r['consensus_score']}/100")
    if rb.target:
        L.append(f"    Target mean ${rb.target.get('mean')} median ${rb.target.get('median')}  "
                 f"upside→mean {rb.upside_to_mean}% / median {rb.upside_to_median}%")
    if rb.insider:
        i = rb.insider
        L.append(f"    Insider score {i['score']:.0f} ({i['buys']} buys, cluster={i['cluster']}) "
                 f"[context tag only]")
    L.append(f"    sources: {', '.join(rb.sources) or 'none'}")
    for c in rb.caveats:
        L.append(f"    ⓘ {c}")
    return "\n".join(L)


if __name__ == "__main__":
    # self-test against the verified-live Webull payloads (2026-06-14)
    rating = "Total Analysts:  54\n  Strong Buy: 31\n  Buy: 11\n  Hold: 11\n  Sell: 0\n  Under Perform: 1\n  Effective Since: 2026-06-11"
    target = "Mean: 712.37\n  Median: 750\n  High: 850\n  Low: 413\n  Currency: USD"
    rb = research_bundle("CRWD", rating_text=rating, target_text=target,
                         last_price=682.80, with_insider=False)
    print(format_bundle(rb))
