#!/usr/bin/env python3
"""
level2_microstructure.py — order-book analytics + Webull Execution Quality Score.

Real Level 2 (get_stock_quotes depth / footprint / tick) is quote-gated on OpenAPI,
so today this runs in two honest modes:
  1) FALLBACK: Level-1 spread + ADV + freshness (conservative).
  2) MANUAL: user-entered desktop L2 observations, clearly labeled non-API.
If/when Advanced Quotes is purchased, pass real depth into order_book_metrics().

The Execution Quality Score (0-100) gates/reduces size. It NEVER inflates alpha —
it only constrains how/whether to execute.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class BookMetrics:
    spread_dollars: float | None = None
    spread_bps: float | None = None
    top_bid_size: float | None = None
    top_ask_size: float | None = None
    bid_depth: float | None = None
    ask_depth: float | None = None
    imbalance: float | None = None       # (bidDepth-askDepth)/(sum)
    thin_book: bool | None = None
    liquidity_walls: list = field(default_factory=list)
    source: str = "none"
    caveats: list = field(default_factory=list)


def order_book_metrics(bids: list[tuple[float, float]] | None,
                       asks: list[tuple[float, float]] | None,
                       source: str = "webull") -> BookMetrics:
    """bids/asks: lists of (price, size) best-first. Returns microstructure metrics."""
    m = BookMetrics(source=source)
    if not bids or not asks:
        m.caveats.append("no order book — L2 gated or not provided")
        m.source = "none"
        return m
    bb, ba = bids[0][0], asks[0][0]
    mid = (bb + ba) / 2
    m.spread_dollars = round(ba - bb, 4)
    m.spread_bps = round((ba - bb) / mid * 1e4, 1)
    m.top_bid_size, m.top_ask_size = bids[0][1], asks[0][1]
    m.bid_depth = sum(s for _, s in bids)
    m.ask_depth = sum(s for _, s in asks)
    tot = (m.bid_depth + m.ask_depth) or 1
    m.imbalance = round((m.bid_depth - m.ask_depth) / tot, 3)
    m.thin_book = (m.bid_depth + m.ask_depth) < 2000  # shares; tune per name
    avg = tot / (len(bids) + len(asks))
    for p, s in bids + asks:
        if s > 4 * avg:
            m.liquidity_walls.append({"price": p, "size": s, "side": "bid" if (p <= mid) else "ask"})
    return m


def manual_l2(symbol: str, *, bid=None, ask=None, bid_size=None, ask_size=None,
              note="") -> BookMetrics:
    """Desktop-observed L2 entered by the user. Labeled non-API context only."""
    bids = [(bid, bid_size or 0)] if bid else None
    asks = [(ask, ask_size or 0)] if ask else None
    m = order_book_metrics(bids, asks, source="manual_desktop")
    m.caveats.append("MANUAL desktop observation — NOT API-verified; context only")
    if note:
        m.caveats.append(f"user note: {note}")
    return m


@dataclass
class ExecutionQuality:
    symbol: str
    score: float
    verdict: str                 # clean | limit_ok | caution | avoid
    order_type: str              # marketable_limit | limit | wait
    suggested_limit: float | None = None
    size_multiplier: float = 1.0
    reasons: list = field(default_factory=list)
    vetoes: list = field(default_factory=list)


def execution_quality_score(symbol: str, *, last: float | None,
                            spread_bps: float | None = None,
                            book: BookMetrics | None = None,
                            adv_dollar: float | None = None,
                            freshness: str = "delayed",
                            fractional: bool = True,
                            preview_ok: bool | None = None,
                            order_dollars: float | None = None,
                            session: str = "regular") -> ExecutionQuality:
    """0-100 execution-quality score. Conservative when microstructure is unknown.
    Can VETO (avoid) or reduce size — never adds alpha."""
    score = 100.0
    reasons, vetoes = [], []

    # data freshness (gated Webull → yfinance delayed is a real penalty for open precision)
    if freshness in ("entitlement_blocked", "unavailable"):
        score -= 25; reasons.append("no live quote feed (-25)")
    elif freshness.startswith("~15min") or freshness == "delayed":
        score -= 12; reasons.append("delayed quote (-12)")
    elif freshness == "EOD":
        score -= 18; reasons.append("EOD-only quote (-18)")

    # spread
    sb = spread_bps if spread_bps is not None else (book.spread_bps if book else None)
    if sb is None:
        score -= 10; reasons.append("spread unknown (-10)")
    elif sb > 50: score -= 30; vetoes.append(f"wide spread {sb:.0f}bps")
    elif sb > 25: score -= 18; reasons.append(f"spread {sb:.0f}bps (-18)")
    elif sb > 12: score -= 8; reasons.append(f"spread {sb:.0f}bps (-8)")

    # depth / book
    if book and book.source not in ("none",):
        if book.thin_book: score -= 20; vetoes.append("thin book")
        if book.imbalance is not None and book.imbalance < -0.4:
            score -= 8; reasons.append("ask-heavy imbalance (-8)")
    else:
        score -= 8; reasons.append("no L2 depth (-8, L2 gated)")

    # ADV liquidity
    if adv_dollar is None:
        score -= 5; reasons.append("ADV unknown (-5)")
    elif adv_dollar < 5e6: score -= 30; vetoes.append(f"illiquid ADV ${adv_dollar/1e6:.1f}M")
    elif adv_dollar < 10e6: score -= 15; reasons.append(f"thin ADV ${adv_dollar/1e6:.1f}M (-15)")

    # price floor
    if last is not None and last < 2: score -= 25; vetoes.append("sub-$2 (too speculative)")
    elif last is not None and last < 5: score -= 10; reasons.append("sub-$5 (-10)")

    # preview / fractional / session
    if preview_ok is False: score -= 40; vetoes.append("order preview failed")
    if not fractional and order_dollars and last and order_dollars < last:
        score -= 10; reasons.append("no fractional & order < 1 share (-10)")
    if session in ("premarket", "afterhours"): score -= 10; reasons.append(f"{session} thin (-10)")

    score = max(0.0, min(100.0, score))
    if vetoes or score < 50:
        verdict, otype, mult = "avoid", "wait", 0.0
    elif score < 70:
        verdict, otype, mult = "caution", "limit", 0.5
    elif score < 85:
        verdict, otype, mult = "limit_ok", "limit", 1.0
    else:
        verdict, otype, mult = "clean", "marketable_limit", 1.0

    # suggested limit: marketable but capped; without a live ask, use last + small buffer
    sl = None
    if last is not None:
        buf = 1.001 if verdict == "clean" else 1.003
        sl = round(last * buf, 2)
    return ExecutionQuality(symbol, round(score, 1), verdict, otype, sl, mult,
                            reasons, vetoes)


def format_exec(e: ExecutionQuality) -> str:
    L = [f"  EXEC {e.symbol}: score={e.score}/100  verdict={e.verdict}  "
         f"order={e.order_type}  size_x{e.size_multiplier}  limit≈{e.suggested_limit}"]
    if e.vetoes: L.append("    VETO: " + "; ".join(e.vetoes))
    if e.reasons: L.append("    " + "; ".join(e.reasons))
    return "\n".join(L)


if __name__ == "__main__":
    # demo: fallback mode (no L2), liquid large-cap, delayed quote
    e = execution_quality_score("CRWD", last=682.8, spread_bps=6, adv_dollar=2.6e9,
                                freshness="delayed", preview_ok=True)
    print(format_exec(e))
    # demo: pump microcap should be VETOED
    e2 = execution_quality_score("ADTX", last=0.0127, spread_bps=120, adv_dollar=1.5e6,
                                 freshness="delayed", preview_ok=True)
    print(format_exec(e2))
