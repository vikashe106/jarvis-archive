"""
Liquidity-aware transaction-cost / slippage model.

WHY: every edge study so far used a FLAT cost (10-20 bps round-trip). That is
fine for SPY/QQQ but dangerously optimistic for the small/micro-cap names that
DOMINATE insider open-market buying — a 20 bp assumption can manufacture an edge
that real slippage would erase. This module sizes cost by average dollar volume
(ADV) so an illiquid name is charged what it would really cost, and flags names
too illiquid for a retail swing trade to touch at all.

Everything here is PURE and unit-tested. ADV must be measured AS OF the event
(trailing window, no look-ahead) by the caller.

Pre-declared cost ladder (round-trip, all-in: spread + impact + commission).
These are conservative MIDPOINTS of the bands; `pessimistic()` uses the upper
end. They are declared HERE, before any result is seen, so they can't be tuned
to rescue a signal.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

FLAT_COST = 0.0020          # the old flat 20 bp assumption, kept for comparison
MIN_PRICE = 1.00            # below this = penny stock, reject (spread dominates)
MICROCAP_ADV = 1_000_000    # ADV < $1M/day = untradeable for a retail swing book

# (min ADV $/day, round_trip_mid, round_trip_pessimistic). Descending by ADV.
COST_LADDER = [
    (100_000_000, 0.0015, 0.0020),   # mega-liquid: 15 / 20 bp
    (20_000_000,  0.0035, 0.0050),   # liquid:      35 / 50 bp
    (5_000_000,   0.0100, 0.0150),   # thin:       100 /150 bp
    (1_000_000,   0.0225, 0.0300),   # very thin:  225 /300 bp
    (0,           0.0400, 0.0500),   # micro:      400 /500 bp (effectively reject)
]


@dataclass
class CostQuote:
    adv_usd: float
    price: float | None
    bucket: str
    round_trip: float          # chosen cost (mid by default)
    pessimistic: float         # upper-band cost
    reject: bool               # too illiquid / too cheap to trade
    reason: str


def adv_usd(df: pd.DataFrame, as_of=None, window: int = 20) -> float | None:
    """Median dollar volume over the `window` bars ENDING AT (and including)
    `as_of`. Point-in-time: never looks past `as_of`. Returns None if there isn't
    enough history. `df` needs Close + Volume columns indexed by date."""
    if df is None or "Volume" not in df.columns or "Close" not in df.columns:
        return None
    sub = df if as_of is None else df.loc[df.index <= pd.Timestamp(as_of)]
    sub = sub.dropna(subset=["Close", "Volume"]).tail(window)
    if len(sub) < max(5, window // 2):
        return None
    dv = (sub["Close"] * sub["Volume"]).median()
    return float(dv) if dv == dv and dv > 0 else None


def _bucket_label(a: float) -> str:
    if a >= 100_000_000:
        return "mega (ADV>$100M)"
    if a >= 20_000_000:
        return "liquid ($20-100M)"
    if a >= 5_000_000:
        return "thin ($5-20M)"
    if a >= 1_000_000:
        return "very thin ($1-5M)"
    return "micro (<$1M)"


def quote(adv: float | None, price: float | None = None) -> CostQuote:
    """Cost quote for a name given its (point-in-time) ADV and price. Unknown ADV
    is treated as the WORST bucket (conservative — we never assume liquidity we
    can't see)."""
    if adv is None:
        return CostQuote(adv_usd=float("nan"), price=price, bucket="unknown ADV",
                         round_trip=COST_LADDER[-1][1], pessimistic=COST_LADDER[-1][2],
                         reject=True, reason="ADV unknown — treated as untradeable")
    if price is not None and price < MIN_PRICE:
        rt, pe = COST_LADDER[-1][1], COST_LADDER[-1][2]
        return CostQuote(adv, price, _bucket_label(adv), rt, pe, True,
                         f"price ${price:.2f} < ${MIN_PRICE:.2f} (penny stock)")
    for min_adv, mid, pess in COST_LADDER:
        if adv >= min_adv:
            reject = adv < MICROCAP_ADV
            reason = ("ADV < $1M — reject for a retail swing book" if reject
                      else "ok")
            return CostQuote(adv, price, _bucket_label(adv), mid, pess, reject, reason)
    # unreachable (last ladder min is 0) — defensive
    return CostQuote(adv, price, _bucket_label(adv), COST_LADDER[-1][1],
                     COST_LADDER[-1][2], True, "below floor")


def net_return(gross: float, q: CostQuote, mode: str = "liquidity") -> float:
    """Apply round-trip cost to a gross return.
      mode='flat'        -> the old flat 20 bp (for apples-to-apples comparison)
      mode='liquidity'   -> ADV-bucket midpoint
      mode='pessimistic' -> ADV-bucket upper band"""
    c = {"flat": FLAT_COST, "liquidity": q.round_trip,
         "pessimistic": q.pessimistic}[mode]
    return gross - c


def cost_sensitivity(gross: float, q: CostQuote) -> dict:
    """Gross + the three net variants in one shot, for reporting."""
    return {"gross": gross,
            "net_flat20bp": net_return(gross, q, "flat"),
            "net_liquidity": net_return(gross, q, "liquidity"),
            "net_pessimistic": net_return(gross, q, "pessimistic"),
            "bucket": q.bucket, "round_trip_bps": q.round_trip * 1e4,
            "reject": q.reject}


def main() -> int:
    # tiny self-demo (no network)
    for adv, px in [(500e6, 200), (50e6, 80), (8e6, 15), (2e6, 6), (4e5, 3), (None, None)]:
        q = quote(adv, px)
        print(f"  ADV={adv}  px={px}  -> {q.bucket:18s} "
              f"rt={q.round_trip*1e4:5.0f}bp  reject={q.reject}  ({q.reason})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
