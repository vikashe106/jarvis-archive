"""Put a filed share count on the same split basis as the price it multiplies.

Every market cap here is `price * shares`, and the two numbers come from
different places with different split conventions:

* The **share count** is a filing fact. It is in the share units of its own
  reference date and never changes afterwards.
* The **price** comes from the bar store, which back-adjusts: a close on day t
  is divided by every split factor after t up to the last stored bar. A raw
  close at the as-of date is the special case where the basis IS the as-of date.

Multiplying them without reconciling the units is wrong in two ways, both found
in this repository:

1. **A split between the filing and the as-of date.** ORLY split 15:1 on
   2025-06-10; its latest cover-page count on 2025-06-30 was the pre-split
   ~57M, filed 2025-05-09. Against a post-split price, its market cap was 15x
   too small and its earnings yield 15x too large, which ranked it first in the
   2025-06-30 point-in-time replay.
2. **A split after the as-of date, in a back-adjusted price.** A research panel
   that multiplies the split-adjusted close of 2020 by the share count filed in
   2020 has divided out every later split from the price and multiplied it into
   nothing. Names that went on to split -- which they mostly do after large
   gains -- get a too-small market cap and a too-large value yield in the past.
   That is look-ahead, not noise.

The correction is one product. With `r` the share count's reference date, `t`
the as-of date and `B` the price's basis date (the last bar of a back-adjusted
series, or `t` itself for a raw close)::

    shares_on_basis = count * prod(share splits in (r, t]) * prod(all factors in (t, B])

The first product is what really happened to the share count. The second is
whatever the price series divided out, so it is applied in full, spin-off
adjustments included, because the price applied them in full.

**Which factors are share splits.** The bar store records spin-offs as split
factors too (FTV 1.327 on 2025-06-30, WDC 1.323, GE 1.281). The share count
does not move in a spin-off. Measured on 2026-12-13 against SEC cover-page
counts on both sides of 582 events since 2010:

    factor size   ratio form        count moved by the factor   count unchanged
    1.1x - 1.5x   p/q, q <= 10      74% (19)                    37%
    1.1x - 1.5x   anything else     18% (38)                    92%
    >= 1.5x       p/q, q <= 10      66% (458)                    6%
    >= 1.5x       anything else     17% (12)                    67%

Most clean-ratio events where neither column fits are microcaps that issued
heavily around a reverse split, or ETFs whose cover page counts the whole trust.
Neither is a misclassified spin-off. So a factor is a share split when it, or
its reciprocal, is a ratio of small integers to within 1e-4 (real factors are
exact; 1.301 or 2.499 are not). Anything else is treated as a distribution that
moved the price and left the count alone.

**The share count's reference date.**

* `dei:` cover-page counts are the actual count on the cover date, so their
  reference date is `period_end`.
* `us-gaap:` counts (balance-sheet shares outstanding, weighted-average basic
  and diluted) are restated retroactively for a split that happens before the
  statements are issued (ASC 260-10-55-12, SAB Topic 4C). Their reference date
  is `filed`.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

__all__ = [
    "SplitEvent",
    "SPLIT_RATIO_TOLERANCE",
    "MAX_SPLIT_DENOMINATOR",
    "BasisAdjustment",
    "is_share_split",
    "reference_date",
    "shares_on_basis",
    "split_events_from_frame",
    "events_for",
    "as_events",
]

#: Relative tolerance for "this factor is a ratio of small integers".
SPLIT_RATIO_TOLERANCE = 1e-4
#: Largest denominator tried. 3:2, 5:4, 8:7 and 10:11 pass; 1.327 never does.
MAX_SPLIT_DENOMINATOR = 10


@dataclass(frozen=True)
class SplitEvent:
    """One corporate-action factor on its ex-date, as the bar store holds it."""

    date: dt.date
    factor: float


@dataclass(frozen=True)
class BasisAdjustment:
    """The adjusted count and how it was reached, for a source line."""

    value: float
    multiplier: float
    applied: tuple[SplitEvent, ...]
    note: str


def is_share_split(factor: float) -> bool:
    """True when the factor is an exact small-integer ratio, so shares changed."""
    if not factor or not math.isfinite(factor) or factor <= 0 or factor == 1.0:
        return False
    for g in (factor, 1.0 / factor):
        for q in range(1, MAX_SPLIT_DENOMINATOR + 1):
            x = g * q
            n = round(x)
            if n >= 1 and abs(x - n) / x < SPLIT_RATIO_TOLERANCE:
                return True
    return False


def reference_date(concept: str, period_end: dt.date, filed: dt.date) -> dt.date:
    """The date whose share units a filed count is expressed in."""
    return period_end if concept.startswith("dei:") else filed


def split_events_from_frame(frame) -> tuple[SplitEvent, ...]:
    """Every non-unit `split_factor` in a raw bar-store frame."""
    if frame is None or len(frame) == 0 or "split_factor" not in frame:
        return ()
    rows = frame.loc[frame["split_factor"].notna() & (frame["split_factor"] != 1.0),
                     ["date", "split_factor"]]
    import pandas as pd

    out = [SplitEvent(pd.Timestamp(date).date(), float(factor))
           for date, factor in rows.itertuples(index=False)]
    return tuple(sorted(out, key=lambda e: e.date))


def shares_on_basis(
    count: float,
    *,
    concept: str,
    period_end: dt.date,
    filed: dt.date,
    as_of: dt.date,
    events: Iterable[SplitEvent],
    basis: dt.date | None = None,
) -> BasisAdjustment:
    """`count` expressed in the share units of a price whose basis date is `basis`.

    `basis` defaults to `as_of`, which is right for a raw close on the as-of
    date. Pass the last bar's date for a back-adjusted series.
    """
    basis = basis or as_of
    if basis < as_of:
        raise ValueError(f"price basis {basis} is before the as-of date {as_of}")
    ref = reference_date(concept, period_end, filed)
    applied: list[SplitEvent] = []
    multiplier = 1.0
    for event in sorted(events, key=lambda e: e.date):
        if event.date <= ref or event.date > basis:
            continue
        if event.date <= as_of:
            if not is_share_split(event.factor):
                continue  # a spin-off moved the price, not the count, and it is in the past
        # After as_of, the price divided by every factor, so the count is multiplied by every one.
        multiplier *= event.factor
        applied.append(event)
    if not applied:
        return BasisAdjustment(count, 1.0, (), "")
    parts = ", ".join(f"{e.factor:g} on {e.date}" for e in applied)
    note = (f"share count from {ref} put on the {basis} price basis: x{multiplier:g} "
            f"({parts})")
    return BasisAdjustment(count * multiplier, multiplier, tuple(applied), note)


def events_for(bars, symbol: str) -> tuple[SplitEvent, ...]:
    """Split events for a symbol from a `BarRepository`, or () when it has none."""
    try:
        frame = bars.read(symbol, adjustment="none")
    except (OSError, ValueError, KeyError):
        return ()
    return split_events_from_frame(frame)


def as_events(pairs: Sequence[tuple[dt.date, float]]) -> tuple[SplitEvent, ...]:
    return tuple(SplitEvent(d, float(f)) for d, f in pairs)
