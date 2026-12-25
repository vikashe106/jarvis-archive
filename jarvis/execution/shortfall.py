"""Implementation shortfall: what execution actually costs us.

Section 37. Every rejection in the research ledger so far has leaned on an
assumed cost of 5 basis points one way. That number was a guess. It decided
whether the price-action patterns were merely useless or actively negative, and
it is the single most load-bearing unverified assumption in the project.

This measures it instead, from our own fills.

The decomposition follows Perold: the total cost of a trade is the gap between
the price that made us want it and the price we got, and it splits into pieces
with different causes and different fixes.

    decision -> arrival    delay cost      how long the signal sat unacted
    arrival  -> fill       execution cost  spread paid plus market impact
    fill     -> post       reversion       whether we moved the price ourselves

Reversion is the interesting one. If price snaps back after our fill, we paid
temporary impact -- our own order pushed the market and it recovered. If it
keeps going, we were early rather than expensive, and the cost was information
rather than friction. Those two look identical in a single slippage number and
call for opposite responses: trade smaller, or trade sooner.

**A small sample is treated as a small sample.** With a few dozen fills, an
estimate is a prior barely updated by data. `estimate()` returns a conservative
blend and reports how much of it is evidence, because a confident number from
37 observations would be worse than the guess it replaced.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from statistics import median

__all__ = [
    "ASSUMED_PRIOR_BPS",
    "CostEstimate",
    "ShortfallModel",
    "ShortfallObservation",
]

# The prior this project has been assuming. Kept as the fallback so a thin
# sample degrades to the old behaviour rather than to a confident wrong number.
ASSUMED_PRIOR_BPS = 5.0

# Below this many observations, the estimate is mostly prior. Chosen so a
# handful of unusual fills cannot move the number much.
MIN_OBSERVATIONS_FOR_CONFIDENCE = 30


@dataclass(frozen=True)
class ShortfallObservation:
    """One executed order, with the prices that bracket it.

    `decision_price` and `post_trade_price` are optional because they are not
    always recoverable. Their absence limits which components can be computed
    and is reported rather than filled with the arrival price, which would
    silently show zero delay cost.
    """

    symbol: str
    side: str                      # "buy" or "sell"
    quantity: float
    arrival_price: float           # prevailing price when the order was sent
    fill_price: float              # quantity-weighted average execution
    order_type: str = "market"
    decision_price: float | None = None
    post_trade_price: float | None = None
    placed_at: dt.datetime | None = None
    first_fill_at: dt.datetime | None = None
    fees: float = 0.0
    notional: float = 0.0

    @property
    def sign(self) -> int:
        """+1 when paying up hurts, -1 when receiving less hurts."""
        return 1 if self.side.lower() == "buy" else -1

    @property
    def execution_bps(self) -> float | None:
        """Arrival to fill, in basis points, signed so positive is a cost."""
        if self.arrival_price <= 0:
            return None
        return (
            self.sign
            * (self.fill_price - self.arrival_price)
            / self.arrival_price
            * 10_000
        )

    @property
    def delay_bps(self) -> float | None:
        """Decision to arrival. The cost of not acting immediately."""
        if self.decision_price is None or self.decision_price <= 0:
            return None
        return (
            self.sign
            * (self.arrival_price - self.decision_price)
            / self.decision_price
            * 10_000
        )

    @property
    def reversion_bps(self) -> float | None:
        """Fill to post-trade. Positive means the price came back to us.

        A large positive reversion says our own order moved the market and it
        recovered: temporary impact, fixed by trading smaller. A negative one
        says the move continued, so we were early rather than expensive, and
        the answer is to trade sooner rather than in smaller pieces.
        """
        if self.post_trade_price is None or self.fill_price <= 0:
            return None
        return (
            self.sign
            * (self.fill_price - self.post_trade_price)
            / self.fill_price
            * 10_000
        )

    @property
    def latency_ms(self) -> float | None:
        if self.placed_at is None or self.first_fill_at is None:
            return None
        return (self.first_fill_at - self.placed_at).total_seconds() * 1000.0

    @property
    def fee_bps(self) -> float:
        return (self.fees / self.notional * 10_000) if self.notional > 0 else 0.0

    @property
    def total_bps(self) -> float:
        """Everything measurable, summed. Not the same as execution cost."""
        total = self.execution_bps or 0.0
        total += self.delay_bps or 0.0
        return total + self.fee_bps


@dataclass
class CostEstimate:
    """A cost forecast, with how much of it is evidence rather than prior."""

    one_way_bps: float
    observations: int
    evidence_weight: float          # 0 = all prior, 1 = all data
    measured_median_bps: float | None = None
    measured_mean_bps: float | None = None
    measured_p90_bps: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def round_trip_bps(self) -> float:
        return 2.0 * self.one_way_bps

    @property
    def is_evidence_based(self) -> bool:
        return self.evidence_weight >= 0.5

    def render(self) -> str:
        source = (
            "measured"
            if self.is_evidence_based
            else f"{1 - self.evidence_weight:.0%} prior"
        )
        lines = [
            f"  one-way        {self.one_way_bps:.2f} bps  ({source})",
            f"  round trip     {self.round_trip_bps:.2f} bps",
            f"  observations   {self.observations}",
        ]
        if self.measured_median_bps is not None:
            lines.append(f"  measured median {self.measured_median_bps:+.2f} bps")
        if self.measured_mean_bps is not None:
            lines.append(
                f"  measured mean   {self.measured_mean_bps:+.2f} bps  "
                "<- what a strategy actually pays over many trades"
            )
        if self.measured_p90_bps is not None:
            lines.append(f"  measured p90    {self.measured_p90_bps:+.2f} bps")
        lines.extend(f"  note  {n}" for n in self.notes)
        return "\n".join(lines)


class ShortfallModel:
    """Accumulates fills and estimates what the next order will cost.

    Estimates are per order type, because a market order and a marketable limit
    are different products: one crosses the spread unconditionally and the other
    can miss. Pooling them would understate the cost of the first and hide the
    fill risk of the second.
    """

    # Beyond this, the arrival price is no longer a benchmark for the fill and
    # what gets measured is the market's drift. Five minutes is generous for an
    # order that was meant to execute immediately -- observed latencies here are
    # under 300ms -- and short enough to exclude anything that rested.
    DEFAULT_MAX_LATENCY_SECONDS = 300.0

    def __init__(
        self,
        prior_bps: float = ASSUMED_PRIOR_BPS,
        *,
        max_latency_seconds: float = DEFAULT_MAX_LATENCY_SECONDS,
    ) -> None:
        self.prior_bps = prior_bps
        self.max_latency_seconds = max_latency_seconds
        self.observations: list[ShortfallObservation] = []

    def add(self, observation: ShortfallObservation) -> None:
        self.observations.append(observation)

    def extend(self, observations: list[ShortfallObservation]) -> None:
        self.observations.extend(observations)

    def _measured(self, order_type: str | None) -> list[float]:
        return [
            o.execution_bps
            for o in self.observations
            if o.execution_bps is not None
            and self.arrival_is_a_benchmark(o, self.max_latency_seconds)
            and (order_type is None or o.order_type == order_type)
        ]

    @staticmethod
    def arrival_is_a_benchmark(
        observation: ShortfallObservation, max_latency_seconds: float
    ) -> bool:
        """Whether the arrival price still means anything for this fill.

        Implementation shortfall compares the fill against the price prevailing
        when the order was *sent*. That comparison is only about execution while
        the two are close together in time. An order that rests for days and
        then fills is measuring the market's drift over those days, and the
        answer to a large number is "the market moved", not "we traded badly".

        This is not hypothetical. One DASH sell in this account rested for
        254,305,106 milliseconds -- 2.9 days -- and recorded 515.9bps of
        "shortfall". Including it moved the mean market-order cost from 9.97bps
        to 27.41bps: a single observation shifting the estimate by 17.4bps, on
        which the whole research programme's cost hurdle depends.

        Excluded observations are counted and reported rather than dropped
        quietly, because a fill that rested for days is real information about
        the account -- it just belongs to a different question than this one.
        """
        latency = observation.latency_ms
        if latency is None:
            # No timestamps to judge by. Kept: the common case is a fill whose
            # timing was not recorded, not a multi-day rest, and discarding
            # everything unlabelled would bias the estimate toward orders that
            # happened to carry metadata.
            return True
        return 0 <= latency <= max_latency_seconds * 1000.0

    def stale_arrival_count(self, order_type: str | None = None) -> int:
        """How many fills were excluded because their arrival price was stale."""
        return sum(
            1
            for o in self.observations
            if o.execution_bps is not None
            and not self.arrival_is_a_benchmark(o, self.max_latency_seconds)
            and (order_type is None or o.order_type == order_type)
        )

    def estimate(
        self, order_type: str | None = None, *, conservative: bool = True
    ) -> CostEstimate:
        """Expected one-way cost for a prospective order.

        `conservative=True` uses the MEAN of the measurement; False uses the
        median. The mean is the right statistic and the default for a reason
        that is easy to miss: cost aggregates linearly over trades, so a
        strategy trading a hundred times pays a hundred times the mean, not a
        hundred times the median. The median discards precisely the tail that
        does the damage.

        Our own market orders make the gap concrete -- median 0.9bps against a
        90th percentile of 50bps. Both are real. Sizing a strategy off the
        median would understate its lifetime cost several-fold.

        It does NOT floor the result at the prior. Flooring would make measuring
        pointless, since a genuinely cheap and consistent profile could never be
        believed.
        """
        measured = self._measured(order_type)
        n = len(measured)
        estimate = CostEstimate(
            one_way_bps=self.prior_bps,
            observations=n,
            evidence_weight=0.0,
        )

        if n == 0:
            estimate.notes.append(
                f"no fills recorded for {order_type or 'any order type'}; "
                f"using the {self.prior_bps:.1f}bps prior unchanged"
            )
            return estimate

        ordered = sorted(measured)
        estimate.measured_median_bps = float(median(measured))
        estimate.measured_p90_bps = float(ordered[min(int(0.9 * n), n - 1)])
        estimate.measured_mean_bps = float(sum(measured) / n)

        # Evidence weight rises with the square root of the sample, so 4 fills
        # is not twice as informative as 1.
        weight = min(1.0, math.sqrt(n / MIN_OBSERVATIONS_FOR_CONFIDENCE))
        estimate.evidence_weight = weight

        centre = (
            estimate.measured_mean_bps if conservative
            else estimate.measured_median_bps
        )
        blended = weight * centre + (1 - weight) * self.prior_bps
        estimate.one_way_bps = float(max(blended, 0.0))

        if n < MIN_OBSERVATIONS_FOR_CONFIDENCE:
            estimate.notes.append(
                f"{n} fills is below the {MIN_OBSERVATIONS_FOR_CONFIDENCE} "
                "needed for a data-driven estimate; this remains mostly prior "
                "and will tighten as fills accumulate"
            )
        if estimate.measured_median_bps < 0:
            estimate.notes.append(
                "measured median is NEGATIVE, meaning fills came in better than "
                "arrival. Real for small marketable orders inside the spread, "
                "but it is not banked: the floor stays at the prior"
            )
        return estimate

    def diagnostics(self) -> str:
        """What the fills say beyond the headline number."""
        if not self.observations:
            return "no fills recorded"

        lines = ["IMPLEMENTATION SHORTFALL", "=" * 72]
        by_type: dict[str, list[float]] = {}
        for observation in self.observations:
            value = observation.execution_bps
            if value is not None:
                by_type.setdefault(observation.order_type, []).append(value)

        lines.append(f"  {'order type':<16}{'n':>5}{'median':>10}{'p90':>10}{'worst':>10}")
        for order_type, values in sorted(by_type.items()):
            ordered = sorted(values)
            lines.append(
                f"  {order_type:<16}{len(values):>5}"
                f"{median(values):>9.2f}{ordered[min(int(0.9*len(ordered)), len(ordered)-1)]:>10.2f}"
                f"{ordered[-1]:>10.2f}"
            )

        latencies = [
            o.latency_ms for o in self.observations if o.latency_ms is not None
        ]
        if latencies:
            lines.append(
                f"\n  latency (ms)   median {median(latencies):.0f}, "
                f"max {max(latencies):.0f}"
            )

        reversions = [
            o.reversion_bps for o in self.observations if o.reversion_bps is not None
        ]
        if reversions:
            typical = median(reversions)
            lines.append(f"  reversion      median {typical:+.2f} bps")
            if typical > 2.0:
                lines.append(
                    "    price came back after our fills: temporary impact, so "
                    "the fix is smaller orders"
                )
            elif typical < -2.0:
                lines.append(
                    "    price kept moving after our fills: we were early, not "
                    "expensive, so the fix is acting sooner"
                )

        fees = [o.fee_bps for o in self.observations if o.notional > 0]
        if fees:
            lines.append(f"  fees           median {median(fees):.3f} bps")

        return "\n".join(lines)
