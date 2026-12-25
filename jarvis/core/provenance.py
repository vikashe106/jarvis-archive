"""Provenance and freshness.

Every piece of data that can influence a trading decision carries a
`Provenance` record saying where it came from, when it was true, when it was
published, when we fetched it, and what is wrong with it.

Two rules make this worth the ceremony:

1. A stale value must never silently pass as current. Decision-critical data
   that exceeds its freshness budget raises `StaleDataError` at the point of
   use, not a warning in a log nobody reads.

2. Backtests must not see data before its publication timestamp. Keeping
   `event_time` (when the fact became true) separate from `publication_time`
   (when it became knowable) is what makes point-in-time correctness checkable.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from jarvis.core.clock import current_session, ensure_aware, utc_now
from jarvis.core.enums import DataType, MarketSession, Provider, QualityFlag


class StaleDataError(RuntimeError):
    """Raised when decision-critical data exceeds its freshness budget.

    This is a fail-safe, not a failure: refusing to trade on stale data is the
    correct outcome, and callers should let it propagate to a circuit breaker
    rather than catching and continuing.
    """

    def __init__(self, provenance: Provenance, age: dt.timedelta, budget: dt.timedelta):
        self.provenance = provenance
        self.age = age
        self.budget = budget
        super().__init__(
            f"stale {provenance.data_type} for "
            f"{provenance.symbol or provenance.provider}: age "
            f"{age.total_seconds():.1f}s exceeds budget "
            f"{budget.total_seconds():.1f}s "
            f"(provider={provenance.provider}, "
            f"event_time={provenance.event_time.isoformat()})"
        )


class FreshnessPolicy(BaseModel):
    """How old a given kind of data may be before it stops counting as current.

    `decision_critical` marks data that must never be used past its budget for
    an order decision. Non-critical data degrades to a quality flag instead.
    """

    model_config = ConfigDict(frozen=True)

    data_type: DataType
    max_age: dt.timedelta
    decision_critical: bool = True
    description: str = ""


# Default budgets. Deliberately conservative: these gate real orders.
#
# Quotes and books are seconds-fresh because they set the execution price.
# Portfolio state is minutes-fresh because a wrong position count produces a
# wrong order. Fundamentals and macro are release-cadence data, so their budget
# expresses "we have not lost the feed", not "the number just changed".
DEFAULT_FRESHNESS_POLICIES: dict[DataType, FreshnessPolicy] = {
    DataType.QUOTE: FreshnessPolicy(
        data_type=DataType.QUOTE,
        max_age=dt.timedelta(seconds=15),
        description="Execution-price relevant. Must be seconds fresh.",
    ),
    DataType.PRICE_BOOK: FreshnessPolicy(
        data_type=DataType.PRICE_BOOK,
        max_age=dt.timedelta(seconds=15),
        description="Depth/spread check immediately pre-trade.",
    ),
    DataType.BAR_INTRADAY: FreshnessPolicy(
        data_type=DataType.BAR_INTRADAY,
        max_age=dt.timedelta(minutes=10),
        description="Intraday feature computation.",
    ),
    DataType.BAR_DAILY: FreshnessPolicy(
        data_type=DataType.BAR_DAILY,
        max_age=dt.timedelta(days=5),
        decision_critical=False,
        description="Daily history; weekend and holiday tolerant.",
    ),
    DataType.PORTFOLIO: FreshnessPolicy(
        data_type=DataType.PORTFOLIO,
        max_age=dt.timedelta(minutes=2),
        description="Buying power and equity. Wrong value sizes a wrong order.",
    ),
    DataType.POSITION: FreshnessPolicy(
        data_type=DataType.POSITION,
        max_age=dt.timedelta(minutes=2),
        description="Position quantities used for exit and duplicate checks.",
    ),
    DataType.ORDER: FreshnessPolicy(
        data_type=DataType.ORDER,
        max_age=dt.timedelta(minutes=1),
        description="Open-order state for duplicate and reconciliation checks.",
    ),
    DataType.TRADABILITY: FreshnessPolicy(
        data_type=DataType.TRADABILITY,
        max_age=dt.timedelta(hours=12),
        description="Per-session eligibility and fractional support.",
    ),
    DataType.NEWS: FreshnessPolicy(
        data_type=DataType.NEWS,
        max_age=dt.timedelta(minutes=30),
        decision_critical=False,
        description="Actionability window for news as new information.",
    ),
    DataType.FILING: FreshnessPolicy(
        data_type=DataType.FILING,
        max_age=dt.timedelta(hours=6),
        decision_critical=False,
        description="SEC filing ingestion latency.",
    ),
    DataType.FUNDAMENTAL: FreshnessPolicy(
        data_type=DataType.FUNDAMENTAL,
        max_age=dt.timedelta(days=120),
        decision_critical=False,
        description="Latest reported period; quarterly cadence.",
    ),
    DataType.EARNINGS: FreshnessPolicy(
        data_type=DataType.EARNINGS,
        max_age=dt.timedelta(days=120),
        decision_critical=False,
        description="Latest earnings result or scheduled date.",
    ),
    DataType.ESTIMATE: FreshnessPolicy(
        data_type=DataType.ESTIMATE,
        max_age=dt.timedelta(days=30),
        decision_critical=False,
        description="Analyst consensus snapshot. Context, never truth.",
    ),
    DataType.MACRO: FreshnessPolicy(
        data_type=DataType.MACRO,
        max_age=dt.timedelta(days=45),
        decision_critical=False,
        description="FRED series; monthly release cadence tolerant.",
    ),
    DataType.GEOPOLITICAL: FreshnessPolicy(
        data_type=DataType.GEOPOLITICAL,
        max_age=dt.timedelta(hours=6),
        decision_critical=False,
        description="GDELT event radar.",
    ),
    DataType.ALTERNATIVE: FreshnessPolicy(
        data_type=DataType.ALTERNATIVE,
        max_age=dt.timedelta(days=90),
        decision_critical=False,
        description="Delayed institutional filings. Never live activity.",
    ),
}


class Provenance(BaseModel):
    """Where a datum came from and how much it can be trusted."""

    model_config = ConfigDict(frozen=True)

    provider: Provider
    data_type: DataType
    symbol: str | None = None

    # When the fact became true (the bar close, the trade print, the quote tick).
    event_time: dt.datetime
    # When it became publicly knowable. Differs from event_time for news,
    # filings, and revised macro series. Point-in-time correctness uses this.
    publication_time: dt.datetime | None = None
    # When JARVIS actually fetched it.
    retrieval_time: dt.datetime = Field(default_factory=utc_now)

    market_session: MarketSession | None = None
    is_delayed: bool = False
    cache_hit: bool = False
    provider_request_id: str | None = None

    quality_flags: tuple[QualityFlag, ...] = ()
    missing_fields: tuple[str, ...] = ()

    @field_validator("event_time", "publication_time", "retrieval_time")
    @classmethod
    def _aware(cls, v: dt.datetime | None) -> dt.datetime | None:
        return None if v is None else ensure_aware(v)

    @field_validator("symbol")
    @classmethod
    def _upper(cls, v: str | None) -> str | None:
        return None if v is None else v.strip().upper()

    def model_post_init(self, __context: Any) -> None:
        if self.market_session is None:
            object.__setattr__(
                self, "market_session", current_session(self.event_time)
            )

    # -- freshness ---------------------------------------------------------

    @property
    def effective_time(self) -> dt.datetime:
        """The timestamp freshness is measured from.

        `event_time` is the honest answer: a quote fetched a second ago whose
        last tick was ten minutes old is ten minutes stale, not one second.
        """
        return self.event_time

    def age(self, now: dt.datetime | None = None) -> dt.timedelta:
        reference = ensure_aware(now) if now is not None else utc_now()
        return reference - self.effective_time

    def policy(
        self, policies: dict[DataType, FreshnessPolicy] | None = None
    ) -> FreshnessPolicy | None:
        table = policies if policies is not None else DEFAULT_FRESHNESS_POLICIES
        return table.get(self.data_type)

    def is_fresh(
        self,
        now: dt.datetime | None = None,
        policies: dict[DataType, FreshnessPolicy] | None = None,
    ) -> bool:
        policy = self.policy(policies)
        if policy is None:
            return True
        return self.age(now) <= policy.max_age

    def require_fresh(
        self,
        now: dt.datetime | None = None,
        policies: dict[DataType, FreshnessPolicy] | None = None,
    ) -> None:
        """Raise `StaleDataError` when decision-critical data is too old."""
        policy = self.policy(policies)
        if policy is None:
            return
        age = self.age(now)
        if age > policy.max_age and policy.decision_critical:
            raise StaleDataError(self, age, policy.max_age)

    # -- quality -----------------------------------------------------------

    @property
    def has_defects(self) -> bool:
        return any(f is not QualityFlag.OK for f in self.quality_flags)

    def with_flag(self, *flags: QualityFlag) -> Provenance:
        merged = tuple(dict.fromkeys((*self.quality_flags, *flags)))
        return self.model_copy(update={"quality_flags": merged})

    def redacted(self) -> dict[str, Any]:
        """Log-safe representation. Never contains credentials."""
        return {
            "provider": str(self.provider),
            "data_type": str(self.data_type),
            "symbol": self.symbol,
            "event_time": self.event_time.isoformat(),
            "age_s": round(self.age().total_seconds(), 3),
            "session": str(self.market_session),
            "cache_hit": self.cache_hit,
            "flags": [str(f) for f in self.quality_flags],
        }


class Provenanced(BaseModel):
    """Base class for any domain object that carries provenance."""

    model_config = ConfigDict(frozen=True)

    provenance: Provenance

    def require_fresh(self, now: dt.datetime | None = None) -> None:
        self.provenance.require_fresh(now)

    def is_fresh(self, now: dt.datetime | None = None) -> bool:
        return self.provenance.is_fresh(now)
