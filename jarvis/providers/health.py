"""Provider health reporting.

Health is not a boolean. A provider can be authenticated and responding while
serving data six hours old, or working but three requests from exhausting a
daily quota. Both of those change what JARVIS is allowed to do, so both are
first-class fields here.

Nothing in this module ever contains a credential value.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from jarvis.core.clock import utc_now
from jarvis.core.enums import Provider, StrEnum


class HealthStatus(StrEnum):
    CONNECTED = "CONNECTED"
    AUTH_REQUIRED = "AUTH_REQUIRED"
    MISSING = "MISSING"           # no credential configured
    DEGRADED = "DEGRADED"         # responding, but stale or rate-limited
    FAILED = "FAILED"
    NOT_CHECKED = "NOT_CHECKED"

    @property
    def is_usable(self) -> bool:
        return self in {HealthStatus.CONNECTED, HealthStatus.DEGRADED}


class ProviderHealth(BaseModel):
    """One provider's operational status."""

    model_config = ConfigDict(frozen=True)

    provider: Provider
    status: HealthStatus = HealthStatus.NOT_CHECKED
    role: str = ""
    detail: str = ""
    checked_at: dt.datetime = Field(default_factory=utc_now)

    last_success_at: dt.datetime | None = None
    latency_ms: float | None = None
    error_count: int = 0
    consecutive_errors: int = 0

    rate_limited: bool = False
    calls_today: int = 0
    daily_quota: int | None = None
    quota_remaining: int | None = None
    reset_at: dt.datetime | None = None

    data_freshness_seconds: float | None = None
    cache_hit_rate: Decimal | None = None

    # Capabilities confirmed by an actual successful call, not by documentation.
    verified_capabilities: tuple[str, ...] = ()

    @property
    def quota_pct_used(self) -> float | None:
        if self.daily_quota in (None, 0):
            return None
        return self.calls_today / self.daily_quota

    @property
    def is_quota_critical(self) -> bool:
        pct = self.quota_pct_used
        return pct is not None and pct >= 0.9

    def line(self) -> str:
        """One fixed-width row for the startup banner and the dashboard."""
        name = str(self.provider).replace("_", " ").upper()
        bits = []
        if self.latency_ms is not None:
            bits.append(f"{self.latency_ms:.0f}ms")
        if self.daily_quota:
            bits.append(f"{self.calls_today}/{self.daily_quota}")
        if self.rate_limited:
            bits.append("RATE-LIMITED")
        if self.consecutive_errors:
            bits.append(f"{self.consecutive_errors} consec err")
        suffix = f"  [{', '.join(bits)}]" if bits else ""
        detail = f"  {self.detail}" if self.detail else ""
        return f"{name:<14}{self.status:<16}{suffix}{detail}"


class HealthReport(BaseModel):
    """The whole provider fleet at a point in time."""

    model_config = ConfigDict(frozen=True)

    providers: tuple[ProviderHealth, ...] = ()
    generated_at: dt.datetime = Field(default_factory=utc_now)

    def get(self, provider: Provider) -> ProviderHealth | None:
        for p in self.providers:
            if p.provider is provider:
                return p
        return None

    @property
    def all_usable(self) -> bool:
        return all(p.status.is_usable for p in self.providers)

    @property
    def failures(self) -> tuple[ProviderHealth, ...]:
        return tuple(p for p in self.providers if not p.status.is_usable)

    def broker_usable(self) -> bool:
        """Trading requires the broker specifically, whatever else is down."""
        broker = self.get(Provider.ROBINHOOD)
        return broker is not None and broker.status.is_usable

    def render(self) -> str:
        header = (
            f"JARVIS provider health  {self.generated_at.isoformat(timespec='seconds')}"
        )
        lines = [header, "-" * len(header)]
        lines.extend(p.line() for p in self.providers)
        failures = self.failures
        if failures:
            lines.append("")
            lines.append(
                f"{len(failures)} provider(s) unusable: "
                + ", ".join(str(f.provider) for f in failures)
            )
        return "\n".join(lines)
