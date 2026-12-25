"""Centralised API request budgeting.

Every provider call goes through a `RequestBudget`. The budget knows the
per-minute, per-hour, and per-day ceilings, enforces a minimum interval between
calls, and records enough history that the dashboard can show where quota went.

The budgets below encode published limits where they are known and deliberately
conservative guesses where they are not. Guesses are marked, and the health
check corrects them from observed 429s rather than from documentation. Being
wrong in the tight direction costs a little latency; being wrong in the loose
direction costs the day's quota.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from collections import deque
from dataclasses import dataclass, field

from jarvis.core.clock import utc_now
from jarvis.core.enums import Provider


class QuotaExceeded(RuntimeError):
    """The request was not made because it would breach a budget."""

    def __init__(self, provider: Provider, window: str, retry_after: float):
        self.provider = provider
        self.window = window
        self.retry_after = retry_after
        super().__init__(
            f"[{provider}] {window} quota exhausted; retry in {retry_after:.1f}s"
        )


@dataclass
class BudgetSpec:
    """Ceilings for one provider."""

    provider: Provider
    per_minute: int | None = None
    per_hour: int | None = None
    per_day: int | None = None
    min_interval_seconds: float = 0.0
    # True when a limit is inferred rather than published.
    is_estimate: bool = False
    notes: str = ""


# Published limits where documented; conservative estimates otherwise.
DEFAULT_BUDGETS: dict[Provider, BudgetSpec] = {
    Provider.TIINGO: BudgetSpec(
        provider=Provider.TIINGO,
        per_hour=10_000,
        per_day=150_000,
        min_interval_seconds=0.05,
        is_estimate=True,
        notes=(
            "Power plan limits vary by plan and are not published per-endpoint. "
            "Historical data is cached aggressively so steady-state usage is low."
        ),
    ),
    Provider.FRED: BudgetSpec(
        provider=Provider.FRED,
        per_minute=120,
        min_interval_seconds=0.1,
        notes="FRED documents 120 requests/minute. Series change on release "
        "schedules, so polling faster than daily is waste.",
    ),
    Provider.FINNHUB: BudgetSpec(
        provider=Provider.FINNHUB,
        per_minute=60,
        min_interval_seconds=1.0,
        notes="Free tier is 60 calls/minute. Used for corroboration, not bulk.",
    ),
    Provider.MARKETAUX: BudgetSpec(
        provider=Provider.MARKETAUX,
        per_day=100,
        min_interval_seconds=1.0,
        is_estimate=True,
        notes=(
            "Free tier is a small daily article quota. Spend it on scheduled "
            "sweeps and finalist verification only -- never on polling."
        ),
    ),
    Provider.SEC_EDGAR: BudgetSpec(
        provider=Provider.SEC_EDGAR,
        per_minute=600,
        min_interval_seconds=0.11,
        notes=(
            "SEC fair access allows up to 10 requests/second with a declared "
            "User-Agent. The 0.11s floor keeps us under it with margin."
        ),
    ),
    Provider.GDELT: BudgetSpec(
        provider=Provider.GDELT,
        per_minute=12,
        min_interval_seconds=5.0,
        is_estimate=True,
        notes=(
            "GDELT publishes no hard limit but throttles aggressively. "
            "Event radar cadence does not need to be fast."
        ),
    ),
    Provider.EODHD: BudgetSpec(
        provider=Provider.EODHD,
        per_minute=900,
        per_day=90_000,
        min_interval_seconds=0.065,
        notes=(
            "EOD Historical plan publishes 100,000 calls/day and 1,000/minute; "
            "eod, splits, div and exchange-symbol-list each cost 1. Held 10% "
            "under both so a backfill cannot lock the key for the day."
        ),
    ),
    Provider.ROBINHOOD: BudgetSpec(
        provider=Provider.ROBINHOOD,
        per_minute=120,
        min_interval_seconds=0.2,
        is_estimate=True,
        notes=(
            "MCP gateway returns RATE_LIMIT_EXCEEDED; the actual ceiling is "
            "undocumented. Quote polling is scoped to held and finalist names."
        ),
    ),
}


@dataclass
class ProviderUsage:
    """Rolling usage counters for one provider."""

    provider: Provider
    spec: BudgetSpec
    calls: deque[dt.datetime] = field(default_factory=deque)
    last_call_at: dt.datetime | None = None
    cache_hits: int = 0
    errors: int = 0
    rate_limit_responses: int = 0
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=200))

    def _prune(self, now: dt.datetime) -> None:
        cutoff = now - dt.timedelta(days=1)
        while self.calls and self.calls[0] < cutoff:
            self.calls.popleft()

    def count_since(self, now: dt.datetime, window: dt.timedelta) -> int:
        cutoff = now - window
        return sum(1 for c in self.calls if c >= cutoff)

    @property
    def calls_today(self) -> int:
        return len(self.calls)

    @property
    def average_latency_ms(self) -> float | None:
        if not self.latencies_ms:
            return None
        return sum(self.latencies_ms) / len(self.latencies_ms)

    @property
    def cache_hit_rate(self) -> float | None:
        total = self.calls_today + self.cache_hits
        return None if total == 0 else self.cache_hits / total

    def next_allowed_at(self, now: dt.datetime) -> dt.datetime:
        """Earliest instant the next call may be made."""
        self._prune(now)
        candidates = [now]

        if self.last_call_at and self.spec.min_interval_seconds:
            candidates.append(
                self.last_call_at
                + dt.timedelta(seconds=self.spec.min_interval_seconds)
            )

        windows = [
            (self.spec.per_minute, dt.timedelta(minutes=1)),
            (self.spec.per_hour, dt.timedelta(hours=1)),
            (self.spec.per_day, dt.timedelta(days=1)),
        ]
        for limit, window in windows:
            if limit is None:
                continue
            recent = [c for c in self.calls if c >= now - window]
            if len(recent) >= limit:
                # Wait until the oldest call in the window ages out.
                candidates.append(recent[0] + window)

        return max(candidates)


class RequestBudget:
    """The single gate every outbound provider request passes through."""

    def __init__(self, budgets: dict[Provider, BudgetSpec] | None = None) -> None:
        specs = budgets if budgets is not None else DEFAULT_BUDGETS
        self._usage: dict[Provider, ProviderUsage] = {
            p: ProviderUsage(provider=p, spec=s) for p, s in specs.items()
        }
        self._locks: dict[Provider, asyncio.Lock] = {}

    def usage(self, provider: Provider) -> ProviderUsage:
        if provider not in self._usage:
            self._usage[provider] = ProviderUsage(
                provider=provider, spec=BudgetSpec(provider=provider, is_estimate=True)
            )
        return self._usage[provider]

    def _lock(self, provider: Provider) -> asyncio.Lock:
        if provider not in self._locks:
            self._locks[provider] = asyncio.Lock()
        return self._locks[provider]

    def check(self, provider: Provider, now: dt.datetime | None = None) -> float:
        """Seconds to wait before a call is permitted. Zero means go."""
        now = now or utc_now()
        allowed_at = self.usage(provider).next_allowed_at(now)
        return max(0.0, (allowed_at - now).total_seconds())

    def try_consume(self, provider: Provider, now: dt.datetime | None = None) -> None:
        """Record a call, raising if the budget forbids it."""
        now = now or utc_now()
        wait = self.check(provider, now)
        if wait > 0:
            spec = self.usage(provider).spec
            window = (
                "daily"
                if spec.per_day and self.usage(provider).calls_today >= spec.per_day
                else "short-term"
            )
            raise QuotaExceeded(provider, window, wait)
        self._record(provider, now)

    def _record(self, provider: Provider, now: dt.datetime) -> None:
        u = self.usage(provider)
        u.calls.append(now)
        u.last_call_at = now

    async def acquire(self, provider: Provider, *, timeout: float = 30.0) -> None:
        """Wait for permission to call, up to `timeout` seconds.

        Serialised per provider so concurrent callers cannot both observe a
        free slot and then both take it.
        """
        async with self._lock(provider):
            waited = 0.0
            while True:
                wait = self.check(provider)
                if wait <= 0:
                    self._record(provider, utc_now())
                    return
                if waited + wait > timeout:
                    raise QuotaExceeded(provider, "budget", wait)
                await asyncio.sleep(wait)
                waited += wait

    # -- observation -------------------------------------------------------

    def record_cache_hit(self, provider: Provider) -> None:
        self.usage(provider).cache_hits += 1

    def record_latency(self, provider: Provider, ms: float) -> None:
        self.usage(provider).latencies_ms.append(ms)

    def record_error(self, provider: Provider) -> None:
        self.usage(provider).errors += 1

    def record_rate_limited(self, provider: Provider) -> None:
        """A 429 is ground truth that our estimate was too loose."""
        u = self.usage(provider)
        u.rate_limit_responses += 1
        u.errors += 1

    def snapshot(self) -> dict[Provider, dict[str, object]]:
        now = utc_now()
        out: dict[Provider, dict[str, object]] = {}
        for provider, u in self._usage.items():
            u._prune(now)
            out[provider] = {
                "calls_last_minute": u.count_since(now, dt.timedelta(minutes=1)),
                "calls_last_hour": u.count_since(now, dt.timedelta(hours=1)),
                "calls_today": u.calls_today,
                "daily_quota": u.spec.per_day,
                "cache_hits": u.cache_hits,
                "cache_hit_rate": u.cache_hit_rate,
                "errors": u.errors,
                "rate_limit_responses": u.rate_limit_responses,
                "avg_latency_ms": u.average_latency_ms,
                "next_allowed_in_s": self.check(provider, now),
                "limits_are_estimates": u.spec.is_estimate,
            }
        return out
