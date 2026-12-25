"""Provider registry and the startup health sweep.

Health checks run concurrently and share one `RequestBudget`, so the sweep
itself respects the same rate limits as normal operation. Every check is
individually failure-isolated: one provider being down produces one FAILED row,
never a crashed startup.
"""

from __future__ import annotations

import asyncio

from jarvis.config import Settings, get_settings
from jarvis.core.enums import Provider
from jarvis.providers.clients import (
    FinnhubClient,
    FredClient,
    GdeltClient,
    HttpProvider,
    MarketauxClient,
    SecEdgarClient,
    TiingoClient,
)
from jarvis.providers.health import HealthReport, HealthStatus, ProviderHealth
from jarvis.providers.market.eodhd import EodhdClient
from jarvis.providers.quota import RequestBudget


def build_clients(
    settings: Settings | None = None, budget: RequestBudget | None = None
) -> list[HttpProvider]:
    """Instantiate every HTTP data provider. The broker is handled separately."""
    settings = settings or get_settings()
    budget = budget or RequestBudget()
    return [
        TiingoClient(settings, budget),
        FredClient(settings, budget),
        FinnhubClient(settings, budget),
        MarketauxClient(settings, budget),
        SecEdgarClient(settings, budget),
        GdeltClient(settings, budget),
        EodhdClient(settings, budget),
    ]


def robinhood_health(settings: Settings | None = None) -> ProviderHealth:
    """Report the broker's status.

    Robinhood is reached through the Claude MCP gateway rather than an HTTP
    client JARVIS owns, so the Python process cannot probe it directly. This
    reports what the process *can* verify -- whether an account has been
    nominated -- and says plainly that live connectivity is confirmed through
    the MCP session, rather than inventing a status it has not checked.
    """
    settings = settings or get_settings()
    if not settings.robinhood_account_number:
        return ProviderHealth(
            provider=Provider.ROBINHOOD,
            status=HealthStatus.MISSING,
            role="Broker + live account state",
            detail="ROBINHOOD_ACCOUNT_NUMBER not set; agentic account not nominated",
        )
    return ProviderHealth(
        provider=Provider.ROBINHOOD,
        status=HealthStatus.NOT_CHECKED,
        role="Broker + live account state",
        detail=(
            f"account ****{settings.robinhood_account_number[-4:]} nominated; "
            "connectivity verified through the MCP session, not from this process"
        ),
    )


async def run_health_checks(
    settings: Settings | None = None, budget: RequestBudget | None = None
) -> HealthReport:
    """Probe every provider concurrently and assemble a report."""
    settings = settings or get_settings()
    clients = build_clients(settings, budget)
    try:
        results = await asyncio.gather(
            *(c.health_check() for c in clients), return_exceptions=True
        )
        healths: list[ProviderHealth] = [robinhood_health(settings)]
        for client, result in zip(clients, results, strict=True):
            if isinstance(result, ProviderHealth):
                healths.append(result)
            else:  # pragma: no cover - health_check should not raise
                healths.append(
                    ProviderHealth(
                        provider=client.provider,
                        status=HealthStatus.FAILED,
                        role=client.role,
                        detail=f"health check raised {type(result).__name__}",
                    )
                )
        return HealthReport(providers=tuple(healths))
    finally:
        await asyncio.gather(*(c.aclose() for c in clients), return_exceptions=True)
