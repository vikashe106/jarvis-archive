"""Concrete HTTP clients for the six non-broker data providers.

Each client implements `health_check()` as one cheap, real request. That is the
only honest way to answer "is this working?" -- documentation says what a plan
should include, and entitlements routinely differ from documentation. What the
health check verifies goes into `verified_capabilities`, and nothing else is
claimed.

Endpoint and auth details verified against current provider documentation
(September 2026):

  Tiingo     https://api.tiingo.com/api/    Authorization: Token <token>
  FRED       https://api.stlouisfed.org/fred/    ?api_key=
  Finnhub    https://finnhub.io/api/v1/     X-Finnhub-Token header
  Marketaux  https://api.marketaux.com/v1/  ?api_token=
  SEC EDGAR  https://data.sec.gov/          User-Agent required, <=10 req/s
  GDELT      https://api.gdeltproject.org/  no credential
"""

from __future__ import annotations

import asyncio
import datetime as dt
import time
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx

from jarvis.config import Settings
from jarvis.core.clock import utc_now
from jarvis.core.enums import Provider
from jarvis.providers.errors import (
    ProviderAuthFailed,
    ProviderBadResponse,
    ProviderError,
    ProviderRateLimited,
    ProviderTransportError,
)
from jarvis.providers.health import HealthStatus, ProviderHealth
from jarvis.providers.quota import QuotaExceeded, RequestBudget

DEFAULT_TIMEOUT = httpx.Timeout(15.0, connect=8.0)


def _decimal(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None


class HttpProvider:
    """Shared HTTP behaviour: budgeting, timing, and error classification."""

    provider: Provider = Provider.INTERNAL
    role: str = ""
    base_url: str = ""
    timeout: httpx.Timeout = DEFAULT_TIMEOUT
    max_retries: int = 1
    retry_backoff_seconds: float = 1.0

    def __init__(
        self,
        settings: Settings,
        budget: RequestBudget | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self.budget = budget or RequestBudget()
        self._client = client
        self._owns_client = client is None
        self._last_success: dt.datetime | None = None
        self._consecutive_errors = 0
        self._error_count = 0

    # -- lifecycle ---------------------------------------------------------

    async def __aenter__(self) -> HttpProvider:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.timeout, headers=self.default_headers()
            )
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    def default_headers(self) -> dict[str, str]:
        return {"User-Agent": "JARVIS/0.1 (personal research)"}

    # -- credentials -------------------------------------------------------

    @property
    def credential(self) -> str | None:
        """The raw secret. Only ever used to build a request."""
        return None

    @property
    def has_credential(self) -> bool:
        return bool(self.credential)

    # -- requesting --------------------------------------------------------

    async def _get(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[Any, float]:
        """Budgeted GET returning (parsed_json, latency_ms).

        Transport failures are retried with exponential backoff. Only transport
        errors are retried: a 4xx will fail identically on the second attempt
        and retrying it just spends quota.
        """
        url = path if path.startswith("http") else f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"
        started = time.perf_counter()
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            await self.budget.acquire(self.provider)
            try:
                response = await self.client.get(
                    url,
                    params=params,
                    headers={**self.default_headers(), **(headers or {})},
                )
                break
            except httpx.HTTPError as exc:
                last_exc = exc
                self._error_count += 1
                self.budget.record_error(self.provider)
                if attempt >= self.max_retries:
                    self._consecutive_errors += 1
                    # Never include the URL: query-parameter auth would
                    # otherwise leak the token into a log or a traceback.
                    raise ProviderTransportError(
                        self.provider,
                        f"{type(exc).__name__} contacting provider after "
                        f"{attempt + 1} attempt(s)",
                    ) from exc
                await asyncio.sleep(self.retry_backoff_seconds * (2**attempt))
        else:  # pragma: no cover - loop always breaks or raises
            raise ProviderTransportError(self.provider, str(last_exc))

        latency_ms = (time.perf_counter() - started) * 1000
        self.budget.record_latency(self.provider, latency_ms)

        if response.status_code == 429:
            self.budget.record_rate_limited(self.provider)
            self._consecutive_errors += 1
            raise ProviderRateLimited(self.provider, response.headers.get("Retry-After"))
        if response.status_code in (401, 403):
            self._consecutive_errors += 1
            self._error_count += 1
            raise ProviderAuthFailed(self.provider, f"HTTP {response.status_code}")
        if response.status_code >= 400:
            self._consecutive_errors += 1
            self._error_count += 1
            raise ProviderBadResponse(
                self.provider, f"HTTP {response.status_code}"
            )

        self._consecutive_errors = 0
        self._last_success = utc_now()
        try:
            return response.json(), latency_ms
        except ValueError as exc:
            raise ProviderBadResponse(
                self.provider, "response was not valid JSON"
            ) from exc

    # -- health ------------------------------------------------------------

    def _health(
        self,
        status: HealthStatus,
        detail: str = "",
        latency_ms: float | None = None,
        capabilities: tuple[str, ...] = (),
    ) -> ProviderHealth:
        usage = self.budget.usage(self.provider)
        return ProviderHealth(
            provider=self.provider,
            status=status,
            role=self.role,
            detail=detail,
            latency_ms=latency_ms,
            last_success_at=self._last_success,
            error_count=self._error_count,
            consecutive_errors=self._consecutive_errors,
            rate_limited=usage.rate_limit_responses > 0,
            calls_today=usage.calls_today,
            daily_quota=usage.spec.per_day,
            verified_capabilities=capabilities,
        )

    async def health_check(self) -> ProviderHealth:
        """Never raises. A health check that can crash is not a health check."""
        if self.requires_credential and not self.has_credential:
            return self._health(
                HealthStatus.MISSING,
                f"no credential configured ({self.credential_env_var})",
            )
        try:
            return await self._probe()
        except ProviderAuthFailed as exc:
            return self._health(HealthStatus.AUTH_REQUIRED, str(exc.detail))
        except ProviderRateLimited:
            return self._health(HealthStatus.DEGRADED, "rate limited")
        except QuotaExceeded as exc:
            return self._health(HealthStatus.DEGRADED, f"local budget: {exc}")
        except ProviderError as exc:
            return self._health(HealthStatus.FAILED, str(exc.detail))
        except Exception as exc:  # pragma: no cover - defensive
            return self._health(HealthStatus.FAILED, type(exc).__name__)

    requires_credential: bool = True
    credential_env_var: str = ""

    async def _probe(self) -> ProviderHealth:
        raise NotImplementedError


# -- Tiingo ----------------------------------------------------------------


class TiingoClient(HttpProvider):
    """Primary paid research provider: history, metadata, and news."""

    provider = Provider.TIINGO
    role = "Historical prices + news (PAID)"
    # The host root, NOT ".../api". Tiingo serves data from /tiingo/... and only
    # the connectivity probe lives under /api/test/. Basing on /api makes every
    # data path 404 while the health check still passes -- which is exactly what
    # happened, and is why health checks now exercise a data endpoint too.
    base_url = "https://api.tiingo.com"
    credential_env_var = "TIINGO_API_TOKEN"

    @property
    def credential(self) -> str | None:
        tok = self.settings.tiingo_api_token
        return tok.get_secret_value() if tok else None

    def default_headers(self) -> dict[str, str]:
        headers = {"User-Agent": "JARVIS/0.1 (personal research)"}
        if self.credential:
            # Header auth keeps the token out of URLs, logs, and proxies.
            headers["Authorization"] = f"Token {self.credential}"
        headers["Content-Type"] = "application/json"
        return headers

    async def _probe(self) -> ProviderHealth:
        """Verify auth *and* that a real data endpoint answers.

        Checking only `/api/test/` proves the token is valid and nothing else:
        it returned 200 while every data path was 404ing on a wrong base URL.
        A health check that can be green while no data is reachable is worse
        than no health check, so this also pulls one cheap daily bar.
        """
        payload, latency = await self._get("/api/test/")
        message = (payload or {}).get("message", "") if isinstance(payload, dict) else ""

        capabilities = ["auth"]
        try:
            meta = await self.get_metadata("AAPL")
            if meta.get("ticker"):
                capabilities.append("daily_metadata")
            else:
                return self._health(
                    HealthStatus.DEGRADED,
                    "authenticated but daily endpoint returned no data",
                    latency,
                    capabilities=tuple(capabilities),
                )
        except ProviderError as exc:
            return self._health(
                HealthStatus.DEGRADED,
                f"authenticated but data endpoint failed: {exc.detail}",
                latency,
                capabilities=tuple(capabilities),
            )

        return self._health(
            HealthStatus.CONNECTED,
            message or "authenticated",
            latency,
            capabilities=tuple(capabilities),
        )

    async def get_daily_prices(
        self, symbol: str, start: dt.date, end: dt.date | None = None
    ) -> list[dict[str, Any]]:
        """Adjusted end-of-day history. The backtest price spine."""
        params: dict[str, Any] = {"startDate": start.isoformat(), "format": "json"}
        if end:
            params["endDate"] = end.isoformat()
        payload, _ = await self._get(
            f"/tiingo/daily/{symbol.lower()}/prices", params=params
        )
        return payload if isinstance(payload, list) else []

    async def get_metadata(self, symbol: str) -> dict[str, Any]:
        payload, _ = await self._get(f"/tiingo/daily/{symbol.lower()}")
        return payload if isinstance(payload, dict) else {}

    async def get_news(
        self,
        symbols: list[str] | None = None,
        since: dt.datetime | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": min(limit, 1000)}
        if symbols:
            params["tickers"] = ",".join(s.lower() for s in symbols)
        if since:
            params["startDate"] = since.date().isoformat()
        payload, _ = await self._get("/tiingo/news", params=params)
        return payload if isinstance(payload, list) else []


# -- FRED ------------------------------------------------------------------


class FredClient(HttpProvider):
    """Macro series. Supports ALFRED vintages for point-in-time backtests."""

    provider = Provider.FRED
    role = "Macro / regime inputs"
    base_url = "https://api.stlouisfed.org/fred"
    credential_env_var = "FRED_API_KEY"

    @property
    def credential(self) -> str | None:
        key = self.settings.fred_api_key
        return key.get_secret_value() if key else None

    async def _probe(self) -> ProviderHealth:
        payload, latency = await self._get(
            "/series",
            params={
                "series_id": "DGS10",
                "api_key": self.credential,
                "file_type": "json",
            },
        )
        series = (payload or {}).get("seriess", []) if isinstance(payload, dict) else []
        title = series[0].get("title", "") if series else ""
        return self._health(
            HealthStatus.CONNECTED,
            title or "authenticated",
            latency,
            capabilities=("series_metadata",),
        )

    async def get_observations(
        self,
        series_id: str,
        start: dt.date | None = None,
        end: dt.date | None = None,
        vintage: dt.date | None = None,
    ) -> list[tuple[dt.date, Decimal | None]]:
        """Series observations, optionally as known on a past date.

        Passing `vintage` switches to ALFRED semantics: the values as they were
        published at that date, before later revisions. Backtests must pass it;
        a live regime read may omit it.
        """
        params: dict[str, Any] = {
            "series_id": series_id,
            "api_key": self.credential,
            "file_type": "json",
        }
        if start:
            params["observation_start"] = start.isoformat()
        if end:
            params["observation_end"] = end.isoformat()
        if vintage:
            params["realtime_start"] = vintage.isoformat()
            params["realtime_end"] = vintage.isoformat()

        payload, _ = await self._get("/series/observations", params=params)
        out: list[tuple[dt.date, Decimal | None]] = []
        for row in (payload or {}).get("observations", []):
            try:
                date = dt.date.fromisoformat(row["date"])
            except (KeyError, ValueError):
                continue
            # FRED encodes missing values as ".", not as null.
            value = None if row.get("value") in (".", None, "") else _decimal(row["value"])
            out.append((date, value))
        return out


# -- Finnhub ---------------------------------------------------------------


class FinnhubClient(HttpProvider):
    """Secondary news and corroboration source."""

    provider = Provider.FINNHUB
    role = "News + independent verification"
    base_url = "https://finnhub.io/api/v1"
    credential_env_var = "FINNHUB_API_KEY"

    @property
    def credential(self) -> str | None:
        key = self.settings.finnhub_api_key
        return key.get_secret_value() if key else None

    def default_headers(self) -> dict[str, str]:
        headers = {"User-Agent": "JARVIS/0.1 (personal research)"}
        if self.credential:
            headers["X-Finnhub-Token"] = self.credential
        return headers

    async def _probe(self) -> ProviderHealth:
        payload, latency = await self._get("/quote", params={"symbol": "AAPL"})
        price = (payload or {}).get("c") if isinstance(payload, dict) else None
        if not price:
            # A 200 with an empty body is how Finnhub signals "not entitled".
            return self._health(
                HealthStatus.DEGRADED,
                "authenticated but /quote returned no data (entitlement?)",
                latency,
            )
        return self._health(
            HealthStatus.CONNECTED,
            "quote endpoint entitled",
            latency,
            capabilities=("quote",),
        )

    async def get_company_news(
        self, symbol: str, start: dt.date, end: dt.date
    ) -> list[dict[str, Any]]:
        payload, _ = await self._get(
            "/company-news",
            params={
                "symbol": symbol.upper(),
                "from": start.isoformat(),
                "to": end.isoformat(),
            },
        )
        return payload if isinstance(payload, list) else []

    async def get_market_news(self, category: str = "general") -> list[dict[str, Any]]:
        payload, _ = await self._get("/news", params={"category": category})
        return payload if isinstance(payload, list) else []

    async def get_company_profile(self, symbol: str) -> dict[str, Any]:
        """Profile of the LISTED security, including its share count.

        The share count here is the reason this exists. Everything else in the
        repository derives market cap from
        `dei:EntityCommonStockSharesOutstanding` in the filing, and that count
        is the filer's cover page -- which for a multi-class or Up-C structure
        names one class while the price and the consolidated earnings cover the
        whole entity. This endpoint counts the security that actually trades, so
        the two disagreeing is the signal that a market cap is wrong.

        An empty dict means unknown: either not entitled or not covered. It is
        deliberately not conflated with agreement -- see `jarvis.apex.sharecount`.
        """
        payload, _ = await self._get("/stock/profile2", params={"symbol": symbol.upper()})
        return payload if isinstance(payload, dict) else {}


# -- Marketaux -------------------------------------------------------------


class MarketauxClient(HttpProvider):
    """Supplemental global news. Small daily quota; spend it deliberately."""

    provider = Provider.MARKETAUX
    role = "Supplemental global news"
    base_url = "https://api.marketaux.com/v1"
    credential_env_var = "MARKETAUX_API_TOKEN"

    @property
    def credential(self) -> str | None:
        tok = self.settings.marketaux_api_token
        return tok.get_secret_value() if tok else None

    async def _probe(self) -> ProviderHealth:
        payload, latency = await self._get(
            "/news/all",
            params={"api_token": self.credential, "limit": 1, "language": "en"},
        )
        meta = (payload or {}).get("meta", {}) if isinstance(payload, dict) else {}
        found = meta.get("found")
        return self._health(
            HealthStatus.CONNECTED,
            f"news reachable (found={found})" if found is not None else "authenticated",
            latency,
            capabilities=("news_all",),
        )

    async def get_news(
        self,
        symbols: list[str] | None = None,
        since: dt.datetime | None = None,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "api_token": self.credential,
            "language": "en",
            "limit": limit,
        }
        if symbols:
            params["symbols"] = ",".join(s.upper() for s in symbols)
        if since:
            params["published_after"] = since.strftime("%Y-%m-%dT%H:%M")
        payload, _ = await self._get("/news/all", params=params)
        return (payload or {}).get("data", []) if isinstance(payload, dict) else []


# -- SEC EDGAR -------------------------------------------------------------


class SecEdgarClient(HttpProvider):
    """Primary-source company filings.

    For company-specific claims this outranks any secondary news summary. SEC
    fair access requires a declared, contactable User-Agent; requests without
    one are refused, which is why the credential check here is on the UA string.
    """

    provider = Provider.SEC_EDGAR
    role = "Primary filings (authoritative)"
    base_url = "https://data.sec.gov"
    credential_env_var = "SEC_USER_AGENT"

    @property
    def credential(self) -> str | None:
        return self.settings.sec_user_agent

    def default_headers(self) -> dict[str, str]:
        return {
            "User-Agent": self.credential or "JARVIS/0.1 (contact not configured)",
            "Accept-Encoding": "gzip, deflate",
            "Host": "data.sec.gov",
        }

    async def _probe(self) -> ProviderHealth:
        # Apple's CIK; a small, stable, always-present document.
        payload, latency = await self._get("/submissions/CIK0000320193.json")
        name = (payload or {}).get("name", "") if isinstance(payload, dict) else ""
        return self._health(
            HealthStatus.CONNECTED,
            f"submissions reachable ({name})" if name else "reachable",
            latency,
            capabilities=("submissions",),
        )

    async def get_submissions(self, cik: str) -> dict[str, Any]:
        padded = str(cik).lstrip("0").zfill(10)
        payload, _ = await self._get(f"/submissions/CIK{padded}.json")
        return payload if isinstance(payload, dict) else {}

    async def get_company_facts(self, cik: str) -> dict[str, Any]:
        padded = str(cik).lstrip("0").zfill(10)
        payload, _ = await self._get(f"/api/xbrl/companyfacts/CIK{padded}.json")
        return payload if isinstance(payload, dict) else {}


# -- GDELT -----------------------------------------------------------------


class GdeltClient(HttpProvider):
    """Global geopolitical event radar. No credential required.

    GDELT detects that something may be happening. It never establishes that
    something did happen, and it never produces a trade on its own.
    """

    provider = Provider.GDELT
    role = "Geopolitical event radar"
    base_url = "https://api.gdeltproject.org/api/v2"
    requires_credential = False
    credential_env_var = ""
    # Measured September 2026: the doc API takes 20-35s to answer even a
    # 1-record query, and intermittently refuses the connection outright --
    # observed failing and succeeding on back-to-back identical requests. It is
    # a background event radar, never on the execution path, so it gets a long
    # timeout and extra retries. A GDELT outage must never block a decision.
    timeout = httpx.Timeout(90.0, connect=30.0)
    max_retries = 3
    retry_backoff_seconds = 2.0

    @property
    def credential(self) -> str | None:
        return None

    @property
    def has_credential(self) -> bool:
        return True

    async def _probe(self) -> ProviderHealth:
        payload, latency = await self._get(
            "/doc/doc",
            params={
                "query": "markets",
                "mode": "artlist",
                "maxrecords": 1,
                "format": "json",
                "timespan": "1d",
            },
        )
        articles = (payload or {}).get("articles", []) if isinstance(payload, dict) else []
        return self._health(
            HealthStatus.CONNECTED,
            f"doc api reachable ({len(articles)} article sample)",
            latency,
            capabilities=("doc_artlist",),
        )

    async def search(
        self, query: str, timespan: str = "1d", max_records: int = 50
    ) -> list[dict[str, Any]]:
        payload, _ = await self._get(
            "/doc/doc",
            params={
                "query": query,
                "mode": "artlist",
                "maxrecords": min(max_records, 250),
                "format": "json",
                "timespan": timespan,
            },
        )
        return (payload or {}).get("articles", []) if isinstance(payload, dict) else []


ALL_CLIENT_CLASSES = (
    TiingoClient,
    FredClient,
    FinnhubClient,
    MarketauxClient,
    SecEdgarClient,
    GdeltClient,
)
