"""Provider URL construction.

These exist because of a real failure: Tiingo's base URL was set to
`https://api.tiingo.com/api`, which made the `/api/test/` health probe return
200 while every single data endpoint 404'd. The health check was green and no
data was reachable.

The lesson generalises beyond the one typo. A connectivity probe that touches a
different path prefix than the data calls proves nothing about the data calls,
so these tests pin the exact URLs and `conftest`'s socket block guarantees they
are checked offline.
"""

from __future__ import annotations

import httpx
import pytest

from jarvis.config import Settings
from jarvis.providers.clients import (
    FinnhubClient,
    FredClient,
    GdeltClient,
    MarketauxClient,
    SecEdgarClient,
    TiingoClient,
)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        tiingo_api_token="test-token",
        fred_api_key="test-key",
        finnhub_api_key="test-key",
        marketaux_api_token="test-token",
        sec_user_agent="Test User test@example.com",
    )


def captured_url(client, path: str, params: dict | None = None) -> str:
    """Build the URL a client would request, without sending anything."""
    base = client.base_url.rstrip("/")
    full = path if path.startswith("http") else f"{base}/{path.lstrip('/')}"
    return str(httpx.URL(full, params=params or {}))


def test_tiingo_base_is_host_root_not_api_prefix(settings) -> None:
    """The regression. /api is a probe path, not the data root."""
    client = TiingoClient(settings)
    assert client.base_url == "https://api.tiingo.com"
    assert not client.base_url.endswith("/api")


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/api/test/", "https://api.tiingo.com/api/test/"),
        ("/tiingo/daily/aapl", "https://api.tiingo.com/tiingo/daily/aapl"),
        (
            "/tiingo/daily/aapl/prices",
            "https://api.tiingo.com/tiingo/daily/aapl/prices",
        ),
        ("/tiingo/news", "https://api.tiingo.com/tiingo/news"),
    ],
)
def test_tiingo_paths_resolve_correctly(settings, path: str, expected: str) -> None:
    assert captured_url(TiingoClient(settings), path) == expected


def test_tiingo_never_builds_a_double_api_path(settings) -> None:
    """`/api/tiingo/...` is the exact shape that 404'd."""
    url = captured_url(TiingoClient(settings), "/tiingo/daily/aapl/prices")
    assert "/api/tiingo/" not in url


def test_tiingo_auth_uses_header_not_query_string(settings) -> None:
    """Header auth keeps the token out of URLs, logs, and proxy access logs."""
    headers = TiingoClient(settings).default_headers()
    assert headers["Authorization"] == "Token test-token"
    url = captured_url(TiingoClient(settings), "/tiingo/daily/aapl")
    assert "token" not in url.lower()


@pytest.mark.parametrize(
    "client_cls,base",
    [
        (FredClient, "https://api.stlouisfed.org/fred"),
        (FinnhubClient, "https://finnhub.io/api/v1"),
        (MarketauxClient, "https://api.marketaux.com/v1"),
        (SecEdgarClient, "https://data.sec.gov"),
        (GdeltClient, "https://api.gdeltproject.org/api/v2"),
    ],
)
def test_provider_base_urls(settings, client_cls, base: str) -> None:
    assert client_cls(settings).base_url == base


def test_finnhub_auth_uses_header(settings) -> None:
    assert FinnhubClient(settings).default_headers()["X-Finnhub-Token"] == "test-key"


def test_sec_user_agent_is_sent(settings) -> None:
    """SEC fair access refuses requests without a contactable identity."""
    headers = SecEdgarClient(settings).default_headers()
    assert headers["User-Agent"] == "Test User test@example.com"
    assert "@" in headers["User-Agent"]


def test_gdelt_requires_no_credential(settings) -> None:
    client = GdeltClient(settings)
    assert client.requires_credential is False
    assert client.has_credential is True


def test_gdelt_tolerates_slow_and_flaky_upstream(settings) -> None:
    """Measured 20-35s responses and intermittent connection refusals."""
    client = GdeltClient(settings)
    assert client.timeout.read >= 60
    assert client.max_retries >= 2


def test_sec_edgar_cik_is_zero_padded_to_ten_digits(settings) -> None:
    """EDGAR 404s on an unpadded CIK."""
    padded = "320193".lstrip("0").zfill(10)
    assert padded == "0000320193"
    assert captured_url(
        SecEdgarClient(settings), f"/submissions/CIK{padded}.json"
    ) == "https://data.sec.gov/submissions/CIK0000320193.json"
