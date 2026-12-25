"""Minimal MCP client over streamable HTTP.

Enough of the protocol to drive the Robinhood trading server: initialize, list
tools, and call them. Deliberately not a general MCP implementation -- a smaller
surface is easier to reason about when the thing on the other end can move money.

Two behaviours are worth noting.

*A 401 triggers exactly one refresh-and-retry.* Access tokens expire during long
sessions, and a system meant to run for weeks must survive that without an
operator. Retrying more than once on an auth failure would turn a revoked
credential into a silent hammering loop, so it does not.

Only reviewed read operations are available through this client.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import httpx

from jarvis.core.clock import clock_drift_seconds, parse_http_date, utc_now
from jarvis.providers.broker.oauth import (
    MCP_RESOURCE,
    OAuthError,
    RobinhoodOAuthClient,
)

PROTOCOL_VERSION = "2025-06-18"

READ_TOOLS = frozenset({
    "get_accounts", "get_portfolio", "get_equity_positions", "get_equity_orders",
    "get_equity_quotes", "get_equity_tradability", "get_equity_historicals",
    "get_equity_fundamentals", "get_earnings_calendar", "get_index_quotes",
    "get_option_chains", "get_option_instruments", "get_option_quotes",
    "get_option_historicals",
})


def _require_read_tool(name: object) -> None:
    if not isinstance(name, str) or name not in READ_TOOLS or name in WRITE_TOOLS:
        raise McpWriteBlocked("Tool unavailable on the read-only client")

# Every tool that can change account state or money. Enumerated explicitly
# rather than pattern-matched on the name, because a future tool called
# something innocuous must fail closed by being absent from the read-only path.
WRITE_TOOLS = frozenset(
    {
        "place_equity_order",
        "cancel_equity_order",
        "place_option_order",
        "cancel_option_order",
        "place_crypto_order",
        "cancel_crypto_order",
        "exercise_option",
        "cancel_option_exercise",
        # Advanced (multi-leg / conditional) orders: present on the connector's tool
        # list as observed 2026-12-13 and missing from this set until then.
        "place_advanced_order",
        "cancel_advanced_order",
        "decline_trade_approval",
        "create_watchlist",
        "update_watchlist",
        "add_to_watchlist",
        "remove_from_watchlist",
        "add_option_to_watchlist",
        "remove_option_from_watchlist",
        "follow_watchlist",
        "unfollow_watchlist",
        "create_scan",
        "update_scan_config",
        "update_scan_filters",
    }
)


class McpError(RuntimeError):
    """The MCP server returned an error or an unusable response."""


class McpWriteBlocked(McpError):
    """A write tool was called on a read-only client."""


class RobinhoodMcpClient:
    """Authenticated JSON-RPC client for the Robinhood MCP server."""

    def __init__(
        self,
        oauth: RobinhoodOAuthClient | None = None,
        endpoint: str = MCP_RESOURCE,
        *,
        allow_writes: bool = False,
        timeout: float = 45.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.oauth = oauth or RobinhoodOAuthClient()
        self.endpoint = endpoint
        self.allow_writes = allow_writes
        self.timeout = timeout
        self._http = client
        self._session_id: str | None = None
        # Populated from the `Date` header on every response.
        self.last_clock_drift_seconds: float | None = None
        self.last_clock_drift_at: dt.datetime | None = None
        self._initialized = False
        self._request_id = 0

    # -- plumbing ----------------------------------------------------------

    @property
    def http(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(timeout=self.timeout)
        return self._http

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
            self._http = None

    def __enter__(self) -> RobinhoodMcpClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def clock_drift(self) -> float | None:
        """Signed seconds the local clock runs ahead of the broker's.

        None until a request has been made. Positive means the local clock is
        fast, which makes fresh data look stale and merely blocks trading;
        negative is the dangerous direction.
        """
        return self.last_clock_drift_seconds

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def _headers(self, access_token: str) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            # The server may answer either shape; both must be acceptable.
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    @staticmethod
    def _parse(response: httpx.Response) -> dict[str, Any]:
        """Decode a JSON or SSE-framed JSON-RPC response."""
        content_type = response.headers.get("content-type", "")
        text = response.text

        if "text/event-stream" in content_type:
            for line in text.splitlines():
                if line.startswith("data:"):
                    payload = line[5:].strip()
                    if payload:
                        try:
                            return json.loads(payload)
                        except json.JSONDecodeError:
                            continue
            raise McpError("event stream contained no JSON-RPC payload")

        try:
            return response.json()
        except ValueError as exc:
            raise McpError("response was not valid JSON") from exc

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        """Send one JSON-RPC message, refreshing the token once on a 401."""
        tokens = self.oauth.current_tokens()
        if tokens is None:
            raise OAuthError(
                "JARVIS is not authorized with Robinhood. "
                "Run `jarvis broker authorize` once."
            )

        response = self.http.post(
            self.endpoint, json=payload, headers=self._headers(tokens.access_token)
        )
        if response.status_code == 401:
            refreshed = self.oauth.refresh(tokens)
            response = self.http.post(
                self.endpoint,
                json=payload,
                headers=self._headers(refreshed.access_token),
            )

        session = response.headers.get("mcp-session-id")
        if session:
            self._session_id = session

        # A free reading of a trusted external clock. RFC 9110 requires `Date`
        # on every response, so this costs no extra call. Local clock drift
        # invalidates every freshness decision the system makes: a slow clock
        # makes a stale quote look fresh, which is how a trade gets priced off
        # a quote that has already moved.
        server_time = parse_http_date(response.headers.get("date"))
        drift = clock_drift_seconds(server_time)
        if drift is not None:
            self.last_clock_drift_seconds = drift
            self.last_clock_drift_at = utc_now()

        if response.status_code >= 400:
            # Never echo the body: it can contain account identifiers.
            raise McpError(f"MCP request failed with HTTP {response.status_code}")
        return response

    def _request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        if method == "tools/call":
            _require_read_tool((params or {}).get("name"))
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": method,
            "params": params or {},
        }
        message = self._parse(self._post(payload))
        if "error" in message:
            error = message["error"]
            raise McpError(
                f"{method} failed: {error.get('message', 'unknown error')} "
                f"(code {error.get('code')})"
            )
        return message.get("result")

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self._post({"jsonrpc": "2.0", "method": method, "params": params or {}})

    # -- protocol ----------------------------------------------------------

    def initialize(self) -> dict[str, Any]:
        """Handshake. Idempotent."""
        if self._initialized:
            return {"already_initialized": True}
        result = self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "JARVIS", "version": "0.1.0"},
            },
        )
        self._notify("notifications/initialized")
        self._initialized = True
        return result or {}

    def list_tools(self) -> list[dict[str, Any]]:
        self.initialize()
        result = self._request("tools/list") or {}
        return result.get("tools", [])

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """Reject unreviewed names before initialization or authentication."""
        _require_read_tool(name)
        self.initialize()
        result = self._request("tools/call", {"name": name, "arguments": arguments or {}})
        return self._unwrap(result)

    @staticmethod
    def _unwrap(result: Any) -> Any:
        """Pull the payload out of an MCP tool result envelope."""
        if not isinstance(result, dict):
            return result
        if result.get("isError"):
            content = result.get("content") or []
            text = content[0].get("text", "") if content else ""
            raise McpError(f"tool reported an error: {text[:200]}")

        if "structuredContent" in result:
            return result["structuredContent"]

        content = result.get("content")
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, dict) and first.get("type") == "text":
                text = first.get("text", "")
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return text
        return result

    # -- read-only convenience --------------------------------------------

    def get_accounts(self) -> Any:
        return self.call_tool("get_accounts")

    def get_portfolio(self, account_number: str) -> Any:
        return self.call_tool("get_portfolio", {"account_number": account_number})

    def get_equity_positions(self, account_number: str) -> Any:
        return self.call_tool(
            "get_equity_positions", {"account_number": account_number}
        )

    def get_equity_quotes(self, symbols: list[str]) -> Any:
        return self.call_tool("get_equity_quotes", {"symbols": symbols})

    def get_equity_orders(self, account_number: str, **filters: Any) -> Any:
        return self.call_tool(
            "get_equity_orders", {"account_number": account_number, **filters}
        )

    def get_earnings_calendar(
        self,
        start_date: str | None = None,
        days: int = 7,
        market_filter: str | None = None,
    ) -> Any:
        """Scheduled reports over a window. The broker caps `days` at 31."""
        if not -31 <= days <= 31 or days == 0:
            raise ValueError(
                f"days must be a non-zero value between -31 and 31, got {days}"
            )
        arguments: dict[str, Any] = {"days": days}
        if start_date:
            arguments["start_date"] = start_date
        if market_filter:
            arguments["filter"] = market_filter
        return self.call_tool("get_earnings_calendar", arguments)

    def get_equity_tradability(self, account_number: str, symbols: list[str]) -> Any:
        return self.call_tool(
            "get_equity_tradability",
            {"account_number": account_number, "symbols": symbols},
        )
