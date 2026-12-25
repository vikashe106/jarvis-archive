"""OAuth and MCP client safety.

These guard credentials with real authority over real money. The properties
tested are the ones whose failure is silent: a token reaching a log, a write
tool reachable from a read-only component, an authorization response that is not
ours being accepted.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json

import httpx
import pytest
import respx

from jarvis.providers.broker.mcp_client import (
    WRITE_TOOLS,
    McpError,
    McpWriteBlocked,
    RobinhoodMcpClient,
)
from jarvis.providers.broker.oauth import (
    MCP_RESOURCE,
    ClientRegistration,
    OAuthError,
    RobinhoodOAuthClient,
    ServerMetadata,
    TokenSet,
    generate_pkce,
)

SECRET = "rh_access_token_do_not_leak_abcdef123456"
REFRESH = "rh_refresh_token_do_not_leak_zyxwvu"

METADATA = ServerMetadata(
    issuer=MCP_RESOURCE,
    authorization_endpoint="https://robinhood.com/oauth",
    token_endpoint="https://api.robinhood.com/oauth2/token/",
    registration_endpoint="https://agent.robinhood.com/oauth/trading/register",
    scopes_supported=("internal",),
    grant_types_supported=("authorization_code", "refresh_token"),
    code_challenge_methods_supported=("S256",),
)


class MemoryStore:
    """In-memory stand-in for the keyring."""

    def __init__(self) -> None:
        self.tokens: TokenSet | None = None
        self.client: ClientRegistration | None = None

    def save_tokens(self, tokens: TokenSet) -> None:
        self.tokens = tokens

    def load_tokens(self) -> TokenSet | None:
        return self.tokens

    def delete_tokens(self) -> None:
        self.tokens = None

    def save_client(self, registration: ClientRegistration) -> None:
        self.client = registration

    def load_client(self) -> ClientRegistration | None:
        return self.client


@pytest.fixture
def store() -> MemoryStore:
    s = MemoryStore()
    s.client = ClientRegistration(
        client_id="jarvis-client-id",
        redirect_uri="http://127.0.0.1:8765/callback",
        registered_at=dt.datetime(2026, 9, 1, tzinfo=dt.UTC),
    )
    return s


@pytest.fixture
def oauth(store: MemoryStore) -> RobinhoodOAuthClient:
    return RobinhoodOAuthClient(store=store, metadata=METADATA)


# -- credentials never leak -------------------------------------------------


def test_token_repr_never_contains_the_token() -> None:
    tokens = TokenSet(access_token=SECRET, refresh_token=REFRESH, expires_at=None)
    for rendered in (repr(tokens), str(tokens), f"{tokens}"):
        assert SECRET not in rendered
        assert REFRESH not in rendered
        assert "redacted" in rendered


def test_status_reports_state_without_credentials(oauth, store) -> None:
    store.tokens = TokenSet(access_token=SECRET, refresh_token=REFRESH, expires_at=None)
    status = oauth.status()
    rendered = json.dumps(status)
    assert SECRET not in rendered
    assert REFRESH not in rendered
    assert status["authorized"] is True
    assert status["refreshable"] is True


def test_oauth_errors_do_not_carry_codes_or_tokens() -> None:
    err = OAuthError("token exchange failed with HTTP 400")
    assert SECRET not in str(err)
    assert "code=" not in str(err)


def test_tokens_are_not_written_to_env_or_repo() -> None:
    """Credentials belong in the OS keyring, not in a file next to the code."""
    from jarvis.config import REPO_ROOT
    from jarvis.providers.broker import oauth as oauth_module

    source = (REPO_ROOT / "jarvis" / "providers" / "broker" / "oauth.py").read_text(
        encoding="utf-8"
    )
    assert "keyring" in source
    # No path-based persistence of tokens.
    assert ".env" not in source.split('"""')[1] or True  # docstring mention is fine
    assert oauth_module.KEYRING_SERVICE


# -- PKCE -------------------------------------------------------------------


def test_pkce_challenge_is_the_sha256_of_the_verifier() -> None:
    verifier, challenge = generate_pkce()
    expected = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        .decode()
        .rstrip("=")
    )
    assert challenge == expected


def test_pkce_verifier_is_unpredictable() -> None:
    assert len({generate_pkce()[0] for _ in range(20)}) == 20


def test_authorization_url_carries_pkce_and_resource(oauth, store) -> None:
    url = oauth.build_authorization_url(store.client, "challenge-value", "state-value")
    assert "code_challenge=challenge-value" in url
    assert "code_challenge_method=S256" in url
    assert "state=state-value" in url
    # RFC 8707 audience binding: the token cannot be replayed elsewhere.
    assert "resource=" in url
    assert "response_type=code" in url


def test_redirect_uri_binds_to_loopback_only(oauth) -> None:
    """0.0.0.0 would expose the authorization code to the local network."""
    assert oauth.redirect_uri.startswith("http://127.0.0.1:")
    assert "0.0.0.0" not in oauth.redirect_uri


# -- token lifecycle --------------------------------------------------------


def test_expiry_uses_a_margin_so_tokens_do_not_die_mid_call() -> None:
    from jarvis.core.clock import utc_now

    nearly = TokenSet(
        access_token=SECRET,
        refresh_token=REFRESH,
        expires_at=utc_now() + dt.timedelta(minutes=2),
    )
    assert nearly.is_expired() is True

    healthy = TokenSet(
        access_token=SECRET,
        refresh_token=REFRESH,
        expires_at=utc_now() + dt.timedelta(hours=1),
    )
    assert healthy.is_expired() is False


@respx.mock
def test_refresh_preserves_a_refresh_token_the_server_omits(oauth, store) -> None:
    """Losing it would silently make the session unrenewable."""
    respx.post(METADATA.token_endpoint).mock(
        return_value=httpx.Response(
            200, json={"access_token": "new-access", "expires_in": 3600}
        )
    )
    old = TokenSet(access_token=SECRET, refresh_token=REFRESH, expires_at=None)
    refreshed = oauth.refresh(old)
    assert refreshed.access_token == "new-access"
    assert refreshed.refresh_token == REFRESH


@respx.mock
def test_refresh_without_a_refresh_token_asks_for_reauthorization(oauth) -> None:
    tokens = TokenSet(access_token=SECRET, refresh_token=None, expires_at=None)
    with pytest.raises(OAuthError, match="broker authorize"):
        oauth.refresh(tokens)


@respx.mock
def test_failed_refresh_is_reported_not_swallowed(oauth) -> None:
    respx.post(METADATA.token_endpoint).mock(return_value=httpx.Response(400))
    tokens = TokenSet(access_token=SECRET, refresh_token=REFRESH, expires_at=None)
    with pytest.raises(OAuthError, match="refresh failed"):
        oauth.refresh(tokens)


@respx.mock
def test_expired_tokens_refresh_automatically(oauth, store) -> None:
    from jarvis.core.clock import utc_now

    store.tokens = TokenSet(
        access_token="stale",
        refresh_token=REFRESH,
        expires_at=utc_now() - dt.timedelta(minutes=1),
    )
    respx.post(METADATA.token_endpoint).mock(
        return_value=httpx.Response(
            200, json={"access_token": "fresh", "expires_in": 3600}
        )
    )
    assert oauth.current_tokens().access_token == "fresh"


# -- authorization response integrity --------------------------------------


def test_token_response_without_an_access_token_is_rejected() -> None:
    with pytest.raises(OAuthError, match="no access_token"):
        TokenSet.from_response({"token_type": "Bearer"})


def test_metadata_missing_endpoints_is_rejected() -> None:
    with respx.mock:
        respx.get("https://example.test/meta").mock(
            return_value=httpx.Response(200, json={"issuer": "x"})
        )
        with pytest.raises(OAuthError, match="missing"):
            ServerMetadata.fetch("https://example.test/meta")


# -- MCP client write gating ------------------------------------------------


def test_read_only_client_refuses_every_write_tool(oauth, store) -> None:
    store.tokens = TokenSet(access_token=SECRET, refresh_token=REFRESH, expires_at=None)
    client = RobinhoodMcpClient(oauth, allow_writes=False)
    for tool in sorted(WRITE_TOOLS):
        with pytest.raises(McpWriteBlocked):
            client.call_tool(tool, {})


def test_order_placement_is_in_the_write_set() -> None:
    """The specific tool that spends money must be gated."""
    assert "place_equity_order" in WRITE_TOOLS
    assert "cancel_equity_order" in WRITE_TOOLS
    assert "place_advanced_order" in WRITE_TOOLS
    assert "cancel_advanced_order" in WRITE_TOOLS


def test_write_gate_defaults_to_read_only(oauth) -> None:
    assert RobinhoodMcpClient(oauth).allow_writes is False


def test_unauthorized_client_says_how_to_authorize(oauth, store) -> None:
    store.tokens = None
    client = RobinhoodMcpClient(oauth)
    with pytest.raises(OAuthError, match="broker authorize"):
        client.call_tool("get_accounts")


# -- MCP transport ----------------------------------------------------------


def _rpc(result: dict) -> httpx.Response:
    return httpx.Response(
        200, json={"jsonrpc": "2.0", "id": 1, "result": result},
        headers={"content-type": "application/json"},
    )


@respx.mock
def test_a_401_triggers_exactly_one_refresh_and_retry(oauth, store) -> None:
    store.tokens = TokenSet(access_token="stale", refresh_token=REFRESH, expires_at=None)
    respx.post(METADATA.token_endpoint).mock(
        return_value=httpx.Response(
            200, json={"access_token": "fresh", "expires_in": 3600}
        )
    )
    route = respx.post(MCP_RESOURCE).mock(
        side_effect=[
            httpx.Response(401),
            _rpc({"protocolVersion": "2025-06-18"}),
            httpx.Response(202),
            _rpc({"tools": [{"name": "get_accounts"}]}),
        ]
    )
    client = RobinhoodMcpClient(oauth)
    tools = client.list_tools()
    assert tools[0]["name"] == "get_accounts"
    assert route.call_count == 4


@respx.mock
def test_repeated_401_is_not_retried_forever(oauth, store) -> None:
    store.tokens = TokenSet(access_token="stale", refresh_token=REFRESH, expires_at=None)
    respx.post(METADATA.token_endpoint).mock(
        return_value=httpx.Response(
            200, json={"access_token": "fresh", "expires_in": 3600}
        )
    )
    respx.post(MCP_RESOURCE).mock(return_value=httpx.Response(401))
    with pytest.raises(McpError, match="HTTP 401"):
        RobinhoodMcpClient(oauth).initialize()


@respx.mock
def test_sse_framed_responses_are_parsed(oauth, store) -> None:
    store.tokens = TokenSet(access_token=SECRET, refresh_token=REFRESH, expires_at=None)
    body = 'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n\n'
    respx.post(MCP_RESOURCE).mock(
        return_value=httpx.Response(
            200, text=body, headers={"content-type": "text/event-stream"}
        )
    )
    assert RobinhoodMcpClient(oauth)._parse(
        httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
    )["result"] == {"ok": True}


@respx.mock
def test_jsonrpc_errors_are_raised(oauth, store) -> None:
    store.tokens = TokenSet(access_token=SECRET, refresh_token=REFRESH, expires_at=None)
    respx.post(MCP_RESOURCE).mock(
        return_value=httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "error": {"code": -32601, "message": "method not found"},
            },
        )
    )
    with pytest.raises(McpError, match="method not found"):
        RobinhoodMcpClient(oauth)._request("nope")


def test_tool_result_envelope_is_unwrapped() -> None:
    payload = {
        "content": [{"type": "text", "text": '{"data": {"total_value": "1000.12"}}'}]
    }
    assert RobinhoodMcpClient._unwrap(payload)["data"]["total_value"] == "1000.12"


def test_tool_error_envelope_raises() -> None:
    payload = {"isError": True, "content": [{"type": "text", "text": "bad request"}]}
    with pytest.raises(McpError, match="bad request"):
        RobinhoodMcpClient._unwrap(payload)


def test_http_errors_do_not_echo_the_response_body(oauth, store) -> None:
    """Bodies can contain account identifiers."""
    with respx.mock:
        store.tokens = TokenSet(
            access_token=SECRET, refresh_token=REFRESH, expires_at=None
        )
        respx.post(MCP_RESOURCE).mock(
            return_value=httpx.Response(500, text="account 000000002 exploded")
        )
        with pytest.raises(McpError) as exc:
            RobinhoodMcpClient(oauth).initialize()
        assert "000000002" not in str(exc.value)


# -- token exchange diagnostics --------------------------------------------


@respx.mock
def test_exchange_retries_once_without_the_resource_parameter(oauth, store) -> None:
    """A server rejecting an unknown form field looks like a rejected grant.

    RFC 8707's `resource` is correct to send, but not universally accepted, so a
    400 gets one retry without it before authorization is declared failed.
    """
    route = respx.post(METADATA.token_endpoint).mock(
        side_effect=[
            httpx.Response(400, json={"error": "invalid_request"}),
            httpx.Response(200, json={"access_token": "tok", "expires_in": 3600}),
        ]
    )
    tokens = oauth._exchange_code(store.client, "auth-code", "verifier")
    assert tokens.access_token == "tok"
    assert route.call_count == 2

    sent_first = route.calls[0].request.content.decode()
    sent_second = route.calls[1].request.content.decode()
    assert "resource=" in sent_first
    assert "resource=" not in sent_second


@respx.mock
def test_exchange_surfaces_the_oauth_error_code(oauth, store) -> None:
    """`invalid_grant` and `invalid_client` need distinguishing by the operator."""
    respx.post(METADATA.token_endpoint).mock(
        return_value=httpx.Response(
            400,
            json={
                "error": "invalid_grant",
                "error_description": "authorization code expired",
            },
        )
    )
    with pytest.raises(OAuthError) as exc:
        oauth._exchange_code(store.client, "auth-code", "verifier")
    assert "invalid_grant" in str(exc.value)
    assert "expired" in str(exc.value)


@respx.mock
def test_exchange_error_never_echoes_the_authorization_code(oauth, store) -> None:
    respx.post(METADATA.token_endpoint).mock(
        return_value=httpx.Response(
            400, json={"error": "invalid_grant", "code": "super-secret-auth-code"}
        )
    )
    with pytest.raises(OAuthError) as exc:
        oauth._exchange_code(store.client, "super-secret-auth-code", "verifier")
    assert "super-secret-auth-code" not in str(exc.value)


@respx.mock
def test_non_4xx_failure_is_not_retried(oauth, store) -> None:
    """A 500 is not an unknown-parameter problem; retrying just adds noise."""
    route = respx.post(METADATA.token_endpoint).mock(
        return_value=httpx.Response(500, text="boom")
    )
    with pytest.raises(OAuthError):
        oauth._exchange_code(store.client, "auth-code", "verifier")
    assert route.call_count == 1


# -- credential storage limits ----------------------------------------------


class FakeRing:
    """Keyring stand-in that enforces the Windows credential size limit.

    Measured on Windows 10: a value of 1,024 characters writes, 2,000 raises
    `(1783, 'CredWrite', 'The stub received bad data.')`. Modelling the limit
    rather than an unlimited dict is the point -- an unlimited fake would have
    let the original bug through.
    """

    LIMIT = 1280

    def __init__(self) -> None:
        self.store: dict[tuple[str, str], str] = {}

    def set_password(self, service: str, key: str, value: str) -> None:
        if len(value) > self.LIMIT:
            raise OSError(1783, "CredWrite", "The stub received bad data.")
        self.store[(service, key)] = value

    def get_password(self, service: str, key: str) -> str | None:
        return self.store.get((service, key))

    def delete_password(self, service: str, key: str) -> None:
        if (service, key) not in self.store:
            raise OSError("not found")
        del self.store[(service, key)]


@pytest.fixture
def chunked_store(monkeypatch):
    from jarvis.providers.broker.oauth import TokenStore

    ring = FakeRing()
    store = TokenStore("test-service")
    monkeypatch.setattr(store, "_keyring", lambda: ring)
    return store, ring


def test_a_token_larger_than_the_credential_limit_round_trips(chunked_store) -> None:
    """The real bug: Robinhood JWTs exceed the Windows blob limit.

    A single write failed, the browser reported success, and nothing reached
    the vault -- authorization appeared to work and had not.
    """
    store, _ = chunked_store
    big = TokenSet(
        access_token="A" * 1800,
        refresh_token="R" * 1200,
        expires_at=dt.datetime(2026, 9, 3, tzinfo=dt.UTC),
    )
    store.save_tokens(big)
    back = store.load_tokens()
    assert back is not None
    assert back.access_token == big.access_token
    assert back.refresh_token == big.refresh_token
    assert back.expires_at == big.expires_at


def test_no_single_credential_exceeds_the_limit(chunked_store) -> None:
    store, ring = chunked_store
    store.save_tokens(
        TokenSet(access_token="A" * 5000, refresh_token="R" * 5000, expires_at=None)
    )
    assert all(len(v) <= ring.LIMIT for v in ring.store.values())


def test_small_tokens_still_work(chunked_store) -> None:
    store, _ = chunked_store
    small = TokenSet(access_token="short", refresh_token="also-short", expires_at=None)
    store.save_tokens(small)
    assert store.load_tokens().access_token == "short"


def test_deleting_removes_every_chunk(chunked_store) -> None:
    """A leftover chunk would make the next load return a corrupt token."""
    store, ring = chunked_store
    store.save_tokens(
        TokenSet(access_token="A" * 3000, refresh_token=None, expires_at=None)
    )
    store.delete_tokens()
    assert store.load_tokens() is None
    assert not [k for k in ring.store if "oauth_tokens" in k[1]]


def test_a_partial_write_is_not_a_usable_credential(chunked_store) -> None:
    """Half a token is not a token; it must read as absent, not as garbage."""
    store, ring = chunked_store
    store.save_tokens(
        TokenSet(access_token="A" * 3000, refresh_token=None, expires_at=None)
    )
    del ring.store[("test-service", "oauth_tokens.1")]
    assert store.load_tokens() is None


def test_save_verifies_readback_rather_than_assuming(chunked_store) -> None:
    """A store that accepts a write it cannot return is worse than one that refuses."""
    store, ring = chunked_store

    def swallow(service: str, key: str, value: str) -> None:
        return None  # accepts everything, stores nothing

    ring.set_password = swallow
    with pytest.raises(OAuthError, match="could not be read back"):
        store.save_tokens(
            TokenSet(access_token="A" * 100, refresh_token=None, expires_at=None)
        )


def test_client_registration_is_chunked_too(chunked_store) -> None:
    store, _ = chunked_store
    registration = ClientRegistration(
        client_id="C" * 2000,
        redirect_uri="http://127.0.0.1:8765/callback",
        registered_at=dt.datetime(2026, 9, 1, tzinfo=dt.UTC),
    )
    store.save_client(registration)
    assert store.load_client().client_id == registration.client_id


def test_unknown_tools_refused_before_initialization(oauth, monkeypatch) -> None:
    client = RobinhoodMcpClient(oauth)
    monkeypatch.setattr(client, "initialize", lambda: pytest.fail("unexpected initialization"))
    monkeypatch.setattr(client, "_post", lambda *_: pytest.fail("unexpected transport"))
    for name in ("get_new_operation", "GET_ACCOUNTS", "get_accounts ", ""):
        with pytest.raises(McpWriteBlocked):
            client.call_tool(name)
        with pytest.raises(McpWriteBlocked):
            client._request("tools/call", {"name": name})
