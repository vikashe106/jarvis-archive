"""OAuth 2.1 client for the Robinhood MCP server.

JARVIS authenticates as its own MCP client rather than borrowing a Claude
session. Verified against the live endpoint (D-007), the server supports:

    registration_endpoint   dynamic client registration -- no manual app setup
    code_challenge_methods  ["S256"]        -- PKCE
    token_endpoint_auth     ["none"]        -- public client, no secret to leak
    grant_types             ["authorization_code", "refresh_token"]

The refresh grant is what makes headless 24/7 operation possible: the operator
authorizes once in a browser, and the process renews its own credentials
thereafter.

Three security properties are deliberate:

*No password ever touches JARVIS.* Authorization happens on Robinhood's own
domain. This module never sees, asks for, or stores a password, PIN, or MFA
secret, and must never be changed to.

*Tokens are secrets and live in the OS keyring*, not in `.env`, not in the repo,
not in a log. `.env` is for configuration the operator types; tokens are
machine-issued bearer credentials with real authority over real money.

*The loopback redirect binds to 127.0.0.1 only.* A `0.0.0.0` bind would expose
the authorization code to the local network during the seconds it is in flight.
"""

from __future__ import annotations

import base64
import contextlib
import datetime as dt
import hashlib
import http.server
import json
import secrets
import threading
import urllib.parse
import webbrowser
from dataclasses import dataclass
from typing import Any

import httpx

from jarvis.core.clock import utc_now

MCP_RESOURCE = "https://agent.robinhood.com/mcp/trading"
DISCOVERY_HOST = "https://agent.robinhood.com"
PROTECTED_RESOURCE_METADATA = (
    f"{DISCOVERY_HOST}/.well-known/oauth-protected-resource/mcp/trading"
)
AUTH_SERVER_METADATA = f"{DISCOVERY_HOST}/.well-known/oauth-authorization-server"

KEYRING_SERVICE = "jarvis-robinhood-mcp"
CLIENT_KEY = "client_registration"
TOKEN_KEY = "oauth_tokens"

# Refresh this far before nominal expiry, so a long-running call cannot start
# with a token that dies mid-flight.
REFRESH_MARGIN = dt.timedelta(minutes=5)


class OAuthError(RuntimeError):
    """Authorization failed. Never carries a token or a code in its message."""


@dataclass(frozen=True)
class ServerMetadata:
    """Discovered authorization-server configuration."""

    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    registration_endpoint: str | None
    scopes_supported: tuple[str, ...] = ()
    grant_types_supported: tuple[str, ...] = ()
    code_challenge_methods_supported: tuple[str, ...] = ()

    @property
    def supports_refresh(self) -> bool:
        return "refresh_token" in self.grant_types_supported

    @property
    def supports_pkce(self) -> bool:
        return "S256" in self.code_challenge_methods_supported

    @classmethod
    def fetch(cls, url: str = AUTH_SERVER_METADATA, timeout: float = 30.0) -> ServerMetadata:
        response = httpx.get(url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        required = ("authorization_endpoint", "token_endpoint")
        missing = [k for k in required if not payload.get(k)]
        if missing:
            raise OAuthError(
                f"authorization server metadata is missing {', '.join(missing)}"
            )
        return cls(
            issuer=payload.get("issuer", ""),
            authorization_endpoint=payload["authorization_endpoint"],
            token_endpoint=payload["token_endpoint"],
            registration_endpoint=payload.get("registration_endpoint"),
            scopes_supported=tuple(payload.get("scopes_supported", ())),
            grant_types_supported=tuple(payload.get("grant_types_supported", ())),
            code_challenge_methods_supported=tuple(
                payload.get("code_challenge_methods_supported", ())
            ),
        )


@dataclass(frozen=True)
class ClientRegistration:
    client_id: str
    redirect_uri: str
    registered_at: dt.datetime

    def to_json(self) -> str:
        return json.dumps(
            {
                "client_id": self.client_id,
                "redirect_uri": self.redirect_uri,
                "registered_at": self.registered_at.isoformat(),
            }
        )

    @classmethod
    def from_json(cls, blob: str) -> ClientRegistration:
        data = json.loads(blob)
        return cls(
            client_id=data["client_id"],
            redirect_uri=data["redirect_uri"],
            registered_at=dt.datetime.fromisoformat(data["registered_at"]),
        )


@dataclass(frozen=True)
class TokenSet:
    """Bearer credentials. Never logged, never printed, never serialised to disk
    outside the keyring."""

    access_token: str
    refresh_token: str | None
    expires_at: dt.datetime | None
    token_type: str = "Bearer"
    scope: str = ""

    def is_expired(self, now: dt.datetime | None = None) -> bool:
        if self.expires_at is None:
            return False
        return (now or utc_now()) >= (self.expires_at - REFRESH_MARGIN)

    @property
    def authorization_header(self) -> str:
        return f"{self.token_type} {self.access_token}"

    def to_json(self) -> str:
        return json.dumps(
            {
                "access_token": self.access_token,
                "refresh_token": self.refresh_token,
                "expires_at": self.expires_at.isoformat() if self.expires_at else None,
                "token_type": self.token_type,
                "scope": self.scope,
            }
        )

    @classmethod
    def from_json(cls, blob: str) -> TokenSet:
        data = json.loads(blob)
        expires = data.get("expires_at")
        return cls(
            access_token=data["access_token"],
            refresh_token=data.get("refresh_token"),
            expires_at=dt.datetime.fromisoformat(expires) if expires else None,
            token_type=data.get("token_type", "Bearer"),
            scope=data.get("scope", ""),
        )

    @classmethod
    def from_response(cls, payload: dict[str, Any]) -> TokenSet:
        if not payload.get("access_token"):
            raise OAuthError("token response contained no access_token")
        expires_in = payload.get("expires_in")
        expires_at = (
            utc_now() + dt.timedelta(seconds=int(expires_in)) if expires_in else None
        )
        return cls(
            access_token=payload["access_token"],
            refresh_token=payload.get("refresh_token"),
            expires_at=expires_at,
            token_type=payload.get("token_type", "Bearer"),
            scope=payload.get("scope", ""),
        )

    def __repr__(self) -> str:  # pragma: no cover - defensive
        state = "expired" if self.is_expired() else "valid"
        return f"TokenSet(<redacted>, {state}, refreshable={self.refresh_token is not None})"

    __str__ = __repr__


class TokenStore:
    """Keyring-backed credential storage.

    The OS keyring is used rather than a dotfile because these are bearer
    credentials for a live brokerage account. A file in the repo is one careless
    `git add -A` away from being published; the Windows Credential Manager is
    not.

    **Values are chunked**, because the Windows Credential Manager rejects a
    blob beyond roughly 1,280 characters with a bare
    `(1783, 'CredWrite', 'The stub received bad data.')`. Robinhood's tokens are
    JWTs and exceed that comfortably, so a naive single write fails at exactly
    the moment authorization otherwise succeeded -- the browser reports success
    while nothing reaches the vault. Measured on this machine: 1,024 characters
    writes, 2,000 does not.
    """

    # Well inside the observed limit, leaving room for UTF-16 expansion.
    CHUNK_SIZE = 900

    def __init__(self, service: str = KEYRING_SERVICE) -> None:
        self.service = service

    # -- chunked values ----------------------------------------------------

    def _set_chunked(self, key: str, value: str) -> None:
        ring = self._keyring()
        chunks = [
            value[i : i + self.CHUNK_SIZE]
            for i in range(0, len(value), self.CHUNK_SIZE)
        ] or [""]
        # Write the parts before the count, so a crash midway leaves a count
        # that is absent rather than one that promises parts which do not exist.
        for index, chunk in enumerate(chunks):
            ring.set_password(self.service, f"{key}.{index}", chunk)
        ring.set_password(self.service, f"{key}.count", str(len(chunks)))

    def _get_chunked(self, key: str) -> str | None:
        ring = self._keyring()
        count_raw = ring.get_password(self.service, f"{key}.count")
        if count_raw is None:
            # Fall back to a pre-chunking single value.
            return ring.get_password(self.service, key)
        try:
            count = int(count_raw)
        except ValueError:
            return None
        parts: list[str] = []
        for index in range(count):
            part = ring.get_password(self.service, f"{key}.{index}")
            if part is None:
                # A partial write is not a usable credential.
                return None
            parts.append(part)
        return "".join(parts)

    def _delete_chunked(self, key: str) -> None:
        ring = self._keyring()
        count_raw = ring.get_password(self.service, f"{key}.count")
        count = int(count_raw) if count_raw and count_raw.isdigit() else 0
        for index in range(count):
            with contextlib.suppress(Exception):
                ring.delete_password(self.service, f"{key}.{index}")
        for name in (f"{key}.count", key):
            with contextlib.suppress(Exception):
                ring.delete_password(self.service, name)

    def _keyring(self):
        try:
            import keyring
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise OAuthError(
                "the `keyring` package is required to store broker credentials"
            ) from exc
        return keyring

    def save_tokens(self, tokens: TokenSet) -> None:
        self._set_chunked(TOKEN_KEY, tokens.to_json())
        # Read back before reporting success. A credential store that accepted
        # a write and cannot return it is worse than one that refused, because
        # the caller believes it is authorized.
        if self.load_tokens() is None:
            raise OAuthError(
                "tokens were written to the OS keyring but could not be read "
                "back; authorization has not been stored"
            )

    def load_tokens(self) -> TokenSet | None:
        blob = self._get_chunked(TOKEN_KEY)
        if not blob:
            return None
        try:
            return TokenSet.from_json(blob)
        except (ValueError, KeyError):
            return None

    def delete_tokens(self) -> None:
        # Absence is the desired end state, so a "not found" is success.
        self._delete_chunked(TOKEN_KEY)

    def save_client(self, registration: ClientRegistration) -> None:
        self._set_chunked(CLIENT_KEY, registration.to_json())

    def load_client(self) -> ClientRegistration | None:
        blob = self._get_chunked(CLIENT_KEY)
        if not blob:
            return None
        try:
            return ClientRegistration.from_json(blob)
        except (ValueError, KeyError):
            return None


def generate_pkce() -> tuple[str, str]:
    """Return (verifier, S256 challenge)."""
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(64)).decode().rstrip("=")
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).decode().rstrip("=")
    return verifier, challenge


class _CallbackHandler(http.server.BaseHTTPRequestHandler):
    """Single-shot handler that captures the authorization code."""

    result: dict[str, str] = {}

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)
        type(self).result = {k: v[0] for k, v in params.items()}

        ok = "code" in type(self).result
        body = (
            b"<html><body style='font-family:system-ui;padding:3rem'>"
            b"<h2>JARVIS is authorized.</h2>"
            b"<p>You can close this tab and return to the terminal.</p>"
            b"</body></html>"
            if ok
            else b"<html><body style='font-family:system-ui;padding:3rem'>"
            b"<h2>Authorization failed.</h2>"
            b"<p>Return to the terminal for details.</p></body></html>"
        )
        self.send_response(200 if ok else 400)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        """Silence the default logger: the request line contains the auth code."""


class RobinhoodOAuthClient:
    """Registers, authorizes, and refreshes the JARVIS MCP client."""

    def __init__(
        self,
        store: TokenStore | None = None,
        metadata: ServerMetadata | None = None,
        *,
        callback_port: int = 8765,
        client_name: str = "JARVIS",
    ) -> None:
        self.store = store or TokenStore()
        self._metadata = metadata
        self.callback_port = callback_port
        self.client_name = client_name

    @property
    def redirect_uri(self) -> str:
        # 127.0.0.1, never 0.0.0.0: the code must not be reachable off-host.
        return f"http://127.0.0.1:{self.callback_port}/callback"

    @property
    def metadata(self) -> ServerMetadata:
        if self._metadata is None:
            self._metadata = ServerMetadata.fetch()
        return self._metadata

    # -- registration ------------------------------------------------------

    def register(self, *, force: bool = False) -> ClientRegistration:
        """Register JARVIS as an OAuth client, or reuse a stored registration."""
        if not force:
            existing = self.store.load_client()
            if existing and existing.redirect_uri == self.redirect_uri:
                return existing

        endpoint = self.metadata.registration_endpoint
        if not endpoint:
            raise OAuthError(
                "server does not advertise dynamic client registration; a "
                "client_id must be provisioned manually"
            )

        response = httpx.post(
            endpoint,
            json={
                "client_name": self.client_name,
                "redirect_uris": [self.redirect_uri],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
            timeout=30.0,
        )
        if response.status_code >= 400:
            raise OAuthError(
                f"client registration failed with HTTP {response.status_code}"
            )
        payload = response.json()
        client_id = payload.get("client_id")
        if not client_id:
            raise OAuthError("registration response contained no client_id")

        registration = ClientRegistration(
            client_id=client_id,
            redirect_uri=self.redirect_uri,
            registered_at=utc_now(),
        )
        self.store.save_client(registration)
        return registration

    # -- authorization -----------------------------------------------------

    def build_authorization_url(
        self, registration: ClientRegistration, challenge: str, state: str
    ) -> str:
        params = {
            "response_type": "code",
            "client_id": registration.client_id,
            "redirect_uri": registration.redirect_uri,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state,
            # RFC 8707: binds the issued token to this MCP server specifically,
            # so a token leaked from here cannot be replayed against another
            # resource on the same authorization server.
            "resource": MCP_RESOURCE,
        }
        if self.metadata.scopes_supported:
            params["scope"] = " ".join(self.metadata.scopes_supported)
        return f"{self.metadata.authorization_endpoint}?{urllib.parse.urlencode(params)}"

    def authorize(self, *, timeout: float = 300.0, open_browser: bool = True) -> TokenSet:
        """Run the one-time browser authorization and store the result."""
        registration = self.register()
        verifier, challenge = generate_pkce()
        state = secrets.token_urlsafe(32)
        url = self.build_authorization_url(registration, challenge, state)

        _CallbackHandler.result = {}
        server = http.server.HTTPServer(("127.0.0.1", self.callback_port), _CallbackHandler)
        server.timeout = 1.0

        def serve_until_answered() -> None:
            """Keep serving until the redirect actually arrives.

            Handling a single request is not enough: browsers routinely fetch
            /favicon.ico, and prefetchers may probe the callback. Any of those
            would consume the one request and leave the real redirect
            unanswered, which looks to the operator like a silent hang.
            """
            deadline = utc_now() + dt.timedelta(seconds=timeout)
            while utc_now() < deadline:
                server.handle_request()
                answer = _CallbackHandler.result
                if "code" in answer or "error" in answer:
                    return

        thread = threading.Thread(target=serve_until_answered, daemon=True)
        thread.start()

        print("Opening your browser to authorize JARVIS with Robinhood.")
        print("If it does not open, paste this URL:\n")
        print(f"  {url}\n")
        if open_browser:
            webbrowser.open(url)

        thread.join(timeout=timeout)
        server.server_close()

        result = _CallbackHandler.result
        if not result:
            raise OAuthError("timed out waiting for the authorization redirect")
        if "error" in result:
            raise OAuthError(f"authorization denied: {result.get('error')}")
        if result.get("state") != state:
            # A mismatched state means the response is not ours.
            raise OAuthError("state mismatch on the authorization response")
        code = result.get("code")
        if not code:
            raise OAuthError("authorization response contained no code")

        tokens = self._exchange_code(registration, code, verifier)
        self.store.save_tokens(tokens)
        return tokens

    @staticmethod
    def _describe_oauth_error(response: httpx.Response) -> str:
        """Extract the OAuth error code from a failed token response.

        `error` and `error_description` are defined by RFC 6749 as diagnostic
        strings, not credentials, so surfacing them is safe and is the only way
        an operator can tell `invalid_grant` from `invalid_client`. The raw body
        is never echoed, since it is not guaranteed to contain only those.
        """
        try:
            payload = response.json()
        except ValueError:
            return f"HTTP {response.status_code}"
        code = payload.get("error")
        detail = payload.get("error_description") or payload.get("detail")
        if code and detail:
            return f"HTTP {response.status_code}: {code} - {detail}"
        if code:
            return f"HTTP {response.status_code}: {code}"
        if detail:
            return f"HTTP {response.status_code}: {detail}"
        return f"HTTP {response.status_code}"

    def _exchange_code(
        self, registration: ClientRegistration, code: str, verifier: str
    ) -> TokenSet:
        base = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": registration.redirect_uri,
            "client_id": registration.client_id,
            "code_verifier": verifier,
        }
        headers = {"Content-Type": "application/x-www-form-urlencoded"}

        # `resource` (RFC 8707) is the correct thing to send and binds the token
        # to this MCP server. Not every authorization server accepts unknown
        # form fields, though, and a rejected extra parameter is indistinguishable
        # from a rejected grant at this layer -- so on a 4xx, try once more
        # without it before concluding the authorization itself failed.
        attempts = [
            {**base, "resource": MCP_RESOURCE},
            base,
        ]
        last_error = ""
        for params in attempts:
            response = httpx.post(
                self.metadata.token_endpoint,
                data=params,
                headers=headers,
                timeout=30.0,
            )
            if response.status_code < 400:
                return TokenSet.from_response(response.json())
            last_error = self._describe_oauth_error(response)
            if response.status_code not in (400, 422):
                break

        raise OAuthError(f"token exchange failed ({last_error})")

    # -- refresh -----------------------------------------------------------

    def refresh(self, tokens: TokenSet) -> TokenSet:
        """Exchange a refresh token for a new access token."""
        if not tokens.refresh_token:
            raise OAuthError(
                "no refresh token stored; re-run `jarvis broker authorize`"
            )
        registration = self.store.load_client()
        if registration is None:
            raise OAuthError("no client registration stored")

        response = httpx.post(
            self.metadata.token_endpoint,
            data={
                "grant_type": "refresh_token",
                "refresh_token": tokens.refresh_token,
                "client_id": registration.client_id,
                "resource": MCP_RESOURCE,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=30.0,
        )
        if response.status_code >= 400:
            raise OAuthError(
                f"token refresh failed with HTTP {response.status_code}; "
                "re-authorization may be required"
            )
        refreshed = TokenSet.from_response(response.json())
        # Some servers omit the refresh token on renewal; keep the old one so
        # the session does not silently become unrenewable.
        if refreshed.refresh_token is None:
            refreshed = TokenSet(
                access_token=refreshed.access_token,
                refresh_token=tokens.refresh_token,
                expires_at=refreshed.expires_at,
                token_type=refreshed.token_type,
                scope=refreshed.scope,
            )
        self.store.save_tokens(refreshed)
        return refreshed

    def current_tokens(self, *, auto_refresh: bool = True) -> TokenSet | None:
        """Return usable tokens, refreshing if they are near expiry."""
        tokens = self.store.load_tokens()
        if tokens is None:
            return None
        if auto_refresh and tokens.is_expired():
            return self.refresh(tokens)
        return tokens

    def status(self) -> dict[str, Any]:
        """Authorization state, safe to print. Contains no credential material."""
        registration = self.store.load_client()
        tokens = self.store.load_tokens()
        return {
            "registered": registration is not None,
            "client_id_present": bool(registration and registration.client_id),
            "redirect_uri": self.redirect_uri,
            "authorized": tokens is not None,
            "token_expired": tokens.is_expired() if tokens else None,
            "refreshable": bool(tokens and tokens.refresh_token),
            "expires_at": (
                tokens.expires_at.isoformat() if tokens and tokens.expires_at else None
            ),
        }
