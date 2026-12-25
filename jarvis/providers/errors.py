"""Provider error taxonomy.

Callers branch on these, so the distinctions are behavioural rather than
cosmetic: `retryable` decides whether a backoff loop should try again, and
auth failures are never retryable because retrying a rejected credential just
burns quota and can trigger a lockout.

No error message here ever interpolates a URL or a credential. Several
providers authenticate by query parameter, so a URL in an exception string is a
token in a log file.
"""

from __future__ import annotations

from jarvis.core.enums import Provider


class ProviderError(RuntimeError):
    """Base class for all provider failures."""

    retryable: bool = True

    def __init__(self, provider: Provider, detail: str, *, retryable: bool | None = None):
        self.provider = provider
        self.detail = detail
        if retryable is not None:
            self.retryable = retryable
        super().__init__(f"[{provider}] {detail}")


class ProviderTransportError(ProviderError):
    """Network-level failure: DNS, TLS, timeout, connection reset."""


class ProviderBadResponse(ProviderError):
    """Provider answered, but not with something usable."""


class ProviderAuthFailed(ProviderError):
    """Credential missing, expired, or rejected."""

    retryable = False


class ProviderRateLimited(ProviderError):
    """Provider refused for rate-limit reasons."""

    def __init__(self, provider: Provider, retry_after: str | float | None = None):
        self.retry_after = retry_after
        suffix = f"; retry after {retry_after}" if retry_after else ""
        super().__init__(provider, f"rate limited{suffix}")


class ProviderUnavailableError(ProviderError):
    """Reachable but not serving useful data (outage, maintenance, empty feed)."""
