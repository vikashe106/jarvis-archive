"""Configuration and secret handling.

Secrets are `SecretStr`, so an accidental log line, traceback, or f-string
prints `**********` rather than a live API token. `redact()` exists for the
cases where a value must be shown at all -- health checks, debugging -- and it
never emits more than a fingerprint.

The autonomy settings in here are the master operational authorizations
described in sections 2 and 3 of the mandate. They default to off, and nothing
inside JARVIS may write to them: not a strategy, not a model, not an LLM. They
change only when the operator edits `.env` and restarts.
"""

from __future__ import annotations

import hashlib
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from jarvis.core.enums import TradingMode

REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = REPO_ROOT / ".env"

# Every secret-bearing setting. The redaction test asserts that none of these
# values can appear in a log record.
SECRET_FIELDS = (
    "tiingo_api_token",
    "fred_api_key",
    "finnhub_api_key",
    "marketaux_api_token",
    "webull_app_key",
    "webull_app_secret",
    "webull_paper_app_key",
    "webull_paper_app_secret",
    "massive_api_key",
    "fmp_api_key",
    "alphavantage_api_key",
    "twelvedata_api_key",
    "alpaca_api_key",
    "alpaca_api_secret",
    "alpaca_paper_api_key",
    "alpaca_paper_api_secret",
    "alpaca_paper_control_api_key",
    "alpaca_paper_control_api_secret",
    "eulerpool_api_key",
    "eodhd_api_key",
    "apex_smtp_password",
    # The ntfy topic name IS the credential: anyone holding it can both read the
    # alerts and publish to the channel. It is not a password, and it is exactly
    # as sensitive as one.
    "apex_ntfy_topic",
)


def redact(value: str | SecretStr | None, *, keep: int = 0) -> str:
    """Render a secret safe to log.

    Returns a short stable fingerprint so two runs can be compared ("is it the
    same token?") without the token ever being written down.
    """
    if value is None:
        return "<unset>"
    raw = value.get_secret_value() if isinstance(value, SecretStr) else value
    if not raw:
        return "<empty>"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    tail = raw[-keep:] if keep and len(raw) > keep else ""
    return f"<set:{digest}{'…' + tail if tail else ''}>"


class Settings(BaseSettings):
    """All JARVIS configuration, loaded from environment and `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---- provider credentials -------------------------------------------
    tiingo_api_token: SecretStr | None = None
    fred_api_key: SecretStr | None = None
    finnhub_api_key: SecretStr | None = None
    marketaux_api_token: SecretStr | None = None
    sec_user_agent: str | None = None

    # Webull OpenAPI. BOTH halves are secrets: the app key identifies the
    # application and the secret signs every request (HMAC-SHA256), so the pair
    # together is the credential and neither belongs in a log line.
    #
    # These are the OpenAPI credentials from developer.webull.com, which are NOT
    # the same thing as a market-data subscription bought inside the Webull app
    # or desktop platform. Webull states that plainly and a 403 on a bars call
    # is what an in-app subscription looks like from here.
    webull_app_key: SecretStr | None = None
    webull_app_secret: SecretStr | None = None
    #: Which Webull regional endpoint to sign against.
    webull_region: str = "us"

    # Webull PAPER trading. A separate pair on purpose, never a fallback to the
    # pair above: those keys reach real-money accounts, and a paper runner that
    # could borrow them is one typo away from trading real money. The paper
    # broker refuses to start unless the account these reach is a paper one.
    webull_paper_app_key: SecretStr | None = None
    webull_paper_app_secret: SecretStr | None = None
    #: Optional API host override, for the case where Webull serves paper
    #: accounts from a different endpoint than production. Empty = SDK default.
    webull_paper_endpoint: str | None = None
    #: On a sandbox host, which account class to trade. Exactly one must exist.
    webull_paper_account_class: str = "INDIVIDUAL_CASH"

    # Alpaca PAPER trading (jarvis/providers/broker/alpaca_paper.py). One key
    # pair per paper account, because each Alpaca paper account has its own
    # keys and the timing experiment needs two books that never mix: the
    # "alert" sleeve (enters soon after a signal) and the "control" sleeve
    # (same signals, entry time randomised). Never a fallback to the
    # ALPACA_API_* data pair below. The broker only ever talks to Alpaca's
    # paper host, which is a constant in code, not a setting.
    alpaca_paper_api_key: SecretStr | None = None
    alpaca_paper_api_secret: SecretStr | None = None
    alpaca_paper_control_api_key: SecretStr | None = None
    alpaca_paper_control_api_secret: SecretStr | None = None

    # ---- stacked FREE tiers (jarvis/providers/free_stack.py) ------------
    # Different providers, each on its own free plan, each metered to its own
    # published limit. None of these can trade.
    massive_api_key: SecretStr | None = None
    fmp_api_key: SecretStr | None = None
    alphavantage_api_key: SecretStr | None = None
    twelvedata_api_key: SecretStr | None = None
    alpaca_api_key: SecretStr | None = None
    alpaca_api_secret: SecretStr | None = None
    eulerpool_api_key: SecretStr | None = None

    # ---- EODHD (PAID): daily history incl. ~60k delisted US listings ------
    # jarvis/providers/market/eodhd.py; also the first bar source in free_stack.
    eodhd_api_key: SecretStr | None = None

    # ---- APEX scan notifications ----------------------------------------
    #
    # These live here rather than being read from os.environ by notify.py, and
    # the difference is not cosmetic. `.env` is loaded by pydantic into this
    # object; it is NOT exported into the process environment. A module reading
    # os.environ directly sees nothing, so the scan would have run every thirty
    # minutes reporting "no channels configured" while .env was fully set --
    # silent, indefinitely, and indistinguishable from a deliberate quiet mode.
    apex_ntfy_topic: SecretStr | None = None
    apex_ntfy_server: str = "https://ntfy.sh"
    apex_email_to: str | None = None
    apex_email_from: str | None = None
    apex_smtp_host: str = "smtp.gmail.com"
    apex_smtp_port: int = 587
    apex_smtp_password: SecretStr | None = None

    # ---- autonomy and capital controls ----------------------------------
    autonomous_trading_enabled: bool = Field(
        default=False,
        description=(
            "Master authorization for real-money autonomous execution. "
            "Never enable by default, and never set it from code."
        ),
    )
    live_capital_limit_usd: Decimal | None = Field(
        default=None,
        description=(
            "Hard ceiling on capital JARVIS may deploy. Unset means zero, "
            "never unlimited."
        ),
    )
    robinhood_account_number: str | None = Field(
        default=None,
        description="The single agentic-enabled Robinhood account JARVIS may trade.",
    )

    # ---- operational ------------------------------------------------------
    jarvis_env: str = "development"
    log_level: str = "INFO"
    jarvis_timezone: str = "America/New_York"
    data_dir: Path = REPO_ROOT / "data"
    log_dir: Path = REPO_ROOT / "logs"
    config_dir: Path = REPO_ROOT / "config"

    @field_validator("live_capital_limit_usd", mode="before")
    @classmethod
    def _blank_is_none(cls, v: object) -> object:
        """An empty env var means unset, which means zero capital."""
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        if isinstance(v, str):
            try:
                return Decimal(v.strip())
            except InvalidOperation as exc:
                raise ValueError(
                    f"LIVE_CAPITAL_LIMIT_USD must be a number, got {v!r}"
                ) from exc
        return v

    @field_validator("live_capital_limit_usd")
    @classmethod
    def _non_negative(cls, v: Decimal | None) -> Decimal | None:
        if v is not None and v < 0:
            raise ValueError(f"LIVE_CAPITAL_LIMIT_USD cannot be negative, got {v}")
        return v

    @field_validator("sec_user_agent")
    @classmethod
    def _sec_ua_shape(cls, v: str | None) -> str | None:
        """SEC fair-access requires a contactable identity, not a browser string."""
        if v is None or not v.strip():
            return None
        v = v.strip()
        if "@" not in v:
            raise ValueError(
                "SEC_USER_AGENT must identify you and include a contact email, "
                'e.g. "Jane Doe jane@example.com" (SEC fair access policy)'
            )
        return v

    # ---- derived safety state -------------------------------------------

    @property
    def effective_capital_limit(self) -> Decimal:
        """The capital ceiling, with unset treated as zero."""
        return self.live_capital_limit_usd or Decimal("0")

    @property
    def trading_mode(self) -> TradingMode:
        """Resolve the master operating mode.

        Autonomy requires three independent things to line up: the operator
        flag, a positive capital limit, and a nominated account. Any one missing
        drops the whole system to shadow. This is why "the software compiles"
        can never imply "it is trading".
        """
        if not self.autonomous_trading_enabled:
            return TradingMode.SHADOW
        if self.effective_capital_limit <= Decimal("0"):
            return TradingMode.SHADOW
        if not self.robinhood_account_number:
            return TradingMode.SHADOW
        return TradingMode.LIVE

    @property
    def is_live_trading(self) -> bool:
        return self.trading_mode is TradingMode.LIVE

    def autonomy_blockers(self) -> tuple[str, ...]:
        """Human-readable reasons live trading is not active."""
        blockers: list[str] = []
        if not self.autonomous_trading_enabled:
            blockers.append("AUTONOMOUS_TRADING_ENABLED is false")
        if self.effective_capital_limit <= Decimal("0"):
            blockers.append("LIVE_CAPITAL_LIMIT_USD is unset or zero")
        if not self.robinhood_account_number:
            blockers.append("ROBINHOOD_ACCOUNT_NUMBER is unset")
        return tuple(blockers)

    def configured_providers(self) -> dict[str, bool]:
        """Which providers have credentials present (not whether they work)."""
        return {
            "tiingo": self.tiingo_api_token is not None,
            "fred": self.fred_api_key is not None,
            "finnhub": self.finnhub_api_key is not None,
            "marketaux": self.marketaux_api_token is not None,
            # Both halves, and NON-EMPTY: the .env template ships these as bare
            # keys with no value, and `SecretStr("")` is not None. Testing for
            # presence alone reported an unfilled template as configured.
            "webull": bool(
                self.webull_app_key
                and self.webull_app_key.get_secret_value()
                and self.webull_app_secret
                and self.webull_app_secret.get_secret_value()
            ),
            "webull_paper": bool(
                self.webull_paper_app_key
                and self.webull_paper_app_key.get_secret_value()
                and self.webull_paper_app_secret
                and self.webull_paper_app_secret.get_secret_value()
            ),
            "sec_edgar": bool(self.sec_user_agent),
            "gdelt": True,  # no credential required
        }

    def safe_summary(self) -> dict[str, object]:
        """A dict safe to log, print, or screenshot."""
        return {
            "env": self.jarvis_env,
            "trading_mode": str(self.trading_mode),
            "autonomous_trading_enabled": self.autonomous_trading_enabled,
            "live_capital_limit_usd": str(self.effective_capital_limit),
            "robinhood_account": (
                f"****{self.robinhood_account_number[-4:]}"
                if self.robinhood_account_number
                else "<unset>"
            ),
            "tiingo_api_token": redact(self.tiingo_api_token),
            "fred_api_key": redact(self.fred_api_key),
            "finnhub_api_key": redact(self.finnhub_api_key),
            "marketaux_api_token": redact(self.marketaux_api_token),
            "webull_app_key": redact(self.webull_app_key),
            "webull_app_secret": redact(self.webull_app_secret),
            "webull_paper_app_key": redact(self.webull_paper_app_key),
            "webull_paper_app_secret": redact(self.webull_paper_app_secret),
            "alpaca_paper_api_key": redact(self.alpaca_paper_api_key),
            "alpaca_paper_control_api_key": redact(self.alpaca_paper_control_api_key),
            "sec_user_agent": self.sec_user_agent or "<unset>",
            "autonomy_blockers": list(self.autonomy_blockers()),
        }

    def __repr__(self) -> str:  # pragma: no cover - defensive
        return f"Settings({self.safe_summary()})"

    __str__ = __repr__


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()


def reload_settings() -> Settings:
    """Drop the cache. Used by tests and by the CLI after an operator edit."""
    get_settings.cache_clear()
    return get_settings()
