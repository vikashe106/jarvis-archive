"""Enumerations shared across JARVIS.

These are deliberately explicit strings so that they survive JSON round-trips
into the audit log, the research ledger, and the dashboard without a mapping
table.
"""

from __future__ import annotations

from enum import StrEnum

__all__ = ["StrEnum"]

# `enum.StrEnum` (Python 3.11+) gives members that are real strings and format
# as their value, which is what keeps these enums round-tripping cleanly through
# JSON into the audit log, the research ledger, and the dashboard.


class MarketSession(StrEnum):
    """US equity trading sessions, per Robinhood's published session clock."""

    PRE_MARKET = "pre_market"       # 07:00 - 09:30 ET
    REGULAR = "regular"             # 09:30 - 16:00 ET
    AFTER_HOURS = "after_hours"     # 16:00 - 20:00 ET
    OVERNIGHT = "overnight"         # 20:00 - 07:00 ET
    CLOSED = "closed"               # weekends and full market holidays


class AssetClass(StrEnum):
    EQUITY = "equity"
    ETF = "etf"
    INDEX = "index"
    CRYPTO = "crypto"
    OPTION = "option"
    CASH = "cash"


class DataType(StrEnum):
    """What a piece of data *is*, used to select a freshness policy."""

    QUOTE = "quote"
    PRICE_BOOK = "price_book"
    BAR_INTRADAY = "bar_intraday"
    BAR_DAILY = "bar_daily"
    PORTFOLIO = "portfolio"
    POSITION = "position"
    ORDER = "order"
    NEWS = "news"
    FILING = "filing"
    FUNDAMENTAL = "fundamental"
    EARNINGS = "earnings"
    ESTIMATE = "estimate"
    MACRO = "macro"
    GEOPOLITICAL = "geopolitical"
    TRADABILITY = "tradability"
    ALTERNATIVE = "alternative"


class Provider(StrEnum):
    ROBINHOOD = "robinhood"
    TIINGO = "tiingo"
    FRED = "fred"
    FINNHUB = "finnhub"
    MARKETAUX = "marketaux"
    SEC_EDGAR = "sec_edgar"
    GDELT = "gdelt"
    WEBULL = "webull"
    ALPACA = "alpaca"
    EODHD = "eodhd"
    INTERNAL = "internal"


class QualityFlag(StrEnum):
    """Defects detected on ingest. Presence of any flag is decision-relevant."""

    OK = "ok"
    STALE = "stale"
    INTERPOLATED = "interpolated"
    MISSING_FIELD = "missing_field"
    DELAYED = "delayed"
    WIDE_SPREAD = "wide_spread"
    CROSSED_BOOK = "crossed_book"
    ZERO_VOLUME = "zero_volume"
    HALTED = "halted"
    NOT_TRADED_TODAY = "not_traded_today"
    PROVIDER_DISAGREEMENT = "provider_disagreement"
    SUSPECT_OUTLIER = "suspect_outlier"
    UNADJUSTED = "unadjusted"
    REVISED_VINTAGE = "revised_vintage"   # macro data that is NOT point-in-time


class RegimeLabel(StrEnum):
    STRONG_RISK_ON = "strong_risk_on"
    RISK_ON = "risk_on"
    NEUTRAL = "neutral"
    CHOPPY = "choppy"
    RISK_OFF = "risk_off"
    CRISIS = "crisis"
    UNKNOWN = "unknown"


class StrategyState(StrEnum):
    """Lifecycle of a strategy. Only APPROVED_LIVE may send real orders."""

    IDEA = "IDEA"
    RESEARCH = "RESEARCH"
    REJECTED = "REJECTED"
    SHADOW = "SHADOW"
    APPROVED_LIVE = "APPROVED_LIVE"
    PAUSED = "PAUSED"
    RETIRED = "RETIRED"


class SignalDirection(StrEnum):
    LONG = "long"
    EXIT = "exit"
    REDUCE = "reduce"
    HEDGE = "hedge"
    FLAT = "flat"


class OrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class OrderType(StrEnum):
    """Order types the Robinhood agentic MCP surface actually accepts."""

    MARKET = "market"
    LIMIT = "limit"
    STOP_MARKET = "stop_market"
    STOP_LIMIT = "stop_limit"


class TimeInForce(StrEnum):
    GFD = "gfd"
    GTC = "gtc"


class OrderState(StrEnum):
    NEW = "new"
    QUEUED = "queued"
    UNCONFIRMED = "unconfirmed"
    CONFIRMED = "confirmed"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    FAILED = "failed"
    VOIDED = "voided"

    @property
    def is_terminal(self) -> bool:
        return self in {
            OrderState.FILLED,
            OrderState.CANCELLED,
            OrderState.REJECTED,
            OrderState.FAILED,
            OrderState.VOIDED,
        }

    @property
    def is_open(self) -> bool:
        return not self.is_terminal


class EventType(StrEnum):
    """Normalised MarketEvent categories."""

    EARNINGS = "earnings"
    GUIDANCE = "guidance"
    MA = "m_and_a"
    EQUITY_ISSUANCE = "equity_issuance"
    DEBT_ISSUANCE = "debt_issuance"
    MATERIAL_AGREEMENT = "material_agreement"
    EXECUTIVE_CHANGE = "executive_change"
    INSIDER_TRANSACTION = "insider_transaction"
    OWNERSHIP_CHANGE = "ownership_change"
    INSTITUTIONAL_HOLDING = "institutional_holding"
    REGULATORY = "regulatory"
    LEGAL = "legal"
    PRODUCT = "product"
    CONTRACT_AWARD = "contract_award"
    PARTNERSHIP = "partnership"
    ANALYST_ACTION = "analyst_action"
    MACRO_RELEASE = "macro_release"
    CENTRAL_BANK = "central_bank"
    GEOPOLITICAL = "geopolitical"
    WAR = "war"
    SANCTIONS = "sanctions"
    TARIFF = "tariff"
    ENERGY_DISRUPTION = "energy_disruption"
    NATURAL_DISASTER = "natural_disaster"
    ELECTION = "election"
    CIVIL_UNREST = "civil_unrest"
    MARKET_STRUCTURE = "market_structure"
    OTHER = "other"
    UNCLASSIFIED = "unclassified"


class Severity(StrEnum):
    INFORMATIONAL = "informational"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class VerificationLevel(StrEnum):
    """How well corroborated an event is. Drives what action it may justify."""

    UNVERIFIED = "unverified"           # single low-reliability source
    SINGLE_SOURCE = "single_source"     # one credible source
    CORROBORATED = "corroborated"       # 2+ independent credible sources
    PRIMARY_CONFIRMED = "primary_confirmed"  # SEC / company / government source


class RiskVerdict(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"
    RESIZED = "resized"


class TradingMode(StrEnum):
    """Master operating mode of the execution engine."""

    DISABLED = "disabled"     # no order construction at all
    SHADOW = "shadow"         # full pipeline, simulated fills, no broker writes
    LIVE = "live"             # real orders, requires explicit human enablement


class CircuitBreakerReason(StrEnum):
    STALE_QUOTE = "stale_quote"
    STALE_PORTFOLIO = "stale_portfolio"
    UNCERTAIN_BUYING_POWER = "uncertain_buying_power"
    RECONCILIATION_FAILED = "reconciliation_failed"
    REPEATED_API_FAILURE = "repeated_api_failure"
    DUPLICATE_ORDER_DETECTED = "duplicate_order_detected"
    ABNORMAL_SPREAD = "abnormal_spread"
    LIQUIDITY_COLLAPSE = "liquidity_collapse"
    MARKET_HALT = "market_halt"
    DAILY_LOSS_LIMIT = "daily_loss_limit"
    WEEKLY_LOSS_LIMIT = "weekly_loss_limit"
    DRAWDOWN_LIMIT = "drawdown_limit"
    STRATEGY_HEALTH_FAILURE = "strategy_health_failure"
    MODEL_INPUT_DRIFT = "model_input_drift"
    UNVERIFIED_MAJOR_NEWS = "unverified_major_news"
    STATE_INTEGRITY_UNCERTAIN = "state_integrity_uncertain"
    MANUAL_KILL_SWITCH = "manual_kill_switch"
    CAPITAL_LIMIT_UNCONFIGURED = "capital_limit_unconfigured"
    CLOCK_DRIFT = "clock_drift"
    PDT_LIMIT = "pdt_limit"
