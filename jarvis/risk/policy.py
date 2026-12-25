"""Loading and guarding the hard risk policy.

The policy is frozen once loaded. The only mutation the API permits is
`tighten()`, which accepts a change only when every altered field moves in the
restrictive direction. There is deliberately no `loosen()`: raising a hard limit
requires the operator to edit `config/risk_policy.yaml` and restart, which
leaves a diff in git and cannot be done by a strategy, a model, or an LLM
mid-session.
"""

from __future__ import annotations

import hashlib
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from jarvis.core.enums import MarketSession

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "risk_policy.yaml"


class RiskPolicyViolation(RuntimeError):
    """An attempt to weaken the risk envelope from inside the system."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PerTradeLimits(_Frozen):
    max_risk_pct: Decimal = Decimal("0.01")
    min_position_notional_usd: Decimal = Decimal("25")
    max_position_pct: Decimal = Decimal("0.15")
    min_expected_edge_bps: Decimal = Decimal("15")
    min_reward_risk_ratio: Decimal = Decimal("1.5")


class PortfolioLimits(_Frozen):
    max_open_positions: int = 8
    max_gross_exposure_pct: Decimal = Decimal("0.95")
    max_net_exposure_pct: Decimal = Decimal("0.95")
    max_sector_pct: Decimal = Decimal("0.35")
    max_industry_pct: Decimal = Decimal("0.25")
    max_correlation_cluster_pct: Decimal = Decimal("0.40")
    correlation_cluster_threshold: Decimal = Decimal("0.75")
    max_portfolio_beta: Decimal = Decimal("1.30")
    max_leveraged_etf_pct: Decimal = Decimal("0.10")
    min_cash_pct: Decimal = Decimal("0.05")


class LossLimits(_Frozen):
    max_daily_loss_pct: Decimal = Decimal("0.03")
    max_weekly_loss_pct: Decimal = Decimal("0.06")
    max_drawdown_pct: Decimal = Decimal("0.15")
    max_consecutive_losses: int = 5


class LiquidityLimits(_Frozen):
    max_spread_bps: Decimal = Decimal("50")
    max_pct_of_avg_dollar_volume: Decimal = Decimal("0.01")
    min_avg_dollar_volume_usd: Decimal = Decimal("5000000")
    min_price_usd: Decimal = Decimal("3")
    depth_band_pct: Decimal = Decimal("0.005")


class FreshnessLimits(_Frozen):
    max_quote_age_seconds: int = 15
    max_portfolio_age_seconds: int = 120
    max_regime_age_seconds: int = 3600
    max_clock_drift_seconds: int = 30


class BrokerLimits(_Frozen):
    allow_short_selling: bool = False
    allow_options: bool = False
    allow_crypto: bool = False
    pdt_enabled: bool = True
    pdt_equity_threshold_usd: Decimal = Decimal("25000")
    max_day_trades_per_5_business_days: int = 3
    require_whole_shares_when_stop_required: bool = True
    extended_hours_limit_orders_only: bool = True


class SessionPolicy(_Frozen):
    allow_entries: tuple[MarketSession, ...] = (MarketSession.REGULAR,)
    allow_exits: tuple[MarketSession, ...] = (
        MarketSession.REGULAR,
        MarketSession.PRE_MARKET,
        MarketSession.AFTER_HOURS,
    )
    no_entry_first_minutes: int = 5
    no_entry_last_minutes: int = 10


class EventPolicy(_Frozen):
    block_entry_hours_before_earnings: int = 24
    block_on_unverified_high_severity: bool = True
    # An hours-based window is an intraday construct and, measured against the
    # live calendar, the 24h rule refuses 0.0% of the liquid universe on an
    # ordinary day. On a 2-20 day hold the question is not whether the report
    # is close but whether it lands inside the holding period.
    block_earnings_inside_holding_period: bool = True
    # A cap, so a malformed or absurd horizon cannot silently blacklist the
    # whole universe. 20 days is the top of the documented swing range.
    max_earnings_horizon_days: int = 20


class CostModel(_Frozen):
    commission_per_trade_usd: Decimal = Decimal("0")
    regulatory_fee_sell_bps: Decimal = Decimal("2.5")
    slippage_spread_fraction: Decimal = Decimal("0.5")
    extended_hours_slippage_bps: Decimal = Decimal("25")
    impact_coefficient: Decimal = Decimal("0.10")

    def estimate_cost_bps(
        self,
        *,
        spread_bps: Decimal | None,
        notional: Decimal,
        avg_dollar_volume: Decimal | None,
        is_sell: bool,
        extended_hours: bool = False,
    ) -> Decimal:
        """Round-trip-agnostic per-side cost estimate, in basis points.

        Pessimistic by construction. Every component here is a cost a backtest
        can silently omit, and omitting them is how a strategy with no edge
        looks profitable on paper.
        """
        cost = Decimal("0")
        if spread_bps is not None:
            cost += spread_bps * self.slippage_spread_fraction
        if is_sell:
            cost += self.regulatory_fee_sell_bps
        if extended_hours:
            cost += self.extended_hours_slippage_bps
        if avg_dollar_volume and avg_dollar_volume > 0:
            participation = notional / avg_dollar_volume
            cost += self.impact_coefficient * participation * Decimal("10000")
        if notional > 0 and self.commission_per_trade_usd > 0:
            cost += (self.commission_per_trade_usd / notional) * Decimal("10000")
        return cost


class KillSwitchPolicy(_Frozen):
    cancel_open_entry_orders: bool = True
    cancel_protective_orders: bool = False
    liquidate_positions: bool = False
    continue_monitoring: bool = True


class RiskPolicy(_Frozen):
    """The complete hard risk envelope."""

    version: int = 1
    last_modified_by: str = "operator"
    notes: str = ""
    per_trade: PerTradeLimits = Field(default_factory=PerTradeLimits)
    portfolio: PortfolioLimits = Field(default_factory=PortfolioLimits)
    loss_limits: LossLimits = Field(default_factory=LossLimits)
    liquidity: LiquidityLimits = Field(default_factory=LiquidityLimits)
    freshness: FreshnessLimits = Field(default_factory=FreshnessLimits)
    broker: BrokerLimits = Field(default_factory=BrokerLimits)
    sessions: SessionPolicy = Field(default_factory=SessionPolicy)
    events: EventPolicy = Field(default_factory=EventPolicy)
    costs: CostModel = Field(default_factory=CostModel)
    kill_switch: KillSwitchPolicy = Field(default_factory=KillSwitchPolicy)

    # ---- loading ---------------------------------------------------------

    @classmethod
    def load(cls, path: Path | str | None = None) -> RiskPolicy:
        p = Path(path) if path else DEFAULT_POLICY_PATH
        if not p.exists():
            raise FileNotFoundError(
                f"risk policy not found at {p}. JARVIS refuses to run without an "
                "explicit risk envelope."
            )
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)

    def checksum(self) -> str:
        """Stable fingerprint, recorded on every order for the audit trail."""
        blob = self.model_dump_json()
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    # ---- guarded mutation -------------------------------------------------

    # Fields where a LOWER number is more restrictive. Everything else in the
    # policy is treated as "higher is more restrictive" (e.g. minimum edge).
    _LOWER_IS_TIGHTER = frozenset(
        {
            "max_risk_pct",
            "max_position_pct",
            "max_open_positions",
            "max_gross_exposure_pct",
            "max_net_exposure_pct",
            "max_sector_pct",
            "max_industry_pct",
            "max_correlation_cluster_pct",
            "max_portfolio_beta",
            "max_leveraged_etf_pct",
            "max_daily_loss_pct",
            "max_weekly_loss_pct",
            "max_drawdown_pct",
            "max_consecutive_losses",
            "max_spread_bps",
            "max_pct_of_avg_dollar_volume",
            "max_quote_age_seconds",
            "max_portfolio_age_seconds",
            "max_regime_age_seconds",
            "max_clock_drift_seconds",
            "max_day_trades_per_5_business_days",
        }
    )

    def tighten(self, section: str, **changes: Any) -> RiskPolicy:
        """Return a stricter policy, refusing any change that loosens a limit."""
        current = getattr(self, section, None)
        if current is None or not isinstance(current, BaseModel):
            raise RiskPolicyViolation(f"unknown risk policy section {section!r}")

        for field, new_value in changes.items():
            if not hasattr(current, field):
                raise RiskPolicyViolation(
                    f"unknown field {section}.{field} in risk policy"
                )
            old_value = getattr(current, field)
            if isinstance(old_value, bool) or not isinstance(
                old_value, (int, float, Decimal)
            ):
                raise RiskPolicyViolation(
                    f"{section}.{field} is not a numeric limit and cannot be "
                    "tightened at runtime"
                )
            new_dec, old_dec = Decimal(str(new_value)), Decimal(str(old_value))
            lower_is_tighter = field in self._LOWER_IS_TIGHTER
            loosening = (
                new_dec > old_dec if lower_is_tighter else new_dec < old_dec
            )
            if loosening:
                raise RiskPolicyViolation(
                    f"refusing to loosen {section}.{field} from {old_value} to "
                    f"{new_value}. Hard limits may only be raised by the operator "
                    "editing config/risk_policy.yaml."
                )

        updated_section = current.model_copy(update=changes)
        return self.model_copy(update={section: updated_section})


# ---- paper overlay ----------------------------------------------------------

DEFAULT_PAPER_OVERLAY_PATH = DEFAULT_POLICY_PATH.with_name("risk_policy_paper.yaml")

#: The only fields a paper overlay may change. Each loosening here is one the
#: operator has accepted for simulated money only; every other limit, breaker
#: and stop rule stays exactly as config/risk_policy.yaml sets it.
PAPER_OVERRIDABLE: frozenset[tuple[str, str]] = frozenset({
    ("per_trade", "min_expected_edge_bps"),
})


def load_paper_policy(
    path: Path | str | None = None, *, overlay: Path | str | None = None,
) -> tuple[RiskPolicy, dict[str, Decimal]]:
    """The hard policy, with the operator's paper-only overrides applied.

    For the paper runner only: nothing on a live order path may call this.
    The overlay is a file the operator writes by hand (it is never created by
    code), may name only fields in `PAPER_OVERRIDABLE`, and must give each a
    finite non-negative number. Anything else refuses to load rather than
    being ignored, because a typo that silently fell back would hide which
    envelope the paper book ran under. Returns the policy and the overrides
    applied, so the caller can print them.
    """
    base = RiskPolicy.load(path)
    p = Path(overlay) if overlay else DEFAULT_PAPER_OVERLAY_PATH
    if not p.exists():
        return base, {}
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise RiskPolicyViolation(f"{p.name}: expected sections of fields")
    applied: dict[str, Decimal] = {}
    updates: dict[str, BaseModel] = {}
    for section, fields in raw.items():
        if not isinstance(fields, dict):
            raise RiskPolicyViolation(f"{p.name}: {section} must hold fields")
        changes: dict[str, Decimal] = {}
        for field, value in fields.items():
            if (section, field) not in PAPER_OVERRIDABLE:
                raise RiskPolicyViolation(
                    f"{p.name}: {section}.{field} may not be overridden for paper"
                )
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                raise RiskPolicyViolation(f"{p.name}: {section}.{field} must be a number")
            try:
                number = Decimal(str(value))
            except ArithmeticError as exc:
                raise RiskPolicyViolation(f"{p.name}: {section}.{field} must be a number") from exc
            if not number.is_finite() or number < 0:
                raise RiskPolicyViolation(
                    f"{p.name}: {section}.{field} must be a finite number >= 0"
                )
            changes[field] = number
            applied[f"{section}.{field}"] = number
        updates[section] = getattr(base, section).model_copy(update=changes)
    return base.model_copy(update=updates), applied
