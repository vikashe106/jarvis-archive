"""Strategy definitions, lifecycle, and promotion criteria.

A strategy's identity is frozen at a version. Any material change -- a
parameter, a feature, a universe, an exit rule -- creates a new version with its
own research record. This is what stops a live strategy from quietly acquiring a
different historical track record than the one it was approved on.

Promotion to APPROVED_LIVE is deliberately hard to reach and easy to lose. A
profitable backtest is the entry ticket to shadow trading, not to capital.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from jarvis.core.clock import ensure_aware, utc_now
from jarvis.core.enums import RegimeLabel, StrategyState

ZERO = Decimal("0")

# Transitions the registry will accept. Anything else is a bug or an attempt to
# shortcut validation, and is rejected.
ALLOWED_TRANSITIONS: dict[StrategyState, frozenset[StrategyState]] = {
    StrategyState.IDEA: frozenset({StrategyState.RESEARCH, StrategyState.REJECTED}),
    StrategyState.RESEARCH: frozenset(
        {StrategyState.SHADOW, StrategyState.REJECTED, StrategyState.IDEA}
    ),
    StrategyState.REJECTED: frozenset({StrategyState.RESEARCH}),
    StrategyState.SHADOW: frozenset(
        {StrategyState.APPROVED_LIVE, StrategyState.REJECTED, StrategyState.RESEARCH}
    ),
    StrategyState.APPROVED_LIVE: frozenset(
        {StrategyState.PAUSED, StrategyState.RETIRED}
    ),
    StrategyState.PAUSED: frozenset(
        {StrategyState.APPROVED_LIVE, StrategyState.RETIRED, StrategyState.RESEARCH}
    ),
    StrategyState.RETIRED: frozenset({StrategyState.RESEARCH}),
}

# Transitions JARVIS may perform on its own. Everything else needs a human.
# Note the asymmetry: JARVIS can always take risk away, never grant it.
AUTONOMOUS_TRANSITIONS: frozenset[tuple[StrategyState, StrategyState]] = frozenset(
    {
        (StrategyState.APPROVED_LIVE, StrategyState.PAUSED),
        (StrategyState.SHADOW, StrategyState.RESEARCH),
    }
)


class StrategyTransitionError(RuntimeError):
    """An illegal or unauthorised strategy state change."""


class PerformanceRecord(BaseModel):
    """Results over one evaluation window. Always net of costs."""

    model_config = ConfigDict(frozen=True)

    window: str  # train | validation | frozen_test | shadow | live
    start: dt.date | None = None
    end: dt.date | None = None
    trades: int = 0
    net_expectancy_bps: Decimal | None = None
    sharpe: Decimal | None = None
    sortino: Decimal | None = None
    calmar: Decimal | None = None
    max_drawdown: Decimal | None = None
    win_rate: Decimal | None = None
    profit_factor: Decimal | None = None
    alpha_vs_benchmark: Decimal | None = None
    benchmark: str = "SPY"
    turnover: Decimal | None = None
    avg_holding_period: dt.timedelta | None = None
    deflated_sharpe: Decimal | None = None
    pbo: Decimal | None = None
    confidence_interval_low: Decimal | None = None
    confidence_interval_high: Decimal | None = None
    notes: str = ""


class PromotionCriteria(BaseModel):
    """The bar a strategy must clear before it may touch real capital."""

    model_config = ConfigDict(frozen=True)

    min_trades_oos: int = 50
    min_net_expectancy_bps: Decimal = Decimal("5")
    min_sharpe_oos: Decimal = Decimal("0.7")
    min_deflated_sharpe: Decimal = Decimal("0.5")
    max_pbo: Decimal = Decimal("0.5")
    max_drawdown: Decimal = Decimal("0.25")
    min_alpha_vs_benchmark_bps: Decimal = Decimal("0")
    min_shadow_days: int = 20
    min_shadow_trades: int = 10
    require_regime_robustness: bool = True
    require_parameter_stability: bool = True
    require_positive_ci_low: bool = True

    def evaluate(
        self,
        frozen_test: PerformanceRecord | None,
        shadow: PerformanceRecord | None,
        *,
        regime_robust: bool = False,
        parameter_stable: bool = False,
        shadow_days: int = 0,
    ) -> tuple[bool, tuple[str, ...]]:
        """Return (eligible, failures). Missing evidence is a failure, not a pass."""
        failures: list[str] = []

        if frozen_test is None:
            failures.append("no frozen out-of-sample test result")
        else:
            f = frozen_test
            if f.trades < self.min_trades_oos:
                failures.append(
                    f"OOS trades {f.trades} < required {self.min_trades_oos}"
                )
            if f.net_expectancy_bps is None:
                failures.append("OOS net expectancy not measured")
            elif f.net_expectancy_bps < self.min_net_expectancy_bps:
                failures.append(
                    f"OOS net expectancy {f.net_expectancy_bps}bps < "
                    f"{self.min_net_expectancy_bps}bps"
                )
            if f.sharpe is None or f.sharpe < self.min_sharpe_oos:
                failures.append(f"OOS Sharpe {f.sharpe} < {self.min_sharpe_oos}")
            if f.deflated_sharpe is None:
                failures.append("deflated Sharpe not computed (multiple-testing risk)")
            elif f.deflated_sharpe < self.min_deflated_sharpe:
                failures.append(
                    f"deflated Sharpe {f.deflated_sharpe} < {self.min_deflated_sharpe}"
                )
            if f.pbo is not None and f.pbo > self.max_pbo:
                failures.append(f"probability of backtest overfitting {f.pbo} > {self.max_pbo}")
            if f.max_drawdown is not None and abs(f.max_drawdown) > self.max_drawdown:
                failures.append(
                    f"OOS max drawdown {abs(f.max_drawdown)} > {self.max_drawdown}"
                )
            if (
                f.alpha_vs_benchmark is not None
                and f.alpha_vs_benchmark < self.min_alpha_vs_benchmark_bps
            ):
                failures.append(
                    f"no benchmark-relative benefit vs {f.benchmark} "
                    f"({f.alpha_vs_benchmark}bps)"
                )
            if self.require_positive_ci_low:
                if f.confidence_interval_low is None:
                    failures.append("no bootstrap confidence interval")
                elif f.confidence_interval_low <= ZERO:
                    failures.append(
                        f"lower confidence bound {f.confidence_interval_low} "
                        "does not exclude zero edge"
                    )

        if shadow is None:
            failures.append("no shadow-trading record")
        else:
            if shadow.trades < self.min_shadow_trades:
                failures.append(
                    f"shadow trades {shadow.trades} < {self.min_shadow_trades}"
                )
            if shadow.net_expectancy_bps is not None and shadow.net_expectancy_bps < ZERO:
                failures.append(
                    f"shadow net expectancy negative ({shadow.net_expectancy_bps}bps)"
                )
        if shadow_days < self.min_shadow_days:
            failures.append(f"shadow period {shadow_days}d < {self.min_shadow_days}d")

        if self.require_regime_robustness and not regime_robust:
            failures.append("regime robustness not demonstrated")
        if self.require_parameter_stability and not parameter_stable:
            failures.append("parameter stability not demonstrated")

        return (not failures, tuple(failures))


class StrategyDefinition(BaseModel):
    """A frozen, versioned strategy specification."""

    model_config = ConfigDict(frozen=True)

    strategy_id: str
    version: str
    name: str
    description: str = ""
    state: StrategyState = StrategyState.IDEA
    hypothesis: str = ""

    universe: tuple[str, ...] = ()
    universe_rule: str = ""
    features: tuple[str, ...] = ()
    parameters: dict[str, Any] = Field(default_factory=dict)
    holding_horizon: dt.timedelta | None = None
    permitted_regimes: tuple[RegimeLabel, ...] = ()
    permitted_sessions: tuple[str, ...] = ("regular",)

    # Capital the operator has allocated. Independent of, and additional to,
    # the global LIVE_CAPITAL_LIMIT_USD.
    capital_limit_usd: Decimal = ZERO
    max_positions: int = 0
    max_position_pct: Decimal = ZERO
    risk_per_trade_pct: Decimal = ZERO

    model_version: str | None = None
    created_at: dt.datetime = Field(default_factory=utc_now)
    approved_by: str | None = None
    approved_at: dt.datetime | None = None
    git_commit: str | None = None

    train: PerformanceRecord | None = None
    validation: PerformanceRecord | None = None
    frozen_test: PerformanceRecord | None = None
    shadow: PerformanceRecord | None = None
    live: PerformanceRecord | None = None

    @field_validator("created_at", "approved_at")
    @classmethod
    def _aware(cls, v: dt.datetime | None) -> dt.datetime | None:
        return None if v is None else ensure_aware(v)

    @property
    def key(self) -> str:
        return f"{self.strategy_id}@{self.version}"

    @property
    def is_live(self) -> bool:
        return self.state is StrategyState.APPROVED_LIVE

    @property
    def may_send_orders(self) -> bool:
        """Only an approved strategy with allocated capital may trade."""
        return self.is_live and self.capital_limit_usd > ZERO

    def identity_hash(self) -> str:
        """Hash of the fields that define behaviour.

        If this changes, the strategy is a different strategy and may not
        inherit the approved version's track record or its capital.
        """
        material = {
            "strategy_id": self.strategy_id,
            "universe": sorted(self.universe),
            "universe_rule": self.universe_rule,
            "features": sorted(self.features),
            "parameters": self.parameters,
            "holding_horizon": (
                self.holding_horizon.total_seconds() if self.holding_horizon else None
            ),
            "permitted_regimes": sorted(str(r) for r in self.permitted_regimes),
            "permitted_sessions": sorted(self.permitted_sessions),
            "model_version": self.model_version,
        }
        blob = json.dumps(material, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def permits_regime(self, label: RegimeLabel) -> bool:
        """Empty permitted_regimes means no regime restriction was declared."""
        return not self.permitted_regimes or label in self.permitted_regimes

    def transition_to(
        self, new_state: StrategyState, *, actor: str = "system"
    ) -> StrategyDefinition:
        """Move to a new lifecycle state, enforcing the allowed graph.

        `actor="system"` restricts JARVIS to the risk-reducing transitions. Any
        promotion requires `actor="human"`, which the CLI only supplies on an
        explicit operator command.
        """
        allowed = ALLOWED_TRANSITIONS.get(self.state, frozenset())
        if new_state not in allowed:
            raise StrategyTransitionError(
                f"{self.key}: illegal transition {self.state} -> {new_state}; "
                f"allowed: {sorted(str(s) for s in allowed) or 'none'}"
            )
        if actor != "human" and (self.state, new_state) not in AUTONOMOUS_TRANSITIONS:
            raise StrategyTransitionError(
                f"{self.key}: transition {self.state} -> {new_state} requires a "
                "human operator; JARVIS may only pause or demote autonomously"
            )
        update: dict[str, Any] = {"state": new_state}
        if new_state is StrategyState.APPROVED_LIVE:
            update["approved_at"] = utc_now()
            update["approved_by"] = actor
        return self.model_copy(update=update)

    def evaluate_promotion(
        self,
        criteria: PromotionCriteria,
        *,
        regime_robust: bool = False,
        parameter_stable: bool = False,
        shadow_days: int = 0,
    ) -> tuple[bool, tuple[str, ...]]:
        return criteria.evaluate(
            self.frozen_test,
            self.shadow,
            regime_robust=regime_robust,
            parameter_stable=parameter_stable,
            shadow_days=shadow_days,
        )
