"""The autonomous order pipeline and its gate ledger.

Section 6 of the JARVIS mandate defines a fixed chain of checks between a
strategy signal and a live order, and says no stage may be skipped. A comment
saying so is not enforcement. This module makes it structural: every stage
records its own verdict on a `GateLedger`, and the Execution Engine refuses to
submit unless the ledger shows every pre-submission stage explicitly passed.

The failure mode this defends against is not a developer deliberately skipping
a check. It is a refactor that reorders calls, an early return that silently
bypasses sizing, or a new code path that reaches the broker without going
through risk. Those are invisible in review and obvious to the ledger.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from jarvis.core.clock import utc_now
from jarvis.core.enums import StrEnum


class PipelineStage(StrEnum):
    """Ordered stages of the autonomous order pipeline."""

    STRATEGY_SIGNAL = "strategy_signal"
    DATA_FRESHNESS = "data_freshness"
    MARKET_REGIME = "market_regime"
    PORTFOLIO_STATE = "portfolio_state"
    POSITION_DUPLICATE = "position_duplicate"
    RISK_MANAGER = "risk_manager"
    POSITION_SIZING = "position_sizing"
    LIQUIDITY_SPREAD = "liquidity_spread"
    BROKER_REVIEW = "broker_review"
    REVIEW_WARNINGS = "review_warnings"
    FINAL_QUOTE = "final_quote"
    ORDER_SUBMISSION = "order_submission"
    ORDER_RECONCILIATION = "order_reconciliation"
    FILL_CONFIRMATION = "fill_confirmation"
    EXIT_PLAN = "exit_plan"
    JOURNAL = "journal"


# Canonical order. Index position defines "before" and "after".
PIPELINE_ORDER: tuple[PipelineStage, ...] = (
    PipelineStage.STRATEGY_SIGNAL,
    PipelineStage.DATA_FRESHNESS,
    PipelineStage.MARKET_REGIME,
    PipelineStage.PORTFOLIO_STATE,
    PipelineStage.POSITION_DUPLICATE,
    PipelineStage.RISK_MANAGER,
    PipelineStage.POSITION_SIZING,
    PipelineStage.LIQUIDITY_SPREAD,
    PipelineStage.BROKER_REVIEW,
    PipelineStage.REVIEW_WARNINGS,
    PipelineStage.FINAL_QUOTE,
    PipelineStage.ORDER_SUBMISSION,
    PipelineStage.ORDER_RECONCILIATION,
    PipelineStage.FILL_CONFIRMATION,
    PipelineStage.EXIT_PLAN,
    PipelineStage.JOURNAL,
)

# Everything that must have passed before a real order may be sent.
PRE_SUBMISSION_STAGES: tuple[PipelineStage, ...] = PIPELINE_ORDER[
    : PIPELINE_ORDER.index(PipelineStage.ORDER_SUBMISSION)
]


class PipelineViolation(RuntimeError):
    """Raised when the pipeline is bypassed, reordered, or left incomplete."""


class GateResult(BaseModel):
    """One stage's verdict."""

    model_config = ConfigDict(frozen=True)

    stage: PipelineStage
    passed: bool
    reason: str = ""
    detail: dict[str, Any] = Field(default_factory=dict)
    at: dt.datetime = Field(default_factory=utc_now)


class GateLedger(BaseModel):
    """Append-only record of which pipeline stages have run and their verdicts.

    Mutable by design -- it accumulates as the proposal moves down the chain --
    but entries are never removed or rewritten, so the journal shows the real
    decision path including the stage that rejected.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    proposal_id: str
    results: list[GateResult] = Field(default_factory=list)

    def record(
        self,
        stage: PipelineStage,
        passed: bool,
        reason: str = "",
        **detail: Any,
    ) -> GateResult:
        """Record a stage verdict, enforcing that stages run in order."""
        if self.has_run(stage):
            raise PipelineViolation(
                f"stage {stage} already recorded for proposal {self.proposal_id}; "
                "gates must not be re-run or overwritten"
            )
        expected_index = PIPELINE_ORDER.index(stage)
        for earlier in PIPELINE_ORDER[:expected_index]:
            if earlier in _REQUIRED_PREDECESSORS.get(stage, ()) and not self.has_run(
                earlier
            ):
                raise PipelineViolation(
                    f"cannot record {stage} before required predecessor {earlier} "
                    f"(proposal {self.proposal_id})"
                )
        result = GateResult(stage=stage, passed=passed, reason=reason, detail=detail)
        self.results.append(result)
        return result

    def has_run(self, stage: PipelineStage) -> bool:
        return any(r.stage is stage for r in self.results)

    def verdict(self, stage: PipelineStage) -> GateResult | None:
        for r in self.results:
            if r.stage is stage:
                return r
        return None

    def passed(self, stage: PipelineStage) -> bool:
        r = self.verdict(stage)
        return r is not None and r.passed

    @property
    def rejected_at(self) -> GateResult | None:
        """The first failing stage, which is the reason this proposal died."""
        for r in self.results:
            if not r.passed:
                return r
        return None

    @property
    def is_clean(self) -> bool:
        return self.rejected_at is None

    def missing_pre_submission_stages(self) -> tuple[PipelineStage, ...]:
        return tuple(s for s in PRE_SUBMISSION_STAGES if not self.passed(s))

    def assert_ready_for_submission(self) -> None:
        """Gate every real order must pass through.

        Raises rather than returning a bool: a caller that forgets to check a
        boolean gets an order; a caller that forgets to catch an exception gets
        a stack trace and no order. The safe default matters more here than
        ergonomics.
        """
        failed = self.rejected_at
        if failed is not None:
            raise PipelineViolation(
                f"proposal {self.proposal_id} was rejected at {failed.stage}: "
                f"{failed.reason}"
            )
        missing = self.missing_pre_submission_stages()
        if missing:
            raise PipelineViolation(
                f"proposal {self.proposal_id} cannot be submitted: stages not "
                f"passed: {', '.join(str(s) for s in missing)}"
            )


# Stages that genuinely cannot be evaluated without an earlier stage's output.
# Kept explicit rather than "all previous stages" so that a proposal rejected
# early can still record a later diagnostic stage in the journal.
_REQUIRED_PREDECESSORS: dict[PipelineStage, tuple[PipelineStage, ...]] = {
    PipelineStage.POSITION_SIZING: (
        PipelineStage.PORTFOLIO_STATE,
        PipelineStage.RISK_MANAGER,
    ),
    PipelineStage.BROKER_REVIEW: (PipelineStage.POSITION_SIZING,),
    PipelineStage.REVIEW_WARNINGS: (PipelineStage.BROKER_REVIEW,),
    PipelineStage.ORDER_SUBMISSION: (
        PipelineStage.RISK_MANAGER,
        PipelineStage.FINAL_QUOTE,
    ),
    PipelineStage.ORDER_RECONCILIATION: (PipelineStage.ORDER_SUBMISSION,),
    PipelineStage.FILL_CONFIRMATION: (PipelineStage.ORDER_RECONCILIATION,),
}
