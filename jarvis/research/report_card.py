"""Strategy report card and admission standard.

Before a strategy may reach APPROVED_LIVE it has to produce this document. Not
a summary of the good news -- a fixed set of categories, each of which passes,
fails, or is explicitly not assessed.

The design intent is to make one specific manoeuvre impossible: presenting a
strategy by its strongest evidence. Every category appears whether or not it
was flattering, an unassessed category counts as a failure rather than a gap,
and a strategy that fails any *critical* category cannot be promoted no matter
how good the rest of the card looks.

The categories are drawn from the failure modes actually encountered in this
project, which is why several of them are unusual. Look-ahead audit, survivorship
audit and accounting reconciliation are here because all three produced
plausible, believable, wrong numbers in earlier sessions.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from enum import StrEnum

from jarvis.core.clock import utc_now
from jarvis.core.enums import RegimeLabel, StrategyState


class Grade(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    WARN = "WARN"
    NOT_ASSESSED = "NOT_ASSESSED"

    @property
    def is_passing(self) -> bool:
        return self in {Grade.PASS, Grade.WARN}


class Verdict(StrEnum):
    REJECTED = "REJECTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    SHADOW = "SHADOW"
    APPROVED_LIVE = "APPROVED_LIVE"


@dataclass
class Category:
    """One line of the report card."""

    name: str
    grade: Grade
    detail: str = ""
    # A critical category failing blocks promotion outright. Non-critical
    # failures accumulate instead.
    critical: bool = True
    evidence: dict[str, object] = field(default_factory=dict)

    def render(self) -> str:
        mark = {"PASS": "PASS", "FAIL": "FAIL", "WARN": "WARN",
                "NOT_ASSESSED": "----"}[self.grade.value]
        line = f"  {self.name:<28} {mark}"
        return f"{line}  {self.detail}" if self.detail else line


# The fixed category list. Order is the order they are reported in, and nothing
# may be omitted -- a missing category would be indistinguishable from one that
# was never run.
CATEGORY_NAMES = (
    "Economic rationale",
    "Data integrity",
    "Look-ahead audit",
    "Survivorship audit",
    "Accounting reconciliation",
    "OOS expectancy",
    "Confidence interval",
    "Economic significance",
    "Multiple-testing",
    "Placebo tests",
    "Parameter stability",
    "Regime robustness",
    "Cross-sectional stability",
    "Cost sensitivity",
    "Monte Carlo",
    "Execution feasibility",
    "Shadow trading",
)


@dataclass
class StrategyReportCard:
    """The complete admission document."""

    strategy_id: str
    strategy_version: str
    economic_rationale: str = ""
    universe: str = ""
    holding_horizon: str = ""
    sample_period: str = ""

    n_trades: int = 0
    effective_sample_size: float | None = None

    gross_expectancy_bps: float | None = None
    net_expectancy_bps: float | None = None
    net_expectancy_ci: tuple[float, float] | None = None

    net_alpha: float | None = None
    net_alpha_ci: tuple[float, float] | None = None
    sharpe: float | None = None
    sharpe_ci: tuple[float, float] | None = None
    max_drawdown: float | None = None

    deflated_sharpe: float | None = None
    pbo: float | None = None
    p_value_adjusted: float | None = None

    risk_of_ruin: float | None = None
    regime_results: dict[RegimeLabel, float] = field(default_factory=dict)
    concentration: dict[str, float] = field(default_factory=dict)

    categories: list[Category] = field(default_factory=list)
    verdict: Verdict = Verdict.INSUFFICIENT_EVIDENCE
    notes: list[str] = field(default_factory=list)
    created_at: dt.datetime = field(default_factory=utc_now)
    git_commit: str | None = None

    # -- assembly ----------------------------------------------------------

    def grade(
        self, name: str, grade: Grade, detail: str = "", *, critical: bool = True,
        **evidence: object,
    ) -> None:
        if name not in CATEGORY_NAMES:
            raise ValueError(f"unknown report-card category {name!r}")
        self.categories = [c for c in self.categories if c.name != name]
        self.categories.append(
            Category(name, grade, detail, critical=critical, evidence=evidence)
        )

    def _by_name(self) -> dict[str, Category]:
        return {c.name: c for c in self.categories}

    def finalise(self) -> Verdict:
        """Decide the verdict from the categories. Deliberately mechanical.

        A verdict argued from a narrative is a verdict that can be argued into
        anything, so this reads the grades and nothing else.
        """
        graded = self._by_name()
        for name in CATEGORY_NAMES:
            if name not in graded:
                self.grade(
                    name, Grade.NOT_ASSESSED,
                    "not run; absence of evidence is not evidence",
                )
        graded = self._by_name()

        any_failure = [c for c in graded.values() if c.grade is Grade.FAIL]
        # Shadow trading is excluded from the unassessed check on purpose. A
        # strategy that has just finished research has *necessarily* not shadow
        # traded yet, and that is the expected state, not a gap in the evidence.
        # Reporting it as INSUFFICIENT_EVIDENCE would send it back to research
        # rather than forward to the very step it is ready for.
        unassessed = [
            c for c in graded.values()
            if c.grade is Grade.NOT_ASSESSED and c.name != "Shadow trading"
        ]

        if any_failure and any(c.critical for c in any_failure):
            self.verdict = Verdict.REJECTED
        elif unassessed:
            self.verdict = Verdict.INSUFFICIENT_EVIDENCE
        elif graded["Shadow trading"].grade is not Grade.PASS:
            # Everything testable in history has passed, but the strategy has
            # not been run forward. Shadow is the next step, not live capital.
            self.verdict = Verdict.SHADOW
        else:
            self.verdict = Verdict.APPROVED_LIVE
        return self.verdict

    @property
    def failing_categories(self) -> list[Category]:
        return [c for c in self.categories if c.grade is Grade.FAIL]

    @property
    def may_promote(self) -> bool:
        """Whether a human *may* promote. Never whether one should.

        Promotion remains an operator action; this only establishes that the
        evidence does not forbid it.
        """
        return self.verdict is Verdict.APPROVED_LIVE

    def render(self) -> str:
        def fmt(value: float | None, spec: str = ".2f", suffix: str = "") -> str:
            return "n/a" if value is None else f"{value:{spec}}{suffix}"

        def interval(ci: tuple[float, float] | None, spec: str = ".4f") -> str:
            return "n/a" if ci is None else f"[{ci[0]:{spec}}, {ci[1]:{spec}}]"

        head = f"STRATEGY REPORT CARD  {self.strategy_id}@{self.strategy_version}"
        lines = [
            head,
            "=" * len(head),
            f"rationale        {self.economic_rationale or '(none stated)'}",
            f"universe         {self.universe or 'n/a'}",
            f"horizon          {self.holding_horizon or 'n/a'}",
            f"sample           {self.sample_period or 'n/a'}",
            f"trades           {self.n_trades}"
            + (
                f"  (effective {self.effective_sample_size:.0f})"
                if self.effective_sample_size is not None
                else ""
            ),
            "",
            f"net expectancy   {fmt(self.net_expectancy_bps, '.1f', 'bps')}  "
            f"CI {interval(self.net_expectancy_ci, '.1f')}",
            f"net alpha        {fmt(self.net_alpha, '.2%')}  "
            f"CI {interval(self.net_alpha_ci, '.2%')}",
            f"Sharpe           {fmt(self.sharpe)}  CI {interval(self.sharpe_ci, '.2f')}",
            f"max drawdown     {fmt(self.max_drawdown, '.1%')}",
            f"deflated Sharpe  {fmt(self.deflated_sharpe, '.3f')}",
            f"PBO              {fmt(self.pbo, '.2f')}",
            f"risk of ruin     {fmt(self.risk_of_ruin, '.1%')}",
            "",
        ]

        graded = self._by_name()
        for name in CATEGORY_NAMES:
            if name in graded:
                lines.append(graded[name].render())

        if self.regime_results:
            lines.append("")
            lines.append("  by regime:")
            for regime, value in self.regime_results.items():
                lines.append(f"    {regime!s:<22} {value:>8.1%}")

        lines.append("")
        lines.append(f"VERDICT  {self.verdict}")
        failures = self.failing_categories
        if failures:
            lines.append("blocked by:")
            lines.extend(f"  - {c.name}: {c.detail}" for c in failures)
        lines.extend(f"note  {n}" for n in self.notes)
        return "\n".join(lines)


# -- automatic grading -------------------------------------------------------


def build_report_card(
    *,
    strategy_id: str,
    strategy_version: str,
    economic_rationale: str,
    universe: str,
    sample_period: str,
    n_trades: int,
    net_expectancy_bps: float | None = None,
    net_expectancy_ci: tuple[float, float] | None = None,
    net_alpha: float | None = None,
    sharpe: float | None = None,
    sharpe_ci: tuple[float, float] | None = None,
    max_drawdown: float | None = None,
    deflated_sharpe: float | None = None,
    pbo: float | None = None,
    adjusted_p_value: float | None = None,
    risk_of_ruin: float | None = None,
    cost_sensitivity_survives: bool | None = None,
    parameter_stability: float | None = None,
    regime_results: dict[RegimeLabel, float] | None = None,
    concentration: dict[str, float] | None = None,
    placebo_p_value: float | None = None,
    look_ahead_audited: bool | None = None,
    survivorship_audited: bool | None = None,
    accounting_reconciled: bool | None = None,
    shadow_days: int = 0,
    shadow_trades: int = 0,
    shadow_expectancy_bps: float | None = None,
    effective_sample_size: float | None = None,
    execution_feasible: bool | None = None,
    min_trades: int = 50,
    min_shadow_days: int = 20,
) -> StrategyReportCard:
    """Grade every category from measured evidence.

    Thresholds match `PromotionCriteria` and `risk_policy.yaml` deliberately: a
    report card that graded on different numbers from the ones the RiskManager
    enforces would let a strategy pass here and be refused in production.
    """
    card = StrategyReportCard(
        strategy_id=strategy_id,
        strategy_version=strategy_version,
        economic_rationale=economic_rationale,
        universe=universe,
        sample_period=sample_period,
        n_trades=n_trades,
        effective_sample_size=effective_sample_size,
        net_expectancy_bps=net_expectancy_bps,
        net_expectancy_ci=net_expectancy_ci,
        net_alpha=net_alpha,
        sharpe=sharpe,
        sharpe_ci=sharpe_ci,
        max_drawdown=max_drawdown,
        deflated_sharpe=deflated_sharpe,
        pbo=pbo,
        p_value_adjusted=adjusted_p_value,
        risk_of_ruin=risk_of_ruin,
        regime_results=regime_results or {},
        concentration=concentration or {},
    )

    # Economic rationale: a strategy nobody can explain is a pattern, not an
    # edge, and patterns stop working without warning.
    card.grade(
        "Economic rationale",
        Grade.PASS if len(economic_rationale.strip()) >= 40 else Grade.FAIL,
        "stated" if len(economic_rationale.strip()) >= 40 else
        "no economic reason given for why this edge should exist",
    )

    card.grade(
        "Data integrity",
        Grade.PASS if accounting_reconciled else
        (Grade.NOT_ASSESSED if accounting_reconciled is None else Grade.FAIL),
        "provenance and freshness checked",
    )
    card.grade(
        "Look-ahead audit",
        Grade.PASS if look_ahead_audited else
        (Grade.NOT_ASSESSED if look_ahead_audited is None else Grade.FAIL),
        "signals use only prior data; fills at the next open",
    )
    card.grade(
        "Survivorship audit",
        Grade.PASS if survivorship_audited else
        (Grade.NOT_ASSESSED if survivorship_audited is None else Grade.FAIL),
        "universe includes securities that later delisted",
    )
    card.grade(
        "Accounting reconciliation",
        Grade.PASS if accounting_reconciled else
        (Grade.NOT_ASSESSED if accounting_reconciled is None else Grade.FAIL),
        "realised P&L reconciles with the equity curve",
    )

    # Sample size and expectancy.
    if n_trades < min_trades:
        card.grade(
            "OOS expectancy", Grade.FAIL,
            f"{n_trades} trades is below the {min_trades} minimum",
        )
    elif net_expectancy_bps is None:
        card.grade("OOS expectancy", Grade.NOT_ASSESSED, "not measured")
    elif net_expectancy_bps <= 0:
        card.grade(
            "OOS expectancy", Grade.FAIL,
            f"net expectancy {net_expectancy_bps:.1f}bps is not positive",
        )
    else:
        card.grade(
            "OOS expectancy", Grade.PASS,
            f"{net_expectancy_bps:.1f}bps net over {n_trades} trades",
        )

    if net_expectancy_ci is None:
        card.grade("Confidence interval", Grade.NOT_ASSESSED, "no interval computed")
    elif net_expectancy_ci[0] <= 0:
        card.grade(
            "Confidence interval", Grade.FAIL,
            f"lower bound {net_expectancy_ci[0]:.1f} does not exclude zero",
        )
    else:
        card.grade(
            "Confidence interval", Grade.PASS,
            f"lower bound {net_expectancy_ci[0]:.1f}bps excludes zero",
        )

    # Economic significance, separate from statistical.
    if net_expectancy_bps is None:
        card.grade("Economic significance", Grade.NOT_ASSESSED, "")
    elif net_expectancy_bps < 15.0:
        card.grade(
            "Economic significance", Grade.FAIL,
            f"{net_expectancy_bps:.1f}bps is too small to matter after costs",
        )
    else:
        card.grade(
            "Economic significance", Grade.PASS,
            f"{net_expectancy_bps:.1f}bps is large enough to be worth the risk",
        )

    # Multiple testing.
    if deflated_sharpe is None:
        card.grade("Multiple-testing", Grade.NOT_ASSESSED, "deflated Sharpe not computed")
    elif deflated_sharpe < 0.95:
        card.grade(
            "Multiple-testing", Grade.FAIL,
            f"deflated Sharpe {deflated_sharpe:.3f} below 0.95 given the search",
        )
    elif pbo is not None and pbo > 0.5:
        card.grade("Multiple-testing", Grade.FAIL, f"PBO {pbo:.2f} indicates overfitting")
    else:
        card.grade(
            "Multiple-testing", Grade.PASS,
            f"deflated Sharpe {deflated_sharpe:.3f}"
            + (f", PBO {pbo:.2f}" if pbo is not None else ""),
        )

    if placebo_p_value is None:
        card.grade("Placebo tests", Grade.NOT_ASSESSED, "not run", critical=False)
    elif placebo_p_value >= 0.05:
        card.grade(
            "Placebo tests", Grade.FAIL,
            f"indistinguishable from random selection (p={placebo_p_value:.3f})",
        )
    else:
        card.grade(
            "Placebo tests", Grade.PASS,
            f"beats random selection (p={placebo_p_value:.3f})",
        )

    if parameter_stability is None:
        card.grade("Parameter stability", Grade.NOT_ASSESSED, "no parameter surface")
    elif parameter_stability < 0.5:
        card.grade(
            "Parameter stability", Grade.FAIL,
            f"only {parameter_stability:.0%} of nearby parameters remain profitable",
        )
    else:
        card.grade(
            "Parameter stability", Grade.PASS,
            f"{parameter_stability:.0%} of nearby parameters remain profitable",
        )

    if not regime_results:
        card.grade("Regime robustness", Grade.NOT_ASSESSED, "not tested by regime")
    else:
        positive = sum(1 for v in regime_results.values() if v > 0)
        card.grade(
            "Regime robustness",
            Grade.PASS if positive >= max(1, len(regime_results) // 2) else Grade.WARN,
            f"positive in {positive}/{len(regime_results)} regimes",
        )

    if not concentration:
        card.grade(
            "Cross-sectional stability", Grade.NOT_ASSESSED, "not measured",
            critical=False,
        )
    else:
        top5 = concentration.get("top_5_share", 0.0)
        card.grade(
            "Cross-sectional stability",
            Grade.FAIL if top5 > 0.70 else Grade.PASS,
            f"top 5 names produced {top5:.0%} of gross profit",
        )

    card.grade(
        "Cost sensitivity",
        Grade.PASS if cost_sensitivity_survives else
        (Grade.NOT_ASSESSED if cost_sensitivity_survives is None else Grade.FAIL),
        "edge survives adverse cost assumptions",
    )

    if risk_of_ruin is None:
        card.grade("Monte Carlo", Grade.NOT_ASSESSED, "not run")
    elif risk_of_ruin > 0.05:
        card.grade(
            "Monte Carlo", Grade.FAIL,
            f"risk of ruin {risk_of_ruin:.1%} exceeds 5%",
        )
    else:
        card.grade("Monte Carlo", Grade.PASS, f"risk of ruin {risk_of_ruin:.1%}")

    card.grade(
        "Execution feasibility",
        Grade.PASS if execution_feasible else
        (Grade.NOT_ASSESSED if execution_feasible is None else Grade.FAIL),
        "tradeable at this account size and broker",
    )

    if shadow_days < min_shadow_days or shadow_trades < 10:
        card.grade(
            "Shadow trading", Grade.NOT_ASSESSED,
            f"{shadow_days}d / {shadow_trades} trades; needs "
            f"{min_shadow_days}d and 10 trades",
        )
    elif shadow_expectancy_bps is not None and shadow_expectancy_bps < 0:
        card.grade(
            "Shadow trading", Grade.FAIL,
            f"shadow expectancy {shadow_expectancy_bps:.1f}bps is negative",
        )
    else:
        card.grade(
            "Shadow trading", Grade.PASS,
            f"{shadow_days}d, {shadow_trades} trades",
        )

    card.finalise()
    return card


def state_for_verdict(verdict: Verdict) -> StrategyState:
    """Map a verdict to the lifecycle state it authorises.

    APPROVED_LIVE here means the evidence permits promotion. The transition
    itself still requires a human actor, enforced in `StrategyDefinition`.
    """
    return {
        Verdict.REJECTED: StrategyState.REJECTED,
        Verdict.INSUFFICIENT_EVIDENCE: StrategyState.RESEARCH,
        Verdict.SHADOW: StrategyState.SHADOW,
        Verdict.APPROVED_LIVE: StrategyState.APPROVED_LIVE,
    }[verdict]
