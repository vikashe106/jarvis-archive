"""Confidence estimation from measurable components.

A language model asked for confidence will produce "87%" with complete
composure and no basis whatsoever. That number then propagates into sizing,
expected-value comparisons and the assurance layer, where it is treated as
though it means something.

So confidence here is *computed*, never asserted. Every component is something
observable about the decision -- sample size, interval width, data completeness,
provider agreement, regime similarity, calibration quality -- and the result
carries the components that produced it, so a low score can be traced to its
cause rather than argued with.

Two properties matter more than the exact weighting:

**It can refuse.** When the inputs do not support an estimate, the answer is
UNCALIBRATED rather than a number. A confident-sounding figure derived from
nothing is worse than an admission of ignorance, because only one of them stops
a trade.

**It is bounded by its weakest evidence, not its average.** A strategy with a
beautiful backtest and an uncalibrated model is not moderately trustworthy; the
uncalibrated model caps what the backtest can be worth.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from enum import StrEnum

from jarvis.core.clock import utc_now
from jarvis.core.enums import RegimeLabel


class ConfidenceGrade(StrEnum):
    """Coarse bands. Deliberately coarse: fine gradations imply precision the
    inputs cannot support."""

    HIGH = "HIGH"
    MODERATE = "MODERATE"
    LOW = "LOW"
    UNCALIBRATED = "UNCALIBRATED"

    @property
    def permits_entry(self) -> bool:
        return self in {ConfidenceGrade.HIGH, ConfidenceGrade.MODERATE}


@dataclass(frozen=True)
class ConfidenceComponent:
    """One measurable input to the estimate."""

    name: str
    score: float  # 0..1
    weight: float
    detail: str = ""
    is_capping: bool = False  # a hard ceiling, not merely a weighted term

    @property
    def contribution(self) -> float:
        return self.score * self.weight


@dataclass
class ConfidenceEstimate:
    """A confidence figure with its provenance and its uncertainty."""

    grade: ConfidenceGrade
    point_estimate: float | None
    lower_bound: float | None
    upper_bound: float | None
    calibration_method: str
    sample_size: int
    effective_sample_size: float | None
    model_version: str | None
    regime: RegimeLabel
    data_quality: float
    components: list[ConfidenceComponent] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    computed_at: dt.datetime = field(default_factory=utc_now)

    @property
    def is_usable(self) -> bool:
        return self.grade.permits_entry and self.point_estimate is not None

    @property
    def width(self) -> float | None:
        if self.lower_bound is None or self.upper_bound is None:
            return None
        return self.upper_bound - self.lower_bound

    def limiting_component(self) -> ConfidenceComponent | None:
        """The weakest input. What to fix to raise confidence honestly."""
        if not self.components:
            return None
        return min(self.components, key=lambda c: c.score)

    def render(self) -> str:
        if self.point_estimate is None:
            head = f"confidence: {self.grade.value}"
        else:
            interval = (
                f" [{self.lower_bound:.2f}, {self.upper_bound:.2f}]"
                if self.width is not None
                else ""
            )
            head = (
                f"confidence: {self.point_estimate:.2f}{interval} "
                f"({self.grade.value})"
            )
        lines = [
            head,
            f"  method {self.calibration_method}  n={self.sample_size}"
            + (
                f" (effective {self.effective_sample_size:.0f})"
                if self.effective_sample_size is not None
                else ""
            )
            + f"  regime {self.regime}",
        ]
        for component in sorted(self.components, key=lambda c: c.score):
            cap = " [CAP]" if component.is_capping else ""
            lines.append(
                f"    {component.name:<26} {component.score:.2f}"
                f" x{component.weight:.2f}{cap}"
                + (f"  {component.detail}" if component.detail else "")
            )
        lines.extend(f"  {r}" for r in self.reasons)
        return "\n".join(lines)


# Minimum evidence below which no numeric confidence is produced at all.
MIN_SAMPLE_FOR_CONFIDENCE = 30
MIN_DATA_QUALITY = 0.5


class ConfidenceEngine:
    """Builds a confidence estimate from observable inputs.

    Weights are round numbers chosen in advance and not tuned against realised
    outcomes. Tuning them would fit the confidence engine to the sample and
    produce numbers that look calibrated in backtest and are not.
    """

    WEIGHTS = {
        "statistical_evidence": 0.25,
        "sample_adequacy": 0.20,
        "model_calibration": 0.20,
        "data_completeness": 0.15,
        "regime_similarity": 0.10,
        "provider_agreement": 0.10,
    }

    def estimate(
        self,
        *,
        # Statistical evidence
        ci_lower: float | None = None,
        ci_upper: float | None = None,
        point_edge: float | None = None,
        deflated_sharpe: float | None = None,
        # Sample
        sample_size: int = 0,
        effective_sample_size: float | None = None,
        # Model
        is_calibrated: bool | None = None,
        calibration_error: float | None = None,
        model_version: str | None = None,
        # Context
        regime: RegimeLabel = RegimeLabel.UNKNOWN,
        regime_validated: bool = False,
        data_completeness: float = 1.0,
        provider_agreement: float | None = None,
        stale_inputs: int = 0,
    ) -> ConfidenceEstimate:
        components: list[ConfidenceComponent] = []
        reasons: list[str] = []

        # --- refusals, checked before anything is computed -----------------
        if sample_size < MIN_SAMPLE_FOR_CONFIDENCE:
            reasons.append(
                f"only {sample_size} observations; below {MIN_SAMPLE_FOR_CONFIDENCE} "
                "no honest confidence can be stated"
            )
            return self._uncalibrated(
                sample_size, effective_sample_size, model_version, regime,
                data_completeness, reasons,
            )
        if data_completeness < MIN_DATA_QUALITY:
            reasons.append(
                f"data completeness {data_completeness:.0%} is below "
                f"{MIN_DATA_QUALITY:.0%}; the inputs do not support an estimate"
            )
            return self._uncalibrated(
                sample_size, effective_sample_size, model_version, regime,
                data_completeness, reasons,
            )
        if regime is RegimeLabel.UNKNOWN:
            reasons.append("regime is unclassified; conditions are unrecognised")
            return self._uncalibrated(
                sample_size, effective_sample_size, model_version, regime,
                data_completeness, reasons,
            )
        if stale_inputs > 0:
            reasons.append(f"{stale_inputs} decision-critical input(s) are stale")
            return self._uncalibrated(
                sample_size, effective_sample_size, model_version, regime,
                data_completeness, reasons,
            )

        # --- statistical evidence -------------------------------------------
        statistical = 0.0
        detail = "no interval available"
        # An interval that includes zero, or a deflated Sharpe below the bar,
        # caps confidence outright. Neither is a weak input to be averaged
        # against strong ones: both say the edge may not exist, and no amount of
        # clean data, large sample or provider agreement makes an edge that
        # might be zero worth trading. Without this cap the engine returned HIGH
        # confidence for an interval spanning zero.
        statistical_caps = False

        if ci_lower is not None and ci_upper is not None:
            if ci_lower > 0:
                # Narrow intervals clear of zero are the strongest evidence.
                width = max(ci_upper - ci_lower, 1e-12)
                margin = ci_lower / width
                statistical = min(1.0, 0.5 + margin)
                detail = f"CI [{ci_lower:.4f}, {ci_upper:.4f}] excludes zero"
            else:
                statistical = 0.15
                statistical_caps = True
                detail = (
                    f"CI [{ci_lower:.4f}, {ci_upper:.4f}] includes zero; the "
                    "edge is not distinguishable from none"
                )
        else:
            statistical_caps = True
            detail = "no confidence interval; the edge is unquantified"

        if deflated_sharpe is not None:
            statistical = (
                min(statistical, deflated_sharpe) if statistical else deflated_sharpe
            )
            detail += f"; deflated Sharpe {deflated_sharpe:.3f}"
            if deflated_sharpe < 0.95:
                statistical_caps = True

        components.append(
            ConfidenceComponent(
                "statistical_evidence",
                statistical,
                self.WEIGHTS["statistical_evidence"],
                detail,
                is_capping=statistical_caps,
            )
        )

        # --- sample adequacy -------------------------------------------------
        usable_n = effective_sample_size or float(sample_size)
        # Saturates around 250: more observations help, with diminishing returns.
        adequacy = min(1.0, usable_n / 250.0)
        components.append(
            ConfidenceComponent(
                "sample_adequacy",
                adequacy,
                self.WEIGHTS["sample_adequacy"],
                f"{usable_n:.0f} effective observations",
            )
        )

        # --- model calibration ----------------------------------------------
        if is_calibrated is None:
            calibration_score = 0.5
            calibration_detail = "no calibration assessment available"
        elif is_calibrated:
            calibration_score = 1.0 if calibration_error is None else max(
                0.5, 1.0 - calibration_error * 10.0
            )
            calibration_detail = "calibrated on held-out data"
        else:
            # A hard cap: an uncalibrated probability cannot be made trustworthy
            # by strong evidence elsewhere, because everything downstream reads
            # it as a probability.
            calibration_score = 0.25
            calibration_detail = "NOT calibrated; treat output as a ranking only"
        components.append(
            ConfidenceComponent(
                "model_calibration",
                calibration_score,
                self.WEIGHTS["model_calibration"],
                calibration_detail,
                is_capping=is_calibrated is False,
            )
        )

        # --- data completeness ----------------------------------------------
        components.append(
            ConfidenceComponent(
                "data_completeness",
                float(min(1.0, max(0.0, data_completeness))),
                self.WEIGHTS["data_completeness"],
                f"{data_completeness:.0%} of expected inputs present",
            )
        )

        # --- regime similarity ------------------------------------------------
        regime_score = 1.0 if regime_validated else 0.4
        components.append(
            ConfidenceComponent(
                "regime_similarity",
                regime_score,
                self.WEIGHTS["regime_similarity"],
                (
                    f"strategy validated in {regime}"
                    if regime_validated
                    else f"strategy NOT validated in {regime}"
                ),
            )
        )

        # --- provider agreement -----------------------------------------------
        agreement = 0.6 if provider_agreement is None else provider_agreement
        components.append(
            ConfidenceComponent(
                "provider_agreement",
                float(min(1.0, max(0.0, agreement))),
                self.WEIGHTS["provider_agreement"],
                (
                    "no cross-provider check"
                    if provider_agreement is None
                    else f"{provider_agreement:.0%} agreement"
                ),
            )
        )

        # --- combine ----------------------------------------------------------
        total_weight = sum(c.weight for c in components)
        point = sum(c.contribution for c in components) / max(total_weight, 1e-9)

        # A capping component sets a ceiling regardless of the weighted average.
        for component in components:
            if component.is_capping:
                point = min(point, component.score + 0.25)
                reasons.append(
                    f"capped by {component.name}: {component.detail}"
                )

        # The interval widens as evidence thins, rather than being a fixed band.
        uncertainty = 0.10 + 0.25 * (1.0 - adequacy) + 0.15 * (1.0 - statistical)
        lower = max(0.0, point - uncertainty)
        upper = min(1.0, point + uncertainty)

        if point >= 0.70 and lower >= 0.50:
            grade = ConfidenceGrade.HIGH
        elif point >= 0.50:
            grade = ConfidenceGrade.MODERATE
        else:
            grade = ConfidenceGrade.LOW
            reasons.append(
                "confidence is low; the weakest input is "
                f"{min(components, key=lambda c: c.score).name}"
            )

        return ConfidenceEstimate(
            grade=grade,
            point_estimate=point,
            lower_bound=lower,
            upper_bound=upper,
            calibration_method="component-weighted",
            sample_size=sample_size,
            effective_sample_size=effective_sample_size,
            model_version=model_version,
            regime=regime,
            data_quality=data_completeness,
            components=components,
            reasons=reasons,
        )

    @staticmethod
    def _uncalibrated(
        sample_size: int,
        effective: float | None,
        model_version: str | None,
        regime: RegimeLabel,
        data_quality: float,
        reasons: list[str],
    ) -> ConfidenceEstimate:
        """No number at all, rather than an invented one."""
        return ConfidenceEstimate(
            grade=ConfidenceGrade.UNCALIBRATED,
            point_estimate=None,
            lower_bound=None,
            upper_bound=None,
            calibration_method="refused",
            sample_size=sample_size,
            effective_sample_size=effective,
            model_version=model_version,
            regime=regime,
            data_quality=data_quality,
            reasons=reasons,
        )
