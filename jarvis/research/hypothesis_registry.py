"""Pre-registered hypotheses, and a search that gets harder as it goes.

The obvious way to build a research loop is to keep trying ideas until one
clears p < 0.05. That loop does not find edges, it manufactures them: at a
nominal 5%, one test in twenty passes on noise alone, and a system that stops at
the first pass has selected precisely the luckiest of its attempts. Running it
overnight produces a confident false discovery by breakfast.

This registry makes the search cost something.

**Hypotheses are registered before they are tested.** The prediction and the
success criteria are written down first, so "the model beat the benchmark" and
"the model beat the benchmark in high-volatility months, which is what I meant"
cannot be the same experiment. Post-hoc criteria are how a failed test becomes a
qualified success.

**Every trial raises the bar for the next.** After twenty tests a nominal 5%
threshold is worth about 0.25% if you want to keep the same probability of being
wrong overall. `required_evidence()` computes that and reports it, so the cost
of the search so far is visible rather than forgotten.

**Duplicates are refused.** Re-running a rejected hypothesis with a different
seed and reporting the better outcome is the oldest way to fool yourself. The
fingerprint covers what actually defines the experiment, not its prose.

**Rejections accumulate as constraints.** This is the part that makes the loop
get smarter rather than merely longer: each failure narrows where an edge could
be, and `constraints()` reports what has been ruled out so the next hypothesis
is not a rediscovery of a known dead end.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from jarvis.core.clock import utc_now

__all__ = [
    "EvidenceBar",
    "Hypothesis",
    "HypothesisRegistry",
    "HypothesisStatus",
    "RegistryError",
]


class HypothesisStatus(StrEnum):
    PRE_REGISTERED = "PRE_REGISTERED"
    TESTED_REJECTED = "TESTED_REJECTED"
    TESTED_INCONCLUSIVE = "TESTED_INCONCLUSIVE"
    TESTED_SUPPORTED = "TESTED_SUPPORTED"
    ABANDONED = "ABANDONED"

    @property
    def is_tested(self) -> bool:
        return self.name.startswith("TESTED")


class RegistryError(RuntimeError):
    """An operation that would corrupt the record of the search."""


@dataclass
class Hypothesis:
    """One pre-registered claim, with its criteria fixed in advance."""

    statement: str
    prediction: str
    feature_family: str
    universe: str
    horizon: str

    # Pre-registered thresholds. Written before the test, never after.
    success_criteria: dict[str, Any] = field(default_factory=dict)

    hypothesis_id: str = ""
    registered_at: dt.datetime = field(default_factory=utc_now)
    status: HypothesisStatus = HypothesisStatus.PRE_REGISTERED
    result: dict[str, Any] = field(default_factory=dict)
    conclusion: str = ""
    rules_out: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.statement.strip():
            raise RegistryError("a hypothesis needs a statement")
        if not self.prediction.strip():
            raise RegistryError(
                "a hypothesis needs a prediction written before the test; "
                "without one, any outcome can be read as a success"
            )
        if not self.hypothesis_id:
            self.hypothesis_id = f"H-{self.fingerprint[:10]}"

    @property
    def fingerprint(self) -> str:
        """What actually defines this experiment.

        Deliberately excludes the prose. Two hypotheses worded differently that
        test the same features on the same universe over the same horizon are
        the same experiment, and re-running one and reporting the better result
        is the oldest way to fool yourself.
        """
        blob = json.dumps(
            {
                "feature_family": self.feature_family.strip().lower(),
                "universe": self.universe.strip().lower(),
                "horizon": self.horizon.strip().lower(),
                "criteria": {
                    k: self.success_criteria[k] for k in sorted(self.success_criteria)
                },
            },
            separators=(",", ":"),
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "fingerprint": self.fingerprint,
            "statement": self.statement,
            "prediction": self.prediction,
            "feature_family": self.feature_family,
            "universe": self.universe,
            "horizon": self.horizon,
            "success_criteria": self.success_criteria,
            "registered_at": self.registered_at.isoformat(),
            "status": str(self.status),
            "result": self.result,
            "conclusion": self.conclusion,
            "rules_out": self.rules_out,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Hypothesis:
        return cls(
            statement=data["statement"],
            prediction=data["prediction"],
            feature_family=data.get("feature_family", ""),
            universe=data.get("universe", ""),
            horizon=data.get("horizon", ""),
            success_criteria=dict(data.get("success_criteria", {})),
            hypothesis_id=data.get("hypothesis_id", ""),
            registered_at=dt.datetime.fromisoformat(data["registered_at"]),
            status=HypothesisStatus(data.get("status", "PRE_REGISTERED")),
            result=dict(data.get("result", {})),
            conclusion=data.get("conclusion", ""),
            rules_out=list(data.get("rules_out", [])),
        )


@dataclass(frozen=True)
class EvidenceBar:
    """How strong the evidence must be, given how much has been searched."""

    trials: int
    nominal_alpha: float
    bonferroni_alpha: float
    required_deflated_sharpe: float
    note: str

    def render(self) -> str:
        return (
            f"  trials so far          {self.trials}\n"
            f"  nominal alpha          {self.nominal_alpha:.4f}\n"
            f"  family-wise alpha      {self.bonferroni_alpha:.5f}  "
            f"(what a p-value must now clear)\n"
            f"  deflated Sharpe floor  {self.required_deflated_sharpe:.3f}\n"
            f"  {self.note}"
        )


def _normal_ppf(p: float) -> float:
    from jarvis.research.validation import normal_ppf

    return normal_ppf(p)


class HypothesisRegistry:
    """Append-only record of everything the search has tried."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def all(self) -> list[Hypothesis]:
        if not self.path.exists():
            return []
        latest: dict[str, Hypothesis] = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                hypothesis = Hypothesis.from_dict(json.loads(line))
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
            # Later lines supersede earlier ones for the same id, so a status
            # change appends rather than editing history.
            latest[hypothesis.hypothesis_id] = hypothesis
        return list(latest.values())

    def _append(self, hypothesis: Hypothesis) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(hypothesis.to_dict()) + "\n")

    def register(self, hypothesis: Hypothesis) -> Hypothesis:
        """Record a hypothesis before testing it. Refuses duplicates.

        The refusal is the point. A rejected idea re-run with a new seed until
        it passes is not a new experiment, and letting it in would make the
        trial count -- and therefore every corrected threshold -- a lie.
        """
        for existing in self.all():
            if existing.fingerprint == hypothesis.fingerprint:
                raise RegistryError(
                    f"{existing.hypothesis_id} already tests this exact "
                    f"combination (status {existing.status}). "
                    "Change the features, universe, horizon or criteria, or "
                    "accept the prior result."
                )
        self._append(hypothesis)
        return hypothesis

    def record_result(
        self,
        hypothesis_id: str,
        status: HypothesisStatus,
        result: dict[str, Any],
        conclusion: str,
        rules_out: list[str] | None = None,
    ) -> Hypothesis:
        """Close out a hypothesis. Criteria cannot be changed at this point."""
        if not status.is_tested and status is not HypothesisStatus.ABANDONED:
            raise RegistryError(f"{status} is not a result")
        found = self.get(hypothesis_id)
        if found is None:
            raise RegistryError(f"{hypothesis_id} was never registered")
        if found.status.is_tested:
            raise RegistryError(
                f"{hypothesis_id} already has a result ({found.status}). "
                "Recording a second one would overwrite the first, which is "
                "how a rejection becomes a success."
            )
        updated = Hypothesis.from_dict(
            {
                **found.to_dict(),
                "status": str(status),
                "result": result,
                "conclusion": conclusion,
                "rules_out": rules_out or [],
            }
        )
        self._append(updated)
        return updated

    def get(self, hypothesis_id: str) -> Hypothesis | None:
        for hypothesis in self.all():
            if hypothesis.hypothesis_id == hypothesis_id:
                return hypothesis
        return None

    # -- the cost of searching --------------------------------------------

    def trials(self) -> int:
        """Tested hypotheses. This is the multiple-testing burden."""
        return sum(1 for h in self.all() if h.status.is_tested)

    def required_evidence(
        self, *, nominal_alpha: float = 0.05, extra_trials: int = 0
    ) -> EvidenceBar:
        """The bar the next result must clear, given everything already tried.

        Bonferroni rather than Benjamini-Hochberg here on purpose. BH controls
        the share of adopted results that are false, which is the right frame
        when screening many candidates for follow-up. This is the other case:
        one strategy is about to receive real money, and the question is the
        probability that *this* claim is wrong. That is family-wise error, and
        Bonferroni is the honest, conservative answer to it.

        The deflated Sharpe floor rises with the log of the trial count, which
        is why the twentieth idea needs visibly more evidence than the first.
        """
        trials = max(1, self.trials() + extra_trials)
        corrected = nominal_alpha / trials

        # Bailey and Lopez de Prado: the expected maximum Sharpe from `trials`
        # independent draws of pure noise grows with sqrt(2 log N). A candidate
        # has to beat what the search itself would have produced by luck.
        expected_max_noise = math.sqrt(2.0 * math.log(max(trials, 2)))
        floor = 0.95 + 0.01 * expected_max_noise

        if trials <= 3:
            note = "Early in the search; the correction is still mild."
        elif trials <= 20:
            note = (
                f"A p-value of {nominal_alpha} is no longer evidence: with "
                f"{trials} trials it must clear {corrected:.5f}."
            )
        else:
            note = (
                f"{trials} trials is a large search. Anything passing now needs "
                "out-of-sample confirmation on data the search never touched, "
                "not just a corrected p-value."
            )
        return EvidenceBar(
            trials=trials,
            nominal_alpha=nominal_alpha,
            bonferroni_alpha=corrected,
            required_deflated_sharpe=min(floor, 0.99),
            note=note,
        )

    # -- what the search has learned --------------------------------------

    def constraints(self) -> list[str]:
        """What the rejections rule out.

        The part that makes the loop get smarter rather than merely longer. A
        search that does not accumulate constraints rediscovers the same dead
        ends, and each rediscovery costs another trial against the correction.
        """
        out: list[str] = []
        for hypothesis in self.all():
            if hypothesis.status is not HypothesisStatus.TESTED_REJECTED:
                continue
            for constraint in hypothesis.rules_out:
                if constraint not in out:
                    out.append(constraint)
        return out

    def tried_families(self) -> dict[str, str]:
        """Feature family to its outcome, so the next idea is not a repeat."""
        return {
            h.feature_family: str(h.status)
            for h in self.all()
            if h.status.is_tested and h.feature_family
        }

    def render(self) -> str:
        entries = self.all()
        tested = [h for h in entries if h.status.is_tested]
        supported = [
            h for h in entries if h.status is HypothesisStatus.TESTED_SUPPORTED
        ]
        lines = [
            "HYPOTHESIS REGISTRY",
            "=" * 72,
            f"  registered   {len(entries)}",
            f"  tested       {len(tested)}",
            f"  supported    {len(supported)}",
            "",
            "EVIDENCE REQUIRED FOR THE NEXT RESULT",
            self.required_evidence().render(),
        ]
        families = self.tried_families()
        if families:
            lines.extend(["", "FEATURE FAMILIES TRIED"])
            lines.extend(f"  {k:<34} {v}" for k, v in sorted(families.items()))
        constraints = self.constraints()
        if constraints:
            lines.extend(["", "WHAT THE REJECTIONS RULE OUT"])
            lines.extend(f"  - {c}" for c in constraints)
        return "\n".join(lines)
