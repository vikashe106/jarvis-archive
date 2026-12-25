"""The literature-to-live pipeline and its evidence tiers.

Section 47 sets the rule this module enforces: a published academic result
enters at TIER_1, not TIER_5. Fame is evidence about the authors' sample, not
about our universe, our costs or our execution constraints. Every strategy has
to earn promotion on our own data regardless of how well known it is.

Tiers advance one at a time and only forward through the sequence. Skipping is
the failure this prevents -- a famous strategy arriving with an implicit "well,
everyone knows this works" is exactly how an unreplicated result reaches
capital.

Two distinctions from section 46 are enforced structurally rather than by
convention.

**A long-short academic result does not establish a long-only implementation.**
Our account cannot short. Momentum's published performance leans heavily on the
loser leg, so quoting the long-short number as support for a long-only portfolio
is not a rounding error, it is a different strategy. `ExecutionForm` keeps the
two apart and `supports()` refuses to let one vouch for the other.

**Reported performance is never our performance.** `reported_performance` on a
registry entry records what the authors claimed on their sample. It is bounded
by the tier system: an entry cannot advance past TIER_1 on the strength of a
citation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "EvidenceTier",
    "ExecutionForm",
    "LiteratureEntry",
    "LiteratureRegistry",
    "TierError",
]


class EvidenceTier(StrEnum):
    """How much OUR evidence supports a strategy. Not how famous it is."""

    TIER_0_IDEA = "TIER_0_IDEA"
    TIER_1_LITERATURE_SUPPORTED = "TIER_1_LITERATURE_SUPPORTED"
    TIER_2_LOCALLY_REPLICATED = "TIER_2_LOCALLY_REPLICATED"
    TIER_3_ROBUST_OOS = "TIER_3_ROBUST_OOS"
    TIER_4_SHADOW_VALIDATED = "TIER_4_SHADOW_VALIDATED"
    TIER_5_APPROVED_LIVE = "TIER_5_APPROVED_LIVE"
    RESEARCH_ONLY = "RESEARCH_ONLY"

    @property
    def rank(self) -> int:
        """Position in the sequence. RESEARCH_ONLY is outside it."""
        order = [
            EvidenceTier.TIER_0_IDEA,
            EvidenceTier.TIER_1_LITERATURE_SUPPORTED,
            EvidenceTier.TIER_2_LOCALLY_REPLICATED,
            EvidenceTier.TIER_3_ROBUST_OOS,
            EvidenceTier.TIER_4_SHADOW_VALIDATED,
            EvidenceTier.TIER_5_APPROVED_LIVE,
        ]
        return order.index(self) if self in order else -1

    @property
    def may_trade_live(self) -> bool:
        return self is EvidenceTier.TIER_5_APPROVED_LIVE

    @property
    def is_our_evidence(self) -> bool:
        """TIER_1 is somebody else's evidence. TIER_2 upward is ours."""
        return self.rank >= EvidenceTier.TIER_2_LOCALLY_REPLICATED.rank


class ExecutionForm(StrEnum):
    """Which implementation a piece of evidence actually describes."""

    ACADEMIC_LONG_SHORT = "ACADEMIC_LONG_SHORT"
    EXECUTABLE_LONG_ONLY = "EXECUTABLE_LONG_ONLY"
    RESEARCH_ONLY = "RESEARCH_ONLY"

    def supports(self, other: ExecutionForm) -> bool:
        """Whether evidence in this form vouches for a result in that form.

        Only for itself. A long-short result says nothing about a long-only
        portfolio: the published momentum premium leans heavily on the loser
        leg, and our account cannot short one.
        """
        return self is other


class TierError(RuntimeError):
    """An attempt to advance evidence faster than it was earned."""


@dataclass
class LiteratureEntry:
    """One externally inspired strategy family and the evidence behind it."""

    strategy_family: str
    canonical_name: str = ""
    authors: str = ""
    paper: str = ""
    journal: str = ""
    publication_year: int | None = None
    economic_rationale: str = ""
    original_universe: str = ""
    original_period: str = ""
    original_signal: str = ""
    original_holding_period: str = ""
    reported_performance: str = ""
    known_failure_modes: list[str] = field(default_factory=list)
    replication_criticisms: list[str] = field(default_factory=list)
    data_requirements: str = ""
    our_data_available: Any = False
    robinhood_executable: Any = False
    jarvis_replication_status: EvidenceTier = EvidenceTier.TIER_0_IDEA
    current_status: str = ""

    @property
    def tier(self) -> EvidenceTier:
        return self.jarvis_replication_status

    @property
    def has_recorded_criticisms(self) -> bool:
        """A family with no recorded criticisms has not been researched.

        Every strategy in this file has published objections against it. An
        empty list means the literature review was not done, not that the
        strategy is unassailable.
        """
        return bool(self.replication_criticisms)

    @property
    def has_recorded_failure_modes(self) -> bool:
        return bool(self.known_failure_modes)

    def next_tier(self) -> EvidenceTier | None:
        """The single step this family may take next."""
        if self.tier is EvidenceTier.RESEARCH_ONLY:
            return None
        order = [
            EvidenceTier.TIER_0_IDEA,
            EvidenceTier.TIER_1_LITERATURE_SUPPORTED,
            EvidenceTier.TIER_2_LOCALLY_REPLICATED,
            EvidenceTier.TIER_3_ROBUST_OOS,
            EvidenceTier.TIER_4_SHADOW_VALIDATED,
            EvidenceTier.TIER_5_APPROVED_LIVE,
        ]
        index = self.tier.rank
        return order[index + 1] if 0 <= index < len(order) - 1 else None

    def advance_to(self, tier: EvidenceTier, *, actor: str) -> LiteratureEntry:
        """Move up exactly one tier. Promotion to live requires a human.

        One at a time, because each tier answers a question the previous one
        could not. Jumping from "the literature says so" to "trade it" skips
        replication, robustness and shadow evidence in a single step, which is
        precisely the failure section 47 exists to prevent.
        """
        if self.tier is EvidenceTier.RESEARCH_ONLY:
            raise TierError(
                f"{self.strategy_family} is RESEARCH_ONLY and cannot be "
                "promoted; it is not executable at this broker"
            )
        expected = self.next_tier()
        if tier is not expected:
            raise TierError(
                f"{self.strategy_family} is at {self.tier} and may only "
                f"advance to {expected}, not {tier}. Tiers are earned one at a "
                "time."
            )
        if tier is EvidenceTier.TIER_5_APPROVED_LIVE and actor != "human":
            raise TierError(
                f"only a human operator may promote to live; actor={actor!r} "
                "refused"
            )
        updated = LiteratureEntry(**{**self.__dict__})
        updated.jarvis_replication_status = tier
        return updated

    def render(self) -> str:
        lines = [
            f"{self.strategy_family}  [{self.tier}]",
            f"  {self.canonical_name}",
            f"  {self.authors} ({self.publication_year}), {self.journal}",
            f"  executable here: {self.robinhood_executable}",
        ]
        if self.known_failure_modes:
            lines.append("  known failure modes:")
            lines.extend(f"    - {m}" for m in self.known_failure_modes)
        if self.replication_criticisms:
            lines.append("  replication criticisms:")
            lines.extend(f"    - {c}" for c in self.replication_criticisms)
        if self.current_status:
            lines.append(f"  status: {self.current_status.strip()}")
        return "\n".join(lines)


class LiteratureRegistry:
    """The strategy literature file, loaded and queryable."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def load(self) -> list[LiteratureEntry]:
        if not self.path.exists():
            return []
        payload = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        entries: list[LiteratureEntry] = []
        for row in payload.get("strategies", []) or []:
            if not isinstance(row, dict) or not row.get("strategy_family"):
                continue
            data = dict(row)
            raw_tier = str(data.pop("jarvis_replication_status", "TIER_0_IDEA"))
            try:
                tier = EvidenceTier(raw_tier)
            except ValueError:
                tier = EvidenceTier.TIER_0_IDEA
            known = {f for f in LiteratureEntry.__dataclass_fields__}
            data = {k: v for k, v in data.items() if k in known}
            entries.append(
                LiteratureEntry(jarvis_replication_status=tier, **data)
            )
        return entries

    def get(self, family: str) -> LiteratureEntry | None:
        for entry in self.load():
            if entry.strategy_family == family:
                return entry
        return None

    def by_tier(self) -> dict[EvidenceTier, list[str]]:
        grouped: dict[EvidenceTier, list[str]] = {}
        for entry in self.load():
            grouped.setdefault(entry.tier, []).append(entry.strategy_family)
        return grouped

    def executable(self) -> list[LiteratureEntry]:
        """Families our broker could actually trade."""
        return [
            e
            for e in self.load()
            if e.robinhood_executable and e.tier is not EvidenceTier.RESEARCH_ONLY
        ]

    def unresearched(self) -> list[str]:
        """Families whose literature review is incomplete.

        An entry with no recorded criticisms has not been researched. Every one
        of these families has published objections against it.
        """
        return [
            e.strategy_family
            for e in self.load()
            if not e.has_recorded_criticisms or not e.has_recorded_failure_modes
        ]

    def render(self) -> str:
        entries = self.load()
        lines = [
            "STRATEGY LITERATURE REGISTRY",
            "=" * 72,
            f"  families        {len(entries)}",
            f"  executable      {len(self.executable())}",
            "",
            "BY EVIDENCE TIER",
        ]
        for tier in EvidenceTier:
            families = self.by_tier().get(tier, [])
            if families:
                lines.append(f"  {tier:<30} {', '.join(families)}")
        missing = self.unresearched()
        if missing:
            lines.extend(
                ["", "LITERATURE REVIEW INCOMPLETE (no criticisms recorded)"]
            )
            lines.extend(f"  - {m}" for m in missing)
        lines.extend(
            [
                "",
                "No family is above TIER_1 until it has been replicated on our",
                "own data, at our costs, under our execution constraints.",
            ]
        )
        return "\n".join(lines)
