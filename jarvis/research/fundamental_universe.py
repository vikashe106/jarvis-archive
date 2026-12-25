"""Which filers are operating companies, and which only look like one.

A fundamental strategy screens on revenue, margins and balance-sheet ratios.
Applied to the raw SEC filer list those ratios are meaningless for a large
minority of it: a blank-cheque vehicle has no revenue by construction, a
closed-end fund has no operations at all, and a pre-revenue biotech has real
operations and no denominator. Imputing revenue for any of them invents it;
filling zero puts shells at the top of a value screen. Neither is a data repair
problem -- it is a screening decision, and this module is where it is made.

Classification is on **what a filer reports**, not on its name. Names are
unreliable in both directions: plenty of blank-cheque vehicles are not called
"Acquisition Corp", and plenty of real companies are.

The defining feature of a blank-cheque vehicle is having **no operations**, and
revenue is what tests that. `AssetsHeldInTrust` corroborates it but cannot lead:
a company that went public via a SPAC keeps the trust concept in its filing
history forever, and an insurer holds assets in trust as ordinary business. On
the cached filers, leading with the trust concept misclassified AvePoint, Enact
Holdings and Air Industries -- all real companies -- as vehicles, a third of the
hits. Revenue is checked first and the trust concept only distinguishes *which*
kind of non-operating filer something is.

`BusinessCombination*` was the other obvious candidate and is useless in either
position: Amazon, Booking and Apple all report it, because real companies buy
things.

Every classification is **point-in-time**. A vehicle that completed its merger in
2023 was a shell before that date and an operating company after, and asking
whether it belongs in a 2021 universe must give the 2021 answer.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum

from jarvis.research.fundamentals import CompanyFacts

__all__ = [
    "Exclusion",
    "FilerClass",
    "UniverseReport",
    "UniverseScreen",
    "classify",
    "screen_universe",
]


class FilerClass(StrEnum):
    OPERATING = "OPERATING"
    BLANK_CHEQUE = "BLANK_CHEQUE"
    CLOSED_END_FUND = "CLOSED_END_FUND"
    PRE_REVENUE = "PRE_REVENUE"
    SHELL = "SHELL"
    NO_FINANCIAL_FACTS = "NO_FINANCIAL_FACTS"
    NOT_CURRENTLY_FILING = "NOT_CURRENTLY_FILING"
    STALE_FUNDAMENTALS = "STALE_FUNDAMENTALS"

    @property
    def is_operating(self) -> bool:
        return self is FilerClass.OPERATING


# The trust account a blank-cheque vehicle holds subscription money in. No
# operating company reports one.
_TRUST_ACCOUNT = re.compile(r"AssetsHeldInTrust", re.I)

# Taxonomies that identify a fund rather than a company. `cef` is the SEC's
# closed-end fund taxonomy; a filer using it reports no operations at all.
_FUND_TAXONOMIES = ("cef:",)

# Taxonomies carrying actual financial statements. `dei` is entity metadata,
# `srt`, `ffd`, `ecd` and `invest` are supplementary -- a filer with only those
# has filed no financials.
_FINANCIAL_TAXONOMIES = ("us-gaap:", "ifrs-full:")

# A filer this far past its last filing is not currently reporting, whatever it
# used to be. Set beyond an annual cycle plus a late-filing grace period.
DORMANT_AFTER_DAYS = 550

# Below this many distinct financial concepts a filer is not producing real
# statements. Chosen from the observed gap: known vehicles report 48 to 114,
# the smallest genuine operating company in the sample reports 120.
MINIMAL_CONCEPT_COUNT = 118


@dataclass(frozen=True)
class Exclusion:
    """Why one filer is not in the universe."""

    cik: str
    name: str
    verdict: FilerClass
    reason: str


@dataclass
class UniverseReport:
    """The screen's result, with every exclusion accounted for."""

    as_of: dt.date
    included: list[str] = field(default_factory=list)
    excluded: list[Exclusion] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.included) + len(self.excluded)

    @property
    def inclusion_rate(self) -> float:
        return len(self.included) / self.total if self.total else 0.0

    def by_verdict(self) -> dict[FilerClass, list[Exclusion]]:
        grouped: dict[FilerClass, list[Exclusion]] = {}
        for exclusion in self.excluded:
            grouped.setdefault(exclusion.verdict, []).append(exclusion)
        return grouped

    def render(self, *, show_names: int = 4) -> str:
        lines = [
            f"FUNDAMENTAL UNIVERSE as of {self.as_of}",
            "=" * 72,
            f"  included    {len(self.included):>4} of {self.total} "
            f"({self.inclusion_rate:.1%})",
            "",
            "  excluded:",
        ]
        for verdict, group in sorted(
            self.by_verdict().items(), key=lambda kv: -len(kv[1])
        ):
            names = ", ".join(e.name[:26] for e in group[:show_names])
            more = f" +{len(group) - show_names} more" if len(group) > show_names else ""
            lines.append(f"    {verdict:<22} {len(group):>4}   {names}{more}")
        return "\n".join(lines)


@dataclass(frozen=True)
class UniverseScreen:
    """The inclusion rules, as data rather than scattered conditionals."""

    require_revenue: bool = True
    exclude_blank_cheque: bool = True
    exclude_funds: bool = True
    exclude_dormant: bool = True
    dormant_after_days: int = DORMANT_AFTER_DAYS
    minimum_concepts: int = MINIMAL_CONCEPT_COUNT

    def admits(self, verdict: FilerClass) -> bool:
        if verdict is FilerClass.OPERATING:
            return True
        if verdict is FilerClass.PRE_REVENUE:
            return not self.require_revenue
        if verdict is FilerClass.BLANK_CHEQUE:
            return not self.exclude_blank_cheque
        if verdict is FilerClass.CLOSED_END_FUND:
            return not self.exclude_funds
        if verdict in (
            FilerClass.NOT_CURRENTLY_FILING,
            FilerClass.STALE_FUNDAMENTALS,
        ):
            return not self.exclude_dormant
        # SHELL and NO_FINANCIAL_FACTS are never admitted: there is nothing to
        # screen on, so admitting them could only add noise.
        return False


def classify(
    company: CompanyFacts,
    as_of: dt.date,
    screen: UniverseScreen | None = None,
) -> tuple[FilerClass, str]:
    """What kind of filer this was on `as_of`, and the evidence for it.

    Order matters. A dormant check first would classify a long-liquidated fund
    as merely dormant and lose the more informative answer, so the structural
    categories are decided before the temporal one.
    """
    screen = screen or UniverseScreen()
    concepts = {
        f.concept for f in company.facts if f.filed <= as_of
    }
    if not concepts:
        return (
            FilerClass.NO_FINANCIAL_FACTS,
            f"no facts filed on or before {as_of}",
        )

    if any(c.startswith(_FUND_TAXONOMIES) for c in concepts):
        return (
            FilerClass.CLOSED_END_FUND,
            "reports under the cef taxonomy; a fund, not an operating company",
        )

    financial = {c for c in concepts if c.startswith(_FINANCIAL_TAXONOMIES)}
    if not financial:
        return (
            FilerClass.NO_FINANCIAL_FACTS,
            "files entity metadata but no us-gaap or ifrs financial statements",
        )

    latest = max((f.filed for f in company.facts if f.filed <= as_of), default=None)
    dormant = (
        latest is not None and (as_of - latest).days > screen.dormant_after_days
    )

    # Revenue leads. Whether a filer currently has operations is the question;
    # every other signal only describes what kind of non-operating filer it is.
    current_revenue = company.first_available(
        "revenue", as_of, max_age_days=screen.dormant_after_days
    )
    if current_revenue is not None and not dormant:
        return (
            FilerClass.OPERATING,
            f"{len(financial)} financial concepts, revenue through "
            f"{current_revenue.period_end}, last filed {latest}",
        )

    stale_revenue = company.first_available("revenue", as_of, max_age_days=None)
    if stale_revenue is not None:
        if dormant:
            return (
                FilerClass.NOT_CURRENTLY_FILING,
                f"last filed {latest}, {(as_of - latest).days} days before "
                f"{as_of}; revenue through {stale_revenue.period_end}",
            )
        # Still filing, but the newest revenue figure is too old to screen on.
        # Calling this "not currently filing" would be plainly false, and the
        # distinction matters: one is a company that stopped, the other is a
        # company whose income statement we cannot currently use.
        return (
            FilerClass.STALE_FUNDAMENTALS,
            f"still filing (last {latest}) but newest revenue is for "
            f"{stale_revenue.period_end}, over {screen.dormant_after_days} days "
            f"before {as_of}; no usable denominator",
        )

    # No revenue ever. Now the trust account says which kind of shell it is.
    trust = sorted(c for c in financial if _TRUST_ACCOUNT.search(c))
    if trust:
        return (
            FilerClass.BLANK_CHEQUE,
            f"never reported revenue and holds a trust account "
            f"({trust[0].split(':')[-1]}); a blank-cheque vehicle",
        )
    if len(financial) < screen.minimum_concepts:
        return (
            FilerClass.SHELL,
            f"never reported revenue and only {len(financial)} financial "
            "concepts; not producing real statements",
        )
    if dormant:
        return (
            FilerClass.NOT_CURRENTLY_FILING,
            f"no revenue and last filed {latest} ({(as_of - latest).days}d ago)",
        )
    return (
        FilerClass.PRE_REVENUE,
        f"real operations ({len(financial)} concepts) but has never reported "
        "revenue under any known concept; ratios have no denominator",
    )


def screen_universe(
    companies: Iterable[CompanyFacts],
    as_of: dt.date,
    screen: UniverseScreen | None = None,
) -> UniverseReport:
    """Partition filers into the fundamental universe and everything else."""
    screen = screen or UniverseScreen()
    report = UniverseReport(as_of=as_of)
    for company in companies:
        verdict, reason = classify(company, as_of, screen)
        if screen.admits(verdict):
            report.included.append(company.cik)
        else:
            report.excluded.append(
                Exclusion(
                    cik=company.cik,
                    name=company.name or company.cik,
                    verdict=verdict,
                    reason=reason,
                )
            )
    return report
