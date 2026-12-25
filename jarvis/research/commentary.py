"""Turning what serious investors write into things this project can test.

Buffett's letters, Marks's memos, FOMC statements, sell-side research: these are
written by people with more experience of markets than this repository will ever
encode, and until now nothing here read any of them. The twenty hypotheses
tested so far came from a textbook list of documented anomalies, not from anyone
observing the actual world.

**This produces hypotheses. It cannot produce a position, and that is
structural rather than promised.**

Safety invariant 4 says an LLM response may never become an executable order --
language models classify, extract, summarise and generate hypotheses, while
orders come only from deterministic Python. CLAUDE.md is equally blunt about the
inputs: "News sentiment alone is never alpha. Analyst consensus is never truth."

So the boundary is enforced by TYPE. Everything in this module returns a
`Claim` or a `Hypothesis`. Neither carries a score, a weight, a conviction, a
size or a direction that anything downstream could act on, and the only exit
from here is `HypothesisRegistry.register`, which puts the claim at
PRE_REGISTERED with a falsifier attached -- the same gauntlet that has now
rejected twenty ideas including one generated exactly this way.

A famous investor saying a thing is evidence about that investor's reasoning.
It is not evidence about this universe, these costs, or this account, and
`jarvis/research/literature.py` already encodes the rule that fame enters at
TIER_1 and climbs on its own data like everything else.

**What a usable claim looks like.** Most commentary is not testable, and saying
so is most of this module's value. A claim is admitted only if it survives
`testability`:

  REJECTED  "we are constructive on equities"            -- no falsifier
  REJECTED  "AAPL is a buy with a $400 target"           -- a recommendation
  REJECTED  "the consumer is weakening"                  -- no measurable entity
  ADMITTED  "small caps underperform when real yields
             rise, over 3-6 months"                      -- measurable both sides

The rejections are not a filter to be loosened. A claim without a falsifier
cannot be wrong, and something that cannot be wrong cannot inform anything.

**Recommendations are refused on purpose.** "Buy X, target Y" is the one shape
that looks most actionable and is least testable: it carries no horizon, no
universe, no null, and acting on it would be exactly the LLM-to-order path
invariant 4 forbids. `ClaimKind.RECOMMENDATION` exists so that refusal is
visible in the record rather than silent.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Iterable, Sequence

__all__ = [
    "ClaimKind",
    "Testability",
    "Claim",
    "SourceTier",
    "testability",
    "to_hypothesis",
    "read_claims",
    "triage",
    "render_triage",
    "CLAIMS_PATH",
]


class SourceTier(StrEnum):
    """Where a claim came from, ordered by CLAUDE.md's precedence rule.

    "SEC/company filing > independent reputable reporting > aggregated news
    feeds." The tier travels with the claim and is never collapsed into a
    score: it tells a later reader how much to trust the provenance, and that
    judgement stays with the operator.
    """

    FILING = "filing"                 # primary source, authoritative
    CENTRAL_BANK = "central_bank"     # FOMC, minutes, speeches
    INVESTOR_LETTER = "investor_letter"  # Buffett, Marks, Klarman
    SELL_SIDE = "sell_side"           # bank research
    REPORTING = "reporting"           # reputable journalism
    AGGREGATOR = "aggregator"         # news feeds; weakest


class ClaimKind(StrEnum):
    """What kind of statement this is. Only one kind is testable here."""

    #: A falsifiable statement about a measurable relationship. The only kind
    #: that can become a hypothesis.
    EMPIRICAL = "empirical"
    #: "We are constructive on equities." No falsifier, no horizon.
    SENTIMENT = "sentiment"
    #: "Buy X, target Y." Actionable-looking and untestable; refused loudly.
    RECOMMENDATION = "recommendation"
    #: An explanation of something already known. Useful context, not a test.
    NARRATIVE = "narrative"


@dataclass(frozen=True)
class Testability:
    """Whether a claim can be tested, and what is missing if not."""

    kind: ClaimKind
    admitted: bool
    missing: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class Claim:
    """One statement, with enough provenance to be argued about later.

    Deliberately carries NO score, weight, conviction or direction. There is no
    field here that anything downstream could size a position from, which is
    the invariant this module exists to keep.
    """

    text: str
    source: str
    source_tier: SourceTier
    author: str = ""
    published: dt.date | None = None
    entities: tuple[str, ...] = ()
    horizon: str = ""
    captured: dt.date = field(default_factory=dt.date.today)

    @property
    def claim_id(self) -> str:
        """Stable id from the content, so the same claim twice is one claim."""
        digest = hashlib.sha256(
            f"{self.source}|{self.author}|{self.text}".encode("utf-8")
        ).hexdigest()
        return f"C-{digest[:10]}"


# Phrases that mark a statement as a recommendation rather than a claim about
# the world. Matched on word boundaries so "overweight" does not fire on
# "overweighted average".
_RECOMMENDATION = re.compile(
    r"\b(buy|sell|short|overweight|underweight|price target|target price|"
    r"upgrade|downgrade|initiate coverage|top pick|conviction list)\b",
    re.IGNORECASE,
)

# Hedges with no measurable content. A claim built only from these cannot fail.
_SENTIMENT = re.compile(
    r"\b(constructive|cautious|optimistic|pessimistic|bullish|bearish|"
    r"comfortable|nervous|we like|we favou?r|feels?|sentiment)\b",
    re.IGNORECASE,
)

# A testable claim needs a direction of effect...
_DIRECTIONAL = re.compile(
    r"\b(outperform|underperform|rise|fall|widen|narrow|increase|decrease|"
    r"higher|lower|beat|lag|lead|correlat\w*|predict\w*|drive[sn]?)\b",
    re.IGNORECASE,
)

# ...and a horizon, or there is no window over which it could be wrong.
_HORIZON = re.compile(
    r"\b(\d+\s*(day|week|month|quarter|year)s?|"
    r"(short|medium|long)[- ]term|next (year|quarter|month)|over the (next|coming))\b",
    re.IGNORECASE,
)


def testability(claim: Claim) -> Testability:
    """Decide whether a claim can be tested, and say what is missing if not.

    Deliberately conservative. A false rejection costs one idea out of an
    endless supply; a false admission puts an untestable statement into the
    registry, where its presence implies it was checkable.
    """
    text = claim.text

    if _RECOMMENDATION.search(text):
        return Testability(
            ClaimKind.RECOMMENDATION,
            admitted=False,
            reason=(
                "a recommendation, not a claim about the world: it carries no "
                "horizon, no universe and no null, and acting on it directly "
                "would be the LLM-to-order path safety invariant 4 forbids"
            ),
        )

    missing: list[str] = []
    if not _DIRECTIONAL.search(text):
        missing.append("a direction of effect")
    if not (_HORIZON.search(text) or claim.horizon):
        missing.append("a horizon")
    if not claim.entities:
        missing.append("a measurable universe or entity")

    if missing:
        kind = (
            ClaimKind.SENTIMENT
            if _SENTIMENT.search(text)
            else ClaimKind.NARRATIVE
        )
        return Testability(
            kind,
            admitted=False,
            missing=tuple(missing),
            reason=(
                "not falsifiable as written; missing " + ", ".join(missing)
            ),
        )

    return Testability(ClaimKind.EMPIRICAL, admitted=True)


def to_hypothesis(
    claim: Claim,
    *,
    prediction: str,
    universe: str,
    horizon: str,
    success_criteria: dict | None = None,
):
    """Convert an admitted claim into a registrable, pre-registered hypothesis.

    `prediction` is supplied by the caller rather than generated here, and that
    is the point at which a human or a model states the falsifier IN ADVANCE.
    This function refuses to invent one: a falsifier written after the data is
    seen is not a falsifier, and generating a plausible-sounding one would make
    that failure invisible.

    Returns a `Hypothesis` at PRE_REGISTERED. That object cannot place an order,
    cannot carry a size, and has to survive the same gauntlet that has rejected
    twenty ideas so far.
    """
    from jarvis.research.hypothesis_registry import Hypothesis

    verdict = testability(claim)
    if not verdict.admitted:
        raise ValueError(
            f"{claim.claim_id} is {verdict.kind.value} and cannot be "
            f"pre-registered: {verdict.reason}"
        )
    if not prediction.strip():
        raise ValueError(
            "a falsifier must be written before the test, not generated from "
            "the claim; supply `prediction` explicitly"
        )

    criteria = dict(success_criteria or {})
    criteria.setdefault("source", claim.source)
    criteria.setdefault("source_tier", claim.source_tier.value)
    criteria.setdefault("author", claim.author)
    criteria.setdefault("claim_id", claim.claim_id)
    criteria.setdefault(
        "provenance_note",
        "Generated from external commentary. Per CLAUDE.md, analyst consensus "
        "is never truth and a famous author is evidence about their reasoning, "
        "not about this universe. This enters at the same tier as any other "
        "idea and climbs on our own data.",
    )

    return Hypothesis(
        statement=claim.text.strip(),
        prediction=prediction.strip(),
        feature_family=f"commentary_{claim.source_tier.value}",
        universe=universe,
        horizon=horizon,
        success_criteria=criteria,
    )


def triage(claims: Iterable[Claim]) -> dict[str, list[Claim]]:
    """Split a batch into what can be tested and what cannot, keeping both.

    The rejected ones are RETURNED rather than dropped. A reading pass that
    silently discarded 90% of what it read would leave no way to tell a thin
    source from a working filter.
    """
    out: dict[str, list[Claim]] = {k.value: [] for k in ClaimKind}
    for claim in claims:
        out[testability(claim).kind.value].append(claim)
    return out


def render_triage(claims: Sequence[Claim]) -> str:
    """A human-readable pass over a batch, refusals included and explained."""
    lines = ["commentary triage", "=" * 17, ""]
    buckets = triage(claims)
    for kind in ClaimKind:
        rows = buckets[kind.value]
        if not rows:
            continue
        mark = "TESTABLE" if kind is ClaimKind.EMPIRICAL else "not testable"
        lines.append(f"{kind.value.upper()}  ({len(rows)})  -- {mark}")
        for claim in rows:
            verdict = testability(claim)
            lines.append(f"  [{claim.claim_id}] {claim.text[:88]}")
            lines.append(f"      {claim.source_tier.value}: {claim.source}")
            if not verdict.admitted:
                lines.append(f"      refused: {verdict.reason[:100]}")
        lines.append("")
    lines.append(
        "Nothing here is a signal. An admitted claim becomes a PRE_REGISTERED "
        "hypothesis with a falsifier written in advance, and climbs the same "
        "evidence tiers as every other idea."
    )
    return "\n".join(lines)


#: Where curated claims live by default.
CLAIMS_PATH = (
    Path(__file__).resolve().parents[2] / "data/research/commentary_claims.yaml"
)


def read_claims(path: "Path | str | None" = None) -> list[Claim]:
    """Load curated claims from a YAML file.

    **Curated, not scraped, and that is a boundary rather than a shortcut.**
    An automated reader would have to decide on its own what a source said, and
    that judgement would sit upstream of a hypothesis with nothing between it
    and the registry. Here a person reads the letter and writes down the claim,
    so the extraction step has a name attached to it and the provenance fields
    are asserted rather than guessed. The testability filter then refuses most
    of what gets written down anyway.

    A missing file is an empty list, not an error: the commentary pass is
    optional and a repository with no curated claims is the normal state.
    """
    import yaml

    target = Path(path) if path else CLAIMS_PATH
    if not target.exists():
        return []
    try:
        payload = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return []

    rows = payload.get("claims") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        return []

    claims: list[Claim] = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("text"):
            continue
        tier = str(row.get("source_tier", "reporting")).lower()
        try:
            source_tier = SourceTier(tier)
        except ValueError:
            # An unrecognised tier is demoted to the weakest rather than
            # dropped: the claim is still readable, and silently discarding it
            # would hide a typo in a provenance field.
            source_tier = SourceTier.AGGREGATOR

        published = row.get("published")
        if isinstance(published, str):
            try:
                published = dt.date.fromisoformat(published)
            except ValueError:
                published = None
        elif not isinstance(published, dt.date):
            published = None

        entities = row.get("entities") or ()
        if isinstance(entities, str):
            entities = [e.strip() for e in entities.split(",") if e.strip()]

        claims.append(
            Claim(
                text=str(row["text"]).strip(),
                source=str(row.get("source", "unattributed")),
                source_tier=source_tier,
                author=str(row.get("author", "")),
                published=published,
                entities=tuple(str(e).upper() for e in entities),
                horizon=str(row.get("horizon", "")),
            )
        )
    return claims
