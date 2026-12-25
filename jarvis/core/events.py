"""MarketEvent: the normalised unit of news, filings, and geopolitical signal.

Every provider -- Tiingo, Finnhub, Marketaux, GDELT, SEC EDGAR -- is reduced to
this one shape so that downstream code never branches on where a story came
from. Two properties matter more than the field list:

*Deduplication.* Ten syndicated copies of one Reuters story are one event with
ten sources, not ten events. Counting them as ten manufactures false
corroboration and, worse, false novelty.

*Verification.* An event's `verification` level governs what it is allowed to
justify. An unverified rumour may reduce risk or block new exposure. It may
never increase exposure. That asymmetry is deliberate: acting on a false
positive costs money, while declining to act on a true one costs opportunity.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
import unicodedata
import uuid
from decimal import Decimal
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

from jarvis.core.clock import ensure_aware, utc_now
from jarvis.core.enums import EventType, Provider, Severity, VerificationLevel
from jarvis.core.provenance import Provenanced

# Tracking parameters that make identical articles look like distinct URLs.
_TRACKING_PARAMS = re.compile(
    r"^(utm_|fbclid|gclid|mc_cid|mc_eid|ref|ref_src|source|cmpid|partner)",
    re.IGNORECASE,
)
_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")

# Wire services whose copy is syndicated verbatim across many outlets.
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "of", "for", "to", "in", "on", "at", "by", "with",
        "and", "or", "as", "is", "are", "was", "were", "be", "been", "its",
        "it", "that", "this", "from", "after", "over", "amid", "says", "said",
        "reuters", "bloomberg", "ap", "update", "exclusive", "breaking",
    }
)


def canonical_url(url: str | None) -> str | None:
    """Strip tracking noise so syndicated copies collapse to one key."""
    if not url:
        return None
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return url.strip().lower()
    host = (parts.netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    kept = [
        kv
        for kv in parts.query.split("&")
        if kv and not _TRACKING_PARAMS.match(kv.split("=", 1)[0])
    ]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower() or "https", host, path, "&".join(sorted(kept)), ""))


def normalize_headline(headline: str) -> str:
    """Lowercase, strip punctuation and accents, drop wire-service filler."""
    folded = unicodedata.normalize("NFKD", headline)
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    folded = _NON_ALNUM.sub(" ", folded.lower())
    tokens = [t for t in _WS.split(folded) if t and t not in _STOPWORDS]
    return " ".join(tokens)


def headline_fingerprint(headline: str) -> str:
    """Order-insensitive token fingerprint for near-duplicate detection."""
    tokens = sorted(set(normalize_headline(headline).split()))
    return hashlib.sha256(" ".join(tokens).encode("utf-8")).hexdigest()[:32]


def jaccard(a: str, b: str) -> float:
    """Token overlap between two headlines, in [0, 1]."""
    ta, tb = set(normalize_headline(a).split()), set(normalize_headline(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


class EventSource(BaseModel):
    """One provider's sighting of an event. Provenance is never collapsed."""

    model_config = ConfigDict(frozen=True)

    provider: Provider
    source_name: str | None = None
    url: str | None = None
    provider_article_id: str | None = None
    published_at: dt.datetime | None = None
    seen_at: dt.datetime = Field(default_factory=utc_now)
    reliability: Decimal = Decimal("0.5")

    @field_validator("published_at", "seen_at")
    @classmethod
    def _aware(cls, v: dt.datetime | None) -> dt.datetime | None:
        return None if v is None else ensure_aware(v)

    @property
    def canonical(self) -> str | None:
        return canonical_url(self.url)


class MarketEvent(Provenanced):
    """A deduplicated, entity-tagged, classified piece of market information."""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    event_type: EventType = EventType.UNCLASSIFIED
    headline: str
    summary: str = ""

    # When the event happened vs when it became public. For an 8-K these differ
    # and the difference is tradeable; conflating them creates look-ahead bias.
    occurred_at: dt.datetime | None = None
    published_at: dt.datetime
    ingested_at: dt.datetime = Field(default_factory=utc_now)

    sources: tuple[EventSource, ...] = ()

    tickers: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    sectors: tuple[str, ...] = ()
    industries: tuple[str, ...] = ()
    countries: tuple[str, ...] = ()
    themes: tuple[str, ...] = ()

    severity: Severity = Severity.INFORMATIONAL
    verification: VerificationLevel = VerificationLevel.UNVERIFIED
    novelty_score: Decimal = Decimal("1.0")
    sentiment: Decimal | None = None
    confidence: Decimal = Decimal("0.5")
    expected_horizon: dt.timedelta | None = None

    positive_exposures: tuple[str, ...] = ()
    negative_exposures: tuple[str, ...] = ()

    @field_validator("published_at", "ingested_at", "occurred_at")
    @classmethod
    def _aware(cls, v: dt.datetime | None) -> dt.datetime | None:
        return None if v is None else ensure_aware(v)

    @field_validator("tickers", "sectors", "industries")
    @classmethod
    def _upper(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(s.strip().upper() for s in v if s and s.strip()))

    @property
    def fingerprint(self) -> str:
        return headline_fingerprint(self.headline)

    @property
    def source_count(self) -> int:
        return len(self.sources)

    @property
    def independent_provider_count(self) -> int:
        """Distinct providers, which is not the same as distinct outlets.

        Two providers both syndicating the same Reuters wire story are one
        piece of evidence. This counts providers as a floor on independence,
        and `independent_outlet_count` refines it.
        """
        return len({s.provider for s in self.sources})

    @property
    def independent_outlet_count(self) -> int:
        names = {
            (s.source_name or "").strip().lower()
            for s in self.sources
            if s.source_name
        }
        return len(names)

    @property
    def is_portfolio_changing(self) -> bool:
        return self.severity in {Severity.HIGH, Severity.CRITICAL}

    def age(self, now: dt.datetime | None = None) -> dt.timedelta:
        return (ensure_aware(now) if now else utc_now()) - self.published_at

    def time_decayed_weight(
        self, half_life: dt.timedelta, now: dt.datetime | None = None
    ) -> float:
        """Exponential decay of relevance since publication."""
        age_s = self.age(now).total_seconds()
        hl = half_life.total_seconds()
        if hl <= 0:
            return 0.0
        return float(2.0 ** (-max(0.0, age_s) / hl))

    def may_increase_exposure(self) -> bool:
        """Whether this event is corroborated enough to justify adding risk.

        High-severity claims need a primary source or independent corroboration
        before they may add exposure. Everything may justify *reducing* risk.
        """
        if self.severity in {Severity.HIGH, Severity.CRITICAL}:
            return self.verification in {
                VerificationLevel.CORROBORATED,
                VerificationLevel.PRIMARY_CONFIRMED,
            }
        return self.verification is not VerificationLevel.UNVERIFIED

    def merged_with(self, other: MarketEvent) -> MarketEvent:
        """Fold a duplicate sighting in, keeping the earliest publication.

        Merging raises the verification level only when the new sighting comes
        from a genuinely different provider, so re-reading the same wire story
        never manufactures corroboration.
        """
        sources = tuple(
            {
                (s.provider, s.canonical or s.provider_article_id or s.source_name): s
                for s in (*self.sources, *other.sources)
            }.values()
        )
        providers = {s.provider for s in sources}
        outlets = {
            (s.source_name or "").strip().lower() for s in sources if s.source_name
        }

        verification = self.verification
        if VerificationLevel.PRIMARY_CONFIRMED in {self.verification, other.verification}:
            verification = VerificationLevel.PRIMARY_CONFIRMED
        elif len(providers) >= 2 and len(outlets) >= 2:
            verification = VerificationLevel.CORROBORATED
        elif sources:
            verification = max(
                (self.verification, other.verification),
                key=lambda v: list(VerificationLevel).index(v),
            )

        return self.model_copy(
            update={
                "sources": sources,
                "published_at": min(self.published_at, other.published_at),
                "tickers": tuple(dict.fromkeys((*self.tickers, *other.tickers))),
                "entities": tuple(dict.fromkeys((*self.entities, *other.entities))),
                "countries": tuple(dict.fromkeys((*self.countries, *other.countries))),
                "themes": tuple(dict.fromkeys((*self.themes, *other.themes))),
                "verification": verification,
                "severity": max(
                    (self.severity, other.severity),
                    key=lambda s: list(Severity).index(s),
                ),
                # A duplicate is not new information.
                "novelty_score": min(self.novelty_score, other.novelty_score),
            }
        )


def is_duplicate(
    a: MarketEvent,
    b: MarketEvent,
    *,
    time_window: dt.timedelta = dt.timedelta(hours=6),
    similarity_threshold: float = 0.6,
) -> bool:
    """Whether two events are the same story.

    Three signals, cheapest first: identical canonical URL, identical headline
    fingerprint, or high token overlap within a time window and sharing at
    least one ticker. The time window matters -- the same headline about the
    same company six months apart is a different event.
    """
    urls_a = {s.canonical for s in a.sources if s.canonical}
    urls_b = {s.canonical for s in b.sources if s.canonical}
    if urls_a & urls_b:
        return True

    if abs(a.published_at - b.published_at) > time_window:
        return False

    textually_same = (
        a.fingerprint == b.fingerprint
        or jaccard(a.headline, b.headline) >= similarity_threshold
    )
    if not textually_same:
        return False

    # Entity agreement is required whenever both sides name tickers. Identical
    # boilerplate headlines ("Company beats earnings expectations") are common
    # across unrelated issuers, and merging those would both lose an event and
    # invent corroboration for the one it merged into.
    if a.tickers and b.tickers:
        return bool(set(a.tickers) & set(b.tickers))
    return True


def deduplicate(
    events: list[MarketEvent],
    *,
    time_window: dt.timedelta = dt.timedelta(hours=6),
    similarity_threshold: float = 0.6,
) -> list[MarketEvent]:
    """Collapse a batch of raw events into distinct stories."""
    unique: list[MarketEvent] = []
    for event in sorted(events, key=lambda e: e.published_at):
        for i, existing in enumerate(unique):
            if is_duplicate(
                existing,
                event,
                time_window=time_window,
                similarity_threshold=similarity_threshold,
            ):
                unique[i] = existing.merged_with(event)
                break
        else:
            unique.append(event)
    return unique
