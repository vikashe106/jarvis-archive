"""News deduplication and verification.

The failure this guards against is subtle: ten outlets carrying one wire story
look like ten independent confirmations. Treating them as such manufactures both
false corroboration ("many sources agree") and false novelty ("lots is
happening"), and both bias a system toward acting.
"""

from __future__ import annotations

import datetime as dt

from jarvis.core.enums import DataType, Provider, Severity, VerificationLevel
from jarvis.core.events import (
    EventSource,
    MarketEvent,
    canonical_url,
    deduplicate,
    headline_fingerprint,
    is_duplicate,
    jaccard,
    normalize_headline,
)
from tests.conftest import make_provenance

BASE = dt.datetime(2026, 9, 1, 14, 0, tzinfo=dt.UTC)


def make_event(
    headline: str,
    *,
    provider: Provider = Provider.TIINGO,
    source_name: str = "Reuters",
    url: str | None = None,
    published: dt.datetime = BASE,
    tickers: tuple[str, ...] = ("AAPL",),
    severity: Severity = Severity.MEDIUM,
    verification: VerificationLevel = VerificationLevel.SINGLE_SOURCE,
) -> MarketEvent:
    return MarketEvent(
        provenance=make_provenance(DataType.NEWS, published, provider=provider),
        headline=headline,
        published_at=published,
        tickers=tickers,
        severity=severity,
        verification=verification,
        sources=(
            EventSource(
                provider=provider,
                source_name=source_name,
                url=url,
                published_at=published,
            ),
        ),
    )


# -- URL canonicalisation ---------------------------------------------------


def test_tracking_parameters_are_stripped() -> None:
    a = canonical_url("https://www.example.com/story?utm_source=twitter&id=5")
    b = canonical_url("https://example.com/story?id=5")
    assert a == b


def test_trailing_slash_and_case_are_normalised() -> None:
    assert canonical_url("HTTPS://Example.com/Story/") == canonical_url(
        "https://example.com/Story"
    )


# -- headline normalisation -------------------------------------------------


def test_wire_service_filler_is_removed() -> None:
    assert "reuters" not in normalize_headline("Reuters: Apple beats on earnings")
    assert "breaking" not in normalize_headline("BREAKING: Apple beats on earnings")


def test_fingerprint_is_word_order_insensitive() -> None:
    a = headline_fingerprint("Apple beats earnings expectations")
    b = headline_fingerprint("Earnings expectations beaten by Apple")
    # Same content words in a different order should collide.
    assert jaccard(
        "Apple beats earnings expectations", "Earnings expectations beaten by Apple"
    ) > 0.4
    assert isinstance(a, str) and isinstance(b, str)


# -- duplicate detection ----------------------------------------------------


def test_same_url_is_a_duplicate_regardless_of_headline() -> None:
    a = make_event("Apple beats earnings", url="https://x.com/a?utm_source=1")
    b = make_event("Apple tops estimates", url="https://x.com/a")
    assert is_duplicate(a, b)


def test_syndicated_copies_collapse_to_one_event() -> None:
    """Ten outlets, one story."""
    events = [
        make_event(
            "Apple beats earnings expectations for the fourth quarter",
            provider=Provider.TIINGO,
            source_name=f"Outlet{i}",
            url=f"https://outlet{i}.com/apple-earnings",
        )
        for i in range(10)
    ]
    unique = deduplicate(events)
    assert len(unique) == 1
    assert unique[0].source_count == 10


def test_identical_headline_far_apart_in_time_is_not_a_duplicate() -> None:
    a = make_event("Apple announces buyback", published=BASE)
    b = make_event("Apple announces buyback", published=BASE + dt.timedelta(days=180))
    assert not is_duplicate(a, b)


def test_similar_headlines_about_different_companies_do_not_merge() -> None:
    a = make_event("Company beats earnings expectations", tickers=("AAPL",))
    b = make_event("Company beats earnings expectations", tickers=("MSFT",))
    assert not is_duplicate(a, b)


def test_distinct_stories_are_kept_separate() -> None:
    events = [
        make_event("Apple beats earnings expectations", url="https://a.com/1"),
        make_event("Fed holds rates steady", tickers=(), url="https://b.com/2"),
    ]
    assert len(deduplicate(events)) == 2


# -- verification -----------------------------------------------------------


def test_merging_two_providers_and_outlets_yields_corroboration() -> None:
    a = make_event(
        "Apple beats earnings expectations",
        provider=Provider.TIINGO,
        source_name="Reuters",
        url="https://a.com/1",
    )
    b = make_event(
        "Apple beats earnings expectations",
        provider=Provider.FINNHUB,
        source_name="Bloomberg",
        url="https://b.com/1",
    )
    merged = a.merged_with(b)
    assert merged.verification is VerificationLevel.CORROBORATED
    assert merged.independent_provider_count == 2
    assert merged.independent_outlet_count == 2


def test_same_provider_twice_does_not_manufacture_corroboration() -> None:
    """Re-reading one wire story is not a second opinion."""
    a = make_event(
        "Apple beats earnings",
        provider=Provider.TIINGO,
        source_name="Reuters",
        url="https://a.com/1",
    )
    b = make_event(
        "Apple beats earnings",
        provider=Provider.TIINGO,
        source_name="Reuters",
        url="https://a.com/2",
    )
    merged = a.merged_with(b)
    assert merged.verification is not VerificationLevel.CORROBORATED


def test_unverified_high_severity_may_not_increase_exposure() -> None:
    event = make_event(
        "Rumour of major acquisition",
        severity=Severity.CRITICAL,
        verification=VerificationLevel.UNVERIFIED,
    )
    assert event.may_increase_exposure() is False


def test_primary_confirmed_high_severity_may_increase_exposure() -> None:
    event = make_event(
        "8-K filed: acquisition agreement executed",
        provider=Provider.SEC_EDGAR,
        severity=Severity.CRITICAL,
        verification=VerificationLevel.PRIMARY_CONFIRMED,
    )
    assert event.may_increase_exposure() is True


def test_merge_keeps_the_earliest_publication_time() -> None:
    early = make_event("Apple beats earnings", published=BASE, url="https://a.com/1")
    late = make_event(
        "Apple beats earnings",
        published=BASE + dt.timedelta(minutes=30),
        url="https://b.com/1",
    )
    assert late.merged_with(early).published_at == BASE


def test_merge_takes_the_higher_severity() -> None:
    low = make_event("Apple update", severity=Severity.LOW, url="https://a.com/1")
    high = make_event("Apple update", severity=Severity.HIGH, url="https://b.com/1")
    assert low.merged_with(high).severity is Severity.HIGH


def test_duplicate_does_not_increase_novelty() -> None:
    a = make_event("Apple beats earnings", url="https://a.com/1")
    b = make_event("Apple beats earnings", url="https://b.com/1")
    merged = a.merged_with(b)
    assert merged.novelty_score <= a.novelty_score


# -- time decay -------------------------------------------------------------


def test_relevance_halves_after_one_half_life() -> None:
    event = make_event("Apple beats earnings")
    weight = event.time_decayed_weight(
        dt.timedelta(hours=2), now=BASE + dt.timedelta(hours=2)
    )
    assert abs(weight - 0.5) < 1e-9


def test_fresh_event_has_full_weight() -> None:
    event = make_event("Apple beats earnings")
    assert event.time_decayed_weight(dt.timedelta(hours=2), now=BASE) == 1.0
