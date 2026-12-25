"""The permanent event archive.

Almost every test here is about one distinction: an article we downloaded today
was not available to us on the day it was published. Getting that wrong is how a
news backtest manufactures foresight out of a download date, and it is invisible
unless something checks.
"""

from __future__ import annotations

import datetime as dt

import pytest

from jarvis.storage.event_archive import (
    ARCHIVE_COLUMNS,
    ArchivedEvent,
    EventArchive,
    content_hash,
)

NOW = dt.datetime(2026, 9, 2, 14, 0, tzinfo=dt.UTC)

# A sentinel, because None is a meaningful value for published_at -- some feeds
# genuinely omit it -- and the helper must be able to pass it through.
UNSET = object()


def event(
    provider: str = "tiingo",
    headline: str = "Company beats earnings",
    published=UNSET,
    retrieved: dt.datetime | None = None,
    url: str = "https://example.com/a",
    tickers: tuple[str, ...] = ("AAPL",),
) -> ArchivedEvent:
    return ArchivedEvent(
        provider=provider,
        headline=headline,
        retrieval_time=retrieved or NOW,
        published_at=NOW if published is UNSET else published,
        url=url,
        tickers=tickers,
    )


@pytest.fixture
def archive(tmp_path) -> EventArchive:
    return EventArchive(tmp_path / "events")


# -- the point-in-time gate --------------------------------------------------


def test_an_item_is_invisible_before_we_retrieved_it(archive) -> None:
    """The central rule. Publication date is not availability."""
    archive.write([event(retrieved=NOW)])
    assert archive.available_at(NOW - dt.timedelta(days=1)).empty
    assert len(archive.available_at(NOW)) == 1


def test_a_backfilled_article_is_not_available_at_publication(archive) -> None:
    """An article published in 2020 and downloaded today was NOT available in
    2020. Treating it otherwise is foresight manufactured from a download date.
    """
    old = dt.datetime(2020, 3, 15, tzinfo=dt.UTC)
    archive.write([event(published=old, retrieved=NOW)])

    assert archive.available_at(old + dt.timedelta(days=1)).empty
    assert len(archive.available_at(NOW)) == 1


def test_availability_gates_on_retrieval_not_publication(archive) -> None:
    archive.write(
        [
            event(headline="early publish late fetch",
                  published=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
                  retrieved=NOW,
                  url="https://example.com/1"),
            event(headline="published and fetched together",
                  published=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
                  retrieved=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
                  url="https://example.com/2"),
        ]
    )
    visible = archive.available_at(dt.datetime(2026, 2, 1, tzinfo=dt.UTC))
    assert len(visible) == 1
    assert "fetched together" in visible["headline"].iloc[0]


def test_available_at_filters_by_ticker(archive) -> None:
    archive.write(
        [
            event(tickers=("AAPL",), url="https://example.com/a"),
            event(tickers=("MSFT",), url="https://example.com/b", headline="Other news"),
        ]
    )
    found = archive.available_at(NOW, tickers=["MSFT"])
    assert len(found) == 1
    assert "MSFT" in found["tickers"].iloc[0]


# -- backfill accounting -----------------------------------------------------


def test_a_late_retrieval_is_flagged_as_backfilled() -> None:
    old = dt.datetime(2020, 3, 15, tzinfo=dt.UTC)
    assert event(published=old, retrieved=NOW).is_backfilled


def test_a_prompt_retrieval_is_not_backfilled() -> None:
    published = NOW - dt.timedelta(minutes=30)
    assert not event(published=published, retrieved=NOW).is_backfilled


def test_the_feed_lag_is_recorded() -> None:
    """A feed whose lag suddenly grows is a feed that has started failing."""
    published = NOW - dt.timedelta(hours=2)
    assert event(published=published, retrieved=NOW).lag_seconds == 7200


def test_an_item_without_a_publication_time_has_no_lag() -> None:
    assert event(published=None).lag_seconds is None
    assert not event(published=None).is_backfilled


def test_coverage_separates_live_capture_from_backfill(archive) -> None:
    """The two numbers must never be added together and presented as depth."""
    archive.write(
        [
            event(published=NOW, retrieved=NOW, url="https://example.com/live"),
            event(
                published=dt.datetime(2020, 1, 1, tzinfo=dt.UTC),
                retrieved=NOW,
                url="https://example.com/old",
                headline="Ancient news",
            ),
        ]
    )
    coverage = archive.coverage()
    assert coverage.live_captured == 1
    assert coverage.backfilled == 1
    assert coverage.total_items == 2


def test_usable_depth_starts_when_archiving_began_not_at_oldest_article(
    archive,
) -> None:
    """A decade of backfilled publication dates is zero days of usable depth."""
    archive.write(
        [
            event(
                published=dt.datetime(2015, 1, 1, tzinfo=dt.UTC),
                retrieved=dt.datetime.now(dt.UTC),
                url="https://example.com/ancient",
            )
        ]
    )
    coverage = archive.coverage()
    assert coverage.first_publication == dt.date(2015, 1, 1)
    assert coverage.point_in_time_days == 0


def test_a_mostly_backfilled_archive_says_so(archive) -> None:
    old = dt.datetime(2019, 1, 1, tzinfo=dt.UTC)
    archive.write(
        [
            event(published=old, retrieved=NOW, url=f"https://example.com/{i}",
                  headline=f"Old story {i}")
            for i in range(5)
        ]
        + [event(published=NOW, retrieved=NOW, url="https://example.com/new")]
    )
    assert any("backfilled" in n for n in archive.coverage().notes)


# -- the section 43 gate -----------------------------------------------------


def test_the_data_gate_refuses_a_shallow_archive(archive) -> None:
    """A news strategy validated on a few months is validated on one regime."""
    archive.write([event()])
    assert not archive.coverage().meets_gate()


def test_the_gate_needs_both_depth_and_volume(archive) -> None:
    from jarvis.storage.event_archive import CoverageReport

    deep_but_thin = CoverageReport(
        archiving_began=dt.date.today() - dt.timedelta(days=500),
        live_captured=100,
    )
    assert not deep_but_thin.meets_gate()

    shallow_but_full = CoverageReport(
        archiving_began=dt.date.today() - dt.timedelta(days=30),
        live_captured=50_000,
    )
    assert not shallow_but_full.meets_gate()

    both = CoverageReport(
        archiving_began=dt.date.today() - dt.timedelta(days=500),
        live_captured=50_000,
    )
    assert not both.meets_gate()  # no evidence of distributed collection
    both.capture_weeks = 53
    assert both.meets_gate()


def test_an_empty_archive_reports_zero_not_an_error(archive) -> None:
    coverage = archive.coverage()
    assert coverage.total_items == 0
    assert coverage.point_in_time_days == 0
    assert not coverage.meets_gate()
    assert any("empty" in n for n in coverage.notes)


# -- append-only behaviour ---------------------------------------------------


def test_refetching_does_not_duplicate(archive) -> None:
    archive.write([event()])
    added = archive.write([event()])
    assert added == 0
    assert len(archive.read()) == 1


def test_a_refetch_does_not_move_the_arrival_timestamp(archive) -> None:
    """The whole value of the archive is knowing when we FIRST had something.

    Letting a later fetch overwrite the retrieval time would silently destroy
    that, and nothing downstream could tell.
    """
    first = NOW
    later = NOW + dt.timedelta(days=30)
    archive.write([event(retrieved=first)])
    archive.write([event(retrieved=later)])

    stored = archive.read()
    assert len(stored) == 1
    import pandas as pd

    assert pd.to_datetime(stored["retrieval_time"].iloc[0], utc=True) == pd.Timestamp(
        first
    )


def test_the_same_story_from_two_providers_is_kept_twice(archive) -> None:
    """Two arrival times are two observations. Collapsing them at write time
    would destroy the timing information the archive exists to record."""
    archive.write(
        [
            event(provider="tiingo", retrieved=NOW),
            event(provider="finnhub", retrieved=NOW + dt.timedelta(hours=3)),
        ]
    )
    assert len(archive.read()) == 2


def test_the_hash_distinguishes_providers() -> None:
    a = content_hash("tiingo", "Same headline", "https://x.com/1")
    b = content_hash("finnhub", "Same headline", "https://x.com/1")
    assert a != b


def test_the_hash_ignores_whitespace_and_case() -> None:
    a = content_hash("tiingo", "Apple beats earnings", "https://x.com/1")
    b = content_hash("tiingo", "  APPLE   BEATS  earnings ", "https://x.com/1")
    assert a == b


# -- storage -----------------------------------------------------------------


def test_partitions_are_by_retrieval_month(archive) -> None:
    archive.write(
        [
            event(retrieved=dt.datetime(2026, 1, 15, tzinfo=dt.UTC),
                  url="https://example.com/jan"),
            event(retrieved=dt.datetime(2026, 2, 15, tzinfo=dt.UTC),
                  url="https://example.com/feb"),
        ]
    )
    assert archive.partitions() == ["2026-01", "2026-02"]


def test_reading_an_empty_archive_returns_the_schema(archive) -> None:
    frame = archive.read()
    assert frame.empty
    assert list(frame.columns) == ARCHIVE_COLUMNS


def test_reads_can_be_filtered_by_provider(archive) -> None:
    archive.write(
        [
            event(provider="tiingo", url="https://example.com/1"),
            event(provider="finnhub", url="https://example.com/2"),
        ]
    )
    assert len(archive.read(provider="finnhub")) == 1


def test_every_column_is_written(archive) -> None:
    archive.write([event()])
    assert list(archive.read().columns) == ARCHIVE_COLUMNS


def test_usable_depth_compares_utc_to_utc(archive) -> None:
    """Regression. `archiving_began` is the UTC date of the earliest retrieval,
    and it was compared against a *local* `date.today()`. On the evening this
    was found local was 2026-09-04 while UTC was already 2026-09-05, so the
    archive reported -1 days of history. The error is invisible for most of the
    day and appears every evening west of Greenwich.
    """
    archive.write(
        [
            event(
                published=dt.datetime(2020, 1, 1, tzinfo=dt.UTC),
                retrieved=dt.datetime.now(dt.UTC),
                url="https://example.com/tonight",
            )
        ]
    )
    assert archive.coverage().point_in_time_days >= 0


def test_usable_depth_is_never_negative(archive) -> None:
    """A negative span is not a meaningful answer to 'how much history do we
    have', and the floor makes any future clock mistake obvious rather than
    arithmetic."""
    from jarvis.storage.event_archive import CoverageReport

    tomorrow = dt.datetime.now(dt.UTC).date() + dt.timedelta(days=5)
    report = CoverageReport(archiving_began=tomorrow)
    assert report.point_in_time_days == 0
