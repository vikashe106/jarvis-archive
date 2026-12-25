"""A permanent, point-in-time archive of everything we ever retrieved.

Section 42. News providers serve a shallow and shifting window: Tiingo's news
history is far shorter than its price history, Marketaux has a small daily
quota, and none of them will tell you in 2030 what their feed said on a Tuesday
in 2026. That window only ever closes. So every item retrieved is stored
permanently from now on, and the archive slowly becomes a dataset nobody can
sell us.

The distinction that makes this worth anything, and the one most event studies
get wrong:

**`retrieval_time` is the availability bound, not `published_at`.** An article
published in 2020 that we downloaded today was not available to us in 2020. Our
own archive is the only thing that can prove when we actually had something,
and a backtest that treats a backfilled article as though it were live is
manufacturing foresight out of a download date.

`available_at()` therefore gates on retrieval time and there is no parameter to
relax it. The consequence is deliberately uncomfortable: **backfilled history is
not point-in-time usable, and the archive's usable depth starts the day we
started archiving.** `coverage()` reports both numbers separately so the
difference cannot be quietly ignored, and section 43 hangs its data gate on the
second one.

Storage is append-only Parquet partitioned by retrieval month. Nothing is ever
deleted or rewritten: an archive that can be edited is not evidence about the
past, and a rewritten one cannot be distinguished from a correct one.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from jarvis.core.clock import utc_now

__all__ = [
    "ARCHIVE_COLUMNS",
    "ArchivedEvent",
    "CoverageReport",
    "EventArchive",
    "content_hash",
]

ARCHIVE_COLUMNS = [
    "content_hash",
    "provider",
    "provider_article_id",
    "headline",
    "summary",
    "url",
    "tickers",
    "published_at",
    "retrieval_time",
    "event_type",
    "sentiment",
    "source_name",
    "raw",
]


def content_hash(provider: str, headline: str, url: str | None) -> str:
    """Stable identity for an item, so re-fetching does not duplicate it.

    Deliberately includes the provider. The same story reaching us through two
    feeds is two observations with two different arrival times, and collapsing
    them would destroy the timing information that is the point of the archive.
    Cross-provider deduplication belongs downstream in `MarketEvent`, where it
    can be reversed; doing it at write time cannot.
    """
    blob = json.dumps(
        [provider.strip().lower(), " ".join(headline.lower().split()), (url or "").strip()],
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class ArchivedEvent:
    """One retrieved item, with the two timestamps that matter kept apart."""

    provider: str
    headline: str
    retrieval_time: dt.datetime
    published_at: dt.datetime | None = None
    summary: str = ""
    url: str | None = None
    tickers: tuple[str, ...] = ()
    provider_article_id: str = ""
    event_type: str = "UNCLASSIFIED"
    sentiment: float | None = None
    source_name: str = ""
    raw: str = ""

    @property
    def content_hash(self) -> str:
        return content_hash(self.provider, self.headline, self.url)

    @property
    def lag_seconds(self) -> float | None:
        """How long after publication we actually saw it.

        Worth keeping: a feed whose lag suddenly grows is a feed that has
        started failing, and that is invisible if only publication time is
        stored.
        """
        if self.published_at is None:
            return None
        return (self.retrieval_time - self.published_at).total_seconds()

    @property
    def is_backfilled(self) -> bool:
        """Retrieved more than a day after publication.

        Backfilled items are real history and are NOT evidence about what we
        knew at publication time. Flagged rather than dropped, because they are
        still useful for measuring what a feed covers.
        """
        lag = self.lag_seconds
        return lag is not None and lag > 86_400

    def to_row(self) -> dict[str, Any]:
        return {
            "content_hash": self.content_hash,
            "provider": self.provider,
            "provider_article_id": self.provider_article_id,
            "headline": self.headline,
            "summary": self.summary,
            "url": self.url or "",
            "tickers": ",".join(self.tickers),
            "published_at": self.published_at,
            "retrieval_time": self.retrieval_time,
            "event_type": self.event_type,
            "sentiment": self.sentiment,
            "source_name": self.source_name,
            "raw": self.raw,
        }


@dataclass
class CoverageReport:
    """What the archive holds, and how much of it is point-in-time usable."""

    total_items: int = 0
    by_provider: dict[str, int] = field(default_factory=dict)
    first_publication: dt.date | None = None
    last_publication: dt.date | None = None
    archiving_began: dt.date | None = None
    live_captured: int = 0
    backfilled: int = 0
    timing_unknown: int = 0
    capture_weeks: int = 0
    last_live_capture: dt.date | None = None
    distinct_tickers: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def point_in_time_days(self) -> int:
        """Days of history we can honestly use in a backtest.

        Measured from when archiving began, not from the oldest publication
        date. This is usually a much smaller and much less flattering number.

        Both sides are UTC. `archiving_began` is the UTC date of the earliest
        retrieval, and comparing it against a *local* `date.today()` reported
        -1 days of history on the evening this was found -- local was
        2026-09-04 while UTC was already 2026-09-05. The error is invisible for
        most of the day and appears every evening west of Greenwich, which is
        the worst way for a bug to behave.

        Clamped at zero as well. A negative span is never a meaningful answer
        to "how much history do we have", and floor makes the failure of any
        future clock mistake obvious rather than arithmetic.
        """
        if self.archiving_began is None:
            return 0
        end = self.last_live_capture or utc_now().date()
        return max((end - self.archiving_began).days, 0)

    def meets_gate(self, *, min_days: int = 365, min_items: int = 5_000) -> bool:
        """Section 43. Whether a news strategy may be statistically approved.

        Deliberately strict. A news strategy validated on a few months of
        point-in-time data is validated on one regime, and the headline count
        matters as much as the span because a year of thin coverage is not a
        year of evidence.
        """
        return (self.point_in_time_days >= min_days and self.live_captured >= min_items
                and self.capture_weeks >= (min_days + 6) // 7)

    def render(self) -> str:
        lines = [
            "EVENT ARCHIVE COVERAGE",
            "=" * 72,
            f"  total items            {self.total_items:,}",
            f"  distinct tickers       {self.distinct_tickers:,}",
            f"  publication span       {self.first_publication} .. {self.last_publication}",
            "",
            "  POINT-IN-TIME USABLE (what a backtest may see)",
            f"    archiving began      {self.archiving_began}",
            f"    UTC weeks observed   {self.capture_weeks}",
            f"    usable depth         {self.point_in_time_days} days",
            f"    captured live        {self.live_captured:,}",
            f"    backfilled           {self.backfilled:,}  (real history, NOT point-in-time)",
            "",
            "  by provider:",
        ]
        lines.extend(
            f"    {p:<16} {n:>8,}"
            for p, n in sorted(self.by_provider.items(), key=lambda kv: -kv[1])
        )
        gate = self.meets_gate()
        lines.extend(
            [
                "",
                f"  SECTION 43 DATA GATE: {'PASSED' if gate else 'NOT PASSED'}",
            ]
        )
        if not gate:
            lines.append(
                "    A news strategy cannot be statistically approved yet. "
                "Needs 365 days"
            )
            lines.append(
                "    of point-in-time depth and 5,000 live-captured items."
            )
        lines.extend(f"  note  {n}" for n in self.notes)
        return "\n".join(lines)


class EventArchive:
    """Append-only store of retrieved events, partitioned by retrieval month."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _partition(self, when: dt.datetime) -> Path:
        return self.root / f"{when.year:04d}-{when.month:02d}.parquet"

    def known_hashes(self) -> set[str]:
        """Every hash already held, across ALL partitions.

        Deduplication has to span partitions, not just the target one. A
        refetch in a later month lands in a different file, so a per-partition
        check would store the article twice with the LATER retrieval time
        attached -- destroying the record of when we first had it, which is the
        one thing this archive exists to prove.
        """
        seen: set[str] = set()
        for path in self.root.glob("*.parquet"):
            try:
                seen.update(pd.read_parquet(path, columns=["content_hash"])["content_hash"])
            except (OSError, ValueError, KeyError):
                continue
        return seen

    def write(self, events: Iterable[ArchivedEvent]) -> int:
        """Append events, skipping ones already held. Returns rows added.

        Existing rows always win. A later fetch of the same article carries a
        later retrieval time, and overwriting would move the arrival timestamp
        forward -- quietly destroying the only evidence of when we first had
        it, which is the entire value of the archive.
        """
        grouped: dict[Path, list[dict[str, Any]]] = {}
        for event in events:
            grouped.setdefault(self._partition(event.retrieval_time), []).append(
                event.to_row()
            )

        # Checked once across every partition, before anything is written.
        already = self.known_hashes()
        added = 0
        for path, rows in grouped.items():
            incoming = pd.DataFrame(rows)[ARCHIVE_COLUMNS].drop_duplicates(
                subset=["content_hash"], keep="first"
            )
            fresh = incoming[~incoming["content_hash"].isin(already)]
            if fresh.empty:
                continue
            # Existing rows always win, so a later fetch never moves an
            # arrival timestamp forward.
            already.update(fresh["content_hash"])
            if path.exists():
                combined = pd.concat([pd.read_parquet(path), fresh], ignore_index=True)
            else:
                combined = fresh
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                staged = Path(temp.name)
            try:
                combined.to_parquet(staged, index=False)
                staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)
            added += len(fresh)
        return added

    def read(
        self,
        start: dt.date | None = None,
        end: dt.date | None = None,
        provider: str | None = None,
    ) -> pd.DataFrame:
        """Everything held, optionally filtered. Filters on PUBLICATION date."""
        frames = [pd.read_parquet(p) for p in sorted(self.root.glob("*.parquet"))]
        if not frames:
            return pd.DataFrame(columns=ARCHIVE_COLUMNS)
        frame = pd.concat(frames, ignore_index=True)
        if provider is not None:
            frame = frame[frame["provider"] == provider]
        if start is not None:
            frame = frame[frame["published_at"] >= pd.Timestamp(start, tz="UTC")]
        if end is not None:
            frame = frame[frame["published_at"] <= pd.Timestamp(end, tz="UTC")]
        return frame.reset_index(drop=True)

    def available_at(
        self, as_of: dt.datetime, tickers: list[str] | None = None
    ) -> pd.DataFrame:
        """Everything we had ACTUALLY RETRIEVED by `as_of`.

        Gates on retrieval time, never on publication time, and there is no
        parameter to relax that. An article published in 2020 and downloaded
        today was not available to us in 2020, and treating it as though it
        were is how a news backtest manufactures foresight out of a download
        date.
        """
        frame = self.read()
        if frame.empty:
            return frame
        cutoff = pd.Timestamp(as_of)
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize("UTC")
        retrieved = pd.to_datetime(frame["retrieval_time"], utc=True, errors="coerce")
        published = pd.to_datetime(frame["published_at"], utc=True, errors="coerce")
        frame = frame[(published <= retrieved) & (retrieved <= cutoff)]
        if tickers:
            wanted = {t.upper() for t in tickers}
            frame = frame[
                frame["tickers"].fillna("").apply(
                    lambda s: bool(wanted & {t for t in s.split(",") if t})
                )
            ]
        return frame.reset_index(drop=True)

    def coverage(self) -> CoverageReport:
        frame = self.read()
        report = CoverageReport()
        if frame.empty:
            report.notes.append("archive is empty; nothing has been captured yet")
            return report

        published = pd.to_datetime(frame["published_at"], utc=True, errors="coerce")
        retrieved = pd.to_datetime(frame["retrieval_time"], utc=True, errors="coerce")

        report.total_items = len(frame)
        report.by_provider = frame["provider"].value_counts().to_dict()
        if published.notna().any():
            report.first_publication = published.min().date()
            report.last_publication = published.max().date()


        lag = (retrieved - published).dt.total_seconds()
        report.backfilled = int((lag > 86_400).sum())
        valid = lag.between(0, 86_400) & (retrieved <= utc_now())
        report.live_captured = int(valid.sum())
        report.timing_unknown = report.total_items - report.live_captured - report.backfilled
        if valid.any():
            report.capture_weeks = int(retrieved[valid].dt.strftime("%G-%V").nunique())
            report.archiving_began = retrieved[valid].min().date()
            report.last_live_capture = retrieved[valid].max().date()
        if report.timing_unknown:
            report.notes.append(f"{report.timing_unknown} missing/inconsistent timestamps excluded from live depth")

        tickers: set[str] = set()
        for value in frame["tickers"].fillna(""):
            tickers.update(t for t in value.split(",") if t)
        report.distinct_tickers = len(tickers)

        if report.backfilled > report.live_captured:
            report.notes.append(
                "most of this archive is backfilled, so most of it is NOT "
                "point-in-time usable however long its publication span looks"
            )
        return report

    def partitions(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.parquet"))
