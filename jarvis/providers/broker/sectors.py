"""Broker sector labels, translated into the one taxonomy JARVIS groups by.

`RiskManager.sector_of` classified the sector ETFs and nothing else, so every
ordinary equity fell into a single UNKNOWN bucket and `max_sector_pct` capped
the whole equity book as if it were one sector. Tighter than intended, never
looser, and the wrong shape: it would refuse a book spread across five real
sectors while permitting five names from one.

The broker's `get_equity_fundamentals` carries a sector for every listed name,
free and already an approved read-only call. It is not the same taxonomy: it is
the FactSet economic-sector scheme, which files XOM under "Energy Minerals"
where `sic.py` and the fund map both say "Energy". Adopting the broker's strings
directly would put XLE and XOM in different buckets while they hold the same
risk, which is worse than not classifying at all -- a concentration limit whose
buckets disagree is not a limit.

So everything is translated to the eleven canonical labels the rest of the
system already uses.

**Where the two schemes genuinely disagree**, and what is done about it:

- FactSet keeps REITs under `Finance`; GICS gave Real Estate its own sector in
  2016. A book long five REITs is concentrated in property, not in banks, so
  `industry` is consulted to split them back out.
- FactSet files broadcasting, movies and publishing under `Consumer Services`,
  which GICS moved to Communication Services in 2018. Same treatment.
- `Consumer Non-Durables` mixes food and beverage (Staples) with apparel
  (Discretionary). Apparel is redirected by industry; the rest defaults to
  Staples.

Everything else maps one-to-one. Anything unrecognised stays UNKNOWN rather
than being guessed into a bucket, because a wrong sector is worse than an
honest one: it silently raises the true concentration in whatever it was
actually part of.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jarvis.paths import reference

SECTOR_UNKNOWN = "UNKNOWN"
# Same sentinel, named for readers who are grouping by industry rather than
# sector. Kept as one string so the two can never drift apart.
UNKNOWN_GROUP = SECTOR_UNKNOWN

DEFAULT_STORE_PATH = reference("sectors.json")

# FactSet economic sector -> canonical (GICS-style) label.
BROKER_SECTOR_TO_CANONICAL: dict[str, str] = {
    "commercial services": "Industrials",
    "communications": "Communication Services",
    "consumer durables": "Consumer Discretionary",
    "consumer non-durables": "Consumer Staples",
    "consumer services": "Consumer Discretionary",
    "distribution services": "Industrials",
    "electronic technology": "Technology",
    "energy minerals": "Energy",
    "finance": "Financials",
    "health services": "Healthcare",
    "health technology": "Healthcare",
    "industrial services": "Industrials",
    "non-energy minerals": "Materials",
    "process industries": "Materials",
    "producer manufacturing": "Industrials",
    "retail trade": "Consumer Discretionary",
    "technology services": "Technology",
    "transportation": "Industrials",
    "utilities": "Utilities",
    # Deliberately unmapped: "Miscellaneous" and "Government" carry no sector
    # information, and inventing one would be a guess wearing a label.
}

# Substrings checked against `industry`, in order, before the sector mapping.
# These are the cases where the two schemes place the same company in
# different sectors, not merely under different names.
INDUSTRY_OVERRIDES: tuple[tuple[str, str], ...] = (
    ("real estate investment trust", "Real Estate"),
    ("real estate development", "Real Estate"),
    ("real estate", "Real Estate"),
    ("broadcasting", "Communication Services"),
    ("cable/satellite tv", "Communication Services"),
    ("movies/entertainment", "Communication Services"),
    ("publishing", "Communication Services"),
    ("advertising/marketing", "Communication Services"),
    ("apparel/footwear", "Consumer Discretionary"),
    ("apparel/footwear retail", "Consumer Discretionary"),
)


def canonical_sector(sector: str | None, industry: str | None = None) -> str:
    """Translate a broker sector/industry pair to a canonical label.

    `industry` is consulted first, and only for the handful of cases where the
    two taxonomies disagree about the sector rather than about its name.
    """
    trade = (industry or "").strip().lower()
    if trade:
        for needle, canonical in INDUSTRY_OVERRIDES:
            if needle in trade:
                return canonical

    key = (sector or "").strip().lower()
    return BROKER_SECTOR_TO_CANONICAL.get(key, SECTOR_UNKNOWN)


def parse_fundamentals_sectors(payload: Any) -> dict[str, str]:
    """Symbol -> canonical sector from a `get_equity_fundamentals` payload.

    Symbols whose sector does not translate are omitted rather than stored as
    UNKNOWN, so a later run with a better mapping can fill them in instead of
    finding a cached negative sitting in the way.
    """
    rows: Any = payload
    if isinstance(rows, dict):
        rows = rows.get("data", rows)
    if isinstance(rows, dict):
        rows = rows.get("results", [])
    if not isinstance(rows, list):
        return {}

    out: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        symbol = str(row.get("symbol") or "").strip().upper()
        if not symbol:
            continue
        canonical = canonical_sector(row.get("sector"), row.get("industry"))
        if canonical != SECTOR_UNKNOWN:
            out[symbol] = canonical
    return out


class SectorStore:
    """A cached symbol -> sector map, read by the concentration limit.

    Kept on disk rather than fetched per decision. A sector changes on the
    order of never, and a risk limit that needs a network call to know which
    bucket a position is in would fail exactly when the network does.
    """

    def __init__(self, mapping: dict[str, str] | None = None) -> None:
        self._map = {k.strip().upper(): v for k, v in (mapping or {}).items()}

    def __len__(self) -> int:
        return len(self._map)

    def get(self, symbol: str) -> str | None:
        return self._map.get(symbol.strip().upper())

    def update(self, mapping: dict[str, str]) -> int:
        """Merge in new entries. Returns how many symbols were added or moved."""
        changed = 0
        for symbol, sector in mapping.items():
            key = symbol.strip().upper()
            if self._map.get(key) != sector:
                self._map[key] = sector
                changed += 1
        return changed

    def as_dict(self) -> dict[str, str]:
        return dict(sorted(self._map.items()))

    @classmethod
    def load(cls, path: Path | str = DEFAULT_STORE_PATH) -> SectorStore:
        """Load the cache, or an empty store if there is none.

        A missing file is not an error. It means nothing is classified yet, and
        the limit falls back to treating names as UNKNOWN -- which is the
        conservative behaviour it had before this module existed.

        Two on-disk shapes are accepted. The one already in the repository maps
        each symbol to a record carrying its CIK, SIC code and derived sector;
        the flat `{"sectors": {symbol: sector}}` shape is what `save` writes.
        Reading both means the existing 8,826-symbol map works untouched.

        A stored `UNKNOWN` is treated as absent rather than as a classification,
        so a later enrichment pass fills it in instead of finding a cached
        negative sitting in the way.
        """
        p = Path(path)
        if not p.exists():
            return cls()
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(raw, dict):
            return cls()

        sectors = raw.get("sectors") if isinstance(raw.get("sectors"), dict) else raw
        out: dict[str, str] = {}
        for symbol, value in sectors.items():
            if isinstance(value, dict):
                value = value.get("sector")
            if not isinstance(value, str):
                continue
            value = value.strip()
            if value and value != SECTOR_UNKNOWN:
                out[str(symbol)] = value
        return cls(out)

    def save(self, path: Path | str = DEFAULT_STORE_PATH) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps({"sectors": self.as_dict()}, indent=2) + "\n",
            encoding="utf-8",
        )


BROKER_STORE_PATH = DEFAULT_STORE_PATH.with_name("sectors_broker.json")

_CACHE: SectorStore | None = None


def sector_store(*, reload: bool = False) -> SectorStore:
    """The process-wide store, loaded once.

    Two files, in precedence order. The deterministic SIC-derived map wins;
    broker-derived entries only fill symbols it has no opinion on. SIC is
    offline and reproducible, so a decision can be replayed months later and
    reach the same bucket, whereas the broker's classification is a live
    third-party opinion that can change under us. Letting it settle
    disagreements would make a risk limit's history unreproducible.

    The overlay is applied here rather than left as a merge step, because a
    manual merge is exactly the kind of thing that gets forgotten -- which is
    how the SIC map came to sit on disk wired to nothing in the first place.
    """
    global _CACHE
    if _CACHE is None or reload:
        primary = SectorStore.load(DEFAULT_STORE_PATH)
        overlay = SectorStore.load(BROKER_STORE_PATH)
        merged = {
            k: v for k, v in overlay.as_dict().items() if primary.get(k) is None
        }
        primary.update(merged)
        _CACHE = primary
    return _CACHE


# -- industry, one level finer ------------------------------------------------


class IndustryStore(SectorStore):
    """Symbol to industry, read from the same file as the sector map.

    `max_industry_pct` is the last concentration limit that enforced nothing.
    It matters separately from the sector cap because five pharmaceutical names
    are one bet on drug pricing and one FDA calendar, while the sector limit
    counts them against a Healthcare bucket that also holds hospitals, insurers
    and device makers.

    The label is the SIC description already stored beside each symbol's
    sector -- 397 distinct values across the universe, which is a usable
    granularity and needs no new data.
    """

    @classmethod
    def load(cls, path: Path | str = DEFAULT_STORE_PATH) -> IndustryStore:
        p = Path(path)
        if not p.exists():
            return cls()
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(raw, dict):
            return cls()

        out: dict[str, str] = {}
        for symbol, value in raw.items():
            if not isinstance(value, dict):
                continue
            label = value.get("sic_description")
            if isinstance(label, str) and label.strip():
                out[str(symbol)] = label.strip()
        return cls(out)


_INDUSTRY_CACHE: IndustryStore | None = None


def industry_store(*, reload: bool = False) -> IndustryStore:
    global _INDUSTRY_CACHE
    if _INDUSTRY_CACHE is None or reload:
        _INDUSTRY_CACHE = IndustryStore.load()
    return _INDUSTRY_CACHE
