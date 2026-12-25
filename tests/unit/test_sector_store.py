"""Sector classification, and the one property a concentration limit needs.

`max_sector_pct` only means anything if economically similar names land in the
same bucket. Before this, `sector_of` classified the sector ETFs and nothing
else, so XLE was Energy and XOM was UNKNOWN -- the same oil exposure counted
against two different caps, and 3,618 liquid names shared one bucket.

A full SIC-derived map was already on disk at data/reference/sectors.json,
built earlier in the project and never wired to anything.
"""

from __future__ import annotations

import json

import pytest

from jarvis.providers.broker.sectors import (
    SECTOR_UNKNOWN,
    SectorStore,
    canonical_sector,
    parse_fundamentals_sectors,
)
from jarvis.risk.manager import RiskManager

# Trimmed from a real get_equity_fundamentals response, 2026-09-05.
FUNDAMENTALS = {
    "data": {
        "results": [
            {"symbol": "AAPL", "sector": "Electronic Technology",
             "industry": "Telecommunications Equipment"},
            {"symbol": "JPM", "sector": "Finance", "industry": "Major Banks"},
            {"symbol": "XOM", "sector": "Energy Minerals",
             "industry": "Integrated Oil"},
        ]
    }
}


# -- the taxonomies disagree, and the disagreement is the bug ----------------


def test_the_broker_taxonomy_is_translated_not_adopted() -> None:
    """The broker files XOM under "Energy Minerals" where the fund map and
    sic.py both say "Energy". Storing the broker's own string would put XLE and
    XOM in different buckets while they carry the same risk."""
    assert canonical_sector("Energy Minerals") == "Energy"
    assert canonical_sector("Electronic Technology") == "Technology"
    assert canonical_sector("Technology Services") == "Technology"
    assert canonical_sector("Finance") == "Financials"
    assert canonical_sector("Health Technology") == "Healthcare"
    assert canonical_sector("Health Services") == "Healthcare"
    assert canonical_sector("Retail Trade") == "Consumer Discretionary"
    assert canonical_sector("Producer Manufacturing") == "Industrials"


def test_translation_is_case_and_whitespace_insensitive() -> None:
    assert canonical_sector("  energy minerals ") == "Energy"


def test_the_two_real_taxonomy_splits_are_handled_by_industry() -> None:
    """FactSet keeps REITs under Finance and broadcasters under Consumer
    Services; GICS gave both their own homes. A book long five REITs is
    concentrated in property, not in banks."""
    assert canonical_sector("Finance", "Real Estate Investment Trusts") == "Real Estate"
    assert canonical_sector("Consumer Services", "Broadcasting") == "Communication Services"
    assert canonical_sector("Consumer Services", "Movies/Entertainment") == "Communication Services"


def test_industry_only_overrides_where_the_schemes_actually_differ() -> None:
    """A bank is still a bank. The override list is for sector disagreements,
    not a second classifier."""
    assert canonical_sector("Finance", "Major Banks") == "Financials"
    assert canonical_sector("Consumer Services", "Restaurants") == "Consumer Discretionary"


def test_uninformative_broker_sectors_stay_unknown() -> None:
    """"Miscellaneous" and "Government" carry no sector information, and
    inventing one would be a guess wearing a label."""
    for sector in ("Miscellaneous", "Government", "", None, "Nonsense"):
        assert canonical_sector(sector) == SECTOR_UNKNOWN


# -- parsing ------------------------------------------------------------------


def test_a_fundamentals_payload_becomes_canonical_sectors() -> None:
    assert parse_fundamentals_sectors(FUNDAMENTALS) == {
        "AAPL": "Technology",
        "JPM": "Financials",
        "XOM": "Energy",
    }


def test_untranslatable_rows_are_omitted_rather_than_cached_as_unknown() -> None:
    """A cached negative would sit in the way of a later pass with a better
    mapping."""
    payload = {"data": {"results": [{"symbol": "ZZZ", "sector": "Miscellaneous"}]}}
    assert parse_fundamentals_sectors(payload) == {}


def test_shapeless_payloads_do_not_raise() -> None:
    for payload in (None, [], {}, {"data": {}}, {"data": {"results": "x"}}):
        assert parse_fundamentals_sectors(payload) == {}


# -- the store ----------------------------------------------------------------


def test_the_repository_map_shape_is_read_as_is(tmp_path) -> None:
    """The 8,826-symbol file already in the repo maps each symbol to a record,
    not to a bare string. Reading it required no migration."""
    p = tmp_path / "sectors.json"
    p.write_text(
        json.dumps(
            {
                "AAL": {"cik": "0000006201", "sic": "4512", "sector": "Industrials"},
                "AAPL": {"cik": "0000320193", "sic": "3571", "sector": "Technology"},
            }
        ),
        encoding="utf-8",
    )
    store = SectorStore.load(p)
    assert store.get("AAPL") == "Technology"
    assert store.get("aal") == "Industrials"


def test_the_flat_shape_round_trips(tmp_path) -> None:
    p = tmp_path / "sectors.json"
    SectorStore({"XOM": "Energy"}).save(p)
    assert SectorStore.load(p).get("XOM") == "Energy"


def test_a_stored_unknown_is_treated_as_absent(tmp_path) -> None:
    """Otherwise an enrichment pass finds a cached negative in the way."""
    p = tmp_path / "sectors.json"
    p.write_text(json.dumps({"ZZZ": {"sector": "UNKNOWN"}}), encoding="utf-8")
    assert SectorStore.load(p).get("ZZZ") is None


def test_a_missing_file_is_an_empty_store_not_an_error(tmp_path) -> None:
    """Nothing classified is the conservative state the limit had before this
    module existed. Raising here would take the risk gate down with it."""
    assert len(SectorStore.load(tmp_path / "absent.json")) == 0


def test_a_corrupt_file_is_an_empty_store_not_an_error(tmp_path) -> None:
    p = tmp_path / "sectors.json"
    p.write_text("{ this is not json", encoding="utf-8")
    assert len(SectorStore.load(p)) == 0


def test_update_reports_what_actually_changed() -> None:
    store = SectorStore({"XOM": "Energy"})
    assert store.update({"XOM": "Energy"}) == 0
    assert store.update({"XOM": "Materials", "CVX": "Energy"}) == 2


# -- precedence in the risk gate ---------------------------------------------


def test_a_fund_mandate_beats_the_cache() -> None:
    """A fund does not do anything; it holds things that do. XLE is Energy
    exposure whatever EDGAR files the trust under."""
    assert RiskManager.sector_of("XLE") == "Energy"


def test_a_declared_sector_beats_the_cache() -> None:
    """A caller passing one has said something the cache cannot know."""
    assert RiskManager.sector_of("AAPL", "Utilities") == "Utilities"


def test_the_cache_is_consulted_when_nothing_else_speaks() -> None:
    assert RiskManager.sector_of("AAPL") == "Technology"
    assert RiskManager.sector_of("JPM") == "Financials"


def test_an_unlisted_symbol_is_still_unknown() -> None:
    assert RiskManager.sector_of("NOTAREALTICKERXYZ") == SECTOR_UNKNOWN


# -- the property the limit actually depends on ------------------------------


def test_an_etf_and_its_constituents_share_a_bucket() -> None:
    """The whole point. Before this, XLE was Energy and XOM was UNKNOWN, so the
    same oil exposure counted against two different caps and the limit could be
    doubled without breaching either."""
    assert RiskManager.sector_of("XLE") == RiskManager.sector_of("XOM") == "Energy"
    assert RiskManager.sector_of("XLV") == RiskManager.sector_of("JNJ") == "Healthcare"


def test_sic_has_known_divergences_from_gics(request) -> None:
    """Recorded rather than hand-patched, because fixing the tickers I happened
    to look at would be overfitting to my own sample.

    SIC files soap and detergents under chemicals, so Procter & Gamble reads as
    Materials rather than Consumer Staples; and SIC predates the 2018 GICS move
    of media into Communication Services. Both are systematic, not random, and
    both mean the affected buckets are slightly wrong rather than absent. The
    limit still groups the great majority of names correctly, which is the
    property it needs.
    """
    assert RiskManager.sector_of("PG") == "Materials"  # GICS: Consumer Staples
    assert RiskManager.sector_of("DIS") == "Consumer Discretionary"  # GICS: Comm Svcs


@pytest.mark.parametrize("symbol", ["AAPL", "JPM", "XOM", "NVDA", "O"])
def test_ordinary_equities_no_longer_fall_into_one_bucket(symbol) -> None:
    assert RiskManager.sector_of(symbol) != SECTOR_UNKNOWN
