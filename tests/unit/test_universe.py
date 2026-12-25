"""Point-in-time universe construction and survivorship guards.

Offline: fixtures build a small Parquet file directly rather than downloading
the 100k-row supported-ticker list.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from jarvis.storage.universe import (
    RESEARCH_START_FLOOR,
    SCHEMA_COLUMNS,
    UniverseError,
    UniverseRepository,
)

# A miniature universe with the shapes that matter: a survivor, an acquisition,
# a bankruptcy that moved to the pink sheets, an ETF, and a mutual fund.
#: "Still listed", expressed relative to the run.
#:
#: These rows previously hard-coded 2026-09-01 for every live name. The audit
#: calls a security dead when its last seen date is more than a week old, so on
#: 2026-09-08 the clock quietly reclassified AAPL and SPY as delisted and two
#: tests began failing on a fixture that had not changed. A date literal
#: standing for "not dead yet" is a time bomb with a fuse the length of the gap
#: between writing it and reading it.
#:
#: Today is also what the production file actually carries: the universe stores
#: the last date a security was observed, not a sentinel in the future.
ALIVE = dt.date.today()

ROWS = [
    ("AAPL", "NASDAQ", "Stock", "USD", dt.date(1980, 12, 12), ALIVE),
    ("SPY", "NYSE", "ETF", "USD", dt.date(1993, 1, 29), ALIVE),
    ("TWTR", "NYSE", "Stock", "USD", dt.date(2013, 11, 7), dt.date(2022, 10, 28)),
    ("ATVI", "NASDAQ", "Stock", "USD", dt.date(1993, 10, 25), dt.date(2023, 10, 13)),
    # Terminal exchange is PINK, but it traded on NASDAQ until 2023.
    ("SIVBQ", "PINK", "Stock", "USD", dt.date(1990, 3, 26), dt.date(2026, 8, 31)),
    ("VFIAX", "NMFQS", "Mutual Fund", "USD", dt.date(2000, 11, 13), ALIVE),
    ("600000", "SHG", "Stock", "CNY", dt.date(1999, 11, 10), ALIVE),
    # Shanghai B-share: quoted in USD, so the currency filter alone misses it.
    ("900901", "SHGB", "Stock", "USD", dt.date(1999, 11, 10), ALIVE),
    # Foreign cross-listing, identified by the venue suffix.
    ("04I:BE", "BE", "Stock", "USD", dt.date(2010, 1, 1), ALIVE),
    # A US OTC name that is NOT foreign and must be kept.
    ("AAAIF", "OTCMKTS", "Stock", "USD", dt.date(2005, 1, 1), ALIVE),
]


@pytest.fixture
def repo(tmp_path) -> UniverseRepository:
    r = UniverseRepository(tmp_path)
    frame = pd.DataFrame.from_records(ROWS, columns=SCHEMA_COLUMNS)
    frame.to_parquet(r.path, index=False)
    return r


# -- point-in-time membership ----------------------------------------------


def test_universe_includes_securities_that_later_died(repo) -> None:
    """The entire purpose. TWTR was listed in 2015 and must appear."""
    names = repo.listed_on(dt.date(2015, 6, 30))
    assert "TWTR" in names
    assert "ATVI" in names


def test_universe_excludes_securities_not_yet_listed(repo) -> None:
    assert "TWTR" not in repo.listed_on(dt.date(2010, 1, 1))


def test_universe_excludes_securities_already_delisted(repo) -> None:
    assert "TWTR" not in repo.listed_on(dt.date(2024, 1, 1))
    assert "ATVI" not in repo.listed_on(dt.date(2024, 1, 1))


def test_delisting_boundary_is_inclusive(repo) -> None:
    """A security is in the universe on its final trading day."""
    assert "TWTR" in repo.listed_on(dt.date(2022, 10, 28))
    assert "TWTR" not in repo.listed_on(dt.date(2022, 10, 29))


def test_mutual_funds_and_foreign_currency_are_excluded(repo) -> None:
    names = repo.listed_on(dt.date(2020, 1, 1))
    assert "VFIAX" not in names   # not tradeable at this broker
    assert "600000" not in names  # CNY


def test_etfs_are_included(repo) -> None:
    assert "SPY" in repo.listed_on(dt.date(2020, 1, 1))


def test_usd_quoted_foreign_shares_are_excluded(repo) -> None:
    """Shanghai B-shares trade in USD, so currency alone does not catch them."""
    names = repo.listed_on(dt.date(2020, 1, 1))
    assert "900901" not in names


def test_foreign_cross_listings_are_excluded(repo) -> None:
    assert "04I:BE" not in repo.listed_on(dt.date(2020, 1, 1))


def test_us_otc_names_are_kept(repo) -> None:
    """Excluding foreign venues must not become an excuse to drop US OTC.

    OTC is where failed US companies land, so removing it would restore the
    survivorship bias that keeping PINK was meant to avoid.
    """
    assert "AAAIF" in repo.listed_on(dt.date(2020, 1, 1))
    assert "SIVBQ" in repo.listed_on(dt.date(2020, 1, 1))


# -- the exchange trap ------------------------------------------------------


def test_exchange_filter_is_refused_for_historical_universes(repo) -> None:
    """Filtering by a terminal exchange reintroduces survivorship bias."""
    with pytest.raises(UniverseError, match="CURRENT venue"):
        repo.listed_on(dt.date(2015, 6, 30), exchanges=["NASDAQ", "NYSE"])


def test_failed_company_survives_the_default_universe(repo) -> None:
    """SVB traded on NASDAQ in 2015; its row says PINK because it later failed.

    Excluding it would remove exactly the outcome a strategy needed to avoid.
    """
    assert "SIVBQ" in repo.listed_on(dt.date(2015, 6, 30))


def test_exchange_filter_is_allowed_when_explicitly_opted_into(repo) -> None:
    """A present-day screen may use it, because then the column is accurate."""
    names = repo.listed_on(
        dt.date(2026, 8, 31),
        exchanges=["NASDAQ"],
        allow_exchange_filter=True,
    )
    assert "AAPL" in names
    assert "SIVBQ" not in names


# -- lifespan and death -----------------------------------------------------


def test_lifespan_reports_listing_and_delisting(repo) -> None:
    assert repo.lifespan("TWTR") == (dt.date(2013, 11, 7), dt.date(2022, 10, 28))


def test_unknown_ticker_has_no_lifespan(repo) -> None:
    assert repo.lifespan("NOPE") is None
    assert repo.is_dead("NOPE") is None


def test_death_is_evaluated_as_of_a_date(repo) -> None:
    assert repo.is_dead("TWTR", dt.date(2020, 1, 1)) is False
    assert repo.is_dead("TWTR", dt.date(2024, 1, 1)) is True


def test_delisted_between_finds_the_window(repo) -> None:
    dead = repo.delisted_between(dt.date(2023, 1, 1), dt.date(2023, 12, 31))
    assert dead == ["ATVI"]


# -- survivorship auditing --------------------------------------------------


def test_audit_flags_a_historical_universe_with_no_dead_names(repo) -> None:
    audit = repo.survivorship_audit(["AAPL", "SPY"], dt.date(2015, 6, 30))
    assert audit["auditable"] is True
    assert audit["survivorship_clean"] is False
    assert "survivorship-biased" in audit["warning"]


def test_audit_does_not_cry_wolf_on_a_present_day_screen(repo) -> None:
    """Today's universe has no dead names because nothing has died yet.

    Warning about that would fire on every live screen and train the operator
    to ignore the one signal this check exists to raise.
    """
    audit = repo.survivorship_audit(["AAPL", "SPY"], dt.date.today())
    assert audit["auditable"] is False
    assert audit["survivorship_clean"] is None
    assert audit["warning"] == ""


def test_audit_accepts_a_universe_containing_dead_names(repo) -> None:
    audit = repo.survivorship_audit(
        ["AAPL", "SPY", "TWTR", "ATVI"], dt.date(2015, 6, 30)
    )
    assert audit["survivorship_clean"] is True
    assert audit["warning"] == ""
    assert audit["supplied_that_later_died"] == 2


def test_audit_reports_names_absent_from_that_day(repo) -> None:
    audit = repo.survivorship_audit(["AAPL", "TWTR"], dt.date(2010, 1, 1))
    assert "TWTR" in audit["not_listed_that_day"]


# -- research floor ---------------------------------------------------------


def test_pre_2010_backtests_are_warned_about(repo) -> None:
    warning = repo.research_floor_warning(dt.date(2005, 1, 1))
    assert "irreducible" in warning


def test_modern_backtests_are_not_warned_about(repo) -> None:
    assert repo.research_floor_warning(dt.date(2015, 1, 1)) == ""
    assert dt.date(2010, 1, 1) == RESEARCH_START_FLOOR


# -- ingest -----------------------------------------------------------------


def test_missing_universe_file_is_an_explicit_error(tmp_path) -> None:
    with pytest.raises(UniverseError, match="universe refresh"):
        UniverseRepository(tmp_path).listed_on(dt.date(2020, 1, 1))


def test_parser_handles_the_published_csv_shape() -> None:
    import io
    import zipfile

    csv_text = (
        "ticker,exchange,assetType,priceCurrency,startDate,endDate\n"
        "AAPL,NASDAQ,Stock,USD,1980-12-12,2026-09-01\n"
        "BADROW,NYSE,Stock,USD,,\n"
        "twtr,NYSE,Stock,USD,2013-11-07,2022-10-28\n"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("supported_tickers.csv", csv_text)

    frame = UniverseRepository.parse_supported_tickers(buf.getvalue())
    assert list(frame["ticker"]) == ["AAPL", "TWTR"]  # uppercased, dateless dropped
    assert frame.iloc[1]["end_date"] == dt.date(2022, 10, 28)
