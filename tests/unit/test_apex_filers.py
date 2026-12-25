"""The reporting-currency registry, and the guard it replaces.

Ledger entry 46 has surfaced twice and both times a human caught it by
recognising a name at the top of a ranking. These tests are what makes the third
time impossible: the currency is now read from the filer's own declaration
rather than inferred from a ratio looking too large.

The most important assertions here are the negative ones. An unknown currency
must never be treated as USD, and a missing reference file must degrade to the
heuristic rather than silently passing every foreign filer through -- both of
those failures would restore the exact behaviour the module exists to remove,
and neither would be visible in any output.
"""

from __future__ import annotations

import json

import pytest

from jarvis.apex.conviction import score
from jarvis.apex.filers import FilerRegistry

PAYLOAD = [
    {
        "ticker": "tcom",
        "name": "Trip.com Group Ltd",
        "reportingCurrency": "cny",
        "isADR": True,
        "isActive": True,
    },
    {
        "ticker": "vist",
        "name": "Vista Energy",
        "reportingCurrency": "usd",
        "isADR": True,
        "isActive": True,
    },
    {
        "ticker": "msft",
        "name": "Microsoft Corporation",
        "reportingCurrency": "usd",
        "isADR": False,
        "isActive": True,
    },
    {
        "ticker": "gated",
        "name": "Gated Fields Inc",
        "reportingCurrency": "Field not available for free/evaluation",
        "isADR": None,
        "isActive": True,
    },
    {
        "ticker": "nullcur",
        "name": "No Currency Declared",
        "reportingCurrency": None,
        "isADR": False,
        "isActive": True,
    },
]

FOREIGN_RATIOS = {
    "earnings_yield": 1.090287,
    "ocf_yield": 0.470873,
    "book_to_market": 5.593818,
    "roe": 0.194909,
    "operating_margin": 0.20,
    "debt_to_equity": 0.8,
    "revenue_growth": 0.15,
    "earnings_growth": 0.2,
    "price": 60.0,
    "sma_200": 55.0,
    "volatility": 0.4,
    "beta": 1.2,
}

# The same company, with ratios that happen to look ordinary. This is the case
# the plausibility heuristic cannot see at all.
PLAUSIBLE_FOREIGN = dict(
    FOREIGN_RATIOS, earnings_yield=0.07, ocf_yield=0.09, book_to_market=0.8
)


@pytest.fixture
def registry() -> FilerRegistry:
    return FilerRegistry.from_payload(PAYLOAD)


class TestRegistry:
    def test_reads_declared_currency(self, registry) -> None:
        assert registry.reporting_currency("TCOM") == "cny"
        assert registry.reporting_currency("MSFT") == "usd"

    def test_case_insensitive(self, registry) -> None:
        assert registry.reporting_currency("tcom") == "cny"

    def test_flags_depositary_receipts(self, registry) -> None:
        assert registry.is_adr("TCOM") is True
        assert registry.is_adr("MSFT") is False

    def test_usd_and_adr_are_independent(self, registry) -> None:
        """VIST reports in USD and is still a receipt. Currency error and ADS
        scaling are two different faults and must not be conflated."""
        assert registry.usd_reporting("VIST") is True
        assert registry.is_adr("VIST") is True

    def test_gated_field_is_unknown_not_a_currency(self, registry) -> None:
        """Tiingo fills ungated-but-unavailable fields with a sentence."""
        assert registry.reporting_currency("GATED") is None
        assert registry.usd_reporting("GATED") is None

    def test_null_currency_is_unknown_not_usd(self, registry) -> None:
        assert registry.usd_reporting("NULLCUR") is None

    def test_absent_ticker_is_unknown_not_usd(self, registry) -> None:
        """The failure that would silently restore the bug."""
        assert registry.reporting_currency("NOSUCH") is None
        assert registry.usd_reporting("NOSUCH") is None
        assert registry.is_adr("NOSUCH") is None

    def test_missing_file_yields_an_empty_registry(self, tmp_path) -> None:
        """Degrades to the heuristic rather than passing foreign filers."""
        loaded = FilerRegistry.load(tmp_path / "absent.json")
        assert len(loaded) == 0
        assert loaded.usd_reporting("TCOM") is None

    def test_corrupt_file_yields_an_empty_registry(self, tmp_path) -> None:
        path = tmp_path / "meta.json"
        path.write_text("{not json", encoding="utf-8")
        assert len(FilerRegistry.load(path)) == 0

    def test_round_trips_from_disk(self, tmp_path) -> None:
        path = tmp_path / "meta.json"
        path.write_text(json.dumps(PAYLOAD), encoding="utf-8")
        assert FilerRegistry.load(path).reporting_currency("TCOM") == "cny"


class TestCurrencyGuardInScorecard:
    def test_foreign_filer_loses_its_market_cap_ratios(self) -> None:
        result = score("TCOM", reporting_currency="cny", **FOREIGN_RATIOS)
        assert "valuation" in result.missing
        assert any("files in CNY" in n for n in result.notes)

    def test_it_catches_what_the_heuristic_cannot(self) -> None:
        """A foreign filer whose ratios land INSIDE the plausible band. The
        heuristic sees nothing wrong here; the declared currency does."""
        heuristic_only = score("X", **PLAUSIBLE_FOREIGN)
        assert "valuation" not in heuristic_only.missing

        with_currency = score("X", reporting_currency="cny", **PLAUSIBLE_FOREIGN)
        assert "valuation" in with_currency.missing

    def test_quality_survives_because_the_currency_cancels(self) -> None:
        """ROE and margin are filing-over-filing. The currency divides out, and
        discarding them would throw away good evidence."""
        result = score("TCOM", reporting_currency="cny", **FOREIGN_RATIOS)
        assert "quality" not in result.missing
        assert "ROE 19.5%" in result.render()

    def test_usd_filer_is_untouched(self) -> None:
        result = score("MSFT", reporting_currency="usd", **PLAUSIBLE_FOREIGN)
        assert "valuation" not in result.missing
        assert not any("files in" in n for n in result.notes)

    def test_unknown_currency_falls_through_to_the_heuristic(self) -> None:
        """Unknown must not be treated as clean OR as foreign: the plausibility
        band is still the check, and it still fires on absurd ratios."""
        result = score("UNKNOWN", reporting_currency=None, **FOREIGN_RATIOS)
        assert "valuation" in result.missing
        assert any("implausible" in n for n in result.notes)
        assert not any("files in" in n for n in result.notes)

    def test_usd_adr_is_flagged_but_not_discarded(self) -> None:
        """An ADS ratio can misscale market cap even in USD -- it overstated ASX
        by 5.6x -- but many receipts are 1:1, so the band decides."""
        result = score("VIST", reporting_currency="usd", is_adr=True, **PLAUSIBLE_FOREIGN)
        assert "valuation" not in result.missing
        assert any("depositary receipt" in n for n in result.notes)

    def test_foreign_adr_reports_currency_not_ads(self) -> None:
        """When both apply, the currency is the decisive and larger fault; the
        note should not imply the ratios were merely distrusted."""
        result = score("TCOM", reporting_currency="cny", is_adr=True, **FOREIGN_RATIOS)
        assert any("files in CNY" in n for n in result.notes)
        assert not any("depositary receipt" in n for n in result.notes)


class TestTickerReuse:
    """763 of 19,520 tickers carry more than one row.

    A symbol outlives the company that held it. The file keeps both, and taking
    whichever came last frequently takes the delisted one -- which is how BZ,
    whose active row says Kanzhun Ltd / cny / ADR, was read as Boise Inc / usd /
    domestic and ranked inside the top ten on a 19.9% earnings yield.
    """

    REUSED = [
        {
            "ticker": "bz",
            "name": "Kanzhun Ltd",
            "reportingCurrency": "cny",
            "isADR": True,
            "isActive": True,
        },
        {
            "ticker": "bz",
            "name": "Boise Inc",
            "reportingCurrency": "usd",
            "isADR": False,
            "isActive": False,
        },
    ]

    def test_the_active_row_wins_regardless_of_file_order(self) -> None:
        registry = FilerRegistry.from_payload(self.REUSED)
        assert registry.reporting_currency("BZ") == "cny"
        assert registry.is_adr("BZ") is True
        assert registry.facts("BZ").name == "Kanzhun Ltd"

    def test_it_wins_when_the_active_row_comes_first_too(self) -> None:
        """Order must not decide the answer in either direction."""
        registry = FilerRegistry.from_payload(list(reversed(self.REUSED)))
        assert registry.reporting_currency("BZ") == "cny"

    def test_the_stale_row_is_not_merely_ignored_but_loses(self) -> None:
        """The whole failure was reading a defunct company's currency as the
        live one's, so the assertion worth making is about which won."""
        registry = FilerRegistry.from_payload(self.REUSED)
        assert registry.usd_reporting("BZ") is False

    def test_no_active_row_is_marked_stale_rather_than_trusted(self) -> None:
        dead = [dict(row, isActive=False) for row in self.REUSED]
        registry = FilerRegistry.from_payload(dead)
        facts = registry.facts("BZ")
        assert facts is not None
        assert facts.stale_identity is True
        assert "BZ" in registry.stale_identities()

    def test_a_single_active_row_is_not_marked_stale(self) -> None:
        registry = FilerRegistry.from_payload(PAYLOAD)
        assert registry.facts("MSFT").stale_identity is False
        assert registry.stale_identities() == []

    def test_the_reused_ticker_loses_its_market_cap_ratios(self) -> None:
        """End to end: the currency guard must now fire for BZ."""
        registry = FilerRegistry.from_payload(self.REUSED)
        result = score(
            "BZ",
            reporting_currency=registry.reporting_currency("BZ"),
            is_adr=registry.is_adr("BZ"),
            **FOREIGN_RATIOS,
        )
        assert "valuation" in result.missing
        assert any("files in CNY" in n for n in result.notes)


class TestFiledCurrencyIsTheSourceOfTruth:
    """The ticker-suffix inference that used to live here has been removed.

    It guessed foreign from a five-letter symbol ending in F, which is a real
    OTC convention and still wrong often enough to matter: Millicom (MLCMF) and
    ArcelorMittal (AMSYF) both tag USD. It existed only because the registry
    does not cover OTC foreign ordinaries.

    `jarvis.research.fundamentals.reporting_currency` reads the unit the filer
    actually tagged, answers for every company in the local cache, and resolves
    exactly the names the guess was invented for -- HGMCF as ZAR, ADZCF as EUR,
    MLCMF and AMSYF correctly as USD. A guess with a measured false-positive
    rate is worse than an honest unknown, so the guess is gone rather than
    demoted.
    """

    def test_a_declared_currency_discards_the_market_cap_ratios(self) -> None:
        result = score("HGMCF", reporting_currency="zar", **FOREIGN_RATIOS)
        assert "valuation" in result.missing
        assert any("files in ZAR" in n for n in result.notes)

    def test_a_usd_filer_with_an_f_suffix_keeps_them(self) -> None:
        """MLCMF is Millicom and tags USD. The old suffix rule discarded its
        valuation; the filed currency must not."""
        result = score("MLCMF", reporting_currency="usd", **PLAUSIBLE_FOREIGN)
        assert "valuation" not in result.missing

    def test_unknown_still_falls_through_to_the_band(self) -> None:
        result = score("MYSTERY", reporting_currency=None, **FOREIGN_RATIOS)
        assert "valuation" in result.missing
        assert any("implausible" in n for n in result.notes)


class TestPrimaryTickerMap:
    """Which ticker represents a CIK. First-wins was choosing badly for 9.7%.

    Two failures came out of alphabetical first-wins, and one fix removes both.
    """

    def test_prefers_the_traded_listing_over_an_otc_line(self) -> None:
        """Deutsche Bank was priced off ADZCF, an illiquid OTC foreign-ordinary
        line, rather than DB. Right company, wrong denominator."""
        from jarvis.research.fundamentals import primary_ticker_map

        chosen = primary_ticker_map(
            ["ADZCF", "DB"],
            {"ADZCF": "C1", "DB": "C1"}.get,
            {"ADZCF": 1e4, "DB": 5e8},
        )
        assert chosen["C1"] == "DB"

    def test_a_fund_stops_representing_its_issuers_cik(self) -> None:
        """An ETN files under the issuing bank's CIK, so AMJB was scored with
        JPMorgan's financials and returned a 56.8% earnings yield. Ranking by
        volume removes it without needing a rule about funds."""
        from jarvis.research.fundamentals import primary_ticker_map

        chosen = primary_ticker_map(
            ["AMJB", "JPM"],
            {"AMJB": "C2", "JPM": "C2"}.get,
            {"AMJB": 3e5, "JPM": 2e9},
        )
        assert chosen["C2"] == "JPM"

    def test_ties_keep_the_first_candidate(self) -> None:
        """Equivalence with the old first-wins behaviour for any CIK the volume
        map does not cover. Getting this backwards would silently re-point every
        uncovered CIK at a different ticker."""
        from jarvis.research.fundamentals import primary_ticker_map

        assert primary_ticker_map(["AAA", "BBB"], lambda _s: "X", {})["X"] == "AAA"

    def test_a_symbol_with_no_volume_loses_to_one_with_any(self) -> None:
        from jarvis.research.fundamentals import primary_ticker_map

        chosen = primary_ticker_map(["AAA", "BBB"], lambda _s: "X", {"BBB": 1.0})
        assert chosen["X"] == "BBB"

    def test_symbols_without_a_cik_are_skipped(self) -> None:
        from jarvis.research.fundamentals import primary_ticker_map

        assert primary_ticker_map(["NOCIK"], lambda _s: None, {}) == {}


class TestFundExclusion:
    """Commodity pools and currency trusts, excluded by what the filer IS.

    They are not stocks and have no business to score. SCO carried a 64%
    "earnings yield" -- a trust's gains divided by a fund share price.

    The value of this test is mostly in the two discriminators it records as
    REJECTED, because both looked convincing and both had false positives that
    would have removed real companies.
    """

    def fund_symbols(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "bs", "scripts/build_apex_snapshot.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.fund_symbols()

    def test_catches_every_commodity_and_currency_pool(self) -> None:
        funds = self.fund_symbols()
        for ticker in ("USO", "UNG", "BNO", "UGA", "GSG", "SCO", "BTCO", "FXY", "FXF"):
            assert ticker in funds, ticker

    def test_does_not_catch_reits(self) -> None:
        """Name keywords were tried first and caught American Assets Trust,
        Acadia Realty, Camden Property, Digital Realty and Empire State Realty.
        A REIT is an operating company that happens to be named Trust, and SIC
        separates them cleanly at 6798."""
        funds = self.fund_symbols()
        for ticker in ("DLR", "CPT", "AKR", "AAT", "ESRT", "COLD", "EPRT"):
            assert ticker not in funds, ticker

    def test_does_not_catch_a_recently_reorganised_megacap(self) -> None:
        """Concept count was tried second: funds file 50-100 distinct concepts
        against 500-600 for an operating company. ExxonMobil files 100, because
        it reorganised into ExxonMobil Holdings Corp (CIK 2115436) and the new
        entity has a short history. BlackRock did the same. A concept threshold
        conflates 'is a fund' with 'registered recently'."""
        funds = self.fund_symbols()
        for ticker in ("XOM", "BLK", "MSFT"):
            assert ticker not in funds, ticker

    def test_a_missing_reference_file_does_not_break_the_build(self, monkeypatch) -> None:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "bs2", "scripts/build_apex_snapshot.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        monkeypatch.setattr(module, "SECTORS_PATH", Path("does-not-exist.json"))
        assert module.fund_symbols() == set()
