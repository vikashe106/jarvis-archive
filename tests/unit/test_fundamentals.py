"""Point-in-time fundamentals.

Almost every test here is about a date. A fundamental backtest that selects on
the period a figure describes rather than the day it was filed will look
excellent and be untradeable, and the failure is invisible unless something
checks for it.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from jarvis.research.fundamentals import (
    CompanyFacts,
    FundamentalsRepository,
    TickerMap,
    XbrlFact,
    parse_company_facts,
    trailing_twelve_months,
)


def fact(
    concept: str = "us-gaap:Revenues",
    value: float = 100.0,
    end: str = "2023-12-31",
    filed: str = "2024-02-15",
    start: str | None = None,
    form: str = "10-K",
    accession: str = "0000000000-24-000001",
    unit: str = "USD",
) -> XbrlFact:
    return XbrlFact(
        concept=concept,
        unit=unit,
        value=value,
        period_end=dt.date.fromisoformat(end),
        filed=dt.date.fromisoformat(filed),
        form=form,
        accession=accession,
        period_start=dt.date.fromisoformat(start) if start else None,
    )


# -- the filing gate --------------------------------------------------------


def test_a_fact_is_invisible_before_it_was_filed() -> None:
    """The single most important rule in the module.

    Q4 2023 revenue is not available on 2024-01-02 even though the quarter had
    ended, because nobody had seen it.
    """
    company = CompanyFacts("320193", [fact(end="2023-12-31", filed="2024-02-15")])
    assert company.as_of("us-gaap:Revenues", dt.date(2024, 1, 2)) is None
    assert company.as_of("us-gaap:Revenues", dt.date(2024, 2, 15)) is not None


def test_availability_is_gated_on_filed_not_period_end() -> None:
    company = CompanyFacts(
        "1",
        [
            fact(end="2023-03-31", filed="2023-05-05", value=10.0),
            fact(end="2023-06-30", filed="2023-08-04", value=20.0),
        ],
    )
    assert len(company.available(dt.date(2023, 7, 1))) == 1
    assert len(company.available(dt.date(2023, 8, 4))) == 2


def test_a_later_period_filed_later_does_not_leak_backwards() -> None:
    company = CompanyFacts(
        "1",
        [
            fact(end="2023-03-31", filed="2023-05-05", value=10.0),
            fact(end="2023-06-30", filed="2023-08-04", value=99.0),
        ],
    )
    found = company.as_of("us-gaap:Revenues", dt.date(2023, 7, 15))
    assert found is not None
    assert found.value == 10.0


def test_history_is_what_was_knowable_then() -> None:
    company = CompanyFacts(
        "1",
        [
            fact(end="2023-03-31", filed="2023-05-05"),
            fact(end="2023-06-30", filed="2023-08-04"),
            fact(end="2023-09-30", filed="2023-11-03"),
        ],
    )
    assert len(company.history("us-gaap:Revenues", dt.date(2023, 9, 30))) == 2


# -- restatements -----------------------------------------------------------


def test_a_restatement_is_not_used_before_it_existed() -> None:
    """The subtlest look-ahead in fundamental data.

    The revised figure is the better estimate of truth and the wrong number for
    a backtest, because it was not knowable.
    """
    original = fact(value=100.0, filed="2024-02-15", accession="a")
    revised = fact(value=85.0, filed="2024-08-01", form="10-K/A", accession="b")
    company = CompanyFacts("1", [original, revised])

    before = company.as_of("us-gaap:Revenues", dt.date(2024, 5, 1))
    after = company.as_of("us-gaap:Revenues", dt.date(2024, 9, 1))
    assert before is not None and before.value == 100.0
    assert after is not None and after.value == 85.0


def test_the_latest_filed_version_wins_within_a_period() -> None:
    company = CompanyFacts(
        "1",
        [
            fact(value=100.0, filed="2024-02-15", accession="a"),
            fact(value=90.0, filed="2024-04-01", accession="b"),
            fact(value=85.0, filed="2024-08-01", accession="c"),
        ],
    )
    found = company.as_of("us-gaap:Revenues", dt.date(2024, 5, 1))
    assert found is not None and found.value == 90.0


def test_every_revision_is_retained_for_research() -> None:
    company = CompanyFacts(
        "1",
        [
            fact(value=100.0, filed="2024-02-15", accession="a"),
            fact(value=85.0, filed="2024-08-01", accession="b"),
        ],
    )
    versions = company.revisions("us-gaap:Revenues", dt.date(2023, 12, 31))
    assert [v.value for v in versions] == [100.0, 85.0]
    assert company.was_restated("us-gaap:Revenues", dt.date(2023, 12, 31))


def test_an_unchanged_repeat_is_not_a_restatement() -> None:
    """The same figure reappearing in a later filing is normal, not a revision."""
    company = CompanyFacts(
        "1",
        [
            fact(value=100.0, filed="2024-02-15", accession="a"),
            fact(value=100.0, filed="2024-05-01", accession="b"),
        ],
    )
    assert not company.was_restated("us-gaap:Revenues", dt.date(2023, 12, 31))


# -- stale data -------------------------------------------------------------


def test_a_company_that_stopped_filing_stops_supplying_figures() -> None:
    """Otherwise a delisted shell reports its last revenue forever."""
    company = CompanyFacts("1", [fact(end="2019-12-31", filed="2020-02-15")])
    assert company.as_of("us-gaap:Revenues", dt.date(2020, 6, 1)) is not None
    assert company.as_of("us-gaap:Revenues", dt.date(2026, 6, 1)) is None


def test_the_staleness_limit_can_be_lifted_deliberately() -> None:
    company = CompanyFacts("1", [fact(end="2019-12-31", filed="2020-02-15")])
    found = company.as_of(
        "us-gaap:Revenues", dt.date(2026, 6, 1), max_age_days=None
    )
    assert found is not None


# -- instant versus duration ------------------------------------------------


def test_an_instant_fact_has_no_period() -> None:
    """Balance-sheet concepts are a value at a date, not over a span."""
    assets = fact(concept="us-gaap:Assets", start=None)
    assert assets.is_instant
    assert assets.period_days is None
    assert not assets.is_annual and not assets.is_quarterly


def test_a_quarter_and_a_year_are_distinguished() -> None:
    quarter = fact(start="2023-10-01", end="2023-12-31")
    year = fact(start="2023-01-01", end="2023-12-31")
    assert quarter.is_quarterly and not quarter.is_annual
    assert year.is_annual and not year.is_quarterly


def test_a_year_to_date_figure_is_not_mistaken_for_a_quarter() -> None:
    """Many issuers report cumulative figures; a nine-month span is neither."""
    ytd = fact(start="2023-01-01", end="2023-09-30")
    assert not ytd.is_quarterly
    assert not ytd.is_annual


def test_the_annual_filter_excludes_quarters() -> None:
    company = CompanyFacts(
        "1",
        [
            fact(start="2023-10-01", end="2023-12-31", filed="2024-02-01", value=25.0),
            fact(start="2023-01-01", end="2023-12-31", filed="2024-02-15", value=100.0),
        ],
    )
    annual = company.as_of(
        "us-gaap:Revenues", dt.date(2024, 3, 1), annual=True
    )
    quarterly = company.as_of(
        "us-gaap:Revenues", dt.date(2024, 3, 1), annual=False
    )
    assert annual is not None and annual.value == 100.0
    assert quarterly is not None and quarterly.value == 25.0


def test_the_reporting_lag_is_available() -> None:
    assert fact(end="2023-12-31", filed="2024-02-15").reporting_lag_days == 46


def test_an_amendment_is_flagged() -> None:
    assert fact(form="10-K/A").is_amendment
    assert not fact(form="10-K").is_amendment


# -- trailing twelve months -------------------------------------------------


def quarters(values: list[float], filed_offset_days: int = 40) -> list[XbrlFact]:
    spans = [
        ("2023-01-01", "2023-03-31"),
        ("2023-04-01", "2023-06-30"),
        ("2023-07-01", "2023-09-30"),
        ("2023-10-01", "2023-12-31"),
    ]
    out = []
    for value, (start, end) in zip(values, spans, strict=True):
        end_date = dt.date.fromisoformat(end)
        out.append(
            fact(
                value=value,
                start=start,
                end=end,
                filed=str(end_date + dt.timedelta(days=filed_offset_days)),
                form="10-Q",
            )
        )
    return out


def test_ttm_prefers_a_single_annual_figure() -> None:
    annual = fact(start="2023-01-01", end="2023-12-31", value=400.0)
    assert trailing_twelve_months([annual], dt.date(2024, 3, 1)) == 400.0


def test_ttm_sums_four_consecutive_quarters() -> None:
    result = trailing_twelve_months(
        quarters([10.0, 20.0, 30.0, 40.0]), dt.date(2024, 3, 1)
    )
    assert result == 100.0


def test_ttm_refuses_when_a_quarter_is_missing() -> None:
    """Three quarters is not a year, and scaling them up would be an invention."""
    assert (
        trailing_twelve_months(quarters([10.0, 20.0, 30.0, 40.0])[:3], dt.date(2024, 3, 1))
        is None
    )


def test_ttm_refuses_when_quarters_do_not_tile() -> None:
    """A gap means the sum is not twelve months of anything."""
    facts = quarters([10.0, 20.0, 30.0, 40.0])
    broken = [f for f in facts if f.period_end != dt.date(2023, 6, 30)]
    broken.append(
        fact(value=20.0, start="2022-04-01", end="2022-06-30", filed="2022-08-01")
    )
    assert trailing_twelve_months(broken, dt.date(2024, 3, 1)) is None


def test_ttm_ignores_facts_not_yet_filed() -> None:
    facts = quarters([10.0, 20.0, 30.0, 40.0])
    # As of mid-2023 only the first quarter had been filed.
    assert trailing_twelve_months(facts, dt.date(2023, 6, 1)) is None


def test_ttm_refuses_a_stale_annual_figure() -> None:
    annual = fact(start="2019-01-01", end="2019-12-31", value=400.0, filed="2020-02-15")
    assert trailing_twelve_months([annual], dt.date(2026, 1, 1)) is None


def test_ttm_of_nothing_is_none() -> None:
    assert trailing_twelve_months([], dt.date(2024, 1, 1)) is None


def test_ttm_ignores_instant_facts() -> None:
    """Total assets is not a flow and must never be summed into a TTM."""
    assets = fact(concept="us-gaap:Assets", start=None, value=5000.0)
    assert trailing_twelve_months([assets], dt.date(2024, 3, 1)) is None


# -- parsing ----------------------------------------------------------------


COMPANY_FACTS = {
    "cik": 320193,
    "entityName": "Apple Inc.",
    "facts": {
        "us-gaap": {
            "Revenues": {
                "units": {
                    "USD": [
                        {
                            "start": "2023-01-01",
                            "end": "2023-03-31",
                            "val": 94836000000,
                            "accn": "0000320193-23-000064",
                            "fy": 2023,
                            "fp": "Q2",
                            "form": "10-Q",
                            "filed": "2023-05-05",
                            "frame": "CY2023Q1",
                        },
                        {
                            "end": "2023-06-30",
                            "val": 81797000000,
                            "accn": "0000320193-23-000077",
                            "form": "10-Q",
                            "filed": "2023-08-04",
                        },
                    ]
                }
            },
            "Assets": {
                "units": {
                    "USD": [
                        {
                            "end": "2023-03-31",
                            "val": 332160000000,
                            "accn": "0000320193-23-000064",
                            "form": "10-Q",
                            "filed": "2023-05-05",
                        }
                    ]
                }
            },
        }
    },
}


def test_parsing_flattens_the_nested_document() -> None:
    facts = parse_company_facts(COMPANY_FACTS)
    assert len(facts) == 3
    assert {f.concept for f in facts} == {"us-gaap:Revenues", "us-gaap:Assets"}


def test_parsing_preserves_the_taxonomy_prefix() -> None:
    """`Revenues` means different things in different taxonomies."""
    facts = parse_company_facts(COMPANY_FACTS)
    assert all(f.concept.startswith("us-gaap:") for f in facts)


def test_parsing_keeps_start_dates_where_present() -> None:
    facts = parse_company_facts(COMPANY_FACTS)
    revenues = [f for f in facts if f.concept == "us-gaap:Revenues"]
    with_start = [f for f in revenues if f.period_start is not None]
    assert len(with_start) == 1


def test_an_observation_without_a_filing_date_is_dropped() -> None:
    """It cannot be placed in time, and guessing would create look-ahead."""
    payload = {
        "facts": {
            "us-gaap": {
                "Revenues": {"units": {"USD": [{"end": "2023-12-31", "val": 1}]}}
            }
        }
    }
    assert parse_company_facts(payload) == []


def test_a_malformed_document_yields_no_facts() -> None:
    assert parse_company_facts({}) == []
    assert parse_company_facts({"facts": "not a dict"}) == []


def test_a_non_numeric_value_is_dropped() -> None:
    payload = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"end": "2023-12-31", "val": None, "filed": "2024-02-15"}
                        ]
                    }
                }
            }
        }
    }
    assert parse_company_facts(payload) == []


# -- ticker mapping ---------------------------------------------------------


def test_tickers_resolve_to_zero_padded_ciks() -> None:
    mapping = TickerMap.from_payload(
        {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}
    )
    assert mapping.cik("AAPL") == "0000320193"


def test_ticker_lookup_is_case_insensitive() -> None:
    mapping = TickerMap.from_payload({"0": {"cik_str": 320193, "ticker": "AAPL"}})
    assert mapping.cik("aapl") == mapping.cik("AAPL")


def test_an_unknown_ticker_resolves_to_nothing() -> None:
    """Never a guess: a wrong CIK attaches another company's financials."""
    mapping = TickerMap.from_payload({"0": {"cik_str": 320193, "ticker": "AAPL"}})
    assert mapping.cik("NOSUCH") is None


def test_the_mapping_round_trips_through_disk(tmp_path) -> None:
    mapping = TickerMap.from_payload({"0": {"cik_str": 320193, "ticker": "AAPL"}})
    path = tmp_path / "tickers.json"
    mapping.save(path)
    assert TickerMap.load(path).cik("AAPL") == "0000320193"


def test_malformed_rows_are_skipped() -> None:
    mapping = TickerMap.from_payload(
        {"0": {"cik_str": 320193, "ticker": "AAPL"}, "1": "garbage", "2": {}}
    )
    assert len(mapping) == 1


# -- the repository ---------------------------------------------------------


def test_the_repository_round_trips(tmp_path) -> None:
    repository = FundamentalsRepository(tmp_path)
    repository.write("320193", COMPANY_FACTS)
    company = repository.read("320193")
    assert company is not None
    assert company.name == "Apple Inc."
    assert len(company) == 3


def test_reading_an_absent_company_returns_nothing(tmp_path) -> None:
    assert FundamentalsRepository(tmp_path).read("999") is None


def test_a_corrupt_cache_file_does_not_raise(tmp_path) -> None:
    repository = FundamentalsRepository(tmp_path)
    repository.path_for("320193").write_text("{ not json", encoding="utf-8")
    assert repository.read("320193") is None


def test_ciks_are_padded_consistently(tmp_path) -> None:
    """A CIK is a number with leading zeros; two spellings must be one file."""
    repository = FundamentalsRepository(tmp_path)
    repository.write("320193", COMPANY_FACTS)
    assert repository.has("0000320193")
    assert repository.cached_ciks() == ["0000320193"]


def test_the_raw_payload_is_stored_not_a_projection(tmp_path) -> None:
    """Parsing rules will change; re-deriving is free, re-downloading is not."""
    repository = FundamentalsRepository(tmp_path)
    path = repository.write("320193", COMPANY_FACTS)
    assert json.loads(path.read_text(encoding="utf-8")) == COMPANY_FACTS


@pytest.mark.parametrize("cik", ["320193", "0000320193", 320193])
def test_cik_spellings_agree(tmp_path, cik) -> None:
    repository = FundamentalsRepository(tmp_path)
    assert repository.path_for(str(cik)).name == "CIK0000320193.json"


def test_the_sec_file_and_a_saved_map_both_load(tmp_path) -> None:
    """The two shapes differ and `load` must not assume one of them."""
    sec_shape = tmp_path / "sec.json"
    sec_shape.write_text(
        json.dumps({"0": {"cik_str": 320193, "ticker": "AAPL"}}), encoding="utf-8"
    )
    saved = tmp_path / "saved.json"
    TickerMap.from_payload(
        {"0": {"cik_str": 320193, "ticker": "AAPL"}}
    ).save(saved)
    assert TickerMap.load(sec_shape).cik("AAPL") == "0000320193"
    assert TickerMap.load(saved).cik("AAPL") == "0000320193"


# -- concept chains ---------------------------------------------------------
#
# Measured on 39 real filers: `us-gaap:Revenues` alone covers 33%, because ASC
# 606 moved most issuers to a different concept in 2018 and foreign private
# issuers file under IFRS entirely. The chain brings it to 67%, and the balance
# sheet items from ~75% to 92%.


def test_a_chain_finds_the_concept_the_filer_actually_uses() -> None:
    company = CompanyFacts(
        "1",
        [
            fact(
                concept="us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
                value=500.0,
            )
        ],
    )
    found = company.first_available("revenue", dt.date(2024, 3, 1))
    assert found is not None and found.value == 500.0


def test_a_chain_prefers_the_narrower_concept() -> None:
    """A filer reporting both must get the same one every period.

    Switching between concepts mid-series creates a jump that is a taxonomy
    artefact, not news.
    """
    company = CompanyFacts(
        "1",
        [
            fact(concept="us-gaap:Revenues", value=999.0),
            fact(
                concept="us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
                value=500.0,
            ),
        ],
    )
    found = company.first_available("revenue", dt.date(2024, 3, 1))
    assert found is not None and found.value == 500.0


def test_an_ifrs_filer_is_not_invisible() -> None:
    """Foreign private issuers file 20-F under IFRS and no us-gaap concept hits."""
    company = CompanyFacts("1", [fact(concept="ifrs-full:Revenue", value=750.0)])
    found = company.first_available("revenue", dt.date(2024, 3, 1))
    assert found is not None and found.value == 750.0


def test_the_chain_still_respects_the_filing_gate() -> None:
    """A fallback must not become a way around point-in-time discipline."""
    company = CompanyFacts(
        "1", [fact(concept="ifrs-full:Revenue", filed="2024-02-15")]
    )
    assert company.first_available("revenue", dt.date(2024, 1, 1)) is None


def test_the_reported_concept_is_identifiable() -> None:
    company = CompanyFacts("1", [fact(concept="us-gaap:Revenues")])
    assert (
        company.reported_concept("revenue", dt.date(2024, 3, 1))
        == "us-gaap:Revenues"
    )


def test_a_filer_with_no_revenue_reports_none() -> None:
    """Absence is often the correct answer, not a gap.

    A blank-cheque vehicle has no revenue. Imputing one would invent it; filling
    zero would put shells into a value screen.
    """
    company = CompanyFacts("1", [fact(concept="us-gaap:Assets", start=None)])
    assert company.first_available("revenue", dt.date(2024, 3, 1)) is None
    assert company.reported_concept("revenue", dt.date(2024, 3, 1)) is None


def test_an_explicit_concept_sequence_is_accepted() -> None:
    company = CompanyFacts("1", [fact(concept="custom:Thing", value=7.0)])
    found = company.first_available(["custom:Missing", "custom:Thing"], dt.date(2024, 3, 1))
    assert found is not None and found.value == 7.0


def test_an_unknown_chain_name_is_refused() -> None:
    """Silently returning nothing would look identical to a filer gap."""
    company = CompanyFacts("1", [fact()])
    with pytest.raises(ValueError, match="unknown concept chain"):
        company.first_available("ebitda_margin_squared", dt.date(2024, 3, 1))


def test_every_declared_chain_is_non_empty() -> None:
    from jarvis.research.fundamentals import CONCEPT_CHAINS

    assert CONCEPT_CHAINS
    for name, chain in CONCEPT_CHAINS.items():
        assert chain, f"{name} has no concepts"
        assert all(":" in c for c in chain), f"{name} has an unqualified concept"
