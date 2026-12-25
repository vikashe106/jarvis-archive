"""SIC to sector mapping.

SIC is a 1930s taxonomy with no "Technology" division: software sits under
Services, semiconductors under Manufacturing, and internet retail under Retail
Trade next to department stores. A division-level mapping would put a
semiconductor firm and a furniture factory in one bucket, which makes a sector
concentration limit worse than none -- it permits exactly the concentration it
exists to prevent.
"""

from __future__ import annotations

import pytest

from jarvis.providers.sic import SECTORS, SIC_RANGES, sector_for


@pytest.mark.parametrize(
    ("sic", "expected"),
    [
        ("7372", "Technology"),              # prepackaged software
        ("3674", "Technology"),              # semiconductors
        ("2834", "Healthcare"),              # pharmaceutical preparations
        ("3841", "Healthcare"),              # surgical instruments
        ("6022", "Financials"),              # state commercial banks
        ("6311", "Financials"),              # life insurance
        ("1311", "Energy"),                  # crude petroleum
        ("2911", "Energy"),                  # petroleum refining
        ("4911", "Utilities"),               # electric services
        ("6798", "Real Estate"),             # REITs
        ("4813", "Communication Services"),  # telephone
        ("5812", "Consumer Discretionary"),  # eating places
        ("5411", "Consumer Staples"),        # grocery stores
        ("3721", "Industrials"),             # aircraft
        ("3312", "Materials"),               # steel works
    ],
)
def test_representative_codes_map_correctly(sic: str, expected: str) -> None:
    assert sector_for(sic) == expected


def test_semiconductors_are_not_filed_as_machinery() -> None:
    """The specific failure a division-level mapping would produce."""
    assert sector_for("3674") == "Technology"
    assert sector_for("3550") == "Industrials"


def test_a_blank_cheque_vehicle_is_not_a_financial() -> None:
    """SIC 6770 is a pool of cash looking for a target, not a bank. Bucketing
    it with financials would let a sector limit pass concentration it should
    catch."""
    assert sector_for("6770") == "UNKNOWN"
    assert sector_for("6022") == "Financials"


def test_an_unmapped_code_is_unknown_not_guessed() -> None:
    """An exposure limit that silently pools the unclassifiable either blocks
    everything or blocks nothing."""
    assert sector_for("9999") == "UNKNOWN"
    assert sector_for("") == "UNKNOWN"
    assert sector_for(None) == "UNKNOWN"
    assert sector_for("not a number") == "UNKNOWN"


def test_leading_zeros_are_handled() -> None:
    """SEC serves some codes zero-padded."""
    assert sector_for("0100") == sector_for("100") == "Consumer Staples"


def test_integer_and_string_codes_agree() -> None:
    assert sector_for(7372) == sector_for("7372")


def test_no_range_overlaps_ambiguously() -> None:
    """First match wins, so an earlier range shadowing a later one is a silent
    misclassification rather than an error."""
    seen: list[tuple[int, int, str]] = []
    for low, high, sector in SIC_RANGES:
        for prior_low, prior_high, prior_sector in seen:
            overlaps = low <= prior_high and prior_low <= high
            if overlaps and sector != prior_sector:
                pytest.fail(
                    f"{low}-{high} ({sector}) is shadowed by "
                    f"{prior_low}-{prior_high} ({prior_sector})"
                )
        seen.append((low, high, sector))


def test_every_range_maps_to_a_declared_sector() -> None:
    for _, _, sector in SIC_RANGES:
        assert sector in SECTORS, f"{sector} is not in SECTORS"


def test_ranges_are_well_formed() -> None:
    for low, high, _ in SIC_RANGES:
        assert 0 < low <= high < 10_000
