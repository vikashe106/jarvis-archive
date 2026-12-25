"""Option contract and bar storage.

The tests that matter are about survivorship. A backtest that selects contracts
from today's chain sees only the ones that still exist, and options that expired
worthless are exactly the ones missing. The point-in-time query is the whole
defence.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from jarvis.storage.options import (
    BAR_COLUMNS,
    OptionContract,
    OptionRepository,
    parse_contract,
    parse_historicals,
)


def contract(
    instrument_id: str = "id-1",
    expiration: str = "2024-06-21",
    strike: float = 180.0,
    option_type: str = "call",
) -> OptionContract:
    return OptionContract(
        instrument_id=instrument_id,
        underlying="AAPL",
        expiration_date=dt.date.fromisoformat(expiration),
        strike_price=strike,
        option_type=option_type,
        occ_symbol=f"AAPL  {expiration[2:].replace('-', '')}C{int(strike * 1000):08d}",
        state="expired",
    )


@pytest.fixture
def repository(tmp_path) -> OptionRepository:
    return OptionRepository(tmp_path / "options")


# -- the contract ------------------------------------------------------------


def test_days_to_expiry_counts_down() -> None:
    assert contract().days_to_expiry(dt.date(2024, 6, 1)) == 20


def test_a_contract_is_untradeable_after_expiry() -> None:
    c = contract(expiration="2024-06-21")
    assert c.is_tradeable_on(dt.date(2024, 6, 21))
    assert not c.is_tradeable_on(dt.date(2024, 6, 22))


def test_moneyness_is_zero_at_the_money() -> None:
    assert contract(strike=100.0).moneyness(100.0) == pytest.approx(0.0)


def test_moneyness_is_negative_when_a_call_is_in_the_money() -> None:
    """Expressed as a fraction so calls and puts are directly comparable."""
    assert contract(strike=90.0).moneyness(100.0) == pytest.approx(-0.10)


def test_moneyness_of_a_worthless_underlying_is_undefined() -> None:
    assert contract().moneyness(0.0) is None


def test_calls_and_puts_are_distinguished() -> None:
    assert contract(option_type="call").is_call
    assert not contract(option_type="put").is_call


# -- parsing -----------------------------------------------------------------


def test_an_instrument_record_parses() -> None:
    parsed = parse_contract(
        {
            "id": "abc",
            "expiration_date": "2024-06-21",
            "strike_price": "180.0000",
            "type": "call",
            "state": "expired",
        },
        "AAPL",
    )
    assert parsed is not None
    assert parsed.strike_price == 180.0
    assert parsed.underlying == "AAPL"


def test_a_malformed_instrument_is_dropped_not_guessed() -> None:
    assert parse_contract({"id": "abc"}, "AAPL") is None
    assert parse_contract({"expiration_date": "nonsense"}, "AAPL") is None


def test_bars_are_read_from_the_nested_level() -> None:
    """The response nests bars below the instrument record.

    Reading the outer list gives one entry per contract and looks like a single
    bar, which is exactly the mistake that made this look like there was no
    history.
    """
    payload = {
        "data": [
            {
                "instrument_id": "id-1",
                "bars": [
                    {
                        "begins_at": "2024-01-02T00:00:00Z",
                        "open_price": "18.48",
                        "high_price": "19.63",
                        "low_price": "18.00",
                        "close_price": "19.00",
                    },
                    {
                        "begins_at": "2024-01-03T00:00:00Z",
                        "open_price": "19.00",
                        "high_price": "19.50",
                        "low_price": "18.50",
                        "close_price": "18.75",
                    },
                ],
            }
        ]
    }
    frame = parse_historicals(payload, {"id-1": contract()})
    assert len(frame) == 2
    assert list(frame.columns) == BAR_COLUMNS
    assert frame["close"].tolist() == [19.0, 18.75]


def test_days_to_expiry_is_stored_on_every_bar() -> None:
    """So no downstream calculation has to reconstruct it and get it wrong."""
    payload = {
        "data": [
            {
                "instrument_id": "id-1",
                "bars": [
                    {"begins_at": "2024-06-01T00:00:00Z", "close_price": "5.00"}
                ],
            }
        ]
    }
    frame = parse_historicals(payload, {"id-1": contract(expiration="2024-06-21")})
    assert frame["days_to_expiry"].iloc[0] == 20


def test_a_bar_after_expiry_is_discarded() -> None:
    """It is not a tradeable observation, whatever the API returned."""
    payload = {
        "data": [
            {
                "instrument_id": "id-1",
                "bars": [
                    {"begins_at": "2024-06-20T00:00:00Z", "close_price": "5.00"},
                    {"begins_at": "2024-07-01T00:00:00Z", "close_price": "5.00"},
                ],
            }
        ]
    }
    frame = parse_historicals(payload, {"id-1": contract(expiration="2024-06-21")})
    assert len(frame) == 1


def test_bars_for_an_unknown_contract_are_ignored() -> None:
    payload = {"data": [{"instrument_id": "ghost", "bars": [{"close_price": "1"}]}]}
    assert parse_historicals(payload, {"id-1": contract()}).empty


def test_an_empty_payload_yields_an_empty_frame_with_columns() -> None:
    frame = parse_historicals({"data": []}, {})
    assert frame.empty
    assert list(frame.columns) == BAR_COLUMNS


# -- point in time -----------------------------------------------------------


def test_the_contract_universe_is_queried_by_date(repository) -> None:
    """The survivorship defence.

    Selecting from today's chain sees only contracts that still exist, and the
    ones that expired worthless are precisely the ones missing.
    """
    repository.write_contracts(
        "AAPL",
        [
            contract("a", expiration="2024-06-21"),
            contract("b", expiration="2025-06-20"),
            contract("c", expiration="2026-06-19"),
        ],
    )
    on_2024 = repository.contracts_on("AAPL", dt.date(2024, 3, 1))
    assert {c.instrument_id for c in on_2024} == {"a", "b", "c"}

    on_2025 = repository.contracts_on("AAPL", dt.date(2025, 3, 1))
    assert {c.instrument_id for c in on_2025} == {"b", "c"}


def test_expiry_horizon_can_be_bounded(repository) -> None:
    repository.write_contracts(
        "AAPL",
        [
            contract("near", expiration="2024-04-19"),
            contract("far", expiration="2026-06-19"),
        ],
    )
    near = repository.contracts_on(
        "AAPL", dt.date(2024, 3, 1), max_days_to_expiry=60
    )
    assert {c.instrument_id for c in near} == {"near"}


# -- the cache ---------------------------------------------------------------


def test_contracts_round_trip(repository) -> None:
    repository.write_contracts("AAPL", [contract("a"), contract("b")])
    assert len(repository.read_contracts("AAPL")) == 2


def test_a_short_fetch_never_shrinks_the_cache(repository) -> None:
    """The API pages and filters. Losing history to one short call would be
    silent and unrecoverable."""
    repository.write_contracts("AAPL", [contract("a"), contract("b"), contract("c")])
    repository.write_contracts("AAPL", [contract("a")])
    assert len(repository.read_contracts("AAPL")) == 3


def test_bars_deduplicate_on_contract_and_date(repository) -> None:
    frame = pd.DataFrame(
        [
            {
                "instrument_id": "a", "underlying": "AAPL",
                "date": dt.date(2024, 6, 3), "open": 1.0, "high": 1.0,
                "low": 1.0, "close": 1.0,
                "expiration_date": dt.date(2024, 6, 21),
                "strike_price": 180.0, "option_type": "call",
                "days_to_expiry": 18,
            }
        ]
    )
    repository.write_bars("AAPL", frame)
    repository.write_bars("AAPL", frame)
    assert len(repository.read_bars("AAPL")) == 1


def test_reading_an_absent_underlying_yields_empty_columns(repository) -> None:
    frame = repository.read_bars("NOSUCH")
    assert frame.empty
    assert list(frame.columns) == BAR_COLUMNS


def test_a_corrupt_contract_file_does_not_raise(repository) -> None:
    repository.contracts_path("AAPL").write_text("{ not json", encoding="utf-8")
    assert repository.read_contracts("AAPL") == []


def test_coverage_reports_what_is_cached(repository) -> None:
    assert repository.coverage("AAPL")["bars"] == 0
    repository.write_contracts("AAPL", [contract("a")])
    assert repository.coverage("AAPL")["contracts"] == 1
