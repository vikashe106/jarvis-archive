"""Portfolio beta, and what the estimates are actually worth.

`max_portfolio_beta: 1.30` sat in risk_policy.yaml from the first commit with
nothing reading it. It is the limit most directly tied to what the system is
for: the objective is net factor alpha, and a book that is simply long 1.6 beta
into a rising market has produced none.
"""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal

from jarvis.core.enums import DataType, Provider
from jarvis.core.portfolio import PortfolioState, Position
from jarvis.core.provenance import Provenance
from jarvis.risk.beta import (
    ASSUMED_BETA,
    BetaStore,
    beta_store,
    portfolio_beta,
)
from jarvis.risk.policy import RiskPolicy

NOW = dt.datetime(2026, 9, 5, 15, 0, tzinfo=dt.UTC)


def prov(symbol: str | None = None) -> Provenance:
    return Provenance(
        provider=Provider.ROBINHOOD,
        data_type=DataType.POSITION,
        symbol=symbol,
        event_time=NOW,
    )


def position(symbol: str, market_value: str) -> Position:
    """`market_value` is derived from quantity x last_price, so one share at
    the stated price gives the value we want to weight by."""
    return Position(
        symbol=symbol,
        quantity=Decimal("1"),
        last_price=Decimal(market_value),
        provenance=prov(symbol),
    )


def book(*positions: Position, cash: str = "0") -> PortfolioState:
    invested = sum((p.market_value or Decimal("0") for p in positions), Decimal("0"))
    return PortfolioState(
        account_number="test",
        cash=Decimal(cash),
        total_value=invested + Decimal(cash),
        positions=tuple(positions),
        provenance=prov(),
    )


def store(mapping: dict[str, float]) -> BetaStore:
    from jarvis.risk.beta import BetaEstimate

    return BetaStore(
        {
            k: BetaEstimate(
                beta=Decimal(str(v)),
                beta_raw=Decimal(str(v)),
                stderr=Decimal("0.1"),
                r2=Decimal("0.3"),
                n=252,
            )
            for k, v in mapping.items()
        }
    )


# -- the arithmetic ------------------------------------------------------------


def test_a_single_fully_invested_position_carries_its_own_beta() -> None:
    result = portfolio_beta(
        book(position("NVDA", "100")), Decimal("100"), store=store({"NVDA": 1.6})
    )
    assert result.beta == Decimal("1.6")


def test_positions_are_weighted_by_market_value() -> None:
    result = portfolio_beta(
        book(position("NVDA", "50"), position("KO", "50")),
        Decimal("100"),
        store=store({"NVDA": 2.0, "KO": 0.4}),
    )
    assert result.beta == Decimal("1.2")


def test_cash_dilutes_the_total() -> None:
    """The reason a half-invested book of high-beta names can still pass. Cash
    carries beta zero, and treating the book as if it were fully invested would
    refuse positions that add no market exposure at all."""
    result = portfolio_beta(
        book(position("NVDA", "50"), cash="50"),
        Decimal("100"),
        store=store({"NVDA": 2.0}),
    )
    assert result.beta == Decimal("1.0")


def test_a_proposed_position_is_included() -> None:
    result = portfolio_beta(
        book(position("KO", "50"), cash="50"),
        Decimal("100"),
        store=store({"KO": 0.4, "TQQQ": 3.0}),
        additional=("TQQQ", Decimal("50")),
    )
    assert result.beta == Decimal("1.7")


def test_a_zero_account_value_does_not_divide_by_zero() -> None:
    assert portfolio_beta(book(), Decimal("0"), store=store({})).beta == Decimal("0")


def test_an_empty_book_has_no_beta() -> None:
    assert portfolio_beta(book(cash="100"), Decimal("100"), store=store({})).beta == 0


# -- the assumption is reported, not hidden -----------------------------------


def test_an_unknown_symbol_is_assumed_to_be_market_like() -> None:
    """1.0 is the prior the stored betas are already shrunk toward, so it is
    the coherent default rather than a convenient one."""
    result = portfolio_beta(
        book(position("MYSTERY", "100")), Decimal("100"), store=store({})
    )
    assert result.beta == ASSUMED_BETA
    assert result.assumed_symbols == ("MYSTERY",)
    assert result.rests_on_assumptions


def test_a_known_symbol_is_not_reported_as_assumed() -> None:
    result = portfolio_beta(
        book(position("NVDA", "100")), Decimal("100"), store=store({"NVDA": 1.6})
    )
    assert not result.rests_on_assumptions


def test_each_assumed_symbol_is_named_once() -> None:
    result = portfolio_beta(
        book(position("AAA", "50"), position("BBB", "50")),
        Decimal("100"),
        store=store({}),
        additional=("AAA", Decimal("10")),
    )
    assert result.assumed_symbols == ("AAA", "BBB")


# -- loading -------------------------------------------------------------------


def test_a_missing_file_yields_an_empty_store(tmp_path) -> None:
    """Everything then resolves to the assumed 1.0, which is the behaviour the
    limit had before this module existed -- and the assumption is still
    reported."""
    assert len(BetaStore.load(tmp_path / "absent.json")) == 0


def test_a_corrupt_file_yields_an_empty_store(tmp_path) -> None:
    p = tmp_path / "betas.json"
    p.write_text("{not json", encoding="utf-8")
    assert len(BetaStore.load(p)) == 0


def test_malformed_rows_are_skipped_not_fatal(tmp_path) -> None:
    p = tmp_path / "betas.json"
    p.write_text(
        json.dumps(
            {
                "as_of": "2026-09-05",
                "betas": {
                    "GOOD": {"beta": 1.1, "beta_raw": 1.2, "stderr": 0.1, "r2": 0.3, "n": 252},
                    "NOBETA": {"r2": 0.5},
                    "BADTYPE": {"beta": "not-a-number"},
                    "NOTADICT": 1.4,
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = BetaStore.load(p)
    assert len(loaded) == 1
    assert loaded.get("GOOD").beta == Decimal("1.1")


# -- the shipped estimates -----------------------------------------------------


def test_the_shipped_map_regresses_the_market_onto_itself_correctly() -> None:
    """The strongest available check that the pipeline is sound: VOO holds the
    same index as the SPY benchmark, so its beta must be ~1 with R-squared ~1.
    A methodology bug -- misaligned dates, unadjusted splits, the wrong
    denominator -- would show up here before anywhere else."""
    voo = beta_store().get("VOO")
    assert voo is not None
    assert Decimal("0.97") < voo.beta_raw < Decimal("1.03")
    assert voo.r2 > Decimal("0.99")


def test_leveraged_funds_carry_their_leverage() -> None:
    """TQQQ is 3x QQQ. If the estimates could not recover that, they could not
    be trusted to bound anything."""
    tqqq = beta_store().get("TQQQ")
    assert tqqq is not None
    assert tqqq.beta_raw > Decimal("2.5")
    assert tqqq.r2 > Decimal("0.5")


def test_the_estimates_are_precise_exactly_where_the_cap_bites() -> None:
    """The useful asymmetry, and the reason this limit is worth enforcing on
    these numbers.

    Over the 252 sessions to 2026-08-31 the whole defensive complex -- KO, PG,
    JNJ, WMT, PEP, XOM, XLU -- estimates a *negative* raw beta with R-squared
    near zero. That is not a data error: VOO regresses onto SPY at 0.994 with
    R-squared 0.999, so the mechanics are sound. It is a narrow-breadth regime,
    where a small high-beta cohort drove the index and defensives moved against
    it. Those betas will not persist.

    The error therefore runs in the benign direction. A defensive book reads as
    less market-exposed than it will behave, so the cap under-binds where the
    real risk is lowest; while the high-beta names the cap exists to catch --
    NVDA, TSLA, the leveraged funds -- are precisely estimated and land where
    they should. A cap that is loose on staples and tight on 3x funds is the
    right way round.
    """
    defensive = [beta_store().get(s) for s in ("KO", "PG", "JNJ", "PEP")]
    assert all(e is not None and e.is_weakly_identified for e in defensive)

    for symbol in ("NVDA", "TSLA", "TQQQ"):
        estimate = beta_store().get(symbol)
        assert estimate is not None
        assert not estimate.is_weakly_identified
        assert estimate.beta > Decimal("1.3")


def test_the_shipped_policy_carries_a_beta_cap() -> None:
    assert RiskPolicy.load().portfolio.max_portfolio_beta == Decimal("1.30")


def test_the_gate_consults_it() -> None:
    import inspect

    from jarvis.risk.manager import RiskManager

    source = inspect.getsource(RiskManager.evaluate_entry)
    assert "max_portfolio_beta" in source
    assert "portfolio_beta" in source


def test_a_refusal_says_when_it_rests_on_assumptions() -> None:
    import inspect

    from jarvis.risk.manager import RiskManager

    source = inspect.getsource(RiskManager.evaluate_entry)
    assert "rests_on_assumptions" in source
    assert "beta assumed 1.0 for" in source
