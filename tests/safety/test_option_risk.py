"""Option risk.

In tests/safety because these are the checks that stand between the pipeline and
an instrument it has never been able to reason about. The ones that matter are
the refusals: an unbounded loss, a covered call that is not actually covered,
collateral measured at the premium instead of the strike, and an expiry that
lands before the thesis resolves.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from jarvis.risk.options import (
    CONTRACT_MULTIPLIER,
    OptionAction,
    OptionLeg,
    OptionRight,
    OptionRiskModel,
    OptionStructure,
)

TODAY = dt.date(2026, 9, 3)
FAR = dt.date(2026, 12, 18)
SOON = dt.date(2026, 9, 5)
MODEL = OptionRiskModel()


def leg(
    right: OptionRight = OptionRight.CALL,
    strike: str = "200",
    action: OptionAction = OptionAction.BUY_TO_OPEN,
    expiry: dt.date = FAR,
    contracts: int = 1,
    premium: str = "5",
) -> OptionLeg:
    return OptionLeg(
        symbol="AAA",
        right=right,
        strike=Decimal(strike),
        expiry=expiry,
        action=action,
        contracts=contracts,
        premium=Decimal(premium),
    )


def structure(*legs: OptionLeg, price: str = "200") -> OptionStructure:
    return OptionStructure(legs=legs, underlying_price=Decimal(price))


def check(struct: OptionStructure, **kw):
    kw.setdefault("account_value", Decimal("100000"))
    kw.setdefault("available_cash", Decimal("100000"))
    kw.setdefault("intended_holding_days", 20)
    kw.setdefault("allow_options", True)
    kw.setdefault("as_of", TODAY)
    return MODEL.evaluate(struct, **kw)


# -- the policy gate ---------------------------------------------------------


def test_options_are_refused_when_the_policy_says_so() -> None:
    """Enabling options is an operator edit to risk_policy.yaml, as the
    capabilities document requires -- not a caller's argument."""
    result = check(structure(leg()), allow_options=False)
    assert not result.is_approved
    assert any("risk_policy.yaml" in r for r in result.reasons)


def test_the_default_policy_still_forbids_options() -> None:
    from jarvis.risk.policy import RiskPolicy

    assert RiskPolicy.load().broker.allow_options is False


# -- unbounded loss ----------------------------------------------------------


def test_a_naked_short_call_has_undefined_loss_and_is_refused() -> None:
    """Its loss is genuinely unbounded above, so it is carried as None rather
    than as a large number that would look merely conservative."""
    naked = structure(leg(action=OptionAction.SELL_TO_OPEN))
    assert MODEL.max_loss(naked) is None
    result = check(naked)
    assert not result.is_approved
    assert result.max_loss is None
    assert any("unbounded" in r for r in result.reasons)


def test_a_long_call_at_any_strike_bounds_a_short_call() -> None:
    """Above the long strike the two legs move together and the position stops
    losing. The strike gap sets the SIZE of the maximum loss, not whether one
    exists -- an earlier version had this backwards and required the long call
    to sit at or below the short."""
    credit = structure(  # short 200 / long 210: a bear call spread
        leg(action=OptionAction.SELL_TO_OPEN, strike="200", premium="8"),
        leg(action=OptionAction.BUY_TO_OPEN, strike="210", premium="4"),
    )
    debit = structure(  # short 210 / long 200: a bull call spread
        leg(action=OptionAction.SELL_TO_OPEN, strike="210", premium="4"),
        leg(action=OptionAction.BUY_TO_OPEN, strike="200", premium="8"),
    )
    assert MODEL.max_loss(credit) is not None
    assert MODEL.max_loss(debit) is not None


def test_the_credit_spread_loses_the_width_less_the_credit() -> None:
    """Short 200 at 8, long 210 at 4: net credit $400, width $1,000, so the
    worst case is $600 and it happens anywhere at or above 210."""
    credit = structure(
        leg(action=OptionAction.SELL_TO_OPEN, strike="200", premium="8"),
        leg(action=OptionAction.BUY_TO_OPEN, strike="210", premium="4"),
    )
    assert MODEL.max_loss(credit) == Decimal("600")


def test_the_debit_spread_loses_only_the_debit() -> None:
    debit = structure(
        leg(action=OptionAction.SELL_TO_OPEN, strike="210", premium="4"),
        leg(action=OptionAction.BUY_TO_OPEN, strike="200", premium="8"),
    )
    assert MODEL.max_loss(debit) == Decimal("400")


def test_stock_ownership_is_not_assumed_to_cover_a_call() -> None:
    """A covered call is only covered while the shares are held and
    unencumbered. This model is not handed the position book, and claiming
    coverage it cannot verify is what turns a covered call into a naked one."""
    assert MODEL.max_loss(structure(leg(action=OptionAction.SELL_TO_OPEN))) is None


def test_more_short_calls_than_long_ones_is_unbounded() -> None:
    """A ratio spread is net short above the highest strike."""
    ratio = structure(
        leg(action=OptionAction.SELL_TO_OPEN, strike="210", contracts=2, premium="4"),
        leg(action=OptionAction.BUY_TO_OPEN, strike="200", contracts=1, premium="8"),
    )
    assert MODEL.max_loss(ratio) is None


def test_a_calendar_cannot_be_bounded_by_contract_arithmetic() -> None:
    """At the near expiry the far leg still carries time value that depends on
    the implied volatility then, which is not a property of the contract.
    Refusing is the honest answer for a model built only on what is certain."""
    calendar = structure(
        leg(action=OptionAction.SELL_TO_OPEN, strike="200", expiry=SOON, premium="2"),
        leg(action=OptionAction.BUY_TO_OPEN, strike="200", expiry=FAR, premium="8"),
    )
    assert MODEL.max_loss(calendar) is None


# -- premium is entirely at risk ---------------------------------------------


def test_a_long_option_risks_its_whole_premium() -> None:
    """Total loss is the modal outcome for an out-of-the-money contract, not
    the tail."""
    loss = MODEL.max_loss(structure(leg(premium="5", contracts=2)))
    assert loss == Decimal("5") * CONTRACT_MULTIPLIER * 2


def test_the_multiplier_is_one_hundred() -> None:
    """A sizing error here is 100x, not 10%."""
    assert MODEL.max_loss(structure(leg(premium="1", contracts=1))) == Decimal("100")


def test_premium_at_risk_is_capped_as_a_share_of_the_account() -> None:
    big = structure(leg(premium="50", contracts=20))  # $100,000
    result = check(big, account_value=Decimal("100000"))
    assert not result.is_approved
    assert any("of the account" in r for r in result.reasons)


# -- collateral --------------------------------------------------------------


def test_a_short_put_is_secured_at_the_strike_not_the_premium() -> None:
    """A $2 premium on a $200 stock obligates $19,800 of cash, which is the
    number that surprises people."""
    short_put = structure(
        leg(right=OptionRight.PUT, action=OptionAction.SELL_TO_OPEN,
            strike="200", premium="2")
    )
    collateral = MODEL.collateral_required(short_put)
    assert collateral == Decimal("200") * CONTRACT_MULTIPLIER - Decimal("200")


def test_collateral_beyond_available_cash_is_refused() -> None:
    short_put = structure(
        leg(right=OptionRight.PUT, action=OptionAction.SELL_TO_OPEN,
            strike="200", premium="2")
    )
    result = check(short_put, available_cash=Decimal("500"))
    assert not result.is_approved
    assert any("collateral" in r for r in result.reasons)


def test_a_short_put_can_lose_the_whole_strike() -> None:
    """A bankruptcy is not a hypothetical."""
    short_put = structure(
        leg(right=OptionRight.PUT, action=OptionAction.SELL_TO_OPEN,
            strike="200", premium="2")
    )
    loss = MODEL.max_loss(short_put)
    assert loss == Decimal("200") * CONTRACT_MULTIPLIER - Decimal("200")


def test_a_long_option_needs_no_collateral() -> None:
    assert MODEL.collateral_required(structure(leg())) == Decimal("0")


# -- expiry ------------------------------------------------------------------


def test_an_expiry_inside_the_holding_period_is_refused() -> None:
    """An option that expires before the thesis resolves is a bet on the
    timing, not on the thesis."""
    result = check(structure(leg(expiry=dt.date(2026, 9, 11))),
                   intended_holding_days=20)
    assert not result.is_approved
    assert any("precedes the intended" in r for r in result.reasons)


def test_a_very_near_expiry_is_refused_regardless_of_the_hold() -> None:
    result = check(structure(leg(expiry=SOON)), intended_holding_days=1)
    assert not result.is_approved
    assert any("day floor" in r for r in result.reasons)


def test_an_expired_leg_is_refused() -> None:
    result = check(structure(leg(expiry=dt.date(2026, 8, 1))))
    assert not result.is_approved
    assert any("expired" in r for r in result.reasons)


def test_a_comfortable_expiry_passes() -> None:
    assert check(structure(leg(premium="2"))).is_approved


# -- pin risk ----------------------------------------------------------------


def test_a_short_leg_near_its_strike_into_expiry_is_refused() -> None:
    """Assignment is decided after Friday's close and cannot be managed once
    it is."""
    pinned = structure(
        leg(right=OptionRight.PUT, action=OptionAction.SELL_TO_OPEN,
            strike="200", premium="1", expiry=dt.date(2026, 9, 4)),
        price="201",
    )
    result = check(pinned, intended_holding_days=1)
    assert not result.is_approved
    assert any("assignment is decided" in r for r in result.reasons)


def test_a_short_leg_far_from_its_strike_is_not_flagged_for_pinning() -> None:
    far = structure(
        leg(right=OptionRight.PUT, action=OptionAction.SELL_TO_OPEN,
            strike="120", premium="1", expiry=dt.date(2026, 9, 4)),
        price="200",
    )
    result = check(far, intended_holding_days=1)
    assert not any("assignment is decided" in r for r in result.reasons)


# -- warnings that are not refusals -----------------------------------------


def test_the_spread_cost_is_reported_against_the_equity_cost() -> None:
    """$0.04 a contract is irrelevant; the ~1.9% round trip is nine times the
    21.6bps equity cost."""
    result = check(structure(leg(premium="2")))
    assert any("nine times" in w for w in result.warnings)


def test_early_assignment_is_warned_about_on_any_short_leg() -> None:
    spread = structure(
        leg(action=OptionAction.SELL_TO_OPEN, strike="210", premium="2"),
        leg(action=OptionAction.BUY_TO_OPEN, strike="200", premium="5"),
    )
    result = check(spread)
    assert any("assigned early" in w for w in result.warnings)


# -- structural limits -------------------------------------------------------


def test_more_than_four_legs_is_refused() -> None:
    with pytest.raises(ValueError, match="1 to 4"):
        structure(*[leg() for _ in range(5)])


def test_legs_spanning_several_underlyings_are_refused() -> None:
    """A multi-name structure needs correlation this model does not have."""
    other = OptionLeg(
        symbol="BBB", right=OptionRight.CALL, strike=Decimal("50"),
        expiry=FAR, action=OptionAction.BUY_TO_OPEN, premium=Decimal("1"),
    )
    with pytest.raises(ValueError, match="several underlyings"):
        OptionStructure(legs=(leg(), other), underlying_price=Decimal("200"))


def test_zero_or_negative_contracts_are_refused() -> None:
    with pytest.raises(ValueError, match="contracts must be positive"):
        leg(contracts=0)


def test_a_non_positive_strike_is_refused() -> None:
    with pytest.raises(ValueError, match="strike must be positive"):
        leg(strike="0")


def test_no_parameter_bypasses_a_refusal() -> None:
    import inspect

    parameters = set(inspect.signature(OptionRiskModel.evaluate).parameters)
    assert not parameters & {"force", "override", "bypass", "skip_checks"}


def test_the_assessment_states_an_undefined_loss_plainly() -> None:
    result = check(structure(leg(action=OptionAction.SELL_TO_OPEN)))
    assert "UNDEFINED" in result.render()


# -- the guard on the equity path -------------------------------------------


def test_occ_symbols_are_recognised() -> None:
    from jarvis.risk.options import is_option_symbol

    assert is_option_symbol("AAPL261218C00200000")
    assert is_option_symbol("SPY260918P00450000")
    assert is_option_symbol(" tsla260101c00100000 ")


def test_ordinary_tickers_are_not_mistaken_for_options() -> None:
    from jarvis.risk.options import is_option_symbol

    for symbol in ("AAPL", "SPY", "BRK.B", "XLE", "NOTANOPTION", ""):
        assert not is_option_symbol(symbol), symbol


def test_an_option_symbol_is_refused_on_the_equity_path(
    policy, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    """`allow_options: false` sat in risk_policy.yaml since the first commit and
    nothing read it. An OCC symbol reaching the equity sizer would have been
    treated as one share when one contract controls a hundred."""
    from jarvis.core.enums import TradingMode
    from jarvis.risk.manager import RiskManager

    manager = RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=Decimal("100000")
    )
    option = entry_signal.model_copy(update={"symbol": "AAPL261218C00200000"})
    decision = manager.evaluate_entry(
        option, strategy, portfolio, regime, fresh_quote, now=now
    )
    assert decision.is_rejected
    assert any("option contract" in r for r in decision.reasons)
    assert "allow_options" in decision.limits_consulted


def test_an_ordinary_symbol_passes_the_instrument_check(
    policy, entry_signal, strategy, portfolio, regime, fresh_quote, now
) -> None:
    """The guard must not reject everything -- a test that cannot pass is as
    useless as one that cannot fail."""
    from jarvis.core.enums import TradingMode
    from jarvis.risk.manager import RiskManager

    manager = RiskManager(
        policy, trading_mode=TradingMode.LIVE, live_capital_limit=Decimal("100000")
    )
    decision = manager.evaluate_entry(
        entry_signal, strategy, portfolio, regime, fresh_quote, now=now
    )
    assert not any("option contract" in r for r in decision.reasons)
