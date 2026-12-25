"""Three more limits that gave assurance and enforced nothing.

`allow_crypto`, `max_net_exposure_pct` and `extended_hours_limit_orders_only`
were all in risk_policy.yaml from the first commit with nothing reading them.
The third turns out to be a different case from the other two and is treated
differently here, which is the point of testing them together.
"""

from __future__ import annotations

import inspect

from jarvis.core.enums import MarketSession, OrderType
from jarvis.core.orders import SESSION_ORDER_TYPES
from jarvis.risk.manager import RiskManager, is_crypto_symbol
from jarvis.risk.policy import RiskPolicy

EXTENDED = (
    MarketSession.PRE_MARKET,
    MarketSession.AFTER_HOURS,
    MarketSession.OVERNIGHT,
)


# -- crypto -------------------------------------------------------------------


def test_a_crypto_pair_is_refused() -> None:
    for symbol in ("BTC-USD", "ETH-USD", "DOGE-USDC", "SOL-USDT"):
        assert is_crypto_symbol(symbol)


def test_an_equity_whose_ticker_resembles_a_coin_is_not_refused() -> None:
    """The reason the check matches only the pair format. ETH is Ethan Allen
    Interiors on the NYSE; ARB, APE and LINK have all been equity tickers.
    Refusing a legitimate equity is a worse failure than the one this guards
    against, because the broker offers no crypto through MCP at all."""
    for symbol in ("ETH", "ARB", "APE", "LINK", "AAPL", "COIN"):
        assert not is_crypto_symbol(symbol)


def test_a_preferred_share_ticker_is_not_mistaken_for_a_pair() -> None:
    """The universe contains hyphenated preferreds like A-P-DM."""
    for symbol in ("A-P-DM", "BRK-B", "-P-HIZ"):
        assert not is_crypto_symbol(symbol)


def test_the_check_is_case_and_whitespace_insensitive() -> None:
    assert is_crypto_symbol(" btc-usd ")


def test_the_gate_consults_it() -> None:
    source = inspect.getsource(RiskManager.evaluate_entry)
    assert "allow_crypto" in source
    assert "is_crypto_symbol" in source


def test_the_shipped_policy_disallows_crypto() -> None:
    assert RiskPolicy.load().broker.allow_crypto is False


# -- net exposure -------------------------------------------------------------


def test_the_gate_checks_net_exposure_not_only_gross() -> None:
    source = inspect.getsource(RiskManager.evaluate_entry)
    assert "max_net_exposure_pct" in source
    assert "net_exposure" in source


def test_the_shipped_policy_carries_a_net_limit() -> None:
    portfolio = RiskPolicy.load().portfolio
    assert portfolio.max_net_exposure_pct > 0
    # Net can never exceed gross, so a net limit above the gross one could
    # never bind and would be a misconfiguration rather than a loosening.
    assert portfolio.max_net_exposure_pct <= portfolio.max_gross_exposure_pct


# -- extended hours: enforced, but not by reading the flag -------------------


def test_no_market_order_can_be_constructed_outside_regular_hours() -> None:
    """The real enforcement. A market order into a pre-market book can fill an
    arbitrary distance from the last print."""
    for session in EXTENDED:
        allowed = SESSION_ORDER_TYPES[session]
        assert OrderType.MARKET not in allowed
        assert allowed == frozenset({OrderType.LIMIT})


def test_the_structural_rule_and_the_policy_flag_agree() -> None:
    """The flag is honoured by a hard-coded table rather than read, so setting
    it false would change nothing. That silent no-op is its own kind of lie,
    even though it fails safe. This asserts the two say the same thing, so a
    future divergence surfaces here instead of in the account.
    """
    limit_only = RiskPolicy.load().broker.extended_hours_limit_orders_only
    structural = all(
        SESSION_ORDER_TYPES[s] <= frozenset({OrderType.LIMIT}) for s in EXTENDED
    )
    assert limit_only == structural


def test_regular_hours_still_permit_market_orders() -> None:
    """A negative control. If the table refused everything everywhere, the
    assertions above would pass while the system placed no orders at all."""
    assert OrderType.MARKET in SESSION_ORDER_TYPES[MarketSession.REGULAR]


def test_a_closed_market_permits_nothing() -> None:
    assert SESSION_ORDER_TYPES[MarketSession.CLOSED] == frozenset()


# -- allow_exits: deliberately not a refusal ---------------------------------


def test_the_exit_path_is_not_gated_on_session() -> None:
    """`allow_exits` is read by nothing, and that is left alone on purpose.

    A session check that refused an exit would trap a position in exactly the
    conditions that made exiting urgent, and the architecture is explicit that
    exits clear with a broken reviewer, a tripped breaker and a stale quote.
    Blocking one because of the clock would undo that.

    What the field usefully expresses is a sanity property, tested below,
    rather than a veto. Recorded here so a future reader finds a decision
    instead of an omission.
    """
    from jarvis.execution.engine import DecisionEngine

    source = inspect.getsource(DecisionEngine.evaluate_exit)
    assert "allow_exits" not in source


def test_every_session_that_permits_entry_also_permits_exit() -> None:
    """The property that matters. Being allowed to open a position in a session
    you are not allowed to close one in is a configuration that can only ever
    trap the book."""
    sessions = RiskPolicy.load().sessions
    assert set(sessions.allow_entries) <= set(sessions.allow_exits)


def test_exits_are_permitted_more_widely_than_entries() -> None:
    """Not merely equal. Reducing risk should be available when increasing it
    is not."""
    sessions = RiskPolicy.load().sessions
    assert set(sessions.allow_exits) > set(sessions.allow_entries)
