"""APEX end to end: evidence in, a sized book with exits out.

Every module has unit tests. This is the one that runs them in the order a real
decision runs them -- score, rank, size, place stops, check the sleeves -- and
asserts the properties that only exist at the seams. Those are the ones nothing
else can catch:

  * conviction has to survive the trip into dollars in the right ORDER, so the
    best idea is the biggest position;
  * leverage has to mean the same thing in `sizing` and in `sleeves`, or a book
    reads as 33% core and behaves as 70%;
  * a name the scan refuses must not reappear with a position size;
  * the hard policy has to still bind after everything upstream has agreed.

No network, no filesystem, no broker. Fixed inputs so a failure is a logic
change rather than a market move.
"""

from __future__ import annotations

import pytest

from jarvis.apex.conviction import score
from jarvis.apex.exits import ExitPolicy, plan_exit, risk_scaled_size, thesis_break
from jarvis.apex.leverage import analyse
from jarvis.apex.scan import rank
from jarvis.apex.sizing import SizingPolicy, reconcile_with_hard_policy, size_book
from jarvis.apex.sleeves import Holding, SleevePolicy, review
from jarvis.risk.policy import RiskPolicy

CAPITAL = 1650.0

# Three names spanning the volatility range a real book might hold:
# an index-like compounder, a mid-vol utility, a very high-vol growth name.
UNIVERSE = {
    "STRONG": {
        "earnings_yield": 0.075,
        "ocf_yield": 0.11,
        "book_to_market": 0.55,
        "roe": 0.26,
        "operating_margin": 0.22,
        "debt_to_equity": 0.4,
        "accruals": -0.02,
        "revenue_growth": 0.16,
        "earnings_growth": 0.22,
        "price": 120.0,
        "sma_200": 100.0,
        "volatility": 0.24,
        "beta": 1.05,
    },
    "MIDDLING": {
        "earnings_yield": 0.045,
        "ocf_yield": 0.06,
        "book_to_market": 0.30,
        "roe": 0.12,
        "operating_margin": 0.11,
        "debt_to_equity": 1.3,
        "accruals": -0.01,
        "revenue_growth": 0.05,
        "earnings_growth": 0.04,
        "price": 143.0,
        "sma_200": 150.0,
        "volatility": 0.50,
        "beta": 1.35,
    },
    "WEAK": {
        "earnings_yield": -0.03,
        "ocf_yield": -0.02,
        "roe": -0.20,
        "operating_margin": -0.38,
        "debt_to_equity": 1.1,
        "revenue_growth": 0.62,
        "earnings_growth": -0.4,
        "price": 68.0,
        "sma_200": 50.0,
        "volatility": 0.94,
        "beta": 2.1,
    },
}


@pytest.fixture
def scored():
    return [score(symbol, **inputs) for symbol, inputs in UNIVERSE.items()]


class TestScoreToRank:
    def test_the_strong_name_ranks_first(self, scored) -> None:
        ranked, _ = rank(scored, floor=0.0)
        assert ranked[0].symbol == "STRONG"

    def test_the_unprofitable_name_ranks_last(self, scored) -> None:
        ranked, _ = rank(scored, floor=0.0)
        assert ranked[-1].symbol == "WEAK"

    def test_the_floor_refuses_the_weak_name(self, scored) -> None:
        ranked, _ = rank(scored)
        assert "WEAK" not in [c.symbol for c in ranked]


class TestRankToSize:
    def test_conviction_order_survives_into_dollars(self, scored) -> None:
        """The property the whole chain exists for. If ranking and sizing
        disagree, the scorecard has done nothing."""
        ranked, _ = rank(scored, floor=0.0)
        rows = [
            (c.symbol, c.conviction, UNIVERSE[c.symbol]["volatility"], 1.0)
            for c in ranked
        ]
        book = size_book(rows, capital_usd=CAPITAL, check_hard_policy=False)
        held = book.held
        assert [p.symbol for p in held] == sorted(
            (p.symbol for p in held),
            key=lambda s: -dict((c.symbol, c.conviction) for c in ranked)[s],
        )

    def test_a_refused_name_never_gets_a_position(self, scored) -> None:
        """A name the scan will not surface must not arrive with a size."""
        ranked, _ = rank(scored)
        surfaced = {c.symbol for c in ranked}
        rows = [
            (c.symbol, c.conviction, UNIVERSE[c.symbol]["volatility"], 1.0)
            for c in ranked
        ]
        book = size_book(rows, capital_usd=CAPITAL, check_hard_policy=False)
        assert {p.symbol for p in book.held} <= surfaced
        assert "WEAK" not in {p.symbol for p in book.held}

    def test_volatility_shrinks_the_position_despite_conviction(self, scored) -> None:
        """MIDDLING scores below STRONG and is twice as volatile, so it must be
        smaller for both reasons rather than either one cancelling out."""
        ranked, _ = rank(scored, floor=0.0)
        by_symbol = {c.symbol: c.conviction for c in ranked}
        rows = [
            (s, by_symbol[s], UNIVERSE[s]["volatility"], 1.0)
            for s in ("STRONG", "MIDDLING")
        ]
        book = size_book(rows, capital_usd=CAPITAL, check_hard_policy=False)
        sizes = {p.symbol: p.weight for p in book.positions}
        assert sizes["MIDDLING"] < sizes["STRONG"]


class TestLeverageMeansOneThing:
    def test_effective_exposure_agrees_across_sizing_and_sleeves(self) -> None:
        """A 3x position must be the same number of dollars of index exposure
        whichever module is asked. Disagreement here is how a book reads as 33%
        core and behaves as 70%."""
        book = size_book(
            [("TQQQ", 0.8, 0.196, 3.0)],
            capital_usd=CAPITAL,
            check_hard_policy=False,
        )
        sized = book.held[0]
        exposure_from_sizing = sized.effective_exposure * CAPITAL

        allocation = review(
            [Holding("TQQQ", sized.notional_usd)],
            cash_usd=CAPITAL - sized.notional_usd,
        )
        assert allocation.core_index_exposure_usd == pytest.approx(
            exposure_from_sizing, rel=1e-6
        )

    def test_the_leverage_analysis_agrees_with_the_sizing_drag(self) -> None:
        detail = analyse("QQQ", leverage=3.0, volatility=0.196, assumed_drift=0.08)
        book = size_book(
            [("TQQQ", 1.0, 0.196, 3.0)], capital_usd=CAPITAL, check_hard_policy=False
        )
        sized = book.held[0]
        expected = (sized.assumed_edge * 3.0 - detail.drag) / (0.196 * 3.0) ** 2
        assert sized.kelly_raw == pytest.approx(expected)


class TestSizeToExits:
    def test_every_held_position_can_be_given_a_stop(self, scored) -> None:
        ranked, _ = rank(scored, floor=0.0)
        rows = [
            (c.symbol, c.conviction, UNIVERSE[c.symbol]["volatility"], 1.0)
            for c in ranked
        ]
        book = size_book(rows, capital_usd=CAPITAL, check_hard_policy=False)
        for position in book.held:
            levels = plan_exit(
                position.symbol,
                entry=UNIVERSE[position.symbol]["price"],
                volatility=position.volatility,
            )
            assert levels is not None
            assert levels.stop < levels.entry < levels.target

    def test_risk_scaled_size_agrees_with_the_stop_it_was_given(self) -> None:
        """The two must compose: size x stop distance is the risk budget, and if
        they are computed from different stops the budget is fiction."""
        levels = plan_exit("MIDDLING", entry=143.0, volatility=0.50)
        assert levels is not None
        notional = risk_scaled_size(CAPITAL, levels.stop_pct, max_risk_pct=0.01)
        assert notional * levels.stop_pct == pytest.approx(CAPITAL * 0.01)

    def test_a_broken_thesis_closes_a_position_the_stop_would_hold(self) -> None:
        """The two exits are independent on purpose. A name can sit above its
        stop and still be one you would not open today."""
        breaks, _ = thesis_break(0.10, policy=ExitPolicy())
        assert breaks
        holds, _ = thesis_break(0.70, policy=ExitPolicy())
        assert not holds


class TestHardPolicyStillBinds:
    def test_an_aggressive_book_is_refused_after_everything_agreed(self) -> None:
        """Every layer upstream can be satisfied and the envelope still says no.
        That is the point of invariant 7, and it has to survive composition."""
        book = size_book(
            [("STRONG", 0.95, 0.24, 1.0)],
            capital_usd=CAPITAL,
            policy=SizingPolicy(max_cap=0.50, kelly_multiplier=1.0),
            check_hard_policy=False,
        )
        refusals = reconcile_with_hard_policy(book, policy=RiskPolicy())
        assert refusals
        assert any("max_position_pct" in r for r in refusals)

    def test_the_sleeve_review_sees_the_same_book(self) -> None:
        book = size_book(
            [("STRONG", 0.8, 0.24, 1.0), ("MIDDLING", 0.6, 0.50, 1.0)],
            capital_usd=CAPITAL,
            check_hard_policy=False,
        )
        invested = sum(p.notional_usd for p in book.held)
        allocation = review(
            [Holding(p.symbol, p.notional_usd) for p in book.held],
            cash_usd=CAPITAL - invested,
            policy=SleevePolicy(),
        )
        assert allocation.capital_usd == pytest.approx(CAPITAL, rel=1e-9)
        # No index proxy in this book, so the core is empty and the policy must
        # ask for index exposure rather than silently reporting a healthy book.
        assert allocation.core_pct == pytest.approx(0.0)
        assert any("buy $" in action for action in allocation.actions)
