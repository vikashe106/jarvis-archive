"""The leverage arithmetic.

These tests check identities rather than values. Every formula in
`jarvis.apex.leverage` is a rearrangement of the same growth expression, so the
thing worth asserting is that the rearrangements agree with each other and with
a direct numerical optimum. A test that only pinned 14.52% for QQQ at 3x would
pass just as happily against a sign error somewhere else in the file.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from jarvis.apex import leverage as lev


class TestVarianceDrag:
    def test_zero_at_unit_leverage(self) -> None:
        for sigma in (0.05, 0.22, 0.90):
            assert lev.variance_drag(1.0, sigma) == pytest.approx(0.0)

    def test_negative_below_unit_leverage(self) -> None:
        """De-levering pays the drag rather than charging it."""
        assert lev.variance_drag(0.5, 0.22) < 0.0

    def test_quadratic_in_volatility(self) -> None:
        """Doubling volatility quadruples the bill. This is the whole reason
        leverage on a 90%-vol name is a different instrument from leverage on
        an index."""
        single = lev.variance_drag(3.0, 0.20)
        double = lev.variance_drag(3.0, 0.40)
        assert double == pytest.approx(4.0 * single)

    def test_matches_growth_definition(self) -> None:
        """drag == L * g(1x) - g(Lx), which is what the docstring claims."""
        mu, sigma, mult = 0.08, 0.25, 2.5
        direct = lev.variance_drag(mult, sigma)
        from_growth = mult * lev.levered_growth_rate(
            mu, sigma, 1.0
        ) - lev.levered_growth_rate(mu, sigma, mult)
        assert direct == pytest.approx(from_growth)


class TestBreakeven:
    def test_growth_ties_at_breakeven_drift(self) -> None:
        """The defining property, checked across a grid rather than one point."""
        for sigma in (0.12, 0.22, 0.45):
            for mult in (1.5, 2.0, 3.0):
                mu = lev.breakeven_drift(mult, sigma)
                assert lev.levered_growth_rate(mu, sigma, mult) == pytest.approx(
                    lev.levered_growth_rate(mu, sigma, 1.0)
                )

    def test_leverage_wins_above_and_loses_below(self) -> None:
        sigma, mult = 0.22, 3.0
        mu = lev.breakeven_drift(mult, sigma)
        assert lev.levered_growth_rate(mu + 0.02, sigma, mult) > lev.levered_growth_rate(
            mu + 0.02, sigma, 1.0
        )
        assert lev.levered_growth_rate(mu - 0.02, sigma, mult) < lev.levered_growth_rate(
            mu - 0.02, sigma, 1.0
        )

    def test_rises_with_leverage(self) -> None:
        sigma = 0.22
        drifts = [lev.breakeven_drift(m, sigma) for m in (1.5, 2.0, 2.5, 3.0)]
        assert drifts == sorted(drifts)


class TestOptimalLeverage:
    def test_matches_numerical_maximum(self) -> None:
        """The closed form mu/sigma^2 against a brute-force search."""
        mu, sigma = 0.09, 0.21
        grid = np.linspace(0.01, 6.0, 60_000)
        growths = [lev.levered_growth_rate(mu, sigma, float(m)) for m in grid]
        numerical = float(grid[int(np.argmax(growths))])
        assert lev.optimal_leverage(mu, sigma) == pytest.approx(numerical, abs=1e-3)

    def test_more_leverage_past_the_optimum_lowers_growth(self) -> None:
        mu, sigma = 0.09, 0.21
        star = lev.optimal_leverage(mu, sigma)
        assert lev.levered_growth_rate(mu, sigma, star + 0.5) < lev.levered_growth_rate(
            mu, sigma, star
        )

    def test_infinite_at_zero_volatility(self) -> None:
        assert lev.optimal_leverage(0.08, 0.0) == math.inf


class TestDrawdownProbability:
    def test_certain_when_growth_is_not_positive(self) -> None:
        """A position with non-positive expected growth hits any drawdown
        eventually, and reporting anything below 1.0 would be a lie."""
        assert lev.drawdown_probability(0.0, 0.22, 3.0, 0.5) == 1.0

    def test_monotone_in_depth(self) -> None:
        probs = [
            lev.drawdown_probability(0.10, 0.20, 1.0, d) for d in (0.1, 0.2, 0.4, 0.6)
        ]
        assert probs == sorted(probs, reverse=True)

    def test_leverage_raises_it(self) -> None:
        shallow = lev.drawdown_probability(0.10, 0.20, 1.0, 0.5)
        deep = lev.drawdown_probability(0.10, 0.20, 3.0, 0.5)
        assert deep > shallow

    def test_bounded(self) -> None:
        for mult in (1.0, 2.0, 3.0):
            p = lev.drawdown_probability(0.10, 0.20, mult, 0.3)
            assert 0.0 <= p <= 1.0

    def test_rejects_depth_outside_the_open_unit_interval(self) -> None:
        for bad in (0.0, 1.0, -0.1, 1.5):
            with pytest.raises(ValueError, match="strictly in"):
                lev.drawdown_probability(0.10, 0.20, 1.0, bad)


class TestDiscreteRisks:
    def test_wipeout_move_is_the_reciprocal(self) -> None:
        assert lev.reset_wipeout_move(3.0) == pytest.approx(1 / 3)
        assert lev.reset_wipeout_move(2.0) == pytest.approx(0.5)

    def test_wipeout_rejects_non_positive_leverage(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            lev.reset_wipeout_move(0.0)

    def test_contracts_are_whole_or_none(self) -> None:
        """The case this account actually lives in: one contract unaffordable."""
        contracts, cost = lev.contracts_affordable(1650.0, 21.00)
        assert contracts == 0
        assert cost == 0.0

    def test_contracts_report_true_cost(self) -> None:
        contracts, cost = lev.contracts_affordable(1650.0, 3.50)
        assert contracts == 4
        assert cost == pytest.approx(1400.0)


class TestAnalyse:
    def test_flags_leverage_above_the_optimum(self) -> None:
        a = lev.analyse("TQQQ", leverage=3.0, volatility=0.22, assumed_drift=0.09)
        assert not a.beats_unlevered
        assert any("above the growth-optimal" in n for n in a.notes)

    def test_unit_leverage_is_not_reported_as_losing_to_itself(self) -> None:
        """1x is the baseline. `beats_unlevered` is False there by definition,
        and rendering that as a verdict misreads as an argument against it."""
        rendered = lev.analyse(
            "QQQ", leverage=1.0, volatility=0.20, assumed_drift=0.08
        ).render()
        assert "LOSES to 1x" not in rendered
        assert "the baseline" in rendered

    def test_carries_the_assumption_into_the_output(self) -> None:
        """The assumed drift must be visible wherever the numbers are, so no
        figure here can later be quoted as though it were measured."""
        a = lev.analyse("UPRO", leverage=3.0, volatility=0.18, assumed_drift=0.12)
        assert "assumed drift 12.0%" in a.render()


class TestSensitivity:
    def test_sign_flips_across_plausible_drifts(self) -> None:
        """The point of the sweep: at index volatility, 3x wins on an optimistic
        drift and loses on a pessimistic one, so the position is a bet on the
        drift rather than on the leverage."""
        rows = lev.sensitivity(0.22, 3.0, drifts=(0.02, 0.06, 0.14))
        wins = [won for _, _, _, won in rows]
        assert wins == [False, False, True]

    def test_unlevered_column_is_leverage_independent(self) -> None:
        a = lev.sensitivity(0.22, 2.0)
        b = lev.sensitivity(0.22, 3.0)
        assert [r[2] for r in a] == [r[2] for r in b]
