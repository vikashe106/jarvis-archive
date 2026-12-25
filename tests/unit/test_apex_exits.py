"""Stop and target placement.

The test that matters most is the ratchet one. Safety invariant 8 prohibits
widening a stop because a trade is losing, and the way that rule gets broken is
not by anyone deciding to break it -- it is by a trailing calculation being
applied to a falling price and the result being assigned. A version of
`trail_stop` without its `max` would walk a stop to zero one tick at a time
while looking like it was managing the position, and every other test here would
still pass.
"""

from __future__ import annotations

import math

import pytest

from jarvis.apex.exits import (
    ExitPolicy,
    gap_exposure,
    holding_period_sigma,
    plan_exit,
    risk_scaled_size,
    thesis_break,
    trail_stop,
)


class TestRatchet:
    def test_never_lowers_a_stop(self) -> None:
        """Invariant 8, at the one place this module could violate it."""
        assert trail_stop(100.0, 90.0, 0.10) == 100.0
        assert trail_stop(100.0, 50.0, 0.10) == 100.0
        assert trail_stop(100.0, 1.0, 0.10) == 100.0

    def test_raises_behind_a_rising_price(self) -> None:
        assert trail_stop(100.0, 130.0, 0.10) == pytest.approx(117.0)

    def test_monotone_under_repeated_application(self) -> None:
        """Walk a round trip up and back down; the stop must never retreat."""
        stop = 90.0
        history = [100, 110, 125, 140, 120, 95, 80, 60]
        seen = []
        for price in history:
            stop = trail_stop(stop, float(price), 0.10)
            seen.append(stop)
        assert seen == sorted(seen)
        assert stop == pytest.approx(126.0)

    def test_ignores_nonsense_inputs_rather_than_loosening(self) -> None:
        assert trail_stop(100.0, -5.0, 0.10) == 100.0
        assert trail_stop(100.0, 130.0, 0.0) == 100.0
        assert trail_stop(100.0, 130.0, 1.5) == 100.0


class TestStopPlacement:
    def test_scales_with_volatility(self) -> None:
        """The whole point: one percentage cannot serve both of these."""
        calm = plan_exit("VOO", entry=700.0, volatility=0.128)
        wild = plan_exit("RKLB", entry=67.0, volatility=0.936)
        assert calm is not None and wild is not None
        assert wild.stop_pct > calm.stop_pct

    def test_caps_a_runaway_stop_and_says_so(self) -> None:
        """At 94% vol a true 2-sigma stop is 53% away. Capping it is not free,
        and the note has to say the stop is now inside normal movement."""
        result = plan_exit("RKLB", entry=67.0, volatility=0.936)
        assert result is not None
        assert result.stop_pct == pytest.approx(ExitPolicy().max_stop_pct)
        assert result.sigmas < 2.0
        assert any("INSIDE normal movement" in n for n in result.notes)

    def test_floors_a_stop_tighter_than_the_spread(self) -> None:
        result = plan_exit("QUIET", entry=100.0, volatility=0.02)
        assert result is not None
        assert result.stop_pct == pytest.approx(ExitPolicy().min_stop_pct)
        assert any("inside the spread" in n for n in result.notes)

    def test_target_is_a_ratio_of_the_stop(self) -> None:
        policy = ExitPolicy(reward_ratio=2.0)
        result = plan_exit("VST", entry=150.0, volatility=0.499, policy=policy)
        assert result is not None
        assert result.target_pct == pytest.approx(result.stop_pct * 2.0)

    def test_refuses_without_volatility(self) -> None:
        """A stop placed without knowing the name's movement is a number picked
        for how it looks."""
        assert plan_exit("X", entry=100.0, volatility=0.0) is None
        assert plan_exit("X", entry=0.0, volatility=0.3) is None

    def test_sigma_scales_with_the_square_root_of_time(self) -> None:
        one = holding_period_sigma(0.20, 10)
        four = holding_period_sigma(0.20, 40)
        assert four == pytest.approx(2.0 * one)


class TestRiskScaledSize:
    def test_a_wider_stop_buys_a_smaller_position(self) -> None:
        """Risk is size times stop distance, so the two trade off exactly and a
        wide stop is not more dangerous."""
        tight = risk_scaled_size(1650.0, 0.07)
        wide = risk_scaled_size(1650.0, 0.35)
        assert wide == pytest.approx(tight / 5.0)

    def test_risk_is_constant_across_stop_widths(self) -> None:
        for stop_pct in (0.05, 0.15, 0.35):
            size = risk_scaled_size(10_000.0, stop_pct, max_risk_pct=0.01)
            assert size * stop_pct == pytest.approx(100.0)

    def test_zero_on_degenerate_input(self) -> None:
        assert risk_scaled_size(1000.0, 0.0) == 0.0
        assert risk_scaled_size(0.0, 0.1) == 0.0


class TestThesisBreak:
    def test_low_conviction_breaks_the_thesis(self) -> None:
        broken, reason = thesis_break(0.10)
        assert broken
        assert "exit floor" in reason

    def test_healthy_conviction_does_not(self) -> None:
        broken, _ = thesis_break(0.60)
        assert not broken

    def test_missing_conviction_is_not_a_break(self) -> None:
        """A data outage must not be able to liquidate a book."""
        broken, reason = thesis_break(None)
        assert not broken
        assert "data gap" in reason


class TestGapExposure:
    def test_reports_the_unprotected_overnight_move(self) -> None:
        daily, message = gap_exposure(0.07, 0.128)
        assert daily == pytest.approx(0.128 / (252**0.5))
        assert "regular-hours only" in message

    def test_scales_with_volatility(self) -> None:
        quiet, _ = gap_exposure(0.07, 0.13)
        loud, _ = gap_exposure(0.35, 0.94)
        assert loud > quiet


class TestGapSentenceIsSelfContained:
    """The returned sentence must be printable verbatim, premise included.

    A caller that keeps only the number and writes its own words loses the
    premise and inverts the meaning. The CLI did exactly that: it printed "a
    one-day gap is 2.0% at one sigma and passes straight through the stop",
    which asserts that a 2.0% move breaches an 18.3% stop. It does not. The
    claim is about EXECUTION -- stops here are regular-hours only, so an
    overnight gap bypasses the stop mechanism whatever its size.
    """

    def test_the_sentence_states_why_the_gap_gets_through(self) -> None:
        _, note = gap_exposure(0.183, 0.31)
        assert "regular-hours only" in note, (
            "without the premise the sentence reads as a claim about the size "
            "of the gap rather than about when the stop is live"
        )

    def test_the_sentence_names_the_stop_it_is_talking_about(self) -> None:
        """So it cannot be read as being about the one-day move instead."""
        _, note = gap_exposure(0.183, 0.31)
        assert "18.3% stop" in note

    def test_the_one_day_sigma_is_reported_separately_from_the_stop(self) -> None:
        daily, note = gap_exposure(0.183, 0.31)
        assert daily == pytest.approx(0.31 / math.sqrt(252), rel=1e-6)
        assert f"{daily:.1%}" in note
        # The two numbers are different quantities and must both appear, so
        # neither can be mistaken for the other.
        assert "18.3%" in note and f"{daily:.1%}" in note
