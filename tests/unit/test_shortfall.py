"""Implementation shortfall.

Two things carry the weight. Cost has to be signed correctly -- paying up on a
buy and receiving less on a sell are both costs, and getting the sign wrong on
one side makes half the fills look like gains. And a thin sample has to stay
mostly prior, because a confident number from a handful of fills is worse than
the guess it replaced.
"""

from __future__ import annotations

import datetime as dt

import pytest

from jarvis.execution.shortfall import (
    ASSUMED_PRIOR_BPS,
    ShortfallModel,
    ShortfallObservation,
)

PLACED = dt.datetime(2026, 9, 1, 14, 50, tzinfo=dt.UTC)


def fill(
    side: str = "buy",
    arrival: float = 100.0,
    filled: float = 100.10,
    order_type: str = "market",
    **kw,
) -> ShortfallObservation:
    return ShortfallObservation(
        symbol="TEST",
        side=side,
        quantity=kw.pop("quantity", 10.0),
        arrival_price=arrival,
        fill_price=filled,
        order_type=order_type,
        notional=kw.pop("notional", 1000.0),
        **kw,
    )


# -- the sign convention ----------------------------------------------------


def test_paying_up_on_a_buy_is_a_cost() -> None:
    assert fill("buy", arrival=100.0, filled=100.10).execution_bps == pytest.approx(10.0)


def test_receiving_less_on_a_sell_is_also_a_cost() -> None:
    """Getting this sign wrong makes half of all fills look like gains."""
    assert fill("sell", arrival=100.0, filled=99.90).execution_bps == pytest.approx(10.0)


def test_a_better_fill_is_a_negative_cost_on_both_sides() -> None:
    assert fill("buy", arrival=100.0, filled=99.90).execution_bps == pytest.approx(-10.0)
    assert fill("sell", arrival=100.0, filled=100.10).execution_bps == pytest.approx(-10.0)


def test_an_unusable_arrival_price_yields_no_measurement() -> None:
    assert fill(arrival=0.0).execution_bps is None


# -- the decomposition -------------------------------------------------------


def test_delay_cost_is_separate_from_execution_cost() -> None:
    """They have different causes and different fixes: act sooner, or trade
    smaller."""
    observation = fill(
        "buy", arrival=100.0, filled=100.10, decision_price=99.50
    )
    assert observation.delay_bps == pytest.approx(50.25, rel=1e-3)
    assert observation.execution_bps == pytest.approx(10.0)


def test_delay_is_undefined_without_a_decision_price() -> None:
    """Substituting the arrival price would show zero delay cost always."""
    assert fill().delay_bps is None


def test_reversion_distinguishes_impact_from_being_early() -> None:
    """Price coming back means we moved it; price continuing means we were
    early. Identical in a single slippage number, opposite responses."""
    came_back = fill("buy", arrival=100.0, filled=100.10, post_trade_price=100.00)
    kept_going = fill("buy", arrival=100.0, filled=100.10, post_trade_price=100.50)
    assert came_back.reversion_bps > 0
    assert kept_going.reversion_bps < 0


def test_latency_is_measured_when_both_timestamps_exist() -> None:
    observation = fill(
        placed_at=PLACED,
        first_fill_at=PLACED + dt.timedelta(milliseconds=133),
    )
    assert observation.latency_ms == pytest.approx(133.0)


def test_latency_is_none_without_timestamps() -> None:
    assert fill().latency_ms is None


def test_fees_are_expressed_in_basis_points() -> None:
    assert fill(fees=0.50, notional=1000.0).fee_bps == pytest.approx(5.0)


def test_zero_notional_does_not_divide_by_zero() -> None:
    assert fill(fees=1.0, notional=0.0).fee_bps == 0.0


# -- a thin sample stays prior ----------------------------------------------


def test_no_fills_returns_the_prior_untouched() -> None:
    estimate = ShortfallModel().estimate()
    assert estimate.one_way_bps == ASSUMED_PRIOR_BPS
    assert estimate.evidence_weight == 0.0
    assert not estimate.is_evidence_based
    assert any("prior unchanged" in n for n in estimate.notes)


def test_a_handful_of_fills_is_mostly_prior() -> None:
    """A confident number from four fills is worse than the guess it replaced."""
    model = ShortfallModel()
    for _ in range(4):
        model.add(fill(filled=100.02))
    estimate = model.estimate()
    assert estimate.evidence_weight < 0.5
    assert not estimate.is_evidence_based
    assert any("below the" in n for n in estimate.notes)


def test_evidence_weight_rises_with_the_square_root_of_the_sample() -> None:
    """Four fills are not four times as informative as one."""
    weights = []
    for count in (1, 4, 16):
        model = ShortfallModel()
        for _ in range(count):
            model.add(fill())
        weights.append(model.estimate().evidence_weight)
    assert weights[0] < weights[1] < weights[2]
    assert weights[1] == pytest.approx(2 * weights[0], rel=1e-6)


def test_a_full_sample_becomes_evidence_based() -> None:
    model = ShortfallModel()
    for _ in range(40):
        model.add(fill(filled=100.03))
    assert model.estimate().is_evidence_based


# -- conservatism ------------------------------------------------------------


def test_a_consistently_cheap_profile_is_believed() -> None:
    """Flooring the estimate at the prior would make measuring pointless.

    Fifty consistent fills at half a basis point are evidence, and refusing to
    act on them is not conservatism, it is ignoring the data we collected.
    """
    model = ShortfallModel(prior_bps=5.0)
    for _ in range(50):
        model.add(fill(filled=100.005))   # 0.5 bps, tight distribution
    estimate = model.estimate()
    assert estimate.one_way_bps < 2.0


def test_a_fat_right_tail_raises_the_estimate_above_the_median() -> None:
    """Cost aggregates linearly over trades, so a strategy pays the MEAN.

    The median discards exactly the tail that does the damage. Our own market
    orders show a median of 0.9bps against a 90th percentile of 50bps, and
    sizing off the median would understate lifetime cost several-fold.
    """
    model = ShortfallModel(prior_bps=5.0)
    for _ in range(40):
        model.add(fill(filled=100.005))   # cheap centre
    for _ in range(10):
        model.add(fill(filled=100.50))    # 50 bps tail
    estimate = model.estimate(conservative=True)
    assert estimate.measured_median_bps < 1.0
    assert estimate.one_way_bps > estimate.measured_median_bps


def test_an_expensive_measurement_does_raise_the_estimate() -> None:
    model = ShortfallModel(prior_bps=5.0)
    for _ in range(50):
        model.add(fill(filled=100.30))    # 30 bps
    assert model.estimate().one_way_bps > 5.0


def test_a_negative_median_is_reported_but_not_banked() -> None:
    """Fills inside the spread are real for tiny orders, and not a reason to
    assume the next order is free."""
    model = ShortfallModel(prior_bps=5.0)
    for _ in range(50):
        model.add(fill(filled=99.95))     # better than arrival
    estimate = model.estimate()
    assert estimate.measured_median_bps < 0
    assert estimate.one_way_bps >= 0.0
    assert any("NEGATIVE" in n for n in estimate.notes)


def test_conservatism_can_be_switched_off_deliberately() -> None:
    """Only meaningful where the distribution has a tail to be conservative
    about; on a flat one the two coincide."""
    model = ShortfallModel(prior_bps=5.0)
    for _ in range(40):
        model.add(fill(filled=100.005))
    for _ in range(10):
        model.add(fill(filled=100.50))
    assert (
        model.estimate(conservative=False).one_way_bps
        < model.estimate(conservative=True).one_way_bps
    )


# -- order types are not pooled ---------------------------------------------


def test_market_and_limit_are_estimated_separately() -> None:
    """They are different products: one crosses the spread unconditionally, the
    other can miss. Pooling hides both problems."""
    model = ShortfallModel()
    for _ in range(20):
        model.add(fill(order_type="market", filled=100.02))
    for _ in range(20):
        model.add(fill(order_type="limit", filled=100.40))
    assert (
        model.estimate("limit").measured_median_bps
        > model.estimate("market").measured_median_bps
    )


def test_an_unseen_order_type_falls_back_to_the_prior() -> None:
    model = ShortfallModel()
    model.add(fill(order_type="market"))
    estimate = model.estimate("stop_limit")
    assert estimate.observations == 0
    assert estimate.one_way_bps == ASSUMED_PRIOR_BPS


def test_the_round_trip_is_twice_the_one_way() -> None:
    assert ShortfallModel().estimate().round_trip_bps == pytest.approx(
        2 * ASSUMED_PRIOR_BPS
    )


# -- diagnostics -------------------------------------------------------------


def test_diagnostics_report_nothing_when_empty() -> None:
    assert "no fills" in ShortfallModel().diagnostics()


def test_diagnostics_break_out_by_order_type() -> None:
    model = ShortfallModel()
    model.add(fill(order_type="market"))
    model.add(fill(order_type="limit"))
    text = model.diagnostics()
    assert "market" in text and "limit" in text


def test_diagnostics_name_the_fix_for_temporary_impact() -> None:
    model = ShortfallModel()
    for _ in range(10):
        model.add(fill("buy", arrival=100.0, filled=100.20, post_trade_price=100.0))
    assert "smaller orders" in model.diagnostics()


def test_diagnostics_name_the_fix_for_being_early() -> None:
    model = ShortfallModel()
    for _ in range(10):
        model.add(fill("buy", arrival=100.0, filled=100.05, post_trade_price=100.9))
    assert "acting sooner" in model.diagnostics()
