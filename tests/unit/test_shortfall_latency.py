"""The arrival price has to be a benchmark, or the measurement is of something else.

Implementation shortfall compares a fill against the price prevailing when the
order was sent. That is a statement about execution only while the two are close
together in time. An order that rests for days and then fills measures the
market's drift over those days, and the honest answer to a large number there is
"the market moved", not "we traded badly".

This matters more than a tidiness argument. The 10.87bps one-way cost is the
hurdle every research rejection in this project is measured against, and one
resting fill was enough to move it to 27.41.
"""

from __future__ import annotations

import datetime as dt

import pytest

from jarvis.execution.shortfall import ShortfallModel, ShortfallObservation

NOW = dt.datetime(2026, 9, 5, 15, 0, tzinfo=dt.UTC)


def fill(
    *,
    bps: float,
    latency_seconds: float | None = 0.15,
    order_type: str = "market",
    symbol: str = "AAA",
) -> ShortfallObservation:
    """A buy whose fill sits `bps` above the arrival price."""
    arrival = 100.0
    return ShortfallObservation(
        symbol=symbol,
        side="buy",
        quantity=1.0,
        arrival_price=arrival,
        fill_price=arrival * (1 + bps / 10_000),
        order_type=order_type,
        placed_at=NOW,
        first_fill_at=(
            NOW + dt.timedelta(seconds=latency_seconds)
            if latency_seconds is not None
            else None
        ),
        notional=arrival,
    )


def model(*observations: ShortfallObservation, **kw) -> ShortfallModel:
    built = ShortfallModel(**kw)
    built.extend(list(observations))
    return built


# -- the guard ---------------------------------------------------------------


def test_a_fill_that_rested_for_days_is_excluded() -> None:
    """The DASH case: 254,305,106ms of latency and 515.9bps of 'shortfall'."""
    resting = fill(bps=515.9, latency_seconds=254_305.0)
    assert not ShortfallModel.arrival_is_a_benchmark(resting, 300.0)


def test_a_prompt_fill_is_kept_however_bad_it_looks() -> None:
    """A fast fill with large slippage is real cost, not a stale benchmark.
    PLTR cost 168bps in 157 milliseconds and belongs in the estimate."""
    prompt = fill(bps=168.0, latency_seconds=0.157)
    assert ShortfallModel.arrival_is_a_benchmark(prompt, 300.0)


def test_one_resting_fill_cannot_move_the_estimate() -> None:
    """The whole point. Without the guard this single observation shifted the
    mean market-order cost from 9.97bps to 27.41bps."""
    clean = [fill(bps=b) for b in (1.0, 2.0, 3.0, 4.0, 5.0)]
    guarded = model(*clean, fill(bps=515.9, latency_seconds=254_305.0))
    assert guarded.estimate("market").measured_mean_bps == pytest.approx(3.0, abs=0.01)


def test_without_the_guard_the_outlier_dominates() -> None:
    """Stated as a test so the guard's value is measured rather than asserted."""
    clean = [fill(bps=b) for b in (1.0, 2.0, 3.0, 4.0, 5.0)]
    outlier = fill(bps=515.9, latency_seconds=254_305.0)
    unguarded = model(*clean, outlier, max_latency_seconds=1e12)
    assert unguarded.estimate("market").measured_mean_bps > 80


def test_excluded_fills_are_counted_not_dropped_silently() -> None:
    """A fill that rested for days is real information about the account. It
    belongs to a different question, not to no question."""
    guarded = model(
        fill(bps=2.0),
        fill(bps=515.9, latency_seconds=254_305.0),
        fill(bps=400.0, latency_seconds=90_000.0),
    )
    assert guarded.stale_arrival_count("market") == 2


def test_a_fill_with_no_timestamps_is_kept() -> None:
    """Discarding everything unlabelled would bias the estimate toward the
    orders that happened to carry metadata."""
    untimed = fill(bps=7.0, latency_seconds=None)
    assert ShortfallModel.arrival_is_a_benchmark(untimed, 300.0)
    assert model(untimed).estimate("market").measured_mean_bps == pytest.approx(7.0)


def test_a_negative_latency_is_refused() -> None:
    """A fill timestamped before its own order is a data fault, not a fast
    execution."""
    impossible = ShortfallObservation(
        symbol="AAA", side="buy", quantity=1.0,
        arrival_price=100.0, fill_price=101.0,
        placed_at=NOW, first_fill_at=NOW - dt.timedelta(minutes=5),
        notional=100.0,
    )
    assert not ShortfallModel.arrival_is_a_benchmark(impossible, 300.0)


def test_the_threshold_is_configurable() -> None:
    slow = fill(bps=50.0, latency_seconds=600.0)
    assert not ShortfallModel.arrival_is_a_benchmark(slow, 300.0)
    assert ShortfallModel.arrival_is_a_benchmark(slow, 900.0)


def test_the_default_threshold_is_generous_against_observed_latency() -> None:
    """Real fills here complete in under 300 milliseconds. Five minutes leaves
    three orders of magnitude of headroom before anything is excluded."""
    assert ShortfallModel.DEFAULT_MAX_LATENCY_SECONDS == 300.0
    assert ShortfallModel.arrival_is_a_benchmark(fill(bps=5.0, latency_seconds=1.0), 300.0)


# -- the estimate still behaves ---------------------------------------------


def test_the_mean_is_still_what_a_strategy_pays() -> None:
    """Cost aggregates linearly over trades, so a hundred trades pay a hundred
    times the mean. The guard removes a measurement error, not the tail."""
    spread = [fill(bps=b) for b in (0.0, 0.0, 0.0, 0.0, 50.0)]
    estimate = model(*spread).estimate("market")
    assert estimate.measured_mean_bps == pytest.approx(10.0)
    assert estimate.measured_median_bps == pytest.approx(0.0)


def test_order_types_stay_separate() -> None:
    """A market order and a marketable limit are different products; pooling
    them understates one and hides the fill risk of the other."""
    mixed = model(
        fill(bps=2.0, order_type="market"),
        fill(bps=40.0, order_type="limit"),
    )
    assert mixed.estimate("market").measured_mean_bps == pytest.approx(2.0)
    assert mixed.estimate("limit").measured_mean_bps == pytest.approx(40.0)
