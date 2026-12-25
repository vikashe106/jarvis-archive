"""The liquidity screen, and the ways it could quietly be wrong.

The tests that matter here are not the threshold arithmetic -- that is obvious
and would pass whatever the code did. They are the four failure modes that
produce a screen which looks correct and is not: a future-leaking as-of, a price
floor applied to adjusted prices, a spread estimator with a noise floor above
its own threshold, and an as-of query that rounds to the nearest snapshot rather
than the latest prior one.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from jarvis.storage.liquid_universe import (
    LiquidityCriteria,
    LiquidUniverseRepository,
    Snapshot,
    corwin_schultz_spread,
    screen_symbol,
)

AS_OF = dt.date(2025, 6, 30)


def bars(
    n: int = 400,
    *,
    price: float = 50.0,
    volume: float = 1_000_000.0,
    end: dt.date = AS_OF,
    step: int = 1,
    seed: int = 0,
) -> pd.DataFrame:
    """A clean, liquid, complete price history ending on `end`.

    The path is a random walk rather than a flat line, and that is not
    decoration. On a flat price series the entire high-low range is, by
    construction, attributable to the spread -- so a fixture with a constant 4%
    range is a genuine 400bps name and the screen is right to reject it. An
    earlier version of this fixture did exactly that and the estimator was
    briefly suspected of being wrong when it was reading the input correctly.
    """
    rng = np.random.default_rng(seed)
    dates = [end - dt.timedelta(days=step * i) for i in range(n)][::-1]
    close = price * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    intraday = np.abs(rng.normal(0, 0.01, n)) + 0.004
    return pd.DataFrame(
        {
            "date": dates,
            "open": close,
            "high": close * (1 + intraday),
            "low": close * (1 - intraday),
            "close": close,
            "adj_close": close,
            "volume": np.full(n, volume),
        }
    )


def criteria(**kw) -> LiquidityCriteria:
    return LiquidityCriteria(**kw)


# -- the screen passes what it should ---------------------------------------


def test_a_liquid_name_passes() -> None:
    m = screen_symbol("AAA", bars(), AS_OF, criteria())
    assert m.passed
    assert m.reason == ""
    assert m.dollar_volume > 40_000_000.0


# -- point-in-time: the failure that invalidates every downstream result ----


def test_bars_after_the_as_of_date_are_ignored() -> None:
    """A screen that sees one future bar sees it for every name on every date,
    and the result still looks entirely reasonable."""
    frame = bars(n=400)
    future = frame.copy()
    future["date"] = [d + dt.timedelta(days=400) for d in frame["date"]]
    combined = pd.concat([frame, future], ignore_index=True)

    a = screen_symbol("AAA", frame, AS_OF, criteria())
    b = screen_symbol("AAA", combined, AS_OF, criteria())
    assert a.history_days == b.history_days
    assert a.price == b.price
    assert a.dollar_volume == b.dollar_volume


def test_a_name_that_stopped_trading_before_the_date_is_excluded() -> None:
    """This, not a metadata field, is what actually detects a delisting -- and
    it behaves identically in a backtest and live."""
    dead = bars(end=AS_OF - dt.timedelta(days=60))
    m = screen_symbol("DEAD", dead, AS_OF, criteria())
    assert not m.passed
    assert m.reason == "not_trading"


def test_a_name_delisted_after_the_date_still_passes_on_it() -> None:
    """Survivorship works in both directions. Excluding a name from a 2024
    universe because it died in 2025 is exactly the bias the universe module
    exists to avoid."""
    frame = bars(n=400, end=AS_OF)
    m = screen_symbol("SIVBQ", frame, AS_OF, criteria())
    assert m.passed


# -- the price floor must see raw prices ------------------------------------


def test_the_price_floor_uses_raw_close_not_adjusted() -> None:
    """AITX passed a $3 floor at a split-adjusted $470,000 while trading at
    $0.0047. A floor applied to adjusted prices admits precisely the sub-penny
    names it exists to exclude."""
    frame = bars(n=400, price=0.0047, volume=5_000_000_000.0)
    frame["close"] = 0.0047  # sub-penny, flat
    # What a 1:100,000 reverse split does to the adjusted series.
    frame["adj_close"] = frame["close"] * 100_000

    m = screen_symbol("AITX", frame, AS_OF, criteria())
    assert not m.passed
    assert m.reason == "price_too_low"
    assert m.price == pytest.approx(0.0047)


def test_dollar_volume_uses_raw_price_times_raw_volume() -> None:
    """It is a claim about dollars that changed hands that day, which is a fact
    about the day and not about later corporate actions."""
    frame = bars(n=400, price=10.0, volume=100_000.0)
    frame["close"] = 10.0
    frame["adj_close"] = frame["close"] * 500
    m = screen_symbol("X", frame, AS_OF, criteria())
    assert m.dollar_volume == pytest.approx(1_000_000.0)
    assert m.reason == "illiquid"


# -- individual thresholds ---------------------------------------------------


def test_a_thin_name_is_rejected_as_illiquid() -> None:
    m = screen_symbol("THIN", bars(volume=1_000.0), AS_OF, criteria())
    assert not m.passed and m.reason == "illiquid"


def test_a_short_history_is_rejected() -> None:
    """The swing feature family reaches a 300-day average; a name without the
    bars produces NaN in exactly the slowest, most stable signals."""
    m = screen_symbol("NEW", bars(n=120), AS_OF, criteria())
    assert not m.passed and m.reason == "insufficient_history"


def test_a_name_with_gappy_data_is_rejected() -> None:
    """Trading 60% of sessions means the next bar is not reliably there when an
    exit needs it."""
    frame = bars(n=400, step=2)  # a bar every other calendar day
    m = screen_symbol("GAPPY", frame, AS_OF, criteria())
    assert not m.passed and m.reason == "incomplete_data"


def test_a_wide_spread_is_rejected() -> None:
    rng = np.random.default_rng(0)
    frame = bars(n=400)
    noise = rng.normal(0, 0.05, len(frame))
    frame["high"] = frame["close"] * (1 + 0.15 + np.abs(noise))
    frame["low"] = frame["close"] * (1 - 0.15 - np.abs(noise))
    m = screen_symbol("WIDE", frame, AS_OF, criteria())
    assert not m.passed and m.reason == "spread_too_wide"


def test_no_bars_at_all() -> None:
    m = screen_symbol("GHOST", pd.DataFrame(), AS_OF, criteria())
    assert not m.passed and m.reason == "no_bars"


def test_bars_that_all_postdate_the_screen() -> None:
    frame = bars(n=400, end=AS_OF + dt.timedelta(days=500))
    m = screen_symbol("FUTURE", frame, AS_OF, criteria())
    assert not m.passed and m.reason == "no_bars"


# -- the spread estimator ----------------------------------------------------


def _simulate(true_spread: float, n: int = 1500, vol: float = 0.02, seed: int = 0):
    """Intraday GBM whose observed high/low carry a known bid-ask bounce."""
    rng = np.random.default_rng(seed)
    high, low, close = np.empty(n), np.empty(n), np.empty(n)
    price = 100.0
    for i in range(n):
        path = price * np.exp(np.cumsum(rng.normal(0, vol / 10.0, 100)))
        high[i] = path.max() * (1 + true_spread / 2)
        low[i] = path.min() * (1 - true_spread / 2)
        close[i] = price = path[-1]
    return high, low, close


def test_the_spread_estimator_recovers_a_known_spread() -> None:
    high, low, close = _simulate(0.01)
    estimate = corwin_schultz_spread(high, low, close)
    assert estimate == pytest.approx(0.01, abs=0.003)


def test_the_estimator_has_no_floor_at_zero_spread() -> None:
    """The published clip-then-average form reads 74bps on a true spread of
    zero, which is most of this screen's 100bps threshold. A screen built on it
    would reject the most liquid names in the market and admit nothing in
    exchange."""
    high, low, close = _simulate(0.0)
    assert corwin_schultz_spread(high, low, close) < 0.001


def test_the_estimator_orders_names_correctly() -> None:
    """Cross-sectional ranking is what a screen actually consumes."""
    estimates = [
        corwin_schultz_spread(*_simulate(s, seed=3)) for s in (0.001, 0.01, 0.03)
    ]
    assert estimates == sorted(estimates)


def test_the_overnight_adjustment_removes_gap_induced_bias() -> None:
    """A gap inflates the two-day range without inflating either one-day range.
    The two-day range enters the estimator negatively, so a gapping name reads
    as TIGHTER than it is -- the direction that admits names to a screen rather
    than excluding them."""
    rng = np.random.default_rng(11)
    high, low, close = _simulate(0.01, seed=5)
    drift = np.exp(np.cumsum(rng.normal(0, 0.01, len(high))))
    high, low, close = high * drift, low * drift, close * drift

    unadjusted = corwin_schultz_spread(high, low)
    adjusted = corwin_schultz_spread(high, low, close)
    assert unadjusted < adjusted < 0.01
    assert abs(adjusted - 0.01) < abs(unadjusted - 0.01)


def test_degenerate_spread_inputs_return_nan_not_a_number() -> None:
    assert math.isnan(corwin_schultz_spread(np.array([10.0]), np.array([9.0])))
    assert math.isnan(
        corwin_schultz_spread(np.array([10.0, 10.0]), np.array([0.0, 0.0]))
    )


def test_a_flat_price_has_no_spread() -> None:
    flat = np.full(50, 10.0)
    assert corwin_schultz_spread(flat, flat) == pytest.approx(0.0)


def test_an_unmeasurable_spread_fails_the_screen() -> None:
    """Admitting it would mean the names passing most easily are the ones we
    know least about."""
    frame = bars(n=400)
    frame["high"] = np.nan
    frame["low"] = np.nan
    m = screen_symbol("OPAQUE", frame, AS_OF, criteria())
    assert not m.passed and m.reason == "spread_too_wide"


# -- snapshots and as-of queries --------------------------------------------


def snapshot(date: dt.date, symbols: list[str]) -> Snapshot:
    frame = pd.DataFrame({"symbol": symbols, "passed": [True] * len(symbols)})
    return Snapshot(
        as_of=date,
        criteria=criteria(),
        symbols=symbols,
        metrics=frame,
        candidates=len(symbols) + 10,
    )


def test_as_of_returns_the_latest_snapshot_at_or_before_the_date(tmp_path) -> None:
    store = LiquidUniverseRepository(tmp_path)
    store.write(snapshot(dt.date(2024, 3, 31), ["AAA", "BBB"]))
    store.write(snapshot(dt.date(2024, 6, 30), ["CCC"]))
    assert store.as_of(dt.date(2024, 5, 15)) == ["AAA", "BBB"]
    assert store.as_of(dt.date(2024, 6, 30)) == ["CCC"]


def test_as_of_never_rounds_forward_to_a_nearer_future_snapshot(tmp_path) -> None:
    """A backtest on 2024-06-29 must not be handed the membership list that
    reflects the liquidity of 30 June."""
    store = LiquidUniverseRepository(tmp_path)
    store.write(snapshot(dt.date(2024, 3, 31), ["AAA"]))
    store.write(snapshot(dt.date(2024, 6, 30), ["ZZZ"]))
    assert store.as_of(dt.date(2024, 6, 29)) == ["AAA"]


def test_as_of_before_every_snapshot_raises(tmp_path) -> None:
    store = LiquidUniverseRepository(tmp_path)
    store.write(snapshot(dt.date(2024, 6, 30), ["AAA"]))
    with pytest.raises(FileNotFoundError, match="at or before"):
        store.as_of(dt.date(2023, 1, 1))


def test_a_snapshot_round_trips(tmp_path) -> None:
    store = LiquidUniverseRepository(tmp_path)
    store.write(snapshot(dt.date(2024, 6, 30), ["AAA", "BBB"]))
    assert store.dates() == [dt.date(2024, 6, 30)]
    assert sorted(store.read(dt.date(2024, 6, 30))["symbol"]) == ["AAA", "BBB"]


def test_rejected_rows_are_excluded_from_as_of(tmp_path) -> None:
    store = LiquidUniverseRepository(tmp_path)
    frame = pd.DataFrame(
        {"symbol": ["GOOD", "BAD"], "passed": [True, False]}
    )
    store.write(
        Snapshot(
            as_of=dt.date(2024, 6, 30),
            criteria=criteria(),
            symbols=["GOOD"],
            metrics=frame,
            candidates=2,
        )
    )
    assert store.as_of(dt.date(2024, 6, 30)) == ["GOOD"]


def test_turnover_counts_entries_and_exits(tmp_path) -> None:
    store = LiquidUniverseRepository(tmp_path)
    store.write(snapshot(dt.date(2024, 3, 31), ["AAA", "BBB", "CCC"]))
    store.write(snapshot(dt.date(2024, 6, 30), ["BBB", "CCC", "DDD"]))
    t = store.turnover(dt.date(2024, 3, 31), dt.date(2024, 6, 30))
    assert t["entered"] == 1 and t["exited"] == 1 and t["retained"] == 2
    assert t["turnover"] == pytest.approx(2 / 4)


def test_a_snapshot_records_why_names_were_excluded(tmp_path) -> None:
    """A screen is a research decision with a large effect on every downstream
    result. The only way to notice a threshold doing something unintended is to
    look at what it removed."""
    snap = Snapshot(
        as_of=AS_OF,
        criteria=criteria(),
        symbols=["AAA"],
        rejected={"illiquid": 40, "price_too_low": 12},
        candidates=53,
    )
    text = snap.render()
    assert "illiquid" in text and "40" in text
    assert snap.pass_rate == pytest.approx(1 / 53)


def test_the_spread_estimate_is_contaminated_by_volatility() -> None:
    """Recorded because it explains a real observation and would otherwise be
    misread. In the built snapshots the median estimate across the same ~620
    large caps is 1.2-4.5bps in calm quarters and 17.1bps for the window
    spanning April 2025. The market's spreads did not widen fourteen-fold; the
    estimator responded to volatility. This is why `spread_bps` is a screen
    input and never a cost model.
    """
    calm = np.mean([corwin_schultz_spread(*_simulate(0.001, n=63, vol=0.01, seed=k))
                    for k in range(40)])
    wild = np.mean([corwin_schultz_spread(*_simulate(0.001, n=63, vol=0.08, seed=k))
                    for k in range(40)])
    assert wild > 2 * calm


def test_the_estimator_cannot_rank_the_tight_end() -> None:
    """About 45% of names passing the dollar-volume test estimate to exactly
    zero. The filter catches the expensive tail; it does not rank liquid names
    against each other, and nothing downstream may treat it as if it did."""
    estimates = np.array(
        [corwin_schultz_spread(*_simulate(0.0005, n=63, seed=k)) for k in range(60)]
    )
    assert (estimates <= 1e-6).mean() > 0.2
