"""Point-in-time liquidity screening.

The tests that matter here are the look-ahead ones. A screen that can see the
bar it is about to trade into, or that ranks on data from after the as-of date,
produces a candidate list nobody could have built at the time — and every
backtest downstream inherits the lie.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pandas as pd
import pytest

from jarvis.research.screening import LiquidityScreen, ScreenCriteria
from jarvis.storage.bars import BarRepository


def make_bars(
    start: dt.date, days: int, close: float, volume: float, spread: float = 0.01
) -> pd.DataFrame:
    dates = [start + dt.timedelta(days=i) for i in range(days)]
    return pd.DataFrame(
        {
            "date": dates,
            "open": [close] * days,
            "high": [close * (1 + spread)] * days,
            "low": [close * (1 - spread)] * days,
            "close": [close] * days,
            "volume": [volume] * days,
            "div_cash": [0.0] * days,
            "split_factor": [1.0] * days,
        }
    )


@pytest.fixture
def screen(tmp_path) -> LiquidityScreen:
    bars = BarRepository(tmp_path)
    # Liquid: $100 x 1M shares = $100M/day.
    bars.write("LIQUID", make_bars(dt.date(2026, 1, 1), 40, 100.0, 1_000_000))
    # Illiquid: $100 x 100 shares = $10k/day.
    bars.write("THIN", make_bars(dt.date(2026, 1, 1), 40, 100.0, 100))
    # Penny stock, plenty of volume but below the price floor.
    bars.write("PENNY", make_bars(dt.date(2026, 1, 1), 40, 0.50, 100_000_000))
    # Only a handful of sessions.
    bars.write("SPARSE", make_bars(dt.date(2026, 1, 1), 5, 100.0, 1_000_000))
    # Liquid but violently wide daily range.
    bars.write("WILD", make_bars(dt.date(2026, 1, 1), 40, 100.0, 1_000_000, spread=0.30))
    return LiquidityScreen(bars)


AS_OF = dt.date(2026, 2, 20)


# -- criteria ---------------------------------------------------------------


def test_liquid_name_passes(screen) -> None:
    passed, reason, metrics = screen.evaluate("LIQUID", AS_OF, ScreenCriteria())
    assert passed, reason
    assert metrics["dollar_volume"] == pytest.approx(100_000_000, rel=0.01)


def test_illiquid_name_is_rejected(screen) -> None:
    passed, reason, _ = screen.evaluate("THIN", AS_OF, ScreenCriteria())
    assert not passed
    assert reason.startswith("illiquid")


def test_penny_stock_is_rejected_on_price(screen) -> None:
    passed, reason, _ = screen.evaluate("PENNY", AS_OF, ScreenCriteria())
    assert not passed
    assert reason.startswith("price")


def test_sparse_history_is_rejected(screen) -> None:
    """Three liquid days out of twenty is not a liquid security."""
    passed, reason, _ = screen.evaluate("SPARSE", AS_OF, ScreenCriteria())
    assert not passed
    assert reason.startswith("sparse")


def test_violently_wide_range_is_rejected(screen) -> None:
    passed, reason, _ = screen.evaluate("WILD", AS_OF, ScreenCriteria())
    assert not passed
    assert reason.startswith("volatile")


def test_unknown_symbol_reports_no_data(screen) -> None:
    passed, reason, _ = screen.evaluate("NOPE", AS_OF, ScreenCriteria())
    assert not passed
    assert reason.startswith("no_data")


# -- point-in-time discipline ----------------------------------------------


def test_screen_cannot_see_the_as_of_bar(tmp_path) -> None:
    """On the morning of D the strategy has D-1's close, not D's.

    The final bar is given a wildly different price; if the screen reports it,
    the window is inclusive and the screen is peeking at the session it is
    about to trade into.
    """
    bars = BarRepository(tmp_path)
    frame = make_bars(dt.date(2026, 1, 1), 30, 100.0, 1_000_000)
    frame.loc[frame.index[-1], "close"] = 999.0
    bars.write("X", frame)

    as_of = frame["date"].iloc[-1]
    _, _, metrics = LiquidityScreen(bars).evaluate("X", as_of, ScreenCriteria())
    assert metrics["last_close"] == 100.0


def test_screen_ignores_bars_after_the_as_of_date(tmp_path) -> None:
    """Data from the future must not influence a historical screen."""
    bars = BarRepository(tmp_path)
    early = make_bars(dt.date(2026, 1, 1), 20, 100.0, 1_000_000)
    later = make_bars(dt.date(2026, 3, 1), 20, 100.0, 500_000_000)  # huge later volume
    bars.write("X", pd.concat([early, later], ignore_index=True))

    _, _, metrics = LiquidityScreen(bars).evaluate(
        "X", dt.date(2026, 2, 1), ScreenCriteria()
    )
    assert metrics["dollar_volume"] == pytest.approx(100_000_000, rel=0.01)


def test_a_symbol_with_no_prior_history_is_not_screenable(tmp_path) -> None:
    """A newly listed name has no lookback, and must not be silently included."""
    bars = BarRepository(tmp_path)
    bars.write("NEW", make_bars(dt.date(2026, 3, 1), 20, 100.0, 1_000_000))
    passed, reason, _ = LiquidityScreen(bars).evaluate(
        "NEW", dt.date(2026, 1, 15), ScreenCriteria()
    )
    assert not passed
    assert reason.startswith("no_data")


# -- run and reporting ------------------------------------------------------


def test_run_partitions_into_passed_and_rejected(screen) -> None:
    result = screen.run(AS_OF)
    assert "LIQUID" in result.passed
    assert set(result.rejected) >= {"THIN", "PENNY", "SPARSE", "WILD"}
    assert result.considered == 5


def test_rejection_summary_counts_by_reason(screen) -> None:
    summary = screen.run(AS_OF).rejection_summary()
    assert summary["illiquid"] == 1
    assert summary["price"] == 1


def test_top_ranks_only_passing_names(screen) -> None:
    top = screen.run(AS_OF).top(5)
    assert top[0][0] == "LIQUID"
    assert all(sym not in {"THIN", "PENNY"} for sym, _ in top)


def test_explicit_symbol_list_overrides_the_universe(screen) -> None:
    result = screen.run(AS_OF, symbols=["LIQUID"])
    assert result.considered == 1
    assert result.passed == ["LIQUID"]


def test_criteria_are_configurable(screen) -> None:
    """Relaxing the threshold must let the thin name through."""
    lenient = ScreenCriteria(min_dollar_volume=Decimal("1000"))
    passed, _, _ = screen.evaluate("THIN", AS_OF, lenient)
    assert passed


def test_audit_without_a_universe_reports_not_checked(screen) -> None:
    assert screen.audit(screen.run(AS_OF))["checked"] is False
