"""Valuing and judging held positions.

The bug this module was extracted to prevent: prices were read only from the
scan rows, which cover names with fundamentals, so every ETF was invisible --
including VOO, which is the core sleeve. The holdings review reported core
exposure as 0.0% and cash as 70% for a book whose largest position is an index
fund. Nothing failed; the number was simply wrong, and confidently so.

It lived inside a CLI print function where no test could reach it, which is why
these tests exist at all.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jarvis.apex.holdings import HoldingReview, price_for, review_positions


@pytest.fixture
def bars(tmp_path, monkeypatch):
    """A bar store holding an ETF that no scan row will ever mention."""
    folder = tmp_path / "daily"
    folder.mkdir()
    dates = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(400)]
    rng = np.random.default_rng(3)
    walk = 700.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.008, 400)))
    n = len(dates)
    pd.DataFrame(
        {
            "date": dates,
            "open": walk,
            "high": walk,
            "low": walk,
            "close": walk,
            "volume": [1_000_000] * n,
            "div_cash": [0.0] * n,
            "split_factor": [1.0] * n,
        }
    ).to_parquet(folder / "VOO.parquet")

    import jarvis.apex.datafeed as datafeed

    monkeypatch.setattr(datafeed, "PRICES", folder)
    return folder


class TestPriceFallback:
    def test_prefers_the_scan_row(self, bars) -> None:
        rows = {"VOO": {"price": 123.45}}
        assert price_for("VOO", rows) == pytest.approx(123.45)

    def test_falls_back_to_the_bar_store_for_an_etf(self, bars) -> None:
        """The failure that produced core=0.0%. An ETF has no fundamentals, so
        it is absent from every scan row, and it is also the core sleeve."""
        assert price_for("VOO", {}) is not None

    def test_returns_none_when_neither_source_has_it(self, bars) -> None:
        assert price_for("NOSUCHTICKER", {}) is None


class TestReviewPositions:
    def test_values_at_quantity_times_price(self, bars) -> None:
        rows = {"AAA": {"price": 50.0, "volatility": 0.3}}
        review = review_positions([("AAA", 4.0)], {"AAA": 0.6}, rows)[0]
        assert review.value == pytest.approx(200.0)

    def test_an_etf_is_valued_without_a_scan_row(self, bars) -> None:
        review = review_positions([("VOO", 2.0)], {}, {})[0]
        assert review.value is not None
        assert review.value > 0

    def test_an_unscored_holding_is_not_a_break(self, bars) -> None:
        """A data gap must not be able to close a book. VOO has no filings and
        will be unscored forever; that is not deterioration."""
        review = review_positions([("VOO", 1.0)], {}, {})[0]
        assert review.conviction is None
        assert not review.broken
        assert "data gap" in review.reason

    def test_a_low_conviction_holding_is_a_break(self, bars) -> None:
        rows = {"BAD": {"price": 10.0, "volatility": 0.4}}
        review = review_positions([("BAD", 1.0)], {"BAD": 0.05}, rows)[0]
        assert review.broken
        assert "exit floor" in review.reason

    def test_a_healthy_holding_is_held(self, bars) -> None:
        rows = {"OK": {"price": 10.0, "volatility": 0.4}}
        review = review_positions([("OK", 1.0)], {"OK": 0.62}, rows)[0]
        assert not review.broken

    def test_a_stop_is_produced_when_volatility_is_known(self, bars) -> None:
        rows = {"OK": {"price": 100.0, "volatility": 0.30}}
        review = review_positions([("OK", 1.0)], {"OK": 0.62}, rows)[0]
        assert review.levels is not None
        assert review.levels.stop < 100.0

    def test_a_priceless_holding_says_it_is_excluded_from_totals(self, bars) -> None:
        """Silently dropping it from the sleeve totals is how core became 0.0%
        without anything looking wrong."""
        review = review_positions([("NOSUCHTICKER", 1.0)], {}, {})[0]
        assert review.value is None
        assert any("excluded from the sleeve totals" in n for n in review.notes)

    def test_rendering_never_crashes_on_a_priceless_holding(self, bars) -> None:
        review = review_positions([("NOSUCHTICKER", 1.0)], {}, {})[0]
        assert "no price" in review.render()

    def test_reviews_every_position_in_order(self, bars) -> None:
        rows = {s: {"price": 10.0, "volatility": 0.3} for s in ("A", "B", "C")}
        reviews = review_positions(
            [("A", 1.0), ("B", 2.0), ("C", 3.0)], dict.fromkeys("ABC", 0.6), rows
        )
        assert [r.symbol for r in reviews] == ["A", "B", "C"]


class TestHoldingReview:
    def test_value_is_none_without_a_price(self) -> None:
        review = HoldingReview("X", 1.0, None, 0.5, False, "fine")
        assert review.value is None

    def test_render_marks_a_break_clearly(self) -> None:
        review = HoldingReview("X", 1.0, 10.0, 0.05, True, "below the floor")
        assert "CLOSE" in review.render()

    def test_render_shows_unscored_rather_than_a_number(self) -> None:
        review = HoldingReview("VOO", 1.0, 700.0, None, False, "no conviction")
        assert "unscored" in review.render()


class TestReadPositions:
    """One broker read, because there were three.

    The scheduled scan, the holdings command and the reconcile job each grew
    their own copy of the same six lines. Copies drift, and one of these copies
    is the path that decides whether an exit alert is sent.
    """

    def test_a_failure_returns_a_note_not_a_quiet_empty(self, monkeypatch) -> None:
        """Empty-with-no-note and empty-because-unreachable are identical to a
        caller checking for thesis breaks. "The broker was unreachable" must not
        read the same as "nothing is breaking down"."""
        import jarvis.providers.broker.oauth as oauth_module

        def explode(*_a, **_k):
            raise ConnectionError("no route to host")

        monkeypatch.setattr(oauth_module, "RobinhoodOAuthClient", explode)

        from jarvis.apex.holdings import read_positions

        positions, total, note = read_positions()
        assert positions == []
        assert total == 0.0
        assert "broker unreachable" in note
        assert "ConnectionError" in note

    def test_the_socket_guard_is_not_swallowed(self, monkeypatch) -> None:
        """conftest blocks sockets with a bare AssertionError precisely so a
        test cannot quietly make a live call. Catching it here would turn that
        guard into a passing test and the string 'broker unreachable'."""
        import jarvis.providers.broker.oauth as oauth_module

        def guard(*_a, **_k):
            raise AssertionError("network access attempted in a test")

        monkeypatch.setattr(oauth_module, "RobinhoodOAuthClient", guard)

        from jarvis.apex.holdings import read_positions

        with pytest.raises(AssertionError, match="network access"):
            read_positions()
