"""FX conversion, tested on the mistake that would be silent.

Getting the direction backwards produces a number wrong by the square of the
rate -- a factor of 50 for CNY -- and it still looks like a number, so nothing
downstream would question it. Most of this file is about that.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from jarvis.research.fx import (
    FX_SERIES,
    MAX_STALE_DAYS,
    FxTable,
    load_fx_table,
    orient_observations,
    save_fx_table,
)

DAY = dt.date(2026, 9, 11)


def _table() -> FxTable:
    return FxTable(
        {
            "cny": {DAY: 0.149076},
            "jpy": {DAY: 0.006506},
            "eur": {DAY: 1.160400},
        }
    )


class TestDirection:
    """USD per unit, always. The expensive mistake, made in one place."""

    def test_a_foreign_per_usd_series_is_inverted(self):
        """DEXCHUS publishes 7.1 CNY per USD; a yuan is ~0.14 USD."""
        oriented = orient_observations("cny", [(DAY, 6.7079)])
        assert oriented[DAY] == pytest.approx(1 / 6.7079, rel=1e-9)
        assert 0.05 < oriented[DAY] < 0.5

    def test_a_usd_per_foreign_series_is_left_alone(self):
        """DEXUSEU already publishes USD per euro."""
        oriented = orient_observations("eur", [(DAY, 1.1604)])
        assert oriented[DAY] == pytest.approx(1.1604)

    def test_every_configured_series_lands_in_a_plausible_range(self):
        """A flipped direction is orders of magnitude out, so this catches it."""
        plausible = {
            "jpy": (0.001, 0.02),
            "cny": (0.05, 0.5),
            "inr": (0.005, 0.05),
            "eur": (0.8, 2.0),
            "gbp": (0.9, 2.5),
            "chf": (0.8, 2.0),
            "hkd": (0.05, 0.3),
            "cad": (0.5, 1.0),
            "twd": (0.01, 0.1),
            "dkk": (0.1, 0.3),
        }
        published = {
            "jpy": 153.7, "cny": 6.7079, "inr": 95.5, "eur": 1.1604,
            "gbp": 1.3524, "chf": 0.8159, "hkd": 7.8427, "cad": 1.3864,
            "twd": 31.64, "dkk": 6.4417,
        }
        for currency, raw in published.items():
            oriented = orient_observations(currency, [(DAY, raw)])[DAY]
            low, high = plausible[currency]
            assert low <= oriented <= high, f"{currency} oriented to {oriented}"

    def test_the_series_map_declares_direction_for_every_currency(self):
        for currency, series in FX_SERIES.items():
            assert isinstance(series.foreign_per_usd, bool)
            assert series.series_id.startswith("DEX")


class TestConversion:
    def test_usd_is_the_identity_and_needs_no_series(self):
        assert FxTable({}).to_usd(100.0, "usd", DAY) == 100.0

    def test_a_cny_value_shrinks_by_roughly_seven(self):
        converted = _table().to_usd(1_000_000.0, "cny", DAY)
        assert converted == pytest.approx(149_076.0, rel=1e-6)

    def test_an_unknown_currency_returns_none_rather_than_the_input(self):
        """Passing the value through unchanged would be the original bug."""
        assert _table().to_usd(100.0, "brl", DAY) is None

    def test_an_empty_table_converts_nothing(self):
        """Degrading to the old, safe answer: discard rather than guess."""
        assert FxTable({}).to_usd(100.0, "cny", DAY) is None


class TestCarryForward:
    """Foreign and US markets close on different days."""

    def test_a_rate_is_carried_over_a_weekend(self):
        table = _table()
        found = table.rate("cny", DAY + dt.timedelta(days=3))
        assert found is not None
        assert found.carried_days == 3
        assert found.observed == DAY

    def test_it_is_not_carried_indefinitely(self):
        table = _table()
        assert table.rate("cny", DAY + dt.timedelta(days=MAX_STALE_DAYS)) is not None
        assert table.rate("cny", DAY + dt.timedelta(days=MAX_STALE_DAYS + 1)) is None

    def test_a_rate_is_never_carried_BACKWARDS(self):
        """Using tomorrow's rate on today's filing is look-ahead."""
        assert _table().rate("cny", DAY - dt.timedelta(days=1)) is None


class TestCache:
    def test_rates_round_trip_through_the_file(self, tmp_path):
        path = tmp_path / "fx.json"
        written = save_fx_table({"cny": {DAY: 0.149076}}, path)
        assert written == 1
        table = load_fx_table(path)
        assert table.rate("cny", DAY).usd_per_unit == pytest.approx(0.149076)

    def test_a_missing_file_is_an_empty_table_not_an_error(self, tmp_path):
        assert len(load_fx_table(tmp_path / "absent.json")) == 0

    def test_a_corrupt_file_is_an_empty_table_not_an_error(self, tmp_path):
        path = tmp_path / "fx.json"
        path.write_text("{not json", encoding="utf-8")
        assert len(load_fx_table(path)) == 0

    def test_an_unknown_currency_in_the_cache_is_ignored(self, tmp_path):
        path = tmp_path / "fx.json"
        path.write_text(
            json.dumps({"rates": {"xxx": {DAY.isoformat(): 1.0}}}), encoding="utf-8"
        )
        assert "xxx" not in load_fx_table(path).currencies


def test_a_missing_observation_is_dropped_not_interpolated():
    """FRED publishes '.' for a closed market; it arrives as None."""
    oriented = orient_observations("cny", [(DAY, None), (DAY, 6.7079)])
    assert len(oriented) == 1


def test_a_nonpositive_rate_is_refused():
    assert orient_observations("cny", [(DAY, 0.0)]) == {}
    assert orient_observations("cny", [(DAY, -1.0)]) == {}
