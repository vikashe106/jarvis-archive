"""The wide refresh set: liquid names first, then new names largest first."""
from __future__ import annotations

import datetime as dt

import pandas as pd

from jarvis.storage.wide_universe import FILE, load_or_build, refresh_symbols

TODAY = dt.date(2026, 12, 14)


def _seed(tmp_path, built: str = TODAY.isoformat()) -> None:
    liq = tmp_path / "reference/liquid_universe"
    liq.mkdir(parents=True)
    pd.DataFrame({"symbol": ["AAPL", "SPY", "ZZZ", "DEAD"],
                  "passed": [True, True, True, False]}).to_parquet(liq / "2026-09-30.parquet")
    pd.DataFrame({"symbol": ["SNAP", "AAPL", "AAOI"], "passed": True,
                  "dollar_volume": [9e8, 5e9, 2e8], "built": built}).to_parquet(tmp_path / FILE)


def test_order_is_spy_then_liquid_then_wide_by_dollar_volume(tmp_path):
    _seed(tmp_path)
    assert refresh_symbols(tmp_path, TODAY) == ["SPY", "AAPL", "ZZZ", "SNAP", "AAOI"]


def test_a_failed_liquid_name_is_not_added_unless_the_wide_set_has_it(tmp_path):
    _seed(tmp_path)
    assert "DEAD" not in refresh_symbols(tmp_path, TODAY)


def test_a_fresh_cache_is_reused_without_a_rebuild(tmp_path):
    _seed(tmp_path)
    assert list(load_or_build(tmp_path, TODAY)["symbol"]) == ["SNAP", "AAPL", "AAOI"]
