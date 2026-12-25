"""Loading the scorecard's inputs off disk.

`datafeed` is the only part of APEX that touches the filesystem, and the tests
that matter are the ones about refusing to guess. A price file too short to
support a 200-day average must yield nothing rather than a 60-day average
wearing the same name, and a symbol with no file at all must be an absence
rather than an exception that stops a scan halfway through 900 names.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jarvis.apex.datafeed import (
    MIN_BETA_R2,
    load_betas,
    load_panel,
    price_metrics,
    scan_inputs,
)


def _bars(dates, closes, split_factor=None):
    """A bar frame in the shape the store actually holds.

    `close` is UNADJUSTED, which is the whole point of the split test below.
    """
    n = len(dates)
    return pd.DataFrame(
        {
            "date": list(dates),
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [1_000_000] * n,
            "div_cash": [0.0] * n,
            "split_factor": (
                list(split_factor) if split_factor is not None else [1.0] * n
            ),
        }
    )


@pytest.fixture
def prices(tmp_path, monkeypatch):
    """A synthetic bar store: one long, one short, one broken, one split name."""
    # The last synthetic bar is Monday Feb 3, 2025.
    monkeypatch.setattr("jarvis.apex.datafeed.utc_now",
                        lambda: dt.datetime(2025, 2, 3, 22, tzinfo=dt.UTC))
    folder = tmp_path / "daily"
    folder.mkdir()

    dates = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(400)]
    rng = np.random.default_rng(7)
    walk = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, 400)))
    _bars(dates, walk).to_parquet(folder / "LONG.parquet")
    _bars(dates[:120], walk[:120]).to_parquet(folder / "SHORT.parquet")

    # A 25:1 split halfway through, stored the way the provider stores it: the
    # raw close drops 25x on the split date and `split_factor` records why.
    # This is BKNG's actual shape and it is what broke the first version.
    split_closes = np.concatenate([walk[:200] * 25.0, walk[200:]])
    factors = [1.0] * 400
    factors[200] = 25.0
    _bars(dates, split_closes, factors).to_parquet(folder / "SPLIT.parquet")

    (folder / "BROKEN.parquet").write_text("not a parquet file", encoding="utf-8")
    return folder


class TestPriceMetrics:
    def test_computes_the_three_inputs(self, prices) -> None:
        metrics = price_metrics("LONG", prices_dir=prices)
        assert set(metrics) == {"price", "sma_200", "volatility"}
        assert metrics["volatility"] > 0
        assert metrics["price"] > 0

    def test_sma_uses_exactly_200_observations(self, prices) -> None:
        frame = pd.read_parquet(prices / "LONG.parquet")
        expected = float(frame["close"].astype("float64").tail(200).mean())
        assert price_metrics("LONG", prices_dir=prices)["sma_200"] == pytest.approx(
            expected
        )

    def test_price_is_the_last_close(self, prices) -> None:
        frame = pd.read_parquet(prices / "LONG.parquet")
        assert price_metrics("LONG", prices_dir=prices)["price"] == pytest.approx(
            float(frame["close"].iloc[-1])
        )

    def test_too_short_yields_nothing(self, prices) -> None:
        """120 observations cannot support a 200-day average, and returning one
        computed from 120 would be a different statistic under the same name."""
        assert price_metrics("SHORT", prices_dir=prices) == {}

    def test_missing_file_is_an_absence_not_an_exception(self, prices) -> None:
        """A scan walks ~900 names; one bad symbol must not stop it."""
        assert price_metrics("NOSUCH", prices_dir=prices) == {}

    def test_unreadable_file_is_an_absence_not_an_exception(self, prices) -> None:
        assert price_metrics("BROKEN", prices_dir=prices) == {}

    def test_a_split_does_not_become_volatility(self, prices) -> None:
        """The regression that shipped. Reading the raw `close` across a 25:1
        split puts a -96% single-day return into the estimate: BKNG came back at
        319% annualised volatility and 92% "below" its 200-day, and both fed
        conviction silently for every split name in the universe."""
        split = price_metrics("SPLIT", prices_dir=prices)
        clean = price_metrics("LONG", prices_dir=prices)
        assert split, "a split name must still be priceable"
        assert split["volatility"] == pytest.approx(clean["volatility"], rel=0.25)
        assert split["volatility"] < 0.5

    def test_a_split_does_not_distort_the_200_day(self, prices) -> None:
        """The average must not straddle pre- and post-split price levels."""
        split = price_metrics("SPLIT", prices_dir=prices)
        ratio = split["price"] / split["sma_200"]
        assert 0.5 < ratio < 2.0, f"price/SMA200 of {ratio:.2f} implies a level shift"


class TestLoadPanel:
    def test_takes_the_latest_row_per_symbol(self, tmp_path) -> None:
        """Filings arrive when they arrive, so the panel carries several dates
        per name and only the last has all its inputs public."""
        path = tmp_path / "panel.parquet"
        pd.DataFrame(
            {
                "date": ["2026-01-31", "2026-07-31", "2026-04-30"],
                "symbol": ["AAA", "AAA", "AAA"],
                "earnings_yield": [0.01, 0.03, 0.02],
            }
        ).to_parquet(path)
        panel = load_panel(path)
        assert len(panel) == 1
        assert panel.iloc[0]["earnings_yield"] == pytest.approx(0.03)

    def test_one_row_per_symbol(self, tmp_path) -> None:
        path = tmp_path / "panel.parquet"
        pd.DataFrame(
            {
                "date": ["2026-01-31", "2026-07-31"] * 2,
                "symbol": ["AAA", "AAA", "BBB", "BBB"],
                "earnings_yield": [0.01, 0.03, 0.05, 0.07],
            }
        ).to_parquet(path)
        panel = load_panel(path)
        assert sorted(panel["symbol"]) == ["AAA", "BBB"]


class TestScanInputs:
    def test_joins_panel_to_price_metrics(self, tmp_path, prices) -> None:
        path = tmp_path / "panel.parquet"
        pd.DataFrame(
            {
                "date": ["2026-07-31", "2026-07-31"],
                "symbol": ["LONG", "SHORT"],
                "earnings_yield": [0.05, 0.06],
            }
        ).to_parquet(path)

        rows, universe = scan_inputs(panel_path=path, prices_dir=prices)
        assert universe == 2, "universe counts names CONSIDERED, not names scored"

        symbols = [symbol for symbol, _ in rows]
        assert symbols == ["LONG"], "SHORT has too little history to price"
        assert "volatility" in rows[0][1]
        assert rows[0][1]["earnings_yield"] == pytest.approx(0.05)

    def test_universe_size_is_reported_for_honest_coverage(
        self, tmp_path, prices
    ) -> None:
        """The digest says '985 of 3618'. If this returned the scored count the
        scan would imply it had searched everything it ranked."""
        path = tmp_path / "panel.parquet"
        pd.DataFrame(
            {
                "date": ["2026-07-31"] * 3,
                "symbol": ["LONG", "SHORT", "NOSUCH"],
                "earnings_yield": [0.05, 0.06, 0.07],
            }
        ).to_parquet(path)
        rows, universe = scan_inputs(panel_path=path, prices_dir=prices)
        assert universe == 3
        assert len(rows) == 1

    def test_limit_bounds_the_work(self, tmp_path, prices) -> None:
        path = tmp_path / "panel.parquet"
        pd.DataFrame(
            {
                "date": ["2026-07-31"] * 2,
                "symbol": ["LONG", "SHORT"],
                "earnings_yield": [0.05, 0.06],
            }
        ).to_parquet(path)
        _, universe = scan_inputs(panel_path=path, prices_dir=prices, limit=1)
        assert universe == 1


class TestBetas:
    """Beta is admitted only where the regression supports it.

    The map shrinks two-thirds toward 1.0, so a name whose regression explains
    nothing comes back near 1.0 looking like an ordinary-risk stock rather than
    like an unknown. Median R-squared across the scanned universe is 0.069 and
    the tenth percentile is 0.004; at those levels the number carries the prior
    and not the data.
    """

    def payload(self) -> dict:
        return {
            "as_of": "2026-08-31",
            "betas": {
                "GOOD": {"beta": 1.62, "r2": 0.31},
                "WEAK": {"beta": 1.01, "r2": 0.004},
                "EDGE": {"beta": 0.80, "r2": MIN_BETA_R2},
                "BROKEN": {"beta": None, "r2": 0.4},
                "NOTADICT": 1.2,
            },
        }

    def write(self, tmp_path, payload) -> str:
        import json

        path = tmp_path / "betas.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)

    def test_keeps_estimates_the_regression_supports(self, tmp_path) -> None:
        betas = load_betas(self.write(tmp_path, self.payload()))
        assert betas["GOOD"] == pytest.approx(1.62)

    def test_drops_a_shrinkage_prior_wearing_a_beta(self, tmp_path) -> None:
        """WEAK's 1.01 is the prior, not a measurement, and 'roughly market
        risk' is a claim rather than an absence."""
        betas = load_betas(self.write(tmp_path, self.payload()))
        assert "WEAK" not in betas

    def test_the_threshold_is_inclusive(self, tmp_path) -> None:
        betas = load_betas(self.write(tmp_path, self.payload()))
        assert "EDGE" in betas

    def test_malformed_entries_are_skipped_not_fatal(self, tmp_path) -> None:
        betas = load_betas(self.write(tmp_path, self.payload()))
        assert "BROKEN" not in betas
        assert "NOTADICT" not in betas

    def test_missing_file_is_empty_not_an_exception(self, tmp_path) -> None:
        assert load_betas(str(tmp_path / "absent.json")) == {}

    def test_corrupt_file_is_empty_not_an_exception(self, tmp_path) -> None:
        path = tmp_path / "betas.json"
        path.write_text("{not json", encoding="utf-8")
        assert load_betas(str(path)) == {}

    def test_absent_beta_is_never_defaulted_to_one(self, tmp_path) -> None:
        """The failure that would make every unknown name look ordinary."""
        betas = load_betas(self.write(tmp_path, self.payload()))
        assert betas.get("NOSUCH") is None


class TestInputFingerprint:
    """The cheap check that lets a scan decline to redo identical work.

    A full scan is 27 seconds, 27 of which is reading 2,263 parquet files. At a
    thirty-minute cadence that is 22 minutes of disk work a day, and across a
    weekend it is 44 minutes re-deriving a ranking that cannot have moved --
    daily bars only advance after a trading close. The fingerprint costs 52ms.
    """

    def snapshot(self, tmp_path, earnings=0.05):
        path = tmp_path / "snap.parquet"
        pd.DataFrame(
            {"date": ["2026-07-31"], "symbol": ["AAA"], "earnings_yield": [earnings]}
        ).to_parquet(path)
        return path

    def test_is_stable_for_unchanged_inputs(self, tmp_path, prices) -> None:
        from jarvis.apex.datafeed import input_fingerprint

        path = self.snapshot(tmp_path)
        first = input_fingerprint(path, benchmark="LONG")
        assert first == input_fingerprint(path, benchmark="LONG")

    def test_moves_when_the_snapshot_changes(self, tmp_path, prices) -> None:
        from jarvis.apex.datafeed import input_fingerprint

        path = self.snapshot(tmp_path)
        before = input_fingerprint(path, benchmark="LONG")
        self.snapshot(tmp_path, earnings=0.09)
        assert input_fingerprint(path, benchmark="LONG") != before

    def test_survives_a_missing_snapshot(self, tmp_path) -> None:
        """A fresh clone has no snapshot. That must be a fingerprint, not a
        crash, or the scan cannot start at all."""
        from jarvis.apex.datafeed import input_fingerprint

        assert input_fingerprint(tmp_path / "absent.parquet")

    def test_survives_a_missing_benchmark(self, tmp_path, prices) -> None:
        from jarvis.apex.datafeed import input_fingerprint

        assert input_fingerprint(self.snapshot(tmp_path), benchmark="NOSUCH")

    def test_is_cheap_enough_to_be_worth_it(self, tmp_path, prices) -> None:
        """The whole point is that the check costs far less than the work it
        avoids. If it ever stops being cheap the short-circuit is pointless."""
        import time

        from jarvis.apex.datafeed import input_fingerprint

        path = self.snapshot(tmp_path)
        started = time.time()
        for _ in range(5):
            input_fingerprint(path, benchmark="LONG")
        assert (time.time() - started) / 5 < 1.0


def test_scan_rejects_stale_and_future_bars_and_mixes_no_vintages(tmp_path, prices, monkeypatch):
    panel = tmp_path / "dated.parquet"
    pd.DataFrame({
        "symbol": ["LONG", "LONG"], "date": ["2024-12-31", "2025-01-31"],
        "earnings_yield": [0.20, np.nan],
    }).to_parquet(panel)

    def scan(day):
        monkeypatch.setattr("jarvis.apex.datafeed.utc_now",
                            lambda: dt.datetime(2025, 2, day, 22, tzinfo=dt.UTC))
        return scan_inputs(panel_path=panel, prices_dir=prices)

    assert scan(2) == ([], 1)
    rows, _ = scan(5)
    assert pd.isna(rows[0][1]["earnings_yield"])
    assert scan(6) == ([], 1)


def test_skip_check_selects_by_score():
    from jarvis.apex.scan import ScanState

    previous = ScanState(as_of="", conviction={"AAA": .1, "ZZZ": .9, "BBB": .8})
    assert previous.top_symbols(2) == ["ZZZ", "BBB"]
