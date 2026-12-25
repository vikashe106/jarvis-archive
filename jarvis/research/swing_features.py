"""Swing features: the moving-average family, normalised so names compare.

The feature set a 2-to-20-day system actually needs is small and mostly about
where price sits relative to its own recent history, how firmly it has sat
there, and how fast that reference is moving. This computes that family --
20/50/100/150/200/300-day averages with distance, slope, persistence and
stacking -- plus the volatility and volume context needed to read them.

Four decisions here are load-bearing.

**Distances are measured in ATR, not in percent.** "3% above the 50-day" means
something entirely different for a utility and for a biotech. Dividing by the
average true range puts every name on the same scale, which is the only way a
cross-sectional ranking over a thousand names is comparing like with like. A
percent distance ranking would simply rediscover which names are volatile.

**Every normalisation is trailing.** ATR, volatility and the volume baseline all
look strictly backwards. A z-score computed against the full sample -- including
the future -- is the classic silent leak: it produces beautiful backtests
because the model is told, at every point, how the rest of the period turned
out.

**The incremental path must equal the batch path exactly.** The scheduler
recomputes features every 15 minutes and a 300-day average recomputed from
scratch each time is wasted work; but an incremental implementation that drifts
from the batch one is worse than the waste, because research would then be run
on different numbers than live. `RollingFeatures` maintains running sums and
Wilder's recursion in O(1) per bar, and a test asserts it reproduces
`compute_features` to floating-point tolerance over a long series.

**Insufficient history is NaN, never zero.** A zero distance-to-200-day reads as
"exactly at the average", which is a strong and specific signal. Silently
emitting it for a name with 40 bars would put every recent IPO at the centre of
the distribution.

Input must carry consistently adjusted OHLC -- `BarRepository.read(...,
adjust_ohlc=True)`. Mixing a raw open with an adjusted close turns every split
into a fictitious multi-hundred-percent move, a bug this project has shipped
twice.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "FeatureConfig",
    "RollingFeatures",
    "compute_features",
    "feature_columns",
]


@dataclass(frozen=True)
class FeatureConfig:
    """Windows for the feature family.

    The moving-average set spans one month to roughly fifteen, which brackets
    the 2-20 day horizon on both sides: the fast averages describe the setup and
    the slow ones describe the context it sits in.
    """

    ma_windows: tuple[int, ...] = (20, 50, 100, 150, 200, 300)
    atr_window: int = 14
    slope_window: int = 20
    persistence_window: int = 20
    return_windows: tuple[int, ...] = (1, 5, 10, 20, 60)
    vol_windows: tuple[int, ...] = (20, 60)
    volume_baseline: int = 63

    # The stack order that defines an established uptrend. Checked pairwise, so
    # a name qualifies only if every faster average is above every slower one.
    stack_windows: tuple[int, ...] = (20, 50, 100, 200)

    @property
    def warmup(self) -> int:
        """Bars needed before every feature is defined.

        The slowest average plus its slope lookback: a 300-day mean exists at
        bar 300, but its 20-day slope needs another 20 bars behind it.
        """
        return max(self.ma_windows) + self.slope_window


def feature_columns(config: FeatureConfig | None = None) -> list[str]:
    """Every column `compute_features` produces, in order."""
    cfg = config or FeatureConfig()
    cols = ["close", "atr", "atr_pct"]
    for w in cfg.ma_windows:
        cols += [f"ma_{w}", f"dist_ma_{w}_atr", f"slope_ma_{w}", f"above_ma_{w}_frac"]
    cols += [f"ret_{w}d" for w in cfg.return_windows]
    cols += [f"vol_{w}d" for w in cfg.vol_windows]
    cols += ["ma_stack", "dollar_volume", "volume_ratio"]
    return cols


def _wilder_atr(frame: pd.DataFrame, window: int) -> pd.Series:
    """Average true range, Wilder's smoothing.

    True range uses the previous close, so it captures the overnight gap. For a
    swing system that matters more than it does intraday: stops are
    regular-hours only at this broker, so the gap is the part of the risk that
    cannot be managed and must instead be sized for.
    """
    high = frame["high"].astype("float64")
    low = frame["low"].astype("float64")
    close = frame["adj_close"].astype("float64")
    prev = close.shift(1)

    true_range = pd.concat(
        [high - low, (high - prev).abs(), (low - prev).abs()], axis=1
    ).max(axis=1)

    # Wilder's smoothing is an EMA with alpha = 1/n, but the seed matters and is
    # easy to get wrong. Wilder seeds on the simple mean of the first n true
    # ranges; `ewm(adjust=False)` alone seeds on the *first* value, which is a
    # common shortcut that converges to the same series and disagrees for
    # hundreds of bars before it does. Seeding explicitly is what lets the
    # incremental and batch paths match exactly rather than approximately --
    # they differed at 225 of 600 bars before this was pinned down.
    if len(true_range) < window:
        return pd.Series(np.nan, index=true_range.index, dtype="float64")

    seeded = true_range.astype("float64").copy()
    seeded.iloc[: window - 1] = np.nan
    seeded.iloc[window - 1] = true_range.iloc[:window].mean()
    return seeded.ewm(alpha=1.0 / window, adjust=False, ignore_na=True).mean()


def compute_features(
    frame: pd.DataFrame, config: FeatureConfig | None = None
) -> pd.DataFrame:
    """Compute the swing feature family for one symbol's bar history.

    `frame` needs `date`, `high`, `low`, `close`, `adj_close`, `volume`, sorted
    ascending, with OHLC adjusted consistently. Returns one row per input bar;
    rows before a feature's warm-up carry NaN for it.
    """
    cfg = config or FeatureConfig()
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["date", *feature_columns(cfg)])

    data = frame.sort_values("date").reset_index(drop=True)
    close = data["adj_close"].astype("float64")
    out = pd.DataFrame({"date": data["date"], "close": close})

    atr = _wilder_atr(data, cfg.atr_window)
    out["atr"] = atr
    # A zero ATR means a genuinely unmoving price; dividing by it would produce
    # an infinite distance rather than an undefined one.
    safe_atr = atr.where(atr > 0)
    out["atr_pct"] = safe_atr / close

    for window in cfg.ma_windows:
        ma = close.rolling(window, min_periods=window).mean()
        out[f"ma_{window}"] = ma
        out[f"dist_ma_{window}_atr"] = (close - ma) / safe_atr

        prior = ma.shift(cfg.slope_window)
        # Slope per day, in units of the average itself, so it is comparable
        # across price levels without being comparable only across volatility.
        out[f"slope_ma_{window}"] = (ma - prior) / prior.where(prior > 0) / cfg.slope_window

        above = (close > ma).astype("float64").where(ma.notna())
        out[f"above_ma_{window}_frac"] = above.rolling(
            cfg.persistence_window, min_periods=cfg.persistence_window
        ).mean()

    for window in cfg.return_windows:
        prior = close.shift(window)
        out[f"ret_{window}d"] = close / prior.where(prior > 0) - 1.0

    daily = close.pct_change()
    for window in cfg.vol_windows:
        out[f"vol_{window}d"] = daily.rolling(window, min_periods=window).std()

    stack = pd.Series(True, index=out.index)
    defined = pd.Series(True, index=out.index)
    for fast, slow in zip(cfg.stack_windows, cfg.stack_windows[1:], strict=False):
        fast_ma, slow_ma = out[f"ma_{fast}"], out[f"ma_{slow}"]
        stack &= fast_ma > slow_ma
        defined &= fast_ma.notna() & slow_ma.notna()
    out["ma_stack"] = stack.astype("float64").where(defined)

    dollar_volume = data["close"].astype("float64") * data["volume"].astype("float64")
    out["dollar_volume"] = dollar_volume
    baseline = dollar_volume.rolling(
        cfg.volume_baseline, min_periods=cfg.volume_baseline
    ).median()
    out["volume_ratio"] = dollar_volume / baseline.where(baseline > 0)

    return out[["date", *feature_columns(cfg)]]


@dataclass
class RollingFeatures:
    """Incremental feature state: O(1) per bar instead of O(longest window).

    Exists because the scheduler recomputes features every 15 minutes across a
    universe of a thousand names. Recomputing a 300-day mean from scratch each
    time is roughly 300,000 additions per pass that a running sum does in a
    thousand.

    The correctness requirement is stricter than the performance one: this must
    agree with `compute_features` exactly, or research and live trading run on
    different numbers while appearing to run on the same features. The test that
    matters is the equivalence test, not any test of this class alone.
    """

    config: FeatureConfig = field(default_factory=FeatureConfig)

    def __post_init__(self) -> None:
        cfg = self.config
        longest = max(
            max(cfg.ma_windows) + cfg.slope_window,
            cfg.volume_baseline,
            max(cfg.return_windows) + 1,
            max(cfg.vol_windows) + 1,
        )
        self._closes: deque[float] = deque(maxlen=longest + 1)
        self._dollar_volumes: deque[float] = deque(maxlen=cfg.volume_baseline)
        self._sums: dict[int, float] = dict.fromkeys(cfg.ma_windows, 0.0)
        self._ma_history: dict[int, deque[float]] = {
            w: deque(maxlen=cfg.slope_window + 1) for w in cfg.ma_windows
        }
        self._above: dict[int, deque[float]] = {
            w: deque(maxlen=cfg.persistence_window) for w in cfg.ma_windows
        }
        self._atr: float | None = None
        self._true_ranges: list[float] = []
        self._prev_close: float | None = None
        self.bars: int = 0

    def update(
        self, high: float, low: float, close: float, adj_close: float, volume: float
    ) -> dict[str, float]:
        """Fold in one bar and return the current feature row.

        Values not yet defined come back as NaN rather than zero. A zero
        distance-to-200-day reads as "exactly at the average", which is a
        specific and strong signal; emitting it during warm-up would place every
        new listing at the centre of the cross-section.
        """
        cfg = self.config
        nan = float("nan")

        prev = self._prev_close
        true_range = (
            high - low
            if prev is None
            else max(high - low, abs(high - prev), abs(low - prev))
        )
        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) >= cfg.atr_window:
                self._atr = sum(self._true_ranges) / cfg.atr_window
        else:
            self._atr += (true_range - self._atr) / cfg.atr_window
        self._prev_close = adj_close

        self._closes.append(adj_close)
        self._dollar_volumes.append(close * volume)
        self.bars += 1

        row: dict[str, float] = {"close": adj_close}
        atr = self._atr
        safe_atr = atr if atr is not None and atr > 0 else None
        row["atr"] = atr if atr is not None else nan
        row["atr_pct"] = safe_atr / adj_close if safe_atr else nan

        closes = list(self._closes)
        for window in cfg.ma_windows:
            self._sums[window] += adj_close
            if len(closes) > window:
                self._sums[window] -= closes[-(window + 1)]

            ready = self.bars >= window
            ma = self._sums[window] / window if ready else nan
            row[f"ma_{window}"] = ma
            row[f"dist_ma_{window}_atr"] = (
                (adj_close - ma) / safe_atr if ready and safe_atr else nan
            )

            history = self._ma_history[window]
            if ready:
                history.append(ma)
                self._above[window].append(1.0 if adj_close > ma else 0.0)

            slope = nan
            if len(history) == history.maxlen:
                prior_ma = history[0]
                if prior_ma > 0:
                    slope = (ma - prior_ma) / prior_ma / cfg.slope_window
            row[f"slope_ma_{window}"] = slope

            above = self._above[window]
            row[f"above_ma_{window}_frac"] = (
                sum(above) / len(above) if len(above) == above.maxlen else nan
            )

        for window in cfg.return_windows:
            prior_close = (
                closes[-(window + 1)] if len(closes) > window else None
            )
            row[f"ret_{window}d"] = (
                adj_close / prior_close - 1.0
                if prior_close is not None and prior_close > 0
                else nan
            )

        for window in cfg.vol_windows:
            if len(closes) > window:
                recent = np.asarray(closes[-(window + 1) :], dtype="float64")
                returns = recent[1:] / recent[:-1] - 1.0
                row[f"vol_{window}d"] = float(np.std(returns, ddof=1))
            else:
                row[f"vol_{window}d"] = nan

        stack, defined = True, True
        for fast, slow in zip(cfg.stack_windows, cfg.stack_windows[1:], strict=False):
            if self.bars < max(fast, slow):
                defined = False
                break
            stack &= row[f"ma_{fast}"] > row[f"ma_{slow}"]
        row["ma_stack"] = float(stack) if defined else nan

        dollar_volume = close * volume
        row["dollar_volume"] = dollar_volume
        volumes = self._dollar_volumes
        if len(volumes) == volumes.maxlen:
            baseline = float(np.median(np.asarray(volumes, dtype="float64")))
            row["volume_ratio"] = dollar_volume / baseline if baseline > 0 else nan
        else:
            row["volume_ratio"] = nan

        return row
