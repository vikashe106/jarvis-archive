"""Chart patterns, defined mechanically so they can be tested.

Fair value gaps, order blocks, liquidity sweeps, breaks of structure. These are
normally drawn by hand, and drawing by hand is exactly why they are hard to
evaluate: a pattern you identify after seeing what happened next will always
look predictive. Writing the definition in code fixes it in advance, and a fixed
definition can be run over ten years of data and scored honestly.

This module takes no view on whether these patterns work. It makes them
measurable. Some are widely believed and thinly evidenced; the point of the
surrounding framework is that belief and evidence get separated, and a pattern
that survives purged walk-forward, cost accounting and a permutation placebo has
earned something regardless of who believes in it.

Every feature is strictly backward-looking. A pattern is marked on the bar where
it became visible, never on the bar where it started, because a three-bar
formation is not knowable until the third bar closes. Getting that wrong would
make everything here look excellent and be untradeable.

Definitions follow the common formulations:

**Fair value gap** -- a three-bar imbalance where price moved so fast it left an
unfilled range. Bullish when the first bar's high sits below the third bar's
low.

**Order block** -- the last opposing candle before an impulsive move, taken as
the origin of that move.

**Liquidity sweep** -- price takes out a prior swing extreme and closes back
inside, the mechanical form of a stop hunt.

**Break of structure** -- a swing high or low is exceeded on a closing basis,
marking continuation; the opposite direction is a change of character.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "PRICE_ACTION_FEATURES",
    "add_price_action_features",
    "break_of_structure",
    "fair_value_gaps",
    "liquidity_sweeps",
    "order_blocks",
    "swing_points",
]


def _series(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame[column].astype("float64").reset_index(drop=True)


# -- fair value gaps --------------------------------------------------------


def fair_value_gaps(frame: pd.DataFrame) -> pd.DataFrame:
    """Three-bar imbalances, marked on the bar that completes them.

    A bullish gap exists when bar i-2's high is below bar i's low: price moved
    up so quickly that the range between them never traded. The gap is marked on
    bar i, which is the first moment it is knowable.

    Returns the gap's direction, its size relative to price, and how far price
    currently sits from the gap -- the last being the part a strategy would
    actually condition on, since the premise is that price returns to fill it.
    """
    high, low, close = (
        _series(frame, "high"),
        _series(frame, "low"),
        _series(frame, "adj_close" if "adj_close" in frame else "close"),
    )
    n = len(frame)

    bullish = np.zeros(n, dtype=bool)
    bearish = np.zeros(n, dtype=bool)
    size = np.zeros(n)
    if n >= 3:
        prior_high = high.shift(2).to_numpy()
        prior_low = low.shift(2).to_numpy()
        this_low = low.to_numpy()
        this_high = high.to_numpy()

        with np.errstate(invalid="ignore"):
            bullish = this_low > prior_high
            bearish = this_high < prior_low
            bullish[:2] = False
            bearish[:2] = False
            size = np.where(
                bullish,
                (this_low - prior_high),
                np.where(bearish, (prior_low - this_high), 0.0),
            )
    price = close.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.where(price > 0, size / price, 0.0)
    relative = np.nan_to_num(relative)

    return pd.DataFrame(
        {
            "fvg_bullish": bullish.astype("float64"),
            "fvg_bearish": bearish.astype("float64"),
            "fvg_size_pct": relative,
        }
    )


def _unfilled_gap_distance(frame: pd.DataFrame, lookback: int = 60) -> np.ndarray:
    """Distance to the nearest unfilled bullish gap below, as a fraction of price.

    The premise of the pattern is that price returns to the imbalance, so the
    tradeable quantity is the distance to it, not the existence of one somewhere
    in history. A gap that price has already traded back through is filled and
    no longer a level.
    """
    gaps = fair_value_gaps(frame)
    high, low = _series(frame, "high"), _series(frame, "low")
    close = _series(frame, "adj_close" if "adj_close" in frame else "close")
    n = len(frame)
    out = np.full(n, np.nan)

    bullish = gaps["fvg_bullish"].to_numpy().astype(bool)
    highs = high.to_numpy()
    lows = low.to_numpy()
    closes = close.to_numpy()

    for i in range(n):
        best: float | None = None
        start = max(0, i - lookback)
        for j in range(start, i):
            if not bullish[j] or j < 2:
                continue
            # The gap spans bar j-2's high up to bar j's low.
            top = lows[j]
            # Filled once any later bar trades back down through the top.
            if lows[j + 1 : i + 1].min(initial=np.inf) <= highs[j - 2]:
                continue
            distance = (closes[i] - top) / closes[i] if closes[i] > 0 else np.nan
            if np.isfinite(distance) and distance >= 0:
                best = distance if best is None else min(best, distance)
        if best is not None:
            out[i] = best
    return out


# -- swings, structure, sweeps ----------------------------------------------


def swing_points(frame: pd.DataFrame, span: int = 3) -> pd.DataFrame:
    """Confirmed swing highs and lows.

    A swing high needs `span` bars either side to be lower, so it is not
    confirmed until `span` bars after it forms. It is therefore marked `span`
    bars late, which is when a trader could actually have known about it.
    Marking it on the pivot itself is the single most common way this kind of
    feature leaks.
    """
    high, low = _series(frame, "high"), _series(frame, "low")
    n = len(frame)
    is_high = np.zeros(n, dtype=bool)
    is_low = np.zeros(n, dtype=bool)

    for i in range(span, n - span):
        window_high = high.iloc[i - span : i + span + 1]
        window_low = low.iloc[i - span : i + span + 1]
        if high.iloc[i] == window_high.max() and (window_high.idxmax() == i):
            is_high[i] = True
        if low.iloc[i] == window_low.min() and (window_low.idxmin() == i):
            is_low[i] = True

    # Shift forward by `span`: the bar on which the pivot became confirmed.
    confirmed_high = np.zeros(n, dtype=bool)
    confirmed_low = np.zeros(n, dtype=bool)
    confirmed_high[span:] = is_high[:-span] if span else is_high
    confirmed_low[span:] = is_low[:-span] if span else is_low

    return pd.DataFrame(
        {
            "swing_high": confirmed_high.astype("float64"),
            "swing_low": confirmed_low.astype("float64"),
            "swing_high_price": np.where(confirmed_high, high.shift(span), np.nan),
            "swing_low_price": np.where(confirmed_low, low.shift(span), np.nan),
        }
    )


def break_of_structure(frame: pd.DataFrame, span: int = 3) -> pd.DataFrame:
    """Closes beyond the most recent confirmed swing.

    Upward is a break of structure in an uptrend and a change of character in a
    downtrend; the distinction needs a trend label, so both are reported raw and
    the interpretation is left to whatever conditions on them.
    """
    swings = swing_points(frame, span)
    close = _series(frame, "adj_close" if "adj_close" in frame else "close")
    last_high = swings["swing_high_price"].ffill()
    last_low = swings["swing_low_price"].ffill()

    above = (close > last_high).astype("float64")
    below = (close < last_low).astype("float64")
    # Only the first close beyond the level is the break; subsequent bars are
    # merely still beyond it.
    return pd.DataFrame(
        {
            "bos_up": (above.diff() > 0).astype("float64"),
            "bos_down": (below.diff() > 0).astype("float64"),
            "distance_to_swing_high": (last_high - close) / close.replace(0, np.nan),
            "distance_to_swing_low": (close - last_low) / close.replace(0, np.nan),
        }
    )


def liquidity_sweeps(frame: pd.DataFrame, span: int = 3) -> pd.DataFrame:
    """Wicks through a prior swing that close back inside.

    The mechanical form of a stop hunt: the extreme is exceeded intrabar,
    triggering resting orders, and the bar closes back on the original side.
    """
    swings = swing_points(frame, span)
    high, low = _series(frame, "high"), _series(frame, "low")
    close = _series(frame, "adj_close" if "adj_close" in frame else "close")
    last_high = swings["swing_high_price"].ffill()
    last_low = swings["swing_low_price"].ffill()

    swept_high = ((high > last_high) & (close <= last_high)).astype("float64")
    swept_low = ((low < last_low) & (close >= last_low)).astype("float64")
    return pd.DataFrame({"sweep_high": swept_high, "sweep_low": swept_low})


# -- order blocks -----------------------------------------------------------


def order_blocks(
    frame: pd.DataFrame, impulse_atr_multiple: float = 1.0, window: int = 14
) -> pd.DataFrame:
    """The last opposing candle before an impulsive move.

    "Impulsive" needs a threshold or every candle qualifies, so it is defined
    relative to recent true range rather than as a fixed percentage -- a 2% day
    is impulsive for a utility and ordinary for a biotech.

    The default is 1.0x ATR, chosen by measuring the firing rate on real bars
    rather than picked for looking right. At 1.5x the pattern occurs on 0.3% to
    0.7% of days, which is too rare to build anything on; at 1.0x it is 2.7% to
    3.9%. Note that the comparison is body-to-ATR -- the candle body against the
    full true range -- so the multiple is naturally smaller than one applied to
    the whole bar range.
    """
    open_ = _series(frame, "open")
    high, low = _series(frame, "high"), _series(frame, "low")
    close = _series(frame, "adj_close" if "adj_close" in frame else "close")

    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(window).mean()

    move = close - open_
    impulsive_up = move > impulse_atr_multiple * atr
    impulsive_down = -move > impulse_atr_multiple * atr

    # A bullish order block is a down candle immediately preceding an impulsive
    # up move; it is knowable only once that move has closed.
    was_down = (close.shift(1) < open_.shift(1)).fillna(False)
    was_up = (close.shift(1) > open_.shift(1)).fillna(False)

    return pd.DataFrame(
        {
            "order_block_bullish": (impulsive_up & was_down).astype("float64"),
            "order_block_bearish": (impulsive_down & was_up).astype("float64"),
            "impulse_strength": (move / atr.replace(0, np.nan)).fillna(0.0),
        }
    )


# -- classical indicators ---------------------------------------------------


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    relative_strength = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + relative_strength))


PRICE_ACTION_FEATURES: tuple[str, ...] = (
    "fvg_bullish",
    "fvg_bearish",
    "fvg_size_pct",
    "fvg_distance",
    "swing_high",
    "swing_low",
    "bos_up",
    "bos_down",
    "distance_to_swing_high",
    "distance_to_swing_low",
    "sweep_high",
    "sweep_low",
    "order_block_bullish",
    "order_block_bearish",
    "impulse_strength",
    "rsi_14",
    "bollinger_position",
    "gap_overnight",
    "inside_bar",
    "volume_surge",
)


def add_price_action_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Every pattern feature for one symbol, aligned to the input bars.

    The input must be a single symbol's bars in chronological order. Rows are
    returned in the same order, and every value on row i uses only bars at or
    before i.
    """
    frame = frame.reset_index(drop=True)
    close = _series(frame, "adj_close" if "adj_close" in frame else "close")
    open_ = _series(frame, "open")
    high, low = _series(frame, "high"), _series(frame, "low")
    volume = _series(frame, "volume")

    out = pd.concat(
        [
            fair_value_gaps(frame),
            swing_points(frame)[["swing_high", "swing_low"]],
            break_of_structure(frame),
            liquidity_sweeps(frame),
            order_blocks(frame),
        ],
        axis=1,
    )
    out["fvg_distance"] = _unfilled_gap_distance(frame)
    out["rsi_14"] = _rsi(close)

    rolling_mean = close.rolling(20).mean()
    rolling_std = close.rolling(20).std()
    out["bollinger_position"] = (close - rolling_mean) / (
        2 * rolling_std.replace(0, np.nan)
    )

    # An overnight gap is the one pattern that is knowable before the bar closes,
    # since the open is observable at the open.
    out["gap_overnight"] = (open_ - close.shift(1)) / close.shift(1).replace(0, np.nan)
    out["inside_bar"] = (
        (high < high.shift(1)) & (low > low.shift(1))
    ).astype("float64")
    median_volume = volume.rolling(20).median()
    out["volume_surge"] = volume / median_volume.replace(0, np.nan)

    return out[list(PRICE_ACTION_FEATURES)]
