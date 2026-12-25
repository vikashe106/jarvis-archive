"""Turn a spec's signal into candidate events: (symbol, signal session).

The signal session is the last session whose information the rule may use. For
an event file that is the session on or before the date the event became
public; for a price rule it is the session whose close the feature was computed
from. Entry is always the NEXT session's open, so nothing here may look at a
price later than the signal session -- `tests/unit/test_signal_lab.py` checks
that by recomputing on a truncated panel, the project's standing look-ahead
test.

Every row that falls out on the way is counted by reason. An event that cannot
be priced is evidence about the data, and a study that drops 38% of its events
silently -- which is what the first insider study did -- has not measured what
it says it measured.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from jarvis.research.signal_lab.data import Panel, PanelError, data_path
from jarvis.research.signal_lab.spec import (
    EventFileSignal,
    PriceRuleSignal,
    RowFilter,
)

__all__ = ["Candidates", "event_file_candidates", "price_rule_candidates"]


@dataclass
class Candidates:
    columns: np.ndarray  # panel column per candidate
    signal_idx: np.ndarray  # calendar index of the signal session
    dropped: Counter


def _norm(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip().lower()


def _filter_mask(frame: pd.DataFrame, rule: RowFilter) -> pd.Series:
    if rule.column not in frame:
        raise PanelError(f"event file has no column {rule.column!r}")
    column = frame[rule.column]
    if rule.op in ("in", "not_in"):
        wanted = {_norm(v) for v in rule.value}
        hit = column.map(_norm).isin(wanted)
        return hit if rule.op == "in" else ~hit
    if isinstance(rule.value, str):
        if rule.op not in ("==", "!="):
            raise PanelError(f"op {rule.op!r} on a text value is not defined")
        left = column.map(_norm)
        target = _norm(rule.value)
        return left == target if rule.op == "==" else left != target
    numeric = pd.to_numeric(column, errors="coerce")
    value = float(rule.value)
    compare = {
        "==": numeric == value, "!=": numeric != value, ">=": numeric >= value,
        "<=": numeric <= value, ">": numeric > value, "<": numeric < value,
    }[rule.op]
    return compare.fillna(False).astype(bool)


def _symbol(value: object) -> str:
    text = _norm(value).upper()
    for sep in (".", "/"):
        text = text.replace(sep, "-")
    return text


def read_event_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise PanelError(f"event file {path.name} does not exist")
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise PanelError(f"event file {path.name} must be .parquet or .csv")


def event_file_candidates(signal: EventFileSignal, panel: Panel,
                          data_root: Path) -> Candidates:
    frame = read_event_table(data_path(data_root, signal.path))
    dropped: Counter = Counter()
    for column in (signal.symbol_column, signal.known_date_column,
                   *signal.value_columns, *(c for c in [signal.price_column] if c)):
        if column not in frame:
            raise PanelError(f"event file has no column {column!r}")

    rows = len(frame)
    for rule in signal.row_filters:
        frame = frame[_filter_mask(frame, rule)]
    dropped["row_filters"] += rows - len(frame)

    frame = frame.assign(
        _symbol=frame[signal.symbol_column].map(_symbol),
        _known=pd.to_datetime(frame[signal.known_date_column], errors="coerce"),
    )
    bad = frame["_known"].isna() | (frame["_symbol"] == "")
    dropped["missing_symbol_or_date"] += int(bad.sum())
    frame = frame[~bad]

    if signal.value_columns:
        value = np.ones(len(frame))
        for column in signal.value_columns:
            value = value * pd.to_numeric(frame[column], errors="coerce").to_numpy()
        frame = frame.assign(_value=value)
    else:
        frame = frame.assign(_value=np.nan)
    if signal.price_column:
        frame = frame.assign(
            _price=pd.to_numeric(frame[signal.price_column], errors="coerce")
        )
    else:
        frame = frame.assign(_price=np.nan)

    # One event per symbol per public date: several rows filed together are one
    # piece of news reaching the market once, and their values add.
    grouped = frame.groupby(["_symbol", "_known"], sort=True).agg(
        value=("_value", "sum"), price=("_price", "median"), rows=("_value", "size")
    ).reset_index().rename(columns={"_symbol": "symbol", "_known": "known"})
    if signal.min_event_value is not None:
        small = grouped["value"] < signal.min_event_value
        dropped["below_min_event_value"] += int(small.sum())
        grouped = grouped[~small]

    lookup = panel.column
    columns: list[int] = []
    signal_idx: list[int] = []
    for row in grouped.itertuples(index=False):
        j = lookup.get(row.symbol)
        if j is None:
            dropped["symbol_not_in_universe"] += 1
            continue
        s = panel.index_on_or_before(pd.Timestamp(row.known))
        if s < 0:
            dropped["before_panel_start"] += 1
            continue
        if signal.price_column is not None:
            # A reused ticker priced as the wrong company is worse than an event
            # left out: compare the event's own price with the raw tape.
            window = panel.raw_close[max(0, s - 10): s + 1, j]
            window = window[np.isfinite(window)]
            if window.size == 0 or not np.isfinite(row.price) or row.price <= 0:
                dropped["unpriced_at_signal"] += 1
                continue
            deviation = abs(row.price / window[-1] - 1.0)
            if deviation > float(signal.max_price_deviation or 0):
                dropped["price_mismatch_wrong_listing"] += 1
                continue
        columns.append(j)
        signal_idx.append(s)
    return Candidates(np.asarray(columns, dtype=int),
                      np.asarray(signal_idx, dtype=int), dropped)


def price_feature(signal: PriceRuleSignal, panel: Panel) -> np.ndarray:
    """T x N feature values, each using only data up to and including that row."""
    closes = pd.DataFrame(panel.adj_close)
    lookback = signal.lookback
    if signal.feature == "return":
        values = closes / closes.shift(lookback) - 1.0
    elif signal.feature == "distance_from_sma":
        values = closes / closes.rolling(lookback, min_periods=lookback).mean() - 1.0
    else:
        # Dollar volume rather than share volume: share counts jump at every
        # split, and dollar volume does not, so the ratio needs no adjustment.
        dollar = pd.DataFrame(panel.raw_close * panel.raw_volume)
        prior = dollar.shift(1).rolling(
            lookback, min_periods=max(2, int(0.8 * lookback))
        ).median()
        values = dollar / prior
    return values.to_numpy()


def price_rule_candidates(signal: PriceRuleSignal, panel: Panel) -> Candidates:
    values = price_feature(signal, panel)
    with np.errstate(invalid="ignore"):
        hit = {
            ">=": values >= signal.threshold, "<=": values <= signal.threshold,
            ">": values > signal.threshold, "<": values < signal.threshold,
        }[signal.op]
    hit &= np.isfinite(values)
    rows, cols = np.nonzero(hit)
    order = np.lexsort((cols, rows))
    return Candidates(cols[order].astype(int), rows[order].astype(int), Counter())
