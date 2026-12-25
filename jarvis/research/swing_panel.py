"""The labelled swing panel: features on the left, forward returns on the right.

This is where a feature set becomes research. For every symbol on every date it
pairs the features knowable at that moment with what actually happened over the
next 2, 3, 5, 10, 15 and 20 trading days.

Almost all of the difficulty is in the labels, and specifically in three places
where the obvious implementation is wrong in a way that inflates results.

**The label must describe a trade that could have been made.** A signal computed
from the close of day t cannot be acted on at the close of day t -- by the time
the bar exists the session is over. So entry is the *open* of t+1 and exit is
the open of t+1+h. Labelling close-to-close instead is the single most common
way a cross-sectional study reports an edge it could never have captured: it
hands the strategy the same closing print it used to make the decision.

**A missing forward bar is two completely different things.** If a name stopped
trading in 2021 it delisted, and a strategy holding it took a real loss. If a
name's data simply stops at the end of the dataset, the outcome is unknown. Both
look identical -- a NaN where a future price should be -- and treating them the
same is a choice between two biases. Dropping every incomplete row discards the
delistings and reintroduces survivorship. Applying a recovery assumption to the
right-hand edge invents a catastrophic loss for every name in the final month.
So they are distinguished explicitly by whether the symbol's last bar falls near
the end of the data or well before it.

**Alpha needs an excess label, not just a return.** The objective is net factor
alpha, and a 20-day return of +4% is a different observation depending on
whether the market rose 6% or fell 2%. Excess returns against the benchmark are
produced alongside the raw ones so a model can be asked to predict the part that
is not beta. This is a first cut at the problem, not a substitute for factor
attribution -- market-relative is not factor-neutral, and a strategy that beats
SPY can still be pure exposure to momentum or size.

Delisting recovery matches `backtest.py` at 30% of the last close, so labels and
backtests describe the same world. That number is an assumption, not a
measurement, and is meant to be challenged.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "PanelConfig",
    "attach_excess_returns",
    "build_labels",
    "label_columns",
]


@dataclass(frozen=True)
class PanelConfig:
    """How labels are formed."""

    # The swing horizons the system trades. Several rather than one because the
    # right holding period is an empirical question, and testing them together
    # costs nothing extra at label time while making the multiple-comparisons
    # burden explicit rather than hidden in a series of separate studies.
    horizons: tuple[int, ...] = (2, 3, 5, 10, 15, 20)

    # Fraction of the last close a delisted holding is assumed to realise.
    # Matches backtest.py deliberately: labels and backtests must describe the
    # same world. It is an assumption and is meant to be challenged.
    delisting_recovery: float = 0.30

    # A symbol whose last bar is within this many calendar days of the end of
    # the data has not delisted -- the data simply stops. Its unfinished
    # horizons are unknown, not catastrophic.
    truncation_window_days: int = 10


def label_columns(config: PanelConfig | None = None) -> list[str]:
    cfg = config or PanelConfig()
    cols = ["entry_price"]
    for h in cfg.horizons:
        cols += [f"fwd_ret_{h}d", f"exit_kind_{h}d"]
    return cols


def build_labels(
    frame: pd.DataFrame,
    data_end: dt.date,
    config: PanelConfig | None = None,
    *,
    sessions: list[dt.date] | None = None,
) -> pd.DataFrame:
    """Forward returns for one symbol, aligned to the signal date.

    Row `t` carries the return of a position entered at the open of `t+1` and
    exited at the open of `t+1+h`, so the features on row `t` and the labels on
    row `t` together describe a decision and its consequence.

    `frame` needs `date`, `open` and `adj_close`, consistently adjusted, sorted
    ascending. `data_end` is the last date covered by the dataset as a whole --
    not by this symbol -- and is what separates a delisting from a truncation.

    `exit_kind_{h}d` records how each label was formed: `normal`, `delisted`,
    `unknown`, or `gap`. Nothing downstream should train on a label without
    checking it.

    Shifts are by row, so a row is a session only if the symbol has no hole.
    Pass the exchange calendar as `sessions` and any label whose entry or exit
    crosses a missing session becomes `gap` with no return: without it a
    "20-session" label can span months, and a reused ticker is spliced onto the
    old security (BNKU, 2024-07-24 to 2025-02-20, produced -30% to -59%
    "normal" labels). Panels built before this keyword existed lack the check.
    """
    cfg = config or PanelConfig()
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["date", *label_columns(cfg)])

    data = frame.sort_values("date").reset_index(drop=True)
    opens = data["open"].astype("float64")
    closes = data["adj_close"].astype("float64")

    out = pd.DataFrame({"date": data["date"]})
    # Entry is the next session's open: the signal is formed at the close of t,
    # and the first moment it can be acted on is the open of t+1.
    entry = opens.shift(-1)
    out["entry_price"] = entry.where(entry > 0)

    last_bar = data["date"].iloc[-1]
    delisted = (data_end - last_bar).days > cfg.truncation_window_days
    recovery = float(np.clip(cfg.delisting_recovery, 0.0, 1.0))
    final_value = float(closes.iloc[-1]) * recovery if delisted else np.nan

    n = len(data)
    for horizon in cfg.horizons:
        exit_price = opens.shift(-(1 + horizon))
        exit_price = exit_price.where(exit_price > 0)
        kind = pd.Series("normal", index=data.index, dtype="object")

        # Rows whose exit bar falls past the end of this symbol's history.
        beyond = pd.Series(np.arange(n) + 1 + horizon >= n, index=data.index)
        if delisted:
            # The name stopped trading, so a holder was forced out at whatever
            # the last print was worth. Dropping these rows instead would
            # remove precisely the outcomes a strategy needed to avoid.
            exit_price = exit_price.where(~beyond, final_value)
            kind = kind.where(~beyond, "delisted")
        else:
            # The data merely stops here. The outcome is not bad, it is not yet
            # known, and inventing a 70% loss for every name in the final month
            # would be worse than admitting ignorance.
            exit_price = exit_price.where(~beyond, np.nan)
            kind = kind.where(~beyond, "unknown")

        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"fwd_ret_{horizon}d"] = exit_price / out["entry_price"] - 1.0
        # A row with no entry price has no trade to describe, whatever the exit.
        kind = kind.where(out["entry_price"].notna(), "unknown")
        out[f"fwd_ret_{horizon}d"] = out[f"fwd_ret_{horizon}d"].where(
            out["entry_price"].notna()
        )
        out[f"exit_kind_{horizon}d"] = kind

    if sessions is not None:
        from jarvis.research.bar_integrity import affected_label_rows, session_gaps

        gaps = session_gaps(data["date"].tolist(), sessions)
        if gaps:
            dates = data["date"].tolist()
            for horizon in cfg.horizons:
                bad = out["date"].isin(set(affected_label_rows(dates, gaps, horizon)))
                out.loc[bad, f"fwd_ret_{horizon}d"] = np.nan
                out.loc[bad, f"exit_kind_{horizon}d"] = "gap"

    return out[["date", *label_columns(cfg)]]


def attach_excess_returns(
    panel: pd.DataFrame,
    benchmark: pd.DataFrame,
    config: PanelConfig | None = None,
) -> pd.DataFrame:
    """Add benchmark-relative labels to a panel.

    A +4% 20-day return is a different observation depending on whether the
    market rose 6% or fell 2%, and the objective is alpha rather than return.

    Market-relative is not factor-neutral and must not be mistaken for it. A
    strategy that beats SPY on excess returns can still be pure exposure to
    momentum, size or value -- this project has already watched exactly that
    happen to a size result that survived a base-rate test and then dissolved
    under factor attribution. `jarvis/research/factor_model.py` is what settles
    the question; this only removes the most obvious component.

    `benchmark` is the output of `build_labels` for the benchmark instrument.
    """
    cfg = config or PanelConfig()
    columns = ["date"] + [f"fwd_ret_{h}d" for h in cfg.horizons]
    bench = benchmark[columns].rename(
        columns={f"fwd_ret_{h}d": f"_bench_{h}d" for h in cfg.horizons}
    )
    merged = panel.merge(bench, on="date", how="left")
    for horizon in cfg.horizons:
        merged[f"excess_ret_{horizon}d"] = (
            merged[f"fwd_ret_{horizon}d"] - merged[f"_bench_{horizon}d"]
        )
    return merged.drop(columns=[f"_bench_{h}d" for h in cfg.horizons])
