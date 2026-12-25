"""Labels for the swing panel.

Three failure modes are worth more than all the arithmetic here: a label that
peeks at the close it was computed from, a delisting silently dropped, and a
truncated right-hand edge treated as a catastrophic loss. Each has its own
section.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jarvis.research.swing_panel import (
    PanelConfig,
    attach_excess_returns,
    build_labels,
    label_columns,
)

DATA_END = dt.date(2024, 12, 31)


def bars(n: int = 60, start: float = 100.0, step: float = 1.0,
         end: dt.date = DATA_END) -> pd.DataFrame:
    """Bars whose open on day i is a known, checkable number."""
    dates = [end - dt.timedelta(days=n - 1 - i) for i in range(n)]
    opens = np.array([start + step * i for i in range(n)])
    return pd.DataFrame(
        {
            "date": dates,
            "open": opens,
            "high": opens * 1.01,
            "low": opens * 0.99,
            "close": opens,
            "adj_close": opens,
            "volume": np.full(n, 1_000_000.0),
        }
    )


# -- the label must describe a trade that could have been made --------------


def test_entry_is_the_next_open_not_the_signal_close() -> None:
    """A signal computed from the close of day t cannot be acted on at that
    close -- the session is over by the time the bar exists."""
    frame = bars(30)
    labels = build_labels(frame, DATA_END)
    assert labels["entry_price"].iloc[5] == pytest.approx(frame["open"].iloc[6])


def test_the_return_runs_from_next_open_to_the_open_h_days_later() -> None:
    frame = bars(30)
    labels = build_labels(frame, DATA_END)
    entry = frame["open"].iloc[6]
    exit_price = frame["open"].iloc[11]  # 5 sessions after entry
    assert labels["fwd_ret_5d"].iloc[5] == pytest.approx(exit_price / entry - 1.0)


def test_the_label_never_uses_the_signal_days_own_close() -> None:
    """Changing the close of the signal day must not move its own label. If it
    does, the study is being handed the print it made the decision from."""
    frame = bars(30)
    baseline = build_labels(frame, DATA_END)["fwd_ret_5d"].iloc[5]

    tampered = frame.copy()
    tampered.loc[5, "close"] = 10_000.0
    tampered.loc[5, "adj_close"] = 10_000.0
    assert build_labels(tampered, DATA_END)["fwd_ret_5d"].iloc[5] == pytest.approx(
        baseline
    )


def test_a_label_does_not_depend_on_bars_beyond_its_own_horizon() -> None:
    frame = bars(40)
    baseline = build_labels(frame, DATA_END)["fwd_ret_5d"].iloc[5]
    tampered = frame.copy()
    tampered.loc[20:, "open"] *= 3.0
    assert build_labels(tampered, DATA_END)["fwd_ret_5d"].iloc[5] == pytest.approx(
        baseline
    )


# -- delisting versus truncation --------------------------------------------


def test_a_delisted_name_gets_a_loss_rather_than_being_dropped() -> None:
    """Dropping incomplete rows removes precisely the outcomes a strategy
    needed to avoid, which is survivorship bias reintroduced at label time."""
    frame = bars(30, end=dt.date(2023, 6, 1))  # stops well before the data end
    labels = build_labels(frame, DATA_END)

    # The final row is excluded: it has no next open, so there is no trade to
    # label whatever happened afterwards.
    tail = labels["fwd_ret_5d"].iloc[-6:-1]
    assert tail.notna().all()
    assert (tail < 0).all()
    assert (labels["exit_kind_5d"].iloc[-6:-1] == "delisted").all()


def test_the_delisting_price_is_the_configured_recovery() -> None:
    frame = bars(30, end=dt.date(2023, 6, 1))
    labels = build_labels(frame, DATA_END)
    entry = frame["open"].iloc[-1]  # last row's entry is unavailable; use -2
    row = -2
    entry = labels["entry_price"].iloc[row]
    expected = frame["adj_close"].iloc[-1] * 0.30 / entry - 1.0
    assert labels["fwd_ret_5d"].iloc[row] == pytest.approx(expected)


def test_the_end_of_the_data_is_unknown_not_a_catastrophe() -> None:
    """Applying a recovery assumption to the right-hand edge would invent a
    70% loss for every name in the final month."""
    frame = bars(30, end=DATA_END)  # still trading at the data end
    labels = build_labels(frame, DATA_END)

    assert labels["fwd_ret_5d"].iloc[-6:].isna().all()
    assert (labels["exit_kind_5d"].iloc[-6:] == "unknown").all()


def test_the_two_cases_are_distinguished_only_by_the_data_end() -> None:
    """Same bars, different dataset context, opposite correct answers."""
    frame = bars(30, end=dt.date(2023, 6, 1))
    delisted = build_labels(frame, DATA_END)
    still_live = build_labels(frame, dt.date(2023, 6, 3))

    assert delisted["exit_kind_5d"].iloc[-2] == "delisted"
    assert still_live["exit_kind_5d"].iloc[-2] == "unknown"


def test_exit_kind_is_recorded_for_every_horizon() -> None:
    labels = build_labels(bars(60), DATA_END)
    for horizon in PanelConfig().horizons:
        assert f"exit_kind_{horizon}d" in labels.columns
        assert set(labels[f"exit_kind_{horizon}d"]) <= {
            "normal",
            "delisted",
            "unknown",
        }


def test_normal_rows_are_labelled_normal() -> None:
    labels = build_labels(bars(60), DATA_END)
    assert (labels["exit_kind_5d"].iloc[:40] == "normal").all()


# -- degenerate inputs -------------------------------------------------------


def test_an_empty_frame_returns_the_column_set() -> None:
    empty = build_labels(pd.DataFrame(), DATA_END)
    assert list(empty.columns) == ["date", *label_columns()]
    assert empty.empty


def test_a_history_shorter_than_the_horizon_yields_no_usable_labels() -> None:
    labels = build_labels(bars(3, end=DATA_END), DATA_END)
    assert labels["fwd_ret_20d"].isna().all()


def test_a_zero_open_does_not_produce_an_infinite_return() -> None:
    frame = bars(30)
    frame.loc[6, "open"] = 0.0
    labels = build_labels(frame, DATA_END)
    assert np.isnan(labels["entry_price"].iloc[5])
    assert np.isnan(labels["fwd_ret_5d"].iloc[5])
    assert not np.isinf(labels["fwd_ret_5d"].dropna()).any()


def test_the_last_row_has_no_entry_and_no_label() -> None:
    labels = build_labels(bars(30), DATA_END)
    assert np.isnan(labels["entry_price"].iloc[-1])
    assert labels["exit_kind_5d"].iloc[-1] == "unknown"


# -- excess returns ----------------------------------------------------------


def test_excess_return_subtracts_the_benchmark_over_the_same_window() -> None:
    """A +4% 20-day return is a different observation depending on whether the
    market rose 6% or fell 2%."""
    symbol = build_labels(bars(40, start=100.0, step=2.0), DATA_END)
    benchmark = build_labels(bars(40, start=100.0, step=1.0), DATA_END)
    merged = attach_excess_returns(symbol, benchmark)

    row = 10
    expected = symbol["fwd_ret_5d"].iloc[row] - benchmark["fwd_ret_5d"].iloc[row]
    assert merged["excess_ret_5d"].iloc[row] == pytest.approx(expected)
    assert merged["excess_ret_5d"].iloc[row] > 0


def test_excess_returns_exist_for_every_horizon() -> None:
    frame = build_labels(bars(60), DATA_END)
    merged = attach_excess_returns(frame, frame)
    for horizon in PanelConfig().horizons:
        assert f"excess_ret_{horizon}d" in merged.columns
    # A series against itself has no excess by construction.
    assert merged["excess_ret_5d"].dropna().abs().max() == pytest.approx(0.0)


def test_a_missing_benchmark_date_yields_nan_not_a_silent_zero() -> None:
    """A zero excess reads as 'matched the market exactly', which is a claim."""
    symbol = build_labels(bars(40), DATA_END)
    benchmark = build_labels(bars(40), DATA_END).iloc[:20]
    merged = attach_excess_returns(symbol, benchmark)
    assert merged["excess_ret_5d"].iloc[30:].isna().all()


# -- config ------------------------------------------------------------------


def test_custom_horizons_are_respected() -> None:
    cfg = PanelConfig(horizons=(1, 7))
    labels = build_labels(bars(40), DATA_END, cfg)
    assert list(labels.columns) == ["date", *label_columns(cfg)]
    assert "fwd_ret_20d" not in labels.columns


def test_the_recovery_assumption_matches_the_backtester() -> None:
    """Labels and backtests must describe the same world, or a model is trained
    against outcomes the simulator would never produce."""
    from jarvis.research.backtest import BacktestConfig

    backtest = BacktestConfig(start=dt.date(2024, 1, 1), end=dt.date(2024, 12, 31))
    assert PanelConfig().delisting_recovery == backtest.delisting_recovery
