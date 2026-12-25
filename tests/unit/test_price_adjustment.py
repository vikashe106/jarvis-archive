"""Bar storage and price adjustment.

The adjustment tests exist because this project has shipped the same bug twice:
adjusting the close but not the open, then using both in one calculation. Across
a 10-for-1 split that reads as a 900% single-day gain, which looks like a few
enormous winners rather than like a fault. That is why it survived review both
times, and why it is pinned here rather than left to discipline.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from jarvis.storage.bars import apply_close_factor

# -- split adjustment across columns ----------------------------------------
#
# This project has shipped the same bug twice: adjusting the close but not the
# open, then using both in one calculation. On a 10-for-1 split that reads as a
# 900% single-day gain. It looks like a few enormous winners rather than like a
# fault, which is exactly why it survived review both times.


def test_a_split_does_not_create_a_fictitious_move() -> None:
    """The bug, pinned. Entry at the open, exit at the close, across a split."""
    frame = pd.DataFrame(
        {
            "date": [dt.date(2024, 6, 7), dt.date(2024, 6, 10)],
            "open": [1000.0, 100.0],
            "high": [1010.0, 101.0],
            "low": [990.0, 99.0],
            "close": [1000.0, 100.0],
            # A 10-for-1 split: the earlier close restates to a tenth.
            "adj_close": [100.0, 100.0],
            "volume": [1e6, 1e7],
        }
    )
    adjusted = apply_close_factor(frame)

    # Same-bar open-to-close is flat on both days, before and after the split.
    for i in (0, 1):
        move = adjusted["close"].iloc[i] / adjusted["open"].iloc[i] - 1.0
        assert abs(move) < 1e-9, f"row {i} shows a move that did not happen"

    # And across the split, close-to-close is flat rather than -90%.
    across = adjusted["close"].iloc[1] / adjusted["close"].iloc[0] - 1.0
    assert abs(across) < 1e-9


def test_the_unadjusted_frame_would_have_failed_that_test() -> None:
    """Confirm the guard can fail; otherwise it proves nothing."""
    frame = pd.DataFrame(
        {
            "open": [1000.0, 100.0],
            "close": [1000.0, 100.0],
            "adj_close": [100.0, 100.0],
        }
    )
    # Naively mixing the raw open with the adjusted close.
    naive = frame["adj_close"].iloc[0] / frame["open"].iloc[0] - 1.0
    assert naive < -0.85, "the naive calculation should show a fake -90%"


def test_bar_geometry_survives_adjustment() -> None:
    """High must stay above low and both must bracket open and close."""
    frame = pd.DataFrame(
        {
            "open": [1000.0],
            "high": [1050.0],
            "low": [980.0],
            "close": [1020.0],
            "adj_close": [102.0],
            "volume": [1e6],
        }
    )
    out = apply_close_factor(frame).iloc[0]
    assert out["low"] <= out["open"] <= out["high"]
    assert out["low"] <= out["close"] <= out["high"]
    assert out["close"] == pytest.approx(102.0)


def test_adjustment_is_a_no_op_without_splits() -> None:
    frame = pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "adj_close": [101.0, 102.0],
            "volume": [1e6, 1e6],
        }
    )
    out = apply_close_factor(frame)
    assert out["open"].tolist() == pytest.approx([100.0, 101.0])


def test_an_empty_frame_is_returned_unchanged() -> None:
    assert apply_close_factor(pd.DataFrame()).empty
