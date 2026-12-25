"""A replay's price view must not contain anything after its date."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from jarvis.research.pit_view import PitBars
from jarvis.research.share_basis import SplitEvent


class FakeBars:
    def __init__(self, frame):
        self.frame = frame

    def read(self, symbol, adjustment="none", **_):
        return self.frame.copy()


def frame():
    return pd.DataFrame({
        "date": pd.to_datetime(["2025-06-06", "2025-06-09", "2025-06-10", "2025-07-01", "2025-07-02"]),
        "open": [1500.0, 1500.0, 100.0, 50.0, 50.0], "high": 0.0, "low": 0.0,
        "close": [1500.0, 1500.0, 100.0, 50.0, 51.0], "volume": 1.0,
        "div_cash": 0.0, "split_factor": [1.0, 1.0, 15.0, 2.0, 1.0],
    })


def test_cut_at_t_and_adjusted_only_by_splits_known_at_t():
    pit = PitBars(FakeBars(frame()), dt.date(2025, 6, 30))
    f = pit.read("X", adjustment="split")
    assert pd.to_datetime(f["date"]).dt.date.max() == dt.date(2025, 6, 10)
    # 15:1 on 06-10 is applied; the 2:1 on 07-01 is not, so 06-10 is unadjusted.
    assert f["adj_close"].tolist() == pytest.approx([100.0, 100.0, 100.0])


def test_split_events_after_t_are_invisible():
    from jarvis.research.share_basis import split_events_from_frame

    pit = PitBars(FakeBars(frame()), dt.date(2025, 6, 30))
    assert split_events_from_frame(pit.read("X", adjustment="none")) == (
        SplitEvent(dt.date(2025, 6, 10), 15.0),)


def test_unknown_adjustment_is_refused():
    with pytest.raises(ValueError):
        PitBars(FakeBars(frame()), dt.date(2025, 6, 30)).read("X", adjustment="bogus")
