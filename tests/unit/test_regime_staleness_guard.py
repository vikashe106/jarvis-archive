"""The paper runner's regime read refuses to bridge missing daily sessions
(2026-09-18..24: every regime input ended on the 17th and was read anyway)."""

from __future__ import annotations

import datetime as dt
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def _runner():
    spec = importlib.util.spec_from_file_location("run_paper_apex", REPO / "scripts/run_paper_apex.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _frames(end: dt.date) -> pd.DataFrame:
    days = pd.bdate_range(end=end, periods=300)
    px = 100 * np.exp(np.cumsum(np.full(len(days), 0.0005)))
    return pd.DataFrame({"date": [d.date() for d in days], "close": px, "adj_close": px})


def _run(monkeypatch, end: dt.date, today: dt.date):
    import jarvis.storage.bars as bars

    class FakeRepo:
        def __init__(self, *_a, **_k):
            pass

        def read(self, symbol, adjustment="split"):
            return _frames(end)

    monkeypatch.setattr(bars, "BarRepository", FakeRepo)
    from jarvis.intelligence.regime import CYCLICAL, DEFENSIVE

    now = dt.datetime.combine(today, dt.time(15, 0), tzinfo=dt.UTC)
    live = {s: SimpleNamespace(effective_price=110.0, provenance=SimpleNamespace(event_time=now))
            for s in ["SPY", "QQQ", "IWM", *DEFENSIVE, *CYCLICAL]}
    return _runner().classify_regime(Path("."), today, live), now


def test_stale_inputs_are_refused_not_bridged(monkeypatch, capsys) -> None:
    today = dt.date(2026, 9, 24)
    state, now = _run(monkeypatch, dt.date(2026, 9, 10), today)
    assert "REFUSED" in capsys.readouterr().out
    assert state.provenance.event_time < now - dt.timedelta(hours=12)  # old -> freshness gate blocks


def test_current_inputs_give_a_live_regime(monkeypatch, capsys) -> None:
    today = dt.date(2026, 9, 24)
    state, now = _run(monkeypatch, dt.date(2026, 9, 23), today)
    assert "REFUSED" not in capsys.readouterr().out
    assert state.provenance.event_time == now
