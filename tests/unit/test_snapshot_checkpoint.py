"""Resuming a snapshot build that was killed part way through.

This build has been killed for memory four times on this machine, twice at
almost exactly the same point, and each kill discarded about fifteen minutes of
completed work. The machine sits at 2GB free against 11GB committed, so the
kills are environmental and retrying the whole run is not a strategy.

Checkpointing costs one parquet write per 250 companies and means a kill costs
the chunk in flight rather than the run. It is the same lesson the scheduler
learned: persist progress, because the thing that interrupts you does not care
how much you had done.

The tests that matter are the ones about NOT resuming. A checkpoint applied to
the wrong run would silently merge two builds into one file, which is worse than
losing the work.
"""

from __future__ import annotations

import datetime as dt
import importlib.util

import pandas as pd
import pytest


def snapshot_module():
    spec = importlib.util.spec_from_file_location(
        "bs_ckpt", "scripts/build_apex_snapshot.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def mod():
    return snapshot_module()


ROWS = [
    {"date": dt.date(2026, 9, 19), "symbol": "AAA", "cik": "0000000001"},
    {"date": dt.date(2026, 9, 19), "symbol": "BBB", "cik": "0000000002"},
]


class TestRoundTrip:
    def test_a_saved_checkpoint_is_recovered(self, mod, tmp_path) -> None:
        path = tmp_path / "snap.checkpoint.parquet"
        as_of = dt.date(2026, 9, 19)
        mod._save_checkpoint(path, ROWS, {"0000000001", "0000000002"}, as_of, 2673)

        rows, done = mod._load_checkpoint(path, as_of, 2673)
        assert len(rows) == 2
        assert done == {"0000000001", "0000000002"}

    def test_absent_checkpoint_starts_clean(self, mod, tmp_path) -> None:
        rows, done = mod._load_checkpoint(
            tmp_path / "nothing.parquet", dt.date(2026, 9, 19), 2673
        )
        assert rows == [] and done == set()

    def test_a_corrupt_checkpoint_starts_clean(self, mod, tmp_path) -> None:
        """A kill during the write must not poison the next run. Losing the
        work is acceptable; resuming into garbage is not."""
        path = tmp_path / "snap.checkpoint.parquet"
        path.write_text("not a parquet file", encoding="utf-8")
        rows, done = mod._load_checkpoint(path, dt.date(2026, 9, 19), 2673)
        assert rows == [] and done == set()


class TestRefusesTheWrongRun:
    def test_a_different_as_of_is_not_resumed(self, mod, tmp_path) -> None:
        """Resuming yesterday's rows into today's build would date half the
        snapshot to the wrong session, and nothing downstream could tell."""
        path = tmp_path / "snap.checkpoint.parquet"
        mod._save_checkpoint(path, ROWS, {"0000000001"}, dt.date(2026, 9, 18), 2673)

        rows, done = mod._load_checkpoint(path, dt.date(2026, 9, 19), 2673)
        assert rows == [] and done == set()

    def test_a_different_universe_size_is_not_resumed(self, mod, tmp_path) -> None:
        """More CIKs cached means a different build. Resuming would silently
        omit every name added since the checkpoint."""
        path = tmp_path / "snap.checkpoint.parquet"
        as_of = dt.date(2026, 9, 19)
        mod._save_checkpoint(path, ROWS, {"0000000001"}, as_of, 2673)

        rows, done = mod._load_checkpoint(path, as_of, 2900)
        assert rows == [] and done == set()


class TestAtomicity:
    def test_the_write_is_atomic(self, mod, tmp_path) -> None:
        """Written via a temp file and replaced, so a kill mid-write leaves the
        previous checkpoint rather than a truncated one."""
        path = tmp_path / "snap.checkpoint.parquet"
        as_of = dt.date(2026, 9, 19)
        mod._save_checkpoint(path, ROWS, {"0000000001"}, as_of, 2673)
        mod._save_checkpoint(
            path,
            [*ROWS, {"date": as_of, "symbol": "CCC", "cik": "0000000003"}],
            {"0000000003"},
            as_of,
            2673,
        )

        rows, _ = mod._load_checkpoint(path, as_of, 2673)
        assert len(rows) == 3
        assert not list(tmp_path.glob("*.tmp")), "no temp file left behind"

    def test_a_none_path_is_a_no_op(self, mod) -> None:
        """build() must work without checkpointing at all, which is how every
        existing caller invokes it."""
        mod._save_checkpoint(None, ROWS, set(), dt.date(2026, 9, 19), 2673)
        rows, done = mod._load_checkpoint(None, dt.date(2026, 9, 19), 2673)
        assert rows == [] and done == set()


def test_checkpoint_interval_is_sane(mod) -> None:
    """Too small and the build spends its time writing parquet; too large and a
    kill costs most of the run."""
    assert 50 <= mod.CHECKPOINT_EVERY <= 1000


def test_recovered_rows_keep_their_columns(mod, tmp_path) -> None:
    """The recovered rows are concatenated with newly built ones, so a column
    lost in the round trip would produce a frame with holes in half of it."""
    path = tmp_path / "snap.checkpoint.parquet"
    as_of = dt.date(2026, 9, 19)
    rich = [dict(ROWS[0], completeness=0.9, earnings_yield=0.05)]
    mod._save_checkpoint(path, rich, {"0000000001"}, as_of, 2673)

    rows, _ = mod._load_checkpoint(path, as_of, 2673)
    assert set(rows[0]) == set(rich[0])
    assert pd.notna(rows[0]["earnings_yield"])
