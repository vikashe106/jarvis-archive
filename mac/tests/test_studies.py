"""Tests for pead_study.py, insider_edge_study.py, and the append-only ledger.
Pure/injected — no network, no $HOME pollution (monkeypatched ledger)."""

import pandas as pd
import pytest

import pead_study as pead
import insider_edge_study as ies
import final_exam_backtest as fe


# --- PEAD stats + filters ---------------------------------------------------- #
def test_pead_stats_empty_and_basic():
    assert pead._stats([], 0)["n"] == 0
    s = pead._stats([0.01, 0.02, 0.03, -0.01], 4)
    assert s["n"] == 4 and s["mean"] > 0 and 0 <= s["hit"] <= 1


def test_pead_surprise_variation_excludes_missing_surprise():
    e_none = pead.Event("X", pd.Timestamp("2024-01-01"), 0.05, None, 2.0, True, {}, {})
    e_pos = pead.Event("Y", pd.Timestamp("2024-01-01"), 0.05, 3.0, 2.0, True, {}, {})
    assert not pead._pos_surprise_reaction(e_none)   # no surprise data -> excluded
    assert pead._pos_surprise_reaction(e_pos)


def test_pead_after_cost_subtracts_cost():
    s = pead._stats([0.03, 0.03, 0.03], 3)
    assert s["after_cost"] == pytest.approx(s["mean"] - pead.COST)


# --- insider edge filters + stats -------------------------------------------- #
def test_insider_variation_filters():
    small = ies.BuyEvent("X", pd.Timestamp("2024-01-01"), 50_000, False, 1, {}, {})
    big = ies.BuyEvent("Y", pd.Timestamp("2024-01-01"), 200_000, True, 2, {}, {})
    assert ies._all(small) and not ies._large(small) and not ies._cluster(small) and not ies._ceo_cfo(small)
    assert ies._large(big) and ies._cluster(big) and ies._ceo_cfo(big)


def test_insider_stats_empty():
    assert ies._stats([], 0)["n"] == 0


# --- research ledger is append-only ------------------------------------------ #
def test_ledger_is_append_only(tmp_path, monkeypatch):
    p = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(fe, "LEDGER", p)
    fe.append_ledger({"hypothesis": "a", "result": 1})
    fe.append_ledger({"hypothesis": "b", "result": 2})
    lines = [l for l in p.read_text().splitlines() if l.strip()]
    assert len(lines) == 2                       # second did NOT overwrite the first
    import json
    assert json.loads(lines[0])["hypothesis"] == "a"
    assert json.loads(lines[1])["hypothesis"] == "b"
