"""Tests for cross_sectional_alpha.py — pure ranking logic. No network."""

import numpy as np
import pandas as pd
import pytest

import cross_sectional_alpha as csa


def test_winsorize_caps_extremes():
    z = csa._winsorize_z(pd.Series([1, 2, 3, 4, 1000.0]))
    assert z.max() <= csa.WINSOR_Z + 1e-9 and z.min() >= -csa.WINSOR_Z - 1e-9


def test_rank_is_percentile_and_best_on_top():
    raw = pd.DataFrame({"momentum": [0.1, 0.2, 0.3, -0.1],
                        "quality": [1, 2, 3, 0.0]}, index=["A", "B", "C", "D"])
    r = csa.rank_from_factors(raw)
    assert r.table["AlphaRank"].between(0, 100).all()
    assert r.table.index[0] == "C"            # best on both factors ranks first


def test_missing_factors_not_faked():
    raw = pd.DataFrame({"momentum": [0.1, 0.2, np.nan],
                        "quality": [1.0, np.nan, 3.0]}, index=["A", "B", "C"])
    r = csa.rank_from_factors(raw)
    assert r.table["momentum_z"].isna().sum() == 1     # C's stays NaN, not faked
    assert r.completeness["momentum"] == pytest.approx(2 / 3)
    assert r.table["AlphaRank"].notna().all()          # still ranked via present factors


def test_correlated_factors_flagged():
    base = np.linspace(0, 1, 12)
    raw = pd.DataFrame({"momentum": base, "value": base + 1e-9},
                       index=[f"t{i}" for i in range(12)])
    r = csa.rank_from_factors(raw)
    assert any({a, b} == {"momentum", "value"} for a, b, _ in r.correlated_pairs)


def test_sector_neutralization_demeans_within_sector():
    raw = pd.DataFrame({"momentum": [0.5, 0.5, 0.1, 0.1]}, index=["A", "B", "C", "D"])
    sectors = {"A": "tech", "B": "tech", "C": "fin", "D": "fin"}
    r = csa.rank_from_factors(raw, sectors=sectors)
    assert r.table["momentum_z"].abs().max() < 1e-9    # equal within each sector -> 0


def test_backtestable_is_current_snapshot_only():
    raw = pd.DataFrame({"momentum": [0.1, 0.2], "quality": [1.0, 2.0]}, index=["A", "B"])
    r = csa.rank_from_factors(raw)
    assert "current_snapshot_only" in r.backtestable
    # the labelling that keeps us honest: price factors PIT, fundamentals not
    assert csa.PIT_BACKTESTABLE["momentum"] and not csa.PIT_BACKTESTABLE["quality"]
    assert not csa.PIT_BACKTESTABLE["revision"] and not csa.PIT_BACKTESTABLE["insider"]
