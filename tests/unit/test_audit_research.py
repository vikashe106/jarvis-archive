"""Cutoff and cost regressions using only synthetic local inputs."""

import datetime as dt
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from jarvis.research.fundamental_features import _lag_features
from jarvis.research.fundamentals import CompanyFacts, XbrlFact
from scripts.evaluate_swing_features import ROUND_TRIP_COST, decile_test


def test_revision_feature_is_invariant_until_publication():
    fact = XbrlFact("us-gaap:Assets", "USD", 100, dt.date(2025, 12, 31),
                    dt.date(2026, 2, 10), "10-K", "original")
    correction = replace(fact, value=101, filed=dt.date(2026, 8, 1), accession="amended")
    history = [fact, replace(fact, value=200, unit="CAD"),
               replace(fact, value=300, period_start=dt.date(2025, 1, 1))]
    company = CompanyFacts("1", [*history, correction])
    early = dt.date(2026, 3, 1)
    assert _lag_features(company, early) == _lag_features(CompanyFacts("1", [fact]), early)
    assert _lag_features(company, early)[2] == 0
    assert _lag_features(company, correction.filed)[2] == 1


def test_decile_inference_tests_the_net_mean():
    # The selected five contribute one tenth of the universe mean.
    rng = np.random.default_rng(42)
    returns = rng.normal(0, 0.0001, 80)
    returns += ROUND_TRIP_COST / .9 - returns.mean()
    panel = pd.DataFrame({
        "date": np.repeat(np.arange(80), 50),
        "feature": np.tile(np.arange(50), 80),
        "label": np.repeat(returns, 50) * np.tile(np.arange(50) >= 45, 80),
    })
    out = decile_test(panel, "feature", "label", 5, True)
    assert out["edge_gross"] == pytest.approx(ROUND_TRIP_COST)
    assert out["edge_net"] == pytest.approx(0)
    assert out["t"] == pytest.approx(0)
    assert out["p"] == pytest.approx(1)
