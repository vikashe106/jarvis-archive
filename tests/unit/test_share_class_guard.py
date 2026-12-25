"""A verified share-class mismatch must not rank a name on inflated market-cap ratios."""

import json

from jarvis.apex.conviction import score
from jarvis.apex.sharecount import SHARE_CLASS, known_mismatch

ROW = dict(earnings_yield=0.20, ocf_yield=0.25, book_to_market=0.9, roe=0.15, operating_margin=0.25,
           debt_to_equity=0.5, revenue_growth=0.1, earnings_growth=0.1, price=110.0, sma_200=100.0,
           volatility=0.3, beta=1.1)


def test_curated_list_is_dated_and_holds_the_measured_names():
    table = json.loads(SHARE_CLASS.read_text(encoding="utf-8"))
    assert table["verified"] and table["evidence"]
    assert known_mismatch("ibkr") == 0.258
    assert known_mismatch("AAPL") is None  # absence is not verification


def test_mismatch_drops_every_market_cap_ratio_and_says_so():
    clean = score("X", reporting_currency="usd", **ROW)
    bad = score("X", reporting_currency="usd", share_class_ratio=0.258, **ROW)
    valuation = {d.name: d for d in bad.dimensions}["valuation"]
    assert not valuation.available
    assert {d.name: d for d in clean.dimensions}["valuation"].available
    assert any("share-class mismatch" in n for n in bad.notes)
    assert bad.composite is None or bad.composite < clean.composite


def test_a_ratio_inside_the_agreement_band_changes_nothing():
    clean = score("X", reporting_currency="usd", **ROW)
    near = score("X", reporting_currency="usd", share_class_ratio=1.04, **ROW)
    assert near.composite == clean.composite and near.notes == clean.notes
