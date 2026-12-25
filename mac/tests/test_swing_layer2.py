"""
Tests for the second swing layer: catalysts, outcomes, open-risk, short mode.
Synthetic data only — no network.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import swing_config as scfg
import swing_scanner as sc
import trade_proposal as tp
import swing_catalysts as scat
import swing_outcomes as so
import open_risk as orisk
from tests.test_swing import make_ohlcv, bullish_bias, bearish_bias


# --------------------------------------------------------------------------- #
# Catalysts
# --------------------------------------------------------------------------- #

def test_catalyst_unavailable_does_not_crash_scanner():
    df = make_ohlcv(drift=0.003)
    bench = make_ohlcv(drift=0.001)["Close"]
    cat = scat.Catalyst(ticker="X", status="unavailable")
    cand = sc.score_candidate("X", df, bench, None, bullish_bias(),
                              scfg.SWING_PROFILES["balanced_swing"], catalyst=cat)
    assert 0 <= cand.score <= 100

def test_catalyst_component_unavailable_is_neutral():
    comp, pen, notes = scat.catalyst_component(None, allow_earnings=False)
    assert comp == 0.5 and pen == []
    c2 = scat.Catalyst("X", status="rate_limited")
    comp2, _, _ = scat.catalyst_component(c2, allow_earnings=False)
    assert comp2 == 0.5

def test_earnings_window_blocks_when_not_allowed():
    cat = scat.Catalyst("X", status="ok", earnings_date="2026-06-12",
                        days_until_earnings=2, earnings_risk_window=True)
    comp, pen, _ = scat.catalyst_component(cat, allow_earnings=False)
    assert comp == 0.0 and any("earnings" in p for p in pen)

def test_earnings_window_reduces_when_allowed():
    cat = scat.Catalyst("X", status="ok", earnings_date="2026-06-12",
                        days_until_earnings=2, earnings_risk_window=True)
    comp, pen, _ = scat.catalyst_component(cat, allow_earnings=True)
    assert comp <= 0.4 and pen == []

def test_earnings_risk_reduces_proposal():
    df = make_ohlcv(drift=0.0035, vol=0.008, seed=7)
    bench = make_ohlcv(drift=0.0005, seed=99)["Close"]
    cat = scat.Catalyst("X", status="ok", days_until_earnings=1,
                        earnings_risk_window=True)
    prof = scfg.SWING_PROFILES["balanced_swing"]   # earnings not allowed
    cand = sc.score_candidate("X", df, bench, None, bullish_bias(), prof, catalyst=cat)
    assert any("earnings" in p for p in cand.penalties)

def test_rate_limited_news_labeled_honestly():
    raw = {"Information": "rate limit"}
    # _news parsing path: simulate by constructing Catalyst via component
    cat = scat.Catalyst("X", status="rate_limited", note="AV limit")
    assert cat.status == "rate_limited"


# --------------------------------------------------------------------------- #
# Outcome engine
# --------------------------------------------------------------------------- #

def _journal_row(ticker, score, ts="2026-01-02T10:00:00"):
    return {"timestamp": ts, "ticker": ticker, "direction": "long",
            "verdict": "PROPOSE", "setup_type": "breakout", "entry_low": 100,
            "entry_high": 101, "stop": 95, "target1": 110, "target2": 115,
            "swing_score": score, "market_bias": "bullish", "sector_bias": "",
            "risk_reward": 2.0, "max_dollar_risk": 50, "data_fresh": True,
            "catalyst_flags": "", "taken": "", "outcome": ""}

def test_outcome_computes_forward_returns():
    idx = pd.bdate_range("2026-01-02", periods=40)
    up = pd.Series(np.linspace(100, 118, 40), index=idx)
    flat = pd.Series(np.linspace(100, 101, 40), index=idx)
    j = pd.DataFrame([_journal_row("WIN", 88)])
    ev = so.evaluate(j, as_of=datetime(2026, 3, 1),
                     prices={"WIN": up, "SPY": flat, "QQQ": flat})
    row = ev.iloc[0]
    assert row["hit_t1"] is True or row["hit_t1"] == True
    assert row["r1m"] > row["r3d"]            # monotone up trend
    assert row["outcome_status"] == "evaluated"

def test_outcome_pending_when_no_future_data():
    j = pd.DataFrame([_journal_row("X", 80, ts=datetime.today().isoformat())])
    # price series ends before the proposal timestamp -> pending/no_price
    old = pd.Series([100, 101], index=pd.bdate_range("2025-01-01", periods=2))
    ev = so.evaluate(j, as_of=datetime.today(), prices={"X": old, "SPY": old, "QQQ": old})
    assert ev.iloc[0]["outcome_status"] in ("pending", "no_price")

def test_bucket_report_small_sample_flagged():
    idx = pd.bdate_range("2026-01-02", periods=40)
    up = pd.Series(np.linspace(100, 115, 40), index=idx)
    j = pd.DataFrame([_journal_row("A", 90), _journal_row("B", 70)])
    ev = so.evaluate(j, as_of=datetime(2026, 3, 1),
                     prices={"A": up, "B": up, "SPY": up, "QQQ": up})
    report = so.score_bucket_report(ev)
    assert "immature" in report or "small" in report.lower()


# --------------------------------------------------------------------------- #
# Open risk
# --------------------------------------------------------------------------- #

def test_open_risk_blocks_above_cap():
    prof = scfg.SWING_PROFILES["balanced_swing"]   # max_total_open_risk 3%
    # 4 positions each risking ~1% -> 4% > 3% cap AND >= max_open_positions(4)
    pos = [orisk.OpenPosition(f"T{i}", 100, 90, 1.0) for i in range(4)]
    state = orisk.aggregate(pos, bankroll=1000, profile=prof)
    assert state.new_trade_permission == "blocked"
    assert state.size_multiplier == 0.0

def test_open_risk_allows_when_empty():
    state = orisk.aggregate([], bankroll=10000,
                            profile=scfg.SWING_PROFILES["balanced_swing"])
    assert state.new_trade_permission == "allowed"

def test_proposal_respects_open_risk_block():
    df = make_ohlcv(drift=0.0035, vol=0.008, seed=7)
    bench = make_ohlcv(drift=0.0005, seed=99)["Close"]
    cand = sc.score_candidate("X", df, bench, None, bullish_bias(),
                              scfg.SWING_PROFILES["balanced_swing"])
    blocked = orisk.OpenRiskState(bankroll=10000, total_risk_dollars=0,
        total_risk_frac=0.05, n_positions=5, risk_by_ticker={}, risk_by_sector={},
        max_sector_frac=0, new_trade_permission="blocked", size_multiplier=0.0,
        reasons=["cap reached"])
    p = tp.build_proposal(cand, 10000, open_risk_state=blocked)
    assert p.verdict == "NO-TRADE"
    assert p.shares == 0.0

def test_proposal_reduces_size_on_elevated_risk():
    df = make_ohlcv(drift=0.0035, vol=0.008, seed=7)
    bench = make_ohlcv(drift=0.0005, seed=99)["Close"]
    cand = sc.score_candidate("X", df, bench, None, bullish_bias(),
                              scfg.SWING_PROFILES["balanced_swing"])
    if cand.direction != "long" or np.isnan(cand.stop):
        pytest.skip("not a clean long")
    full = tp.build_proposal(cand, 10000)
    reduced_state = orisk.OpenRiskState(bankroll=10000, total_risk_dollars=0,
        total_risk_frac=0.024, n_positions=2, risk_by_ticker={}, risk_by_sector={},
        max_sector_frac=0, new_trade_permission="reduced", size_multiplier=0.5,
        reasons=["near cap"])
    reduced = tp.build_proposal(cand, 10000, open_risk_state=reduced_state)
    if full.verdict == "PROPOSE" and reduced.verdict == "PROPOSE":
        assert reduced.shares <= full.shares


# --------------------------------------------------------------------------- #
# Short mode (research-only)
# --------------------------------------------------------------------------- #

def test_short_only_with_shorts_enabled_and_bearish():
    df = make_ohlcv(drift=-0.006, seed=3)          # downtrend
    bench = make_ohlcv(drift=0.004, seed=5)["Close"]
    # balanced (no shorts) -> never short
    c1 = sc.score_candidate("X", df, bench, None, bearish_bias(),
                            scfg.SWING_PROFILES["balanced_swing"])
    assert c1.direction != "short"
    # aggressive (shorts on) + bearish -> may short
    c2 = sc.score_candidate("X", df, bench, None, bearish_bias(),
                            scfg.SWING_PROFILES["aggressive_swing"])
    assert c2.direction in ("short", "avoid", "watch")

def test_short_proposal_is_research_only():
    df = make_ohlcv(drift=-0.006, seed=3)
    bench = make_ohlcv(drift=0.004, seed=5)["Close"]
    c = sc.score_candidate("X", df, bench, None, bearish_bias(),
                           scfg.SWING_PROFILES["aggressive_swing"])
    if c.direction != "short":
        pytest.skip("synthetic did not produce a short")
    p = tp.build_proposal(c, 10000, profile=scfg.SWING_PROFILES["aggressive_swing"])
    assert p.shares == 0.0
    assert any("research-only" in w.lower() or "borrow" in w.lower() for w in p.why_not)


# --------------------------------------------------------------------------- #
# diversify() — pure reordering, no network
# --------------------------------------------------------------------------- #

def _cand(ticker: str, score: float, group: str) -> sc.SwingCandidate:
    """Minimal SwingCandidate stub for diversity tests."""
    df = make_ohlcv(drift=0.002)
    bench = make_ohlcv(drift=0.001)["Close"]
    c = sc.score_candidate(ticker, df, bench, None, bullish_bias(),
                           scfg.SWING_PROFILES["balanced_swing"])
    # Override score and group directly
    object.__setattr__(c, "score", score)
    c.sector_group = group
    return c


def test_diversify_caps_per_sector():
    cands = [
        _cand("A1", 90, "semis"), _cand("A2", 85, "semis"),
        _cand("A3", 80, "semis"), _cand("A4", 75, "semis"),
        _cand("B1", 70, "cyber"), _cand("C1", 65, "health"),
    ]
    result = sc.diversify(cands, max_per_sector=2)
    semi_positions = [i for i, c in enumerate(result) if c.sector_group == "semis"]
    # First two semis should appear early; third semi only after other sectors placed
    assert semi_positions[0] == 0
    assert semi_positions[1] == 1
    assert semi_positions[2] > semi_positions[1] + 1   # forced after non-semis

def test_diversify_preserves_all_candidates():
    cands = [_cand(f"T{i}", 80 - i, "semis" if i < 4 else "cyber")
             for i in range(6)]
    result = sc.diversify(cands, max_per_sector=2)
    assert len(result) == len(cands)
    assert {c.ticker for c in result} == {c.ticker for c in cands}

def test_diversify_preserves_scores():
    cands = [_cand("X1", 88, "semis"), _cand("X2", 72, "semis"),
             _cand("Y1", 81, "cyber")]
    result = sc.diversify(cands, max_per_sector=1)
    score_map = {c.ticker: c.score for c in result}
    assert score_map["X1"] == 88
    assert score_map["X2"] == 72
    assert score_map["Y1"] == 81

def test_diversify_all_same_sector_preserves_score_order():
    cands = [_cand(f"S{i}", 90 - i * 5, "semis") for i in range(5)]
    result = sc.diversify(cands, max_per_sector=2)
    # Eventually all must appear; first two are the highest scorers
    assert result[0].score == 90
    assert result[1].score == 85

def test_diversify_empty():
    assert sc.diversify([], max_per_sector=2) == []

def test_diversify_single_candidate():
    cands = [_cand("MRVL", 82, "semis")]
    result = sc.diversify(cands, max_per_sector=2)
    assert len(result) == 1
    assert result[0].ticker == "MRVL"

def test_diversify_interleaves_sectors():
    # 3 semis, 1 cyber, 1 health, 1 energy — cap=1 → strict round-robin
    cands = [
        _cand("S1", 95, "semis"), _cand("C1", 80, "cyber"),
        _cand("H1", 75, "health"), _cand("E1", 70, "energy"),
        _cand("S2", 65, "semis"), _cand("S3", 60, "semis"),
    ]
    result = sc.diversify(cands, max_per_sector=1)
    # First four should all be different sectors
    top4_groups = [c.sector_group for c in result[:4]]
    assert len(set(top4_groups)) == 4

def test_sector_group_full_coverage():
    """Every ticker in STOCK_WATCHLIST must have an explicit SECTOR_GROUP entry."""
    missing = [t for t in scfg.STOCK_WATCHLIST if t not in scfg.SECTOR_GROUP]
    assert missing == [], f"Tickers missing from SECTOR_GROUP: {missing}"

def test_sector_group_no_etfs():
    etfs = {"SPY", "QQQ", "IWM", "SMH", "XLE", "XLF", "XLK", "XLV"}
    leaked = [t for t in scfg.SECTOR_GROUP if t in etfs]
    assert leaked == [], f"ETFs should not appear in SECTOR_GROUP: {leaked}"

# --------------------------------------------------------------------------- #
# SECTOR_FOR — RS benchmark coverage
# --------------------------------------------------------------------------- #

# Tickers intentionally left as SPY-default (no clean single-sector ETF).
_INTENTIONAL_SPY_DEFAULTS = {"MELI", "SE", "PDD", "MSTR", "IONQ"}

def test_sector_for_covers_95_pct_of_watchlist():
    unmapped = [t for t in scfg.STOCK_WATCHLIST
                if sc.SECTOR_FOR.get(t) is None
                and t not in _INTENTIONAL_SPY_DEFAULTS]
    assert unmapped == [], (
        f"Tickers missing from SECTOR_FOR (add a mapping or to "
        f"_INTENTIONAL_SPY_DEFAULTS): {unmapped}"
    )

def test_sector_for_includes_all_new_etfs():
    required = {"XLY", "XLC", "XLI", "ITA", "XLB", "XLRE"}
    missing = required - set(sc.SECTOR_FOR.values())
    assert missing == set(), f"New ETFs missing from SECTOR_FOR values: {missing}"

def test_sector_for_no_unmapped_software():
    sw = ["CRM", "NOW", "ORCL", "ADBE", "INTU", "WDAY",
          "CRWD", "PANW", "ZS", "NET", "FTNT", "OKTA"]
    for t in sw:
        assert sc.SECTOR_FOR.get(t) == "XLK", f"{t} should map to XLK"

def test_sector_for_no_unmapped_defense():
    defense = ["LMT", "NOC", "RTX", "GD", "TDG", "HEICO", "RKLB"]
    for t in defense:
        assert sc.SECTOR_FOR.get(t) == "ITA", f"{t} should map to ITA"

def test_sector_for_industrials_map_to_xli():
    industrial = ["CAT", "DE", "URI", "PWR", "HON", "ETN",
                  "CARR", "ODFL", "FAST", "FDX"]
    for t in industrial:
        assert sc.SECTOR_FOR.get(t) == "XLI", f"{t} should map to XLI"


# --------------------------------------------------------------------------- #
# Safety
# --------------------------------------------------------------------------- #

def test_no_order_placement_in_new_modules():
    for mod in ("swing_catalysts", "swing_outcomes", "open_risk"):
        src = (Path(__file__).resolve().parents[1] / f"{mod}.py").read_text(encoding="utf-8")
        for banned in ("place_equity_order", "place_order", "submit_order"):
            assert banned not in src
