"""Tests for the Webull capability/market-data/research/TA/microstructure layer.
Offline + deterministic: uses captured-live payloads and synthetic OHLCV."""
import numpy as np
import pandas as pd
import pytest

import webull_premium_check as wpc
import webull_market_data as md
import webull_research_info as wri
import webull_technical_indicators as ti
import level2_microstructure as l2

GATED = ("Market data requires quotes subscription.\nSubscribe at: ...")

# ---- captured-live Webull payloads (2026-06-14) ----
RATING = ("=== Analyst Rating: CRWD ===\n  Total Analysts:  54\n  Strong Buy: 31\n"
          "  Buy: 11\n  Hold: 11\n  Sell: 0\n  Under Perform: 1\n  Effective Since: 2026-06-11")
TARGET = ("=== Analyst Target Price: CRWD ===\n  Mean: 712.37\n  Median: 750\n"
          "  High: 850\n  Low: 413\n  Currency: USD")
PROFILE = ("=== Company Profile: CRWD ===\n  Company Name:    Crowdstrike Holdings Inc\n"
           "  Exchange:        NASDAQ\n  CEO:             George R. Kurtz\n"
           "  Employees:       11157\n  Established:     2011-11-07\n"
           "  Industries:      Software & IT Services, Software\n")
MOVERS = ("=== Most Active ===\n"
          "  ADTX - Aditxt Inc  (instrument_id: 950153600)\n"
          "    Price: 0.0127  Pre Close: 0.0130  Open: 0.0164  High: 0.0196  Low: 0.0118  Close: 0.0127\n"
          "    Change: -0.0003  Change Ratio: -0.0231  Amplitude: 0.6000\n"
          "    Volume: 1244840162  Turnover: N/A  Turnover Rate: 1525  Market Value: 10362\n"
          "    Exchange: NAS  Currency: USD\n    Relative Volume 10d: 3.716\n"
          "  NVDA - Nvidia Corporation  (instrument_id: 913257561)\n"
          "    Price: 205.19  Pre Close: 204.87  Open: 204.86  High: 207.07  Low: 203.44  Close: 205.19\n"
          "    Change: 0.32  Change Ratio: 0.0016  Amplitude: 0.0177\n"
          "    Volume: 112345314  Turnover: N/A  Turnover Rate: 0.0046  Market Value: 4965598000000\n"
          "    Exchange: NSQ  Currency: USD\n    Relative Volume 10d: 0.6905\n")


def _synth_df(n=260, start=100.0, drift=0.001, vol=0.02, seed=1):
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, vol, n)
    close = start * np.cumprod(1 + rets)
    high = close * (1 + np.abs(rng.normal(0, 0.005, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.005, n)))
    openp = close * (1 + rng.normal(0, 0.003, n))
    volu = rng.integers(1_000_000, 5_000_000, n).astype(float)
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    return pd.DataFrame({"Open": openp, "High": high, "Low": low,
                         "Close": close, "Volume": volu}, index=idx)


# --- premium / entitlement ---
def test_advanced_quotes_entitlement_tracked():
    # Advanced Quotes purchased + activated 2026-06-14 → market data now live,
    # but the needs_advanced_quotes flag stays True so a future lapse is visible.
    assert wpc.advanced_quotes_active() is True
    assert wpc.REGISTRY["get_stock_quotes"].needs_advanced_quotes is True
    assert wpc.REGISTRY["get_stock_quotes"].status == "live"


def test_apply_probe_classifies_gated_and_live():
    assert wpc.apply_probe("get_stock_snapshot", GATED) == "gated"
    assert wpc.apply_probe("get_analyst_rating", RATING) == "live"


def test_premium_check_redacts_credentials():
    s = wpc.check()
    blob = wpc.format_status(s)
    # never leak a full secret; only region/env/masked tail appear
    assert "APP_SECRET" not in blob
    assert "BEGIN" not in blob


def test_capability_audit_no_crash_and_has_gated():
    s = wpc.check()
    assert any(v == "gated" for v in s.entitlements.values())
    assert any(v == "live" for v in s.entitlements.values())


# --- market data: honest status, no fake fallback for gated microstructure ---
def test_l2_depth_blocked_when_gated():
    r = md.get_level2_order_book("CRWD", webull_text=GATED)
    assert r.status == "entitlement_blocked"
    assert r.data is None


def test_footprint_blocked_when_gated():
    assert md.get_stock_footprint("CRWD", webull_text=GATED).status == "entitlement_blocked"


def test_snapshot_fallback_labeled(monkeypatch):
    monkeypatch.setattr(md, "_yf_last_price", lambda s: (123.45, "EOD"))
    r = md.get_stock_snapshot("CRWD", webull_text=GATED)
    assert r.status == "delayed" and r.source == "yfinance" and r.data["price"] == 123.45
    assert any("gated" in c for c in r.caveats)


def test_snapshot_realtime_when_webull_text_present(monkeypatch):
    monkeypatch.setattr("webull_adapter.snapshot_price", lambda t: 700.0)
    r = md.get_stock_snapshot("CRWD", webull_text="Last Price: 700.00")
    assert r.status == "realtime" and r.source == "webull"


# --- research parsers ---
def test_parse_analyst_rating_and_consensus():
    d = wri.parse_analyst_rating(RATING)
    assert d["total"] == 54 and d["strong_buy"] == 31 and d["sell"] == 0
    assert 80 <= d["consensus_score"] <= 95   # strongly bullish skew


def test_parse_target_and_upside():
    rb = wri.research_bundle("CRWD", rating_text=RATING, target_text=TARGET,
                             last_price=682.8, with_insider=False)
    assert rb.target["mean"] == 712.37
    assert rb.upside_to_mean == pytest.approx(4.3, abs=0.2)


def test_parse_movers_and_pump_filter():
    movers = wri.parse_movers(MOVERS)
    syms = {m["symbol"] for m in movers}
    assert {"ADTX", "NVDA"} <= syms
    kept, rej = wri.filter_movers(movers)
    assert any(m["symbol"] == "NVDA" for m in kept)
    assert any(m["symbol"] == "ADTX" for m in rej)   # sub-$5 pump rejected


def test_news_never_fabricates():
    n = wri.news("CRWD")
    assert n["status"] == "desktop_only" and n["headlines"] == []


# --- technical indicators ---
def test_indicators_compute_and_bounded():
    snap = ti.technical_snapshot(_synth_df(), "TEST", "synthetic")
    assert 0 <= snap.indicators["rsi14"] <= 100
    assert snap.indicators["sma20"] is not None
    assert snap.trend_state in ("strong_uptrend", "uptrend", "mixed", "downtrend")


def test_indicators_do_not_fabricate_short_data():
    snap = ti.technical_snapshot(_synth_df(n=20), "TEST")
    assert snap.indicators == {} and any("insufficient" in c for c in snap.caveats)


def test_sma_matches_manual():
    df = _synth_df()
    snap = ti.technical_snapshot(df, "TEST")
    manual = float(df["Close"].rolling(20).mean().iloc[-1])
    assert snap.indicators["sma20"] == pytest.approx(manual, rel=1e-9)


def test_webull_screener_indicators_present_and_bounded():
    snap = ti.technical_snapshot(_synth_df(), "TEST")
    i = snap.indicators
    for k in ("cci20", "williams_r14", "momentum10", "roc12", "kst", "kst_signal"):
        assert k in i and i[k] is not None
    assert -100 <= i["williams_r14"] <= 0          # Williams %R range
    # CCI matches manual formula
    df = _synth_df()
    man = ti.cci(df).iloc[-1]
    assert i["cci20"] == pytest.approx(float(man), rel=1e-9)


# --- microstructure + execution quality ---
def test_order_book_metrics_and_imbalance():
    bids = [(99.9, 500), (99.8, 800)]
    asks = [(100.0, 300), (100.1, 200)]
    m = l2.order_book_metrics(bids, asks)
    assert m.spread_dollars == pytest.approx(0.1, abs=1e-6)
    assert m.imbalance > 0          # bid-heavy
    assert m.spread_bps > 0


def test_order_book_handles_missing_book():
    m = l2.order_book_metrics(None, None)
    assert m.source == "none" and m.spread_bps is None


def test_exec_score_vetoes_pump_microcap():
    e = l2.execution_quality_score("ADTX", last=0.0127, spread_bps=120,
                                   adv_dollar=1.5e6, freshness="delayed", preview_ok=True)
    assert e.verdict == "avoid" and e.size_multiplier == 0.0 and e.vetoes


def test_exec_score_vetoes_failed_preview():
    e = l2.execution_quality_score("CRWD", last=682, spread_bps=6, adv_dollar=2.6e9,
                                   freshness="delayed", preview_ok=False)
    assert e.verdict == "avoid"


def test_exec_score_clean_largecap_high_but_capped():
    e = l2.execution_quality_score("CRWD", last=682, spread_bps=5, adv_dollar=2.6e9,
                                   freshness="live", preview_ok=True,
                                   book=l2.order_book_metrics([(681.9, 5000)], [(682.0, 5000)]))
    assert 70 <= e.score <= 100 and e.verdict in ("limit_ok", "clean")
    assert e.size_multiplier == 1.0


def test_manual_l2_labeled_non_api():
    m = l2.manual_l2("CRWD", bid=681.9, ask=682.1, bid_size=400, ask_size=500, note="desktop")
    assert m.source == "manual_desktop"
    assert any("MANUAL" in c for c in m.caveats)


# --- SDK provider (read-only, offline) ---
import webull_sdk_provider as sdk

RATING_JSON = {"symbol": "CRWD", "number": "54", "under_perform": "1", "buy": "11",
               "sell": "0", "strong_buy": "31", "hold": "11"}


def test_sdk_parse_rating_json_consensus():
    d = sdk.parse_rating_json(RATING_JSON)
    assert d["total"] == 54 and d["buy"] == 11 and d["strong_buy"] == 31
    assert 80 <= d["consensus_score"] <= 95


def test_sdk_provider_is_read_only():
    # the provider must NOT expose any execution surface
    import inspect
    src = inspect.getsource(sdk)
    assert "trade_client" not in src.lower() and "place_order" not in src.lower()


def test_sdk_graceful_when_client_unavailable(monkeypatch):
    monkeypatch.setattr(sdk, "_data_client", lambda: (None, "no creds"))
    r = sdk.analyst_rating("CRWD")
    assert r.ok is False and r.status == "unavailable"


def test_sdk_snapshot_graceful_on_error(monkeypatch):
    # Advanced Quotes is live now; but if a call errors (lapse / bad symbol),
    # the provider must degrade gracefully, never fabricate.
    class _MD:
        def get_snapshot(self, *a, **k): raise RuntimeError("ServerException")
    class _DC:
        market_data = _MD()
    monkeypatch.setattr(sdk, "_data_client", lambda: (_DC(), None))
    r = sdk.snapshot("CRWD")
    assert r.ok is False and r.data is None
