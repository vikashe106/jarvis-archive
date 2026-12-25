"""Tests for paper_broker (isolation + fills + P&L), universe scan, news feed."""
import os, json, inspect, tempfile
import pytest

import paper_broker as pbk
import webull_universe_scan as uni
import news_feed
import paper_trader as ptr


def _broker(tmp):
    return pbk.PaperBroker(starting_cash=10_000.0,
                           state_path=os.path.join(tmp, "a.json"),
                           ledger_path=os.path.join(tmp, "l.csv"))


# --- SAFETY: hard isolation from live execution ---
def test_paper_broker_has_no_live_execution_path():
    src = inspect.getsource(pbk)
    # check actual import/call patterns (not docstring prose). The broker's own
    # sim method .place_order is fine; live execution surfaces must be absent.
    for forbidden in ("import webull.trade", "from webull.trade",
                      "place_stock_order(", "TradeClient(", "mcp__webull"):
        assert forbidden not in src, f"paper_broker must not use {forbidden}"
    # and it must not import the webull SDK at all
    assert "import webull" not in src.replace("import webull_", "")
    assert pbk.ACCOUNT_ID == "PAPER-SIM"
    assert pbk.LIVE_TRADING is False


def test_paper_trader_routes_only_to_paper_broker():
    src = inspect.getsource(ptr)
    assert "paper_broker" in src
    for forbidden in ("webull.trade", "place_stock_order", "TradeClient",
                      "mcp__webull__place"):
        assert forbidden not in src


# --- fills / P&L ---
def test_market_buy_fills_and_debits_cash(tmp_path):
    b = _broker(str(tmp_path))
    f = b.place_order("AAPL", "BUY", 10, order_type="MARKET",
                      price_quote={"bid": 99.9, "ask": 100.1, "last": 100.0})
    assert f.status == "filled" and f.price > 100.0  # ask + slippage
    assert b.cash < 10_000 and b.positions["AAPL"].qty == 10


def test_sell_realizes_pnl(tmp_path):
    b = _broker(str(tmp_path))
    b.slippage_bps = 0.0   # test pure P&L math (slippage covered elsewhere)
    b.place_order("X", "BUY", 10, order_type="MARKET",
                  price_quote={"bid": 100, "ask": 100, "last": 100})
    b.place_order("X", "SELL", 10, order_type="MARKET",
                  price_quote={"bid": 110, "ask": 110, "last": 110})
    assert round(b.realized_pnl, 2) == 100.0
    assert "X" not in b.positions


def test_insufficient_cash_rejected(tmp_path):
    b = _broker(str(tmp_path))
    f = b.place_order("Z", "BUY", 1000, order_type="MARKET",
                      price_quote={"ask": 100, "bid": 100, "last": 100})
    assert f.status == "rejected" and "insufficient" in f.reason


def test_no_shares_to_sell_rejected(tmp_path):
    b = _broker(str(tmp_path))
    f = b.place_order("NOPE", "SELL", 5, order_type="MARKET",
                      price_quote={"bid": 50, "ask": 50, "last": 50})
    assert f.status == "rejected"


def test_limit_not_marketable_is_working(tmp_path):
    b = _broker(str(tmp_path))
    f = b.place_order("Q", "BUY", 1, order_type="LIMIT", limit_price=90,
                      price_quote={"ask": 100, "bid": 99.9, "last": 100})
    assert f.status == "working"  # would rest, not filled


def test_option_multiplier(tmp_path):
    b = _broker(str(tmp_path))
    f = b.place_order("AAPL_C", "BUY", 2, order_type="MARKET", asset_type="option",
                      price_quote={"ask": 3.0, "bid": 2.9, "last": 3.0})
    assert f.status == "filled"
    assert f.notional == pytest.approx(2 * 100 * f.price, rel=1e-6)


def test_state_persists(tmp_path):
    sp = os.path.join(str(tmp_path), "s.json")
    b1 = pbk.PaperBroker(starting_cash=10_000, state_path=sp,
                         ledger_path=os.path.join(str(tmp_path), "l.csv"))
    b1.place_order("AAPL", "BUY", 5, order_type="MARKET",
                   price_quote={"ask": 100, "bid": 100, "last": 100})
    b2 = pbk.PaperBroker(state_path=sp, ledger_path=os.path.join(str(tmp_path), "l2.csv"))
    assert b2.positions.get("AAPL") and b2.positions["AAPL"].qty == 5


# --- universe scan ---
class _Resp:
    def __init__(self, text): self.text = text


def test_universe_parse_and_rank():
    payload = {"data": [
        {"symbol": "NVDA", "price": "205.19", "volume": "112000000",
         "change_ratio": "0.06", "relative_volume_10d": "1.1", "amplitude": "0.05",
         "market_value": "5e12"},
        {"symbol": "ADTX", "price": "0.012", "volume": "1e9", "change_ratio": "-0.02",
         "relative_volume_10d": "3.7", "amplitude": "0.6"}]}
    rows = uni._parse(_Resp(json.dumps(payload)))
    assert {r["symbol"] for r in rows} == {"NVDA", "ADTX"}
    ranked = uni.rank(rows)
    assert ranked and ranked[0]["symbol"] in {"NVDA", "ADTX"}


# --- news feed ---
def test_news_unavailable_without_key(monkeypatch):
    monkeypatch.delenv("ALPHAVANTAGE_API_KEY", raising=False)
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    news_feed._CACHE.clear()
    r = news_feed.get_news("CRWD")
    assert r.status in ("unavailable", "error") and r.items == []


def test_news_av_time_and_age():
    iso = news_feed._av_time("20260614T143000")
    assert iso.startswith("2026-06-14T14:30")
    assert news_feed._age_min("not-a-date") is None
