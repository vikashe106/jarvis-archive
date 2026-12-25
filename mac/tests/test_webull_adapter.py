"""Tests for webull_adapter.py — defensive mapping of Webull MCP shapes to the
canonical daily_state inputs. Pure, no network. Uses synthetic payloads in the
common Webull/OpenAPI field-name variants; validated against live output later."""

import pytest

import webull_adapter as wb
import daily_state as ds


def test_normalize_accounts_handles_variants_and_envelope():
    resp = {"data": {"accounts": [
        {"account_id": "ACC1", "account_type": "CASH", "nickname": "Main"},
        {"accountId": "ACC2", "accountType": "MARGIN"}]}}
    a = wb.normalize_accounts(resp)
    assert [x["id"] for x in a] == ["ACC1", "ACC2"]
    assert a[0]["type"] == "CASH" and a[0]["nickname"] == "Main"


def test_normalize_balance_decimal_strings():
    b = wb.normalize_balance({"data": {"total_asset": "1000.50", "cash_balance": "200.25",
                                       "buying_power": "200.25"}})
    assert b["equity"] == pytest.approx(1000.50) and b["cash"] == pytest.approx(200.25)


def test_normalize_balance_alt_field_names():
    b = wb.normalize_balance({"netLiquidationValue": 500, "availableCash": 50})
    assert b["equity"] == 500.0 and b["cash"] == 50.0


def test_normalize_positions_with_price_and_cost():
    resp = {"data": {"positions": [
        {"symbol": "mrvl", "quantity": "0.050000", "last_price": "110.00",
         "cost_price": "100.00"}]}}
    p = wb.normalize_positions(resp, "ACC1")
    assert len(p) == 1
    assert p[0]["ticker"] == "MRVL" and p[0]["shares"] == pytest.approx(0.050000)
    assert p[0]["price"] == pytest.approx(110.00) and p[0]["cost_basis"] == pytest.approx(100.00)
    assert p[0]["account"] == "ACC1"


def test_normalize_positions_derives_price_from_market_value():
    # no last_price field, but market_value present -> price = value/shares
    p = wb.normalize_positions({"positions": [
        {"ticker": "LRCX", "quantity": "2", "market_value": "300.00", "avg_cost": "140.00"}]})
    assert p[0]["price"] == pytest.approx(300.00 / 2)
    assert p[0]["cost_basis"] == pytest.approx(140.00)


def test_normalize_positions_skips_symbolless_rows():
    p = wb.normalize_positions({"positions": [{"quantity": "5"}, {"symbol": "AAPL", "quantity": "1", "last_price": "200"}]})
    assert [x["ticker"] for x in p] == ["AAPL"]


def test_to_state_inputs_feeds_daily_state():
    accts = wb.normalize_accounts({"accounts": [{"account_id": "A", "nickname": "Sandbox"}]})
    balances = {"A": wb.normalize_balance({"total_asset": "50.00", "cash_balance": "0"})}
    positions = {"A": wb.normalize_positions(
        {"positions": [{"symbol": "FTNT", "quantity": "0.05000", "last_price": "110.00",
                        "cost_price": "100.00"}]}, "A")}
    account_dicts, position_dicts = wb.to_state_inputs(accts, balances, positions)
    state = ds.build_state(account_dicts, position_dicts)        # the canonical contract
    assert state.total_equity == pytest.approx(50.00)
    ftnt = state.positions[0]
    assert ftnt.ticker == "FTNT" and ftnt.unrealized_pct == pytest.approx(110.00 / 100.00 - 1)


def test_normalize_bars_ascending_and_filters_bad():
    resp = {"data": {"bars": [
        {"timestamp": "2026-06-10", "open": "10", "high": "11", "low": "9", "close": "10.5", "volume": "1000"},
        {"timestamp": "2026-06-11", "open": "10.5", "high": "12", "low": "10", "close": "0", "volume": "0"}]}}
    bars = wb.normalize_bars(resp)
    assert len(bars) == 1 and bars[0]["close"] == 10.5         # zero-close row dropped


def test_snapshot_price_variants():
    assert wb.snapshot_price({"data": {"last_price": "110.00"}}) == pytest.approx(110.00)
    assert wb.snapshot_price({"lastDone": "100"}) is None      # unknown key -> None (honest)
    assert wb.snapshot_price({"data": [{"close": "50"}]}) == pytest.approx(50.0)


def test_num_and_unwrap_helpers():
    assert wb._num("1.5") == 1.5 and wb._num("", default=7) == 7 and wb._num(None, 3) == 3
    assert wb._unwrap({"data": {"x": 1}}) == {"x": 1}
    assert wb._unwrap({"x": 1}) == {"x": 1}                    # no envelope -> passthrough


# --------------------------------------------------------------------------- #
# LIVE-MCP TEXT path — captured verbatim from the Webull MCP server 2026-06-14.
# The server returns formatted text under {"result": "..."}, NOT JSON; these
# lock in that contract so the JSON-only era can't silently regress.
# --------------------------------------------------------------------------- #
_LIVE_ACCTS = {"result": "⚠️ Disclaimer: ...\n\n=== Account List ===\n1. ID: TESTACCT00000000000000001  User ID: 1000000000  Number: TESTNUM1  Type: CASH  Class: INDIVIDUAL_CASH  Label: Individual Cash"}
_LIVE_BAL = {"result": "⚠️ Disclaimer: ...\n\n=== Account Balance ===\nCurrency:              USD\nTotal Cash Balance:    100.00\nTotal Market Value:    0.00\nTotal Unrealized P&L:  0.00\nNet Liquidation:       100.00\nDay P&L:               0.00\n\n  --- USD ---\n  Cash Balance:        100.00\n  Settled Cash:        100.00\n  Unsettled Cash:      0.00\n  Market Value:        0.00\n  Buying Power:        0.00\n  Unrealized P&L:      0.00\n  Available Withdrawal:N/A\n  Option Buying Power: 100.00"}
_LIVE_POS_EMPTY = {"result": "⚠️ Disclaimer: ...\n\nNo data available."}


def test_live_text_accounts():
    a = wb.normalize_accounts(_LIVE_ACCTS)
    assert len(a) == 1
    assert a[0]["id"] == "TESTACCT00000000000000001"
    assert a[0]["type"] == "CASH" and a[0]["nickname"] == "Individual Cash"


def test_live_text_balance():
    b = wb.normalize_balance(_LIVE_BAL)
    assert b["equity"] == pytest.approx(100.0)        # Net Liquidation
    assert b["cash"] == pytest.approx(100.0)          # Total Cash Balance
    assert b["buying_power"] == pytest.approx(0.0)     # cash acct, unsettled


def test_live_text_positions_empty():
    assert wb.normalize_positions(_LIVE_POS_EMPTY, "X") == []


def test_live_text_feeds_daily_state():
    accts = wb.normalize_accounts(_LIVE_ACCTS)
    balances = {accts[0]["id"]: wb.normalize_balance(_LIVE_BAL)}
    positions = {accts[0]["id"]: wb.normalize_positions(_LIVE_POS_EMPTY, accts[0]["id"])}
    account_dicts, position_dicts = wb.to_state_inputs(accts, balances, positions)
    state = ds.build_state(account_dicts, position_dicts)
    assert state.total_equity == pytest.approx(100.0) and position_dicts == []
