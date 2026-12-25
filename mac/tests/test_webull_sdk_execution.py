"""Safety-invariant tests for webull_sdk_execution.

These lock the execution gate. They must NEVER reach a real order endpoint:
the trade client is monkeypatched / never built on the refusal paths, and the
one 'would-place' path is exercised only with RTH forced True AND a fake client.
"""
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import webull_sdk_execution as ex

ET = ZoneInfo("America/New_York")


# ---- GATE 1: exact phrase ---------------------------------------------------
def test_wrong_phrase_refuses_and_never_places():
    for bad in ["", "confirm webull orders", "CONFIRM WEBULL ORDER",
                " CONFIRM WEBULL ORDERS", "CONFIRM  WEBULL ORDERS"]:
        r = ex.place_basket(bad, dry_run=False, rows=[])
        assert r.refused and not r.placed, f"phrase {bad!r} must be refused"


def test_exact_phrase_required_constant():
    assert ex.CONFIRM_PHRASE == "CONFIRM WEBULL ORDERS"


# ---- GATE 2: RTH only -------------------------------------------------------
def test_market_closed_refuses_live_place(monkeypatch):
    monkeypatch.setattr(ex, "is_rth", lambda *a, **k: False)
    monkeypatch.setattr(ex, "account_balance", lambda: {"cash_balance": "100"})
    monkeypatch.setattr(ex, "live_recheck", lambda rows=None: [])
    r = ex.place_basket(ex.CONFIRM_PHRASE, dry_run=False, rows=[])
    assert r.refused and not r.placed
    assert "CLOSED" in r.reason.upper()


def test_is_rth_weekend_false():
    sat = datetime(2026, 6, 13, 12, 0, tzinfo=ET)   # Saturday noon
    assert ex.is_rth(sat) is False


def test_is_rth_midday_weekday_true():
    wed = datetime(2026, 6, 17, 12, 0, tzinfo=ET)    # Wednesday noon
    assert ex.is_rth(wed) is True


def test_is_rth_premarket_false():
    wed = datetime(2026, 6, 17, 9, 0, tzinfo=ET)     # 09:00 ET, pre-open
    assert ex.is_rth(wed) is False


# ---- GATE 3: dry_run default ------------------------------------------------
def test_dry_run_is_default_and_never_places(monkeypatch):
    monkeypatch.setattr(ex, "is_rth", lambda *a, **k: True)
    monkeypatch.setattr(ex, "account_balance", lambda: {"cash_balance": "100"})
    monkeypatch.setattr(ex, "live_recheck", lambda rows=None: [])
    # default call (no dry_run kwarg) must NOT place
    r = ex.place_basket(ex.CONFIRM_PHRASE, rows=[])
    assert r.dry_run is True and r.placed is False


# ---- GATE 4: do-not-buy clamp ----------------------------------------------
def test_do_not_buy_clamp_skips_gapped_name(monkeypatch):
    monkeypatch.setattr(ex, "_live_last", lambda s: 215.0)        # gapped above DNB
    monkeypatch.setattr(ex, "_instrument", lambda s: ("913257561", True))
    rows = [{"symbol": "NVDA", "entry_do_not_buy_above": "213.3",
             "stop": "200.47", "est_dollars": "30"}]
    chk = ex.live_recheck(rows)[0]
    assert chk.verdict == "SKIP"
    assert any("do-not-buy" in r for r in chk.reasons)


def test_limit_never_exceeds_do_not_buy(monkeypatch):
    monkeypatch.setattr(ex, "_live_last", lambda s: 212.0)
    monkeypatch.setattr(ex, "_instrument", lambda s: ("913257561", True))
    rows = [{"symbol": "NVDA", "entry_do_not_buy_above": "213.3",
             "stop": "200.47", "est_dollars": "30"}]
    chk = ex.live_recheck(rows)[0]
    assert chk.verdict == "GO"
    assert chk.limit <= 213.3


# ---- GATE 5: account pinned to cash ----------------------------------------
def test_account_from_env_not_hardcoded():
    import jarvis_accounts
    assert ex.ACCOUNT_ID == jarvis_accounts.WEBULL_ACCOUNT_ID
    assert "ACCOUNT_ID = \"" not in open(ex.__file__).read()


def test_trade_client_refuses_without_account(monkeypatch):
    monkeypatch.setattr(ex, "ACCOUNT_ID", "")
    tc, reason = ex._trade_client()
    assert tc is None and "WEBULL_ACCOUNT_ID" in reason


# ---- provider stays read-only (no trade client import there) ---------------
def test_provider_does_not_import_trade_client():
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "webull_sdk_provider.py")).read()
    assert "trade_client" not in src
    assert "TradeClient" not in src
