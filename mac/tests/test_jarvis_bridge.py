"""The Mac tools' bridge to the JARVIS data layer: overlay only on live calls,
and every overlaid field says where it came from."""

from __future__ import annotations

import jarvis_bridge
import valuation as val

INFO = {"currentPrice": 100.0, "marketCap": 5e9, "freeCashflow": 1e8, "totalDebt": 2e8,
        "totalCash": 1e8, "sharesOutstanding": 5e7, "beta": 1.1, "trailingPE": 20.0,
        "profitMargins": 0.1}


def test_explicit_info_is_never_overlaid(monkeypatch):
    called = []
    monkeypatch.setattr(jarvis_bridge, "sec_overlay", lambda t: called.append(t) or {})
    f = val.fetch_fundamentals("TST", info=INFO)
    assert called == [] and f.fcf == 1e8 and f.sources is None


def test_overlay_replaces_sourced_fields_and_labels_the_rest(monkeypatch):
    overlay = {"fcf": (2.6e9, "SEC: operating cash flow less capex"),
               "price": (122.65, "JARVIS bar store close 2026-11-27"),
               "beta": (1.46, "JARVIS 104 weekly returns")}
    monkeypatch.setattr(jarvis_bridge, "sec_overlay", lambda t: overlay)
    f = val.fetch_fundamentals("TST", info=INFO)  # build, then overlay as a live call would
    f = val._apply_overlay(f)
    assert f.fcf == 2.6e9 and f.price == 122.65 and f.beta == 1.46
    assert f.sources["fcf"].startswith("SEC")
    assert f.sources["trailing_pe"].startswith("yfinance")
    text = val.format_fundamentals(f)
    assert "Sourced (SEC filings / JARVIS bar store): beta, fcf, price" in text
    assert "yfinance only (unofficial, uncited): trailing_pe" in text


def test_a_realtime_webull_price_is_kept_over_a_close(monkeypatch):
    monkeypatch.setattr(jarvis_bridge, "sec_overlay",
                        lambda t: {"price": (122.65, "JARVIS bar store close")})
    f = val.fetch_fundamentals("TST", info=INFO)
    f.price, f.price_freshness = 125.0, "real-time (webull)"
    f = val._apply_overlay(f)
    assert f.price == 125.0 and "price" not in (f.sources or {})


def test_no_overlay_leaves_yfinance_values_but_labels_them(monkeypatch):
    monkeypatch.setattr(jarvis_bridge, "sec_overlay", lambda t: None)
    f = val._apply_overlay(val.fetch_fundamentals("TST", info=INFO))
    assert f.fcf == 1e8 and f.sources["trailing_pe"].startswith("yfinance")


def test_price_chain_tries_jarvis_first():
    import price_source as ps
    assert ps.BACKENDS[0][0] == "jarvis"


def _book(tmp_path, written, accounts):
    import json
    path = tmp_path / "book.json"
    rows = [{"as_of": written, "reported_value": a["total_value"], **a} for a in accounts]
    path.write_text(json.dumps({"written": written, "accounts": rows}), encoding="utf-8")
    return path


ACCTS = [
    {"broker": "Robinhood", "number": "****0001", "total_value": 3000.0,
     "positions": [{"symbol": "NVDA", "quantity": 5.0, "average_cost": 100.0, "price": 120.0},
                   {"symbol": "ANT", "quantity": 5.0, "average_cost": None, "price": 50.0}]},
    {"broker": "Fidelity", "number": "****0004", "total_value": 2500.0,
     "positions": [{"symbol": "TQQQ", "quantity": 10.0, "average_cost": None, "price": 50.0}]},
]


def test_real_book_is_robinhood_only_by_default(tmp_path):
    import datetime as dt
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    b = jarvis_bridge.real_book(path=_book(tmp_path, now, ACCTS))
    assert b["bankroll"] == 3000.0
    assert [p["ticker"] for p in b["positions"]] == ["NVDA", "ANT"]
    assert "****0001" in b["source"]


def test_stale_or_missing_book_is_none_not_a_guess(tmp_path):
    import datetime as dt
    old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=5)).isoformat()
    assert jarvis_bridge.real_book(path=_book(tmp_path, old, ACCTS)) is None
    assert jarvis_bridge.real_book(path=tmp_path / "absent.json") is None


def test_explicit_state_file_without_identity_is_refused(tmp_path):
    import json
    import trade_proposal as tp
    state = tmp_path / "pnl.json"
    state.write_text(json.dumps({"current_equity": 1234.5}))
    assert tp.live_bankroll(path=state) is None

def test_no_pooling_or_ambiguous_identity(tmp_path):
    import datetime as dt
    import trade_proposal as tp
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    other = {**ACCTS[0], "number": "****0002", "total_value": 500.0}
    assert tp.live_bankroll(path=_book(tmp_path, now, [other, *ACCTS])) == 3000.0
    assert tp.live_bankroll(path=_book(tmp_path, now, [other])) is None
    assert tp.live_bankroll(path=_book(tmp_path, now, [*ACCTS, ACCTS[0]])) is None


def test_refreshing_wrapper_never_refreshes_balance(tmp_path):
    import datetime as dt
    now = dt.datetime.now(dt.timezone.utc)
    for seconds in (-180, 180):
        a = {**ACCTS[0], "as_of": (now + dt.timedelta(seconds=seconds)).isoformat()}
        assert jarvis_bridge.real_book(path=_book(tmp_path, now.isoformat(), [a])) is None
    for amount in (None, 0, -100, 9999, float("nan"), float("inf")):
        a = {**ACCTS[0], "reported_value": amount}
        assert jarvis_bridge.real_book(path=_book(tmp_path, now.isoformat(), [a])) is None
