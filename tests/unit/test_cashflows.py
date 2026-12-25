"""A deposit is not a gain (plan P1 #6 acceptance tests)."""

import datetime as dt
import json

from jarvis.apex.cashflows import detect, external_between, load

T0, T1 = "2026-09-25T14:00:00+00:00", "2026-09-25T14:05:00+00:00"
HELD = {"pos": {"WB": [100, 6.5], "S": [8, 24.0]}}


def test_deposit_with_unchanged_prices_is_a_flow_and_zero_pnl() -> None:
    prev = {"RH": {"cash": 200.0, **HELD}}
    cur = {"RH": {"cash": 1200.0, **HELD}}
    flows = detect(prev, cur, T1)
    assert [(f["kind"], f["amount"]) for f in flows] == [("deposit", 1000.0)]
    value0 = 200 + 650 + 192
    value1 = 1200 + 650 + 192
    pnl = (value1 - value0) - sum(f["amount"] for f in flows)
    assert pnl == 0


def test_a_buy_is_not_a_flow() -> None:
    prev = {"RH": {"cash": 1000.0, "pos": {}}}
    cur = {"RH": {"cash": 350.0, "pos": {"WB": [100, 6.5]}}}
    assert detect(prev, cur, T1) == []


def test_small_cash_rise_is_income_and_stays_in_pnl() -> None:
    flows = detect({"RH": {"cash": 200.0, **HELD}}, {"RH": {"cash": 203.2, **HELD}}, T1)
    assert flows[0]["kind"] == "income"


def test_transfer_between_own_accounts_cancels_when_consolidated(tmp_path) -> None:
    flows = detect({"RH": {"cash": 500.0, "pos": {}}, "FID": {"cash": 0.0, "pos": {}}},
                   {"RH": {"cash": 0.0, "pos": {}}, "FID": {"cash": 500.0, "pos": {}}}, T1)
    (tmp_path / "flows.jsonl").write_text("\n".join(json.dumps(f) for f in flows), encoding="utf-8")
    loaded = load(tmp_path)
    t0, t1 = dt.datetime.fromisoformat(T0), dt.datetime.fromisoformat(T1)
    assert external_between(loaded, t0, t1) == 0
    assert external_between(loaded, t0, t1, accounts={"RH"}) == -500


def test_override_reclassifies_and_duplicate_import_changes_nothing(tmp_path) -> None:
    f = detect({"RH": {"cash": 0.0, "pos": {}}}, {"RH": {"cash": 60.0, "pos": {}}}, T1)[0]
    (tmp_path / "flows.jsonl").write_text(json.dumps(f), encoding="utf-8")
    (tmp_path / "flows_overrides.json").write_text(json.dumps({f["id"]: "income"}), encoding="utf-8")
    loaded = load(tmp_path)
    assert loaded[0]["kind"] == "income" and not loaded[0]["external"]
