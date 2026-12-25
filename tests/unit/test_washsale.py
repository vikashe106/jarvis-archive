import datetime as dt

from jarvis.apex.washsale import Trade, check_position, realized_flags

T = dt.date(2026, 12, 29)


def test_roth_purchase_within_30_days_blocks_and_is_permanent() -> None:
    trades = [Trade("Fidelity Roth", "TQQQ", "buy", T - dt.timedelta(days=10), 5, 30.0)]
    out = check_position("TQQQ", "Robinhood ••••0002", -120.0, trades, T, [], ["Fidelity Roth"])
    assert out["status"] == "window open" and "permanently" in out["detail"]


def test_missing_history_never_reads_as_clear() -> None:
    out = check_position("WB", "Robinhood ••••0002", -50.0, [], T, ["Fidelity Roth"], ["Fidelity Roth"])
    assert out["status"] == "cannot confirm"


def test_clear_only_with_full_coverage_and_crosses_year_end() -> None:
    out = check_position("WB", "Robinhood ••••0002", -50.0,
                         [Trade("RH", "WB", "buy", T - dt.timedelta(days=45), 1, 6.0)], T, [], [])
    assert out["status"] == "clear today" and "2027-01-29" in out["detail"]


def test_gain_is_not_a_wash_sale_question() -> None:
    assert check_position("VOO", "RH", 12.0, [], T, ["x"], [])["status"] == "no loss"


def test_realized_sale_with_nearby_repurchase_is_flagged() -> None:
    trades = [Trade("RH", "PLTR", "sell", T - dt.timedelta(days=5), 2, 20.0),
              Trade("RH", "PLTR", "buy", T - dt.timedelta(days=2), 2, 19.0)]
    assert realized_flags(trades, T)[0]["symbol"] == "PLTR"


def test_a_roth_position_itself_is_tax_sheltered() -> None:
    out = check_position("TQQQ", "Fidelity Roth", -1000.0, [], T, ["Fidelity Roth"], ["Fidelity Roth"])
    assert out["status"] == "tax-sheltered"
