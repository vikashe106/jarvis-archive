"""Fidelity positions export parsing, and account-number masking."""

from __future__ import annotations

from jarvis.apex.real_book import parse_fidelity_csv

SAMPLE = '''Account Number,Account Name,Symbol,Description,Quantity,Last Price,Last Price Change,Current Value,Today's Gain/Loss Dollar,Today's Gain/Loss Percent,Total Gain/Loss Dollar,Total Gain/Loss Percent,Percent Of Account,Cost Basis Total,Average Cost Basis,Type
Z12345678,Individual,SPAXX**,HELD IN MONEY MARKET,,,,"$1,250.40",,,,,12.5%,,,Cash,
Z12345678,Individual,VTI,VANGUARD TOTAL STOCK MARKET ETF,10,$300.00,+$1.20,"$3,000.00",+$12.00,+0.40%,+$500.00,+20.00%,30%,"$2,500.00",$250.00,Cash,
Z12345678,Individual,AAPL,APPLE INC,5.5,$200.00,-$1.00,"$1,100.00",-$5.50,-0.50%,--,--,11%,--,--,Cash,
X87654321,ROTH IRA,FXAIX,FIDELITY 500 INDEX FUND,2.123,$210.00,+$0.50,$445.83,,,,,100%,$400.00,$188.41,Cash,

"The data and information in this spreadsheet is provided to you solely for your use and is not for distribution."
"Date downloaded Sep-23-2026 5:30 p.m ET"
'''


def test_parses_accounts_holdings_and_cash() -> None:
    accounts = {a.name: a for a in parse_fidelity_csv(SAMPLE, as_of="2026-09-23")}
    assert set(accounts) == {"Individual", "ROTH IRA"}
    ind = accounts["Individual"]
    assert ind.cash == 1250.40
    assert [(h.symbol, h.quantity) for h in ind.holdings] == [("VTI", 10.0), ("AAPL", 5.5)]
    vti, aapl = ind.holdings
    assert vti.avg_cost == 250.0 and vti.last_price == 300.0
    assert aapl.avg_cost is None  # "--" is missing, not zero
    assert ind.reported_value == 1250.40 + 3000.0 + 1100.0
    assert accounts["ROTH IRA"].holdings[0].quantity == 2.123


def test_account_numbers_are_masked() -> None:
    for a in parse_fidelity_csv(SAMPLE):
        assert a.number.startswith("****") and len(a.number) == 8
        assert "12345678" not in a.number and "87654321" not in a.number


def test_footer_and_junk_are_ignored() -> None:
    assert parse_fidelity_csv("no table here") == []
    assert len(parse_fidelity_csv(SAMPLE)) == 2


def test_sentence_case_headers_from_newer_exports() -> None:
    lower = SAMPLE.replace("Account Number", "Account number").replace(
        "Current Value", "Current value").replace("Average Cost Basis", "Average cost basis").replace(
        "Last Price,", "Last price,").replace("Account Name", "Account name")
    accounts = {a.name: a for a in parse_fidelity_csv(lower)}
    assert set(accounts) == {"Individual", "ROTH IRA"}
    assert accounts["Individual"].holdings[0].avg_cost == 250.0
