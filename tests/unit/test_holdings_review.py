"""Holdings review: facts and prompts from evidence, nothing invented, nothing ordered."""

from __future__ import annotations

from jarvis.portfolio.holdings_review import review, to_markdown
from jarvis.research import dcf, note
from jarvis.research.crosscheck import Check, CrossCheck
from jarvis.research.valuation_run import ValuationRun

S = dcf.Sourced

REPORT = {
    "as_of": "2026-11-29", "total_value": 3000.0, "cash": 500.0,
    "holdings": [
        {"symbol": "NVDA", "value": 300.0, "weight": 0.107, "risk_share": 0.291,
         "risk_ratio": 2.03, "beta": 2.75, "volatility": 0.65, "correlation": 0.72, "analysed": True},
        {"symbol": "VOO", "value": 900.0, "weight": 0.335, "risk_share": 0.255,
         "risk_ratio": 0.6, "beta": 0.98, "volatility": 0.17, "correlation": 1.0, "analysed": True},
        {"symbol": "ANT", "value": 200.0, "weight": 0.065, "analysed": False,
         "exclusion": "only 5 daily returns (< 60)"},
    ],
}


def _inputs(cagr=0.319):
    return dcf.DcfInputs(
        symbol="NVDA", company="NVIDIA", currency="USD", price=S(150.49, "p"),
        shares=S(24.3e9, "s"), revenue_ttm=S(2.6e11, "TTM to 2026-07-26 = x"),
        net_income_ttm=S(1.4e11, "n"), ocf_ttm=S(1.3e11, "o"), capex_ttm=S(3e9, "c"),
        debt=S(3.3e10, "d"), cash=S(5.6e10, "c"), balance_date=None, revenue_cagr=S(cagr, "g"))


def _valuation(implied, cagr=0.319):
    run = ValuationRun(symbol="NVDA", inputs=_inputs(cagr), beta=S(2.03, "b"), rf=S(0.0485, "r"),
                       erp=0.05, discount=S(0.15, "d"))
    run.implied_growth = implied
    run.comps = [dcf.multiples(run.inputs)]
    return run


def _cross(*statuses):
    cc = CrossCheck("NVDA", "NVIDIA", "USD")
    cc.checks = [Check(f"m{i}", "FY 2026-01-25", 1.0, 1.0, s) for i, s in enumerate(statuses)]
    return cc


def run(implied=0.379, cagr=0.319, statuses=("AGREE",) * 5):
    return review(REPORT, crosscheck=lambda s: _cross(*statuses),
                  valuation=lambda s: _valuation(implied, cagr),
                  is_fund=lambda s: "DIVERSIFIED" if s == "VOO" else None)


def by_symbol(reviews):
    return {r.symbol: r for r in reviews}


def test_risk_ratio_above_the_line_raises_a_prompt_not_a_verdict():
    nvda = by_symbol(run()[0])["NVDA"]
    assert any("2.0x the risk of its weight" in p for p in nvda.prompts)
    text = " ".join(nvda.prompts + nvda.facts).lower()
    assert "sell" not in text and "buy" not in text and "trim" not in text


def test_growth_gap_prompts_only_past_the_threshold():
    assert not any("growth well above" in p for p in by_symbol(run(0.379, 0.319)[0])["NVDA"].prompts)
    assert any("growth well above" in p for p in by_symbol(run(0.755, 0.108)[0])["NVDA"].prompts)


def test_disagreement_becomes_a_prompt_and_an_unchecked_item():
    nvda = by_symbol(run(statuses=("AGREE", "DISAGREE"))[0])["NVDA"]
    assert any("disagrees" in p for p in nvda.prompts)
    assert nvda.unchecked


def test_funds_and_unestimated_holdings_say_what_was_not_done():
    r = by_symbol(run()[0])
    assert "a fund: no company filings to check or value" in r["VOO"].facts
    assert any("only 5 daily returns" in u for u in r["ANT"].unchecked)


def test_the_review_markdown_passes_its_own_fabrication_check():
    reviews, evidence = run(0.755, 0.108, ("AGREE", "DISAGREE"))
    text = to_markdown(reviews, "x.evidence.json", account="****0001", as_of="2026-11-29",
                       total=3000.0)
    findings, checked, _ = note.check(text, evidence)
    assert checked > 5 and findings == [], findings
    assert "not a recommendation" in text
