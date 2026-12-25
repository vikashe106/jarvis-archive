"""The fabrication checker: every number in a note must round from its evidence."""

from __future__ import annotations

import json

import pytest

from jarvis.research import note


def ev(*pairs, sources=None):
    items = [{"key": ("margin" if abs(v) < 1 else "revenue"), "value": v, "unit": ("ratio" if abs(v) < 1 else "$"), "source": (sources or {}).get(i, "test")}
             for i, v in enumerate(pairs)]
    return {"symbol": "TST", "items": items, "not_checked": []}


def unsupported(text, evidence):
    findings, _, _ = note.check(text, evidence)
    return [f.token for f in findings]


# --- what counts as a number


@pytest.mark.parametrize("line,expected", [
    ("revenue of $17.6B", [17.6e9]),
    ("margin 13.4% and growth 22.9%", [0.134, 0.229]),
    ("EV/revenue 3.0x", [3.0]),
    ("price $122.65", [122.65]),
    ("net income $944.0M", [944.0e6]),
    ("2,707,000,000 dollars", [2.707e9]),
])
def test_numbers_are_read_in_natural_units(line, expected):
    assert [t.value for t in note.extract_numbers(line)] == pytest.approx(expected)


@pytest.mark.parametrize("line", [
    "filed 2026-11-09 under accession 0001692819-26-000025",
    "the 10-K and the Q3 10-Q, FRED series DGS10",
    "fiscal 2025 versus 2024",
    "over 10 years, 5 peers, step 1.",
    "see `jarvis note check VST_2026-11-28.md`",
])
def test_dates_ids_years_and_small_counts_are_not_claims(line):
    assert note.extract_numbers(line) == []


# --- the rounding rule


def test_a_correct_rounding_passes():
    assert unsupported("Revenue was $20.2B.\nmargin 13.4%.", ev(20.199e9, 0.13403)) == []


def test_a_number_not_in_evidence_fails():
    assert unsupported("Revenue was $21.0B.", ev(20.199e9)) == ["$21.0B"]


def test_more_precision_than_the_evidence_supports_fails():
    # 13.40% claims a value in [13.395%, 13.405%); evidence 13.37% is not in it.
    assert unsupported("margin 13.40%", ev(0.1337)) == ["13.40%"]
    assert unsupported("margin 13.4%", ev(0.1337)) == []


def test_arithmetic_done_in_prose_fails():
    # 20.2B - 17.6B = 2.6B is true, but it was not computed in code.
    assert unsupported("revenue grew by $2.6B", ev(20.2e9, 17.6e9)) == ["$2.6B"]


def test_sign_inversion_requires_its_own_evidence():
    assert unsupported("net cash of $23.2B", ev(-23.22e9)) == ["$23.2B"]


def test_numbers_inside_sources_are_not_evidence():
    e = ev(0.04, sources={0: "FY 2022 15,631,000,000 -> FY 2025 17,586,000,000"})
    assert unsupported("revenue rose from $15.63B to $17.59B", e) == ["$15.63B", "$17.59B"]


# --- exemptions


def test_marked_lines_are_exempt_and_counted():
    text = "UNVERIFIED: management guides to $25B of revenue.\nASSUMPTION: 6% growth."
    findings, checked, exempt = note.check(text, ev(1.0))
    assert findings == [] and exempt == 2 and checked == 0


def test_comments_and_the_header_are_skipped_but_quotes_are_checked():
    text = ("Evidence: `x.json`\n> rule text with 99.9%\n"
            "<!-- write $77B here -->\nrevenue $1.00")
    assert unsupported(text, ev(1.0)) == ["99.9%"]


def test_line_numbers_survive_multiline_comments():
    text = "<!--\nscratch\n-->\nprice $9.99"
    findings, _, _ = note.check(text, ev(1.0))
    assert findings[0].line == 4


# --- the skeleton passes its own check


def test_generated_skeleton_passes_the_checker():
    evidence = {
        "symbol": "TST", "not_checked": ["comps skipped XYZ: reports in CNY"],
        "items": [
            {"key": "price", "value": 122.65, "unit": "$", "source": "bar store close 2026-11-27"},
            {"key": "revenue_ttm", "value": 20.199e9, "unit": "$", "source": "TTM to 2026-09-30"},
            {"key": "revenue_cagr_3y", "value": 0.04006, "unit": "ratio",
             "source": "FY 2022 15,631,000,000 -> FY 2025 17,586,000,000"},
            {"key": "beta_weekly_2y", "value": 1.458, "unit": "ratio", "source": "104 weekly returns"},
            {"key": "risk_free_10y", "value": 0.0485, "unit": "ratio", "source": "FRED DGS10"},
            {"key": "discount_rate", "value": 0.1214, "unit": "ratio", "source": "CAPM [ASSUMPTION]"},
            {"key": "terminal_growth", "value": 0.025, "unit": "ratio", "source": "ASSUMPTION"},
            {"key": "dcf_years", "value": 10, "unit": "years", "source": "ASSUMPTION"},
            {"key": "implied_growth", "value": 0.229, "unit": "ratio", "source": "reverse DCF"},
            {"key": "comps.TST.ev_revenue", "value": 3.0, "unit": "ratio", "source": "SEC"},
            {"key": "comps.TST.pe", "value": 15.4, "unit": "ratio", "source": "SEC"},
            {"key": "position.weight", "value": 0.0437, "unit": "ratio", "source": "xray"},
        ],
    }
    text = note.skeleton(evidence, "x.evidence.json", title_date="2026-11-28")
    findings, checked, _ = note.check(text, evidence)
    assert checked > 5 and findings == []
    assert "## Thesis" in text and "not a buy or sell instruction" in text
    assert "reports in CNY" in text


def test_evidence_path_is_read_from_the_note():
    assert note.evidence_path_from("# t\n\nEvidence: `VST.evidence.json`\n") == "VST.evidence.json"

@pytest.mark.parametrize("claim", [
    "price $15", "price $25", "price $104", "price 25x", "price $999 and margin UNKNOWN",
    "price $15 and ASSUMPTION: 5%", "> price $123", "price `$123`", "BBB price -$15",
    "FY 2023 price -$15", "price €-15", "price -15%", "price $-15B", "debt -$15",
    "ASSUMPTION: 5% and price $999", "UNKNOWN: 4% | price $999",
    "price $15k", "price $1.2B/yr", "price 1.5e6", "UNVERIFIED: 14%, price $22k",
])
def test_claim_is_scoped(claim):
    e = {"symbol": "AAA", "items": [
        {"key": "price", "value": -15, "unit": "$", "source": "FY 2024, 104 weekly returns"},
        {"key": "comps.BBB.pe", "value": 25, "unit": "ratio", "source": "SEC"}]}
    assert unsupported(claim, e)
    assert unsupported("AAA price $-15", e) == []
    assert unsupported("price \u2212$15", e) == []


@pytest.mark.parametrize("field", [
    "company", "metric", "value", "unit", "currency", "source", "fiscal_period",
    "retrieved_at", "ingested_at", "transformation",
])
def test_generated_claim_binds_evidence_fields(field):
    e = note.build_evidence("AAA", position={"value": 123}, as_of="2026-12-10")
    text = note.skeleton(e, "a.json", title_date="2026-12-10")
    assert unsupported(text, e) == []
    assert unsupported(text.replace("$123.00", "$-123.00"), e)
    assert unsupported(text.replace("AAA", "BBB"), e)
    assert unsupported(text.replace("2026-12-10", "2026-12-09"), e)
    e["items"][0][field] = "changed"
    assert unsupported(text, e)


def test_wrong_position_company_cannot_enter_bundle():
    with pytest.raises(ValueError, match="symbol"):
        note.build_evidence("AAA", position={"symbol": "BBB", "value": 123})


def test_pipeline_cells_are_checked_even_before_any_post_render_edits():
    e = {"symbol": "PIPELINE", "items": [
        {"key": "AAA.weight", "value": .12, "unit": "ratio", "source": "optimizer"},
        {"key": "AAA.risk_share", "value": .23, "unit": "ratio", "source": "optimizer"},
        {"key": "stress.1 month", "value": -.04, "unit": "ratio", "source": "simulation"},
        {"key": "stress.3 months", "value": .05, "unit": "ratio", "source": "simulation"},
    ]}
    text = ("| AAA | 12.0% | 23.0% | ETF | - | - | - | - | - | - | - | - |\n"
            "Hindsight stress: 1 month -4.00%; 3 months +5.00% (UNVERIFIED as a forecast).")
    note.bind_report(e, text, as_of="2026-12-10")
    assert note.check(text, json.loads(json.dumps(e))) == ([], 4, 0)
    for edited in (text.replace("12.0%", "23.0%"), text.replace("AAA", "BBB"),
                   text.replace("-4.00%", "+4.00%"), text.replace("12.0%", "$0.12")):
        note.bind_report(e, edited, as_of="2026-12-10")
        assert unsupported(edited, e)


def test_fiscal_period_currency_and_sec_vendor_binding():
    from jarvis.research.crosscheck import Check, CrossCheck

    cross = CrossCheck("AAA", "Alpha", "EUR", checks=[
        Check("revenue", "FY 2024", 1200, 1300, "DISAGREE", "SEC", "vendor")])
    e = note.build_evidence("AAA", crosscheck=cross, as_of="2026-12-10")
    text = note.skeleton(e, "a.json", title_date="2026-12-10")
    assert "EUR 1,200.00" in text
    assert unsupported(text, json.loads(json.dumps(e))) == []
    for edited in (text.replace("FY 2024", "FY 2025"), text.replace("EUR ", "$"),
                   text.replace("1,200.00", "1,300.00")):
        assert unsupported(edited, e)
