"""Tests for business_profile, sector_lenses, biotech_pipeline and their wiring
into evaluate_stock. Pure: every network edge is injected or monkeypatched."""

import json
import os
import subprocess
import sys

import pandas as pd
import pytest

import biotech_pipeline as bpl
import business_profile as bp
import evaluate_stock as es
import sector_lenses as sl


def _info(industry, sector="Healthcare", revenue=None, **kw):
    d = {"sector": sector, "industry": industry, "totalRevenue": revenue,
         "longName": kw.pop("longName", "Test Co, Inc.")}
    d.update(kw)
    return d


# --- classification ---------------------------------------------------------- #
@pytest.mark.parametrize("industry,revenue,rd,expected", [
    ("Biotechnology", None, 3e8, "clinical_biotech"),           # pre-revenue
    ("Biotechnology", 2.5e7, 2.8e8, "clinical_biotech"),        # CRSP-like
    ("Biotechnology", 2.5e9, 3.1e9, "clinical_biotech"),        # MRNA-like, R&D 124%
    ("Drug Manufacturers - General", 8.6e10, 1.3e10, "pharma"),  # LLY-like, 15%
    ("Drug Manufacturers - Specialty & Generic", 2.9e9, 1.5e8, "general"),  # HIMS-like, 5%
    ("Biotechnology", 1e9, None, "pharma"),                      # R&D unknown
])
def test_drug_companies_classified_by_rd_intensity(industry, revenue, rd, expected):
    p = bp.classify("X", _info(industry, revenue=revenue), rd)
    assert p.archetype == expected


@pytest.mark.parametrize("sector,industry,expected", [
    ("Financial Services", "Banks - Regional", "bank"),
    ("Financial Services", "Banks - Diversified", "bank"),
    ("Financial Services", "Insurance - Life", "insurer"),
    ("Real Estate", "REIT - Mortgage", "mortgage_reit"),
    ("Real Estate", "REIT - Industrial", "equity_reit"),
    ("Financial Services", "Capital Markets", "balance_sheet_financial"),
    ("Financial Services", "Asset Management", "general"),
    ("Healthcare", "Healthcare Plans", "general"),
    ("Technology", "Semiconductors", "semiconductor"),
    ("Technology", "Semiconductor Equipment & Materials", "semiconductor"),
    ("Technology", "Software - Application", "software"),
    ("Technology", "Software - Infrastructure", "software"),
    ("Technology", "Consumer Electronics", "general"),
])
def test_industry_routing(sector, industry, expected):
    assert bp.classify("X", _info(industry, sector=sector)).archetype == expected


def test_unclassified_is_general_with_gap():
    p = bp.classify("SPY", {})
    assert p.archetype == "general" and p.data_gaps


def test_rd_unknown_is_flagged_as_gap():
    p = bp.classify("X", _info("Biotechnology", revenue=1e9), None)
    assert any("R&D" in g for g in p.data_gaps)


def test_dcf_suppressed_only_where_invalid():
    for arche in ("clinical_biotech", "bank", "insurer", "mortgage_reit",
                  "balance_sheet_financial", "equity_reit"):
        assert bp.BusinessProfile("X", arche).suppresses("fcf_dcf")
    for arche in ("pharma", "general", "software", "semiconductor"):
        assert not bp.BusinessProfile("X", arche).suppresses("fcf_dcf")


def test_format_profile_names_what_was_switched_off():
    txt = bp.format_profile(bp.classify("JPM", _info("Banks - Diversified",
                                                     sector="Financial Services")))
    assert "bank" in txt and "switched off: fcf_dcf" in txt


# --- lens selection ---------------------------------------------------------- #
def _names(arche):
    run, skip = sl.select(bp.BusinessProfile("X", arche))
    return {ln.name for ln in run}, {ln.name for ln in skip}


def test_pipeline_lens_only_for_drug_developers():
    assert "pipeline" in _names("clinical_biotech")[0]
    assert "pipeline" in _names("pharma")[0]
    for arche in ("general", "bank", "equity_reit", "insurer"):
        assert "pipeline" not in _names(arche)[0]


def test_book_value_and_ffo_routing():
    for arche in ("bank", "insurer", "mortgage_reit", "balance_sheet_financial"):
        assert _names(arche)[0] == {"book_value"}
    assert _names("equity_reit")[0] == {"reit_ffo"}
    assert _names("software")[0] == {"software"}
    assert _names("semiconductor")[0] == {"semi_cycle"}
    assert _names("general")[0] == set()


def test_hims_like_company_gets_no_rd_analysis():
    p = bp.classify("HIMS", _info("Drug Manufacturers - Specialty & Generic",
                                  revenue=2.9e9), 1.5e8)
    res = sl.run_lenses(p)
    assert res["ran"] == []
    assert "not applicable to general" in res["lines"][-1]


def test_failing_lens_reports_and_does_not_raise(monkeypatch):
    def boom(profile, **ctx):
        raise RuntimeError("kaput")
    lenses = (sl.Lens("x", "Broken", frozenset({"bank"}), boom),)
    monkeypatch.setattr(sl, "LENSES", lenses)
    res = sl.run_lenses(bp.BusinessProfile("X", "bank"))
    assert "failed" in res["lines"][0] and "kaput" in res["lines"][0]


# --- book value vs ROE ------------------------------------------------------- #
def test_book_value_math_matches_gordon_and_inverts():
    m = sl.book_value_math(pb=2.0, roe=0.15, coe=0.10, payout=0.5)
    assert m["g"] == pytest.approx(0.04)                         # capped
    assert m["justified_pb"] == pytest.approx((0.15 - 0.04) / (0.10 - 0.04))
    back = sl.book_value_math(pb=2.0, roe=m["implied_roe"], coe=0.10, payout=0.5)
    assert back["justified_pb"] == pytest.approx(2.0)            # implied ROE justifies P/B


def test_book_value_growth_never_negative_and_undefined_when_g_exceeds_coe():
    assert sl.book_value_math(1.0, -0.05, 0.10, 0.3)["g"] == 0.0
    assert sl.book_value_math(1.0, 0.20, 0.03, 0.0)["justified_pb"] is None


def test_book_value_lens_reads_and_handles_percent_yield():
    p = bp.classify("NLY", _info("REIT - Mortgage", sector="Real Estate",
                                 priceToBook=0.96, returnOnEquity=0.07, beta=1.3,
                                 payoutRatio=2.0, dividendYield=17.4))
    out = sl._book_value(p, rf=0.04)
    txt = "\n".join(out["lines"])
    assert "below cost of equity" in txt
    assert "dividend yield 17.4%" in txt and "paying out more than it earns" in txt
    assert "GAAP earnings are noisy" in txt                   # archetype-specific gap


def test_book_value_lens_unavailable_without_inputs():
    out = sl._book_value(bp.classify("X", _info("Banks - Regional")), rf=0.04)
    assert out["available"] is False and "missing" in out["lines"][0]


# --- REIT FFO ---------------------------------------------------------------- #
def _cashflow(**rows):
    return pd.DataFrame({pd.Timestamp("2025-12-31"): rows}).astype(float)


def test_ffo_proxy_removes_sale_gains():
    assert sl.ffo_proxy(1.0, 2.5, -0.1) == pytest.approx(3.4)
    assert sl.ffo_proxy(1.0, 2.5, None) == pytest.approx(3.5)


def test_reit_lens_from_injected_cashflow():
    cf = _cashflow(**{"Net Income From Continuing Operations": 1.07e9,
                      "Depreciation And Amortization": 2.52e9,
                      "Operating Gains Losses": -0.14e9,
                      "Common Stock Dividend Paid": -2.92e9})
    p = bp.classify("O", _info("REIT - Retail", sector="Real Estate", marketCap=5.6e10,
                               totalDebt=3.2e10, ebitda=5.5e9))
    out = sl._reit_ffo(p, cashflow=cf)
    txt = "\n".join(out["lines"])
    assert out["synth"]["p_ffo"] == pytest.approx(5.6e10 / 3.45e9, abs=0.1)
    assert "dividends 85% of FFO proxy" in txt
    assert "understates" in txt


def test_reit_lens_flags_uncovered_dividend():
    cf = _cashflow(**{"Net Income": 1e8, "Depreciation And Amortization": 1e8,
                      "Cash Dividends Paid": -3e8})
    out = sl._reit_ffo(bp.BusinessProfile("X", "equity_reit"), cashflow=cf)
    assert any("not covered" in ln for ln in out["lines"])


# --- biotech pipeline: parsing ----------------------------------------------- #
def test_core_name_and_aliases():
    assert bpl.core_name("Eli Lilly and Company") == "Eli Lilly"
    assert bpl.core_name("Beam Therapeutics Inc.") == "Beam Therapeutics"
    assert bpl.core_name("CRISPR Therapeutics AG") == "CRISPR Therapeutics"
    assert bpl.sponsor_candidates("MRNA", "Moderna, Inc.")[0] == "ModernaTX"


def test_codes_skip_disease_and_target_tokens():
    keys = [k for k, _ in bpl._codes("anti-CD19 CAR-T BEAM-201 for COVID-19")]
    assert keys == ["BEAM201"]


def _study(nct, phases, interventions, mesh=(), lead="Acme Bio Inc.", cls="INDUSTRY",
           stype="INTERVENTIONAL"):
    return {"protocolSection": {
        "identificationModule": {"nctId": nct},
        "sponsorCollaboratorsModule": {"leadSponsor": {"name": lead, "class": cls}},
        "designModule": {"studyType": stype, "phases": list(phases)},
        "armsInterventionsModule": {"interventions": [
            {"type": t, "name": n} for t, n in interventions]}},
        "derivedSection": {"conditionBrowseModule": {
            "meshes": [{"term": m} for m in mesh], "ancestors": []}}}


def test_build_programs_normalises_codes_phases_and_areas():
    studies = [
        _study("1", ["PHASE1", "PHASE2"], [("DRUG", "ACM-101"), ("DRUG", "Placebo")],
               ["Neoplasms"]),
        _study("2", ["PHASE3"], [("DRUG", "ACM101 + pembrolizumab")], ["Neoplasms"]),
        _study("3", ["PHASE1"], [("BIOLOGICAL", "ACM-205")], ["Virus Diseases"]),
        _study("4", ["PHASE4"], [("DRUG", "ACM-999")]),                 # approved: skip
        _study("5", [], [("DRUG", "ACM-300")], stype="OBSERVATIONAL"),  # skip
    ]
    progs = {p.pid: p for p in bpl.build_programs(studies)}
    assert set(progs) == {"ACM101", "ACM205"}
    assert progs["ACM101"].phase == 3 and progs["ACM101"].n_trials == 2
    assert progs["ACM101"].area == "oncology" and progs["ACM205"].area == "infectious"
    assert progs["ACM101"].pos == bpl.PHASE_POS[3]
    assert bpl.build_programs(studies)[0].pid == "ACM101"             # lead = most advanced


def test_phase_1_2_trial_counts_as_phase_1():
    assert bpl._phase({"studyType": "INTERVENTIONAL", "phases": ["PHASE1", "PHASE2"]}) == 1


def test_fetch_trials_keeps_only_matching_industry_sponsor():
    def http(params):
        return {"studies": [_study("1", ["PHASE2"], [("DRUG", "ACM-1")], lead="Acme Bio Inc."),
                            _study("2", ["PHASE2"], [("DRUG", "X")], lead="Some Hospital",
                                   cls="OTHER")]}
    name, studies, trunc = bpl.fetch_trials(["Acme Bio"], http=http)
    assert name == "Acme Bio Inc." and len(studies) == 1 and not trunc


def test_analyze_reports_missing_pipeline_honestly():
    p = bp.classify("ZZZ", _info("Biotechnology", longName="Nobody Bio Inc."), None)
    out = bpl.analyze(p, http=lambda params: {"studies": []})
    assert out["available"] is False and "SPONSOR_ALIASES" in out["lines"][0]


# --- biotech pipeline: the DORADO math --------------------------------------- #
def _progs(spec):
    return [bpl.Program(f"P{i}", f"P{i}", ph, area, pos=bpl.PHASE_POS[ph])
            for i, (ph, area) in enumerate(spec)]


def test_independent_limit_matches_closed_form():
    progs = _progs([(3, "onc"), (2, "onc"), (1, "neuro")])
    r = bpl.pipeline_math(progs, rho_w=0.0, rho_a=0.0)
    assert r.p_any_correlated == pytest.approx(r.p_any_independent, abs=1e-4)


def test_correlation_reduces_diversification_not_expected_approvals():
    progs = _progs([(1, "onc")] * 8)
    lo = bpl.pipeline_math(progs, rho_w=0.1, rho_a=0.05)
    hi = bpl.pipeline_math(progs, rho_w=0.6, rho_a=0.1)
    assert lo.expected_approvals == pytest.approx(hi.expected_approvals)
    assert hi.p_any_correlated < lo.p_any_correlated < lo.p_any_independent
    assert hi.effective_shots < lo.effective_shots < 8


def test_lead_readout_moves_the_rest_of_the_pipeline():
    progs = _progs([(3, "onc"), (2, "onc"), (1, "onc"), (2, "neuro")])
    r = bpl.pipeline_math(progs)
    rest = r.expected_approvals - r.lead.pos
    assert r.lead_failure_rest < rest < r.lead_success_rest
    assert r.lead_area_pos_after_fail < r.lead_area_pos_before
    # law of total expectation: the two branches average back to the prior
    p = r.lead.pos
    assert p * r.lead_success_rest + (1 - p) * r.lead_failure_rest == pytest.approx(rest, rel=1e-3)


def test_format_pipeline_states_assumptions_and_market_yardstick():
    progs = _progs([(3, "onc"), (1, "onc")])
    r = bpl.pipeline_math(progs)
    r.sponsor, r.n_trials = "Acme", 3
    prof = bp.BusinessProfile("ACM", "clinical_biotech")
    lines = bpl.format_pipeline(r, prof, {"marketCap": 2e9, "totalCash": 5e8,
                                          "totalDebt": 0, "freeCashflow": -3e8})
    txt = "\n".join(lines)
    assert "per expected approval" in txt and "not a valuation" in txt
    assert "cash runway: ~20 months" in txt and "dilution risk" in txt
    assert "BIO/Informa" in txt and "heuristic" in txt


def test_bad_correlation_rejected():
    with pytest.raises(ValueError):
        bpl.pipeline_math(_progs([(1, "a")]), rho_w=0.1, rho_a=0.3)


# --- evaluate_stock wiring --------------------------------------------------- #
def _stub_stack(monkeypatch, profile, lens_lines=("  LENS RAN",)):
    import swing_scanner, valuation, dcf, earnings_revision_engine, insider_signal
    calls = {"dcf": 0}

    def fake_dcf(f):
        calls["dcf"] += 1
        return {"risk_level": "moderate", "size_cap": 1.0}
    monkeypatch.setattr(swing_scanner, "scan", lambda **k: ("__error__", "offline"))
    monkeypatch.setattr(valuation, "fetch_fundamentals", lambda *a, **k: object())
    monkeypatch.setattr(valuation, "format_fundamentals", lambda f: "  FUNDAMENTALS stub")
    monkeypatch.setattr(dcf, "valuation_risk_report", fake_dcf)
    monkeypatch.setattr(dcf, "format_valuation_risk", lambda vr: "  DCF RAN")
    monkeypatch.setattr(earnings_revision_engine, "analyze", lambda *a, **k: None)
    monkeypatch.setattr(insider_signal, "analyze", lambda *a, **k: None)
    monkeypatch.setattr(bp, "fetch_profile", lambda t: profile)
    monkeypatch.setattr(sl, "run_lenses", lambda p, **k: {
        "lines": list(lens_lines), "synth": {"book_value_read": "fair"}, "ran": ["x"]})
    return calls


def test_evaluate_skips_dcf_for_bank_and_runs_lens(monkeypatch):
    calls = _stub_stack(monkeypatch, bp.BusinessProfile("JPM", "bank"))
    out = es.evaluate("JPM")
    txt = es.format_report(out)
    assert calls["dcf"] == 0
    assert "FCF DCF): skipped" in txt and "LENS RAN" in txt
    assert out["synth"]["archetype"] == "bank"
    assert "Sector lens: profile bank; fair" in out["verdict"]


def test_evaluate_keeps_dcf_for_general(monkeypatch):
    calls = _stub_stack(monkeypatch, bp.BusinessProfile("NVDA", "general"), lens_lines=())
    txt = es.format_report(es.evaluate("NVDA"))
    assert calls["dcf"] == 1 and "DCF RAN" in txt and "skipped" not in txt


def test_evaluate_survives_profile_failure(monkeypatch):
    calls = _stub_stack(monkeypatch, None)
    monkeypatch.setattr(bp, "fetch_profile", lambda t: (_ for _ in ()).throw(OSError("x")))
    txt = es.format_report(es.evaluate("XYZ"))
    assert "BUSINESS PROFILE: unavailable" in txt and calls["dcf"] == 1


# --- safety ------------------------------------------------------------------ #
def test_new_modules_never_reach_order_code():
    import win_run
    code = ("import sys, json; import business_profile, sector_lenses, biotech_pipeline, "
            "research_queue, tech_lenses; print(json.dumps(sorted(sys.modules)))")
    mods = set(json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True,
                                         text=True, check=True, cwd=os.path.dirname(es.__file__)
                                         ).stdout))
    assert not (mods & win_run.REFUSED)
    assert not any(m.startswith(("webull", "robinhood")) for m in mods)
