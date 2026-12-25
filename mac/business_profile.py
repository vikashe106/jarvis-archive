"""
Business profile — decides WHAT KIND of company a ticker is, so each name gets
the analysis that is valid for it and is spared the analysis that is not.

Classifies by business archetype, not by sector label. Sector labels mix
business models that need different math:
  * "Healthcare" holds insurers (UNH), telehealth (HIMS) and clinical-stage
    biotech (CRSP). Only the last is a portfolio of correlated long shots.
  * yfinance files HIMS under "Drug Manufacturers", but R&D is ~5% of revenue,
    so it is not pipeline-driven and must not get pipeline analysis.
  * Banks, insurers and mortgage REITs have no meaningful free cash flow
    (debt is their raw material), so an FCF DCF on them is noise.

Archetypes and what they switch OFF:
  clinical_biotech        pipeline-driven (R&D >= 50% of revenue, or pre-revenue)
                          -> FCF DCF off (value is the pipeline, not current cash)
  pharma                  drug company with commercial products, R&D >= 10%
  bank / insurer /        book-value financials
  mortgage_reit /         -> FCF DCF off
  balance_sheet_financial
  equity_reit             -> FCF DCF off (FFO is the standard measure)
  software                Rule of 40, stock-based pay, dilution (DCF stays on)
  semiconductor           inventory / margin / capex cycle (DCF stays on)
  general                 everything else (the existing stack applies unchanged)

Never fabricates: missing fields stay None and are listed in `data_gaps`.
`classify()` is pure; `fetch_profile()` does the (yfinance) network calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field

ARCHETYPES = ("clinical_biotech", "pharma", "bank", "insurer", "mortgage_reit",
              "balance_sheet_financial", "equity_reit", "software", "semiconductor",
              "general")

DRUG_INDUSTRIES = ("Biotechnology", "Drug Manufacturers - General",
                   "Drug Manufacturers - Specialty & Generic")
BALANCE_SHEET_INDUSTRIES = ("Capital Markets", "Credit Services", "Mortgage Finance")
SOFTWARE_INDUSTRIES = ("Software - Application", "Software - Infrastructure")
SEMI_INDUSTRIES = ("Semiconductors", "Semiconductor Equipment & Materials")

CLINICAL_RD_INTENSITY = 0.50     # R&D / revenue at or above -> pipeline-driven
PHARMA_RD_INTENSITY = 0.10       # below this a "drug manufacturer" is not R&D-driven

# analyses an archetype must NOT receive, with the reason shown to the user
SUPPRESS = {
    "clinical_biotech": {"fcf_dcf": "value is driven by the clinical pipeline, not "
                                    "current free cash flow"},
    "bank": {"fcf_dcf": "a bank's debt is its raw material, so free cash flow "
                        "is not defined the usual way; valued on book value vs ROE"},
    "insurer": {"fcf_dcf": "insurer cash flow is float timing, not owner cash; "
                           "valued on book value vs ROE"},
    "mortgage_reit": {"fcf_dcf": "a mortgage REIT is a leveraged lender; valued "
                                 "on book value vs ROE"},
    "balance_sheet_financial": {"fcf_dcf": "balance-sheet financial (broker/lender); "
                                           "valued on book value vs ROE"},
    "equity_reit": {"fcf_dcf": "REIT cash flow is dominated by property "
                               "acquisitions; FFO is the standard measure"},
}


@dataclass
class BusinessProfile:
    ticker: str
    archetype: str
    sector: str | None = None
    industry: str | None = None
    name: str | None = None
    revenue: float | None = None
    rd_expense: float | None = None
    rd_intensity: float | None = None
    reasons: list = field(default_factory=list)
    data_gaps: list = field(default_factory=list)
    info: dict = field(default_factory=dict, repr=False)   # raw fields for lenses

    @property
    def suppressed(self) -> dict:
        return SUPPRESS.get(self.archetype, {})

    def suppresses(self, analysis: str) -> bool:
        return analysis in self.suppressed


def _pos(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if v == v else None          # drop NaN


def classify(ticker: str, info: dict, rd_expense: float | None = None) -> BusinessProfile:
    """Pure: archetype from yfinance-style `info` + annual R&D expense."""
    info = info or {}
    sector, industry = info.get("sector"), info.get("industry") or ""
    revenue = _pos(info.get("totalRevenue"))
    rd = _pos(rd_expense)
    p = BusinessProfile(ticker=ticker.upper(), archetype="general", sector=sector,
                        industry=industry or None, name=info.get("longName"),
                        revenue=revenue, rd_expense=rd, info=info)
    if not sector and not industry:
        p.data_gaps.append("no sector/industry (ETF, fund, or data gap)")
        p.reasons.append("unclassified -> general stack")
        return p

    if industry.startswith("Banks"):
        p.archetype = "bank"
    elif industry.startswith("Insurance"):
        p.archetype = "insurer"
    elif industry == "REIT - Mortgage":
        p.archetype = "mortgage_reit"
    elif industry.startswith("REIT"):
        p.archetype = "equity_reit"
    elif industry in BALANCE_SHEET_INDUSTRIES:
        p.archetype = "balance_sheet_financial"
    elif industry in SOFTWARE_INDUSTRIES:
        p.archetype = "software"
    elif industry in SEMI_INDUSTRIES:
        p.archetype = "semiconductor"
    elif industry in DRUG_INDUSTRIES:
        _classify_drug(p)
        return p
    p.reasons.append(f"industry '{industry}' -> {p.archetype}")
    return p


def _classify_drug(p: BusinessProfile) -> None:
    rev, rd = p.revenue, p.rd_expense
    if rev is not None and rev > 0 and rd is not None:
        p.rd_intensity = rd / rev
    pre_revenue = rev is None or rev <= 0
    if pre_revenue:
        p.archetype = "clinical_biotech"
        p.reasons.append(f"'{p.industry}' with no revenue -> pipeline-driven")
    elif p.rd_intensity is None:
        p.archetype = "pharma"
        p.data_gaps.append("R&D expense unavailable; assumed commercial pharma")
        p.reasons.append(f"'{p.industry}' with revenue, R&D unknown -> pharma")
    elif p.rd_intensity >= CLINICAL_RD_INTENSITY:
        p.archetype = "clinical_biotech"
        p.reasons.append(f"R&D is {p.rd_intensity:.0%} of revenue "
                         f"(>= {CLINICAL_RD_INTENSITY:.0%}) -> pipeline-driven")
    elif p.rd_intensity >= PHARMA_RD_INTENSITY:
        p.archetype = "pharma"
        p.reasons.append(f"R&D is {p.rd_intensity:.0%} of revenue -> commercial "
                         "pharma with a pipeline")
    else:
        p.archetype = "general"
        p.reasons.append(f"listed as '{p.industry}' but R&D is only "
                         f"{p.rd_intensity:.0%} of revenue -> not R&D-driven")


def fetch_profile(ticker: str, info: dict | None = None,
                  rd_expense: float | None = None) -> BusinessProfile:
    """Network edge: yfinance .info + annual income statement R&D line."""
    tk = None
    if info is None:
        try:
            import yfinance as yf
            tk = yf.Ticker(ticker)
            info = tk.info or {}
        except Exception:
            info = {}
    if rd_expense is None and info.get("industry") in DRUG_INDUSTRIES:
        try:
            if tk is None:
                import yfinance as yf
                tk = yf.Ticker(ticker)
            stmt = tk.income_stmt
            if stmt is not None and "Research And Development" in stmt.index:
                rd_expense = _pos(stmt.loc["Research And Development"].dropna().iloc[0])
        except Exception:
            rd_expense = None
    return classify(ticker, info, rd_expense)


def format_profile(p: BusinessProfile) -> str:
    L = [f"  BUSINESS PROFILE: {p.archetype}"
         + (f"  ({p.sector} / {p.industry})" if p.industry else "")]
    L += [f"    - {r}" for r in p.reasons]
    for analysis, why in p.suppressed.items():
        L.append(f"    - switched off: {analysis} ({why})")
    L += [f"    - data gap: {g}" for g in p.data_gaps]
    return "\n".join(L)
