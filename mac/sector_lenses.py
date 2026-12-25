"""
Sector lenses — the analyses that are valid only for certain business archetypes.

Each lens declares the archetypes it applies to (business_profile.ARCHETYPES).
`run_lenses(profile)` runs exactly the applicable ones; a name that does not
qualify never receives the analysis, and the report says which lenses were not
applicable, so silence is never mistaken for "checked and fine".

Lenses (context for valuation and risk — NEVER an entry trigger or a size input):
  pipeline     clinical_biotech, pharma     biotech_pipeline (DORADO paper)
  book_value   bank, insurer, mortgage_reit, balance_sheet_financial
               justified P/B = (ROE - g) / (COE - g), and the ROE the price implies
  reit_ffo     equity_reit                  FFO proxy, P/FFO, FFO payout, leverage
  software     software                     tech_lenses: Rule of 40 before/after stock
                                            pay, net dilution, EV/revenue per growth pt
  semi_cycle   semiconductor                tech_lenses: inventory days, margin and
                                            capex vs the company's own history

Add a lens: write `fn(profile, **ctx) -> {"lines", "synth", "available"}` and
append a Lens to LENSES. Network calls live at the edges and are injectable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import business_profile as bp


@dataclass(frozen=True)
class Lens:
    name: str
    title: str
    archetypes: frozenset
    run: Callable


def _pipeline(profile, **ctx):
    import biotech_pipeline
    return biotech_pipeline.analyze(profile, **({"http": ctx["http"]} if "http" in ctx else {}))


# --------------------------------------------------------------------------- #
# book value vs ROE (banks, insurers, mortgage REITs, broker/lenders)
# --------------------------------------------------------------------------- #
G_CAP = 0.04            # long-run growth cap: no bank compounds book faster forever


def book_value_math(pb: float, roe: float, coe: float, payout: float | None) -> dict:
    """Pure. Gordon-growth on book: P/B = (ROE - g) / (COE - g)."""
    retention = 1 - payout if payout is not None and 0 <= payout <= 1 else 0.5
    g = max(0.0, min(roe * retention, G_CAP))
    out = {"g": g, "coe": coe, "roe": roe, "pb": pb, "justified_pb": None,
           "implied_roe": None}
    if coe > g:
        out["justified_pb"] = max(0.0, (roe - g) / (coe - g))
        out["implied_roe"] = g + pb * (coe - g)
    return out


def _book_value(profile, rf: float | None = None, **ctx):
    import dcf
    info = profile.info or {}
    pb, roe, beta = info.get("priceToBook"), info.get("returnOnEquity"), info.get("beta")
    missing = [k for k, v in (("price/book", pb), ("ROE", roe)) if v is None]
    if missing:
        return {"available": False, "synth": {},
                "lines": [f"  BOOK VALUE vs ROE: unavailable (missing {', '.join(missing)})."]}
    if rf is None:
        rf = dcf._live_rf()
    coe = dcf.capm_discount(beta if beta is not None else 1.0, rf)
    m = book_value_math(float(pb), float(roe), coe, info.get("payoutRatio"))
    L = [f"  BOOK VALUE vs ROE ({profile.archetype})",
         f"    P/B {m['pb']:.2f} | ROE {m['roe']:.1%} | cost of equity {m['coe']:.1%} "
         f"(CAPM, beta {f'{beta:.2f}' if beta is not None else 'n/a, 1.0 used'}) "
         f"| g {m['g']:.1%}"]
    synth = {}
    if m["justified_pb"] is None:
        L.append("    growth >= cost of equity; justified P/B undefined.")
    else:
        L.append(f"    justified P/B at today's ROE: {m['justified_pb']:.2f} | the price "
                 f"implies a sustained ROE of {m['implied_roe']:.1%}")
        gap = m["implied_roe"] - m["roe"]
        if m["roe"] < m["coe"]:
            read = "ROE below cost of equity: earning less than investors require"
        elif gap > 0.03:
            read = "price needs ROE well ABOVE today's: optimism priced in"
        elif gap < -0.03:
            read = "price implies ROE well BELOW today's: market doubts it lasts"
        else:
            read = "price roughly consistent with today's ROE"
        L.append(f"    read: {read}")
        synth["book_value_read"] = read
    dy = info.get("dividendYield")
    if dy is not None:
        dy = dy / 100 if dy > 1 else dy                  # yfinance now reports percent
        po = info.get("payoutRatio")
        L.append(f"    dividend yield {dy:.1%}" + (f", payout {po:.0%} of earnings"
                                                    + ("  <- paying out more than it earns"
                                                       if po and po > 1 else "")
                                                    if po is not None else ""))
    L.append("    not available free: " + BOOK_VALUE_GAPS.get(profile.archetype, "-"))
    return {"available": True, "lines": L, "synth": synth}


BOOK_VALUE_GAPS = {
    "bank": "net interest margin, CET1 capital, credit quality (10-K / call reports).",
    "insurer": "combined ratio, reserve development; book value also swings with "
               "unrealized bond losses (AOCI), which distorts ROE.",
    "mortgage_reit": "economic return on book, leverage, hedge book; GAAP earnings "
                     "are noisy for mortgage REITs.",
    "balance_sheet_financial": "net interest revenue mix, client assets, capital "
                               "ratios (10-K).",
}


# --------------------------------------------------------------------------- #
# REIT funds from operations
# --------------------------------------------------------------------------- #
def ffo_proxy(net_income: float, d_and_a: float, gains_adj: float | None) -> float:
    """FFO proxy = net income + D&A + the cash-flow gain/loss adjustment (which is
    negative when sale gains are removed). NAREIT FFO also adds back impairments,
    so this tends to UNDERSTATE FFO."""
    return net_income + d_and_a + (gains_adj or 0.0)


def _first(cf, *rows):
    for r in rows:
        if r in cf.index:
            v = cf.loc[r].dropna()
            if len(v):
                return float(v.iloc[0])
    return None


def _reit_ffo(profile, cashflow=None, **ctx):
    info = profile.info or {}
    if cashflow is None:
        try:
            import yfinance as yf
            cashflow = yf.Ticker(profile.ticker).cashflow
        except Exception:
            cashflow = None
    if cashflow is None or getattr(cashflow, "empty", True):
        return {"available": False, "synth": {},
                "lines": ["  REIT FFO: cash-flow statement unavailable."]}
    ni = _first(cashflow, "Net Income From Continuing Operations", "Net Income")
    da = _first(cashflow, "Depreciation And Amortization",
                "Depreciation Amortization Depletion")
    gains = _first(cashflow, "Operating Gains Losses", "Gain Loss On Sale Of PPE")
    div = _first(cashflow, "Common Stock Dividend Paid", "Cash Dividends Paid")
    if ni is None or da is None:
        return {"available": False, "synth": {},
                "lines": ["  REIT FFO: net income or D&A missing from cash-flow statement."]}
    ffo = ffo_proxy(ni, da, gains)
    mc = info.get("marketCap")
    L = ["  REIT FFO (proxy: net income + D&A - sale gains; understates NAREIT FFO, "
         "which also adds back impairments)",
         f"    FFO proxy ${ffo / 1e9:,.2f}B"]
    synth = {}
    if mc and ffo > 0:
        L[-1] += f" | P/FFO {mc / ffo:.1f}x | FFO yield {ffo / mc:.1%}"
        synth["p_ffo"] = round(mc / ffo, 1)
    if div is not None and ffo > 0:
        po = abs(div) / ffo
        L.append(f"    dividends {po:.0%} of FFO proxy"
                 + ("  <- above 100%: dividend not covered on this measure" if po > 1 else ""))
    debt, ebitda = info.get("totalDebt"), info.get("ebitda")
    if debt and ebitda and ebitda > 0:
        lev = debt / ebitda
        L.append(f"    leverage: debt/EBITDA {lev:.1f}x" + ("  <- high (>7x)" if lev > 7 else ""))
    L.append("    not available free: AFFO (recurring capex), occupancy, lease "
             "expiries, NAV.")
    return {"available": True, "lines": L, "synth": synth}


def _software(profile, **ctx) -> dict:
    import tech_lenses
    return tech_lenses.software_lens(profile, **ctx)


def _semi(profile, **ctx) -> dict:
    import tech_lenses
    return tech_lenses.semiconductor_lens(profile, **ctx)


LENSES = (
    Lens("pipeline", "R&D pipeline (DORADO)", frozenset({"clinical_biotech", "pharma"}),
         _pipeline),
    Lens("book_value", "Book value vs ROE",
         frozenset({"bank", "insurer", "mortgage_reit", "balance_sheet_financial"}),
         _book_value),
    Lens("reit_ffo", "REIT FFO", frozenset({"equity_reit"}), _reit_ffo),
    Lens("software", "Software economics", frozenset({"software"}), _software),
    Lens("semi_cycle", "Semiconductor cycle", frozenset({"semiconductor"}), _semi),
)


def select(profile: bp.BusinessProfile) -> tuple[list[Lens], list[Lens]]:
    run = [ln for ln in LENSES if profile.archetype in ln.archetypes]
    skip = [ln for ln in LENSES if profile.archetype not in ln.archetypes]
    return run, skip


def run_lenses(profile: bp.BusinessProfile, **ctx) -> dict:
    """Run every applicable lens; a failing lens reports itself, never kills the rest."""
    run, skip = select(profile)
    lines, synth = [], {}
    for ln in run:
        try:
            res = ln.run(profile, **ctx.get(ln.name, {}))
        except Exception as e:
            res = {"available": False, "synth": {},
                   "lines": [f"  {ln.title.upper()}: failed ({type(e).__name__}: {e})."]}
        lines += res["lines"]
        synth.update(res.get("synth", {}))
    if skip:
        lines.append(f"  (not applicable to {profile.archetype}: "
                     + ", ".join(ln.title for ln in skip) + ")")
    return {"lines": lines, "synth": synth, "ran": [ln.name for ln in run]}
