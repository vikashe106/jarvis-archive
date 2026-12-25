"""
Discounted-cash-flow intrinsic value (free inputs via valuation.py / yfinance).

A two-stage FCF-to-firm DCF: grow free cash flow for an explicit horizon (growth
fading toward the terminal rate), add a Gordon-growth terminal value, discount
everything at a CAPM-derived rate, subtract net debt, divide by shares.

Deliberate honesty guards:
  - A DCF's output is dominated by two assumptions (growth, discount). So the
    headline is a SENSITIVITY GRID, never a single false-precision "fair value".
  - Negative or zero base FCF -> the model REFUSES (returns not-applicable)
    rather than printing a confident wrong number. Many high-growth names live
    here; value them another way.
  - Discount rate is estimated (CAPM: rf + beta*ERP) but every input is
    overridable, and the assumptions are printed alongside the answer.

Pure core (dcf_value, capm_discount) is network-free and unit-tested; run_dcf is
the live wrapper.
"""

from __future__ import annotations

from dataclasses import dataclass

import valuation as val

DEFAULT_ERP = 0.05              # equity risk premium assumption
DEFAULT_TERMINAL_GROWTH = 0.025  # ~long-run nominal GDP
DEFAULT_YEARS = 10
RF_FALLBACK = 0.04
MAX_GROWTH = 0.25              # cap implausible analyst growth for sanity


@dataclass
class DCFResult:
    intrinsic_per_share: float
    current_price: float | None
    margin_of_safety: float | None   # (intrinsic/price - 1)
    pv_explicit: float
    pv_terminal: float
    enterprise_value: float
    equity_value: float
    assumptions: dict


def capm_discount(beta: float | None, rf: float, erp: float = DEFAULT_ERP) -> float:
    """Cost of equity via CAPM. Used as the discount rate (a simplification: a
    full WACC would blend cost of debt — fine for mostly-equity-funded names,
    conservative-ish otherwise)."""
    b = beta if (beta and beta > 0) else 1.0
    return rf + b * erp


def dcf_value(fcf_base: float, growth: float, discount: float,
              years: int = DEFAULT_YEARS,
              terminal_growth: float = DEFAULT_TERMINAL_GROWTH,
              net_debt: float = 0.0, shares: float = 1.0,
              fade: bool = True) -> dict:
    """Two-stage FCF DCF. growth applies in year 1 and (if fade) declines linearly
    to terminal_growth by the final year. net_debt>0 reduces equity value (net
    cash, i.e. negative net_debt, increases it). Returns the value breakdown.
    Raises ValueError on non-positive base FCF (DCF not meaningful)."""
    if fcf_base is None or fcf_base <= 0:
        raise ValueError("DCF not applicable: base free cash flow is <= 0")
    if shares is None or shares <= 0:
        raise ValueError("shares outstanding required")
    # keep discount strictly above terminal growth or the terminal value diverges
    if discount <= terminal_growth:
        discount = terminal_growth + 0.01

    pv_explicit = 0.0
    fcf = float(fcf_base)
    for yr in range(1, years + 1):
        if fade and years > 1:
            g = growth + (terminal_growth - growth) * (yr - 1) / (years - 1)
        else:
            g = growth
        fcf *= (1 + g)
        pv_explicit += fcf / (1 + discount) ** yr

    terminal = fcf * (1 + terminal_growth) / (discount - terminal_growth)
    pv_terminal = terminal / (1 + discount) ** years
    ev = pv_explicit + pv_terminal
    equity_value = ev - net_debt
    per_share = equity_value / shares
    return {"intrinsic_per_share": per_share, "pv_explicit": pv_explicit,
            "pv_terminal": pv_terminal, "enterprise_value": ev,
            "equity_value": equity_value}


def _live_rf() -> float:
    """13-week T-bill yield (^IRX) as the risk-free rate; fallback if unavailable."""
    try:
        import yfinance as yf
        h = yf.Ticker("^IRX").history(period="5d")
        if not h.empty:
            return float(h["Close"].iloc[-1]) / 100.0
    except Exception:
        pass
    return RF_FALLBACK


def _pick_growth(f: val.Fundamentals) -> tuple[float, str]:
    """Choose a stage-1 growth rate, preferring analyst long-term growth, then
    next-year growth, then earnings/revenue growth, capped for sanity."""
    for v, src in ((f.ltg, "analyst LTG"), (f.fwd1y_growth, "analyst +1y"),
                   (f.earnings_growth, "trailing earnings growth"),
                   (f.revenue_growth, "revenue growth")):
        if v is not None and v > 0:
            return min(v, MAX_GROWTH), src + (" (capped)" if v > MAX_GROWTH else "")
    return 0.08, "default 8% (no estimate available)"


def run_dcf(ticker: str, growth: float | None = None, discount: float | None = None,
            years: int = DEFAULT_YEARS, terminal_growth: float = DEFAULT_TERMINAL_GROWTH,
            erp: float = DEFAULT_ERP, rf: float | None = None,
            f: val.Fundamentals | None = None) -> DCFResult | str:
    """Fetch inputs and run the DCF. Returns a DCFResult, or a string explaining
    why a DCF can't be run (e.g. negative FCF). Pass `f` to avoid a fetch."""
    f = f or val.fetch_fundamentals(ticker)
    if f is None:
        return f"DCF: could not fetch fundamentals for {ticker}."
    if f.fcf is None or f.fcf <= 0:
        return (f"DCF not applicable for {ticker}: free cash flow is "
                f"{'negative' if (f.fcf or 0) < 0 else 'unavailable'} "
                f"({f.fcf}). Value this name by other means.")
    if not f.shares:
        return f"DCF: shares outstanding unavailable for {ticker}."

    rf = _live_rf() if rf is None else rf
    if growth is None:
        growth, gsrc = _pick_growth(f)
    else:
        gsrc = "user-supplied"
    if discount is None:
        discount = capm_discount(f.beta, rf, erp)
        dsrc = f"CAPM (rf {rf:.1%} + beta {f.beta or 1.0:.2f}×ERP {erp:.0%})"
    else:
        dsrc = "user-supplied"
    net_debt = (f.total_debt or 0.0) - (f.total_cash or 0.0)

    d = dcf_value(f.fcf, growth, discount, years, terminal_growth, net_debt, f.shares)
    price = f.price
    mos = (d["intrinsic_per_share"] / price - 1) if price else None
    return DCFResult(
        intrinsic_per_share=d["intrinsic_per_share"], current_price=price,
        margin_of_safety=mos, pv_explicit=d["pv_explicit"],
        pv_terminal=d["pv_terminal"], enterprise_value=d["enterprise_value"],
        equity_value=d["equity_value"],
        assumptions={"fcf_base": f.fcf, "growth": growth, "growth_src": gsrc,
                     "discount": discount, "discount_src": dsrc, "rf": rf,
                     "terminal_growth": terminal_growth, "years": years,
                     "net_debt": net_debt, "shares": f.shares})


def sensitivity(f: val.Fundamentals, growth_c: float, discount_c: float,
                terminal_growth: float = DEFAULT_TERMINAL_GROWTH,
                years: int = DEFAULT_YEARS) -> list[list]:
    """Intrinsic value/share over a growth × discount grid (±2pp, ±4pp)."""
    growths = [growth_c - 0.04, growth_c - 0.02, growth_c, growth_c + 0.02, growth_c + 0.04]
    discounts = [discount_c - 0.02, discount_c - 0.01, discount_c,
                 discount_c + 0.01, discount_c + 0.02]
    net_debt = (f.total_debt or 0.0) - (f.total_cash or 0.0)
    grid = [[None] + [f"d={x:.0%}" for x in discounts]]
    for g in growths:
        row = [f"g={g:.0%}"]
        for dr in discounts:
            try:
                v = dcf_value(f.fcf, max(g, 0.0), dr, years, terminal_growth,
                              net_debt, f.shares)["intrinsic_per_share"]
                row.append(f"${v:,.0f}")
            except ValueError:
                row.append("n/a")
        grid.append(row)
    return grid


def reverse_dcf(f: val.Fundamentals, discount: float | None = None,
                years: int = DEFAULT_YEARS, terminal_growth: float = DEFAULT_TERMINAL_GROWTH,
                erp: float = DEFAULT_ERP, rf: float | None = None) -> float | None:
    """The honest DCF question: not 'what's it worth' but 'what stage-1 FCF growth
    is the CURRENT price already implying?' Solve g such that DCF == price.
    Returns implied growth, or None if not computable (e.g. negative FCF)."""
    if not f or not f.fcf or f.fcf <= 0 or not f.shares or not f.price:
        return None
    rf = _live_rf() if rf is None else rf
    discount = discount or capm_discount(f.beta, rf, erp)
    net_debt = (f.total_debt or 0.0) - (f.total_cash or 0.0)

    def pv(g):
        return dcf_value(f.fcf, g, discount, years, terminal_growth,
                         net_debt, f.shares)["intrinsic_per_share"]
    lo, hi = -0.50, 0.60
    if pv(lo) > f.price:
        return lo            # even -50% growth overvalues it -> implied below -50%
    if pv(hi) < f.price:
        return hi            # needs >60% growth to justify -> implied above 60%
    for _ in range(60):      # bisection (pv is monotincreasing in g)
        mid = (lo + hi) / 2
        if pv(mid) < f.price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def valuation_risk(margin_of_safety: float | None, implied_growth: float | None,
                   analyst_growth: float | None) -> tuple[str, float, list]:
    """Map valuation into a risk LEVEL + a position-size cap multiplier + flags.
    This is the proper role of the DCF here: chase-risk control, not a target
    price. Returns (level, size_cap_multiplier, flags)."""
    if margin_of_safety is None:
        return "unknown", 1.0, ["DCF not computable (e.g. negative FCF) — "
                                "valuation risk unknown; size conservatively."]
    flags = []
    if margin_of_safety > 0:
        level = "low"
    elif margin_of_safety > -0.25:
        level = "medium"
    elif margin_of_safety > -0.50:
        level = "high"
    else:
        level = "extreme"
    if implied_growth is not None and implied_growth > 0.20:
        flags.append(f"priced-for-perfection: current price implies ~"
                     f"{implied_growth:.0%} FCF growth for {DEFAULT_YEARS}y")
        if level in ("low", "medium"):
            level = "high"
    if (implied_growth is not None and analyst_growth is not None
            and implied_growth > analyst_growth + 0.10):
        flags.append(f"implied growth {implied_growth:.0%} >> analyst "
                     f"{analyst_growth:.0%} — market more optimistic than analysts")
    cap = {"low": 1.0, "medium": 0.75, "high": 0.5, "extreme": 0.33}[level]
    return level, cap, flags


def valuation_risk_report(f: val.Fundamentals) -> dict:
    """Forward DCF + reverse DCF + risk level + size cap, in one call."""
    fwd = run_dcf(f.ticker if f else "?", f=f)
    mos = fwd.margin_of_safety if isinstance(fwd, DCFResult) else None
    implied = reverse_dcf(f)
    analyst_g = f.ltg or f.fwd1y_growth if f else None
    level, cap, flags = valuation_risk(mos, implied, analyst_g)
    return {"margin_of_safety": mos, "implied_growth": implied,
            "analyst_growth": analyst_g, "risk_level": level,
            "size_cap": cap, "flags": flags,
            "dcf_applicable": isinstance(fwd, DCFResult)}


def format_valuation_risk(vr: dict) -> str:
    L = [f"  VALUATION RISK: {vr['risk_level'].upper()}  →  position-size cap "
         f"×{vr['size_cap']:.2f}"]
    if vr["margin_of_safety"] is not None:
        L.append(f"  DCF margin of safety {vr['margin_of_safety']:+.0%}"
                 + (f" | reverse-DCF implied growth {vr['implied_growth']:.0%}"
                    if vr['implied_growth'] is not None else ""))
    for x in vr["flags"]:
        L.append(f"    - {x}")
    L.append("  (DCF here = chase-risk / sizing context, NOT a swing entry signal.)")
    return "\n".join(L)


def format_dcf(r, f: val.Fundamentals | None = None) -> str:
    if isinstance(r, str):
        return "  " + r
    a = r.assumptions
    L = [f"  DCF INTRINSIC VALUE",
         f"  Intrinsic ${r.intrinsic_per_share:,.2f}/sh"
         + (f"  vs price ${r.current_price:,.2f}  →  "
            f"margin of safety {r.margin_of_safety:+.0%}"
            if r.current_price else ""),
         f"  Assumptions: FCF ${a['fcf_base'] / 1e9:.1f}B | growth {a['growth']:.1%} "
         f"({a['growth_src']}) fading to {a['terminal_growth']:.1%} over {a['years']}y |",
         f"               discount {a['discount']:.1%} ({a['discount_src']}) | "
         f"net debt ${a['net_debt'] / 1e9:.1f}B",
         f"  PV split: explicit ${r.pv_explicit / 1e9:.0f}B + terminal "
         f"${r.pv_terminal / 1e9:.0f}B = EV ${r.enterprise_value / 1e9:.0f}B"]
    if f is not None:
        L.append("  Sensitivity (intrinsic $/sh, growth ↓ × discount →):")
        for row in sensitivity(f, a["growth"], a["discount"], a["terminal_growth"], a["years"]):
            L.append("    " + "".join(f"{str(c):>9}" for c in row))
    L.append("  ⚠ Assumption-driven. Read the GRID, not the point estimate. "
             "Discount = cost of equity (CAPM), a simplification of full WACC.")
    return "\n".join(L)


def main() -> int:
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tk = args[0] if args else "AAPL"
    f = val.fetch_fundamentals(tk)
    r = run_dcf(tk, f=f)
    print(format_dcf(r, f if not isinstance(r, str) else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
