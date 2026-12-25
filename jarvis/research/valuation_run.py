"""One valuation run: gather inputs, run the reverse DCF and grid, build comps.

Split from the CLI so the same numbers can be printed (`jarvis value`) and
written into a research note's evidence file (`jarvis note`) without being
computed twice -- two computations of "the same" figure are how a note ends up
quoting a number the table never showed.

Reads SEC filings (refreshed when over a week old), the bar store (falling back
to a caller-supplied broker reader for stale series) and FRED. Writes only the
SEC cache.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from jarvis.research import dcf

__all__ = ["ValuationRun", "render", "run_valuation"]

@dataclass
class ValuationRun:
    symbol: str
    inputs: dcf.DcfInputs
    beta: dcf.Sourced
    rf: dcf.Sourced
    erp: float
    discount: dcf.Sourced
    refusal: str | None = None
    implied_growth: float | None = None
    central_growth: dcf.Sourced | None = None
    grid: tuple[list[float], list[float], list[list[float | None]]] | None = None
    comps: list[dcf.Comparable] = field(default_factory=list)
    comps_how: str = ""
    skipped: list[str] = field(default_factory=list)
    older_rows: bool = False
    erp_source: str = "ASSUMPTION"


def run_valuation(
    symbol: str,
    layer: Any,
    *,
    peers: list[str] | None = None,
    growth: float | None = None,
    discount: float | None = None,
    rf: float | None = None,
    erp: float | None = None,
    comps: bool = True,
) -> ValuationRun | str:
    """The run, or a one-line reason it could not start. `layer` is a DataLayer."""
    symbol = symbol.upper()
    today = layer.today
    tickers, repo, bars = layer.tickers, layer.repo, layer.bars

    def inputs_for(sym: str, *, need_beta: bool) -> tuple[dcf.DcfInputs | None, dcf.Sourced, str]:
        company = layer.company(sym)
        if company is None:
            return None, dcf.Sourced(None, "UNKNOWN"), f"{sym}: no SEC filings cached"
        priced = layer.closes(sym)
        if not priced.known:
            return None, dcf.Sourced(None, "UNKNOWN"), f"{sym}: no current price ({priced.source})"
        price = dcf.Sourced(priced.last, priced.source)
        beta = dcf.Sourced(None, "not needed")
        if need_beta:
            bench = layer.closes("SPY")
            beta = (dcf.weekly_beta(priced.series, bench.series) if bench.known
                    else dcf.Sourced(None, f"UNKNOWN: SPY {bench.source}"))
        return dcf.inputs_from_filings(sym, company, price, split_events=layer.split_events(sym),
                                       price_date=priced.last_date), beta, ""

    inp, beta, problem = inputs_for(symbol, need_beta=True)
    if inp is None:
        return problem

    # --- discount rate: measured rf and beta, ASSUMED premium
    disc, rf_s, erp, erp_src = discount_rate(layer, symbol, beta, rf=rf, erp=erp, discount=discount)

    run = ValuationRun(symbol=symbol, inputs=inp, beta=beta, rf=rf_s, erp=erp, discount=disc,
                       erp_source=erp_src)

    fcf, nd, sh, px, d = inp.fcf.value, inp.net_debt.value, inp.shares.value, inp.price.value, disc.value
    if inp.currency != "USD":
        run.refusal = "reports in a non-USD currency"
    elif fcf is None or nd is None or sh is None or px is None:
        run.refusal = "an input is UNKNOWN"
    elif fcf <= 0:
        run.refusal = f"free cash flow is not positive ({fcf / 1e6:,.0f}M); value it another way"
    elif d is None:
        run.refusal = "no discount rate (pass --discount, or --rf when FRED is unavailable)"
    elif d <= dcf.DEFAULT_TERMINAL_GROWTH:
        run.refusal = "discount rate does not exceed terminal growth"
    else:
        run.implied_growth = dcf.implied_growth(px, fcf, d, net_debt=nd, shares=sh)
        if growth is not None:
            run.central_growth = dcf.Sourced(growth, "supplied on the command line [ASSUMPTION]")
        elif inp.revenue_cagr.known:
            g0 = min(max(inp.revenue_cagr.value, 0.0), dcf.GROWTH_CAP)  # type: ignore[arg-type]
            run.central_growth = dcf.Sourced(
                g0, f"3-yr revenue CAGR, floored at 0 and capped at {dcf.GROWTH_CAP:.0%} [ASSUMPTION]")
        if run.central_growth is not None:
            run.grid = dcf.sensitivity_grid(fcf, run.central_growth.value, d,  # type: ignore[arg-type]
                                            net_debt=nd, shares=sh)

    # --- comparables
    if not comps:
        chosen, run.comps_how = [], "not requested"
    elif peers:
        chosen, run.comps_how = [p.upper() for p in peers], "supplied"
    else:
        sectors = json.loads((layer.data / "reference/sectors.json").read_text(encoding="utf-8"))
        sic = (sectors.get(symbol) or {}).get("sic")
        seen = {tickers.cik(symbol)}
        candidates = []
        for sym, entry in sectors.items():
            cik = tickers.cik(sym)
            if (not sic or entry.get("sic") != sic or cik in seen or not cik or not repo.has(cik)
                    or "-" in sym or len(sym) > 5):
                continue
            seen.add(cik)
            candidates.append(sym)
        scored = []
        target = inp.revenue_ttm.value or 0
        for sym in candidates:
            frame = bars.read(sym)
            if frame is None or frame.empty or np.busday_count(frame["date"].iloc[-1], today) > 3:
                continue
            company = repo.read(tickers.cik(sym))
            rev = dcf.ttm(company, dcf.CONCEPT_CHAINS["revenue"]).value if company else None
            if rev and rev > 0 and target > 0:
                scored.append((abs(math.log(rev / target)), sym))
        chosen = [s for _, s in sorted(scored)[:5]]
        run.comps_how = f"same SIC code {sic}, nearest TTM revenue, with current prices"

    run.comps = [dcf.multiples(inp)]
    for p in chosen:
        peer_inp, _, why = inputs_for(p, need_beta=False)
        if peer_inp is None:
            run.skipped.append(why)
            continue
        if peer_inp.currency != "USD":
            run.skipped.append(f"{p}: reports in {peer_inp.currency}; its multiples against a USD "
                               f"price would be off by the exchange rate")
            continue
        end = dcf.latest_period_end(peer_inp.revenue_ttm)
        if end is None or (today - end).days > 500:
            run.skipped.append(f"{p}: cached filings end {end or 'UNKNOWN'}, too old to compare")
            continue
        run.comps.append(dcf.multiples(peer_inp))

    subject_end = dcf.latest_period_end(inp.revenue_ttm)
    for c in run.comps:
        end = dt.date.fromisoformat(c.period[-10:]) if c.period[-10:-6].isdigit() else None
        if subject_end and end and (subject_end - end).days > 100:
            c.period += " (older period)"
            run.older_rows = True
    return run


def discount_rate(layer: Any, symbol: str, beta: dcf.Sourced, *, rf: float | None = None,
                  erp: float | None = None, discount: float | None = None,
                  damo: dict | None = None, sectors: dict | None = None
                  ) -> tuple[dcf.Sourced, dcf.Sourced, float, str]:
    """(discount, risk-free, ERP, ERP source) under the project's one rule.

    Shared by `jarvis value` and the screen so a stock is never discounted two
    ways. `damo` and `sectors` may be passed preloaded when scoring many names.
    """
    # Damodaran's published ERP and industry beta replace the constant and the
    # one-stock regression when the cache exists (`jarvis refdata refresh`).
    from jarvis.providers import damodaran

    dd = damo if damo is not None else damodaran.load(layer.data / "reference")
    if erp is not None:
        erp_src = "supplied on the command line [ASSUMPTION]"
    elif dd and dd.get("erp"):
        erp, erp_src = float(dd["erp"]), f"Damodaran US ERP, {dd.get('erp_updated')}"
    else:
        erp, erp_src = dcf.DEFAULT_ERP, "ASSUMPTION"
    sic = None
    try:
        table = sectors if sectors is not None else json.loads(
            (layer.data / "reference/sectors.json").read_text(encoding="utf-8"))
        sic = (table.get(symbol) or {}).get("sic")
    except (OSError, ValueError):
        pass
    ind = damodaran.industry_beta(dd, sic) if dd else None
    if rf is not None:
        rf_s = dcf.Sourced(rf, "supplied on the command line")
    else:
        level, src = layer.fred("DGS10")
        rf_s = dcf.Sourced(level / 100 if level is not None else None, src)
    if discount is not None:
        disc = dcf.Sourced(discount, "supplied on the command line")
    elif rf_s.known and ind is not None:
        # The higher of the two betas. Each fails in its own way: a one-stock
        # regression can come out negative (CF Industries, -0.09) and price a
        # company as safer than Treasuries; an industry mapped from a SIC code
        # can be the wrong peer group (Vistra, an independent power producer,
        # maps to regulated utilities at 0.24 against its own 1.46). Taking the
        # larger keeps either error from lowering the discount rate.
        if beta.known and beta.value > ind[0]:
            b_used, b_src = beta.value, (f"2-yr weekly regression beta {beta.value:.2f}, the higher of it and "
                                         f"{ind[1]}")
        else:
            b_used = ind[0]
            b_src = ind[1] + (f", the higher of it and the 2-yr weekly regression beta {beta.value:.2f}"
                              if beta.known else "")
        disc = dcf.Sourced(dcf.capm(rf_s.value, b_used, erp),  # type: ignore[arg-type]
                           f"CAPM: rf {rf_s.value:.2%} ({rf_s.source}) + {b_src} x "
                           f"ERP {erp:.2%} ({erp_src})")
    elif rf_s.known and beta.known:
        disc = dcf.Sourced(dcf.capm(rf_s.value, beta.value, erp),  # type: ignore[arg-type]
                           f"CAPM: rf {rf_s.value:.2%} ({rf_s.source}) + 2-yr weekly regression beta "
                           f"{beta.value:.2f} (no Damodaran industry for SIC {sic or 'UNKNOWN'}) x "
                           f"ERP {erp:.2%} ({erp_src})")
    else:
        disc = dcf.Sourced(None, f"UNKNOWN: rf {rf_s.source}, beta {beta.source}")

    return disc, rf_s, erp, erp_src


# ---------------------------------------------------------------------------


def _banner(text: str) -> str:
    return f"\n{text}\n{'=' * len(text)}"


def _money(v: float) -> str:
    return f"{v / 1e9:,.3f}B" if abs(v) >= 1e8 else f"{v / 1e6:,.2f}M"


def render(run: ValuationRun) -> str:
    inp = run.inputs
    out = [_banner(f"Valuation inputs: {run.symbol} {inp.company} ({inp.currency})")]

    def show(label: str, s: dcf.Sourced, money: bool = True) -> None:
        if s.value is None:
            text = "UNKNOWN"
        elif money:
            text = _money(s.value)
        else:
            text = f"{s.value:,.4g}"
        out.append(f"  {label:<18}{text:>14}   {s.source}")

    show("price", inp.price, money=False)
    show("diluted shares", inp.shares)
    show("revenue TTM", inp.revenue_ttm)
    show("net income TTM", inp.net_income_ttm)
    show("op. cash flow TTM", inp.ocf_ttm)
    show("capex TTM", inp.capex_ttm)
    show("free cash flow", inp.fcf)
    show("debt", inp.debt)
    show("cash + invest.", inp.cash)
    show("net debt", inp.net_debt)
    show("revenue CAGR 3y", inp.revenue_cagr, money=False)
    show("beta (weekly)", run.beta, money=False)
    out.extend(f"  {n}" for n in inp.notes)

    out.append(_banner("Reverse DCF and sensitivity"))
    d = run.discount.value
    out.append(f"  discount rate     {('%.2f%%' % (d * 100)) if d else 'UNKNOWN':>8}   {run.discount.source}")
    out.append(f"  terminal growth   {dcf.DEFAULT_TERMINAL_GROWTH:>8.2%}   [ASSUMPTION]; "
               f"{dcf.DEFAULT_YEARS}-year fade from year-1 growth")
    if run.refusal:
        out.append(f"\n  DCF refused: {run.refusal}.")
    else:
        g = run.implied_growth
        out.append("\n  The price already implies year-1 FCF growth of "
                   + (f"{g:.1%}" if g is not None else "outside -50%..+100%")
                   + f", fading to {dcf.DEFAULT_TERMINAL_GROWTH:.1%} over {dcf.DEFAULT_YEARS} years.")
        if run.grid and run.central_growth:
            growths, discounts, cells = run.grid
            out.append(f"\n  value per share; centre growth {run.central_growth.value:.1%} "
                       f"({run.central_growth.source}); price ${inp.price.value:,.2f}")
            out.append("  " + " " * 10 + "".join(f"{'d=' + format(x, '.1%'):>11}" for x in discounts))
            for gr, row in zip(growths, cells, strict=True):
                out.append(f"  {'g=' + format(gr, '.1%'):<10}" + "".join(
                    f"{(('$' + format(v, ',.0f')) if v >= 0 else 'below 0') if v is not None else 'n/a':>11}"
                    for v in row))
            out.append("  every cell is an assumption pair, not a forecast; none is a fair value")
            if any(v is not None and v < 0 for row in cells for v in row):
                out.append("  'below 0': net debt exceeds the present value of those cash flows")

    out.append(_banner(f"Comparables ({run.comps_how})"))

    def pct(v): return f"{v:.1%}" if v is not None else "-"
    def x(v): return f"{v:.1f}x" if v is not None else "-"
    out.append(f"  {'symbol':<7}{'mkt cap':>11}{'EV/rev':>8}{'P/E':>8}{'FCF yld':>9}{'margin':>8}"
               f"{'rev 3y':>8}  revenue period")
    for c in run.comps:
        cap = f"{c.market_cap / 1e9:,.1f}B" if c.market_cap else "-"
        out.append(f"  {c.symbol:<7}{cap:>11}{x(c.ev_revenue):>8}{x(c.pe):>8}{pct(c.fcf_yield):>9}"
                   f"{pct(c.net_margin):>8}{pct(c.revenue_growth):>8}  {c.period}")
    if len(run.comps) > 1:
        peers_only = run.comps[1:]
        out.append(f"  {'median':<7}{'':>11}{x(dcf.median([c.ev_revenue for c in peers_only])):>8}"
                   f"{x(dcf.median([c.pe for c in peers_only])):>8}"
                   f"{pct(dcf.median([c.fcf_yield for c in peers_only])):>9}"
                   f"{pct(dcf.median([c.net_margin for c in peers_only])):>8}"
                   f"{pct(dcf.median([c.revenue_growth for c in peers_only])):>8}  (peers only)")
    out.append("  all multiples from SEC filings and bar-store prices, computed one way for every row;")
    out.append("  P/E is '-' when TTM earnings are not positive; fiscal years end on different dates")
    if run.older_rows:
        out.append("  (older period): SEC's company-level data for that filer ends earlier, often a")
        out.append("  combined parent-and-subsidiary filer; it compares a different twelve months")
    out.extend(f"  skipped {s}" for s in run.skipped)
    return "\n".join(out)
