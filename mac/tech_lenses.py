"""
Technology lenses — software economics and the semiconductor cycle.

Registered in sector_lenses.LENSES; each runs only for its archetype
(business_profile): `software` for "Software - Application/Infrastructure",
`semiconductor` for "Semiconductors" and "Semiconductor Equipment & Materials".

software lens (annual statements, latest fiscal year):
  * Rule of 40 = revenue growth + FCF margin, then AGAIN after subtracting
    stock-based pay. SBC is a real cost paid in shares: a company that clears 40
    only because staff are paid in stock has not cleared it.
  * net share dilution per year (period-end share count) — what SBC costs
    holders after buybacks;
  * gross margin; EV/revenue and EV/revenue per point of growth.

semiconductor lens (annual history + recent quarters):
  * inventory days (DIO) now vs the company's own history, and inventory
    growth vs revenue growth — inventory building faster than sales is the
    classic late-cycle warning;
  * gross margin vs its own multi-year range — earnings are most exposed to a
    downturn when margins sit at a cycle high;
  * capex intensity vs its own history — a capacity build is the supply
    response that ends memory/foundry upcycles.

Honest scope: these are RISK and VALUATION context. Cycle reads are not a
timing signal (the verdict ledger: timing alpha ~0); nothing here is an entry
trigger or a size input. Data: yfinance statements (unofficial). Revenue is
gross profit + cost of revenue (yfinance often omits a revenue row); FCF and
SBC come from the cash-flow statement, never from the .info summary field.
Not available free: net revenue retention, RPO/backlog, customer counts,
book-to-bill, wafer starts, channel inventory.
"""

from __future__ import annotations

import statistics

GM_MIN_RANGE = 0.08            # margin range (8 pts) below which "cycle high" is noise
EV_REV_PER_GROWTH_HIGH = 1.0   # EV/revenue per point of growth flagged as stretched
INV_VS_SALES = 0.15            # inventory growing 15% faster than sales (as a ratio)


# --------------------------------------------------------------------------- #
# statement helpers (pure)
# --------------------------------------------------------------------------- #
def series(df, *rows) -> list:
    """Latest-first floats for the first row present; NaN -> None; [] if absent."""
    if df is None or getattr(df, "empty", True):
        return []
    for r in rows:
        if r in df.index:
            out = []
            for v in df.loc[r].values:
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    v = None
                out.append(None if v is None or v != v else v)
            return out
    return []


def revenue_series(income) -> list:
    rev = series(income, "Total Revenue", "Operating Revenue")
    if any(v is not None for v in rev):
        return rev
    gp, cogs = series(income, "Gross Profit"), series(income, "Cost Of Revenue")
    return [g + c if g is not None and c is not None else None for g, c in zip(gp, cogs)]


def _growth(cur, prev):
    if cur is None or prev is None or prev <= 0:
        return None
    return cur / prev - 1


def fetch_financials(ticker: str) -> dict:
    """Network edge: annual + quarterly statements from yfinance."""
    import yfinance as yf
    tk = yf.Ticker(ticker)
    out = {}
    for key, attr in (("a_is", "income_stmt"), ("a_cf", "cashflow"),
                      ("a_bs", "balance_sheet"), ("q_is", "quarterly_income_stmt"),
                      ("q_bs", "quarterly_balance_sheet")):
        try:
            out[key] = getattr(tk, attr)
        except Exception:
            out[key] = None
    return out


# --------------------------------------------------------------------------- #
# software
# --------------------------------------------------------------------------- #
def software_math(rev: list, fcf: list, sbc: list, shares: list, gp: list,
                  ev_to_rev: float | None = None) -> dict:
    """Pure. Lists are latest-first annual values."""
    m = {"growth": None, "fcf_margin": None, "sbc_pct": None, "rule40": None,
         "rule40_after_sbc": None, "dilution": None, "gross_margin": None,
         "ev_to_rev": ev_to_rev, "ev_rev_per_growth_pt": None}
    r0 = rev[0] if rev else None
    if not r0 or r0 <= 0:
        return m
    m["growth"] = _growth(r0, rev[1] if len(rev) > 1 else None)
    if fcf and fcf[0] is not None:
        m["fcf_margin"] = fcf[0] / r0
    if sbc and sbc[0] is not None:
        m["sbc_pct"] = sbc[0] / r0
    if gp and gp[0] is not None:
        m["gross_margin"] = gp[0] / r0
    if m["growth"] is not None and m["fcf_margin"] is not None:
        m["rule40"] = 100 * (m["growth"] + m["fcf_margin"])
        if m["sbc_pct"] is not None:
            m["rule40_after_sbc"] = 100 * (m["growth"] + m["fcf_margin"] - m["sbc_pct"])
    if len(shares) > 1:
        m["dilution"] = _growth(shares[0], shares[1])
    if ev_to_rev and m["growth"] and m["growth"] > 0:
        m["ev_rev_per_growth_pt"] = ev_to_rev / (100 * m["growth"])
    return m


def software_reads(m: dict) -> list[str]:
    reads = []
    r40, r40s = m["rule40"], m["rule40_after_sbc"]
    if r40 is not None:
        if r40 >= 40 and r40s is not None and r40s < 40:
            reads.append(f"clears the Rule of 40 ({r40:.0f}) only by paying staff in stock "
                         f"(after SBC: {r40s:.0f})")
        elif r40 >= 40:
            reads.append(f"clears the Rule of 40 even after stock pay ({r40s:.0f})"
                         if r40s is not None else f"clears the Rule of 40 ({r40:.0f})")
        else:
            reads.append(f"below the Rule of 40 ({r40:.0f}): growth + cash margin is ordinary")
    if m["sbc_pct"] is not None and m["sbc_pct"] >= 0.15:
        reads.append(f"stock-based pay is {m['sbc_pct']:.0%} of revenue: a large real cost "
                     "that FCF does not show")
    if m["dilution"] is not None:
        if m["dilution"] > 0.02:
            reads.append(f"share count up {m['dilution']:.1%} in a year: holders are being "
                         "diluted (buybacks don't offset stock pay)")
        elif m["dilution"] < -0.01:
            reads.append(f"share count down {-m['dilution']:.1%}: buybacks exceed stock pay")
    if m["ev_rev_per_growth_pt"] is not None and m["ev_rev_per_growth_pt"] > EV_REV_PER_GROWTH_HIGH:
        reads.append(f"EV/revenue {m['ev_to_rev']:.1f}x is {m['ev_rev_per_growth_pt']:.2f}x per "
                     "point of growth: priced well ahead of its growth rate")
    return reads


def software_lens(profile, fin: dict | None = None, **ctx) -> dict:
    fin = fin if fin is not None else fetch_financials(profile.ticker)
    a_is, a_cf, a_bs = fin.get("a_is"), fin.get("a_cf"), fin.get("a_bs")
    rev = revenue_series(a_is)
    m = software_math(rev, series(a_cf, "Free Cash Flow"),
                      series(a_cf, "Stock Based Compensation"),
                      series(a_bs, "Ordinary Shares Number", "Share Issued"),
                      series(a_is, "Gross Profit"),
                      (profile.info or {}).get("enterpriseToRevenue"))
    if m["growth"] is None and m["fcf_margin"] is None:
        return {"available": False, "synth": {},
                "lines": ["  SOFTWARE ECONOMICS: annual statements unavailable."]}

    def pct(x):
        return "n/a" if x is None else f"{x:.0%}"
    L = ["  SOFTWARE ECONOMICS (latest fiscal year, statements)",
         f"    revenue growth {pct(m['growth'])} | FCF margin {pct(m['fcf_margin'])} | "
         f"stock pay {pct(m['sbc_pct'])} of revenue | gross margin {pct(m['gross_margin'])}",
         "    Rule of 40: " + ("n/a" if m["rule40"] is None else f"{m['rule40']:.0f}")
         + " | after stock pay: "
         + ("n/a" if m["rule40_after_sbc"] is None else f"{m['rule40_after_sbc']:.0f}")
         + " | net dilution: "
         + ("n/a" if m["dilution"] is None else f"{m['dilution']:+.1%}/yr")]
    if m["ev_to_rev"]:
        L.append(f"    EV/revenue {m['ev_to_rev']:.1f}x"
                 + ("" if m["ev_rev_per_growth_pt"] is None else
                    f" = {m['ev_rev_per_growth_pt']:.2f}x per point of growth"))
    reads = software_reads(m)
    L += [f"    read: {r}" for r in reads]
    L.append("    not available free: net revenue retention, RPO/backlog, customer counts.")
    synth = {}
    if m["rule40"] is not None:
        synth["rule40"] = round(m["rule40"])
    if m["rule40_after_sbc"] is not None:
        synth["rule40_after_sbc"] = round(m["rule40_after_sbc"])
    return {"available": True, "lines": L, "synth": synth}


# --------------------------------------------------------------------------- #
# semiconductors
# --------------------------------------------------------------------------- #
def dio(inventory, cogs, days: float) -> float | None:
    if inventory is None or not cogs or cogs <= 0:
        return None
    return inventory / cogs * days


def semi_math(a_rev, a_cogs, a_inv, a_capex, a_gp, q_rev, q_cogs, q_inv) -> dict:
    """Pure. Annual and quarterly lists, latest first."""
    m = {"dio_now": None, "dio_hist_median": None, "inv_growth": None,
         "rev_growth": None, "gm_now": None, "gm_min": None, "gm_max": None,
         "gm_median": None, "capex_int_now": None, "capex_int_prior": None,
         "basis": None}
    hist = [dio(i, c, 365) for i, c in zip(a_inv, a_cogs)]
    hist = [h for h in hist if h is not None]
    if q_inv and q_cogs and q_inv[0] is not None and q_cogs[0]:
        m["dio_now"] = dio(q_inv[0], q_cogs[0], 91.25)
        m["basis"] = "latest quarter"
    elif hist:
        m["dio_now"] = hist[0]
        m["basis"] = "latest fiscal year"
    if len(hist) >= 2:
        m["dio_hist_median"] = statistics.median(hist)

    # year-on-year: same quarter a year ago if we have 5 quarters, else annual
    if len(q_inv) >= 5 and len(q_rev) >= 5 and None not in (q_inv[0], q_inv[4],
                                                            q_rev[0], q_rev[4]):
        m["inv_growth"], m["rev_growth"] = _growth(q_inv[0], q_inv[4]), _growth(q_rev[0], q_rev[4])
    elif len(a_inv) >= 2 and len(a_rev) >= 2:
        m["inv_growth"] = _growth(a_inv[0], a_inv[1])
        m["rev_growth"] = _growth(a_rev[0], a_rev[1])

    gms = [g / r for g, r in zip(a_gp, a_rev) if g is not None and r]
    if gms:
        m["gm_now"], m["gm_min"], m["gm_max"] = gms[0], min(gms), max(gms)
        m["gm_median"] = statistics.median(gms)
    cap = [abs(c) / r for c, r in zip(a_capex, a_rev) if c is not None and r]
    if len(cap) >= 2:
        m["capex_int_now"] = cap[0]
        m["capex_int_prior"] = statistics.mean(cap[1:])
    return m


def semi_reads(m: dict) -> tuple[list[str], int]:
    """Returns (reads, number of late-cycle flags)."""
    reads, late = [], 0
    ig, rg = m["inv_growth"], m["rev_growth"]
    if ig is not None and rg is not None:
        # compare as a ratio: +107% vs +86% is inventory only 11% ahead of sales,
        # not "21 points"; the gap in growth rates overstates it when both are big
        rel = (1 + ig) / (1 + rg) if rg > -1 else None
    if ig is not None and rg is not None and rel is not None:
        if rel > 1 + INV_VS_SALES:
            late += 1
            reads.append(f"inventory up {ig:.0%} vs revenue up {rg:.0%}: building faster "
                         "than sales (classic late-cycle warning)")
        elif rel < 1 / (1 + INV_VS_SALES):
            reads.append(f"revenue up {rg:.0%} vs inventory up {ig:.0%}: lean inventory "
                         "while sales grow (consistent with an upcycle)")
    if m["dio_now"] is not None and m["dio_hist_median"]:
        ratio = m["dio_now"] / m["dio_hist_median"]
        if ratio > 1.2:
            late += 1
            reads.append(f"inventory days {m['dio_now']:.0f} vs own median "
                         f"{m['dio_hist_median']:.0f}: elevated")
        elif ratio < 0.8:
            reads.append(f"inventory days {m['dio_now']:.0f} vs own median "
                         f"{m['dio_hist_median']:.0f}: lean")
    # a margin "high" means something only if margins have actually moved
    if m["gm_now"] is not None and m["gm_max"] is not None and \
            m["gm_max"] - m["gm_min"] >= GM_MIN_RANGE:
        if m["gm_now"] >= m["gm_max"] - 0.02 and m["gm_now"] > m["gm_median"]:
            late += 1
            reads.append(f"gross margin {m['gm_now']:.0%} at its multi-year high "
                         f"(range {m['gm_min']:.0%}-{m['gm_max']:.0%}): earnings most "
                         "exposed to a turn")
        elif m["gm_now"] <= m["gm_min"] + 0.02:
            reads.append(f"gross margin {m['gm_now']:.0%} at its multi-year low: "
                         "trough-like economics")
    if m["capex_int_now"] is not None and m["capex_int_prior"]:
        if m["capex_int_now"] > 1.5 * m["capex_int_prior"]:
            late += 1
            reads.append(f"capex {m['capex_int_now']:.0%} of revenue vs "
                         f"{m['capex_int_prior']:.0%} before: a capacity build (the supply "
                         "response that ends upcycles)")
    return reads, late


def semiconductor_lens(profile, fin: dict | None = None, **ctx) -> dict:
    fin = fin if fin is not None else fetch_financials(profile.ticker)
    a_is, a_cf, a_bs = fin.get("a_is"), fin.get("a_cf"), fin.get("a_bs")
    q_is, q_bs = fin.get("q_is"), fin.get("q_bs")
    m = semi_math(revenue_series(a_is), series(a_is, "Cost Of Revenue"),
                  series(a_bs, "Inventory"), series(a_cf, "Capital Expenditure"),
                  series(a_is, "Gross Profit"), revenue_series(q_is),
                  series(q_is, "Cost Of Revenue"), series(q_bs, "Inventory"))
    if m["gm_now"] is None and m["dio_now"] is None:
        return {"available": False, "synth": {},
                "lines": ["  SEMICONDUCTOR CYCLE: statements unavailable."]}
    reads, late = semi_reads(m)

    def num(x, fmt):
        return "n/a" if x is None else format(x, fmt)
    L = ["  SEMICONDUCTOR CYCLE (vs the company's own history)",
         f"    inventory days {num(m['dio_now'], '.0f')} ({m['basis'] or 'n/a'}) vs median "
         f"{num(m['dio_hist_median'], '.0f')} | inventory {num(m['inv_growth'], '+.0%')} vs "
         f"revenue {num(m['rev_growth'], '+.0%')} y/y",
         f"    gross margin {num(m['gm_now'], '.0%')} (range {num(m['gm_min'], '.0%')}-"
         f"{num(m['gm_max'], '.0%')}) | capex {num(m['capex_int_now'], '.0%')} of revenue "
         f"vs {num(m['capex_int_prior'], '.0%')} before"]
    L += [f"    read: {r}" for r in reads]
    summary = ("no late-cycle flags" if late == 0 else
               f"{late} late-cycle flag{'s' if late > 1 else ''}")
    L.append(f"    cycle: {summary} — risk context, NOT a timing signal "
             "(timing alpha ~0 in this system).")
    if profile.industry == "Semiconductor Equipment & Materials":
        L.append("    equipment makers follow their customers' capex with a lag; "
                 "watch the chipmakers' capex plans.")
    L.append("    not available free: book-to-bill, channel inventory, wafer starts, "
             "pricing (DRAM/NAND contract prices).")
    return {"available": True, "lines": L, "synth": {"semi_late_cycle_flags": late}}
