"""Sector classification for funds, which SIC cannot provide.

SIC codes describe what a company does. A fund does not do anything -- it holds
things that do -- so EDGAR files the sector ETFs under investment offices or
under nothing at all, and `sector_for` correctly returns UNKNOWN for every one
of them.

That is a hole exactly where it hurts most, and it was found by running the new
sector limit against the real account rather than by reading the code. The book
held XLE and XLV, the Energy and Health Care Select SPDRs, and both landed in
UNKNOWN. A concentration limit that cannot classify a *sector fund* is blind to
the most explicit sector exposure it is possible to hold: buying XLE is a purer
energy bet than buying any single energy company.

The same run showed the other half of the problem. VOO was 34.7% of the book and
counted toward the same UNKNOWN bucket, which then breached the 35% limit. But
VOO is not a sector concentration -- it is the market. Treating a total-market
fund as an unclassified sector bet would block trades to fix a concentration
that does not exist, and an operator who sees the limit fire for a bad reason
learns to ignore it.

So funds get three outcomes rather than two:

  a named sector      counts toward that sector's limit, like any holding in it
  DIVERSIFIED         broad exposure; not a sector bet, exempt from the limit
  UNKNOWN             genuinely unclassified, and treated conservatively

The list is curated and short on purpose. There is no free authoritative
mapping from ticker to fund mandate, so this covers the funds a long-only US
swing book at this broker would plausibly hold and admits ignorance about the
rest. A wrong entry here silently mis-states concentration, which is worse than
an absent one, so growth should come from checking prospectuses rather than from
guessing at tickers.
"""

from __future__ import annotations

__all__ = [
    "DIVERSIFIED",
    "ETF_SECTORS",
    "fund_sector",
    "is_fund",
]

# Not a sector. A broad-market or multi-sector fund spreads exposure by
# construction, and counting it against a single-sector limit measures the
# opposite of what the limit exists to control.
DIVERSIFIED = "DIVERSIFIED"

ETF_SECTORS: dict[str, str] = {
    # -- Select Sector SPDRs: the canonical single-sector funds -------------
    "XLE": "Energy",
    "XLF": "Financials",
    "XLK": "Technology",
    "XLV": "Healthcare",
    "XLI": "Industrials",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLU": "Utilities",
    "XLB": "Materials",
    "XLRE": "Real Estate",
    "XLC": "Communication Services",
    # -- Vanguard sector funds ----------------------------------------------
    "VDE": "Energy",
    "VFH": "Financials",
    "VGT": "Technology",
    "VHT": "Healthcare",
    "VIS": "Industrials",
    "VCR": "Consumer Discretionary",
    "VDC": "Consumer Staples",
    "VPU": "Utilities",
    "VAW": "Materials",
    "VNQ": "Real Estate",
    "VOX": "Communication Services",
    # -- Other common single-sector funds ------------------------------------
    "SMH": "Technology",
    "SOXX": "Technology",
    "IGV": "Technology",
    "XBI": "Healthcare",
    "IBB": "Healthcare",
    "IHI": "Healthcare",
    "KRE": "Financials",
    "KBE": "Financials",
    "OIH": "Energy",
    "XOP": "Energy",
    "GDX": "Materials",
    "GDXJ": "Materials",
    "ITB": "Consumer Discretionary",
    "XHB": "Consumer Discretionary",
    "JETS": "Industrials",
    "ITA": "Industrials",
    # -- Broad market and multi-sector: exposure, not concentration ---------
    "SPY": DIVERSIFIED,
    "VOO": DIVERSIFIED,
    "IVV": DIVERSIFIED,
    "QQQ": DIVERSIFIED,
    "DIA": DIVERSIFIED,
    "IWM": DIVERSIFIED,
    "IWB": DIVERSIFIED,
    "VTI": DIVERSIFIED,
    "VT": DIVERSIFIED,
    "VXUS": DIVERSIFIED,
    "EFA": DIVERSIFIED,
    "EEM": DIVERSIFIED,
    "IEFA": DIVERSIFIED,
    "IEMG": DIVERSIFIED,
    "RSP": DIVERSIFIED,
    "SCHD": DIVERSIFIED,
    "VIG": DIVERSIFIED,
    "VYM": DIVERSIFIED,
    "MDY": DIVERSIFIED,
    "VB": DIVERSIFIED,
    "VO": DIVERSIFIED,
    # QQQ is heavily technology-weighted and is still a multi-sector index
    # fund. Calling it Technology would be a judgement about weights rather
    # than about mandate, and the limit is written about mandate.
    # -- Bonds, commodities and the long-only hedges -------------------------
    # Not equity sector exposure at all. DIVERSIFIED rather than a sector,
    # because a sector cap is the wrong instrument for measuring them; duration
    # and commodity risk belong to limits that do not exist yet.
    "TLT": DIVERSIFIED,
    "IEF": DIVERSIFIED,
    "SHY": DIVERSIFIED,
    "BND": DIVERSIFIED,
    "AGG": DIVERSIFIED,
    "LQD": DIVERSIFIED,
    "HYG": DIVERSIFIED,
    "TIP": DIVERSIFIED,
    "GLD": DIVERSIFIED,
    "SLV": DIVERSIFIED,
    "IAU": DIVERSIFIED,
    "DBC": DIVERSIFIED,
    "USO": "Energy",
    # -- Inverse equity ETFs -------------------------------------------------
    # The only shorting available on a long-only agentic account. Broad-index
    # inverse exposure, so DIVERSIFIED for the same reason the long versions
    # are -- though note their measured decay of 0.10-0.17%/month makes them a
    # cost to carry rather than a free hedge.
    "SH": DIVERSIFIED,
    "PSQ": DIVERSIFIED,
    "RWM": DIVERSIFIED,
    "DOG": DIVERSIFIED,
}


def is_fund(symbol: str) -> bool:
    """Whether this ticker is a fund we have a mandate for.

    Deliberately not "is this an ETF". We can only answer for the funds on the
    curated list, and pretending otherwise would put confidence behind a guess.
    """
    return symbol.strip().upper() in ETF_SECTORS


def fund_sector(symbol: str) -> str | None:
    """The sector a fund concentrates in, `DIVERSIFIED`, or None if unlisted.

    None rather than UNKNOWN so a caller can tell "this is a fund with broad
    exposure" from "we have never heard of this ticker". Collapsing the two
    would mean an unrecognised fund silently inherits the exemption that
    DIVERSIFIED carries, and the exemption is the part worth being careful
    about: it is the one answer that makes a limit *not* apply.
    """
    return ETF_SECTORS.get(symbol.strip().upper())
