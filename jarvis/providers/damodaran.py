"""Aswath Damodaran's cost-of-capital data (NYU Stern), as a cited DCF input.

Two of a DCF's assumptions now have a named, published source instead of a
constant in code:

  equity risk premium   the US ERP from "Country Default Spreads and Risk
                        Premiums" (ctryprem.html), updated each January
  industry beta         the average levered beta of the industry, from "Cost
                        of Equity and Capital (US)" (wacc.html)

An industry beta is steadier than a two-year regression on one stock: it pools
dozens of firms, so a single odd year (CF Industries at -0.97, which priced it
as safer than Treasuries) no longer sets the discount rate.

**The SEC-to-Damodaran mapping is ours and approximate.** Damodaran classifies
companies himself; the SEC's SIC code is the nearest free classification
JARVIS has, and `industry_for_sic` maps one onto the other. Where no mapping
exists the caller falls back to the regression beta and says so. Every use
cites the industry name and Damodaran's own update date.

Network only in `refresh`; everything else reads the cached JSON. Tests never
touch the network (sockets are blocked suite-wide).
"""

from __future__ import annotations

import datetime as dt
import io
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

__all__ = ["industry_for_sic", "load", "parse_country_premiums", "parse_wacc", "refresh"]

BASE = "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/"
WACC_URL = BASE + "wacc.html"
CTRY_URL = BASE + "ctryprem.html"
CACHE_NAME = "damodaran.json"


def _norm(name: str) -> str:
    return re.sub(r"\s+", " ", str(name)).strip()


def _pct(x: Any) -> float | None:
    try:
        return float(str(x).replace("%", "").strip()) / 100
    except ValueError:
        return None


def _num(x: Any) -> float | None:
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return None


def _text(page: str) -> str:
    import html

    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", page)))


def parse_wacc(page: str) -> dict[str, Any]:
    """Industry rows from wacc.html: beta, cost of equity, capital structure."""
    import pandas as pd

    table = pd.read_html(io.StringIO(page))[0]
    header = [_norm(h) for h in table.iloc[0].tolist()]
    col = {h: i for i, h in enumerate(header)}
    out: dict[str, dict[str, float | None]] = {}
    for row in table.iloc[1:].itertuples(index=False):
        name = _norm(row[0])
        if not name or name.lower().startswith("total"):
            continue
        out[name] = {
            "firms": _num(row[col["Number of Firms"]]),
            "beta": _num(row[col["Beta"]]),
            "cost_of_equity": _pct(row[col["Cost of Equity"]]),
            "debt_to_capital": _pct(row[col["D/(D+E)"]]),
            "cost_of_capital": _pct(row[col["Cost of Capital"]]),
        }
    m = re.search(r"Last Updated in ([A-Za-z]+ \d{4})", _text(page))
    return {"industries": out, "updated": m.group(1) if m else "UNKNOWN"}


def parse_country_premiums(page: str, country: str = "United States") -> dict[str, Any]:
    """The total equity risk premium for one country, from ctryprem.html."""
    import pandas as pd

    for table in pd.read_html(io.StringIO(page)):
        header = [_norm(h) for h in table.iloc[0].tolist()]
        if "Country" not in header or "Equity Risk Premium" not in header:
            continue
        erp_col = header.index("Equity Risk Premium")
        for row in table.iloc[1:].itertuples(index=False):
            if _norm(row[0]) == country:
                m = re.search(r"Last updated: ([A-Za-z]+ \d{1,2}, \d{4})", _text(page))
                return {"country": country, "erp": _pct(row[erp_col]),
                        "updated": m.group(1) if m else "UNKNOWN"}
    raise ValueError(f"{country} not found in the country premium table")


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "JARVIS research (personal, non-commercial)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", errors="replace")


def refresh(reference_dir: Path, *, fetch=_get) -> dict[str, Any]:
    """Download both pages, parse them, and write the cache. Returns the cache."""
    wacc = parse_wacc(fetch(WACC_URL))
    ctry = parse_country_premiums(fetch(CTRY_URL))
    data = {
        "fetched": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "source": "Aswath Damodaran, NYU Stern (pages.stern.nyu.edu/~adamodar)",
        "erp": ctry["erp"], "erp_updated": ctry["updated"], "erp_url": CTRY_URL,
        "industries": wacc["industries"], "industries_updated": wacc["updated"], "industries_url": WACC_URL,
    }
    reference_dir.mkdir(parents=True, exist_ok=True)
    (reference_dir / CACHE_NAME).write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data


def load(reference_dir: Path) -> dict[str, Any] | None:
    try:
        return json.loads((reference_dir / CACHE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# SIC to Damodaran industry. Exact four-digit codes first, then the first three
# digits, then the first two. Ours, approximate, and printed with every use.

_SIC4 = {
    "3674": "Semiconductor", "3559": "Semiconductor Equip", "3827": "Semiconductor Equip",
    "7372": "Software (System & Application)", "7370": "Computer Services", "7371": "Computer Services",
    "7373": "Computer Services", "7374": "Information Services", "7389": "Business & Consumer Services",
    "3570": "Computers/Peripherals", "3571": "Computers/Peripherals", "3572": "Computers/Peripherals",
    "3575": "Computers/Peripherals", "3577": "Computers/Peripherals", "3576": "Telecom. Equipment",
    "3661": "Telecom. Equipment", "3663": "Telecom. Equipment", "3669": "Telecom. Equipment",
    "4812": "Telecom (Wireless)", "4813": "Telecom. Services", "4899": "Telecom. Services",
    "4841": "Cable TV", "4833": "Broadcasting", "7310": "Advertising", "7311": "Advertising",
    "2834": "Drugs (Pharmaceutical)", "2833": "Drugs (Pharmaceutical)", "2836": "Drugs (Biotechnology)",
    "2835": "Healthcare Products", "3841": "Healthcare Products", "3842": "Healthcare Products",
    "3845": "Healthcare Products", "3826": "Healthcare Products", "8071": "Healthcare Support Services",
    "8062": "Hospitals/Healthcare Facilities", "8060": "Hospitals/Healthcare Facilities",
    "2111": "Tobacco", "2100": "Tobacco", "2844": "Household Products",
    "2086": "Beverage (Soft)", "2080": "Beverage (Alcoholic)", "2082": "Beverage (Alcoholic)",
    "2084": "Beverage (Alcoholic)", "2085": "Beverage (Alcoholic)",
    "1311": "Oil/Gas (Production and Exploration)", "2911": "Oil/Gas (Integrated)",
    "1381": "Oilfield Svcs/Equip.", "1389": "Oilfield Svcs/Equip.", "4922": "Oil/Gas Distribution",
    "4923": "Oil/Gas Distribution", "4610": "Oil/Gas Distribution", "4612": "Oil/Gas Distribution",
    "4911": "Utility (General)", "4931": "Utility (General)", "4932": "Utility (General)",
    "4991": "Power", "4941": "Utility (Water)", "1221": "Coal & Related Energy",
    "6798": "R.E.I.T.", "7011": "Hotel/Gaming", "6500": "Real Estate (General/Diversified)",
    "6531": "Real Estate (Operations & Services)", "6331": "Insurance (Prop/Cas.)",
    "6311": "Insurance (Life)", "6411": "Insurance (General)", "6211": "Brokerage & Investment Banking",
    "6282": "Investments & Asset Management", "5812": "Restaurant/Dining",
    "5411": "Retail (Grocery and Food)", "5412": "Retail (Grocery and Food)",
    "5311": "Retail (General)", "5331": "Retail (General)", "5399": "Retail (General)",
    "3711": "Auto & Truck", "3714": "Auto Parts", "3721": "Aerospace/Defense",
    "3724": "Aerospace/Defense", "3728": "Aerospace/Defense", "3812": "Aerospace/Defense",
    "4512": "Air Transport", "4513": "Air Transport", "4011": "Transportation (Railroads)",
    "4213": "Trucking", "4412": "Shipbuilding & Marine", "4400": "Shipbuilding & Marine",
    "1040": "Precious Metals", "3312": "Steel", "8200": "Education", "1531": "Homebuilding",
    "2873": "Chemical (Basic)", "2874": "Chemical (Basic)", "2870": "Chemical (Basic)",
}
_SIC3 = {
    "367": "Electronics (General)", "357": "Computers/Peripherals", "366": "Telecom. Equipment",
    "737": "Computer Services", "283": "Drugs (Pharmaceutical)", "384": "Healthcare Products",
    "131": "Oil/Gas (Production and Exploration)", "602": "Banks (Regional)", "603": "Banks (Regional)",
    "633": "Insurance (Prop/Cas.)", "632": "Insurance (General)", "581": "Restaurant/Dining",
    "590": "Retail (Special Lines)", "599": "Retail (Special Lines)", "594": "Retail (Special Lines)",
    "596": "Retail (Special Lines)", "565": "Apparel", "566": "Shoe", "791": "Recreation",
    "799": "Recreation", "870": "Business & Consumer Services", "874": "Business & Consumer Services",
    "350": "Machinery", "351": "Machinery", "352": "Machinery", "353": "Machinery", "354": "Machinery",
    "355": "Machinery", "356": "Machinery", "369": "Electrical Equipment", "362": "Electrical Equipment",
    "100": "Metals & Mining", "109": "Metals & Mining", "470": "Transportation", "473": "Transportation",
    "200": "Food Processing", "201": "Food Processing", "202": "Food Processing", "203": "Food Processing",
    "204": "Food Processing", "209": "Food Processing", "280": "Chemical (Basic)", "281": "Chemical (Basic)",
    "282": "Chemical (Diversified)", "286": "Chemical (Basic)", "289": "Chemical (Specialty)",
    "170": "Engineering/Construction", "160": "Engineering/Construction",
}
_SIC2 = {"60": "Banks (Regional)", "62": "Brokerage & Investment Banking", "63": "Insurance (General)",
         "49": "Utility (General)", "48": "Telecom. Services", "13": "Oil/Gas (Production and Exploration)"}


def industry_for_sic(sic: str | int | None) -> str | None:
    s = str(sic or "").strip()
    if not s.isdigit():
        return None
    s = s.zfill(4)
    return _SIC4.get(s) or _SIC3.get(s[:3]) or _SIC2.get(s[:2])


def industry_beta(data: dict[str, Any], sic: str | int | None) -> tuple[float, str] | None:
    """(beta, source) for a SIC code, or None when unmapped or missing."""
    name = industry_for_sic(sic)
    if name is None:
        return None
    row = data.get("industries", {}).get(name)
    if not row or row.get("beta") is None:
        return None
    return float(row["beta"]), (f"Damodaran {data.get('industries_updated')} industry beta "
                                f"{row['beta']:.2f} ({name}; SIC {sic} mapped by JARVIS)")
