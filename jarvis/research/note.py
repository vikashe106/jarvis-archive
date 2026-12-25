"""Research notes that cannot quote a number their evidence does not contain.

The zero-fabrication contract (`docs/RESEARCH_PLAYBOOK.md` §1) says every
number in research comes from a tool call or code run, with its source. Rules
on paper are only as good as the reader's attention. This makes the rule
mechanical:

  1. `build_evidence` collects every figure a note may use -- the fundamentals
     cross-check, the valuation run, the position if held -- each with its
     source, into one JSON file.
  2. `skeleton` writes the note's tables from that file, so the generated part
     is correct by construction, and leaves Thesis and Risks for a person (or
     Claude) to write.
  3. `check` reads the finished note and finds every number in it. Each must be
     a correct rounding of an evidence value, or sit on a line that says
     ASSUMPTION, UNVERIFIED or UNKNOWN. Anything else is reported by line.

**"A correct rounding" is the test, not "close to".** "13.4%" matches an
evidence value in [13.35%, 13.45%); "$17.6B" one in [17.55B, 17.65B). A number
written to more precision than its evidence supports fails. A number derived in
the writer's head -- a difference, a ratio -- fails too, by design: arithmetic
belongs in code, so it goes into the evidence (or is marked UNVERIFIED).

**What is deliberately not counted as a number:** dates, years, accession
numbers, masked account numbers (****0001), identifiers glued to letters
(10-K, Q3, DGS10), and bare integers 0-10 without a unit (list markers,
"10 years", "5 peers").

**Sign:** a number may match an evidence value's magnitude, so "net cash of
$23.2B" matches net debt of -23.2B. That is the one leniency, and it is the
price of letting prose read naturally; the checker cannot tell "cash" from
"debt" in a sentence.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "EXEMPT_MARKERS",
    "Finding",
    "build_evidence",
    "check",
    "extract_numbers",
    "skeleton",
]

EXEMPT_MARKERS = ("ASSUMPTION", "UNVERIFIED", "UNKNOWN")


# ---------------------------------------------------------------------------
# Evidence


def _item(key: str, value: float | None, source: str, unit: str = "") -> dict[str, Any] | None:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return {"key": key, "value": float(value), "unit": unit, "source": source}


def build_evidence(symbol: str, *, valuation: Any = None, crosscheck: Any = None,
                   position: dict[str, Any] | None = None, as_of: str | None = None) -> dict[str, Any]:
    """Flatten every figure the note may cite into one list, each with its source."""
    items: list[dict[str, Any] | None] = []
    notes: list[str] = []
    if valuation is not None:
        v = valuation
        inp = v.inputs
        for key, s, unit in [
            ("price", inp.price, "$"), ("diluted_shares", inp.shares, "shares"),
            ("revenue_ttm", inp.revenue_ttm, "$"), ("net_income_ttm", inp.net_income_ttm, "$"),
            ("operating_cash_flow_ttm", inp.ocf_ttm, "$"), ("capex_ttm", inp.capex_ttm, "$"),
            ("free_cash_flow_ttm", inp.fcf, "$"), ("debt", inp.debt, "$"),
            ("cash_and_investments", inp.cash, "$"), ("net_debt", inp.net_debt, "$"),
            ("market_cap", inp.market_cap, "$"), ("revenue_cagr_3y", inp.revenue_cagr, "ratio"),
            ("beta_weekly_2y", v.beta, "ratio"), ("risk_free_10y", v.rf, "ratio"),
            ("discount_rate", v.discount, "ratio"),
        ]:
            items.append(_item(key, s.value, s.source, unit))
        items.append(_item("equity_risk_premium", v.erp, getattr(v, "erp_source", "ASSUMPTION"), "ratio"))
        from jarvis.research import dcf

        items.append(_item("terminal_growth", dcf.DEFAULT_TERMINAL_GROWTH, "ASSUMPTION", "ratio"))
        items.append(_item("dcf_years", dcf.DEFAULT_YEARS, "ASSUMPTION", "years"))
        if v.refusal:
            notes.append(f"DCF refused: {v.refusal}")
        if v.implied_growth is not None:
            items.append(_item("implied_growth", v.implied_growth,
                               "reverse DCF at the discount rate above", "ratio"))
        if v.central_growth is not None:
            items.append(_item("central_growth", v.central_growth.value, v.central_growth.source, "ratio"))
        if v.grid:
            growths, discounts, cells = v.grid
            for g, row in zip(growths, cells, strict=True):
                for d, cell in zip(discounts, row, strict=True):
                    items.append(_item(f"grid_g{g:.3f}_d{d:.3f}", cell,
                                       f"DCF value per share at growth {g:.1%}, discount {d:.1%} "
                                       f"[ASSUMPTION pair]", "$"))
            items.extend(_item(f"grid_growth_{i}", g, "grid axis [ASSUMPTION]", "ratio")
                         for i, g in enumerate(growths))
            items.extend(_item(f"grid_discount_{i}", d, "grid axis [ASSUMPTION]", "ratio")
                         for i, d in enumerate(discounts))
        from jarvis.research.dcf import median

        for c in v.comps:
            for metric in ("market_cap", "ev_revenue", "pe", "fcf_yield", "net_margin", "revenue_growth"):
                items.append(_item(f"comps.{c.symbol}.{metric}", getattr(c, metric),
                                   f"SEC filings + price, {c.period}", "ratio" if metric != "market_cap" else "$"))
        peers = v.comps[1:]
        for metric in ("ev_revenue", "pe", "fcf_yield", "net_margin", "revenue_growth"):
            items.append(_item(f"comps.median.{metric}", median([getattr(c, metric) for c in peers]),
                               "median of the peers above", "ratio"))
        notes.extend(f"comps skipped {s}" for s in v.skipped)
        notes.extend(inp.notes)
    if crosscheck is not None:
        for c in crosscheck.checks:
            label = f"crosscheck.{c.metric}.{c.period.replace(' ', '_')}"
            items.append(_item(label + ".sec", c.sec, f"{c.status}: {c.sec_source}"))
            items.append(_item(label + ".vendor", c.vendor, f"{c.status}: {c.vendor_source}"))
            if c.status != "AGREE":
                notes.append(f"{c.metric} {c.period}: {c.status}" + (f" ({c.note})" if c.note else ""))
    if position:
        units = {"value": "$", "weight": "ratio", "volatility": "ratio", "beta": "ratio",
                 "correlation": "corr", "risk_share": "ratio", "risk_ratio": "ratio"}
        for key, unit in units.items():
            items.append(_item(f"position.{key}", position.get(key), position.get("_source", "X-ray"), unit))
    return {
        "symbol": symbol.upper(),
        "built": as_of or dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "items": [i for i in items if i is not None],
        "not_checked": notes,
    }


# ---------------------------------------------------------------------------
# Skeleton


def _fmt_money(v: float) -> str:
    a = abs(v)
    if a >= 1e9:
        return f"${v / 1e9:,.2f}B"
    if a >= 1e6:
        return f"${v / 1e6:,.1f}M"
    return f"${v:,.2f}"


def _fmt(item: dict[str, Any]) -> str:
    v, unit = item["value"], item["unit"]
    if unit == "$":
        return _fmt_money(v)
    if unit == "shares":
        return f"{v / 1e9:,.3f}B shares" if abs(v) >= 1e9 else f"{v / 1e6:,.1f}M shares"
    key = item["key"]
    if unit == "ratio" and key.endswith(("ev_revenue", ".pe", "risk_ratio")):
        return f"{v:.1f}x"
    if unit == "ratio" and "beta" in key:
        return f"{v:.2f}"
    if unit == "corr":
        return f"{v:.2f}"
    if unit == "ratio" and key in ("risk_free_10y", "discount_rate"):
        return f"{v:.2%}"
    if unit == "ratio":
        return f"{v:.1%}"
    if unit == "years":
        return f"{v:.0f} years"
    return f"{v:,.4g}"


def skeleton(evidence: dict[str, Any], evidence_path: str, *, title_date: str) -> str:
    by_key = {i["key"]: i for i in evidence["items"]}
    sym = evidence["symbol"]
    out = [f"# {sym}: research note, {title_date}", "",
           f"Evidence: `{evidence_path}`", "",
           "> Every number in this note must be a correct rounding of a value in the evidence file,",
           "> or sit on a line marked ASSUMPTION, UNVERIFIED or UNKNOWN. Verify with",
           "> `jarvis note check <this file>`. This is analysis, not a buy or sell instruction.", ""]

    def table(title: str, keys: Iterable[str]) -> None:
        rows = [by_key[k] for k in keys if k in by_key]
        if not rows:
            return
        out.extend([f"## {title}", "", "| Figure | Value | Source |", "|---|---|---|"])
        for r in rows:
            tag = " (ASSUMPTION)" if "ASSUMPTION" in r["source"] else ""
            out.append(f"| {r['key'].replace('_', ' ')} | {_fmt(r)}{tag} | {r['source']} |")
        out.append("")

    table("Snapshot", ["price", "market_cap", "diluted_shares", "revenue_ttm", "net_income_ttm",
                       "operating_cash_flow_ttm", "capex_ttm", "free_cash_flow_ttm", "debt",
                       "cash_and_investments", "net_debt", "revenue_cagr_3y"])
    table("Discount rate", ["risk_free_10y", "beta_weekly_2y", "equity_risk_premium", "discount_rate",
                            "terminal_growth", "dcf_years"])
    if "implied_growth" in by_key:
        out.extend(["## What the price implies", "",
                    f"At a {_fmt(by_key['discount_rate'])} discount rate, today's price implies year-1 "
                    f"free-cash-flow growth of {_fmt(by_key['implied_growth'])}, fading to "
                    f"{_fmt(by_key['terminal_growth'])} (ASSUMPTION) over {_fmt(by_key['dcf_years'])}.", ""])
    cc = [i for i in evidence["items"] if i["key"].startswith("crosscheck.") and i["key"].endswith(".sec")]
    if cc:
        out.extend(["## Filing figures and their second source", "",
                    "| Figure | SEC | Vendor | Status |", "|---|---|---|---|"])
        for i in cc:
            base = i["key"][:-4]
            vendor = by_key.get(base + ".vendor")
            metric = base.split(".")[1]
            fmt = (lambda x: f"${x:,.2f}") if "eps" in metric else (
                lambda x: f"{x / 1e9:,.3f}B" if "shares" in metric else _fmt_money(x))
            out.append(f"| {base[11:].replace('_', ' ')} | {fmt(i['value'])} | "
                       f"{fmt(vendor['value']) if vendor else 'UNKNOWN'} | {i['source'].split(':')[0]} |")
        out.append("")
    comps = sorted({i["key"].split(".")[1] for i in evidence["items"] if i["key"].startswith("comps.")})
    if comps:
        out.extend(["## Comparables", "", "| Symbol | EV/revenue | P/E | FCF yield | Net margin | Revenue 3y |",
                    "|---|---|---|---|---|---|"])
        order = [sym] + [c for c in comps if c not in (sym, "median")] + (["median"] if "median" in comps else [])
        for c in order:
            def cell(metric: str, kind: str, c: str = c) -> str:
                it = by_key.get(f"comps.{c}.{metric}")
                if it is None:
                    return "-"
                return f"{it['value']:.1f}x" if kind == "x" else f"{it['value']:.1%}"
            out.append(f"| {c} | {cell('ev_revenue', 'x')} | {cell('pe', 'x')} | {cell('fcf_yield', '%')} | "
                       f"{cell('net_margin', '%')} | {cell('revenue_growth', '%')} |")
        out.append("")
    if any(k.startswith("position.") for k in by_key):
        table("Your position", [k for k in by_key if k.startswith("position.")])
    out.extend(["## Thesis", "",
                "<!-- Write here. Use only numbers from the tables above, or mark the line "
                "ASSUMPTION / UNVERIFIED / UNKNOWN. -->", "",
                "## Risks", "", "<!-- Same rule. -->", "",
                "## What was not checked", ""])
    out.extend(f"- {n}" for n in evidence["not_checked"]) if evidence["not_checked"] else out.append(
        "- Nothing flagged by the tools; that is not the same as everything being checked.")
    out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# The checker

_NUMBER = re.compile(
    r"(?<![\w.\-/*])"            # not glued to a word, decimal, hyphen, slash or mask
    r"(?P<neg>[-−])?(?P<cur>\$)?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<suf>%|\s?(?:B|M|K|bn|x|bp)\b)?"
    r"(?![\w\-/]|\.\d)"
)
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{10}-\d{2}-\d{6}\b")
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_CODE = re.compile(r"`[^`]*`")


@dataclass(frozen=True)
class Token:
    text: str
    value: float
    tolerance: float


@dataclass(frozen=True)
class Finding:
    line: int
    text: str
    token: str


def extract_numbers(line: str) -> list[Token]:
    """Numbers a reader would take as claims, in natural units (0.134 for 13.4%)."""
    line = _DATE.sub(" ", _CODE.sub(" ", line))
    out = []
    for m in _NUMBER.finditer(line):
        raw, suf = m.group("num"), (m.group("suf") or "").strip()
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        value = float(raw.replace(",", ""))
        if not suf and not m.group("cur"):
            if "." not in raw and (value <= 10 or 1900 <= value <= 2100):
                continue  # list markers, "10 years", years
        scale = {"%": 0.01, "B": 1e9, "bn": 1e9, "M": 1e6, "K": 1e3, "bp": 1e-4}.get(suf, 1.0)
        half_ulp = 0.5 * 10 ** (-decimals) * scale
        sign = -1.0 if m.group("neg") else 1.0
        out.append(Token(m.group(0).strip(), sign * value * scale, half_ulp * 1.0001))
    return out


def _matches(token: Token, values: list[float]) -> bool:
    return any(abs(abs(token.value) - abs(v)) <= token.tolerance for v in values)


def check(note_text: str, evidence: dict[str, Any]) -> tuple[list[Finding], int, int]:
    """Unsupported numbers in a note, plus counts of numbers checked and exempt lines."""
    values = [float(i["value"]) for i in evidence["items"]]
    # Numbers inside a source string are tool output too ("104 weekly returns",
    # the two revenue figures behind a CAGR), so they count as evidence.
    for i in evidence["items"]:
        values.extend(t.value for t in extract_numbers(str(i.get("source", ""))))
    findings: list[Finding] = []
    checked = exempt = 0
    text = _COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), note_text)
    for n, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith(("Evidence:", ">")):
            continue
        tokens = extract_numbers(line)
        if not tokens:
            continue
        if any(marker in line for marker in EXEMPT_MARKERS):
            exempt += 1
            continue
        for t in tokens:
            checked += 1
            if not _matches(t, values):
                findings.append(Finding(n, line.strip(), t.text))
    return findings, checked, exempt


def write_bundle(evidence: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evidence, indent=1, default=str), encoding="utf-8")


def evidence_path_from(note_text: str) -> str | None:
    m = re.search(r"^Evidence:\s*`([^`]+)`", note_text, re.M)
    return m.group(1) if m else None


def finding_dict(f: Finding) -> dict[str, Any]:
    return asdict(f)
