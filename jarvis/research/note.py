"""Bind generated research sections to their evidence and check individual prose claims.

Editable numeric claims use one explicit key per line, optionally preceded by
its symbol. Prefix a single unsupported claim with UNVERIFIED: or ASSUMPTION:.
Source citations never supply additional numeric evidence.
"""

from __future__ import annotations

import datetime as dt
import hashlib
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
    "bind_evidence",
    "bind_report",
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
    for obj in (valuation, crosscheck, getattr(valuation, "inputs", None)):
        if obj is not None and obj.symbol.upper() != symbol.upper():
            raise ValueError("company does not match evidence symbol")
    if position and position.get("symbol", symbol).upper() != symbol.upper():
        raise ValueError("position does not match evidence symbol")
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
            unit = "shares" if "shares" in c.metric else "$"
            for field, value, src in (("sec", c.sec, c.sec_source), ("vendor", c.vendor, c.vendor_source)):
                item = _item(f"{label}.{field}", value, f"{c.status}: {src}", unit)
                if item:
                    item["fiscal_period"] = c.period
                    if unit == "$":
                        item["currency"] = crosscheck.currency
                    items.append(item)
            if c.status != "AGREE":
                notes.append(f"{c.metric} {c.period}: {c.status}" + (f" ({c.note})" if c.note else ""))
    if position:
        units = {"value": "$", "weight": "ratio", "volatility": "ratio", "beta": "ratio",
                 "correlation": "corr", "risk_share": "ratio", "risk_ratio": "ratio"}
        for key, unit in units.items():
            items.append(_item(f"position.{key}", position.get(key), position.get("_source", "X-ray"), unit))
    for item in items:
        if item and item["key"] in {"revenue_ttm", "net_income_ttm", "operating_cash_flow_ttm",
                                    "capex_ttm", "free_cash_flow_ttm", "cash_and_investments", "net_debt", "debt"}:
            item["currency"] = valuation.inputs.currency
            if item["key"] in {"cash_and_investments", "net_debt", "debt"}:
                item["fiscal_period"] = str(valuation.inputs.balance_date or "") or None
    return bind_evidence({
        "symbol": symbol.upper(),
        "note_date": as_of[:10] if as_of else dt.date.today().isoformat(),
        "built": as_of or dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "items": [i for i in items if i is not None],
        "not_checked": notes,
    })


# ---------------------------------------------------------------------------
# Skeleton


def _fmt_money(v: float) -> str:
    a = abs(v)
    if a >= 1e9:
        return f"${v / 1e9:,.2f}B"
    if a >= 1e6:
        return f"${v / 1e6:,.1f}M"
    return f"${v:,.2f}"


def _currency_prefix(item: dict[str, Any]) -> str:
    currency = item.get("currency", "USD")
    return "$" if currency == "USD" else f"{currency or 'UNKNOWN'} "


def _fmt(item: dict[str, Any]) -> str:
    v, unit = item["value"], item["unit"]
    if unit == "$":
        return _fmt_money(v).replace("$", _currency_prefix(item))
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
           "> Write one numeric claim per line using the evidence key then its value.",
           "> Prefix one unsupported claim with ASSUMPTION: or UNVERIFIED:. Verify with",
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
                lambda x, metric=metric: f"{x / 1e9:,.3f}B" if "shares" in metric else _fmt_money(x))
            sec_value = fmt(i["value"]).replace("$", _currency_prefix(i))
            vendor_value = fmt(vendor["value"]).replace("$", _currency_prefix(vendor)) if vendor else "UNKNOWN"
            out.append(f"| {base[11:].replace('_', ' ')} | {sec_value} | {vendor_value} | {i['source'].split(':')[0]} |")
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
                "<!-- Write here. Use only numbers from the tables above, or prefix one claim with "
                "ASSUMPTION: or UNVERIFIED:. -->", "",
                "## Risks", "", "<!-- Same rule. -->", "",
                "## What was not checked", ""])
    out.extend(f"- {n}" for n in evidence["not_checked"]) if evidence["not_checked"] else out.append(
        "- Nothing flagged by the tools; that is not the same as everything being checked.")
    out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# The checker

def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, default=str, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def bind_evidence(evidence: dict[str, Any], *, as_of: str | None = None) -> dict[str, Any]:
    """Freeze the supplied evidence at ingestion. This is not provider authentication."""
    built = evidence.setdefault("built", dt.datetime.now(dt.UTC).isoformat(timespec="seconds"))
    evidence["as_of"] = as_of or built[:10]
    symbol = evidence["symbol"]
    for item in evidence["items"]:
        key = item["key"]
        company, metric = symbol, key
        if symbol in {"PIPELINE", "HOLDINGS"} and "." in key:
            scope, suffix = key.split(".", 1)
            if scope.isupper():
                company, metric = scope, suffix
        if metric.startswith("comps."):
            company, metric = metric[6:].rsplit(".", 1)
        period = re.search(r"(?:TTM|FY) to \d{4}-\d\d-\d\d", str(item["source"]))
        item.setdefault("company", company)
        item.setdefault("metric", metric)
        item.setdefault("currency", "USD" if item["unit"] == "$" else None)
        item.setdefault("fiscal_period", period[0] if period else None)
        item.setdefault("retrieved_at", None)  # provider fetch time may be unavailable
        item.setdefault("ingested_at", built)
        formula = {"market_cap": "price * diluted_shares", "net_debt": "debt - cash_and_investments",
                   "free_cash_flow_ttm": "operating_cash_flow_ttm - capex_ttm",
                   "implied_growth": "reverse DCF at the cited discount rate"}.get(metric)
        item.setdefault("transformation", formula or "signed value, scaled and rounded for display")
    evidence["binding"] = _digest({k: v for k, v in evidence.items() if k != "binding"})
    return evidence


def bind_report(evidence: dict[str, Any], report: str, *, as_of: str) -> None:
    """Pin an immutable generated report to its bundle, including headers and source text."""
    evidence["report_lines"] = _report_lines(report)
    bind_evidence(evidence, as_of=as_of)


def _report_lines(text: str) -> list[str]:
    return [_digest(re.sub(r"^# Holdings review: \*{4}\d{4},", "# Holdings review: ****,", line))
            for line in text.splitlines() if not _HEADER.fullmatch(line)]


_NUMBER = re.compile(
    r"(?<![\w.\-/])(?P<sign>[-+\u2212])?(?P<cur>[$€£¥])?(?P<inner>[-+\u2212])?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?P<suf>%|\s?(?:B|M|K|bn|x|bps?|million|billion|trillion|T)\b)?"
    r"(?![\w\-/]|\.\d)"
)
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{10}-\d{2}-\d{6}\b")
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_HEADER = re.compile(r"Evidence:\s*`[^`\n]+\.json`|Evidence: `\{EVIDENCE\}`")
_MARKER = re.compile(r"\b(?:ASSUMPTION|UNVERIFIED|UNKNOWN)\s*:\s*[^;|.!?\d]*$")


@dataclass(frozen=True)
class Token:
    text: str
    value: float
    tolerance: float
    unit: str
    start: int
    end: int


@dataclass(frozen=True)
class Finding:
    line: int
    text: str
    token: str


def extract_numbers(line: str, *, include_counts: bool = False) -> list[Token]:
    """Keep offsets so an explicit exemption applies to exactly one claim."""
    line = _DATE.sub(lambda m: " " * len(m[0]), line)
    line = re.sub(r"\*{4}\d{4}\b", " " * 8, line)
    out = []
    for m in _NUMBER.finditer(line):
        raw, suf = m["num"], (m["suf"] or "").strip()
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        value = float(raw.replace(",", ""))
        if not suf and not m["cur"] and not include_counts and "." not in raw and (
            value <= 10 or 1900 <= value <= 2100
        ):
            continue
        scale = {"%": .01, "B": 1e9, "bn": 1e9, "M": 1e6, "K": 1e3, "bp": 1e-4,
                 "bps": 1e-4, "million": 1e6, "billion": 1e9, "T": 1e12, "trillion": 1e12}.get(suf, 1.0)
        sign = -1 if (m["sign"] or m["inner"]) in ("-", "\u2212") else 1
        unit = m["cur"] or ({"%": "%", "bp": "%", "bps": "%", "x": "x"}.get(suf, ""))
        if (m["sign"] and m["inner"]) or (m["cur"] and suf in ("%", "bp", "bps", "x")):
            unit = "invalid"
        out.append(Token(m[0], sign * value * scale, .5 * 10 ** (-decimals) * scale, unit, *m.span()))
    return out


def _matches(token: Token, item: dict[str, Any]) -> bool:
    unit, key = item["unit"], item["key"]
    if unit == "ratio":
        if key.endswith(("ev_revenue", ".pe", "risk_ratio")):
            unit = "x"
        elif "beta" in key or key.endswith((".score", ".safety", ".DR", ".eff_bets")):
            unit = ""
        else:
            unit = "%"
    if unit in ("corr", "count", "level", "shares", "years"):
        unit = ""
    if unit == "$" and item.get("currency", "USD") != "USD":
        return False
    value = float(item["value"])
    return (unit == token.unit and math.isfinite(value)
            and math.copysign(1, token.value) == math.copysign(1, value)
            and abs(token.value - value) <= token.tolerance + math.ulp(value))


def _prose_match(line: str, token: Token, evidence: dict[str, Any]) -> bool:
    # A small explicit grammar avoids guessing the subject or scope of free prose.
    prefix = line[:token.start].strip().removeprefix("- ").strip()
    prefix = re.sub(r"(?:\s+(?:is|was|of)|[:=])$", "", prefix, flags=re.I).strip().lower()
    suffix = line[token.end:].strip().rstrip(".").strip()
    candidates = []
    for item in evidence["items"]:
        name = item["key"].lower()
        labels = {name, name.replace("_", " ")}
        labels |= {f"{evidence['symbol'].lower()} {label}" for label in labels}
        if prefix in labels and suffix == (item["unit"] if item["unit"] in ("shares", "years") else ""):
            candidates.append(item)
    return len(candidates) == 1 and bool(candidates[0].get("source")) and _matches(token, candidates[0])


def _report_claims(text: str, evidence: dict[str, Any]) -> tuple[list[Finding], int]:
    """Independently map quantitative rows to evidence keys, never to the value pool."""
    items = {item["key"]: item for item in evidence["items"]}
    findings = []
    checked = 0
    symbol = ""
    for n, line in enumerate(text.splitlines(), 1):
        cells: list[tuple[str, str]] = []
        keys: list[str] = []
        if evidence["symbol"] == "PIPELINE":
            if line.startswith("| ") and line.count("|") == 13 and not line.startswith("| Holding |"):
                row = [c.strip() for c in line.strip("|").split("|")]
                for index, metric in ((1, "weight"), (2, "risk_share"), (4, "score"), (7, "pe"),
                                      (8, "fcf_yield"), (9, "implied"), (10, "rev_cagr"), (11, "safety")):
                    if row[index] != "-":
                        cells.append((f"{row[0]}.{metric}", row[index]))
            elif line.startswith("Universe "):
                keys = ["universe", "candidates", "scored", "account"]
            elif line.startswith("Volatility "):
                keys = ["book.vol", "book.DR", "book.eff_bets", "book.max_risk_share"]
                if "UNKNOWN" not in line:
                    keys.append("book.beta_spy")
            elif line.startswith("Hindsight stress:"):
                keys = ["stress.1 month", "stress.3 months"]
                line = line.replace("1 month ", "").replace("3 months ", "")
        elif line.startswith("## "):
            symbol = line[3:]
        elif line.startswith("Account value "):
            keys = ["account.total_value"]
        elif line.startswith("- ") and " of the account" in line and "not checked:" not in line:
            keys = [f"{symbol}.position.weight"]
            if "analysed risk" in line:
                keys.append(f"{symbol}.position.risk_share")
            if "its weight" in line:
                keys.append(f"{symbol}.position.risk_ratio")
        elif line.startswith("- filing figures:"):
            keys = [f"{symbol}.filings.agree", f"{symbol}.filings.total"]
        elif line.startswith("- the price implies"):
            keys = [f"{symbol}.implied_growth"]
            if "revenue grew" in line:
                keys.append(f"{symbol}.revenue_cagr_3y")
        elif line.startswith(("- P/E ", "- FCF yield ")):
            for label, metric in (("P/E ", "pe"), ("FCF yield ", "fcf_yield")):
                if label in line:
                    keys.extend([f"{symbol}.comps.{symbol}.{metric}", f"{symbol}.comps.median.{metric}"])
        if keys:
            tokens = extract_numbers(line, include_counts=True)
            if len(keys) != len(tokens):
                findings.append(Finding(n, line, "claim count"))
                continue
            cells.extend((key, token.text) for key, token in zip(keys, tokens, strict=True))
        for key, cell in cells:
            checked += 1
            tokens = extract_numbers(cell, include_counts=True)
            if key not in items or len(tokens) != 1 or tokens[0].text != cell or not _matches(tokens[0], items[key]):
                findings.append(Finding(n, line, key))
    return findings, checked


def check(note_text: str, evidence: dict[str, Any]) -> tuple[list[Finding], int, int]:
    """Check generated sections against their bundle and editable prose claim by claim."""
    findings: list[Finding] = []
    checked = exempt = 0
    if any("ingested_at" in i for i in evidence["items"]) and not evidence.get("binding"):
        return [Finding(1, "Missing evidence binding", "binding")], 0, 0
    if "binding" in evidence and evidence["binding"] != _digest(
        {k: v for k, v in evidence.items() if k != "binding"}
    ):
        return [Finding(1, "Evidence metadata or values changed", "binding")], 0, 0
    if evidence["symbol"] in {"PIPELINE", "HOLDINGS"}:
        actual = _report_lines(note_text)
        expected = evidence.get("report_lines", [])
        if not evidence.get("binding") or actual != expected:
            lines = [(n, s) for n, s in enumerate(note_text.splitlines(), 1) if not _HEADER.fullmatch(s)]
            for i, (n, line) in enumerate(lines):
                if i >= len(expected) or actual[i] != expected[i]:
                    findings.append(Finding(n, line, "unbound report line"))
            if not findings:
                findings.append(Finding(1, "Incomplete report", "binding"))
        mismatches, checked = _report_claims(note_text, evidence)
        return findings + mismatches, checked, 0

    text = _COMMENT.sub(lambda m: "\n" * m[0].count("\n"), note_text)
    if text.startswith("# ") and ": research note, " in text.partition("\n")[0]:
        title = text.partition("\n")[0].split(", ")[-1]
        date = evidence.get("note_date", evidence.get("as_of", title))
        generated = skeleton(evidence, evidence_path_from(text) or "", title_date=date)
        generated = _COMMENT.sub("", generated)
        # Only the two explicitly editable sections can differ from the renderer.
        for heading in ("## Thesis", "## Risks", "## What was not checked"):
            if text.splitlines().count(heading) != 1:
                return [Finding(1, heading, "missing or repeated section")], 0, 0
        start, end = text.index("## Thesis"), text.index("## What was not checked")
        if not start < text.index("## Risks") < end:
            return [Finding(1, "Unexpected section order", "binding")], 0, 0
        for block, reference, offset in (
            (text[:start], generated.split("## Thesis")[0], 0),
            (text[end:], generated[generated.index("## What was not checked"):], text[:end].count("\n")),
        ):
            if block.strip() != reference.strip():
                expected = reference.strip().splitlines()
                for i, line in enumerate(block.strip().splitlines()):
                    if i >= len(expected) or line != expected[i]:
                        findings.append(Finding(offset + i + 1, line, "changed generated claim"))
                if len(expected) > len(block.strip().splitlines()):
                    findings.append(Finding(offset + 1, "Missing generated content", "binding"))
            checked += len(extract_numbers(block))
        text = "\n" * text[:start].count("\n") + text[start:end]
    for n, line in enumerate(text.splitlines(), 1):
        if _HEADER.fullmatch(line):
            continue
        previous = 0
        tokens = extract_numbers(line, include_counts=True)
        # Reject unsupported notations instead of silently dropping a currency
        # value glued to a suffix or a decimal in scientific notation.
        residual = list(line)
        for token in tokens:
            residual[token.start:token.end] = " " * (token.end - token.start)
            if _MARKER.search(line[previous:token.start]):
                exempt += 1
            else:
                checked += 1
                if not _prose_match(line, token, evidence):
                    findings.append(Finding(n, line.strip(), token.text))
            previous = token.end
        for unparsed in re.finditer(
            r"[$€£¥]\s*[-+\u2212]?\s*\d[\w.,/]*|\b\d+(?:\.\d+)?(?:[eE][-+]?\d+|[kKmMbBtT]\b|%)",
            "".join(residual),
        ):
            checked += 1
            findings.append(Finding(n, line.strip(), unparsed[0]))
    return findings, checked, exempt


def write_bundle(evidence: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evidence, indent=1, default=str), encoding="utf-8")


def evidence_path_from(note_text: str) -> str | None:
    m = re.search(r"^Evidence:\s*`([^`]+)`", note_text, re.M)
    return m.group(1) if m else None


def finding_dict(f: Finding) -> dict[str, Any]:
    return asdict(f)
