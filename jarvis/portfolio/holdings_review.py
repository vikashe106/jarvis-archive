"""Holdings review: would each position be opened again today, on the evidence?

A position already held is not a candidate. It is a standing decision, and the
question that matters is whether the reasons for it still hold. This puts each
holding's measured facts side by side:

  size vs risk    its share of the account against its share of the variance
                  (from the latest `jarvis xray`)
  the filings     the two-source check: how many figures agree, any that do not
  the price       the growth the price implies against the growth the company
                  has actually reported, and its multiples against peers

and raises a REVIEW PROMPT where a fact crosses a stated line. A prompt is a
question for the operator, never a verdict and never an order (invariant 4):
"NVDA carries 2.0x the risk of its weight" is a fact to weigh, not a sell.

The thresholds are printed with every prompt so nobody has to trust them
blind, and they are deliberately few. Everything quoted comes from the
evidence the review writes, so the markdown it produces passes `note check`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["GROWTH_GAP_PROMPT", "RISK_RATIO_PROMPT", "HoldingReview", "review", "to_markdown"]

#: A holding carrying this many times its share of the analysed value in risk.
RISK_RATIO_PROMPT = 1.5
#: Implied growth exceeding the 3-year revenue CAGR by more than this.
GROWTH_GAP_PROMPT = 0.10


@dataclass
class HoldingReview:
    symbol: str
    facts: list[str] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)
    unchecked: list[str] = field(default_factory=list)


def _pct(v: float) -> str:
    return f"{v:.1%}"


def review(report: dict[str, Any], *, crosscheck: Any, valuation: Any,
           is_fund: Any) -> tuple[list[HoldingReview], dict[str, Any]]:
    """Review every holding in an X-ray report.

    `crosscheck(symbol)` returns a CrossCheck or a reason string;
    `valuation(symbol)` a ValuationRun or a reason string; `is_fund(symbol)`
    a truthy fund sector. Injected so the review is testable without data.
    """
    from jarvis.research import note

    reviews: list[HoldingReview] = []
    items: list[dict[str, Any]] = []
    unchecked: list[str] = []

    for row in sorted(report.get("holdings", []), key=lambda h: -(h.get("value") or 0)):
        sym = row["symbol"]
        r = HoldingReview(sym)
        position = {**row, "_source": f"jarvis xray, as of {report.get('as_of')}"}

        weight, share, ratio = row.get("weight"), row.get("risk_share"), row.get("risk_ratio")
        if row.get("analysed") and weight is not None and share is not None:
            r.facts.append(f"{_pct(weight)} of the account, {_pct(share)} of the analysed risk"
                           + (f" ({ratio:.1f}x its weight)" if ratio is not None else ""))
            if ratio is not None and ratio >= RISK_RATIO_PROMPT:
                r.prompts.append(f"carries {ratio:.1f}x the risk of its weight "
                                 f"(prompt at {RISK_RATIO_PROMPT:.1f}x)")
        elif weight is not None:
            r.facts.append(f"{_pct(weight)} of the account")
            r.unchecked.append(f"risk not estimated: {row.get('exclusion') or 'excluded from the X-ray'}")

        cc = vr = None
        if is_fund(sym):
            r.facts.append("a fund: no company filings to check or value")
        else:
            cc = crosscheck(sym)
            if not isinstance(cc, str) and cc.symbol != sym:
                cc = "cross-check returned the wrong company"
            if isinstance(cc, str):
                r.unchecked.append(f"filings: {cc.strip()}")
                cc = None
            else:
                agree = sum(1 for c in cc.checks if c.status == "AGREE")
                r.facts.append(f"filing figures: {agree} of {len(cc.checks)} confirmed by a second source")
                items.append({"key": f"{sym}.filings.agree", "value": float(agree), "unit": "count",
                              "source": "jarvis fundamentals cross-check"})
                items.append({"key": f"{sym}.filings.total", "value": float(len(cc.checks)),
                              "unit": "count", "source": "jarvis fundamentals cross-check"})
                for c in cc.disagreements:
                    r.prompts.append(f"filing check disagrees on {c.metric} ({c.period})")
                    r.unchecked.append(f"{c.metric} {c.period}: {c.note}" if c.note else
                                       f"{c.metric} {c.period}: DISAGREE")
            vr = valuation(sym)
            if not isinstance(vr, str) and (vr.symbol != sym or vr.inputs.symbol != sym):
                vr = "valuation returned the wrong company"
            if isinstance(vr, str):
                r.unchecked.append(f"valuation: {vr}")
                vr = None
            elif vr.refusal:
                r.unchecked.append(f"DCF refused: {vr.refusal}")
            else:
                g, cagr = vr.implied_growth, vr.inputs.revenue_cagr.value
                if g is not None:
                    line = f"the price implies {_pct(g)} year-1 FCF growth"
                    if cagr is not None:
                        line += f"; revenue grew {_pct(cagr)} a year over three years"
                    r.facts.append(line)
                    if cagr is not None and g - cagr > GROWTH_GAP_PROMPT:
                        r.prompts.append("the price needs growth well above the reported record "
                                         f"(prompt when the gap exceeds {GROWTH_GAP_PROMPT:.0%} points)")
                else:
                    r.unchecked.append("implied growth outside the model's range")
            if vr is not None and vr.comps:
                own, peers = vr.comps[0], vr.comps[1:]
                from jarvis.research.dcf import median

                pe_m = median([c.pe for c in peers])
                fy_m = median([c.fcf_yield for c in peers])
                bits = []
                if own.pe is not None and pe_m is not None:
                    bits.append(f"P/E {own.pe:.1f}x vs peer median {pe_m:.1f}x")
                if own.fcf_yield is not None and fy_m is not None:
                    bits.append(f"FCF yield {_pct(own.fcf_yield)} vs {_pct(fy_m)}")
                if bits:
                    r.facts.append("; ".join(bits))

        ev = note.build_evidence(sym, valuation=vr, crosscheck=cc, position=position)
        for it in ev["items"]:
            items.append({**it, "key": f"{sym}.{it['key']}"})
        unchecked.extend(f"{sym}: {u}" for u in r.unchecked)
        reviews.append(r)

    evidence = {"symbol": "HOLDINGS", "items": items, "not_checked": unchecked,
                "account": report.get("as_of")}
    for key in ("total_value", "cash"):
        if report.get(key) is not None:
            items.append({"key": f"account.{key}", "value": float(report[key]), "unit": "$",
                          "source": f"jarvis xray, as of {report.get('as_of')}"})
    items.append({"key": "rule.risk_ratio_prompt", "value": RISK_RATIO_PROMPT, "unit": "x",
                  "source": "review threshold"})
    items.append({"key": "rule.growth_gap_prompt", "value": GROWTH_GAP_PROMPT, "unit": "ratio",
                  "source": "review threshold"})
    from jarvis.portfolio.xray import DEFAULT_MIN_OBS

    items.append({"key": "rule.xray_min_obs", "value": float(DEFAULT_MIN_OBS), "unit": "count",
                  "source": "X-ray: fewest daily returns for a risk estimate"})
    as_of = str(report.get("as_of") or "UNKNOWN")
    generated = to_markdown(reviews, "{EVIDENCE}", account="****0000", as_of=as_of,
                            total=report.get("total_value"))
    note.bind_report(evidence, generated, as_of=as_of)
    return reviews, evidence


def to_markdown(reviews: list[HoldingReview], evidence_name: str, *, account: str,
                as_of: str, total: float | None) -> str:
    out = [f"# Holdings review: {account}, {as_of}", "",
           f"Evidence: `{evidence_name}`", "",
           "> Each line is a measured fact or a review prompt, not a recommendation and not an",
           "> order. Prompts fire at stated thresholds. Verify with `jarvis note check <this file>`.",
           ""]
    if total is not None:
        out += [f"Account value ${total:,.2f} at the last stored closes.", ""]
    for r in reviews:
        out.append(f"## {r.symbol}")
        out.append("")
        out += [f"- {f}" for f in r.facts]
        out += [f"- **Review:** {p}" for p in r.prompts]
        out += [f"- not checked: {u}" for u in r.unchecked]
        out.append("")
    out += ["## Not in this review", "",
            "- Stops: your stop levels are not known to JARVIS, so loss-at-stop is UNKNOWN.",
            "- Why each position was opened: the thesis is yours; this only tests the numbers.", ""]
    return "\n".join(out)
