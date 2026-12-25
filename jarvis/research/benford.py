"""Benford's-law screen on a company's reported financials.

In many naturally occurring sets of numbers that span several orders of
magnitude, the leading digit is 1 about 30% of the time and 9 under 5%:
P(d) = log10(1 + 1/d). Financial statements usually follow it; invented or
heavily managed figures often do not, because people choosing numbers spread
the first digit too evenly. Auditors use the deviation as a prompt for where to
look, never as proof.

**The test and its thresholds are Nigrini's** (Mark Nigrini, *Benford's Law:
Applications for Forensic Accounting, Auditing, and Fraud Detection*, 2012):
mean absolute deviation (MAD) of the first-digit proportions from Benford's,
with first-digit conformity bands of 0.006, 0.012 and 0.015. A chi-square
statistic is reported beside it, but with large samples it rejects almost
everything, which is why Nigrini prefers MAD.

**The idea of running it inside an AI research workflow** came from
ai-berkshire's `tools/financial_rigor.py` (MIT); this implementation is
JARVIS's own and runs on SEC XBRL facts, one filing at a time.

What it is NOT: a fraud detector. Small samples, a few dominant line items, or
an industry whose figures cluster (a bank's balance sheet) can deviate for
innocent reasons. A nonconforming result says "read this filing's notes
closely", and is reported with its sample size so a thin one cannot pass for
strong evidence.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = ["BenfordResult", "MIN_VALUES", "benford_test", "first_digit", "screen_filing"]

EXPECTED = {d: math.log10(1 + 1 / d) for d in range(1, 10)}
#: Nigrini's first-digit MAD bands.
BANDS = ((0.006, "close conformity"), (0.012, "acceptable conformity"),
         (0.015, "marginally acceptable conformity"), (float("inf"), "NONCONFORMITY"))
MIN_VALUES = 100        # below this the test is refused
RELIABLE_VALUES = 500   # below this the verdict is labelled low-sample


@dataclass
class BenfordResult:
    n: int
    observed: dict[int, float] = field(default_factory=dict)
    mad: float | None = None
    chi_square: float | None = None
    verdict: str = "UNKNOWN"
    notes: list[str] = field(default_factory=list)

    def render(self) -> str:
        if self.mad is None:
            return f"  {self.verdict} ({self.n} values)"
        out = [f"  {self.n} values   MAD {self.mad:.4f}   chi-square {self.chi_square:.1f} (8 df)   -> {self.verdict}",
               "  digit   observed   Benford"]
        for d in range(1, 10):
            out.append(f"    {d}      {self.observed[d]:6.1%}    {EXPECTED[d]:6.1%}")
        out.extend(f"  {n}" for n in self.notes)
        return "\n".join(out)


def first_digit(value: float) -> int | None:
    """Leading significant digit of |value|, or None for values below 10."""
    v = abs(float(value))
    if not math.isfinite(v) or v < 10:
        return None
    return int(f"{v:e}"[0])


def benford_test(values: Iterable[float]) -> BenfordResult:
    digits = [d for d in (first_digit(v) for v in values) if d is not None]
    n = len(digits)
    result = BenfordResult(n=n)
    if n < MIN_VALUES:
        result.verdict = f"UNKNOWN: too few values (needs {MIN_VALUES})"
        return result
    counts = {d: digits.count(d) for d in range(1, 10)}
    result.observed = {d: counts[d] / n for d in range(1, 10)}
    result.mad = sum(abs(result.observed[d] - EXPECTED[d]) for d in range(1, 10)) / 9
    result.chi_square = sum((counts[d] - n * EXPECTED[d]) ** 2 / (n * EXPECTED[d]) for d in range(1, 10))
    result.verdict = next(label for limit, label in BANDS if result.mad <= limit)
    if n < RELIABLE_VALUES:
        result.notes.append(f"low sample ({n} < {RELIABLE_VALUES}): treat the verdict as weak")
    return result


def screen_filing(company, *, form_prefix: str = "10-K") -> tuple[BenfordResult, str]:
    """Run the test on every monetary value in the company's newest annual filing.

    One filing, so the sample is the numbers a single set of statements and
    notes reported, each distinct (concept, period, value) once: the same figure
    repeated as a prior-year comparative would otherwise be counted twice.
    """
    from jarvis.research.fundamentals import reporting_currency

    currency = reporting_currency(company)
    annual = [f for f in company.facts if f.form.startswith(form_prefix)]
    if not annual:
        return BenfordResult(n=0, verdict=f"UNKNOWN: no {form_prefix} filed"), ""
    newest = max(annual, key=lambda f: f.filed)
    seen = {(f.concept, f.period_start, f.period_end, f.value) for f in annual
            if f.accession == newest.accession and f.unit == currency}
    result = benford_test(v for _, _, _, v in seen)
    return result, f"{newest.form} filed {newest.filed}, accession {newest.accession}, {currency} facts"
