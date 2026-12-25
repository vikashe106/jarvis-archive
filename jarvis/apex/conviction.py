"""The conviction scorecard: evidence in, a decomposed score out.

`sizing.py` takes a conviction number and turns it into dollars. This is where
that number comes from, and the entire design is shaped by what it is NOT
allowed to claim.

**It is not an expected return, and it is not calibrated.** Twenty
pre-registered trials on this data produced zero adoptions. Nothing here repeals
that. A conviction of 0.8 does not mean "will beat the market by X" -- it means
the evidence on six named dimensions is mostly favourable and the caller can see
which ones. The composite exists to rank and to size, and `ConvictionScore`
carries that caveat in its own render output so it cannot be quoted loose.

**It is deterministic Python, because safety invariant 4 requires it.** An LLM
may summarise a filing or classify a headline upstream of the inputs; no
language-model output may become a score that sizes a position. Every number
below is a function of filings and prices.

**Missing evidence is never fabricated in the EVIDENCE, and is shrunk in the
RANKING. These are different things and an earlier version of this docstring
wrongly claimed the second could be avoided.**

The evidence half is unchanged: an absent dimension renders as "--", carries no
value, and is counted in `coverage`. Nothing invents a number a filing did not
support.

The ranking half had a measurable bug. Averaging over only the observed
dimensions makes a partial composite a mean over fewer terms, which has higher
variance, so partial names populate both tails -- and a ranking shows only the
top one. Measured on the 1,964-name snapshot: names below 70% coverage are 9% of
the population and were **30% of the top 40**, a 3.4x enrichment. Dropping a
dimension removes a chance to score badly, and selecting the maximum selects the
names that had fewest chances.

So `composite` is shrunk toward neutral in proportion to the missing weight, and
`composite_observed` keeps the unshrunk figure. Both are reported.

It is worth stating plainly that this shrinkage is ARITHMETICALLY IDENTICAL to
imputing 0.5 for each absent dimension: `C*coverage + 0.5*(1-coverage)` is what
a weighted mean with the missing terms set to 0.5 computes. The earlier claim
that this module never imputes neutral was therefore false about the composite,
however true it remained about the evidence. Keeping the claim and the
measurement both would have meant keeping a ranking whose top decile was a
selection artifact.

**The composite is bounded by its weakest evidence, not by its average.** This
mirrors `jarvis/decision/confidence.py`, and for the same reason: a name that
looks excellent on five dimensions and insolvent on the sixth is not a 0.83. The
solvency floor is a veto, not a term in a sum.

**Trend is included and deliberately weighted low.** Ranking on "has already
gone up" is the single thing this project has most thoroughly shown does not
predict returns here -- the trend composite measured -4.3bps per five days,
t=-0.65. It survives only because the one result that DID survive was about
drawdown: Faber SMA200 on SPY gave no return gain and cut max drawdown from
-55.2% to -24.5%. So trend enters as a risk input with a small weight, and its
docstring says so, rather than being quietly dropped or quietly promoted.

**Options dimensions move size, never direction.** What the option market prices
is a fact about risk, not a forecast of return. A steep skew or a backwardated
term structure lowers conviction because it says the market is paying for
protection; neither is ever read as a bullish or bearish signal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

__all__ = [
    "ConvictionScore",
    "Dimension",
    "DimensionWeights",
    "score",
]

DimensionName = Literal[
    "valuation", "quality", "growth", "trend", "options_risk", "crowding"
]


@dataclass(frozen=True)
class Dimension:
    """One scored axis, its value, and the evidence that produced it.

    `value` is None when the inputs were not available. `evidence` is a short
    human-readable string naming the actual numbers, so a score can be argued
    with rather than merely accepted.
    """

    name: str
    value: float | None
    evidence: str
    weight: float

    @property
    def available(self) -> bool:
        return self.value is not None

    def render(self) -> str:
        if not self.available:
            return f"    {self.name:<13}    --     (no data: {self.evidence})"
        bar = "#" * int(round(self.value * 20))
        return f"    {self.name:<13} {self.value:5.2f}  {bar:<20} {self.evidence}"


@dataclass(frozen=True)
class DimensionWeights:
    """How much each axis counts toward the composite.

    These are a judgement, not a fitted result, and fitting them on this data is
    precisely what the project's own rules forbid: weights tuned on one
    cross-section are curve-fitting a number with no out-of-sample meaning.
    Valuation and quality carry the most because they are statements about the
    business that the filings settle. Trend carries little, for the reason in
    the module docstring.
    """

    valuation: float = 0.28
    quality: float = 0.28
    growth: float = 0.18
    trend: float = 0.08
    options_risk: float = 0.10
    crowding: float = 0.08

    def as_dict(self) -> dict[str, float]:
        return {
            "valuation": self.valuation,
            "quality": self.quality,
            "growth": self.growth,
            "trend": self.trend,
            "options_risk": self.options_risk,
            "crowding": self.crowding,
        }


# Ratios outside these bands are treated as DATA ERRORS, not as extreme values.
#
# This guard is not conservatism about unusual companies. It is the defence
# against a specific, documented, recurring failure in this data, recorded in
# `scripts/rank_by_value_quality.py` and in ledger entry 46: foreign private
# issuers file in their own currency, `parse_company_facts` pools every unit
# into one fact list, and a CNY net income divided by a USD market cap produces
# an earnings yield inflated by the exchange rate. The first run of the value
# screen put TCOM at a "124.9%" earnings yield -- a 7.1x currency error -- and
# filled five of its top six with names that were entirely artifact.
#
# The first version of this scan reproduced that bug exactly: TCOM ranked first
# at conviction 0.81 on a 109% earnings yield.
#
# A currency filter is the primary fix and is applied upstream in `datafeed`.
# This is the second line, and it catches what a currency filter cannot: the
# ADS ratio is not in the filings at all, so a company whose price is per ADS
# worth two ordinary shares overstates market cap with every unit in USD. An
# earnings yield of 60% is not a cheap company, in any currency.
#
# WHICH ratios are vulnerable is not a matter of taste, and the distinction is
# what makes the rule below precise. A market-cap-denominated ratio divides a
# figure in the FILING'S currency by a price in USD, so an FX error passes
# straight through it. A ratio of two filing figures -- return on equity,
# operating margin -- has the same currency top and bottom, and it CANCELS.
#
# That is why one implausible market-cap ratio condemns all of them rather than
# only itself: they share the denominator that is wrong. Dropping them one at a
# time let TCOM keep a 47% operating-cash-flow yield after its 109% earnings
# yield had been rejected, and score 1.00 on valuation from the survivor.
PLAUSIBLE: dict[str, tuple[float, float]] = {
    "earnings_yield": (-1.0, 0.40),
    "ocf_yield": (-1.0, 0.50),
    "book_to_market": (0.0, 5.0),
    "roe": (-3.0, 2.0),
    "operating_margin": (-5.0, 1.0),
    "debt_to_equity": (0.0, 25.0),
    "revenue_growth": (-1.0, 10.0),
    "earnings_growth": (-10.0, 10.0),
}

# Below this share of total weight the composite is not reported at all.
MIN_COVERAGE = 0.60

# Quality below this is a veto rather than a low term in a weighted mean.
SOLVENCY_FLOOR = 0.15

# The value a fully uninformative scorecard would take. Partial composites are
# shrunk toward it in proportion to their missing weight.
NEUTRAL = 0.5


@dataclass(frozen=True)
class ConvictionScore:
    """A ranked opinion, decomposed, with its own caveat attached."""

    symbol: str
    composite: float | None
    dimensions: list[Dimension]
    coverage: float
    composite_observed: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def scored(self) -> bool:
        return self.composite is not None

    @property
    def missing(self) -> list[str]:
        return [d.name for d in self.dimensions if not d.available]

    def render(self) -> str:
        if not self.scored:
            head = (
                f"  {self.symbol:<6} UNSCORED  "
                f"(coverage {self.coverage:.0%}, need {MIN_COVERAGE:.0%})"
            )
        else:
            head = f"  {self.symbol:<6} conviction {self.composite:.2f}  "
            head += f"(coverage {self.coverage:.0%}"
            if (
                self.composite_observed is not None
                and abs(self.composite_observed - self.composite) > 0.005
            ):
                head += (
                    f"; observed {self.composite_observed:.2f}, shrunk toward "
                    "neutral for the missing weight"
                )
            head += ")"
        lines = [head]
        lines.extend(d.render() for d in self.dimensions)
        lines.extend(f"    note  {n}" for n in self.notes)
        lines.append(
            "    NOT a calibrated expected return. A ranking of evidence, "
            "for sizing only."
        )
        return "\n".join(lines)


def _clamp(value: float) -> float:
    return float(min(max(value, 0.0), 1.0))


def _plausible(name: str, value: float | None) -> tuple[float | None, bool]:
    """Drop a ratio that cannot be true, and say that it was dropped.

    Returns (value, was_rejected). A rejected input becomes an absence rather
    than a clipped value: clipping would keep the name in the ranking at the
    boundary, which for TCOM would still have scored it as the cheapest thing
    in the universe on a number that was seven times wrong.
    """
    if value is None:
        return None, False
    low, high = PLAUSIBLE.get(name, (float("-inf"), float("inf")))
    if not low <= value <= high:
        return None, True
    return value, False


def _finite(value: float | None) -> float | None:
    """None for anything that is not a finite number.

    Every input to `score()` comes from pandas, and pandas represents a missing
    fundamental as NaN rather than as None. NaN is not caught by `is not None`,
    so without this an absent ROE would be scored rather than skipped: the
    dimension would appear present, the coverage check would pass, and the
    composite would be NaN -- which compares False against every threshold and
    would therefore rank as neither high nor low, but would still be a number
    the caller could size on.
    """
    if value is None:
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def _valuation(
    earnings_yield: float | None,
    ocf_yield: float | None,
    book_to_market: float | None,
) -> tuple[float | None, str]:
    """Cheapness, on yields rather than on multiples.

    Yields not P/E ratios: a company with no earnings has an undefined P/E and a
    perfectly well-defined negative earnings yield, and the ratio's discontinuity
    at zero is the single most common way a value screen fills its top with
    companies that are cheap because they are dying.
    """
    parts: list[float] = []
    detail: list[str] = []
    if earnings_yield is not None:
        parts.append(_clamp(earnings_yield / 0.12))
        detail.append(f"E/P {earnings_yield:.1%}")
    if ocf_yield is not None:
        parts.append(_clamp(ocf_yield / 0.15))
        detail.append(f"OCF/P {ocf_yield:.1%}")
    if book_to_market is not None:
        parts.append(_clamp(book_to_market / 1.0))
        detail.append(f"B/M {book_to_market:.2f}")
    if not parts:
        return None, "no valuation inputs"
    return sum(parts) / len(parts), ", ".join(detail)


def _quality(
    roe: float | None,
    operating_margin: float | None,
    debt_to_equity: float | None,
    accruals: float | None,
) -> tuple[float | None, str]:
    """Profitability and solvency. Low accruals count as quality, not as noise.

    Accruals are the gap between reported earnings and the cash behind them, and
    a wide one is the most reliable published warning that the earnings are an
    accounting artefact.
    """
    parts: list[float] = []
    detail: list[str] = []
    if roe is not None:
        parts.append(_clamp(roe / 0.30))
        detail.append(f"ROE {roe:.1%}")
    if operating_margin is not None:
        parts.append(_clamp(operating_margin / 0.25))
        detail.append(f"op margin {operating_margin:.1%}")
    if debt_to_equity is not None:
        parts.append(_clamp(1.0 - debt_to_equity / 3.0))
        detail.append(f"D/E {debt_to_equity:.2f}")
    if accruals is not None:
        parts.append(_clamp(1.0 - abs(accruals) / 0.20))
        detail.append(f"accruals {accruals:+.1%}")
    if not parts:
        return None, "no quality inputs"
    return sum(parts) / len(parts), ", ".join(detail)


def _growth(
    revenue_growth: float | None, earnings_growth: float | None
) -> tuple[float | None, str]:
    parts: list[float] = []
    detail: list[str] = []
    if revenue_growth is not None:
        parts.append(_clamp((revenue_growth + 0.10) / 0.40))
        detail.append(f"rev {revenue_growth:+.1%}")
    if earnings_growth is not None:
        parts.append(_clamp((earnings_growth + 0.20) / 0.60))
        detail.append(f"eps {earnings_growth:+.1%}")
    if not parts:
        return None, "no growth inputs"
    return sum(parts) / len(parts), ", ".join(detail)


def _trend(price: float | None, sma_200: float | None) -> tuple[float | None, str]:
    """Above or below the 200-day, as a risk input only.

    Binary rather than graded, because the only result this project validated
    was binary: Faber's rule is "hold when above, do not when below", and it
    bought a drawdown reduction from -55.2% to -24.5% with no return gain. A
    graded distance-above-average would imply a precision the evidence does not
    support.
    """
    if price is None or sma_200 is None or sma_200 <= 0:
        return None, "no 200-day average"
    above = price >= sma_200
    distance = price / sma_200 - 1.0
    return (
        0.75 if above else 0.25,
        f"{'above' if above else 'below'} 200d by {distance:+.1%}",
    )


def _options_risk(
    iv_rank_value: float | None,
    skew: float | None,
    term_slope: float | None,
) -> tuple[float | None, str]:
    """What the option market is paying for risk. Lowers conviction, never raises direction.

    High IV rank, steep put skew and a backwardated curve all reduce the score.
    None of them says which way the stock goes; all three say the market is
    paying more than usual to be protected, and a position opened into that is
    taking a risk the share price alone does not show.
    """
    parts: list[float] = []
    detail: list[str] = []
    if iv_rank_value is not None:
        parts.append(_clamp(1.0 - iv_rank_value))
        detail.append(f"IV rank {iv_rank_value:.0%}")
    if skew is not None:
        # Equity skew is normally positive; ~0.10 is ordinary, 0.30 is stressed.
        parts.append(_clamp(1.0 - skew / 0.30))
        detail.append(f"skew {skew:+.2f}")
    if term_slope is not None:
        # Negative slope (backwardation) means dated risk is priced now.
        parts.append(_clamp(0.5 + term_slope * 2.0))
        detail.append(f"term {term_slope:+.1%}")
    if not parts:
        return None, "no option data for this name"
    return sum(parts) / len(parts), ", ".join(detail)


def _crowding(volatility: float | None, beta: float | None) -> tuple[float | None, str]:
    """Volatility and beta as a penalty on size, not a judgement on the company.

    A 94%-vol name is not a worse business than a 20%-vol one; it is a position
    that cannot carry weight. `sizing.py` already charges volatility through
    Kelly, so this dimension is deliberately mild -- double-charging it would
    drive the book toward low-volatility names, which is exactly the
    concentration `construction.py` warns minimum-variance produces.
    """
    parts: list[float] = []
    detail: list[str] = []
    if volatility is not None:
        parts.append(_clamp(1.0 - (volatility - 0.15) / 0.75))
        detail.append(f"vol {volatility:.0%}")
    if beta is not None:
        parts.append(_clamp(1.0 - abs(beta - 1.0) / 1.5))
        detail.append(f"beta {beta:.2f}")
    if not parts:
        return None, "no risk inputs"
    return sum(parts) / len(parts), ", ".join(detail)


def score(
    symbol: str,
    *,
    reporting_currency: str | None = None,
    #: Whether this row's market-cap ratios are already expressed in USD.
    #:
    #: Defaults False so every existing caller keeps the old, safe behaviour:
    #: a foreign filer's ratios are discarded. Only a caller that KNOWS the
    #: conversion happened may pass True, which is the snapshot builder.
    fx_converted: bool = False,
    is_adr: bool | None = None,
    #: Filed-to-listed share ratio of a VERIFIED share-class mismatch (Up-C or
    #: multi-class). Market cap is wrong by that factor, so every market-cap
    #: ratio is dropped. None means not known to be wrong.
    share_class_ratio: float | None = None,
    earnings_yield: float | None = None,
    ocf_yield: float | None = None,
    book_to_market: float | None = None,
    roe: float | None = None,
    operating_margin: float | None = None,
    debt_to_equity: float | None = None,
    accruals: float | None = None,
    revenue_growth: float | None = None,
    earnings_growth: float | None = None,
    price: float | None = None,
    sma_200: float | None = None,
    iv_rank_value: float | None = None,
    skew: float | None = None,
    term_slope: float | None = None,
    volatility: float | None = None,
    beta: float | None = None,
    weights: DimensionWeights | None = None,
) -> ConvictionScore:
    """Score one name across six dimensions and combine what is available.

    Every input is optional and every absent one is excluded from the mean
    rather than defaulted. The composite is reported only when the available
    dimensions carry at least `MIN_COVERAGE` of total weight.
    """
    weights = weights or DimensionWeights()
    w = weights.as_dict()

    (
        earnings_yield,
        ocf_yield,
        book_to_market,
        roe,
        operating_margin,
        debt_to_equity,
        accruals,
        revenue_growth,
        earnings_growth,
        price,
        sma_200,
        iv_rank_value,
        skew,
        term_slope,
        volatility,
        beta,
    ) = (
        _finite(x)
        for x in (
            earnings_yield,
            ocf_yield,
            book_to_market,
            roe,
            operating_margin,
            debt_to_equity,
            accruals,
            revenue_growth,
            earnings_growth,
            price,
            sma_200,
            iv_rank_value,
            skew,
            term_slope,
            volatility,
            beta,
        )
    )

    # Ratios whose denominator is the USD market cap, and which therefore all
    # fail together when the filing currency is not USD.
    market_cap_denominated = {"earnings_yield", "ocf_yield", "book_to_market"}
    rejected: list[str] = []
    currency_note: str | None = None

    # PRIMARY currency guard: the filer's own declared reporting currency, from
    # `jarvis.apex.filers`. This is a measurement and it runs BEFORE the
    # plausibility heuristic below, which is inference. A foreign filer whose
    # ratios happen to land inside the plausible band is invisible to the
    # heuristic and caught here.
    #
    # `None` means unknown, never USD. An unknown currency falls through to the
    # heuristic rather than being waved past.
    foreign = reporting_currency is not None and reporting_currency.lower() != "usd"
    if foreign and fx_converted:
        # Ledger 46, closed. The ratios reaching this scorer were built from
        # facts already converted at each one's own filing date, so they are in
        # the same unit as the USD price they were divided by. Discarding them
        # now would be throwing away a correct number for a reason that no
        # longer holds -- it cost roughly 117 names of a 2,258-name universe.
        #
        # The note stays, because a converted ratio is still a ratio with an
        # extra step behind it and a reader should know which names carry one.
        currency_note = (
            f"files in {reporting_currency.upper()}: market-cap ratios were "
            "converted to USD at each fact's own filing date (ledger 46), so "
            "they are comparable with a US filer's. The ADS ratio is a separate "
            "question and is checked by the share-count guard."
        )
    elif foreign:
        currency_note = (
            f"files in {reporting_currency.upper()}, not USD, and could NOT be "
            "converted -- no daily rate is published for that currency. Every "
            "market-cap ratio divides a foreign-currency numerator by a USD "
            "price and is inflated by the exchange rate, so all are discarded"
        )
        earnings_yield = ocf_yield = book_to_market = None

    share_class_note: str | None = None
    if share_class_ratio is not None and not (0.85 <= share_class_ratio <= 1.15):
        share_class_note = (
            f"share-class mismatch (filed/listed shares {share_class_ratio:.3f}): market cap is "
            f"misscaled about {max(share_class_ratio, 1 / share_class_ratio):.1f}x, so the market-cap "
            "ratios (E/P, OCF/P, B/M) are dropped rather than ranked"
        )
        earnings_yield = ocf_yield = book_to_market = None

    inflated: list[str] = []
    for _name, _value in (
        ("earnings_yield", earnings_yield),
        ("ocf_yield", ocf_yield),
        ("book_to_market", book_to_market),
        ("roe", roe),
        ("operating_margin", operating_margin),
        ("debt_to_equity", debt_to_equity),
        ("revenue_growth", revenue_growth),
        ("earnings_growth", earnings_growth),
    ):
        _clean_value, _was_rejected = _plausible(_name, _value)
        if _was_rejected:
            rejected.append(f"{_name}={_value:.2f}")
            if _value > PLAUSIBLE[_name][1]:
                inflated.append(_name)
        if _name == "earnings_yield":
            earnings_yield = _clean_value
        elif _name == "ocf_yield":
            ocf_yield = _clean_value
        elif _name == "book_to_market":
            book_to_market = _clean_value
        elif _name == "roe":
            roe = _clean_value
        elif _name == "operating_margin":
            operating_margin = _clean_value
        elif _name == "debt_to_equity":
            debt_to_equity = _clean_value
        elif _name == "revenue_growth":
            revenue_growth = _clean_value
        elif _name == "earnings_growth":
            earnings_growth = _clean_value

    # Only an implausibly LARGE market-cap ratio carries the currency
    # signature. An FX error divides a foreign-currency numerator by a USD
    # denominator, which inflates; it cannot produce a negative.
    #
    # A negative book-to-market is a real and ordinary thing -- Booking Holdings
    # carries negative shareholders' equity after years of buybacks, and its
    # B/M of -0.058 is a fact about its balance sheet rather than a fault in the
    # data. Condemning the group on that basis threw away BKNG's perfectly sane
    # 3.6% earnings yield, which is the opposite of the intended effect.
    if any(name in market_cap_denominated for name in inflated):
        surviving = [
            f"{n}={v:.2f}"
            for n, v in (
                ("earnings_yield", earnings_yield),
                ("ocf_yield", ocf_yield),
                ("book_to_market", book_to_market),
            )
            if v is not None
        ]
        earnings_yield = ocf_yield = book_to_market = None
        if surviving:
            rejected.append(
                "and its remaining market-cap ratios with it ("
                + ", ".join(surviving)
                + ") -- they share the denominator that is wrong"
            )

    valuation_value, valuation_evidence = _valuation(
        earnings_yield, ocf_yield, book_to_market
    )
    quality_value, quality_evidence = _quality(
        roe, operating_margin, debt_to_equity, accruals
    )
    growth_value, growth_evidence = _growth(revenue_growth, earnings_growth)
    trend_value, trend_evidence = _trend(price, sma_200)
    options_value, options_evidence = _options_risk(iv_rank_value, skew, term_slope)
    crowding_value, crowding_evidence = _crowding(volatility, beta)

    dimensions = [
        Dimension("valuation", valuation_value, valuation_evidence, w["valuation"]),
        Dimension("quality", quality_value, quality_evidence, w["quality"]),
        Dimension("growth", growth_value, growth_evidence, w["growth"]),
        Dimension("trend", trend_value, trend_evidence, w["trend"]),
        Dimension("options_risk", options_value, options_evidence, w["options_risk"]),
        Dimension("crowding", crowding_value, crowding_evidence, w["crowding"]),
    ]

    available = [d for d in dimensions if d.available]
    total_weight = sum(d.weight for d in dimensions)
    covered_weight = sum(d.weight for d in available)
    coverage = covered_weight / total_weight if total_weight > 0 else 0.0

    notes: list[str] = []
    if rejected:
        # Attribute the rejection to the right cause. An earlier version blamed
        # every implausible value on "a non-USD filer or an ADS ratio", which is
        # only ever true of the market-cap-denominated ratios. Growth, ROE,
        # margin and debt-to-equity are filing-over-filing: the currency cancels,
        # as the currency guard above relies on. Telling an operator that SBLK's
        # +40,515% earnings growth is probably a foreign filer sends them to
        # look at an FX table when the actual cause is a near-zero prior-year
        # base. A diagnostic that names the wrong cause is worse than none.
        market_cap_rejects = [
            r for r in rejected if r.split("=")[0] in market_cap_denominated
        ]
        ratio_rejects = [
            r
            for r in rejected
            if r.split("=")[0] not in market_cap_denominated and "=" in r
        ]
        # Sign splits the market-cap rejects into two different causes. An FX
        # error multiplies by an exchange rate and an ADS error by a share
        # ratio; both are positive, so NEITHER can flip a sign. A negative
        # book-to-market is negative book equity, which is an ordinary result
        # of sustained buybacks or an accumulated deficit -- MTCH and KNTK both
        # show it today, and both are US filers reporting USD. Telling their
        # operator to suspect a foreign filer is the same error this block was
        # written to stop, one level further in.
        def _rejected_value(entry: str) -> float | None:
            try:
                return float(entry.split("=", 1)[1])
            except (IndexError, ValueError):
                return None

        negative_rejects = [
            r
            for r in market_cap_rejects
            if (v := _rejected_value(r)) is not None and v < 0
        ]
        inflated_rejects = [r for r in market_cap_rejects if r not in negative_rejects]
        if inflated_rejects:
            notes.append(
                "implausible market-cap ratios dropped, most likely a non-USD "
                f"filer or an ADS ratio: {', '.join(inflated_rejects)}"
            )
        if negative_rejects:
            # Whether a negative should be DROPPED at all is a separate and
            # genuinely open question, deliberately not settled here. Dropping
            # it shrinks the composite toward neutral, so a company with
            # negative book equity is scored as unknown rather than as
            # expensive. Treating it as expensive instead would change what the
            # valuation dimension means for every name that carries one, which
            # is an operator's decision and not a bug fix.
            notes.append(
                "negative market-cap ratios dropped: "
                f"{', '.join(negative_rejects)}. This is genuine negative book "
                "equity -- sustained buybacks or an accumulated deficit -- and "
                "NOT a currency problem: FX and ADS errors scale magnitude and "
                "cannot flip a sign. The name is scored without that dimension"
            )
        if ratio_rejects:
            notes.append(
                "implausible filing-over-filing ratios dropped; the currency "
                "cancels in these, so the usual cause is a near-zero or "
                f"negative prior-year base rather than FX: {', '.join(ratio_rejects)}"
            )
    if currency_note:
        notes.append(currency_note)
    if share_class_note:
        notes.append(share_class_note)
    if is_adr and currency_note is None:
        notes.append(
            "depositary receipt: the filing counts ordinary shares while the "
            "price is per receipt, so market cap can be misscaled by the ADS "
            "ratio even though the filer reports in USD (this overstated ASX by "
            "5.6x). The ratios are kept and the plausibility band is the check"
        )
    if not available or coverage < MIN_COVERAGE:
        notes.append(
            f"missing {', '.join(d.name for d in dimensions if not d.available)}: "
            "too little evidence to combine into a number, and a partial "
            "composite here would rank this name against fully-evidenced ones"
        )
        return ConvictionScore(symbol, None, dimensions, coverage, notes=notes)

    observed = sum(d.value * d.weight for d in available) / covered_weight

    # Shrink toward neutral by the missing weight, so a composite built from
    # four dimensions is comparable to one built from six. See the module
    # docstring: without this, names below 70% coverage were 9% of the
    # population and 30% of the top 40.
    composite = observed * coverage + NEUTRAL * (1.0 - coverage)

    if quality_value is not None and quality_value < SOLVENCY_FLOOR:
        notes.append(
            f"quality {quality_value:.2f} is below the {SOLVENCY_FLOOR:.2f} floor: "
            "conviction vetoed regardless of the other dimensions, because a "
            "cheap price on an unsound balance sheet is a warning and not a bargain"
        )
        composite = min(composite, SOLVENCY_FLOOR)
        observed = min(observed, SOLVENCY_FLOOR)

    if options_value is None:
        notes.append(
            "no option data: this name is scored on five dimensions and is not "
            "directly comparable to one whose options were read"
        )

    return ConvictionScore(
        symbol,
        _clamp(composite),
        dimensions,
        coverage,
        composite_observed=_clamp(observed),
        notes=notes,
    )
