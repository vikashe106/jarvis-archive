"""Turning a conviction score into a number of dollars.

This is the module that decides how aggressive APEX actually is, and it is
built so that the aggression is a dial the operator sets rather than a property
that emerges from whichever name happened to score highest.

Five decisions shape it.

**Conviction is not an edge, and the conversion is made explicit.** Nothing in
this project can estimate an expected return -- 20 trials, 0 adoptions, and the
one surviving result was about drawdown rather than return. So `conviction`
enters as a 0-1 score from the scorecard and is converted to an assumed excess
return by one visible parameter, `max_assumed_edge`. A top-conviction name is
assumed to earn that much and no more. Every position size traces back to that
one number, so disagreeing with the book is a matter of arguing about a single
figure rather than auditing a pipeline.

**Kelly is computed and then deliberately not used at full size.** The
growth-optimal fraction for one asset is `edge / variance`, which at a 8% edge
and 30% vol is 89% of the book in a single name. That is arithmetically correct
and financially insane, because Kelly assumes the edge estimate is exact, and
here it is an assumption with no confidence interval at all. `kelly_multiplier`
defaults to 0.25 -- quarter-Kelly -- which costs about 44% of the theoretical
growth and roughly quarters the drawdown. Against an edge that might be zero,
that trade is not conservatism, it is the only defensible response to an
unmeasured input.

**The cap scales with conviction instead of being flat.** A flat 15% cap treats
the best idea and the eighth-best identically, which wastes the ranking the
scorecard produced. Here the cap runs from `min_cap` to `max_cap` as conviction
runs 0 to 1, so conviction is expressed in size, which is the only place it can
actually pay.

**Leverage is counted as exposure, not as capital.** A 5% position in a 3x fund
is 15% of the book exposed to the index. Sleeve limits, beta and gross exposure
are all computed on `effective_exposure`, never on notional. Getting this wrong
is the standard way a book that looks diversified turns out to be one bet.

**Every size reports which constraint bound it.** A position is small for
exactly one reason, and the caller is told which, so the fix is obvious: raise
the cap, lower the vol target, or improve the thesis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from jarvis.apex.leverage import variance_drag
from jarvis.paths import reference
from jarvis.risk.policy import RiskPolicy

__all__ = [
    "BookSizing",
    "PositionSize",
    "SizingPolicy",
    "kelly_fraction",
    "load_sectors",
    "reconcile_with_hard_policy",
    "size_book",
    "size_position",
]


@dataclass(frozen=True)
class SizingPolicy:
    """The aggression dial. Every field here is an operator choice, not a fact.

    Defaults are set for a ~$1.5k account that has explicitly asked for an
    aggressive book: a 25% core floor, quarter-Kelly, and a 35% single-name
    ceiling at top conviction. They are far looser than `config/risk_policy.yaml`
    and that is intentional -- but the hard policy still binds underneath, and
    `size_book` reports anything this policy wanted that the hard policy refused.
    """

    max_assumed_edge: float = 0.08
    """Annual excess return assumed for a conviction-1.0 name. The single
    number the whole book's aggression hangs on. 8% is roughly the historical
    equity risk premium -- i.e. assuming your best idea is as good as the
    market's long-run average, which is already a strong claim."""

    kelly_multiplier: float = 0.25
    min_cap: float = 0.04
    max_cap: float = 0.35
    target_portfolio_vol: float = 0.28
    max_effective_gross: float = 1.60
    min_notional_usd: float = 25.0
    min_conviction: float = 0.35
    """Below this score a name is not held at all. Sizing something you do not
    believe in to a small weight is a way of paying costs to express nothing."""

    def cap_for(self, conviction: float) -> float:
        """Conviction-scaled ceiling, linear from min_cap to max_cap."""
        c = min(max(conviction, 0.0), 1.0)
        return self.min_cap + (self.max_cap - self.min_cap) * c

    def assumed_edge(self, conviction: float) -> float:
        """Conviction mapped to an assumed annual excess return.

        Linear and deliberately boring. A convex mapping would let a 0.9 score
        claim several times the edge of a 0.6, and nothing justifies that shape.
        """
        return self.max_assumed_edge * min(max(conviction, 0.0), 1.0)


def kelly_fraction(edge: float, volatility: float) -> float:
    """Growth-optimal fraction of capital for one asset, `edge / sigma^2`.

    Returns 0 for a non-positive edge: Kelly on a negative edge is a short, and
    this account cannot short.
    """
    if volatility <= 0:
        return 0.0
    if edge <= 0:
        return 0.0
    return edge / volatility**2


@dataclass(frozen=True)
class PositionSize:
    """One sized position, and the reason it is that size and not larger."""

    symbol: str
    conviction: float
    weight: float
    notional_usd: float
    effective_exposure: float
    leverage: float
    volatility: float
    assumed_edge: float
    kelly_raw: float
    binding_constraint: str
    notes: list[str] = field(default_factory=list)

    @property
    def held(self) -> bool:
        return self.weight > 0

    def render(self) -> str:
        if not self.held:
            return f"  {self.symbol:<6} NOT HELD   ({self.binding_constraint})"
        lines = [
            f"  {self.symbol:<6} {self.weight:6.2%} of book  "
            f"${self.notional_usd:8,.2f}  "
            f"eff exposure {self.effective_exposure:6.2%}"
            + (f" at {self.leverage:.0f}x" if self.leverage != 1.0 else ""),
            f"         conviction {self.conviction:.2f} -> assumed edge "
            f"{self.assumed_edge:.1%}/yr, full Kelly {self.kelly_raw:.1%}, "
            f"bound by {self.binding_constraint}",
        ]
        lines.extend(f"         note  {n}" for n in self.notes)
        return "\n".join(lines)


def size_position(
    symbol: str,
    *,
    conviction: float,
    volatility: float,
    capital_usd: float,
    policy: SizingPolicy | None = None,
    leverage: float = 1.0,
) -> PositionSize:
    """Size one name, taking the smallest of every applicable ceiling.

    `volatility` is the volatility of the UNDERLYING at 1x. Leverage is applied
    afterwards, so passing TQQQ's own 66% vol together with leverage=3.0 would
    charge the leverage twice; pass QQQ's 22% and leverage=3.0.
    """
    policy = policy or SizingPolicy()
    notes: list[str] = []

    if conviction < policy.min_conviction:
        return PositionSize(
            symbol=symbol,
            conviction=conviction,
            weight=0.0,
            notional_usd=0.0,
            effective_exposure=0.0,
            leverage=leverage,
            volatility=volatility,
            assumed_edge=0.0,
            kelly_raw=0.0,
            binding_constraint=(
                f"conviction {conviction:.2f} below the {policy.min_conviction:.2f} floor"
            ),
        )

    edge = policy.assumed_edge(conviction)
    levered_vol = volatility * leverage

    # The levered instrument's edge is NOT L times the underlying's edge: the
    # variance drag `(L^2 - L)*sigma^2/2` is charged against it before Kelly ever
    # sees it. Sizing off L*edge instead overstates a 3x position by roughly 6%
    # of its own size at index volatility, and by far more on a volatile single
    # name -- exactly where an oversized levered position does the most damage.
    levered_edge = edge * leverage - variance_drag(leverage, volatility)
    kelly_raw = kelly_fraction(levered_edge, levered_vol)
    candidates: dict[str, float] = {
        "fractional Kelly": kelly_raw * policy.kelly_multiplier,
        "conviction cap": policy.cap_for(conviction),
    }
    if levered_vol > 0:
        candidates["volatility target"] = policy.target_portfolio_vol / levered_vol

    if levered_edge <= 0 < leverage - 1.0:
        return PositionSize(
            symbol=symbol,
            conviction=conviction,
            weight=0.0,
            notional_usd=0.0,
            effective_exposure=0.0,
            leverage=leverage,
            volatility=volatility,
            assumed_edge=edge,
            kelly_raw=0.0,
            binding_constraint=(
                f"variance drag {variance_drag(leverage, volatility):.1%}/yr at "
                f"{leverage:.0f}x exceeds the {edge * leverage:.1%} levered edge: "
                "this position is expected to lose money even if the thesis is right"
            ),
        )

    binding = min(candidates, key=lambda k: candidates[k])
    weight = max(candidates[binding], 0.0)

    notional = weight * capital_usd
    if 0 < notional < policy.min_notional_usd:
        return PositionSize(
            symbol=symbol,
            conviction=conviction,
            weight=0.0,
            notional_usd=0.0,
            effective_exposure=0.0,
            leverage=leverage,
            volatility=volatility,
            assumed_edge=edge,
            kelly_raw=kelly_raw,
            binding_constraint=(
                f"${notional:.2f} is below the ${policy.min_notional_usd:.0f} "
                "minimum: too small to be worth its costs"
            ),
        )

    if leverage != 1.0:
        notes.append(
            f"{weight:.1%} notional is {weight * leverage:.1%} of exposure at "
            f"{leverage:.0f}x -- sleeve and beta limits count the larger number"
        )
    if binding == "fractional Kelly" and kelly_raw > 1.0:
        notes.append(
            f"full Kelly here is {kelly_raw:.0%} of the book, which is what "
            "happens when an assumed edge is treated as a measured one; the "
            f"{policy.kelly_multiplier:.2f} multiplier is doing the real work"
        )

    return PositionSize(
        symbol=symbol,
        conviction=conviction,
        weight=weight,
        notional_usd=notional,
        effective_exposure=weight * leverage,
        leverage=leverage,
        volatility=volatility,
        assumed_edge=edge,
        kelly_raw=kelly_raw,
        binding_constraint=binding,
        notes=notes,
    )


@dataclass
class BookSizing:
    """A whole sized book, plus what had to be given up to make it fit."""

    positions: list[PositionSize]
    capital_usd: float
    gross_effective: float
    scaled_by: float = 1.0
    notes: list[str] = field(default_factory=list)
    refused_by_hard_policy: list[str] = field(default_factory=list)
    allocation_checked: bool = False

    @property
    def held(self) -> list[PositionSize]:
        return [p for p in self.positions if p.held]

    @property
    def within_hard_policy(self) -> bool:
        """Only the allocation checks. No stop or execution approval is implied."""
        return self.allocation_checked and not self.refused_by_hard_policy

    def render(self) -> str:
        lines = [
            f"  book on ${self.capital_usd:,.2f}  "
            f"gross effective exposure {self.gross_effective:.1%}  "
            f"{len(self.held)} positions"
        ]
        if self.scaled_by != 1.0:
            lines.append(f"  scaled by {self.scaled_by:.3f} to fit the gross limit")
        lines.extend(p.render() for p in self.positions)
        lines.extend(f"  note  {n}" for n in self.notes)
        if self.refused_by_hard_policy:
            lines.append("")
            lines.append(
                "  THIS BOOK CANNOT BE TRADED AS SIZED. config/risk_policy.yaml "
                "refuses the following, and only an operator editing that file "
                "by hand can change it:"
            )
            lines.extend(f"    refused  {r}" for r in self.refused_by_hard_policy)
        return "\n".join(lines)


SECTORS_PATH = reference("sectors.json")


@lru_cache(maxsize=1)
def load_sectors(path: str | None = None) -> dict[str, tuple[str, str]]:
    """Symbol to (sector, SIC code). Empty when the reference file is absent.

    An unknown symbol contributes to no sector bucket rather than to a catch-all
    one. Pooling every unclassified name into UNKNOWN and testing that against a
    sector limit is how a limit fires for a reason nobody can act on -- an
    operator who sees a concentration breach in a bucket that is not a sector
    learns to ignore the check.
    """
    target = Path(path) if path else SECTORS_PATH
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {
        str(symbol): (str(entry.get("sector", "")), str(entry.get("sic", "")))
        for symbol, entry in payload.items()
        if isinstance(entry, dict)
    }


def reconcile_with_hard_policy(
    book: BookSizing,
    *,
    policy: RiskPolicy | None = None,
    sectors: dict[str, tuple[str, str]] | None = None,
) -> list[str]:
    """Every way the sized book exceeds the hard envelope, in plain language.

    This function reports; it never adjusts. That split is deliberate and it is
    the whole reason it exists. `SizingPolicy` is an aggression dial the operator
    is free to turn, and `config/risk_policy.yaml` is a hard envelope that
    safety invariant 7 says may only be TIGHTENED at runtime -- raising a limit
    requires editing the file by hand, so that the change leaves a diff in git.

    If this module silently clipped the book down to the hard limits, the
    operator would see a plausible-looking set of weights and never learn that
    the aggression they asked for was quietly discarded. If it silently raised
    the limits, it would violate invariant 7. Reporting the conflict is the only
    option that leaves the decision where it belongs.
    """
    policy = policy or RiskPolicy.load()
    refusals: list[str] = []
    held = book.held

    for position in held:
        cap = float(policy.per_trade.max_position_pct)
        if position.weight > cap + 1e-12:
            refusals.append(
                f"{position.symbol} at {position.weight:.1%} exceeds "
                f"per_trade.max_position_pct of {cap:.1%}"
            )

    gross_cap = float(policy.portfolio.max_gross_exposure_pct)
    if book.gross_effective > gross_cap + 1e-12:
        refusals.append(
            f"gross effective exposure {book.gross_effective:.1%} exceeds "
            f"portfolio.max_gross_exposure_pct of {gross_cap:.1%}"
        )

    max_positions = int(policy.portfolio.max_open_positions)
    if len(held) > max_positions:
        refusals.append(
            f"{len(held)} positions exceeds portfolio.max_open_positions "
            f"of {max_positions}"
        )

    # Sector and industry concentration, which nothing here checked until a
    # ranking made the omission obvious. A conviction scorecard with a value
    # tilt clusters hard into whatever is cheap: the top ten on 2026-09-18 sized
    # to 51.1% Energy and 35.0% Industrials against a 35% sector limit -- three
    # shipping names, five energy names, four insurers. Buying that list without
    # this check is a concentrated sector bet taken for a diversified book.
    lookup = load_sectors() if sectors is None else sectors
    if lookup:
        sector_weight: dict[str, float] = {}
        industry_weight: dict[str, float] = {}
        for position in held:
            sector, sic = lookup.get(position.symbol, ("", ""))
            # Unknown contributes to no bucket: see load_sectors.
            if sector and sector != "UNKNOWN":
                sector_weight[sector] = (
                    sector_weight.get(sector, 0.0) + position.effective_exposure
                )
            if sic:
                industry_weight[sic] = (
                    industry_weight.get(sic, 0.0) + position.effective_exposure
                )

        sector_cap = float(policy.portfolio.max_sector_pct)
        for sector, weight in sorted(sector_weight.items(), key=lambda kv: -kv[1]):
            if weight > sector_cap + 1e-12:
                names = ", ".join(
                    p.symbol for p in held if lookup.get(p.symbol, ("", ""))[0] == sector
                )
                refusals.append(
                    f"{sector} is {weight:.1%} of exposure ({names}) against "
                    f"portfolio.max_sector_pct of {sector_cap:.1%}"
                )

        industry_cap = float(policy.portfolio.max_industry_pct)
        for sic, weight in sorted(industry_weight.items(), key=lambda kv: -kv[1]):
            if weight > industry_cap + 1e-12:
                names = ", ".join(
                    p.symbol for p in held if lookup.get(p.symbol, ("", ""))[1] == sic
                )
                refusals.append(
                    f"SIC {sic} is {weight:.1%} of exposure ({names}) against "
                    f"portfolio.max_industry_pct of {industry_cap:.1%}"
                )

    levered = [p for p in held if p.leverage != 1.0]
    levered_weight = sum(p.weight for p in levered)
    letf_cap = float(policy.portfolio.max_leveraged_etf_pct)
    if levered_weight > letf_cap + 1e-12:
        refusals.append(
            f"leveraged positions total {levered_weight:.1%} of capital "
            f"({', '.join(p.symbol for p in levered)}) against "
            f"portfolio.max_leveraged_etf_pct of {letf_cap:.1%}"
        )

    return refusals


def size_book(
    candidates: list[tuple[str, float, float, float]],
    *,
    capital_usd: float,
    policy: SizingPolicy | None = None,
    check_hard_policy: bool = True,
    hard_policy: RiskPolicy | None = None,
) -> BookSizing:
    """Size a whole book from (symbol, conviction, volatility, leverage) rows.

    When the sized positions together breach `max_effective_gross`, every weight
    is scaled by a single common factor rather than trimming the largest.
    Trimming the top would silently invert the ranking the scorecard produced --
    the highest-conviction name would end up the same size as the second, which
    is the one outcome the conviction-scaled cap exists to prevent.
    """
    policy = policy or SizingPolicy()
    sized = [
        size_position(
            symbol,
            conviction=conviction,
            volatility=volatility,
            capital_usd=capital_usd,
            policy=policy,
            leverage=leverage,
        )
        for symbol, conviction, volatility, leverage in candidates
    ]

    gross = sum(p.effective_exposure for p in sized)
    notes: list[str] = []
    scale = 1.0

    if gross > policy.max_effective_gross and gross > 0:
        scale = policy.max_effective_gross / gross
        notes.append(
            f"requested {gross:.1%} effective gross against a "
            f"{policy.max_effective_gross:.0%} limit: every position scaled by "
            f"{scale:.3f}, ranking preserved"
        )
        sized = [
            PositionSize(
                symbol=p.symbol,
                conviction=p.conviction,
                weight=p.weight * scale,
                notional_usd=p.notional_usd * scale,
                effective_exposure=p.effective_exposure * scale,
                leverage=p.leverage,
                volatility=p.volatility,
                assumed_edge=p.assumed_edge,
                kelly_raw=p.kelly_raw,
                binding_constraint=(
                    "gross exposure limit" if p.held else p.binding_constraint
                ),
                notes=p.notes,
            )
            for p in sized
        ]
        gross = sum(p.effective_exposure for p in sized)

    dropped = [p for p in sized if not p.held]
    if dropped:
        notes.append(
            f"{len(dropped)} of {len(sized)} candidates not held: "
            + ", ".join(f"{p.symbol} ({p.binding_constraint})" for p in dropped)
        )

    book = BookSizing(
        positions=sized,
        capital_usd=capital_usd,
        gross_effective=gross,
        scaled_by=scale,
        notes=notes,
    )

    if check_hard_policy:
        try:
            book.refused_by_hard_policy = reconcile_with_hard_policy(
                book, policy=hard_policy
            )
            book.allocation_checked = True
        except FileNotFoundError:
            # Refusing to size at all would be wrong -- this module is used in
            # research where no envelope is loaded. Saying nothing would be
            # worse, because the caller would read an empty refusal list as
            # "the hard policy allows this".
            book.notes.append(
                "config/risk_policy.yaml was not found, so this book has NOT "
                "been checked against the hard envelope; an empty refusal list "
                "here does not mean it would be permitted"
            )
    return book
