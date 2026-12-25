"""Turning a ranked cross-section into trade proposals.

This is the missing link between the research panel and the execution pipeline.
Everything on the research side produces tables; everything on the execution
side consumes `TradeProposal` objects with exit plans attached. Nothing joined
the two, which is why the eighteen-stage pipeline had never run end to end.

**It makes no claim that any feature works.** The ranker takes whichever feature
it is given. Five feature families have been tested in this project and five
rejected, including the slow moving-average family that this ranker would most
naturally be pointed at, so a component that hard-coded a signal would be
encoding a result the research does not support. Choosing the feature is the
strategy's job and the strategy's evidence to produce; this is the plumbing that
carries the choice, and it is needed whatever the eventual answer turns out to
be.

**Every proposal carries a complete exit plan before it is proposed.** Not
afterwards, and not optionally. `TradeSignal` already refuses an entry whose loss
is unquantified, and that refusal is the right shape: a trade nobody has decided
how to leave cannot be sized, cannot be compared against holding cash, and
becomes a position that is held because closing it was never planned. The stop
is a multiple of ATR rather than a percentage, so a quiet utility and a volatile
biotech get stops that mean the same thing in units of their own noise.

**The time stop is set at proposal time.** For a 2-20 day system the holding
period is part of the thesis, not an afterthought -- if the move has not
happened in twenty sessions the reason for being there has expired, whatever the
price is doing.

**Ranking is not sizing.** The ranker says which names and in what order. How
much, if anything, is `RiskManager`'s decision and it can refuse entirely. That
separation is the reason a ranking bug cannot become a position-size bug.

**Without a measured edge, nothing can trade -- and that is the point.**
`expected_edge_bps` defaults to None, and `RiskManager` rejects any signal that
does not quantify its expected edge. Those two facts together mean a ranking
built on an unvalidated feature is structurally unable to produce an executable
order, no matter how the rest of the system is configured. That is not an
oversight in either component. Every candidate trade has to compete against
holding cash, and a trade with no edge estimate cannot be compared to anything;
the number has to come from research that measured it, and no feature family in
this project has yet produced one. Supplying `expected_edge_bps` is therefore a
deliberate act with evidence behind it, not a field to fill in to make the
pipeline proceed.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from decimal import Decimal

import pandas as pd

from jarvis.core.clock import utc_now
from jarvis.core.enums import RegimeLabel, SignalDirection
from jarvis.core.signals import ExitPlan, TradeProposal, TradeSignal
from jarvis.intelligence.permissions import RegimePermissions, StrategyFamily

__all__ = ["RankedCandidate", "SwingRanker", "SwingSignalConfig"]


@dataclass(frozen=True)
class SwingSignalConfig:
    """How a ranking becomes proposals."""

    feature: str
    strategy_id: str
    strategy_version: str = "0.1.0"
    family: StrategyFamily = StrategyFamily.MOMENTUM

    # True ranks descending, so the largest feature value is the best candidate.
    higher_is_better: bool = True

    max_candidates: int = 10

    # Stop distance in ATR. Wide enough that ordinary daily noise does not
    # trigger it -- a 1-ATR stop on a 20-day hold is a coin flip against the
    # instrument's own volatility rather than against the thesis.
    stop_atr_multiple: Decimal = Decimal("2.5")

    # Sessions. The outer edge of the swing horizon: past it, the reason for
    # holding has expired regardless of price.
    holding_days: int = 20

    # A name whose feature is missing is skipped rather than ranked last.
    # Ranking it last is a decision about it; skipping says we have no opinion.
    require_feature: bool = True

    # Net expected edge, in basis points, from research that measured it.
    #
    # None by default, and left None deliberately: `RiskManager` rejects a
    # signal that does not quantify its expected edge, so a ranker pointed at an
    # unvalidated feature cannot produce an executable order. Filling this in to
    # get past the risk gate would be inventing the one number the entire
    # decision rests on. It should be set only from a study that measured it,
    # net of costs, and survived correction -- which nothing here has yet.
    expected_edge_bps: Decimal | None = None


@dataclass(frozen=True)
class RankedCandidate:
    """One name the ranker would consider, with the numbers behind it."""

    symbol: str
    rank: int
    score: float
    price: Decimal
    atr: Decimal
    sector: str = "UNKNOWN"


class SwingRanker:
    """Ranks a cross-section and emits gated-ready proposals.

    Deliberately deterministic and free of any model. Given the same panel slice
    and config it produces the same proposals, which is what makes a shadow
    record comparable across runs and what keeps an LLM out of the path between
    a signal and an order.
    """

    def __init__(self, config: SwingSignalConfig) -> None:
        self.config = config

    def rank(self, cross_section: pd.DataFrame) -> list[RankedCandidate]:
        """Rank one date's cross-section. Returns at most `max_candidates`.

        `cross_section` needs `symbol`, the configured feature, `close` and
        `atr`; `sector` is used when present. Rows missing the feature or a
        usable ATR are skipped: a proposal whose stop distance cannot be
        computed is a proposal whose loss is unquantified.

        **`close` must be the price that could actually be paid.** For a live
        cross-section built from the most recent bar this is automatic: split
        adjustment normalises history *to* the latest bar, so the adjusted and
        raw closes are equal there by construction, and a check across 300 names
        found no divergence. It stops being automatic the moment a *historical*
        row is used to build a proposal -- a name that has since split carries an
        adjusted close that nobody could have traded at, and the stop derived
        from it is equally fictional. Feed historical rows their raw close.
        """
        config = self.config
        needed = ["symbol", config.feature, "close", "atr"]
        missing = [c for c in needed if c not in cross_section.columns]
        if missing:
            raise KeyError(f"cross-section is missing {missing}")

        frame = cross_section[
            [*needed, *(["sector"] if "sector" in cross_section.columns else [])]
        ]
        if config.require_feature:
            frame = frame.dropna(subset=[config.feature])
        frame = frame[(frame["atr"] > 0) & (frame["close"] > 0)].dropna(
            subset=["close", "atr"]
        )
        if frame.empty:
            return []

        frame = frame.sort_values(
            config.feature, ascending=not config.higher_is_better
        ).head(config.max_candidates)

        return [
            RankedCandidate(
                symbol=str(row.symbol),
                rank=i,
                score=float(getattr(row, config.feature)),
                price=Decimal(str(round(float(row.close), 4))),
                atr=Decimal(str(round(float(row.atr), 4))),
                sector=str(getattr(row, "sector", "UNKNOWN")),
            )
            for i, row in enumerate(frame.itertuples(), start=1)
        ]

    def exit_plan_for(self, candidate: RankedCandidate, now: dt.datetime) -> ExitPlan:
        """The way out, decided before the way in.

        Stop distance is `stop_atr_multiple` times ATR, so it means the same
        thing across instruments of different volatility -- a fixed percentage
        stop is a tight stop on a quiet name and a loose one on a violent name,
        which is exactly backwards.
        """
        stop = candidate.price - self.config.stop_atr_multiple * candidate.atr
        return ExitPlan(
            stop_price=max(stop, Decimal("0.01")),
            time_stop=now + dt.timedelta(days=self.config.holding_days),
            is_long=True,
            invalidation_note=(
                f"{self.config.feature} rank {candidate.rank}; exit on stop, on "
                f"the {self.config.holding_days}-session time stop, or when the "
                "ranking no longer includes this name"
            ),
        )

    def to_proposals(
        self,
        candidates: list[RankedCandidate],
        *,
        regime: RegimeLabel = RegimeLabel.UNKNOWN,
        permissions: RegimePermissions | None = None,
        now: dt.datetime | None = None,
    ) -> list[TradeProposal]:
        """Wrap candidates as shadow proposals with exit plans attached.

        `shadow=True` on every proposal. Only `ExecutionEngine` can clear that,
        and only after the gate ledger says every pre-submission stage passed --
        this class cannot make a trade live and has no way to reach one that
        could.

        If the regime forbids this strategy family, nothing is emitted at all.
        Producing proposals that will certainly be refused downstream would fill
        the journal with noise and obscure the entries that were genuinely
        considered.
        """
        if permissions is not None and not permissions.allows(self.config.family):
            return []

        moment = now or utc_now()
        proposals = []
        for candidate in candidates:
            plan = self.exit_plan_for(candidate, moment)
            risk_per_share = candidate.price - (plan.stop_price or Decimal("0"))
            downside_bps = (
                risk_per_share / candidate.price * Decimal("10000")
                if candidate.price > 0
                else None
            )
            signal = TradeSignal(
                strategy_id=self.config.strategy_id,
                strategy_version=self.config.strategy_version,
                symbol=candidate.symbol,
                direction=SignalDirection.LONG,
                signal_time=moment,
                # Passed through from config, where it defaults to None. See the
                # module docstring: with no measured edge the risk manager
                # refuses the signal, and that refusal is the system working.
                expected_edge_bps=self.config.expected_edge_bps,
                expected_downside_bps=downside_bps,
                reference_price=candidate.price,
                exit_plan=plan,
                regime_at_signal=regime,
                features={self.config.feature: candidate.score},
                rationale=(
                    f"ranked {candidate.rank} of {len(candidates)} by "
                    f"{self.config.feature}; no validated edge -- research only"
                ),
            )
            proposals.append(
                TradeProposal(signal=signal, exit_plan=plan, shadow=True)
            )
        return proposals
