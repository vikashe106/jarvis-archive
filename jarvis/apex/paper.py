"""APEX top-N on paper: turn the conviction shortlist into a paper book.

This is a SHADOW strategy by construction. APEX does not estimate expected
returns (rule 1 in CLAUDE.md), so the edge every signal here carries is the
ASSUMED one from `SizingPolicy.assumed_edge`, scaled to the holding period and
labelled as assumed in the rationale. A paper record accumulated from it is
evidence about the ranking, and the only honest way to get that evidence; it is
not a measured edge and must not be quoted as one.

The rules, all deterministic:

  - **Targets:** the top `n` names of the ranked shortlist, after removing any
    name the scan itself flagged -- share-count mismatch (every market-cap
    ratio wrong by the class ratio) or a stale price.
  - **Weights:** equal. Conviction orders the list; it does not size it here,
    because conviction is a ranking of evidence, not a calibrated return.
  - **Rebalance:** sell what fell out of the targets, buy what came in. A name
    still in the targets is left alone rather than trimmed back to weight --
    drift trades cost spread and buy nothing a ranking can justify.
  - **Orders:** whole shares, marketable limit orders a small collar through
    the touch. Whole shares so a resting stop remains possible.

Every buy still passes the full `DecisionEngine` gate walk and the
`RiskManager`'s hard limits. This module proposes; it cannot place anything.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

from jarvis.apex.exits import ExitPolicy, plan_exit
from jarvis.apex.sizing import SizingPolicy
from jarvis.core.enums import OrderSide, OrderType, RegimeLabel, SignalDirection
from jarvis.core.orders import OrderIntent
from jarvis.core.signals import ExitPlan, TradeProposal, TradeSignal

__all__ = [
    "STRATEGY_ID",
    "STRATEGY_VERSION",
    "PaperPolicy",
    "RebalancePlan",
    "assumed_edge_bps",
    "build_entry_proposal",
    "limit_order",
    "plan_rebalance",
    "select_targets",
]

STRATEGY_ID = "apex_topn_paper"
STRATEGY_VERSION = "1"

TRADING_DAYS = 252


@dataclass(frozen=True)
class PaperPolicy:
    """Every knob of the paper strategy. Changing one is a new version."""

    top_n: int = 10
    #: Share of account value put to work; the rest stays as a cash buffer so
    #: a limit that fills a cent higher does not bounce for buying power.
    invested_fraction: float = 0.95
    holding_days: int = 20
    #: Limit price collar through the touch, as a fraction. 0.2% on a buy pays
    #: up to the ask plus a little; a marketable limit, never a market order.
    collar: float = 0.002
    sizing: SizingPolicy = field(default_factory=SizingPolicy)
    exits: ExitPolicy = field(default_factory=ExitPolicy)


@dataclass
class RebalancePlan:
    """What the rebalance wants, before any gate has looked at it."""

    targets: list[tuple[str, float]]
    excluded: dict[str, str]
    sells: list[str]
    buys: list[tuple[str, float]]
    holds: list[str]
    target_notional: Decimal

    def render(self) -> str:
        lines = [
            f"targets ({len(self.targets)}): "
            + ", ".join(f"{s} {c:.2f}" for s, c in self.targets),
            f"per-name notional ${self.target_notional:,.2f}",
        ]
        if self.excluded:
            lines.append(
                "excluded: " + "; ".join(f"{s} ({why})" for s, why in self.excluded.items())
            )
        lines.append(f"sell {self.sells or 'nothing'}")
        lines.append(f"buy  {[s for s, _ in self.buys] or 'nothing'}")
        lines.append(f"hold {self.holds or 'nothing'}")
        return "\n".join(lines)


def select_targets(
    ranked: list[tuple[str, float]],
    flagged: dict[str, str],
    n: int,
) -> tuple[list[tuple[str, float]], dict[str, str]]:
    """Top `n` of the ranking after removing names the scan itself flagged.

    Exclusion happens BEFORE truncation, so a flagged name is replaced by the
    next one down rather than leaving the book a name short.
    """
    targets: list[tuple[str, float]] = []
    excluded: dict[str, str] = {}
    for symbol, conviction in ranked:
        if symbol in flagged:
            excluded[symbol] = flagged[symbol]
            continue
        targets.append((symbol, conviction))
        if len(targets) >= n:
            break
    return targets, excluded


def plan_rebalance(
    ranked: list[tuple[str, float]],
    flagged: dict[str, str],
    held: set[str],
    total_value: Decimal,
    policy: PaperPolicy,
) -> RebalancePlan:
    targets, excluded = select_targets(ranked, flagged, policy.top_n)
    wanted = {s for s, _ in targets}
    per_name = (
        total_value * Decimal(str(policy.invested_fraction)) / Decimal(len(targets))
        if targets
        else Decimal("0")
    ).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
    return RebalancePlan(
        targets=targets,
        excluded=excluded,
        sells=sorted(held - wanted),
        buys=[(s, c) for s, c in targets if s not in held],
        holds=sorted(held & wanted),
        target_notional=per_name,
    )


def assumed_edge_bps(conviction: float, policy: PaperPolicy) -> Decimal:
    """The ASSUMED edge over the hold, in basis points. Not a measurement."""
    annual = policy.sizing.assumed_edge(conviction)
    return Decimal(str(round(annual * policy.holding_days / TRADING_DAYS * 10_000, 2)))


def whole_shares(notional: Decimal, price: Decimal) -> Decimal:
    if price <= 0:
        return Decimal("0")
    return (notional / price).to_integral_value(rounding=ROUND_DOWN)


def build_entry_proposal(
    symbol: str,
    conviction: float,
    *,
    price: Decimal,
    volatility: float | None,
    regime: RegimeLabel,
    policy: PaperPolicy,
    now: dt.datetime,
    strategy_id: str = STRATEGY_ID,
) -> TradeProposal | None:
    """A gated-ready entry proposal, or None when no stop can be placed.

    No volatility means no stop, and no stop means the RiskManager could not
    size the trade anyway -- so the name is skipped here with the reason
    visible to the caller, rather than sent to be refused.
    """
    if volatility is None or not math.isfinite(volatility) or volatility <= 0:
        return None
    levels = plan_exit(symbol, entry=float(price), volatility=volatility, policy=policy.exits)
    if levels is None:
        return None
    cents = Decimal("0.01")
    exit_plan = ExitPlan(
        stop_price=Decimal(str(levels.stop)).quantize(cents, rounding=ROUND_HALF_UP),
        target_price=Decimal(str(levels.target)).quantize(cents, rounding=ROUND_HALF_UP),
        time_stop=now + dt.timedelta(days=round(policy.holding_days * 7 / 5)),
        invalidation_note=f"conviction below {policy.exits.conviction_exit} or out of top {policy.top_n}",
    )
    edge = assumed_edge_bps(conviction, policy)
    signal = TradeSignal(
        strategy_id=strategy_id,
        strategy_version=STRATEGY_VERSION,
        symbol=symbol,
        direction=SignalDirection.LONG,
        signal_time=now,
        expected_edge_bps=edge,
        expected_downside_bps=Decimal(str(round(levels.stop_pct * 10_000, 2))),
        confidence=Decimal(str(round(min(max(conviction, 0.0), 1.0), 4))),
        horizon=dt.timedelta(days=policy.holding_days),
        reference_price=price,
        exit_plan=exit_plan,
        regime_at_signal=regime,
        features={"conviction": conviction, "volatility": volatility},
        model_version="apex-conviction",
        rationale=(
            f"APEX conviction {conviction:.2f}, rank-selected into top "
            f"{policy.top_n}. Edge {edge}bps over {policy.holding_days}d is "
            f"ASSUMED (max_assumed_edge {policy.sizing.max_assumed_edge:.0%}/yr "
            "x conviction), not measured."
        ),
    )
    return TradeProposal(signal=signal, exit_plan=exit_plan, shadow=False)


def build_exit_proposal(symbol: str, price: Decimal, reason: str, now: dt.datetime,
                        strategy_id: str = STRATEGY_ID) -> TradeProposal:
    signal = TradeSignal(
        strategy_id=strategy_id,
        strategy_version=STRATEGY_VERSION,
        symbol=symbol,
        direction=SignalDirection.EXIT,
        signal_time=now,
        reference_price=price,
        rationale=reason,
    )
    return TradeProposal(signal=signal, shadow=False)


def limit_order(
    symbol: str,
    side: OrderSide,
    quantity: Decimal,
    *,
    bid: Decimal | None,
    ask: Decimal | None,
    last: Decimal,
    collar: float,
    client_ref_id: str,
    reason: str,
    strategy_id: str = STRATEGY_ID,
) -> OrderIntent:
    """A marketable whole-share limit: through the touch by `collar`."""
    c = Decimal(str(collar))
    if side is OrderSide.BUY:
        touch = ask if ask and ask > 0 else last
        price = touch * (1 + c)
    else:
        touch = bid if bid and bid > 0 else last
        price = touch * (1 - c)
    return OrderIntent(
        symbol=symbol,
        side=side,
        order_type=OrderType.LIMIT,
        quantity=quantity,
        limit_price=price.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
        client_ref_id=client_ref_id,
        strategy_id=strategy_id,
        strategy_version=STRATEGY_VERSION,
        reason=reason,
    )
