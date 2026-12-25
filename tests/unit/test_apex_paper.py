"""The APEX top-N paper strategy: target selection, rebalance and order shape."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

from jarvis.apex.paper import (
    PaperPolicy,
    assumed_edge_bps,
    build_entry_proposal,
    limit_order,
    plan_rebalance,
    select_targets,
    whole_shares,
)
from jarvis.core.enums import OrderSide, RegimeLabel

RANKED = [("A", 0.84), ("B", 0.82), ("C", 0.80), ("D", 0.78), ("E", 0.77)]
NOW = dt.datetime(2026, 9, 23, 15, 0, tzinfo=dt.UTC)


def test_flagged_names_are_replaced_not_left_empty() -> None:
    targets, excluded = select_targets(RANKED, {"B": "share count mismatch"}, 3)
    assert [s for s, _ in targets] == ["A", "C", "D"]
    assert excluded == {"B": "share count mismatch"}


def test_rebalance_sells_dropouts_buys_entrants_and_holds_the_rest() -> None:
    plan = plan_rebalance(RANKED, {}, {"A", "Z"}, Decimal("1000"), PaperPolicy(top_n=3))
    assert plan.sells == ["Z"]
    assert [s for s, _ in plan.buys] == ["B", "C"]
    assert plan.holds == ["A"]
    assert plan.target_notional == Decimal("316.66")


def test_assumed_edge_is_scaled_to_the_hold() -> None:
    # 8%/yr x 0.75 conviction x 20/252 = 47.62bps
    assert assumed_edge_bps(0.75, PaperPolicy()) == Decimal("47.62")


def test_whole_shares_round_down() -> None:
    assert whole_shares(Decimal("316.66"), Decimal("100")) == Decimal("3")
    assert whole_shares(Decimal("50"), Decimal("0")) == Decimal("0")


def test_limit_order_crosses_the_touch_by_the_collar() -> None:
    buy = limit_order("A", OrderSide.BUY, Decimal("3"), bid=Decimal("99.90"),
                      ask=Decimal("100.00"), last=Decimal("99.95"), collar=0.002,
                      client_ref_id="x", reason="t")
    sell = limit_order("A", OrderSide.SELL, Decimal("3"), bid=Decimal("99.90"),
                       ask=Decimal("100.00"), last=Decimal("99.95"), collar=0.002,
                       client_ref_id="y", reason="t")
    assert buy.limit_price == Decimal("100.20")
    assert sell.limit_price == Decimal("99.70")


def test_no_volatility_means_no_proposal() -> None:
    assert build_entry_proposal("A", 0.8, price=Decimal("100"), volatility=None,
                                regime=RegimeLabel.RISK_ON, policy=PaperPolicy(),
                                now=NOW) is None


def test_entry_proposal_carries_a_stop_and_labels_the_edge_assumed() -> None:
    proposal = build_entry_proposal("A", 0.8, price=Decimal("100"), volatility=0.30,
                                    regime=RegimeLabel.RISK_ON, policy=PaperPolicy(),
                                    now=NOW)
    assert proposal is not None
    plan = proposal.signal.exit_plan
    assert plan.stop_price < Decimal("100") < plan.target_price
    assert "ASSUMED" in proposal.signal.rationale
