"""Persisted exit plans.

In tests/safety because the invariants are the point: a stop may only ratchet,
only an operator may change a plan on a held position, and history is kept
rather than overwritten.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from jarvis.core.signals import ExitPlan
from jarvis.execution.exit_plans import (
    ExitPlanStore,
    PlanAuthorityError,
)

NOW = dt.datetime(2026, 9, 2, 15, 0, tzinfo=dt.UTC)


def plan(stop: str = "95", **kw) -> ExitPlan:
    kw.setdefault("is_long", True)
    return ExitPlan(stop_price=Decimal(stop), **kw)


def store(tmp_path) -> ExitPlanStore:
    return ExitPlanStore(tmp_path / "exit_plans.jsonl")


# -- the ratchet -------------------------------------------------------------


def test_a_stop_may_be_tightened(tmp_path) -> None:
    s = store(tmp_path)
    s.set_plan("AAA", plan("95"), actor="operator")
    s.set_plan("AAA", plan("98"), actor="operator")
    assert s.current("AAA").stop_price == Decimal("98")


def test_a_stop_may_never_be_loosened(tmp_path) -> None:
    """Widening a stop because a trade is losing is the single most reliable
    way to turn a small loss into an account-ending one."""
    s = store(tmp_path)
    s.set_plan("AAA", plan("95"), actor="operator")
    with pytest.raises(ValueError, match="refusing to widen"):
        s.set_plan("AAA", plan("90"), actor="operator")
    assert s.current("AAA").stop_price == Decimal("95")


def test_a_stop_may_not_be_removed(tmp_path) -> None:
    """Removing a stop is the weakest possible move."""
    s = store(tmp_path)
    s.set_plan("AAA", plan("95"), actor="operator")
    with pytest.raises(PlanAuthorityError, match="refusing to remove"):
        s.set_plan("AAA", ExitPlan(is_long=True), actor="operator")


def test_a_short_position_ratchets_downward(tmp_path) -> None:
    s = store(tmp_path)
    s.set_plan("AAA", plan("105", is_long=False), actor="operator")
    s.set_plan("AAA", plan("102", is_long=False), actor="operator")
    assert s.current("AAA").stop_price == Decimal("102")
    with pytest.raises(ValueError, match="refusing to widen"):
        s.set_plan("AAA", plan("110", is_long=False), actor="operator")


def test_the_store_exposes_no_way_to_replace_or_delete(tmp_path) -> None:
    s = store(tmp_path)
    for forbidden in ("delete", "remove", "replace", "clear", "overwrite", "reset"):
        assert not hasattr(s, forbidden)


# -- authority ---------------------------------------------------------------


def test_only_an_operator_may_set_a_plan(tmp_path) -> None:
    """The pressure to move a stop arrives exactly when a trade is going badly,
    which is when no automated caller should be able to."""
    s = store(tmp_path)
    for actor in ("system", "strategy", "model", "scheduler", ""):
        with pytest.raises(PlanAuthorityError, match="only an operator"):
            s.set_plan("AAA", plan(), actor=actor)


def test_no_parameter_bypasses_the_ratchet(tmp_path) -> None:
    import inspect

    parameters = set(inspect.signature(ExitPlanStore.set_plan).parameters)
    assert not parameters & {"force", "override", "bypass", "allow_widen"}


def test_the_store_holds_nothing_that_could_trade(tmp_path) -> None:
    s = store(tmp_path)
    for forbidden in ("submit", "broker", "client", "place_order", "execute"):
        assert not hasattr(s, forbidden)


# -- history is kept ---------------------------------------------------------


def test_every_version_is_retained(tmp_path) -> None:
    """If a stop moved, the question afterwards is when and which way."""
    s = store(tmp_path)
    s.set_plan("AAA", plan("95"), actor="operator", note="initial")
    s.set_plan("AAA", plan("99"), actor="operator", note="trailed up")
    history = s.history("AAA")
    assert [str(r.plan.stop_price) for r in history] == ["95", "99"]
    assert [r.note for r in history] == ["initial", "trailed up"]
    assert all(r.actor == "operator" for r in history)


def test_plans_survive_a_reload(tmp_path) -> None:
    path = tmp_path / "exit_plans.jsonl"
    first = ExitPlanStore(path)
    first.set_plan(
        "AAA",
        plan("95", target_price=Decimal("120"), time_stop=NOW),
        actor="operator",
    )
    revived = ExitPlanStore(path)
    restored = revived.current("AAA")
    assert restored.stop_price == Decimal("95")
    assert restored.target_price == Decimal("120")
    assert restored.time_stop == NOW


def test_the_ratchet_still_applies_after_a_reload(tmp_path) -> None:
    path = tmp_path / "exit_plans.jsonl"
    ExitPlanStore(path).set_plan("AAA", plan("95"), actor="operator")
    revived = ExitPlanStore(path)
    with pytest.raises(ValueError, match="refusing to widen"):
        revived.set_plan("AAA", plan("90"), actor="operator")


def test_a_truncated_final_line_does_not_lose_the_rest(tmp_path) -> None:
    path = tmp_path / "exit_plans.jsonl"
    s = ExitPlanStore(path)
    s.set_plan("AAA", plan("95"), actor="operator")
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"symbol": "BB')
    revived = ExitPlanStore(path)
    assert revived.current("AAA").stop_price == Decimal("95")


# -- what it tells the operator ---------------------------------------------


def test_held_names_with_no_plan_are_reported(tmp_path) -> None:
    s = store(tmp_path)
    s.set_plan("AAA", plan(), actor="operator")
    assert s.unprotected({"AAA", "BBB", "CCC"}) == ["BBB", "CCC"]


def test_plans_for_names_no_longer_held_are_reported_not_deleted(tmp_path) -> None:
    """Discarding them would erase the evidence of how a closed position was
    managed, which is the whole point of keeping the record."""
    s = store(tmp_path)
    s.set_plan("GONE", plan(), actor="operator")
    assert s.orphaned({"AAA"}) == ["GONE"]
    assert s.current("GONE") is not None


def test_all_current_hands_the_monitor_what_it_needs(tmp_path) -> None:
    s = store(tmp_path)
    s.set_plan("AAA", plan("95"), actor="operator")
    s.set_plan("AAA", plan("97"), actor="operator")
    s.set_plan("BBB", plan("50"), actor="operator")
    current = s.all_current()
    assert set(current) == {"AAA", "BBB"}
    assert current["AAA"].stop_price == Decimal("97")


def test_render_names_the_unprotected(tmp_path) -> None:
    s = store(tmp_path)
    s.set_plan("AAA", plan(), actor="operator")
    text = s.render({"AAA", "BBB"})
    assert "NO PLAN ON RECORD" in text and "BBB" in text


def test_symbols_are_normalised(tmp_path) -> None:
    s = store(tmp_path)
    s.set_plan(" aaa ", plan("95"), actor="operator")
    assert s.current("AAA") is not None
    with pytest.raises(ValueError, match="refusing to widen"):
        s.set_plan("aaa", plan("90"), actor="operator")
