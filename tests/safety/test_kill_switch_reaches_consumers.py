"""The kill switch has to reach the code that would obey it.

`RiskState.halt` was tested. `RiskState.save` and `.load` were tested. What was
never tested is the join: that a halt an operator writes is the halt every other
component reads.

It was not. The CLI wrote to `data/live/risk_state.json` and read it back, while
`run_scheduler.py` and `run_shadow_decisions.py` each constructed a fresh
`RiskState()`. So `jarvis stop-trading` printed "TRADING HALTED. New entries are
blocked" and the scheduler's circuit-breaker job went on reporting `new risk
blocked=False`.

Nothing could have traded through it — autonomy is off, no strategy is approved,
and the risk manager refuses every proposal on other grounds. But a kill switch
that is not connected to its consumers is not a kill switch, and the failure is
silent because a clean state looks exactly like a healthy one.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from jarvis.core.enums import CircuitBreakerReason
from jarvis.risk.breakers import DEFAULT_STATE_PATH, RiskState

REPO = Path(__file__).resolve().parents[2]


# -- one canonical location --------------------------------------------------


def test_there_is_exactly_one_canonical_state_path() -> None:
    """Spelled out in one place. It used to live only in the CLI, which is how
    every other consumer ended up reading a different, empty state."""
    assert DEFAULT_STATE_PATH.name == "risk_state.json"
    assert DEFAULT_STATE_PATH.parent.name == "live"


def test_the_cli_uses_the_canonical_path() -> None:
    from jarvis.cli.main import STATE_PATH

    assert STATE_PATH == DEFAULT_STATE_PATH


# -- a written halt is a read halt ------------------------------------------


def test_a_halt_survives_the_round_trip(tmp_path) -> None:
    path = tmp_path / "risk_state.json"
    state = RiskState()
    state.halt("operator stop", by="operator")
    state.save(path)

    reloaded = RiskState.load(path)
    assert reloaded.manual_halt
    assert reloaded.new_risk_blocked()
    assert any("manual halt" in r for r in reloaded.blocking_reasons())


def test_a_bare_state_does_not_see_a_persisted_halt(tmp_path) -> None:
    """The bug, pinned. This is what every consumer used to do, and why the
    halt was invisible."""
    path = tmp_path / "risk_state.json"
    halted = RiskState()
    halted.halt("operator stop", by="operator")
    halted.save(path)

    assert RiskState.load(path).new_risk_blocked() is True
    assert RiskState().new_risk_blocked() is False


def test_load_default_reads_the_canonical_path() -> None:
    """Whatever is on disk right now -- the point is that it reads it rather
    than inventing a clean slate."""
    assert RiskState.load_default().manual_halt == RiskState.load(
        DEFAULT_STATE_PATH
    ).manual_halt


# -- production entry points must load, not construct -----------------------


def _bare_riskstate_constructions(path: Path) -> list[int]:
    """Lines where `RiskState()` is called with no arguments."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hits = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "RiskState"
            and not node.args
            and not node.keywords
        ):
            hits.append(node.lineno)
    return hits


@pytest.mark.parametrize(
    "script", ["scripts/run_scheduler.py", "scripts/run_shadow_decisions.py"]
)
def test_production_entry_points_never_construct_a_bare_risk_state(script) -> None:
    """A bare `RiskState()` starts clean and will not see an operator halt.
    Production code must call `load_default()`."""
    path = REPO / script
    lines = _bare_riskstate_constructions(path)
    assert lines == [], f"{script} constructs a bare RiskState at line(s) {lines}"


@pytest.mark.parametrize(
    "script", ["scripts/run_scheduler.py", "scripts/run_shadow_decisions.py"]
)
def test_production_entry_points_load_the_state(script) -> None:
    source = (REPO / script).read_text(encoding="utf-8")
    assert "RiskState.load_default()" in source


def test_the_ast_check_can_actually_fail(tmp_path) -> None:
    """A safety test that cannot fail is decoration."""
    offender = tmp_path / "offender.py"
    offender.write_text("from x import RiskState\nstate = RiskState()\n", encoding="utf-8")
    assert _bare_riskstate_constructions(offender) == [2]

    clean = tmp_path / "clean.py"
    clean.write_text(
        "from x import RiskState\nstate = RiskState.load_default()\n", encoding="utf-8"
    )
    assert _bare_riskstate_constructions(clean) == []


# -- the properties the switch has to keep ----------------------------------


def test_a_halt_never_blocks_an_exit() -> None:
    """A halt that also trapped the portfolio would create risk in exactly the
    conditions that caused the halt."""
    state = RiskState()
    state.halt("operator stop", by="operator")
    assert state.new_risk_blocked()
    assert state.exits_allowed()


def test_only_an_operator_may_lift_a_halt() -> None:
    state = RiskState()
    state.halt("operator stop", by="operator")
    for actor in ("system", "strategy", "scheduler", ""):
        with pytest.raises(PermissionError, match="only the operator"):
            state.resume(actor=actor)
    state.resume(actor="operator")
    assert not state.manual_halt


def test_an_unreadable_state_file_halts_rather_than_assumes_safety(tmp_path) -> None:
    """JARVIS cannot prove it is safe to trade, so it assumes it is not."""
    corrupt = tmp_path / "risk_state.json"
    corrupt.write_text("{ not json", encoding="utf-8")
    state = RiskState.load(corrupt)
    assert state.new_risk_blocked()
    assert state.is_tripped(CircuitBreakerReason.STATE_INTEGRITY_UNCERTAIN)


def test_a_missing_state_file_is_not_treated_as_a_halt(tmp_path) -> None:
    """Absence is a first run, not a fault. Treating it as a halt would mean a
    fresh install could never start."""
    assert not RiskState.load(tmp_path / "nope.json").new_risk_blocked()


def test_load_default_has_no_parameters_to_point_it_elsewhere() -> None:
    """It exists to be the one obvious call. An override would reintroduce the
    problem it fixes."""
    parameters = set(inspect.signature(RiskState.load_default).parameters)
    assert parameters == set()
