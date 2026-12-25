"""The paper policy overlay: operator-written, one field wide, paper runner only.

Invariant 7 lets only the operator loosen a hard limit, by editing a file.
`config/risk_policy_paper.yaml` is such a file, scoped to simulated money.
These tests keep it from becoming a general back door.
"""

from __future__ import annotations

import ast
from decimal import Decimal
from pathlib import Path

import pytest

from jarvis.risk.policy import (
    DEFAULT_PAPER_OVERLAY_PATH,
    PAPER_OVERRIDABLE,
    RiskPolicy,
    RiskPolicyViolation,
    load_paper_policy,
)

REPO = Path(__file__).resolve().parents[2]


def _overlay(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "risk_policy_paper.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_no_overlay_means_the_hard_policy_unchanged(tmp_path: Path) -> None:
    policy, applied = load_paper_policy(overlay=tmp_path / "absent.yaml")
    assert applied == {}
    assert policy == RiskPolicy.load()


def test_overlay_changes_only_the_named_field(tmp_path: Path) -> None:
    hard = RiskPolicy.load()
    policy, applied = load_paper_policy(
        overlay=_overlay(tmp_path, "per_trade:\n  min_expected_edge_bps: 0\n"))
    assert applied == {"per_trade.min_expected_edge_bps": Decimal("0")}
    assert policy.per_trade.min_expected_edge_bps == Decimal("0")
    # Every other limit is the hard policy's, field for field.
    restored = policy.per_trade.model_copy(
        update={"min_expected_edge_bps": hard.per_trade.min_expected_edge_bps})
    assert policy.model_copy(update={"per_trade": restored}) == hard


@pytest.mark.parametrize("text", [
    "per_trade:\n  max_risk_pct: 0.5\n",              # a field not on the list
    "loss_limits:\n  max_drawdown_pct: 0.9\n",        # breakers are never paper-overridable
    "per_trade:\n  min_expected_edge_bps: -5\n",      # negative
    "per_trade:\n  min_expected_edge_bps: .nan\n",    # not finite
    "per_trade:\n  min_expected_edge_bps: true\n",    # not a number
    "per_trade:\n  min_expected_edge_bps: lots\n",
    "per_trade: 3\n",
    "- per_trade\n",
])
def test_anything_else_refuses_to_load(tmp_path: Path, text: str) -> None:
    with pytest.raises(RiskPolicyViolation):
        load_paper_policy(overlay=_overlay(tmp_path, text))


def test_the_allow_list_is_only_the_edge_minimum() -> None:
    # Widening this list is a deliberate, reviewed change, never a side effect.
    assert frozenset({("per_trade", "min_expected_edge_bps")}) == PAPER_OVERRIDABLE


def test_only_the_paper_runner_loads_the_overlay() -> None:
    users = sorted(
        str(p.relative_to(REPO)).replace("\\", "/")
        for folder in ("jarvis", "scripts")
        for p in (REPO / folder).rglob("*.py")
        if "load_paper_policy" in p.read_text(encoding="utf-8", errors="ignore")
    )
    assert users == ["jarvis/risk/policy.py", "scripts/run_paper_catalyst.py"]


def test_only_the_loader_knows_where_the_overlay_lives() -> None:
    """Code can read the overlay only through load_paper_policy, which never
    writes. No other module holds its path, so none can create or edit it."""
    holders = []
    for folder in ("jarvis", "scripts"):
        for p in (REPO / folder).rglob("*.py"):
            tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"))
            for node in ast.walk(tree):
                if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                        and DEFAULT_PAPER_OVERLAY_PATH.name in node.value) \
                        or (isinstance(node, (ast.Name, ast.alias, ast.Attribute))
                            and "DEFAULT_PAPER_OVERLAY_PATH" in ast.dump(node)):
                    holders.append(str(p.relative_to(REPO)).replace("\\", "/"))
                    break
    assert sorted(set(holders)) == ["jarvis/risk/policy.py"]
