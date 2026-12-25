"""The catalyst paper runner refuses to trade outside its registered experiment."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from jarvis.research.hypothesis_registry import (
    Hypothesis,
    HypothesisRegistry,
    HypothesisStatus,
)

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location(
        "run_paper_catalyst", REPO / "scripts" / "run_paper_catalyst.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _register(path: Path, family: str) -> str:
    h = Hypothesis(statement="s", prediction="p", feature_family=family,
                   universe="catalyst watchlist", horizon="5 sessions",
                   success_criteria={"min_pairs": 100})
    return HypothesisRegistry(path).register(h).hypothesis_id


def test_execute_needs_a_hypothesis(runner, tmp_path) -> None:
    assert "needs --hypothesis" in runner.check_registration(tmp_path / "r.jsonl", None)


def test_unknown_hypothesis_refused(runner, tmp_path) -> None:
    assert "is not in" in runner.check_registration(tmp_path / "r.jsonl", "H-nope")


def test_other_experiments_hypothesis_refused(runner, tmp_path) -> None:
    path = tmp_path / "r.jsonl"
    hid = _register(path, "insider_buying")
    assert "not the catalyst timing experiment" in runner.check_registration(path, hid)


def test_registered_experiment_accepted_until_it_has_a_result(runner, tmp_path) -> None:
    path = tmp_path / "r.jsonl"
    hid = _register(path, runner.FEATURE_FAMILY)
    assert runner.check_registration(path, hid) is None
    HypothesisRegistry(path).record_result(hid, status=HypothesisStatus.TESTED_REJECTED,
                                           result={"pairs": 100}, conclusion="no timing edge")
    assert "experiment is over" in runner.check_registration(path, hid)


def test_registration_script_registers_what_the_runner_requires(runner, tmp_path) -> None:
    spec = importlib.util.spec_from_file_location(
        "register_catalyst_timing", REPO / "scripts" / "register_catalyst_timing.py")
    reg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reg)
    h = reg.hypothesis()
    assert h.feature_family == runner.FEATURE_FAMILY
    path = tmp_path / "r.jsonl"
    HypothesisRegistry(path).register(h)
    assert runner.check_registration(path, h.hypothesis_id) is None
    # Any rule change is a different experiment: a different fingerprint.
    from jarvis.apex import catalyst_paper
    assert h.success_criteria["policy"]["holding_sessions"] == catalyst_paper.CatalystPolicy().holding_sessions


def test_runner_is_not_reachable_from_the_scheduler() -> None:
    scheduler = (REPO / "scripts" / "run_scheduler.py").read_text(encoding="utf-8")
    assert "run_paper_catalyst" not in scheduler
    assert "catalyst_paper" not in scheduler


def test_runner_submits_only_through_the_execution_engine() -> None:
    source = (REPO / "scripts" / "run_paper_catalyst.py").read_text(encoding="utf-8")
    assert "executor.submit(outcome, intent, broker.send)" in source
    # No direct sends: every broker.send reference is the one handed to the engine.
    assert source.count("broker.send") == 1
    assert "ExecutionMode.PAPER if args.execute else ExecutionMode.SHADOW" in source
