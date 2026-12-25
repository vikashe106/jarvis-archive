"""The pre-registration and search-cost registry.

Almost every test here is about a refusal. A registry that accepts everything is
a log, and a log does not stop you fooling yourself. The three that matter most:
a hypothesis cannot be registered without a prediction, the same experiment
cannot be run twice, and a result cannot be overwritten once recorded.
"""

from __future__ import annotations

import pytest

from jarvis.research.hypothesis_registry import (
    Hypothesis,
    HypothesisRegistry,
    HypothesisStatus,
    RegistryError,
)


def hypothesis(**overrides) -> Hypothesis:
    kwargs = {
        "statement": "Momentum predicts one-month excess return.",
        "prediction": "Top-decile momentum beats SPY by >0.3%/month net of costs.",
        "feature_family": "price_momentum",
        "universe": "us_liquid_1500",
        "horizon": "21d",
        "success_criteria": {"min_net_excess_pct": 0.3, "max_p_value": 0.01},
    }
    kwargs.update(overrides)
    return Hypothesis(**kwargs)


@pytest.fixture
def registry(tmp_path) -> HypothesisRegistry:
    return HypothesisRegistry(tmp_path / "hypotheses.jsonl")


# -- pre-registration --------------------------------------------------------


def test_a_hypothesis_requires_a_prediction() -> None:
    """Without one, any outcome can be read as a success afterwards."""
    with pytest.raises(RegistryError, match="prediction"):
        hypothesis(prediction="   ")


def test_a_hypothesis_requires_a_statement() -> None:
    with pytest.raises(RegistryError, match="statement"):
        hypothesis(statement="")


def test_registering_assigns_a_stable_id(registry) -> None:
    first = registry.register(hypothesis())
    assert first.hypothesis_id.startswith("H-")
    assert registry.get(first.hypothesis_id) is not None


def test_a_registered_hypothesis_starts_untested(registry) -> None:
    registered = registry.register(hypothesis())
    assert registered.status is HypothesisStatus.PRE_REGISTERED
    assert registry.trials() == 0


# -- duplicates --------------------------------------------------------------


def test_the_same_experiment_cannot_be_run_twice(registry) -> None:
    """Re-running a rejected idea until it passes is the oldest self-deception.

    It would also make the trial count -- and every corrected threshold built on
    it -- a lie.
    """
    registry.register(hypothesis())
    with pytest.raises(RegistryError, match="already tests this exact"):
        registry.register(hypothesis())


def test_rewording_is_not_a_new_experiment(registry) -> None:
    """The fingerprint covers what defines the test, not its prose."""
    registry.register(hypothesis())
    with pytest.raises(RegistryError, match="already tests"):
        registry.register(
            hypothesis(
                statement="Do winners keep winning?",
                prediction="Yes, by more than 0.3% a month after costs.",
            )
        )


def test_changing_the_horizon_is_a_new_experiment(registry) -> None:
    registry.register(hypothesis())
    assert registry.register(hypothesis(horizon="63d")) is not None


def test_changing_the_criteria_is_a_new_experiment(registry) -> None:
    """Different thresholds are a different claim, and cost another trial."""
    registry.register(hypothesis())
    assert registry.register(
        hypothesis(success_criteria={"min_net_excess_pct": 0.6})
    ) is not None


def test_the_refusal_names_the_prior_result(registry) -> None:
    registered = registry.register(hypothesis())
    registry.record_result(
        registered.hypothesis_id,
        HypothesisStatus.TESTED_REJECTED,
        {"net_excess_pct": -0.1},
        "no edge",
    )
    with pytest.raises(RegistryError, match="TESTED_REJECTED"):
        registry.register(hypothesis())


# -- results are final -------------------------------------------------------


def test_a_result_cannot_be_overwritten(registry) -> None:
    """Otherwise a rejection quietly becomes a success on the second try."""
    registered = registry.register(hypothesis())
    registry.record_result(
        registered.hypothesis_id,
        HypothesisStatus.TESTED_REJECTED,
        {"p_value": 0.4},
        "rejected",
    )
    with pytest.raises(RegistryError, match="already has a result"):
        registry.record_result(
            registered.hypothesis_id,
            HypothesisStatus.TESTED_SUPPORTED,
            {"p_value": 0.01},
            "actually it worked",
        )


def test_recording_against_an_unregistered_id_is_refused(registry) -> None:
    """A result with no pre-registration is a result with no criteria."""
    with pytest.raises(RegistryError, match="never registered"):
        registry.record_result(
            "H-ghost", HypothesisStatus.TESTED_REJECTED, {}, "nope"
        )


def test_history_is_preserved_not_edited(registry) -> None:
    registered = registry.register(hypothesis())
    registry.record_result(
        registered.hypothesis_id,
        HypothesisStatus.TESTED_REJECTED,
        {"p": 0.4},
        "rejected",
    )
    lines = registry.path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2  # the registration and the result, both kept
    assert len(registry.all()) == 1  # but only the latest is current


# -- the cost of searching ---------------------------------------------------


def test_the_bar_rises_with_the_number_of_trials(registry) -> None:
    """The core idea. A search that costs nothing finds nothing real."""
    early = registry.required_evidence()
    for i in range(20):
        registered = registry.register(hypothesis(horizon=f"{i + 2}d"))
        registry.record_result(
            registered.hypothesis_id,
            HypothesisStatus.TESTED_REJECTED,
            {},
            "rejected",
        )
    late = registry.required_evidence()

    assert late.trials > early.trials
    assert late.bonferroni_alpha < early.bonferroni_alpha
    assert late.required_deflated_sharpe > early.required_deflated_sharpe


def test_twenty_trials_makes_a_nominal_five_percent_meaningless(registry) -> None:
    for i in range(20):
        registered = registry.register(hypothesis(horizon=f"{i + 2}d"))
        registry.record_result(
            registered.hypothesis_id, HypothesisStatus.TESTED_REJECTED, {}, "no"
        )
    bar = registry.required_evidence(nominal_alpha=0.05)
    assert bar.bonferroni_alpha < 0.005
    assert "no longer evidence" in bar.note


def test_a_large_search_demands_fresh_data(registry) -> None:
    """Past a point, a corrected p-value is not enough on its own."""
    bar = registry.required_evidence(extra_trials=40)
    assert "out-of-sample confirmation" in bar.note


def test_untested_registrations_do_not_inflate_the_count(registry) -> None:
    """Registering an idea and not running it is not a trial."""
    registry.register(hypothesis())
    registry.register(hypothesis(horizon="63d"))
    assert registry.trials() == 0


def test_the_deflated_sharpe_floor_stays_below_one(registry) -> None:
    """An unreachable bar is the same as refusing everything."""
    assert registry.required_evidence(extra_trials=10_000).required_deflated_sharpe < 1.0


# -- accumulated knowledge ---------------------------------------------------


def test_rejections_accumulate_as_constraints(registry) -> None:
    """The part that makes the loop smarter rather than merely longer."""
    registered = registry.register(hypothesis())
    registry.record_result(
        registered.hypothesis_id,
        HypothesisStatus.TESTED_REJECTED,
        {"net_excess_pct": -0.2},
        "rejected",
        rules_out=["equal-weight long-only cannot beat a cap-weighted index"],
    )
    assert registry.constraints() == [
        "equal-weight long-only cannot beat a cap-weighted index"
    ]


def test_constraints_are_deduplicated(registry) -> None:
    for i, _ in enumerate(range(2)):
        registered = registry.register(hypothesis(horizon=f"{i + 2}d"))
        registry.record_result(
            registered.hypothesis_id,
            HypothesisStatus.TESTED_REJECTED,
            {},
            "rejected",
            rules_out=["the universe loses to SPY"],
        )
    assert registry.constraints() == ["the universe loses to SPY"]


def test_only_rejections_produce_constraints(registry) -> None:
    """A supported hypothesis rules nothing out."""
    registered = registry.register(hypothesis())
    registry.record_result(
        registered.hypothesis_id,
        HypothesisStatus.TESTED_SUPPORTED,
        {},
        "worked",
        rules_out=["should not appear"],
    )
    assert registry.constraints() == []


def test_tried_families_prevents_a_repeat(registry) -> None:
    registered = registry.register(hypothesis())
    registry.record_result(
        registered.hypothesis_id, HypothesisStatus.TESTED_REJECTED, {}, "no"
    )
    assert registry.tried_families() == {"price_momentum": "TESTED_REJECTED"}


# -- robustness --------------------------------------------------------------


def test_a_corrupt_line_does_not_destroy_the_registry(registry) -> None:
    registry.register(hypothesis())
    with registry.path.open("a", encoding="utf-8") as handle:
        handle.write("{ not json\n")
    registry.register(hypothesis(horizon="63d"))
    assert len(registry.all()) == 2


def test_an_empty_registry_reads_as_empty(tmp_path) -> None:
    empty = HypothesisRegistry(tmp_path / "none.jsonl")
    assert empty.all() == []
    assert empty.trials() == 0
    assert empty.constraints() == []


def test_the_report_renders(registry) -> None:
    registered = registry.register(hypothesis())
    registry.record_result(
        registered.hypothesis_id,
        HypothesisStatus.TESTED_REJECTED,
        {},
        "rejected",
        rules_out=["something"],
    )
    text = registry.render()
    assert "EVIDENCE REQUIRED" in text
    assert "price_momentum" in text
    assert "something" in text
