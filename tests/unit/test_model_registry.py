"""Model registry.

The registry exists to keep results reproducible, so the tests are about what it
refuses: overwriting an artifact, reusing a version, scoring with the wrong
features, and self-approval.
"""

from __future__ import annotations

import datetime as dt

import pytest

from jarvis.research.model_registry import (
    ModelRecord,
    ModelRegistry,
    ModelStatus,
    RegistryError,
    feature_schema_hash,
)


def record(**overrides) -> ModelRecord:
    kwargs = dict(
        model_id="momentum_rf",
        model_type="RandomForestClassifier",
        version="1.0.0",
        target="prob_positive_excess_20d",
        features=["ret_20d", "ret_60d", "vol_20d", "dollar_volume"],
        hyperparameters={"n_estimators": 300, "max_depth": 5},
        training_start=dt.date(2016, 1, 4),
        training_end=dt.date(2022, 12, 31),
        cross_validation_method="purged walk-forward, 20d embargo",
    )
    kwargs.update(overrides)
    return ModelRecord(**kwargs)


@pytest.fixture
def registry(tmp_path) -> ModelRegistry:
    return ModelRegistry(tmp_path / "models")


# -- feature schema ---------------------------------------------------------


def test_the_schema_hash_ignores_ordering() -> None:
    """A reordering is not a schema change; an addition is."""
    assert feature_schema_hash(["a", "b", "c"]) == feature_schema_hash(["c", "a", "b"])
    assert feature_schema_hash(["a", "b"]) != feature_schema_hash(["a", "b", "c"])


def test_scoring_with_the_wrong_features_is_refused() -> None:
    """A model fed different features produces confident, wrong numbers."""
    model = record()
    model.validate_features(list(reversed(model.features)))  # must not raise
    with pytest.raises(RegistryError, match="feature schema mismatch"):
        model.validate_features(["ret_20d", "ret_60d"])


def test_the_mismatch_message_names_what_changed() -> None:
    model = record()
    with pytest.raises(RegistryError) as exc:
        model.validate_features([*model.features, "surprise_feature"])
    assert "surprise_feature" in str(exc.value)


# -- registration -----------------------------------------------------------


def test_a_model_can_be_registered_and_retrieved(registry) -> None:
    registry.register(record())
    found = registry.get("momentum_rf")
    assert found is not None
    assert found.version == "1.0.0"


def test_reusing_a_version_is_refused(registry) -> None:
    """Two sets of weights under one version makes results unreproducible."""
    registry.register(record())
    with pytest.raises(RegistryError, match="already registered"):
        registry.register(record())


def test_overwriting_an_artifact_is_refused(registry, tmp_path) -> None:
    artifact = tmp_path / "model.pkl"
    artifact.write_bytes(b"existing weights")
    with pytest.raises(RegistryError, match="refusing to overwrite"):
        registry.register(record(artifact_path=str(artifact)))


def test_a_new_version_is_accepted(registry) -> None:
    registry.register(record())
    registry.register(record(version="1.1.0"))
    assert len(registry.all()) == 2
    assert registry.get("momentum_rf").version == "1.1.0"


def test_an_empty_registry_reads_as_empty(tmp_path) -> None:
    assert ModelRegistry(tmp_path / "fresh").all() == []


def test_a_corrupt_line_does_not_destroy_the_registry(registry) -> None:
    registry.register(record())
    with registry.index_path.open("a", encoding="utf-8") as handle:
        handle.write("{ not json\n")
    registry.register(record(version="2.0.0"))
    assert len(registry.all()) == 2


# -- status and approval ----------------------------------------------------


def test_a_new_model_is_not_usable_live(registry) -> None:
    registry.register(record())
    assert registry.get("momentum_rf").is_usable_live is False


def test_a_model_cannot_approve_itself(registry) -> None:
    """Self-approval would route around the entire admission process."""
    registry.register(record())
    with pytest.raises(RegistryError, match="only a human operator"):
        registry.set_status("momentum_rf", "1.0.0", ModelStatus.APPROVED, actor="system")


def test_a_human_may_approve(registry) -> None:
    registry.register(record())
    updated = registry.set_status(
        "momentum_rf", "1.0.0", ModelStatus.APPROVED, actor="human"
    )
    assert updated.is_usable_live
    assert registry.approved_versions() == {"1.0.0"}


def test_status_changes_append_rather_than_edit(registry) -> None:
    """History is preserved; the trail of why a model was retired survives."""
    registry.register(record())
    registry.set_status("momentum_rf", "1.0.0", ModelStatus.VALIDATED, actor="system")
    registry.set_status("momentum_rf", "1.0.0", ModelStatus.REJECTED, actor="system")
    assert len(registry.all()) == 3
    assert registry.get("momentum_rf").status is ModelStatus.REJECTED


def test_an_unregistered_model_cannot_be_promoted(registry) -> None:
    with pytest.raises(RegistryError, match="not registered"):
        registry.set_status("ghost", "1.0.0", ModelStatus.APPROVED, actor="human")


def test_approved_versions_feed_the_assurance_layer(registry) -> None:
    """The reviewer blocks a signal from an unapproved model version."""
    registry.register(record())
    registry.register(record(version="2.0.0"))
    registry.set_status("momentum_rf", "2.0.0", ModelStatus.APPROVED, actor="human")
    assert registry.approved_versions() == {"2.0.0"}


# -- calibration ------------------------------------------------------------


def test_uncalibrated_is_distinguished_from_unassessed(registry) -> None:
    """Never assessed and assessed-and-failed are different claims."""
    unassessed = record()
    assert unassessed.is_calibrated is None

    good = record(version="1.1.0", calibration_metrics={"expected_calibration_error": 0.02})
    assert good.is_calibrated is True

    bad = record(version="1.2.0", calibration_metrics={"expected_calibration_error": 0.20})
    assert bad.is_calibrated is False


# -- reporting --------------------------------------------------------------


def test_the_record_reports_its_provenance(registry) -> None:
    text = record(training_commit="abc1234").render()
    assert "purged walk-forward" in text
    assert "abc1234" in text
    assert "schema" in text


def test_summary_counts_the_latest_status_only(registry) -> None:
    registry.register(record())
    registry.register(record(version="2.0.0"))
    registry.set_status("momentum_rf", "1.0.0", ModelStatus.REJECTED, actor="system")
    summary = registry.summary()
    assert summary.get("REJECTED") == 1
    assert summary.get("TRAINED") == 1
