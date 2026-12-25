"""Model registry.

Every trained model gets a permanent, versioned record: what it was trained on,
which features, which hyperparameters, which cross-validation scheme, and how it
scored on train, validation, frozen test and calibration.

Two rules make it useful rather than decorative.

**Artifacts are never overwritten.** A production model file that can be
replaced in place makes every past result unreproducible, and the replacement is
invisible in git because model files are not in git. Writing to an existing
artifact path raises.

**The feature schema is hashed.** A model silently fed different features than
it was trained on will still produce numbers, and those numbers will be
confident and wrong. The hash makes the mismatch loud at load time rather than
subtle in production.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from jarvis.core.clock import utc_now


class ModelStatus(StrEnum):
    TRAINED = "TRAINED"
    VALIDATED = "VALIDATED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    RETIRED = "RETIRED"


class RegistryError(RuntimeError):
    """A registry operation that would destroy reproducibility."""


def feature_schema_hash(features: list[str]) -> str:
    """Stable hash of the feature contract.

    Order-insensitive: a model does not care what order a dict was built in, but
    it very much cares whether `rsi_14` is present. Sorting means a reordering
    does not read as a schema change while an addition or removal does.
    """
    blob = json.dumps(sorted(features), separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


@dataclass
class ModelRecord:
    """One trained model, permanently."""

    model_id: str
    model_type: str
    version: str
    target: str
    features: list[str]
    hyperparameters: dict[str, Any] = field(default_factory=dict)

    training_start: dt.date | None = None
    training_end: dt.date | None = None
    cross_validation_method: str = ""

    train_metrics: dict[str, float] = field(default_factory=dict)
    validation_metrics: dict[str, float] = field(default_factory=dict)
    test_metrics: dict[str, float] = field(default_factory=dict)
    calibration_metrics: dict[str, float] = field(default_factory=dict)
    confidence_intervals: dict[str, list[float]] = field(default_factory=dict)

    artifact_path: str | None = None
    training_commit: str | None = None
    status: ModelStatus = ModelStatus.TRAINED
    notes: list[str] = field(default_factory=list)
    created_at: dt.datetime = field(default_factory=utc_now)

    @property
    def key(self) -> str:
        return f"{self.model_id}@{self.version}"

    @property
    def schema_hash(self) -> str:
        return feature_schema_hash(self.features)

    @property
    def is_usable_live(self) -> bool:
        """Only an approved model may produce a live signal."""
        return self.status is ModelStatus.APPROVED

    @property
    def is_calibrated(self) -> bool | None:
        """None when calibration was never assessed, which is not the same as
        failing it."""
        ece = self.calibration_metrics.get("expected_calibration_error")
        return None if ece is None else ece <= 0.05

    def validate_features(self, supplied: list[str]) -> None:
        """Refuse to score with a different feature set than was trained on."""
        if feature_schema_hash(supplied) != self.schema_hash:
            missing = sorted(set(self.features) - set(supplied))
            extra = sorted(set(supplied) - set(self.features))
            raise RegistryError(
                f"feature schema mismatch for {self.key}: "
                f"missing {missing or 'none'}, unexpected {extra or 'none'}. "
                "Scoring anyway would produce confident, wrong numbers."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_type": self.model_type,
            "version": self.version,
            "target": self.target,
            "features": self.features,
            "feature_schema_hash": self.schema_hash,
            "hyperparameters": self.hyperparameters,
            "training_start": str(self.training_start) if self.training_start else None,
            "training_end": str(self.training_end) if self.training_end else None,
            "cross_validation_method": self.cross_validation_method,
            "train_metrics": self.train_metrics,
            "validation_metrics": self.validation_metrics,
            "test_metrics": self.test_metrics,
            "calibration_metrics": self.calibration_metrics,
            "confidence_intervals": self.confidence_intervals,
            "artifact_path": self.artifact_path,
            "training_commit": self.training_commit,
            "status": str(self.status),
            "notes": self.notes,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelRecord:
        return cls(
            model_id=data["model_id"],
            model_type=data["model_type"],
            version=data["version"],
            target=data["target"],
            features=list(data.get("features", [])),
            hyperparameters=dict(data.get("hyperparameters", {})),
            training_start=(
                dt.date.fromisoformat(data["training_start"])
                if data.get("training_start")
                else None
            ),
            training_end=(
                dt.date.fromisoformat(data["training_end"])
                if data.get("training_end")
                else None
            ),
            cross_validation_method=data.get("cross_validation_method", ""),
            train_metrics=dict(data.get("train_metrics", {})),
            validation_metrics=dict(data.get("validation_metrics", {})),
            test_metrics=dict(data.get("test_metrics", {})),
            calibration_metrics=dict(data.get("calibration_metrics", {})),
            confidence_intervals=dict(data.get("confidence_intervals", {})),
            artifact_path=data.get("artifact_path"),
            training_commit=data.get("training_commit"),
            status=ModelStatus(data.get("status", "TRAINED")),
            notes=list(data.get("notes", [])),
            created_at=dt.datetime.fromisoformat(data["created_at"]),
        )

    def render(self) -> str:
        def metrics(label: str, values: dict[str, float]) -> str:
            if not values:
                return f"  {label:<12} (none)"
            body = "  ".join(f"{k}={v:.4f}" for k, v in sorted(values.items()))
            return f"  {label:<12} {body}"

        return "\n".join(
            [
                f"{self.key}  [{self.status}]  {self.model_type}",
                f"  target       {self.target}",
                f"  features     {len(self.features)} (schema {self.schema_hash})",
                f"  trained      {self.training_start} .. {self.training_end}",
                f"  cv           {self.cross_validation_method or 'not recorded'}",
                metrics("train", self.train_metrics),
                metrics("validation", self.validation_metrics),
                metrics("frozen test", self.test_metrics),
                metrics("calibration", self.calibration_metrics),
                f"  calibrated   {self.is_calibrated}",
                f"  commit       {self.training_commit or 'not recorded'}",
            ]
        )


class ModelRegistry:
    """Append-only registry of trained models."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "models.jsonl"
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir(parents=True, exist_ok=True)

    def artifact_path_for(self, record: ModelRecord) -> Path:
        return self.artifacts / f"{record.model_id}__{record.version}.pkl"

    def register(self, record: ModelRecord, *, allow_replace: bool = False) -> ModelRecord:
        """Record a model. Refuses to reuse an existing version.

        Version collisions are refused because the alternative is a model whose
        recorded metrics belong to a different set of weights, which makes every
        result traceable to it unreproducible.
        """
        if not allow_replace and self.get(record.model_id, record.version):
            raise RegistryError(
                f"{record.key} is already registered. Models are never "
                "overwritten; bump the version instead."
            )
        if record.artifact_path:
            path = Path(record.artifact_path)
            if path.exists() and not allow_replace:
                raise RegistryError(
                    f"artifact {path} already exists; refusing to overwrite a "
                    "model file, which would make past results unreproducible"
                )
        with self.index_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.to_dict()) + "\n")
        return record

    def all(self) -> list[ModelRecord]:
        if not self.index_path.exists():
            return []
        records: list[ModelRecord] = []
        for line in self.index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                records.append(ModelRecord.from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
        return records

    def get(self, model_id: str, version: str | None = None) -> ModelRecord | None:
        """Latest record for a model, or a specific version.

        Later entries supersede earlier ones with the same key, so a status
        change is recorded as a new line rather than by editing history.
        """
        matches = [
            r
            for r in self.all()
            if r.model_id == model_id and (version is None or r.version == version)
        ]
        return matches[-1] if matches else None

    def approved(self) -> list[ModelRecord]:
        latest: dict[str, ModelRecord] = {}
        for record in self.all():
            latest[record.key] = record
        return [r for r in latest.values() if r.is_usable_live]

    def approved_versions(self) -> set[str]:
        """Versions the assurance layer will accept on a live signal."""
        return {r.version for r in self.approved()}

    def set_status(
        self, model_id: str, version: str, status: ModelStatus, *, actor: str
    ) -> ModelRecord:
        """Change a model's status by appending, never by editing.

        Approval requires a human, mirroring strategy promotion. A model that
        could approve itself would route straight around the entire admission
        process.
        """
        record = self.get(model_id, version)
        if record is None:
            raise RegistryError(f"{model_id}@{version} is not registered")
        if status is ModelStatus.APPROVED and actor != "human":
            raise RegistryError(
                f"only a human operator may approve a model; actor={actor!r} "
                "refused"
            )
        updated = ModelRecord.from_dict({**record.to_dict(), "status": str(status)})
        updated.notes = [*record.notes, f"status -> {status} by {actor}"]
        with self.index_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(updated.to_dict()) + "\n")
        return updated

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        latest: dict[str, ModelRecord] = {}
        for record in self.all():
            latest[record.key] = record
        for record in latest.values():
            counts[str(record.status)] = counts.get(str(record.status), 0) + 1
        return counts
