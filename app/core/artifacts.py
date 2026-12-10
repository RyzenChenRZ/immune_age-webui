"""Load and validate the deployable model artifacts."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.core.errors import ArtifactError
from app.core.shapley import ExactShapleyExplainer

logger = logging.getLogger(__name__)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class ArtifactBundle:
    model_dir: Path
    metadata: dict[str, Any]
    metrics: dict[str, Any]
    conformal: dict[str, Any]
    model: Pipeline
    scaler: StandardScaler
    estimator: GaussianProcessRegressor
    explainer: ExactShapleyExplainer
    features: list[dict[str, Any]]
    feature_by_key: dict[str, dict[str, Any]]
    feature_keys: list[str]
    ood_center: np.ndarray
    ood_precision: np.ndarray
    ood_threshold: float
    model_sha256: str

    @property
    def model_version(self) -> str:
        return str(self.metadata.get("model_version", "unknown"))

    @property
    def groups(self) -> dict[str, dict[str, str]]:
        return self.metadata.get("groups", {})

    def grouped_features(self) -> list[dict[str, Any]]:
        """Return features grouped in the order declared by metadata."""
        result: list[dict[str, Any]] = []
        group_order = list(self.groups.keys())
        grouped: dict[str, list[dict[str, Any]]] = {key: [] for key in group_order}
        for key in self.feature_keys:
            feature = dict(self.feature_by_key[key])
            group = str(feature["group"])
            labels = self.groups.get(group, {})
            feature["group_label_zh"] = labels.get("label_zh", group)
            feature["group_label_en"] = labels.get("label_en", group)
            grouped.setdefault(group, []).append(feature)
        for group in group_order:
            if not grouped.get(group):
                continue
            result.append(
                {
                    "key": group,
                    "label_zh": self.groups[group]["label_zh"],
                    "label_en": self.groups[group]["label_en"],
                    "features": grouped[group],
                }
            )
        for group, items in grouped.items():
            if group in group_order or not items:
                continue
            labels = self.groups.get(group, {})
            result.append(
                {
                    "key": group,
                    "label_zh": labels.get("label_zh", group),
                    "label_en": labels.get("label_en", group),
                    "features": items,
                }
            )
        return result

    def public_meta(self) -> dict[str, Any]:
        features = []
        for feature in self.features:
            item = {
                "key": feature["key"],
                "label_zh": feature["label_zh"],
                "label_en": feature["label_en"],
                "unit": feature["unit"],
                "group": feature["group"],
                "group_label_zh": self.groups.get(feature["group"], {}).get(
                    "label_zh", feature["group"]
                ),
                "group_label_en": self.groups.get(feature["group"], {}).get(
                    "label_en", feature["group"]
                ),
                "hard_min": feature["hard_min"],
                "hard_max": feature["hard_max"],
                "allow_zero": feature["allow_zero"],
                "step": feature["step"],
                "train_min": feature["train_min"],
                "train_max": feature["train_max"],
                "p01": feature["p01"],
                "p05": feature["p05"],
                "median": feature["median"],
                "p95": feature["p95"],
                "p99": feature["p99"],
                "unit_note_zh": feature["unit_note_zh"],
                "unit_note_en": feature["unit_note_en"],
            }
            features.append(item)

        metrics = self.metrics
        public_metrics = {
            key: metrics.get(key)
            for key in (
                "cv",
                "n_samples",
                "n_oof",
                "mae",
                "mae_95ci",
                "rmse",
                "r2",
                "bias",
                "spearman",
                "baseline_mae",
                "global_importance",
                "explanation_base_value",
            )
        }
        conformal = {
            key: self.conformal.get(key)
            for key in (
                "q80",
                "q90",
                "coverage_80",
                "coverage_90",
                "mean_width_80",
                "mean_width_90",
                "nested_coverage_90",
                "nested_mean_width_90",
            )
        }
        training = self.metadata.get("training", {})
        return {
            "model": {
                "version": self.model_version,
                "target": self.metadata.get("target", "chronological_age"),
                "trained_at": self.metadata.get("created_at"),
                "n_samples": training.get("n_samples"),
            },
            "features": features,
            "groups": self.groups,
            "metrics": public_metrics,
            "conformal": conformal,
            "demo": self.metadata.get("demo", {}),
            "age_range": {
                "min": training.get("age_min"),
                "max": training.get("age_max"),
            },
            "disclaimers": {
                "zh": self.metadata.get("disclaimer_zh", ""),
                "en": self.metadata.get("disclaimer_en", ""),
            },
            "intended_use": {
                "zh": self.metadata.get("intended_use_zh", ""),
                "en": self.metadata.get("intended_use_en", ""),
            },
            "limitations": {
                "zh": self.metadata.get("limitations_zh", []),
                "en": self.metadata.get("limitations_en", []),
            },
        }

def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ArtifactError(f"Missing artifact: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactError(f"Invalid JSON in {path}: {exc}") from exc


def load_bundle(model_dir: Path | str = Path("artifacts")) -> ArtifactBundle:
    model_dir = Path(model_dir)
    metadata = _read_json(model_dir / "metadata.json")
    metrics = _read_json(model_dir / "metrics.json")
    conformal = _read_json(model_dir / "conformal.json")

    if metadata.get("schema_version") != 2:
        raise ArtifactError(
            f"Unsupported artifact schema: {metadata.get('schema_version')!r}"
        )

    expected_sklearn = str(metadata.get("sklearn_version", ""))
    actual_sklearn = sklearn.__version__
    if expected_sklearn and expected_sklearn != actual_sklearn:
        raise ArtifactError(
            "scikit-learn version mismatch: artifacts were trained with "
            f"{expected_sklearn}, runtime has {actual_sklearn}. Reinstall the locked "
            "environment or retrain the model."
        )

    model_path = model_dir / "model.joblib"
    if not model_path.exists():
        raise ArtifactError(f"Missing artifact: {model_path}")
    actual_hash = sha256_file(model_path)
    expected_hash = str(metadata.get("artifact_sha256", ""))
    if expected_hash and actual_hash != expected_hash:
        raise ArtifactError(
            "Model file SHA256 does not match metadata. Refusing to load an "
            "unverified artifact."
        )

    model = joblib.load(model_path)
    if not isinstance(model, Pipeline):
        raise ArtifactError("model.joblib must contain a sklearn Pipeline")
    if "scaler" not in model.named_steps or "model" not in model.named_steps:
        raise ArtifactError("Pipeline must contain 'scaler' and 'model' steps")
    if not isinstance(model.named_steps["scaler"], StandardScaler):
        raise ArtifactError("Pipeline scaler step must be StandardScaler")
    if not isinstance(model.named_steps["model"], GaussianProcessRegressor):
        raise ArtifactError("Pipeline model step must be GaussianProcessRegressor")

    features = metadata.get("features", [])
    if not features:
        raise ArtifactError("Metadata contains no features")
    feature_keys = [str(feature["key"]) for feature in features]
    model_keys = [str(key) for key in getattr(model, "feature_names_in_", [])]
    if model_keys != feature_keys:
        raise ArtifactError(
            "Feature order mismatch between model and metadata: "
            f"model={model_keys}, metadata={feature_keys}"
        )

    by_key = {str(feature["key"]): feature for feature in features}
    if len(by_key) != len(feature_keys):
        raise ArtifactError("Duplicate feature keys in metadata")

    try:
        background = np.asarray(metadata["shapley_background"], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ArtifactError(f"Invalid Shapley background: {exc}") from exc
    if background.shape != (len(feature_keys),):
        raise ArtifactError("Shapley background shape does not match features")
    explainer = ExactShapleyExplainer(model, background, feature_keys)

    ood = metadata.get("ood", {})
    try:
        center = np.asarray(ood["center"], dtype=float)
        precision = np.asarray(ood["precision"], dtype=float)
        threshold = float(ood["threshold_p99"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ArtifactError(f"Invalid OOD metadata: {exc}") from exc
    if center.shape != (len(feature_keys),) or precision.shape != (
        len(feature_keys),
        len(feature_keys),
    ):
        raise ArtifactError("OOD metadata has an unexpected shape")

    logger.info(
        "Loaded model version=%s sklearn=%s features=%d sha256=%s",
        metadata.get("model_version"),
        actual_sklearn,
        len(feature_keys),
        actual_hash[:12],
    )
    return ArtifactBundle(
        model_dir=model_dir,
        metadata=metadata,
        metrics=metrics,
        conformal=conformal,
        model=model,
        scaler=model.named_steps["scaler"],
        estimator=model.named_steps["model"],
        explainer=explainer,
        features=features,
        feature_by_key=by_key,
        feature_keys=feature_keys,
        ood_center=center,
        ood_precision=precision,
        ood_threshold=threshold,
        model_sha256=actual_hash,
    )
