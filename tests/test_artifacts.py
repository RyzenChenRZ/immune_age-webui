from __future__ import annotations

import json
from pathlib import Path

from sklearn.gaussian_process import GaussianProcessRegressor

from app.core.artifacts import load_bundle, sha256_file


def test_artifacts_are_verified():
    bundle = load_bundle(Path("artifacts"))
    model_path = Path("artifacts/model.joblib")
    assert bundle.metadata["schema_version"] == 2
    assert bundle.metadata["artifact_sha256"] == sha256_file(model_path)
    assert bundle.feature_keys == list(bundle.model.feature_names_in_)
    assert len(bundle.features) == len(bundle.feature_keys)
    assert len(bundle.features) == bundle.metadata["training"]["n_features"]
    assert len(bundle.features) <= 14
    assert isinstance(bundle.estimator, GaussianProcessRegressor)


def test_scaler_is_not_identity():
    bundle = load_bundle(Path("artifacts"))
    scaler = bundle.scaler
    # Regression guard for the v1 bug: the scaler must actually scale raw lab values.
    assert abs(float(scaler.mean_[0])) > 1.0
    assert abs(float(scaler.scale_[0]) - 1.0) > 0.01


def test_explainer_is_available():
    bundle = load_bundle(Path("artifacts"))
    assert bundle.explainer is not None
    assert bundle.explainer.n_features == len(bundle.feature_keys)
    assert bundle.explainer.n_features == len(bundle.features)
    assert bundle.metadata["metrics"]["n_samples"] == 125
    assert bundle.metadata["training"]["age_min"] == 21
    assert bundle.metadata["training"]["age_max"] == 66


def test_feature_selection_audit_matches_artifacts():
    selected = json.loads(Path("artifacts/selected_features.json").read_text(encoding="utf-8"))
    bundle = load_bundle(Path("artifacts"))
    assert selected["selected_features"] == bundle.feature_keys
    assert selected["decision"] in {"retain_original_panel", "adopt_fully_nested_panel"}
