from __future__ import annotations

import pytest

from app.core.errors import InputValidationError


def test_demo_prediction(predictor, bundle, demo_features):
    result = predictor.predict(demo_features, chronological_age=50, locale="zh")
    expected = bundle.metadata["demo"]["prediction"]
    assert result["prediction"]["age"] == pytest.approx(expected, abs=0.05)
    lower, upper = result["prediction"]["interval_80"]
    assert lower < result["prediction"]["age"] < upper
    assert result["model"]["version"] == "2.1.0"
    assert len(result["contributions"]) == 10
    assert any(abs(item["shap"]) > 0.5 for item in result["contributions"])
    assert result["quality"]["reliability"] == "high"


def test_shapley_additivity(predictor, demo_features):
    result = predictor.predict(demo_features, locale="zh")
    base = result["prediction"]["base_value"]
    contributions = sum(item["shap"] for item in result["contributions"])
    assert base + contributions == pytest.approx(result["prediction"]["age"], abs=0.03)


def test_acceleration_statuses(predictor, demo_features):
    younger = predictor.predict(demo_features, chronological_age=65, locale="en")
    assert younger["acceleration"]["status"] == "younger"

    consistent = predictor.predict(demo_features, chronological_age=50, locale="en")
    assert consistent["acceleration"]["status"] == "consistent"

    older = predictor.predict(demo_features, chronological_age=35, locale="en")
    assert older["acceleration"]["status"] == "older"


def test_ood_flags_and_reliability(predictor, demo_features):
    features = dict(demo_features)
    features["cd8_t_cells_abs"] = 3000
    features["cd8_naive_pct"] = 80
    features["cd8_central_memory_pct"] = 40
    features["cd4_activated_effector_memory_pct"] = 10
    result = predictor.predict(features, locale="zh")
    codes = {flag["code"] for flag in result["quality"]["flags"]}
    assert "OUTSIDE_TYPICAL_RANGE" in codes
    assert result["quality"]["reliability"] == "low"


def test_missing_and_unknown_keys(predictor, demo_features):
    with pytest.raises(InputValidationError) as missing:
        predictor.predict({k: v for k, v in demo_features.items() if k != "cd8_naive_pct"})
    assert missing.value.issues[0].code == "MISSING_FEATURE"

    extra = {**demo_features, "not_a_feature": 1.0}
    with pytest.raises(InputValidationError) as unknown:
        predictor.predict(extra)
    assert any(issue.code == "UNKNOWN_FEATURE" for issue in unknown.value.issues)


def test_hard_bounds(predictor, demo_features):
    with pytest.raises(InputValidationError):
        predictor.predict({**demo_features, "cd8_naive_pct": 101})
    with pytest.raises(InputValidationError):
        predictor.predict({**demo_features, "cd8_naive_pct": -1})
    with pytest.raises(InputValidationError):
        predictor.predict({**demo_features, "cd8_t_cells_abs": 0})
    with pytest.raises(InputValidationError):
        predictor.predict({**demo_features, "cd8_naive_pct": float("nan")})


def test_chronological_age_bounds(predictor, demo_features):
    with pytest.raises(InputValidationError):
        predictor.predict(demo_features, chronological_age=10)
    with pytest.raises(InputValidationError):
        predictor.predict(demo_features, chronological_age=120)
