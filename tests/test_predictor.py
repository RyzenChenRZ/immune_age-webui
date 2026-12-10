from __future__ import annotations

import pytest

from app import __version__
from app.core.errors import InputValidationError


def _pct_key(bundle) -> str:
    return next(key for key in bundle.feature_keys if bundle.feature_by_key[key]["unit"] == "%")


def _abs_key(bundle) -> str | None:
    return next(
        (key for key in bundle.feature_keys if bundle.feature_by_key[key]["unit"] != "%"),
        None,
    )


def test_demo_prediction(predictor, bundle, demo_features):
    result = predictor.predict(demo_features, chronological_age=50, locale="zh")
    expected = bundle.metadata["demo"]["prediction"]
    assert result["prediction"]["age"] == pytest.approx(expected, abs=0.05)
    lower, upper = result["prediction"]["interval_80"]
    assert lower < result["prediction"]["age"] < upper
    assert result["model"]["version"] == __version__
    assert len(result["contributions"]) == len(bundle.feature_keys)
    assert {item["key"] for item in result["contributions"]} == set(bundle.feature_keys)
    assert any(abs(item["shap"]) > 0.5 for item in result["contributions"])
    assert result["quality"]["reliability"] == "high"


def test_shapley_additivity(predictor, demo_features):
    result = predictor.predict(demo_features, locale="zh")
    base = result["prediction"]["base_value"]
    contributions = sum(item["shap"] for item in result["contributions"])
    assert base + contributions == pytest.approx(result["prediction"]["age"], abs=0.03)


def test_acceleration_statuses(predictor, demo_features):
    base = predictor.predict(demo_features, locale="en")
    lower, upper = base["prediction"]["interval_80"]

    consistent = predictor.predict(
        demo_features, chronological_age=(lower + upper) / 2, locale="en"
    )
    assert consistent["acceleration"]["status"] == "consistent"

    if upper + 1 <= 100:
        younger = predictor.predict(demo_features, chronological_age=upper + 1, locale="en")
        assert younger["acceleration"]["status"] == "younger"

    if lower - 1 >= 18:
        older = predictor.predict(demo_features, chronological_age=lower - 1, locale="en")
        assert older["acceleration"]["status"] == "older"


def test_ood_flags_and_reliability(predictor, bundle, demo_features):
    features = dict(demo_features)
    overrides = {}
    for key in bundle.feature_keys:
        spec = bundle.feature_by_key[key]
        value = min(float(spec["hard_max"]), float(spec["p99"]) + 1.0)
        if value > float(spec["p99"]):
            overrides[key] = value
        if len(overrides) == 4:
            break
    assert len(overrides) >= 3
    features.update(overrides)
    result = predictor.predict(features, locale="zh")
    codes = {flag["code"] for flag in result["quality"]["flags"]}
    assert "OUTSIDE_TYPICAL_RANGE" in codes
    assert result["quality"]["reliability"] == "low"


def test_missing_and_unknown_keys(predictor, bundle, demo_features):
    missing_key = bundle.feature_keys[0]
    with pytest.raises(InputValidationError) as missing:
        predictor.predict({k: v for k, v in demo_features.items() if k != missing_key})
    assert missing.value.issues[0].code == "MISSING_FEATURE"

    extra = {**demo_features, "not_a_feature": 1.0}
    with pytest.raises(InputValidationError) as unknown:
        predictor.predict(extra)
    assert any(issue.code == "UNKNOWN_FEATURE" for issue in unknown.value.issues)


def test_hard_bounds(predictor, bundle, demo_features):
    pct_key = _pct_key(bundle)
    with pytest.raises(InputValidationError):
        predictor.predict({**demo_features, pct_key: 101})
    with pytest.raises(InputValidationError):
        predictor.predict({**demo_features, pct_key: -1})
    abs_key = _abs_key(bundle)
    if abs_key is not None:
        with pytest.raises(InputValidationError):
            predictor.predict({**demo_features, abs_key: 0})
    with pytest.raises(InputValidationError):
        predictor.predict({**demo_features, pct_key: float("nan")})


def test_chronological_age_bounds(predictor, demo_features):
    with pytest.raises(InputValidationError):
        predictor.predict(demo_features, chronological_age=10)
    with pytest.raises(InputValidationError):
        predictor.predict(demo_features, chronological_age=120)
