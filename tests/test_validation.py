from __future__ import annotations

import pytest

from app.core.errors import InputValidationError
from app.core.validation import validate_chronological_age, validate_features


def _pct_key(bundle) -> str:
    return next(key for key in bundle.feature_keys if bundle.feature_by_key[key]["unit"] == "%")


def _abs_key(bundle) -> str | None:
    return next(
        (key for key in bundle.feature_keys if bundle.feature_by_key[key]["unit"] != "%"),
        None,
    )


def _outside_typical_value(bundle, key: str) -> float:
    spec = bundle.feature_by_key[key]
    hard_min, hard_max = float(spec["hard_min"]), float(spec["hard_max"])
    p01, p99 = float(spec["p01"]), float(spec["p99"])
    if p99 < hard_max:
        return min(hard_max, p99 + 1.0)
    if p01 > hard_min:
        return max(hard_min, p01 - 1.0)
    pytest.skip(f"{key} has no value outside the typical range inside hard bounds")


def test_dataframe_column_order(predictor, bundle, demo_features):
    frame, soft = validate_features(demo_features, bundle)
    assert list(frame.columns) == bundle.feature_keys
    assert soft == []
    first_key = bundle.feature_keys[0]
    assert frame.iloc[0][first_key] == demo_features[first_key]


def test_soft_range_flags(predictor, bundle, demo_features):
    key = _pct_key(bundle)
    value = _outside_typical_value(bundle, key)
    frame, soft = validate_features({**demo_features, key: value}, bundle)
    assert frame.iloc[0][key] == value
    assert any(issue.key == key for issue in soft)
    assert soft[0].code == "OUTSIDE_TYPICAL_RANGE"


def test_age_validation():
    assert validate_chronological_age(None) is None
    assert validate_chronological_age(50) == 50
    with pytest.raises(InputValidationError):
        validate_chronological_age(17)
    with pytest.raises(InputValidationError):
        validate_chronological_age(float("inf"))


def test_disallow_zero_returns_must_be_positive(bundle, demo_features):
    key = _abs_key(bundle)
    if key is None:
        pytest.skip("current panel has no absolute-count feature")
    with pytest.raises(InputValidationError) as exc:
        validate_features({**demo_features, key: 0}, bundle)
    assert exc.value.issues[0].code == "MUST_BE_POSITIVE"


def test_non_numeric_value(bundle, demo_features):
    key = bundle.feature_keys[0]
    with pytest.raises(InputValidationError) as exc:
        validate_features({**demo_features, key: "abc"}, bundle)
    assert exc.value.issues[0].code == "NOT_A_NUMBER"
