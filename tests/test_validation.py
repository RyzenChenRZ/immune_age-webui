from __future__ import annotations

import pytest

from app.core.errors import InputValidationError
from app.core.validation import validate_chronological_age, validate_features


def test_dataframe_column_order(predictor, bundle, demo_features):
    frame, soft = validate_features(demo_features, bundle)
    assert list(frame.columns) == bundle.feature_keys
    assert soft == []
    assert frame.iloc[0]["cd8_t_cells_abs"] == demo_features["cd8_t_cells_abs"]


def test_soft_range_flags(predictor, bundle, demo_features):
    frame, soft = validate_features({**demo_features, "cd8_naive_pct": 80}, bundle)
    assert frame.iloc[0]["cd8_naive_pct"] == 80
    assert any(issue.key == "cd8_naive_pct" for issue in soft)
    assert soft[0].code == "OUTSIDE_TYPICAL_RANGE"


def test_age_validation():
    assert validate_chronological_age(None) is None
    assert validate_chronological_age(50) == 50
    with pytest.raises(InputValidationError):
        validate_chronological_age(17)
    with pytest.raises(InputValidationError):
        validate_chronological_age(float("inf"))


def test_non_numeric_value(bundle, demo_features):
    with pytest.raises(InputValidationError) as exc:
        validate_features({**demo_features, "cd8_naive_pct": "abc"}, bundle)
    assert exc.value.issues[0].code == "NOT_A_NUMBER"
