"""Metadata-driven input validation."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from app.core.artifacts import ArtifactBundle
from app.core.errors import FieldIssue, InputValidationError


def _issue(key: str, code: str, zh: str, en: str) -> FieldIssue:
    return FieldIssue(key=key, code=code, message_zh=zh, message_en=en)


def validate_features(
    features: dict[str, Any], bundle: ArtifactBundle
) -> tuple[pd.DataFrame, list[FieldIssue]]:
    """Validate hard bounds and return a correctly ordered DataFrame plus soft flags.

    Hard errors are raised as :class:`InputValidationError`; values outside the
    training p1-p99 range are returned as flags so the prediction can still run.
    """
    expected = set(bundle.feature_keys)
    provided = set(features)
    hard: list[FieldIssue] = []

    for key in sorted(expected - provided):
        hard.append(
            _issue(key, "MISSING_FEATURE", "缺少必填指标。", "Required value is missing.")
        )
    for key in sorted(provided - expected):
        hard.append(_issue(key, "UNKNOWN_FEATURE", "未知指标。", "Unknown feature."))

    values: dict[str, float] = {}
    for key in bundle.feature_keys:
        if key not in features:
            continue
        feature = bundle.feature_by_key[key]
        raw = features[key]
        try:
            value = float(raw)
        except (TypeError, ValueError):
            hard.append(
                _issue(key, "NOT_A_NUMBER", "请输入有效数字。", "Enter a valid number.")
            )
            continue
        if not math.isfinite(value):
            hard.append(
                _issue(key, "NOT_FINITE", "数值必须是有限值。", "Value must be finite.")
            )
            continue
        hard_min = float(feature["hard_min"])
        hard_max = float(feature["hard_max"])
        if value == 0 and not bool(feature.get("allow_zero", True)):
            hard.append(
                _issue(key, "MUST_BE_POSITIVE", "必须大于 0。", "Must be greater than 0.")
            )
            continue
        if value < hard_min or value > hard_max:
            hard.append(
                _issue(
                    key,
                    "OUT_OF_HARD_RANGE",
                    f"应在 {hard_min:g}–{hard_max:g} 之间。",
                    f"Must be between {hard_min:g} and {hard_max:g}.",
                )
            )
            continue
        values[key] = value

    if hard:
        raise InputValidationError(hard)

    soft: list[FieldIssue] = []
    for key, value in values.items():
        feature = bundle.feature_by_key[key]
        p01 = float(feature["p01"])
        p99 = float(feature["p99"])
        if value < p01 or value > p99:
            soft.append(
                _issue(
                    key,
                    "OUTSIDE_TYPICAL_RANGE",
                    f"超出训练队列常见范围（p1–p99：{p01:g}–{p99:g}）。",
                    f"Outside the typical training range (p1–p99: {p01:g}–{p99:g}).",
                )
            )

    frame = pd.DataFrame([values], columns=bundle.feature_keys, dtype=float)
    return frame, soft


def validate_chronological_age(age: float | None) -> float | None:
    if age is None:
        return None
    try:
        value = float(age)
    except (TypeError, ValueError) as exc:
        raise InputValidationError(
            [
                _issue(
                    "chronological_age",
                    "NOT_A_NUMBER",
                    "请输入有效的实际年龄。",
                    "Enter a valid chronological age.",
                )
            ]
        ) from exc
    if not math.isfinite(value) or value < 18 or value > 100:
        raise InputValidationError(
            [
                _issue(
                    "chronological_age",
                    "OUT_OF_RANGE",
                    "实际年龄应在 18–100 岁之间。",
                    "Chronological age must be between 18 and 100.",
                )
            ]
        )
    return value
