"""Pydantic request/response contracts."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, float]
    chronological_age: float | None = Field(default=None, ge=18, le=100)
    locale: Literal["zh", "en"] = "zh"

    @field_validator("chronological_age")
    @classmethod
    def _finite_age(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("chronological_age must be finite")
        return value


class FeatureMeta(BaseModel):
    key: str
    label_zh: str
    label_en: str
    unit: str
    group: str
    group_label_zh: str
    group_label_en: str
    hard_min: float
    hard_max: float
    allow_zero: bool
    step: float
    train_min: float
    train_max: float
    p01: float
    p05: float
    median: float
    p95: float
    p99: float
    unit_note_zh: str
    unit_note_en: str


class ModelInfo(BaseModel):
    version: str
    target: str
    trained_at: str | None = None
    n_samples: int | None = None


class MetaResponse(BaseModel):
    model: ModelInfo
    features: list[FeatureMeta]
    groups: dict[str, dict[str, str]]
    metrics: dict[str, Any]
    conformal: dict[str, Any]
    demo: dict[str, Any]
    age_range: dict[str, float | int | None]
    disclaimers: dict[str, str]
    intended_use: dict[str, str]
    limitations: dict[str, list[str]]


class Contribution(BaseModel):
    key: str
    label_zh: str
    label_en: str
    unit: str
    value: float
    shap: float
    direction: Literal["increase", "decrease", "neutral"]
    cohort_position: Literal["low", "typical", "high"]
    p05: float
    p95: float
    rank: int


class Prediction(BaseModel):
    age: float
    interval_80: list[float]
    interval_90: list[float]
    base_value: float
    extrapolation: bool
    training_age_range: list[float]


class Acceleration(BaseModel):
    chronological_age: float
    delta: float
    status: Literal["older", "younger", "consistent"]
    comparison_interval: Literal["80"]


class Quality(BaseModel):
    reliability: Literal["high", "medium", "low"]
    ood: bool
    ood_distance: float
    flags: list[dict[str, Any]]
    interval_width_80: float
    interval_width_90: float


class PredictResponse(BaseModel):
    model: ModelInfo
    prediction: Prediction
    acceleration: Acceleration | None = None
    contributions: list[Contribution]
    quality: Quality
    disclaimer: str
    locale: Literal["zh", "en"]


class ErrorResponse(BaseModel):
    error: dict[str, Any]
