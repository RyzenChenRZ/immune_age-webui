"""Prediction, conformal intervals, OOD checks and exact Shapley explanations."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.core.artifacts import ArtifactBundle
from app.core.errors import FieldIssue
from app.core.validation import validate_chronological_age, validate_features


class Predictor:
    def __init__(self, bundle: ArtifactBundle):
        self.bundle = bundle
        self.age_min = float(bundle.metadata["training"]["age_min"])
        self.age_max = float(bundle.metadata["training"]["age_max"])
        self.q80 = float(bundle.conformal["q80"])
        self.q90 = float(bundle.conformal["q90"])

    @property
    def model_info(self) -> dict[str, Any]:
        training = self.bundle.metadata.get("training", {})
        return {
            "version": self.bundle.model_version,
            "target": self.bundle.metadata.get("target", "chronological_age"),
            "trained_at": self.bundle.metadata.get("created_at"),
            "n_samples": training.get("n_samples"),
        }

    def _ood(self, frame) -> tuple[float, bool]:
        z = self.bundle.scaler.transform(frame)
        diff = z - self.bundle.ood_center
        distance = float(np.asarray(diff @ self.bundle.ood_precision @ diff.T).ravel()[0])
        return distance, distance > self.bundle.ood_threshold

    def predict(
        self,
        features: dict[str, Any],
        chronological_age: float | None = None,
        locale: str = "zh",
    ) -> dict[str, Any]:
        frame, soft_issues = validate_features(features, self.bundle)
        chrono = validate_chronological_age(chronological_age)

        prediction = float(np.asarray(self.bundle.model.predict(frame)).ravel()[0])
        shapley = self.bundle.explainer.explain(frame)
        shap_values = shapley.values
        base_value = float(shapley.base_value)

        lower80 = prediction - self.q80
        upper80 = prediction + self.q80
        lower90 = prediction - self.q90
        upper90 = prediction + self.q90
        extrapolation = prediction < self.age_min or prediction > self.age_max

        contributions: list[dict[str, Any]] = []
        for index, key in enumerate(self.bundle.feature_keys):
            feature = self.bundle.feature_by_key[key]
            value = float(frame.iloc[0][key])
            p05 = float(feature["p05"])
            p95 = float(feature["p95"])
            shap_value = float(shap_values[index])
            contributions.append(
                {
                    "key": key,
                    "label_zh": feature["label_zh"],
                    "label_en": feature["label_en"],
                    "unit": feature["unit"],
                    "value": round(value, 3),
                    "shap": round(shap_value, 4),
                    "direction": (
                        "increase" if shap_value > 0 else "decrease" if shap_value < 0 else "neutral"
                    ),
                    "cohort_position": (
                        "low" if value < p05 else "high" if value > p95 else "typical"
                    ),
                    "p05": p05,
                    "p95": p95,
                }
            )
        contributions.sort(key=lambda item: abs(item["shap"]), reverse=True)
        for rank, item in enumerate(contributions, start=1):
            item["rank"] = rank

        flags: list[dict[str, str]] = [issue.as_dict() for issue in soft_issues]
        ood_distance, multivariate_ood = self._ood(frame)
        if multivariate_ood:
            flags.append(
                {
                    "key": "model",
                    "code": "MULTIVARIATE_OOD",
                    "message_zh": "该指标组合在训练数据中较少见，预测不确定性较高。",
                    "message_en": "This combination is uncommon in the training data; uncertainty is higher.",
                }
            )
        if extrapolation:
            flags.append(
                {
                    "key": "prediction",
                    "code": "EXTRAPOLATION",
                    "message_zh": (
                        f"预测值超出训练年龄范围（{self.age_min:g}–{self.age_max:g} 岁），属于外推。"
                    ),
                    "message_en": (
                        f"Prediction is outside the training age range ({self.age_min:g}–{self.age_max:g} years); extrapolation."
                    ),
                }
            )

        if multivariate_ood or extrapolation or len(soft_issues) >= 3:
            reliability = "low"
        elif soft_issues:
            reliability = "medium"
        else:
            reliability = "high"

        acceleration = None
        if chrono is not None:
            delta = prediction - chrono
            if chrono < lower80:
                status = "older"
            elif chrono > upper80:
                status = "younger"
            else:
                status = "consistent"
            acceleration = {
                "chronological_age": round(chrono, 2),
                "delta": round(delta, 2),
                "status": status,
                "comparison_interval": "80",
            }

        disclaimer = (
            self.bundle.metadata["disclaimer_en"]
            if locale == "en"
            else self.bundle.metadata["disclaimer_zh"]
        )
        return {
            "model": self.model_info,
            "prediction": {
                "age": round(prediction, 2),
                "interval_80": [round(lower80, 2), round(upper80, 2)],
                "interval_90": [round(lower90, 2), round(upper90, 2)],
                "base_value": round(base_value, 2),
                "extrapolation": extrapolation,
                "training_age_range": [self.age_min, self.age_max],
            },
            "acceleration": acceleration,
            "contributions": contributions,
            "quality": {
                "reliability": reliability,
                "ood": bool(multivariate_ood or soft_issues or extrapolation),
                "ood_distance": round(ood_distance, 3),
                "flags": flags,
                "interval_width_80": round(2 * self.q80, 2),
                "interval_width_90": round(2 * self.q90, 2),
            },
            "disclaimer": disclaimer,
            "locale": locale,
        }

    def issues_payload(self, issues: list[FieldIssue], locale: str = "zh") -> dict[str, Any]:
        return {
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "输入不合法" if locale == "zh" else "Invalid input",
                "fields": [issue.as_dict() for issue in issues],
            }
        }
