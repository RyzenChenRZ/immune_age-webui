"""Train, evaluate, calibrate and export the immune-age model.

Run:
    uv run python -m training.select_features   # optional audit; writes selected_features.json
    uv run python -m training.train

The final model is a Gaussian-process regressor on a frozen panel selected only
by a separate nested-CV audit. Intervals are symmetric conformal intervals
calibrated on absolute cross-fitted residuals; local explanations are exact
Shapley values over all feature coalitions for panels of up to fourteen markers.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import pearsonr, spearmanr
from sklearn.base import clone
from sklearn.covariance import LedoitWolf
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.core.shapley import ExactShapleyExplainer
from training.calibration import conformal_quantile
from training.data import DEFAULT_DATA, audit_dataset, load_dataset, sha256_file
from training.features import (
    FEATURE_SPECS,
    GROUPS,
    PANEL_KEYS,
    RAW_TO_KEY,
    UNIT_BY_KEY,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_VERSION = "2.2.0"
RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 5
BOOTSTRAP_N = 2000


def make_model(n_features: int = len(PANEL_KEYS)) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                GaussianProcessRegressor(
                    kernel=ConstantKernel(10) * RBF(length_scale=1.0) + WhiteKernel(5),
                    normalize_y=True,
                    random_state=RANDOM_STATE,
                    n_restarts_optimizer=0,
                ),
            ),
        ]
    )


def selected_keys(artifacts_dir: Path) -> list[str]:
    path = artifacts_dir / "selected_features.json"
    if not path.exists():
        return list(PANEL_KEYS)
    payload = json.loads(path.read_text(encoding="utf-8"))
    keys = [str(key) for key in payload.get("selected_features", [])]
    if not keys:
        raise SystemExit("selected_features.json contains an empty panel")
    if len(keys) != len(set(keys)):
        raise SystemExit("selected_features.json contains duplicate features")
    unknown = [key for key in keys if key not in FEATURE_SPECS]
    if unknown:
        raise SystemExit(f"Unknown features in selected_features.json: {unknown}")
    if len(keys) > 14:
        raise SystemExit("At most 14 features are supported for exact Shapley")
    return keys


def evaluate_oof_details(
    X: pd.DataFrame, y: pd.Series, model: Pipeline
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y, dtype=float)).reset_index(drop=True)
    cv = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    y_true: list[float] = []
    y_pred: list[float] = []
    test_indices: list[int] = []
    per_fold: list[dict] = []
    for fold_index, (train_idx, test_idx) in enumerate(cv.split(X), 1):
        fitted = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
        actual = y.iloc[test_idx].astype(float).to_numpy()
        predicted = np.asarray(fitted.predict(X.iloc[test_idx])).ravel()
        y_true.extend(actual.tolist())
        y_pred.extend(predicted.tolist())
        test_indices.extend(np.asarray(test_idx, dtype=int).tolist())
        per_fold.append(
            {
                "fold": fold_index,
                "repeat": (fold_index - 1) // N_SPLITS + 1,
                "fold_in_repeat": (fold_index - 1) % N_SPLITS + 1,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "mae": round(float(mean_absolute_error(actual, predicted)), 3),
                "rmse": round(float(mean_squared_error(actual, predicted) ** 0.5), 3),
                "r2": round(float(r2_score(actual, predicted)), 3) if np.var(actual) > 0 else None,
                "bias": round(float(np.mean(predicted - actual)), 3),
                **(
                    {"fitted_kernel": str(fitted.named_steps["model"].kernel_)}
                    if isinstance(fitted, Pipeline)
                    and isinstance(fitted.named_steps.get("model"), GaussianProcessRegressor)
                    else {}
                ),
            }
        )
    return (
        np.asarray(y_true),
        np.asarray(y_pred),
        np.asarray(test_indices, dtype=int),
        per_fold,
    )


def evaluate_oof(
    X: pd.DataFrame, y: pd.Series, model: Pipeline
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_true, y_pred, test_indices, _ = evaluate_oof_details(X, y, model)
    return y_true, y_pred, test_indices


def _safe_round(value: float, digits: int = 3) -> float | None:
    number = float(value)
    return round(number, digits) if math.isfinite(number) else None


def _regression_metrics(actual: np.ndarray, predicted: np.ndarray, baseline: float | None = None) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    n = len(actual)
    if n == 0:
        return {}
    reference_mean = float(np.mean(actual)) if baseline is None else baseline
    pearson = pearsonr(actual, predicted).statistic if n > 1 and np.var(actual) > 0 and np.var(predicted) > 0 else float("nan")
    spearman = spearmanr(actual, predicted).statistic if n > 1 and np.var(actual) > 0 and np.var(predicted) > 0 else float("nan")
    r2 = r2_score(actual, predicted) if n > 1 and np.var(actual) > 0 else float("nan")
    return {
        "mae": _safe_round(mean_absolute_error(actual, predicted)),
        "rmse": _safe_round(mean_squared_error(actual, predicted) ** 0.5),
        "r2": _safe_round(r2),
        "bias": _safe_round(np.mean(predicted - actual)),
        "pearson": _safe_round(pearson),
        "spearman": _safe_round(spearman),
        "baseline_mae": _safe_round(mean_absolute_error(actual, np.full_like(actual, reference_mean))),
    }


def subject_aggregate(
    y_true: np.ndarray, y_pred: np.ndarray, test_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average repeated-CV predictions per subject; return actual, predicted, ids."""
    actual: list[float] = []
    predicted: list[float] = []
    ids: list[int] = []
    for subject in np.unique(test_indices):
        mask = test_indices == subject
        if not mask.any():
            continue
        actual.append(float(y_true[mask][0]))
        predicted.append(float(np.mean(y_pred[mask])))
        ids.append(int(subject))
    return np.asarray(actual), np.asarray(predicted), np.asarray(ids, dtype=int)


def subject_metrics(y_true: np.ndarray, y_pred: np.ndarray, test_indices: np.ndarray) -> dict:
    actual, predicted, _ = subject_aggregate(y_true, y_pred, test_indices)
    result = _regression_metrics(actual, predicted)
    return {
        f"subject_{key}": value for key, value in result.items()
    } | {"n_subjects": int(len(actual))}


def subgroup_metrics(
    df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, test_indices: np.ndarray
) -> dict:
    actual, predicted, ids = subject_aggregate(y_true, y_pred, test_indices)
    output: dict[str, list[dict]] = {"sex": [], "age_band": []}
    if "sex" in df:
        sex = df["sex"].astype(str).to_numpy()[ids]
        for level in sorted(set(sex)):
            mask = sex == level
            output["sex"].append(
                {"level": level, "n_subjects": int(mask.sum()), **_regression_metrics(actual[mask], predicted[mask])}
            )
    if "age" in df:
        ages = df["age"].to_numpy(dtype=float)[ids]
        bands = np.where(ages <= 30, "21-30", np.where(ages <= 45, "31-45", "46-66"))
        for level in ("21-30", "31-45", "46-66"):
            mask = bands == level
            if mask.any():
                output["age_band"].append(
                    {"level": level, "n_subjects": int(mask.sum()), **_regression_metrics(actual[mask], predicted[mask])}
                )
    return output


def evaluate_mean_baseline(X: pd.DataFrame, y: pd.Series) -> dict:
    """Fold-local mean baseline on the same repeated-CV splits; no test means."""
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y, dtype=float)).reset_index(drop=True)
    cv = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    actual_values: list[float] = []
    predicted_values: list[float] = []
    test_indices: list[int] = []
    for train_idx, test_idx in cv.split(X):
        actual_values.extend(y.iloc[test_idx].to_numpy(dtype=float).tolist())
        predicted_values.extend([float(y.iloc[train_idx].mean())] * len(test_idx))
        test_indices.extend(np.asarray(test_idx, dtype=int).tolist())
    actual = np.asarray(actual_values, dtype=float)
    predicted = np.asarray(predicted_values, dtype=float)
    ids = np.asarray(test_indices, dtype=int)
    return {**_regression_metrics(actual, predicted), **subject_metrics(actual, predicted, ids)}


def cluster_bootstrap_mae_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    test_indices: np.ndarray,
    *,
    n_boot: int = BOOTSTRAP_N,
    seed: int = RANDOM_STATE,
    alpha: float = 0.05,
) -> list[float]:
    """Subject-cluster bootstrap 95% CI for repeated-CV MAE."""
    clusters = np.unique(test_indices)
    if len(clusters) < 2:
        return [float("nan"), float("nan")]
    rows_by_cluster = {cluster: np.flatnonzero(test_indices == cluster) for cluster in clusters}
    rng = np.random.default_rng(seed)
    values = []
    n_clusters = len(clusters)
    for _ in range(n_boot):
        sampled = rng.choice(clusters, size=n_clusters, replace=True)
        rows = np.concatenate([rows_by_cluster[cluster] for cluster in sampled])
        values.append(mean_absolute_error(y_true[rows], y_pred[rows]))
    return [round(float(np.quantile(values, alpha / 2)), 3), round(float(np.quantile(values, 1 - alpha / 2)), 3)]


def subject_cluster_bootstrap_mae_ci(
    y_true: np.ndarray, y_pred: np.ndarray, test_indices: np.ndarray
) -> list[float]:
    actual, predicted, ids = subject_aggregate(y_true, y_pred, test_indices)
    rng = np.random.default_rng(RANDOM_STATE)
    values = []
    n = len(actual)
    for _ in range(BOOTSTRAP_N):
        idx = rng.integers(0, n, n)
        values.append(mean_absolute_error(actual[idx], predicted[idx]))
    return [round(float(np.quantile(values, 0.025)), 3), round(float(np.quantile(values, 0.975)), 3)]


def bootstrap_mae_ci(
    y_true: np.ndarray, y_pred: np.ndarray, test_indices: np.ndarray | None = None
) -> list[float]:
    if test_indices is None:
        test_indices = np.arange(len(y_true))
    return cluster_bootstrap_mae_ci(y_true, y_pred, test_indices)


def cluster_bootstrap_mean_ci(
    values: np.ndarray, test_indices: np.ndarray, *, n_boot: int = BOOTSTRAP_N, seed: int = RANDOM_STATE
) -> list[float] | list[None]:
    """Descriptive per-subject cluster bootstrap CI for a per-prediction mean."""
    values = np.asarray(values, dtype=float)
    test_indices = np.asarray(test_indices, dtype=int)
    clusters = np.unique(test_indices)
    if len(clusters) < 2 or values.size == 0:
        return [None, None]
    rows_by_cluster = {cluster: np.flatnonzero(test_indices == cluster) for cluster in clusters}
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        rows = np.concatenate([rows_by_cluster[cluster] for cluster in sampled])
        boot.append(float(np.mean(values[rows])))
    return [_safe_round(float(np.quantile(boot, 0.025))), _safe_round(float(np.quantile(boot, 0.975)))]


def nested_conformal_details(
    X: pd.DataFrame,
    y: pd.Series,
    model: Pipeline,
    *,
    coverage: float = 0.90,
    subgroup_frame: pd.DataFrame | None = None,
) -> dict:
    """Nested symmetric conformal evaluation; calibration uses outer-train only.

    Within each outer training fold, inner KFold out-of-fold *absolute*
    residuals are converted with the finite-sample conformal quantile.  The
    outer test is evaluated only after q has been fixed.  This is a
    repeated-CV internal diagnostic, not an independent external guarantee.
    Repeated-CV dependence and exchangeability limitations are reported rather
    than converted into a distribution-free claim.
    """
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y, dtype=float)).reset_index(drop=True)
    outer = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    covered: list[bool] = []
    widths: list[float] = []
    margins: list[float] = []
    predictions: list[float] = []
    actual_values: list[float] = []
    test_indices_out: list[int] = []
    per_fold: list[dict] = []

    for fold_index, (train_idx, test_idx) in enumerate(outer.split(X), 1):
        X_train = X.iloc[train_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        X_test = X.iloc[test_idx].reset_index(drop=True)
        inner = KFold(n_splits=5, shuffle=True, random_state=0)
        inner_oof = np.zeros(len(train_idx), dtype=float)
        for inner_train, inner_test in inner.split(X_train):
            fitted_inner = clone(model).fit(X_train.iloc[inner_train], y_train.iloc[inner_train])
            inner_oof[inner_test] = np.asarray(fitted_inner.predict(X_train.iloc[inner_test])).ravel()

        residual = np.abs(y_train.to_numpy() - inner_oof)
        q = conformal_quantile(residual, coverage)

        fitted = clone(model).fit(X_train, y_train)
        pred = np.asarray(fitted.predict(X_test)).ravel()
        observed = y.iloc[test_idx].to_numpy(dtype=float)
        error = np.abs(observed - pred)
        is_covered = error <= q
        covered.extend(is_covered.tolist())
        widths.extend([2.0 * q] * len(test_idx))
        margins.extend([q] * len(test_idx))
        predictions.extend(pred.tolist())
        actual_values.extend(observed.tolist())
        test_indices_out.extend(np.asarray(test_idx, dtype=int).tolist())
        per_fold.append(
            {
                "fold": fold_index,
                "repeat": (fold_index - 1) // N_SPLITS + 1,
                "fold_in_repeat": (fold_index - 1) % N_SPLITS + 1,
                "n_calibration": len(residual),
                "q": round(q, 3),
                "width": round(2.0 * q, 3),
                "coverage": round(float(np.mean(is_covered)), 3),
                "mean_absolute_error": round(float(np.mean(error)), 3),
            }
        )

    ids = np.asarray(test_indices_out, dtype=int)
    covered_array = np.asarray(covered, dtype=bool)
    widths_array = np.asarray(widths, dtype=float)

    def conformal_subgroups(kind: str) -> list[dict]:
        if subgroup_frame is None:
            return []
        if kind == "sex":
            levels = subgroup_frame["sex"].astype(str).to_numpy()[ids]
            level_names = sorted(set(levels))
        else:
            ages = subgroup_frame["age"].to_numpy(dtype=float)[ids]
            levels = np.where(ages <= 30, "21-30", np.where(ages <= 45, "31-45", "46-66"))
            level_names = ["21-30", "31-45", "46-66"]
        rows = []
        for level in level_names:
            mask = levels == level
            if not mask.any():
                continue
            rows.append(
                {
                    "level": level,
                    "n_test_predictions": int(mask.sum()),
                    "coverage": round(float(covered_array[mask].mean()), 3),
                    "mean_width": round(float(widths_array[mask].mean()), 3),
                }
            )
        return rows

    return {
        "nested_coverage": round(float(np.mean(covered_array)), 3),
        "nested_mean_width": round(float(np.mean(widths_array)), 3),
        "nested_n": int(len(covered_array)),
        "nested_coverage_target": coverage,
        "nested_margin_mean": round(float(np.mean(margins)), 3),
        "nested_coverage_ci": cluster_bootstrap_mean_ci(covered_array.astype(float), ids),
        "nested_mean_width_ci": cluster_bootstrap_mean_ci(widths_array, ids),
        "nested_coverage_ci_note": (
            "descriptive per-subject cluster-bootstrap CI for repeated-CV coverage/width; "
            "not a distribution-free conformal CI or independent external guarantee"
        ),
        "per_fold": per_fold,
        "subgroup_conformal": {"sex": conformal_subgroups("sex"), "age_band": conformal_subgroups("age_band")},
    }


def nested_conformal_90(
    X: pd.DataFrame, y: pd.Series, model: Pipeline
) -> tuple[float, float, int]:
    """Backward-compatible summary wrapper for nested 90% conformal evaluation."""
    details = nested_conformal_details(X, y, model, coverage=0.90)
    return details["nested_coverage"], details["nested_mean_width"], details["nested_n"]


def build_feature_metadata(X: pd.DataFrame) -> list[dict]:
    features: list[dict] = []
    for key in X.columns:
        key = str(key)
        spec = dict(FEATURE_SPECS[key])
        series = X[key].astype(float)
        p1, p5, p50, p95, p99 = np.percentile(series, [1, 5, 50, 95, 99])
        features.append(
            {
                **spec,
                "in_model": True,
                "train_min": round(float(series.min()), 3),
                "train_max": round(float(series.max()), 3),
                "train_mean": round(float(series.mean()), 3),
                "train_sd": round(float(series.std(ddof=1)), 3),
                "p01": round(float(p1), 3),
                "p05": round(float(p5), 3),
                "median": round(float(p50), 3),
                "p95": round(float(p95), 3),
                "p99": round(float(p99), 3),
                "unit_note_zh": (
                    "绝对值，单位 cells/µL"
                    if key.endswith("_abs")
                    else "百分比；具体门控分母以实验室原始报告为准"
                ),
                "unit_note_en": (
                    "Absolute count in cells/µL"
                    if key.endswith("_abs")
                    else "Percentage; parent gate per the original lab report"
                ),
            }
        )
    return features


def build_ood(X: pd.DataFrame, pipeline: Pipeline) -> dict:
    scaler = pipeline.named_steps["scaler"]
    z = scaler.transform(X)
    lw = LedoitWolf().fit(z)
    distances = lw.mahalanobis(z)
    return {
        "method": "LedoitWolf Mahalanobis distance on standardized training values",
        "center": [round(float(v), 6) for v in lw.location_],
        "precision": [[round(float(v), 8) for v in row] for row in lw.precision_],
        "threshold_p99": round(float(np.quantile(distances, 0.99)), 6),
        "train_distance_median": round(float(np.median(distances)), 6),
        "train_distance_p99": round(float(np.quantile(distances, 0.99)), 6),
    }


def build_explanation(
    X: pd.DataFrame, pipeline: Pipeline
) -> tuple[ExactShapleyExplainer, list[dict], float, float]:
    keys = [str(key) for key in X.columns]
    background = X.median().to_numpy(dtype=float)
    explainer = ExactShapleyExplainer(pipeline, background, keys)
    values = explainer.explain_many(X)
    additivity_error = float(
        np.max(np.abs(values.sum(axis=1) + explainer.base_value - pipeline.predict(X)))
    )
    mean_abs = np.abs(values).mean(axis=0)
    panel_by_key = FEATURE_SPECS
    importance = []
    for i in np.argsort(-mean_abs):
        key = keys[int(i)]
        importance.append(
            {
                "key": key,
                "label_zh": panel_by_key[key]["label_zh"],
                "label_en": panel_by_key[key]["label_en"],
                "mean_abs_shap": round(float(mean_abs[int(i)]), 4),
            }
        )
    return explainer, importance, explainer.base_value, additivity_error


def build_demo(
    X: pd.DataFrame, pipeline: Pipeline, explainer: ExactShapleyExplainer
) -> dict:
    keys = [str(key) for key in X.columns]
    original_demo = {
        "cd8_t_cells_abs": 800.0,
        "cd8_naive_pct": 10.0,
        "cd8_central_memory_pct": 20.0,
        "cd4_activated_effector_memory_pct": 3.0,
        "cd8_cd122_pct": 0.1,
        "cx3cr1_cd27_pos_pct": 30.0,
        "cd4_cd278_pct": 10.0,
        "cd8_cxcr5_pct": 2.0,
        "classical_monocytes_pct": 5.0,
        "monocyte_like_myeloid_pct": 0.5,
    }
    if keys == list(PANEL_KEYS):
        demo_input = original_demo
    else:
        demo_input = {key: round(float(X[key].median()), 3) for key in keys}
        for i, key in enumerate(keys):
            quantile = 0.75 if i % 2 == 0 else 0.25
            demo_input[key] = round(float(X[key].quantile(quantile)), 3)
    demo_df = pd.DataFrame([demo_input], columns=keys)
    pred = float(np.asarray(pipeline.predict(demo_df)).ravel()[0])
    shapley = explainer.explain(demo_df)
    return {
        "input": demo_input,
        "prediction": round(pred, 3),
        "base_value": round(shapley.base_value, 3),
        "contributions": {
            key: round(float(shapley.values[i]), 4) for i, key in enumerate(keys)
        },
        "note": "Synthetic example profile; illustrative only, not a real patient.",
    }


def plot_figures(
    y_true: np.ndarray, y_pred: np.ndarray, importance: list[dict], out_dir: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 160, "font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.scatter(y_true, y_pred, s=14, alpha=0.55, color="#0f766e", edgecolors="none")
    lo, hi = float(min(y_true.min(), y_pred.min())), float(max(y_true.max(), y_pred.max()))
    ax.plot([lo, hi], [lo, hi], "--", color="#b91c1c", lw=1.2)
    ax.set_xlabel("Actual age (years)")
    ax.set_ylabel("Predicted age (years)")
    ax.set_title("Repeated CV: predicted vs actual")
    fig.tight_layout()
    fig.savefig(out_dir / "actual_vs_predicted.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    residual = y_true - y_pred
    ax.scatter(y_pred, residual, s=14, alpha=0.55, color="#4f46e5", edgecolors="none")
    ax.axhline(0, color="#b91c1c", ls="--", lw=1.2)
    ax.set_xlabel("Predicted age (years)")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title("Repeated CV residuals")
    fig.tight_layout()
    fig.savefig(out_dir / "residuals.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    top = importance[:10][::-1]
    labels = [item["label_en"] for item in top]
    values = [item["mean_abs_shap"] for item in top]
    ax.barh(labels, values, color="#0f766e")
    ax.set_xlabel("Mean |Shapley value| (years)")
    ax.set_title("Global feature importance")
    fig.tight_layout()
    fig.savefig(out_dir / "shap_importance.png", bbox_inches="tight")
    plt.close(fig)


def build_model_card(metadata: dict) -> str:
    m = metadata["metrics"]
    c = metadata["conformal"]
    feature_selection = metadata.get("feature_selection", {})
    fs = feature_selection
    nested = fs.get("fully_nested_scenarios", {})
    conditional = fs.get("conditional_original_GP", {})
    n_features = len(metadata["features"])
    n_subsets = 2**n_features
    rows = "\n".join(
        f"| {f['label_zh']} (`{f['key']}`) | {f['unit']} | "
        f"{f['p05']} / {f['median']} / {f['p95']} |"
        for f in metadata["features"]
    )

    scenario_lines = []
    original = conditional or {}
    original_mae = original.get("mae", m.get("mae"))
    original_r2 = original.get("r2", m.get("r2"))
    original_ci = original.get("subject_mae_95ci") or [None, None]
    scenario_lines.append(
        f"| `original_GP` conditional (prior panel) | {original.get('n_features', 'prior')} | {original_mae} | "
        f"{original_r2} | {original.get('subject_mae')} | {original_ci[0]}–{original_ci[1]} |"
    )
    for name, scenario in sorted(nested.items(), key=lambda item: float(item[1].get("mae") or float("inf"))):
        scenario_lines.append(
            f"| `{name}` fully nested | {scenario.get('n_features')} | {scenario.get('mae')} | "
            f"{scenario.get('r2')} | {scenario.get('subject_mae')} | "
            f"{(scenario.get('subject_mae_95ci') or [None, None])[0]}–{(scenario.get('subject_mae_95ci') or [None, None])[1]} |"
        )
    scenario_table = "\n".join(scenario_lines) or "未运行 nested feature selection。"

    adoption = fs.get("adoption") or {}
    adoption_estimate = adoption.get("nested_estimate_of_adopted_procedure") or {}
    adoption_line = (
        f"已采纳程序 `{adoption.get('procedure')}` 的全量重选 panel（k={adoption.get('n_features')}）；"
        f"该程序 nested 估计 MAE={adoption_estimate.get('mae')}，per-subject MAE={adoption_estimate.get('subject_mae')}；"
        "这是 Method B 研究性部署决定，不代表 prior 已被证明更差，也无外部验证。"
        if adoption
        else ""
    )

    procedure = fs.get("procedure_comparison") or {}
    procedure_lines = []
    if procedure.get("available"):
        for row in procedure.get("ranked_by_subject_mae", []):
            procedure_lines.append(
                f"| `{row['name']}` | {row['n_features']} | {row['mae']} | {row['r2']} | {row['subject_mae']} |"
            )
    procedure_table = "\n".join(procedure_lines) or "程序级比较不可用。"
    procedure_summary = (
        f"推荐程序 `{procedure.get('recommended_procedure')}`；"
        f"point-estimate leader `{procedure.get('point_estimate_leader')}`；"
        f"与 leader 不可区分：{procedure.get('not_distinguishable_from_leader') or 'none'}。"
        if procedure.get("available")
        else "程序级比较不可用。"
    )

    stability = (fs.get("stability") or {}).get("frequency") or {}
    stability_lines = []
    for key, freq in sorted(stability.items(), key=lambda item: -float(item[1] or 0))[:20]:
        stability_lines.append(f"| `{key}` | {freq} |")
    stability_table = "\n".join(stability_lines) or "未提供 full-data stability。"

    conformal_comparison = fs.get("conformal_comparison") or {}
    fully_nested_conformal = conformal_comparison.get("fully_nested_coverage_90")
    fully_nested_width = conformal_comparison.get("fully_nested_mean_width_90")
    conditional_conformal_coverage = conformal_comparison.get("conditional_nested_coverage_90", c["nested_coverage_90"])
    conditional_conformal_width = conformal_comparison.get("conditional_nested_mean_width_90", c["nested_mean_width_90"])

    subgroups = m.get("subgroup_diagnostics", {})
    subgroup_lines = []
    for group in ("sex", "age_band"):
        for row in subgroups.get(group, []):
            subgroup_lines.append(
                f"| {group} | {row['level']} | {row.get('n_subjects')} | {row.get('mae')} | {row.get('r2')} | {row.get('bias')} |"
            )
    subgroup_table = "\n".join(subgroup_lines) or "无 subgroup diagnostics。"

    return f"""# 免疫年龄模型卡（v{metadata['model_version']}）

> 生成时间：{metadata['created_at']}
> 仅供研究与健康评估，不构成诊断或治疗建议；不用于疾病诊断、治疗、保险、雇佣或其他个体决策。

## 1. 预期用途

用外周血实验室指标估计**实际年龄**，得到研究性“免疫年龄”；可选实龄输入仅计算 `immune_age_acceleration = prediction - chronological_age`，不进入模型。模型只支持在下方 **in-domain、指标单位/门控一致、年龄 21–66 岁健康成人研究人群** 的研究性估计；OOD/外推会降低可靠性但不能保证检测所有分布偏移。

**不用于**：疾病诊断、治疗决策、临床筛查、疾病严重度、预后、个体衰老干预效果、保险/雇佣决策。区间不是诊断或治疗建议。

## 2. 数据与候选

- 来源：单中心健康成人外周血淋巴细胞亚群与实验室指标；原始数据已去标识化。性别仅用于队列描述/亚组诊断，不进入模型；年龄是目标，不是输入。
- 样本量：{metadata['training']['n_samples']}；年龄 {metadata['training']['age_min']:g}–{metadata['training']['age_max']:g}；横断面；无独立外部验证。
- 候选：{len(RAW_TO_KEY)} 个实验室指标；最终输入：{n_features}；姓名、日期、序号、原始行序已移除；行打乱、研究编号重新分配；无删样、无插补、无 outlier removal。
- 完整 41 候选 schema、单位、门控、边界、标签、分组：`artifacts/feature_schema.json`、`docs/DATA_DICTIONARY.md`。
- 母门：百分比必须保持实验室原始分母（lymphocytes / CD4+ / CD8+ / monocyte-myeloid / CD14+ / CD45+ / leukocytes 等，以每项 `gating` 和原报告为准）；不要用不同 panel 百分比互相换算。
- 原始 Excel 与 `data/immune_age_deidentified.csv` 均不进入 Git/部署；仍有间接识别与重识别风险。

## 3. 特征选择：完整嵌套审计

### 3.1 协议

- **Scenario set**：`{(fs.get('protocol') or {}).get('scenario_set', 'full')}`；实际 scenario count={(fs.get('protocol') or {}).get('scenario_count', len(nested) + 1)}；`core` 不等于完整 `full` 22 scenario；不能把 reduced run 称为 maximal paper-level audit。
- 41 个预先指定候选；scaling、correlation pruning、Lasso/ElasticNet bootstrap stability selection、panel choice、model choice、kernel/hyperparameter tuning、calibration 全部在每个 outer-train 内；outer test 不用于调参。
- 外层：RepeatedKFold 5×5，seed={metadata['training']['random_state']}；625 个 repeated-OOF；625 predictions 不是 625 个独立受试者。per-subject 指标先对每人的重复预测取均值。
- 内层：KFold={((fs.get('protocol') or {}).get('inner_splits') or 5)}，仅在 outer-train；scoring=neg_mean_absolute_error；无 random-state searching；固定 seed；no test-set tuning。
- Lasso stability：bootstrap resampling；threshold={(fs.get('protocol') or {}).get('threshold', 0.70)}；ad hoc 规则 min={(fs.get('protocol') or {}).get('min_features', 5)} / max={(fs.get('protocol') or {}).get('max_features', 12)}；PFER 规则 target={(fs.get('protocol') or {}).get('pfer_target', 2.0)}、q_max=floor(sqrt(target·(2π−1)·p))；超过 q_max 时按确定性排序截断，并记录 Meinshausen–Bühlmann bound；k≤{(fs.get('protocol') or {}).get('hard_max_features', 14)}；correlation pruning |r|>{(fs.get('protocol') or {}).get('correlation_threshold', 0.85)}。
- Tie：frequency desc → canonical order → key；min fill；max truncate；canonical output order。完整 panel-size、tie、fold-local keys、selection frequency、bootstrap convergence 见 `artifacts/feature_selection.json`。
- 比较：`full` 含 original；all41（仅 point-prediction diagnostic，不能直接做 exact Shapley）；original/fully-nested Lasso + ElasticNet + correlation-pruned stability；GP isotropic/ARD/fixed/internal-tuned；Ridge；ElasticNet；SVR；GBR-Huber；RandomForest；ExtraTrees；fold-local mean baseline；`core` 只运行上述子集，以下表为准。
- Prior-comparison rule（本 release 未走这条）：MAE 改善 ≥0.5、R² 不下降、per-subject MAE 不变差、paired per-subject MAE-delta 95% CI、k≤14；否则保留 original；不能把 conditional score 当成 fully nested。
- 本 release 实际走 **Method B 程序级采纳**：按 per-subject MAE + parsimony 选择 fully nested procedure；不代表 prior 已被证明更差，也没有外部验证。
- 决策：**{fs.get('decision', 'unspecified')}**。{fs.get('reason', '')}
- 采纳记录：{adoption_line or '未采纳新程序；生产面板为 prior original。'}
- 条件估计 vs 完整嵌套：original_GP MAE={original_mae} / R²={original_r2}; see `docs/FEATURE_SELECTION.md`。
- **偏差说明**：original panel 是在同一队列上先前选出的，其 conditional 分数偏乐观；original vs nested 不能证明 original 更优。{fs.get('prior_panel_comparison_note', '')}

### 3.2b 程序级公平比较（fully nested procedures）

{procedure_summary}

| procedure | k | MAE | R² | per-subject MAE |
|---|---:|---:|---:|---:|
{procedure_table}

> 程序级比较仍是内部 repeated-CV，不是外部验证；推荐程序不等于已证明临床更优。

### 3.2 场景结果（越低 MAE 越好；CI 为 per-subject bootstrap）

| scenario | k | MAE | R² | per-subject MAE | per-subject MAE 95% CI |
|---|---:|---:|---:|---:|---:|
{scenario_table}

### 3.3 全部 41 候选 + full-data Lasso stability 前 20

full-data stability 只是报告；不能替代 fold-local 无泄漏估计；未列出 ≠ 无预测价值；被剪枝/未选 ≠ 因果无效。

| key | frequency |
|---|---:|
{stability_table}

### 3.4 亚组与误差

主场景 original_GP per-subject diagnostics；描述性，不据此调参；R² 在小分组/常数组会为空；不做未经校正的多重比较。

| group | level | n | MAE | R² | bias |
|---|---|---:|---:|---:|---:|
{subgroup_table}

### 3.5 负结果

- `all41`、GP_FIXED、GP_ARD、Ridge/ElasticNet/SVR/boosting/forests、alternative stability panels 未满足 adoption rule 时保留为负结果；不隐藏。
- 不报告只在某些 test fold 好看的结果；不事后改 seed、不删候选、不调 test；未取得外部验证时不声称 paper-level external validation。
- 已知 exploratory history：本队列已有探索性分析；不能回溯宣称 prospective pre-registration。

## 4. 模型

- 预处理：`StandardScaler`（每折只用 inner/outer training）；无 imputation；hard input validation；无 feature scaling leakage。
- 模型：`GaussianProcessRegressor`；isotropic RBF；`normalize_y=True`；alpha=1e-10；n_restarts_optimizer={metadata['model'].get('n_restarts_optimizer', 0)}。
- 初始 kernel：`{metadata['model'].get('kernel_initial', 'ConstantKernel(10) * RBF(1) + WhiteKernel(5)')}`。
- 每折/最终 hyperparameter tuning：GP kernel hyperparameters optimized per fitted training set by `fmin_l_bfgs_b`；无 test-fold optimization；n_restarts_optimizer=0；fixed random_state={metadata['training']['random_state']}。
- 最终全量训练 kernel：`{metadata['model'].get('kernel_fitted', metadata['model'].get('kernel', ''))}`。
- log_marginal_likelihood_value={metadata['model'].get('log_marginal_likelihood_value')}；sklearn={metadata['sklearn_version']}；numpy={metadata['numpy_version']}。
- OOD：LedoitWolf Mahalanobis on standardized selected features；threshold=p99 training；输入 p1/p99 soft flags + p01/p99 + OOD + extrapolation；OOD 不保证预测失败，也不等于疾病。

## 5. 性能

### 5.1 Conditional original/production panel（panel 已指定；model/calibration 仍 nested）

| 指标 | 值 |
|---|---:|
| MAE | {m['mae']}（subject-cluster bootstrap 95% CI {m['mae_95ci'][0]}–{m['mae_95ci'][1]}） |
| RMSE | {m['rmse']} |
| R² | {m['r2']} |
| Bias | {m['bias']} |
| Pearson / Spearman | {m['pearson']} / {m['spearman']} |
| fold-local mean baseline MAE | {m['baseline_mae']} |
| per-subject MAE | {m['subject_mae']}（95% CI {m['subject_mae_95ci'][0]}–{m['subject_mae_95ci'][1]}） |
| per-subject RMSE | {m['subject_rmse']} |
| per-subject R² | {m['subject_r2']} |
| per-subject bias | {m['subject_bias']} |
| per-subject baseline MAE | {m['subject_baseline_mae']} |
| repeated-OOF n | {m['n_oof']}; per-subject n={m['n_subjects']}; per-subject repeated count={m['n_oof_per_subject']} |
| per-fold diagnostics | 25 folds with MAE/RMSE/R²/bias + fitted kernel in `metrics.per_fold`; scenario-level folds in `docs/FEATURE_SELECTION.md` |

### 5.2 Conformal intervals

方法：`{c['method']}`；symmetric ±q；absolute residuals；finite-sample `k=ceil((n+1)*coverage)`, clamp n；n_calibration={c['n_calibration']}，但 `n_calibration_independent=false`。repeated-CV residuals 不独立；outer test 不参与本折 calibration；exchangeability 仍需独立 prospective/external 验证。

| coverage | apparent calibration | width apparent | nested honest | width nested |
|---|---:|---:|---:|---:|
| 80% | {c['coverage_80']} | {c['mean_width_80']} | — | — |
| 90% | {c['coverage_90']} | {c['mean_width_90']} | {c['nested_coverage_90']} conditional | {c['nested_mean_width_90']} conditional |
| 95% | {c['coverage_95']} | {c['mean_width_95']} | — | — |

- `coverage_*` = apparent on residuals used to choose q*；不是 independent test coverage。
- `nested_coverage_90` = inner calibration + outer test；original/production panel pre-chosen；not external。
- Fully nested panel + calibration + model conformal 90%: coverage={fully_nested_conformal}; width={fully_nested_width}.
- Conditional original conformal 90%: coverage={conditional_conformal_coverage}; width={conditional_conformal_width}.
- 90% margins production q90={c['q90']}；当前 synthetic/demo 不影响 calibration；用户输入不写日志。
- per-fold + sex/age-band aggregate conformal diagnostics in `artifacts/conformal.json`; no per-subject records or test-set tuning based on subgroups.

### 5.3 Explanation

- 精确 Shapley，枚举 **{n_subsets} = 2^{n_features}** 个 feature coalitions；无采样；baseline=training median；additivity `base + Σ contributions = prediction`；最大数值误差={m['explanation_additivity_max_error']}。
- Shapley 描述模型对参考背景的局部条件贡献，**不代表因果、生物机制或临床重要性**；相关特征贡献可分配依赖；OOD 下解释不保证稳定。
- Global importance=mean |Shapley| in years over in-domain training rows for the final full-data fit; no causal claim.
- k 上限 14；不用 all41 exact Shapley；不回退采样近似。

## 6. 输入面板

| 特征 | 单位 | 训练队列 p5 / 中位数 / p95 |
|---|---|---:|
{rows}

## 7. 隐私、安全与运维

- 应用不持久化用户输入，不记录表单值/预测结果到业务日志；日志仅方法/路径/状态/延迟/模型版本；浏览器仅保存主题/语言。
- 模型 SHA256 在启动时校验；artifact schema + feature order + sklearn version + finite/range validation；model file trusted generated；read-only deployment；non-root；Docker；CI。
- 主页仅 calculation；method/FAQ/limitations/model details 在 `/model-card`；API `/api/v1/meta`、`/api/v1/predict`、`/healthz`、`/readyz`。
- 输入必须完整且无 extra keys；hard bounds；percentage parent gates；cells/µL vs %；actual age 不进入模型；chronological age validation 18–100。
- 研究/健康评估；不替代医疗专业人员；急性病、异常检验、用药、治疗等问题请联系医疗机构；不提供急救建议。

## 8. 局限性

- 单中心、横断面、健康成人 n={metadata['training']['n_samples']}；无独立外部、无 prospective、无多中心、无纵向结局、无疾病人群验证。
- 年龄 {metadata['training']['age_min']:g}–{metadata['training']['age_max']:g}；范围外外推；uncommon/OOD combinations；lab batch/method differences；sex/age subgroup checks 描述性。
- 预测误差大；R² 不等于临床实用性；conformal coverage 依赖 exchangeability，不保证每个人/每个亚组/每个中心覆盖；marginal coverage 不保证 conditional/subgroup coverage。
- Feature selection/model choice/calibration 使用同一队列；nested CV 估计内部泛化，但不能替代独立 test + external validation；先前探索性分析不能回溯成预注册。
- 特征单位/门控必须与原始实验室报告一致；CD122 等低频 marker、相关 marker、OOD 会影响稳定性；不把 selection frequency 当因果证据。
- Shapley 不等于 causal attribution；OOD 检查不完整；synthetic demo 不是真实患者；不据此调整个体衰老或治疗。

## 9. 复现与版本

```bash
uv sync
uv run python -m training.select_features
uv run python -m training.train
uv run pytest
uv run ruff check .
uv run python scripts/smoke.py
# docker compose up -d --build
```

- `uv lock` / `uv.lock` authoritative；Python {metadata['python_version']}；scikit-learn {metadata['sklearn_version']}；model_version `{metadata['model_version']}`。
- data_sha256 `{metadata['training']['data_sha256'][:16]}…`；model_sha256 `{metadata.get('artifact_sha256', 'pending')[:16]}…`。
- created_at `{metadata['created_at']}`；protocol + per-fold + scenario + conformal + schema + data audit artifacts accompany this card。
"""


def build_data_dictionary(features: list[dict]) -> str:
    by_key = {f["key"]: f for f in features}
    lines = [
        "# 数据字典",
        "",
        "列名使用稳定 ASCII key；原始中文列名仅用于生成去标识化 CSV。",
        "",
        "| key | 中文名 | English | 单位 | 分组 | 门控 / gating | 硬边界 | 进入模型 | 训练 p5 / 中位数 / p95 |",
        "|---|---|---|---|---|---|---|---|---:|",
    ]
    for key in RAW_TO_KEY.values():
        feature = by_key.get(key)
        spec = FEATURE_SPECS[key]
        in_model = "是" if feature else "否"
        stats = f"{feature['p05']} / {feature['median']} / {feature['p95']}" if feature else "—"
        lines.append(
            f"| `{key}` | {spec['label_zh']} | {spec['label_en']} | "
            f"{spec.get('unit', UNIT_BY_KEY.get(key, '—'))} | {spec.get('group', '—')} | "
            f"{spec.get('gating', '见实验室原始报告')} | {spec.get('hard_min', 0)}–{spec.get('hard_max', '—')} | "
            f"{in_model} | {stats} |"
        )
    lines += [
        "",
        "> 百分比指标的母门（淋巴细胞 / CD4⁺ / CD8⁺ / 单核细胞 / 白细胞）需以实验室原始报告为准。",
        "> 去标识化只删除直接标识符，不改变检验数值。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    args = parser.parse_args()

    keys = selected_keys(args.artifacts)
    df, y, X_all = load_dataset(args.data)
    X = X_all[keys]
    model = make_model(len(keys))

    print(f"data: {args.data} rows={len(df)} candidates={X_all.shape[1]} selected={len(keys)}")
    print("running 5x5 repeated CV ...")
    y_true, y_pred, test_indices, per_fold = evaluate_oof_details(X, y, model)

    abs_resid = np.abs(y_true - y_pred)
    q80 = conformal_quantile(abs_resid, 0.80)
    q90 = conformal_quantile(abs_resid, 0.90)
    q95 = conformal_quantile(abs_resid, 0.95)

    pooled_metrics = _regression_metrics(y_true, y_pred)
    per_subject_metrics = subject_metrics(y_true, y_pred, test_indices)
    metrics = {
        "cv": f"RepeatedKFold({N_SPLITS}x{N_REPEATS}, seed={RANDOM_STATE})",
        "n_samples": int(len(df)),
        "n_oof": int(len(y_true)),
        "n_subjects": per_subject_metrics.pop("n_subjects"),
        "n_oof_per_subject": round(float(len(y_true) / len(df)), 3),
        **pooled_metrics,
        **per_subject_metrics,
        "mae_95ci": cluster_bootstrap_mae_ci(y_true, y_pred, test_indices),
        "subject_mae_95ci": subject_cluster_bootstrap_mae_ci(y_true, y_pred, test_indices),
        "per_fold": per_fold,
        "fold_mae_mean": round(float(np.mean([row["mae"] for row in per_fold])), 3),
        "fold_mae_sd": round(float(np.std([row["mae"] for row in per_fold], ddof=1)), 3),
        "fold_rmse_mean": round(float(np.mean([row["rmse"] for row in per_fold])), 3),
        "fold_rmse_sd": round(float(np.std([row["rmse"] for row in per_fold], ddof=1)), 3),
        "fold_r2_mean": _safe_round(float(np.nanmean([row["r2"] for row in per_fold if row["r2"] is not None]))),
        "fold_r2_sd": _safe_round(float(np.nanstd([row["r2"] for row in per_fold if row["r2"] is not None], ddof=1))),
        "subgroup_diagnostics": subgroup_metrics(df, y_true, y_pred, test_indices),
    }
    baseline_mean = evaluate_mean_baseline(X, y)
    metrics["baseline_mean"] = baseline_mean
    metrics["baseline_mae"] = baseline_mean["mae"]
    metrics["baseline_descriptive_evaluation_set_mean_mae"] = pooled_metrics["baseline_mae"]

    print("fitting final pipeline ...")
    final = model.fit(X, y)

    print("calibrating conformal intervals ...")
    nested_details = nested_conformal_details(X, y, model, coverage=0.90, subgroup_frame=df)
    nested_cov = nested_details["nested_coverage"]
    nested_width = nested_details["nested_mean_width"]
    nested_n = nested_details["nested_n"]
    conformal = {
        "method": (
            "symmetric split-style conformal margins; repeated-CV absolute-residual calibration; "
            "finite-sample conformal quantile; production calibration on all training data; "
            "no independent external coverage claim"
        ),
        "q80": round(q80, 3),
        "q90": round(q90, 3),
        "q95": round(q95, 3),
        "coverage_80": round(float(np.mean(abs_resid <= q80)), 3),
        "coverage_90": round(float(np.mean(abs_resid <= q90)), 3),
        "coverage_95": round(float(np.mean(abs_resid <= q95)), 3),
        "mean_width_80": round(2 * q80, 3),
        "mean_width_90": round(2 * q90, 3),
        "mean_width_95": round(2 * q95, 3),
        "apparent_calibration_coverage_80": round(float(np.mean(abs_resid <= q80)), 3),
        "apparent_calibration_coverage_90": round(float(np.mean(abs_resid <= q90)), 3),
        "apparent_calibration_coverage_95": round(float(np.mean(abs_resid <= q95)), 3),
        "coverage_basis": (
            "coverage_* are apparent on residuals used to choose q*; nested_* are honest inner-training + outer-test "
            "nested repeated-CV diagnostics; neither is independent external validation"
        ),
        "conformal_quantile_rule": "k=ceil((n+1)*coverage), clamped to n; absolute residuals; symmetric ±q",
        "n_calibration": int(len(abs_resid)),
        "n_calibration_independent": False,
        "repeated_cv_dependence": "multiple held-out predictions per subject; repeated-CV residuals are not independent",
        "exchangeability_required_for_distribution_free_coverage": True,
        "nested_coverage_90": nested_cov,
        "nested_mean_width_90": nested_width,
        "nested_n": nested_n,
        "nested_coverage_90_basis": nested_details["nested_coverage_ci_note"],
        "nested_coverage_90_ci": nested_details["nested_coverage_ci"],
        "nested_mean_width_90_ci": nested_details["nested_mean_width_ci"],
        "nested_per_fold": nested_details["per_fold"],
        "nested_subgroup_diagnostics": nested_details["subgroup_conformal"],
    }

    print("building OOD + exact Shapley ...")
    ood = build_ood(X, final)
    explainer, importance, base_value, additivity = build_explanation(X, final)
    demo = build_demo(X, final, explainer)

    features = build_feature_metadata(X)
    metrics["global_importance"] = importance
    metrics["explanation_additivity_max_error"] = round(float(additivity), 10)
    metrics["explanation_base_value"] = round(base_value, 3)

    feature_selection = None
    selection_path = args.artifacts / "feature_selection.json"
    if selection_path.exists():
        feature_selection = json.loads(selection_path.read_text(encoding="utf-8"))

    nested_metrics = (feature_selection or {}).get("nested_audit", {}).get("metrics", {})
    conditional_original = nested_metrics.get("original_GP", {})
    protocol = (feature_selection or {}).get("protocol", {})

    try:
        data_file = Path(args.data).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        data_file = Path(args.data).as_posix()

    metadata = {
        "schema_version": 2,
        "model_version": MODEL_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "target": "chronological_age",
        "training": {
            "n_samples": int(len(df)),
            "n_features": len(keys),
            "age_min": round(float(df["age"].min()), 3),
            "age_max": round(float(df["age"].max()), 3),
            "age_mean": round(float(df["age"].mean()), 3),
            "age_sd": round(float(df["age"].std(ddof=1)), 3),
            "sex_counts": {str(k): int(v) for k, v in df["sex"].value_counts().items()},
            "panel_version": f"paper-level-gp-{len(keys)}",
            "cv": metrics["cv"],
            "random_state": RANDOM_STATE,
            "data_file": data_file,
            "data_sha256": sha256_file(args.data),
            "excluded_identifiers": ["name", "date", "serial number", "original row order"],
        },
        "feature_selection": {
            "decision": feature_selection.get("decision") if feature_selection else None,
            "selected_features": keys,
            "audit_file": "feature_selection.json" if feature_selection else None,
            "n_candidates": len(RAW_TO_KEY),
            "protocol": protocol,
            "reason": feature_selection.get("reason") if feature_selection else None,
            "conditional_original_GP": {k: v for k, v in conditional_original.items() if k != "per_fold"},
            "fully_nested_scenarios": {
                name: {k: v for k, v in scenario.items() if k != "per_fold"}
                for name, scenario in nested_metrics.items()
                if name.startswith("nested_")
            },
            "conformal_comparison": (feature_selection or {}).get("conformal_comparison"),
            "stability": (feature_selection or {}).get("stability"),
            "negative_results": (feature_selection or {}).get("negative_results"),
            "procedure_comparison": (
                (feature_selection or {}).get("nested_audit", {}).get("procedure_comparison")
            ),
            "prior_panel_comparison_note": (
                (feature_selection or {}).get("nested_audit", {}).get("prior_panel_comparison_note")
            ),
            "adoption": (feature_selection or {}).get("adoption"),
        },
        "model": {
            "class": "sklearn.pipeline.Pipeline",
            "steps": ["StandardScaler", "GaussianProcessRegressor"],
            "kernel_initial": str(final.named_steps["model"].kernel),
            "kernel_fitted": str(final.named_steps["model"].kernel_),
            "kernel": str(final.named_steps["model"].kernel_),
            "log_marginal_likelihood_value": _safe_round(final.named_steps["model"].log_marginal_likelihood_value_, 6),
            "n_restarts_optimizer": final.named_steps["model"].n_restarts_optimizer,
            "optimizer": final.named_steps["model"].optimizer,
            "params": {
                k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v))
                for k, v in final.named_steps["model"].get_params().items()
            },
        },
        "explanation": {
            "method": "exact Shapley over all feature coalitions",
            "n_subsets": 2 ** len(keys),
            "baseline": "training median",
        },
        "features": features,
        "groups": GROUPS,
        "metrics": metrics,
        "conformal": conformal,
        "ood": ood,
        "shapley_background": [round(float(v), 6) for v in X.median().tolist()],
        "shapley_base_value": round(base_value, 3),
        "demo": demo,
        "disclaimer_zh": "仅供研究与健康评估，不构成诊断或治疗建议。",
        "disclaimer_en": "For research and wellness assessment only. Not a diagnosis.",
        "intended_use_zh": "基于外周血免疫指标估计研究性免疫年龄。",
        "intended_use_en": "Estimate a research-grade immune age from peripheral blood immune markers.",
        "limitations_zh": [
            f"单中心、横断面、{len(df)} 名健康成人；无独立外部验证。",
            f"适用年龄 {df['age'].min():g}–{df['age'].max():g} 岁；范围外为外推；输入组合可能 OOD。",
            f"90% 区间约 ±{q90:.1f} 岁，个体差异大；内部覆盖率不保证未来个体覆盖。",
            "特征选择与模型选择使用同一队列；嵌套 CV 降低泄漏，但不等于前瞻或外部确认。",
            "不能用于疾病诊断、治疗、保险、雇佣或其他个体决策。",
        ],
        "limitations_en": [
            f"Single-centre, cross-sectional study of {len(df)} healthy adults; no independent external validation.",
            f"Valid for ages {df['age'].min():g}–{df['age'].max():g}; values outside this range are extrapolation; combinations may be OOD.",
            f"The 90% interval is roughly ±{q90:.1f} years; individual variation is large; internal coverage does not guarantee future individual coverage.",
            "Feature and model choices used this cohort; nested CV reduces leakage but is not prospective or external confirmation.",
            "Not for diagnosis, treatment, insurance, employment, or other individual decisions.",
        ],
    }

    args.artifacts.mkdir(parents=True, exist_ok=True)
    candidate_keys = list(RAW_TO_KEY.values())
    schema_checks = {
        "n_candidates": len(candidate_keys),
        "all_41_candidates" if len(candidate_keys) == 41 else "all_candidates": True,
        "unique_keys": len(set(candidate_keys)) == len(candidate_keys),
        "feature_specs_complete": set(FEATURE_SPECS) == set(candidate_keys),
        "labels_zh_complete": all(FEATURE_SPECS[key].get("label_zh") for key in candidate_keys),
        "labels_en_complete": all(FEATURE_SPECS[key].get("label_en") for key in candidate_keys),
        "labels_unique": len({FEATURE_SPECS[key]["label_zh"] for key in candidate_keys}) == len(candidate_keys),
        "units_complete": all(FEATURE_SPECS[key].get("unit") in {"%", "cells/µL"} for key in candidate_keys),
        "groups_valid": all(FEATURE_SPECS[key].get("group") in GROUPS for key in candidate_keys),
        "bounds_valid": all(
            float(FEATURE_SPECS[key]["hard_min"]) <= float(FEATURE_SPECS[key]["hard_max"])
            for key in candidate_keys
        ),
        "steps_positive": all(float(FEATURE_SPECS[key].get("step", 0)) > 0 for key in candidate_keys),
        "gating_documented": all(FEATURE_SPECS[key].get("gating") for key in candidate_keys),
    }
    observed_bound_violations = []
    for key in candidate_keys:
        spec = FEATURE_SPECS[key]
        if key not in X_all:
            observed_bound_violations.append({"key": key, "issue": "missing"})
            continue
        values = X_all[key].to_numpy(dtype=float)
        if values.min() < float(spec["hard_min"]) or values.max() > float(spec["hard_max"]):
            observed_bound_violations.append(
                {"key": key, "min": float(values.min()), "max": float(values.max()), "issue": "observed outside hard bounds"}
            )
    schema_payload = {
        "n_candidates": len(candidate_keys),
        "checks": schema_checks,
        "observed_bound_violations": observed_bound_violations,
        "unit_source": "canonical training.features; original lab unit wording cannot be inferred from de-identified CSV",
        "gating_source": "documented per feature; original lab report controls exact parent-gate wording",
        "labels_source": "training.features KEY_TO_ZH / KEY_TO_EN + verified original-panel display labels",
        "bounds_policy": "hard application bounds; not outlier clipping; no values removed; observed training range separately in metadata",
        "features": [FEATURE_SPECS[key] for key in candidate_keys],
    }
    if not all(schema_checks.values()) or observed_bound_violations:
        raise ValueError(f"feature schema verification failed: {schema_checks}; {observed_bound_violations}")
    (args.artifacts / "feature_schema.json").write_text(
        json.dumps(schema_payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    (args.artifacts / "data_audit.json").write_text(
        json.dumps(audit_dataset(df, X_all, y), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    model_path = args.artifacts / "model.joblib"
    joblib.dump(final, model_path, compress=3)
    metadata["artifact_sha256"] = sha256_file(model_path)

    card = build_model_card(metadata)
    (args.artifacts / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    (args.artifacts / "conformal.json").write_text(
        json.dumps(conformal, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    (args.artifacts / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    (args.artifacts / "model_card.md").write_text(card, encoding="utf-8")
    args.docs.mkdir(parents=True, exist_ok=True)
    (args.docs / "MODEL_CARD.md").write_text(card, encoding="utf-8")
    (args.docs / "DATA_DICTIONARY.md").write_text(build_data_dictionary(features), encoding="utf-8")

    print("generating figures ...")
    plot_figures(y_true, y_pred, importance, args.artifacts / "figures")

    print("\n=== summary ===")
    print(json.dumps({**metrics, "conformal": conformal}, ensure_ascii=False, indent=2))
    print(f"\nartifacts: {args.artifacts.resolve()}")
    print(f"model sha256: {metadata['artifact_sha256']}")


if __name__ == "__main__":
    main()
