"""Paper-level, leakage-safe feature selection and nested model comparison.

Every preprocessing step, bootstrap selection, hyperparameter search, kernel
fit, panel choice and conformal calibration that contributes to an outer-fold
score is fitted using only that outer fold's training data.  The production
panel is changed only under an explicit, pre-specified improvement rule; a
negative result retains the original panel.

All 41 candidate laboratory markers in :data:`training.features.RAW_TO_KEY`
are re-assessed.  Fixed random seeds are used; random *states* are never tuned.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import ElasticNet, ElasticNetCV, Lasso, LassoCV, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from training.calibration import conformal_quantile
from training.data import DEFAULT_DATA, load_dataset
from training.features import KEY_TO_EN, PANEL_KEYS, RAW_TO_KEY

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = list(RAW_TO_KEY.values())
ORIGINAL_KEYS = list(PANEL_KEYS)
RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 5
INNER_SPLITS = 5
INNER_RANDOM_STATE = 0
_CPU_COUNT = os.cpu_count() or 1
_N_JOBS_DEFAULT = max(1, min(4, _CPU_COUNT))
N_JOBS = max(1, min(4, int(os.environ.get("IMMUNE_AGE_N_JOBS", _N_JOBS_DEFAULT))))
BOOTSTRAP_N = 2000
THRESHOLD = 0.70
PFER_TARGET = 2.0
MAX_FEATURES = 12
MIN_FEATURES = 5
HARD_MAX_FEATURES = 14
CORRELATION_THRESHOLD = 0.85
MAE_IMPROVEMENT_REQUIRED = 0.5
R2_TOLERANCE = 0.0
SCENARIOS: list[dict[str, str]] = [
    {"name": "baseline_mean", "panel": "original", "model": "BaselineMean"},
    {"name": "original_GP_fixed_kernel", "panel": "original", "model": "GP_FIXED"},
    {"name": "original_GP", "panel": "original", "model": "GP"},
    {"name": "original_GP_ARD", "panel": "original", "model": "GP_ARD"},
    {"name": "all41_GP", "panel": "all", "model": "GP"},
    {"name": "original_Ridge", "panel": "original", "model": "Ridge"},
    {"name": "original_ElasticNet", "panel": "original", "model": "ElasticNet"},
    {"name": "original_SVR", "panel": "original", "model": "SVR"},
    {"name": "original_GBR_huber", "panel": "original", "model": "GBR-huber"},
    {"name": "original_RandomForest", "panel": "original", "model": "RandomForest"},
    {"name": "original_ExtraTrees", "panel": "original", "model": "ExtraTrees"},
    {"name": "nested_Lasso_stability_GP", "panel": "lasso_stability", "model": "GP"},
    {"name": "nested_Lasso_stability_PFER_GP", "panel": "lasso_stability_pfer", "model": "GP"},
    {"name": "nested_Lasso_stability_GP_ARD", "panel": "lasso_stability", "model": "GP_ARD"},
    {"name": "nested_ElasticNet_stability_GP", "panel": "elasticnet_stability", "model": "GP"},
    {
        "name": "nested_correlation_pruned_Lasso_stability_GP",
        "panel": "correlation_pruned_lasso_stability",
        "model": "GP",
    },
    {
        "name": "nested_correlation_pruned_ElasticNet_stability_GP",
        "panel": "correlation_pruned_elasticnet_stability",
        "model": "GP",
    },
    {"name": "nested_Lasso_stability_Ridge", "panel": "lasso_stability", "model": "Ridge"},
    {"name": "nested_Lasso_stability_ElasticNet", "panel": "lasso_stability", "model": "ElasticNet"},
    {"name": "nested_Lasso_stability_SVR", "panel": "lasso_stability", "model": "SVR"},
    {"name": "nested_Lasso_stability_GBR_huber", "panel": "lasso_stability", "model": "GBR-huber"},
    {"name": "nested_Lasso_stability_RandomForest", "panel": "lasso_stability", "model": "RandomForest"},
    {"name": "nested_Lasso_stability_ExtraTrees", "panel": "lasso_stability", "model": "ExtraTrees"},
]

PANEL_METHODS = (
    "original",
    "all",
    "lasso_stability",
    "elasticnet_stability",
    "correlation_pruned_lasso_stability",
    "correlation_pruned_elasticnet_stability",
)
STABILITY_METHODS = (
    "lasso_stability",
    "lasso_stability_pfer",
    "elasticnet_stability",
    "correlation_pruned_lasso_stability",
    "correlation_pruned_elasticnet_stability",
)

MINIMAL_SCENARIO_NAMES = {"baseline_mean", "original_GP", "nested_Lasso_stability_GP"}

CORE_SCENARIO_NAMES = {
    "baseline_mean",
    "original_GP_fixed_kernel",
    "original_GP",
    "original_GP_ARD",
    "all41_GP",
    "original_Ridge",
    "original_ElasticNet",
    "original_SVR",
    "original_GBR_huber",
    "original_RandomForest",
    "original_ExtraTrees",
    "nested_Lasso_stability_GP",
    "nested_Lasso_stability_PFER_GP",
    "nested_correlation_pruned_Lasso_stability_GP",
}

# Panels eligible for production are restricted to the currently deployed,
# isotropic GP artifact contract and exact Shapley limit.  Other scenarios are
# scientific comparisons, not silent production changes.
ADOPTION_CANDIDATES = (
    "original_GP",
    "nested_Lasso_stability_GP",
    "nested_Lasso_stability_PFER_GP",
    "nested_ElasticNet_stability_GP",
    "nested_correlation_pruned_Lasso_stability_GP",
    "nested_correlation_pruned_ElasticNet_stability_GP",
)

# Fully nested procedures compared fairly against one another.  The original
# panel is deliberately excluded: it was chosen on this cohort previously, so
# its conditional score is optimistically biased and cannot serve as an honest
# benchmark for a procedure that must re-select inside every fold.
PROCEDURE_SCENARIOS = (
    "nested_Lasso_stability_GP",
    "nested_Lasso_stability_PFER_GP",
    "nested_ElasticNet_stability_GP",
    "nested_correlation_pruned_Lasso_stability_GP",
    "nested_correlation_pruned_ElasticNet_stability_GP",
)


def _round(value: float | int | None, digits: int = 3) -> float | int | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _safe_r2(actual: np.ndarray, predicted: np.ndarray) -> float | None:
    if len(actual) < 2 or float(np.var(actual)) == 0.0:
        return None
    value = float(r2_score(actual, predicted))
    return value if math.isfinite(value) else None


def _nanmean(values: list[float | None] | np.ndarray, digits: int = 3) -> float | None:
    numeric = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return _round(float(np.mean(numeric)), digits) if numeric else None


def _nanstd(values: list[float | None], digits: int = 3) -> float | None:
    numeric = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return _round(float(np.std(numeric, ddof=1)), digits) if len(numeric) > 1 else None


def _n_convergence_warnings(caught: list[warnings.WarningMessage]) -> int:
    return sum(issubclass(item.category, ConvergenceWarning) for item in caught)


def _regression_metrics(actual: np.ndarray, predicted: np.ndarray, baseline_mean: float | None = None) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.size == 0:
        return {}
    reference = float(np.mean(actual)) if baseline_mean is None else float(baseline_mean)
    return {
        "mae": _round(mean_absolute_error(actual, predicted)),
        "rmse": _round(np.sqrt(np.mean((predicted - actual) ** 2))),
        "r2": _round(_safe_r2(actual, predicted)),
        "bias": _round(np.mean(predicted - actual)),
        "baseline_mae": _round(mean_absolute_error(actual, np.full_like(actual, reference))),
        "n_oof": int(actual.size),
    }


def subject_aggregate(
    y_true: np.ndarray, y_pred: np.ndarray, test_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    return {f"subject_{key}": value for key, value in result.items()} | {"n_subjects": int(len(actual))}


def subject_cluster_bootstrap_mae_ci(
    y_true: np.ndarray, y_pred: np.ndarray, test_indices: np.ndarray, n_boot: int = BOOTSTRAP_N
) -> list[float] | list[None]:
    actual, predicted, _ = subject_aggregate(y_true, y_pred, test_indices)
    n = len(actual)
    if n < 2:
        return [None, None]
    rng = np.random.default_rng(RANDOM_STATE)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        values.append(mean_absolute_error(actual[idx], predicted[idx]))
    return [_round(float(np.quantile(values, 0.025))), _round(float(np.quantile(values, 0.975)))]


def paired_subject_mae_delta_ci(
    original: tuple[np.ndarray, np.ndarray, np.ndarray],
    candidate: tuple[np.ndarray, np.ndarray, np.ndarray],
    n_boot: int = BOOTSTRAP_N,
) -> dict:
    """Candidate-minus-original per-subject absolute-error paired bootstrap."""
    orig_actual, orig_pred, orig_ids = subject_aggregate(*original)
    cand_actual, cand_pred, cand_ids = subject_aggregate(*candidate)
    if not np.array_equal(orig_ids, cand_ids):
        raise ValueError("scenario outputs are not aligned by subject")
    if not np.allclose(orig_actual, cand_actual):
        raise ValueError("scenario actual values differ")
    orig_error = np.abs(orig_actual - orig_pred)
    cand_error = np.abs(cand_actual - cand_pred)
    delta = cand_error - orig_error  # positive means candidate is worse
    n = len(delta)
    if n < 2:
        return {"mae_delta_vs_original": None, "paired_mae_delta_95ci": [None, None]}
    rng = np.random.default_rng(RANDOM_STATE)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boot.append(float(np.mean(delta[idx])))
    ci = [_round(float(np.quantile(boot, 0.025))), _round(float(np.quantile(boot, 0.975)))]
    return {
        "mae_delta_vs_original": _round(float(np.mean(delta))),
        "mae_improvement_vs_original": _round(-float(np.mean(delta))),
        "paired_mae_delta_95ci": ci,
        "paired_mae_improvement_95ci": [_round(-ci[1]), _round(-ci[0])] if ci[0] is not None else [None, None],
        "paired_bootstrap_unit": "subject; candidate minus original per-subject absolute error",
    }


def pairwise_subject_mae_delta(
    raw_outputs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    n_boot: int = BOOTSTRAP_N,
) -> dict[str, dict]:
    """All pairwise paired subject-bootstrap MAE differences, no subject IDs stored."""
    names = list(raw_outputs)
    result: dict[str, dict] = {}
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            delta = paired_subject_mae_delta_ci(raw_outputs[first], raw_outputs[second], n_boot=n_boot)
            result[f"{first}|{second}"] = {
                "delta_mae_second_minus_first": delta["mae_delta_vs_original"],
                "delta_95ci": delta["paired_mae_delta_95ci"],
                "improvement_second_over_first": delta["mae_improvement_vs_original"],
                "improvement_95ci": delta["paired_mae_improvement_95ci"],
            }
    return result


def choose_procedure(
    metrics: dict[str, dict],
    pairwise: dict[str, dict],
    procedure_names: tuple[str, ...] = PROCEDURE_SCENARIOS,
) -> dict:
    """Rank fully nested procedures without using the biased prior-panel score.

    Criterion: lowest per-subject MAE among fully nested procedures.  If a
    contender's paired 95% CI versus the point-estimate leader includes zero,
    the procedures are not distinguishable and the smaller mean panel is
    preferred (parsimony); remaining ties use the pre-declared order.
    """
    present = [name for name in procedure_names if name in metrics]
    if not present:
        return {"available": False}
    ranked = sorted(
        present,
        key=lambda name: (float(metrics[name].get("subject_mae") or float("inf")), present.index(name)),
    )
    leader = ranked[0]
    contenders = []
    for name in ranked[1:]:
        pair = pairwise.get(f"{leader}|{name}") or pairwise.get(f"{name}|{leader}") or {}
        ci = pair.get("delta_95ci") or [None, None]
        if ci[0] is not None and ci[1] is not None and ci[0] <= 0 <= ci[1]:
            contenders.append(name)
    pool = [leader, *contenders]
    recommended = sorted(
        pool,
        key=lambda name: (
            float(metrics[name].get("n_features") or float("inf")),
            float(metrics[name].get("subject_mae") or float("inf")),
            present.index(name),
        ),
    )[0]
    return {
        "available": True,
        "criterion": (
            "lowest per-subject MAE among fully nested procedures; if paired 95% CI vs the "
            "point-estimate leader includes zero, prefer the smaller mean panel; then pre-declared order"
        ),
        "ranked_by_subject_mae": [
            {
                "name": name,
                "subject_mae": metrics[name].get("subject_mae"),
                "mae": metrics[name].get("mae"),
                "r2": metrics[name].get("r2"),
                "n_features": metrics[name].get("n_features"),
            }
            for name in ranked
        ],
        "point_estimate_leader": leader,
        "not_distinguishable_from_leader": contenders,
        "recommended_procedure": recommended,
        "recommended_subject_mae": metrics[recommended].get("subject_mae"),
        "recommended_mae": metrics[recommended].get("mae"),
        "scope": (
            "internal procedure-level repeated-CV comparison; not a comparison against the "
            "optimistically biased prior panel and not external validation"
        ),
    }


def make_gp(n_features: int, *, optimizer: str | None = "fmin_l_bfgs_b", ard: bool = False) -> Pipeline:
    length_scale: float | np.ndarray = np.ones(n_features, dtype=float) if ard else 1.0
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                GaussianProcessRegressor(
                    kernel=ConstantKernel(10) * RBF(length_scale=length_scale) + WhiteKernel(5),
                    normalize_y=True,
                    random_state=RANDOM_STATE,
                    n_restarts_optimizer=0,
                    optimizer=optimizer,
                ),
            ),
        ]
    )


def _inner_cv() -> KFold:
    return KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=INNER_RANDOM_STATE)


def make_model(name: str, n_features: int) -> Any:
    """Construct a model; non-GP hyperparameters are tuned inside outer train only."""
    if name == "BaselineMean":
        return DummyRegressor(strategy="mean")
    if name == "GP":
        return make_gp(n_features)
    if name == "GP_FIXED":
        return make_gp(n_features, optimizer=None)
    if name == "GP_ARD":
        return make_gp(n_features, ard=True)
    if name == "Ridge":
        return GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
            {"model__alpha": np.logspace(-3, 3, 25)},
            cv=_inner_cv(),
            scoring="neg_mean_absolute_error",
            n_jobs=N_JOBS,
        )
    if name == "ElasticNet":
        return GridSearchCV(
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", ElasticNet(max_iter=100000, random_state=RANDOM_STATE, selection="cyclic")),
                ]
            ),
            {
                "model__alpha": np.logspace(-3, 1, 15),
                "model__l1_ratio": [0.1, 0.5, 0.9, 1.0],
            },
            cv=_inner_cv(),
            scoring="neg_mean_absolute_error",
            n_jobs=N_JOBS,
        )
    if name == "SVR":
        return GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("model", SVR())]),
            {
                "model__C": [1.0, 10.0, 100.0],
                "model__epsilon": [0.1, 1.0],
                "model__gamma": ["scale", 0.1],
            },
            cv=_inner_cv(),
            scoring="neg_mean_absolute_error",
            n_jobs=N_JOBS,
        )
    if name == "GBR-huber":
        return GridSearchCV(
            GradientBoostingRegressor(
                loss="huber",
                n_estimators=200,
                subsample=0.8,
                random_state=RANDOM_STATE,
            ),
            {
                "learning_rate": [0.03, 0.05, 0.1],
                "max_depth": [1, 2],
                "min_samples_leaf": [3, 5],
            },
            cv=_inner_cv(),
            scoring="neg_mean_absolute_error",
            n_jobs=N_JOBS,
        )
    if name == "RandomForest":
        return GridSearchCV(
            RandomForestRegressor(n_estimators=400, random_state=RANDOM_STATE, n_jobs=1),
            {"max_depth": [4, None], "min_samples_leaf": [1, 3], "max_features": ["sqrt", 1.0]},
            cv=_inner_cv(),
            scoring="neg_mean_absolute_error",
            n_jobs=N_JOBS,
        )
    if name == "ExtraTrees":
        return GridSearchCV(
            ExtraTreesRegressor(n_estimators=400, random_state=RANDOM_STATE, n_jobs=1),
            {"max_depth": [4, None], "min_samples_leaf": [1, 3], "max_features": ["sqrt", 1.0]},
            cv=_inner_cv(),
            scoring="neg_mean_absolute_error",
            n_jobs=N_JOBS,
        )
    raise ValueError(f"unknown model: {name}")


def _canonical_index(key: str, candidates: list[str]) -> int:
    try:
        return candidates.index(key)
    except ValueError:
        return len(candidates)


def choose_panel(
    frequency: np.ndarray | dict[str, float],
    candidates: list[str] | None = None,
    *,
    threshold: float = THRESHOLD,
    min_features: int = MIN_FEATURES,
    max_features: int = MAX_FEATURES,
) -> list[str]:
    """Deterministic thresholding, size limits, fallbacks and tie breaking.

    Rank by decreasing selection frequency; break ties by canonical candidate
    order, then key.  Among ``max_features`` take the highest-ranked features.
    If fewer than ``min_features`` pass ``threshold``, fill from the remaining
    highest-ranked features.  Output order is restored to canonical order.
    """
    keys = list(CANDIDATES if candidates is None else candidates)
    n = len(keys)
    if n == 0:
        return []
    if isinstance(frequency, dict):
        scores = np.asarray([float(frequency.get(key, 0.0)) for key in keys], dtype=float)
    else:
        scores = np.asarray(frequency, dtype=float).ravel()
        if scores.size != n:
            raise ValueError(f"frequency length {scores.size} != candidate count {n}")
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    min_features = max(0, min(int(min_features), n, HARD_MAX_FEATURES))
    max_features = max(min_features, min(int(max_features), n, HARD_MAX_FEATURES))
    canonical_positions = [_canonical_index(key, CANDIDATES) for key in keys]
    # Use a stable sort for exactly reproducible ties even on different platforms.
    ranked = sorted(range(n), key=lambda i: (-float(scores[i]), canonical_positions[i], keys[i]))
    strong = [i for i in ranked if float(scores[i]) >= threshold]
    chosen = strong[:max_features]
    if len(chosen) < min_features:
        chosen_set = set(chosen)
        for i in ranked:
            if i in chosen_set:
                continue
            chosen.append(i)
            chosen_set.add(i)
            if len(chosen) >= min_features:
                break
    chosen = chosen[:max_features]
    output_order = sorted(chosen, key=lambda i: (canonical_positions[i], keys[i]))
    return [keys[i] for i in output_order]


def choose_panel_pfer(
    frequency: np.ndarray | dict[str, float],
    candidates: list[str] | None = None,
    *,
    threshold: float = THRESHOLD,
    pfer_target: float = PFER_TARGET,
    hard_max: int = HARD_MAX_FEATURES,
) -> tuple[list[str], dict]:
    """Stability selection with a Meinshausen-Buhlmann PFER bound.

    With selection threshold ``pi`` and at most ``q`` selected features, the
    expected number of false selections is bounded by
    ``q^2 / ((2*pi - 1) * p)``.  We pre-specify ``pfer_target`` and
    ``q_max = floor(sqrt(pfer_target * (2*pi - 1) * p))``.  All features at or
    above ``threshold`` form the thresholded set; when it has more than
    ``q_max`` members we keep the top ``q_max`` by the deterministic rank.  The
    kept set is a subset of the thresholded set, so its number of false
    selections cannot exceed the thresholded set's and the same bound applies.
    Ties are broken by canonical order, then key.

    If nothing passes, the single highest-ranked feature is returned as a
    documented fallback and the PFER guarantee is marked as not maintained.
    """
    keys = list(CANDIDATES if candidates is None else candidates)
    n = len(keys)
    if n == 0:
        return [], {"pfer_control_maintained": False, "reason": "no candidates"}
    if isinstance(frequency, dict):
        scores = np.asarray([float(frequency.get(key, 0.0)) for key in keys], dtype=float)
    else:
        scores = np.asarray(frequency, dtype=float).ravel()
        if scores.size != n:
            raise ValueError(f"frequency length {scores.size} != candidate count {n}")
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    canonical_positions = [_canonical_index(key, CANDIDATES) for key in keys]
    ranked = sorted(range(n), key=lambda i: (-float(scores[i]), canonical_positions[i], keys[i]))
    q_max = (
        int(math.floor(math.sqrt(pfer_target * (2.0 * threshold - 1.0) * n)))
        if threshold > 0.5 and pfer_target > 0
        else 0
    )
    q_max = max(1, min(q_max, int(hard_max), n))
    above_threshold = [i for i in ranked if float(scores[i]) >= threshold]
    selected = above_threshold[:q_max]
    truncated_to_q_max = len(above_threshold) > q_max
    fallback_top1 = False
    if not selected:
        selected = [ranked[0]]
        fallback_top1 = True
    q = len(selected)
    pfer_bound = (
        (q * q) / ((2.0 * threshold - 1.0) * n)
        if threshold > 0.5 and not fallback_top1
        else None
    )
    chosen = sorted(selected, key=lambda i: (canonical_positions[i], keys[i]))
    return [keys[i] for i in chosen], {
        "threshold": threshold,
        "pfer_target": pfer_target,
        "q_max": q_max,
        "n_above_threshold": len(above_threshold),
        "n_selected": q,
        "truncated_to_q_max": truncated_to_q_max,
        "pfer_bound": _round(pfer_bound) if pfer_bound is not None else None,
        "pfer_control_maintained": bool(pfer_bound is not None and pfer_bound <= pfer_target + 1e-9),
        "fallback_top1": fallback_top1,
    }


def lasso_stability(X: pd.DataFrame, y: pd.Series, n_boot: int, seed: int = RANDOM_STATE) -> dict:
    """Bootstrap Lasso stability selection after fold-local scaling.

    ``LassoCV`` chooses alpha using only ``X, y`` passed by the caller.  In CV
    scenarios that caller passes an outer/inner training fold, never test data.
    Bootstrap resamples rows of the already scaled training matrix; no test data
    participate.  ``n_boot`` is not a hyperparameter search over random states.
    """
    candidates = [str(c) for c in X.columns]
    if X.empty or len(candidates) == 0:
        raise ValueError("no candidate features")
    scaler = StandardScaler().fit(X)
    z = scaler.transform(X)
    y_array = np.asarray(y, dtype=float)
    with warnings.catch_warnings(record=True) as caught_cv:
        warnings.simplefilter("always", ConvergenceWarning)
        lasso = LassoCV(
            cv=INNER_SPLITS,
            random_state=0,
            max_iter=100000,
            alphas=np.logspace(-3, 1, 60),
            n_jobs=N_JOBS,
        ).fit(z, y_array)
    n_cv_convergence_warnings = _n_convergence_warnings(caught_cv)
    rng = np.random.default_rng(seed)
    frequency = np.zeros(X.shape[1], dtype=float)
    n_hitting_max_iter = 0
    n_convergence_warnings = 0
    n_boot = max(1, int(n_boot))
    for _ in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            fit = Lasso(alpha=float(lasso.alpha_), max_iter=100000).fit(z[idx], y_array[idx])
        n_convergence_warnings += _n_convergence_warnings(caught)
        frequency += np.asarray(fit.coef_ != 0, dtype=float)
        n_hitting_max_iter += int(getattr(fit, "n_iter_", 0) >= 100000)
    frequency /= n_boot
    order = sorted(range(len(candidates)), key=lambda i: (-float(frequency[i]), i, candidates[i]))
    return {
        "alpha": float(lasso.alpha_),
        "frequency": {candidates[i]: _round(float(frequency[i])) for i in order},
        "selected": [candidates[i] for i in order[: min(10, len(candidates))]],
        "order": [candidates[i] for i in order],
        "raw_frequency": frequency,
        "candidates": candidates,
        "n_bootstrap": n_boot,
        "n_bootstrap_hitting_max_iter": n_hitting_max_iter,
        "n_bootstrap_convergence_warnings": n_convergence_warnings,
        "n_lasso_cv_convergence_warnings": n_cv_convergence_warnings,
        "n_lasso_cv_n_iter": int(getattr(lasso, "n_iter_", 0) or 0),
        "max_iter": 100000,
    }


def elasticnet_stability(X: pd.DataFrame, y: pd.Series, n_boot: int, seed: int = RANDOM_STATE) -> dict:
    """Bootstrap ElasticNet stability; alpha and l1_ratio are inner-training only."""
    candidates = [str(c) for c in X.columns]
    scaler = StandardScaler().fit(X)
    z = scaler.transform(X)
    y_array = np.asarray(y, dtype=float)
    with warnings.catch_warnings(record=True) as caught_cv:
        warnings.simplefilter("always", ConvergenceWarning)
        base = ElasticNetCV(
            l1_ratio=[0.5, 0.9, 1.0],
            alphas=np.logspace(-3, 1, 30),
            cv=INNER_SPLITS,
            max_iter=100000,
            random_state=0,
            selection="cyclic",
            n_jobs=1,
        ).fit(z, y_array)
    n_cv_convergence_warnings = _n_convergence_warnings(caught_cv)
    rng = np.random.default_rng(seed)
    frequency = np.zeros(X.shape[1], dtype=float)
    n_convergence_warnings = 0
    n_boot = max(1, int(n_boot))
    for _ in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            fit = ElasticNet(
                alpha=float(base.alpha_),
                l1_ratio=float(base.l1_ratio_),
                max_iter=100000,
                random_state=RANDOM_STATE,
                selection="cyclic",
            ).fit(z[idx], y_array[idx])
        n_convergence_warnings += _n_convergence_warnings(caught)
        frequency += np.asarray(fit.coef_ != 0, dtype=float)
    frequency /= n_boot
    order = sorted(range(len(candidates)), key=lambda i: (-float(frequency[i]), i, candidates[i]))
    return {
        "alpha": float(base.alpha_),
        "l1_ratio": float(base.l1_ratio_),
        "frequency": {candidates[i]: _round(float(frequency[i])) for i in order},
        "raw_frequency": frequency,
        "candidates": candidates,
        "n_bootstrap": n_boot,
        "n_bootstrap_convergence_warnings": n_convergence_warnings,
        "n_elasticnet_cv_convergence_warnings": n_cv_convergence_warnings,
        "max_iter": 100000,
    }


def correlation_prune(X: pd.DataFrame, y: pd.Series, threshold: float = CORRELATION_THRESHOLD) -> list[str]:
    """Greedily prune collinearity, retaining stronger training-only age association.

    Candidates are ranked by absolute Pearson correlation with the *training*
    target.  A candidate is retained unless |r| with an already retained
    feature exceeds ``threshold``.  Canonical order breaks ties.  No test data
    or global correlations are used.
    """
    keys = [str(c) for c in X.columns]
    if len(keys) < 2:
        return keys
    numeric = X.astype(float).reset_index(drop=True)
    target = pd.Series(np.asarray(y, dtype=float)).reset_index(drop=True)
    correlations = numeric.corr(method="pearson").fillna(0.0).abs()
    with_target = {key: abs(float(numeric[key].corr(target, method="pearson"))) for key in keys}
    with_target = {key: value if math.isfinite(value) else 0.0 for key, value in with_target.items()}
    canonical = {key: i for i, key in enumerate(CANDIDATES)}
    ordered = sorted(keys, key=lambda key: (-with_target[key], canonical.get(key, len(canonical)), key))
    keep: list[str] = []
    for key in ordered:
        if any(float(correlations.loc[key, other]) > threshold for other in keep):
            continue
        keep.append(key)
    return sorted(keep, key=lambda key: (canonical.get(key, len(canonical)), key))


def correlation_pruned_stability(
    X: pd.DataFrame,
    y: pd.Series,
    n_boot: int,
    seed: int,
    *,
    base: str = "lasso",
) -> dict:
    pool = correlation_prune(X, y)
    if not pool:
        pool = list(X.columns)
    local = (lasso_stability if base == "lasso" else elasticnet_stability)(X[pool], y, n_boot=n_boot, seed=seed)
    local_frequency = np.asarray(local["raw_frequency"], dtype=float)
    full_frequency = {key: 0.0 for key in X.columns}
    full_frequency.update({key: float(freq) for key, freq in zip(pool, local_frequency, strict=True)})
    raw = np.asarray([full_frequency[str(key)] for key in X.columns], dtype=float)
    chosen = choose_panel(local_frequency, candidates=pool, max_features=min(MAX_FEATURES, len(pool)))
    return {
        **local,
        "raw_frequency": raw,
        "frequency": {key: _round(raw[i]) for i, key in enumerate(X.columns)},
        "candidates": list(X.columns),
        "pool_after_correlation_pruning": pool,
        "n_pool": len(pool),
        "n_pruned": int(X.shape[1] - len(pool)),
        "correlation_threshold": CORRELATION_THRESHOLD,
        "panel_if_called_now": chosen,
    }


def select_panel(
    method: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    n_boot: int,
    seed: int = RANDOM_STATE,
    lasso_result: dict | None = None,
) -> tuple[list[str], dict]:
    """Select a panel using training data only.  Returns keys + audit details.

    ``lasso_result`` lets callers reuse one fold-local bootstrap fit for both
    the ad hoc and PFER threshold rules, avoiding duplicate fitting with the
    same seed.
    """
    if method == "original":
        return [key for key in ORIGINAL_KEYS if key in X_train.columns], {"method": method}
    if method == "all":
        return list(X_train.columns), {"method": method}
    if method == "lasso_stability":
        result = (
            lasso_result
            if lasso_result is not None
            else lasso_stability(X_train, y_train, n_boot=n_boot, seed=seed)
        )
        keys = choose_panel(np.asarray(result["raw_frequency"]), candidates=list(X_train.columns))
        return keys, {"method": method, **{k: v for k, v in result.items() if k != "raw_frequency"}}
    if method == "lasso_stability_pfer":
        result = (
            lasso_result
            if lasso_result is not None
            else lasso_stability(X_train, y_train, n_boot=n_boot, seed=seed)
        )
        keys, pfer = choose_panel_pfer(
            np.asarray(result["raw_frequency"]), candidates=list(X_train.columns)
        )
        return keys, {
            "method": method,
            **pfer,
            **{
                k: v
                for k, v in result.items()
                if k in {"alpha", "frequency", "n_bootstrap", "n_bootstrap_hitting_max_iter"}
            },
        }
    if method == "elasticnet_stability":
        result = elasticnet_stability(X_train, y_train, n_boot=n_boot, seed=seed)
        keys = choose_panel(np.asarray(result["raw_frequency"]), candidates=list(X_train.columns))
        return keys, {"method": method, **{k: v for k, v in result.items() if k != "raw_frequency"}}
    if method == "correlation_pruned_lasso_stability":
        result = correlation_pruned_stability(X_train, y_train, n_boot=n_boot, seed=seed, base="lasso")
        keys = list(result["panel_if_called_now"])
        return keys, {"method": method, **{k: v for k, v in result.items() if k != "raw_frequency"}}
    if method == "correlation_pruned_elasticnet_stability":
        result = correlation_pruned_stability(X_train, y_train, n_boot=n_boot, seed=seed, base="elasticnet")
        keys = list(result["panel_if_called_now"])
        return keys, {"method": method, **{k: v for k, v in result.items() if k != "raw_frequency"}}
    raise ValueError(f"unknown panel method: {method}")


def _fit_model(model_name: str, X_train: pd.DataFrame, y_train: pd.Series, keys: list[str]) -> Any:
    model = make_model(model_name, len(keys))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        if model_name == "BaselineMean":
            fitted = model.fit(np.zeros((len(X_train), 1)), y_train)
        else:
            fitted = model.fit(X_train[keys], y_train)
    convergence_messages = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
    fitted._audit_convergence_warnings = convergence_messages
    return fitted


def _predict_model(model_name: str, fitted: Any, X_test: pd.DataFrame, keys: list[str]) -> np.ndarray:
    if model_name == "BaselineMean":
        return np.asarray(fitted.predict(np.zeros((len(X_test), 1)))).ravel()
    return np.asarray(fitted.predict(X_test[keys])).ravel()


def _model_audit(model_name: str, fitted: Any) -> dict:
    audit: dict[str, Any] = {}
    convergence_messages = list(getattr(fitted, "_audit_convergence_warnings", []))
    audit["n_convergence_warnings"] = len(convergence_messages)
    audit["convergence_messages"] = convergence_messages[:10]
    audit["convergence_messages_truncated"] = len(convergence_messages) > 10
    if hasattr(fitted, "best_params_"):
        audit["best_params"] = {
            key: (value if isinstance(value, (str, int, float, bool, type(None))) else str(value))
            for key, value in fitted.best_params_.items()
        }
        audit["best_inner_mae"] = _round(-float(fitted.best_score_))
    pipeline = fitted.best_estimator_ if hasattr(fitted, "best_estimator_") else fitted
    if isinstance(pipeline, Pipeline) and isinstance(pipeline.named_steps.get("model"), GaussianProcessRegressor):
        gp = pipeline.named_steps["model"]
        audit["fitted_kernel"] = str(getattr(gp, "kernel_", gp.kernel))
        audit["optimizer_success"] = bool(getattr(getattr(gp, "optimizer_result_", None), "success", False))
        audit["optimizer_nit"] = int(getattr(getattr(gp, "optimizer_result_", None), "nit", 0) or 0)
    return audit


def _paired_supported(metric: dict) -> bool:
    ci = metric.get("paired_mae_delta_95ci") or [None, None]
    return ci[1] is not None and ci[1] < 0


def _subgroup_metrics(
    X: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    test_indices: np.ndarray,
) -> dict:
    actual, predicted, ids = subject_aggregate(y_true, y_pred, test_indices)
    ages = X["age"].to_numpy(dtype=float) if "age" in X else None
    sex = X["sex"].astype(str).to_numpy() if "sex" in X else None
    output: dict[str, list[dict]] = {"sex": [], "age_band": []}
    if sex is not None:
        for level in sorted(set(sex[ids])):
            mask = sex[ids] == level
            output["sex"].append({"level": level, **_regression_metrics(actual[mask], predicted[mask])})
    if ages is not None:
        subject_age = ages[ids]
        bands = np.where(subject_age <= 30, "21-30", np.where(subject_age <= 45, "31-45", "46-66"))
        for level in ("21-30", "31-45", "46-66"):
            mask = bands == level
            if not mask.any():
                continue
            output["age_band"].append({"level": level, **_regression_metrics(actual[mask], predicted[mask])})
    return output


def nested_compare(
    X: pd.DataFrame,
    y: pd.Series,
    n_boot: int = 100,
    *,
    subgroup_frame: pd.DataFrame | None = None,
    scenario_set: str = "full",
) -> dict:
    """Run shared-fold fully nested scenario comparison.

    Outer test rows are never passed to selection, scaling, hyperparameter
    tuning, model fitting or calibration. Fold seeds are fixed offsets, not
    randomly searched states.
    """
    if scenario_set not in {"full", "core", "minimal"}:
        raise ValueError(f"unknown scenario_set: {scenario_set}")
    active_scenarios = list(SCENARIOS)
    if scenario_set == "core":
        active_scenarios = [scenario for scenario in SCENARIOS if scenario["name"] in CORE_SCENARIO_NAMES]
    elif scenario_set == "minimal":
        active_scenarios = [scenario for scenario in SCENARIOS if scenario["name"] in MINIMAL_SCENARIO_NAMES]

    X = X.reset_index(drop=True).astype(float)
    y = pd.Series(np.asarray(y, dtype=float)).reset_index(drop=True)
    outer = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    splits = list(outer.split(X))

    scenario_names = [scenario["name"] for scenario in active_scenarios]
    outputs: dict[str, dict] = {
        name: {"yt": [], "yp": [], "ids": [], "fold_rows": [], "selected_counter": Counter()}
        for name in scenario_names
    }
    canonical_pos = {key: i for i, key in enumerate(CANDIDATES)}
    n_candidates = len(CANDIDATES)

    chosen_frequency = {method: np.zeros(n_candidates, dtype=float) for method in STABILITY_METHODS}
    feature_stability = {method: np.zeros(n_candidates, dtype=float) for method in STABILITY_METHODS}
    stability_sizes: dict[str, list[int]] = {method: [] for method in STABILITY_METHODS}
    stability_details: dict[str, list[dict]] = {method: [] for method in STABILITY_METHODS}
    panel_sizes_by_scenario = {name: [] for name in scenario_names}

    for fold_index, (train_idx, test_idx) in enumerate(splits):
        fold_started = time.perf_counter()
        fold_number = fold_index + 1
        repeat = fold_index // N_SPLITS + 1
        fold = fold_index % N_SPLITS + 1
        X_train = X.iloc[train_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        X_test = X.iloc[test_idx].reset_index(drop=True)
        actual = y.iloc[test_idx].to_numpy(dtype=float)

        panels: dict[str, list[str]] = {
            "original": [key for key in ORIGINAL_KEYS if key in X_train.columns],
            "all": [str(key) for key in X_train.columns],
        }
        print(f"[nested] fold {fold_number}/{len(splits)}: selecting panels ...", flush=True)
        selection_started = time.perf_counter()
        needed_methods = {scenario["panel"] for scenario in active_scenarios} & set(STABILITY_METHODS)
        lasso_shared = None
        if {"lasso_stability", "lasso_stability_pfer"} & needed_methods:
            lasso_shared = lasso_stability(
                X_train, y_train, n_boot=n_boot, seed=RANDOM_STATE + fold_number
            )
        for method in sorted(needed_methods):
            keys, details = select_panel(
                method,
                X_train,
                y_train,
                n_boot=n_boot,
                seed=RANDOM_STATE + fold_number,
                lasso_result=lasso_shared if method in {"lasso_stability", "lasso_stability_pfer"} else None,
            )
            panels[method] = keys
            stability_sizes[method].append(len(keys))
            stability_details[method].append(
                {"fold": fold_number, "repeat": repeat, "fold_in_repeat": fold, **details}
            )
            for key in keys:
                if key in canonical_pos:
                    chosen_frequency[method][canonical_pos[key]] += 1
            for key, value in (details.get("frequency") or {}).items():
                if key in canonical_pos:
                    feature_stability[method][canonical_pos[key]] += float(value or 0.0)

        selection_elapsed = time.perf_counter() - selection_started
        models_started = time.perf_counter()
        for scenario in active_scenarios:
            name = scenario["name"]
            model_name = scenario["model"]
            keys = panels[scenario["panel"]]
            if not keys:
                raise ValueError(f"empty panel for scenario {name}, fold {fold_number}")
            fitted = _fit_model(model_name, X_train, y_train, keys)
            pred = _predict_model(model_name, fitted, X_test, keys)
            if len(pred) != len(actual):
                raise ValueError(f"prediction length mismatch in {name}")
            if not np.isfinite(pred).all():
                raise ValueError(f"non-finite prediction in {name}, fold {fold_number}")

            bucket = outputs[name]
            bucket["yt"].extend(actual.tolist())
            bucket["yp"].extend(pred.tolist())
            bucket["ids"].extend(np.asarray(test_idx, dtype=int).tolist())
            bucket["selected_counter"].update(keys)
            panel_sizes_by_scenario[name].append(len(keys))
            fold_row = {
                "fold": fold_number,
                "repeat": repeat,
                "fold_in_repeat": fold,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "n_features": len(keys),
                "selected_keys": list(keys),
                "mae": _round(mean_absolute_error(actual, pred)),
                "rmse": _round(np.sqrt(np.mean((pred - actual) ** 2))),
                "r2": _round(_safe_r2(actual, pred)),
                "bias": _round(np.mean(pred - actual)),
                **_model_audit(model_name, fitted),
            }
            bucket["fold_rows"].append(fold_row)

        model_elapsed = time.perf_counter() - models_started
        print(
            f"[nested] fold {fold_number}/{len(splits)} complete: "
            f"selection={selection_elapsed:.1f}s models={model_elapsed:.1f}s "
            f"total={time.perf_counter() - fold_started:.1f}s",
            flush=True,
        )

    n_outer = len(splits)
    metrics: dict[str, dict] = {}
    raw_outputs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    original_output = None
    for scenario in active_scenarios:
        name = scenario["name"]
        bucket = outputs[name]
        yt = np.asarray(bucket["yt"], dtype=float)
        yp = np.asarray(bucket["yp"], dtype=float)
        ids = np.asarray(bucket["ids"], dtype=int)
        raw_outputs[name] = (yt, yp, ids)
        fold_rows = bucket["fold_rows"]
        selected_counter: Counter[str] = bucket["selected_counter"]
        subject = subject_metrics(yt, yp, ids)
        scenario_metrics = {
            **_regression_metrics(yt, yp),
            **subject,
            "subject_mae_95ci": subject_cluster_bootstrap_mae_ci(yt, yp, ids),
            "n_oof": int(len(yt)),
            "n_oof_per_subject": _round(len(yt) / len(X), 3),
            "n_features": _round(float(np.mean(panel_sizes_by_scenario[name])), 2),
            "n_features_min": int(min(panel_sizes_by_scenario[name])),
            "n_features_max": int(max(panel_sizes_by_scenario[name])),
            "fold_mae_mean": _nanmean([row["mae"] for row in fold_rows]),
            "fold_mae_sd": _nanstd([row["mae"] for row in fold_rows]),
            "fold_rmse_mean": _nanmean([row["rmse"] for row in fold_rows]),
            "fold_rmse_sd": _nanstd([row["rmse"] for row in fold_rows]),
            "fold_r2_mean": _nanmean([row["r2"] for row in fold_rows]),
            "fold_r2_sd": _nanstd([row["r2"] for row in fold_rows]),
            "selection_frequency": {key: _round(count / n_outer, 3) for key, count in selected_counter.items()},
            "selection_frequency_counts": dict(selected_counter),
            "model": scenario["model"],
            "panel_source": scenario["panel"],
            "per_fold": fold_rows,
        }
        fold_mae = [float(row["mae"]) for row in fold_rows if row["mae"] is not None]
        scenario_metrics["fold_mae_q25"] = _round(float(np.quantile(fold_mae, 0.25))) if fold_mae else None
        scenario_metrics["fold_mae_q75"] = _round(float(np.quantile(fold_mae, 0.75))) if fold_mae else None
        metrics[name] = scenario_metrics
        if name == "original_GP":
            original_output = raw_outputs[name]

    if original_output is None:
        raise RuntimeError("original_GP scenario missing")
    for name, output in raw_outputs.items():
        metrics[name].update(paired_subject_mae_delta_ci(original_output, output))

    pairwise = pairwise_subject_mae_delta(raw_outputs)
    procedure_comparison = choose_procedure(metrics, pairwise)

    subgroup_source = subgroup_frame if subgroup_frame is not None else X
    original_yt, original_yp, original_ids = original_output
    original_subgroups = _subgroup_metrics(subgroup_source, original_yt, original_yp, original_ids)

    chosen_frequency_output = {
        method: {key: _round(values[canonical_pos[key]], 3) for key in CANDIDATES}
        for method, values in ((method, chosen_frequency[method] / n_outer) for method in STABILITY_METHODS)
    }
    feature_stability_output = {
        method: {key: _round(feature_stability[method][canonical_pos[key]], 3) for key in CANDIDATES}
        for method in STABILITY_METHODS
    }
    return {
        "metrics": metrics,
        "n_outer_folds": n_outer,
        "n_repeats": N_REPEATS,
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "scenario_order": scenario_names,
        "fold_local_methods": [
            "StandardScaler",
            "bootstrap Lasso / ElasticNet stability",
            "correlation pruning",
            "GP kernel hyperparameter optimization",
            "inner-CV hyperparameter tuning for Ridge / ElasticNet / SVR / boosting / forests",
            "conformal calibration (separate nested calibration audit)",
        ],
        # Frequency that a feature occurs in chosen panels across outer folds.
        "stability_frequency_by_method": chosen_frequency_output,
        "chosen_panel_frequency_by_method": chosen_frequency_output,
        # Mean per-feature bootstrap frequency inside chosen/training pools;
        # zeros denote no evidence, including correlation-pruned ineligibles.
        "mean_bootstrap_frequency_by_method": feature_stability_output,
        "selected_size_by_method": {
            method: {
                "mean": _round(float(np.mean(sizes)), 2) if sizes else None,
                "min": min(sizes) if sizes else None,
                "max": max(sizes) if sizes else None,
            }
            for method, sizes in stability_sizes.items()
        },
        "stability_details": stability_details,
        "pairwise_subject_mae_delta": pairwise,
        "procedure_comparison": procedure_comparison,
        "prior_panel_comparison_note": (
            "original_GP is a prior panel chosen on this same cohort. Its conditional repeated-CV score "
            "is optimistically biased, so original-vs-nested differences cannot establish that the prior "
            "panel is better. Use procedure_comparison for the fair nested-procedure ranking."
        ),
        "subgroup_diagnostics": {"original_GP_per_subject": original_subgroups},
    }


def evaluate_fully_nested_conformal_90(
    X_all: pd.DataFrame,
    y: pd.Series,
    *,
    panel_mode: str = "lasso_stability",
    n_boot: int = 50,
    coverage: float = 0.90,
) -> dict:
    """Fully nested symmetric conformal evaluation, including panel re-selection.

    Conditional calibration is provided by ``training.train.nested_conformal_90``.
    Here, both outer-fold panel choice and inner-calibration panel choice are
    repeated from scratch inside the corresponding training data.  Only absolute
    residuals from inner held-out predictions are used for each outer fold's
    conformal quantile.  No outer test row influences anything.
    """
    X_all = X_all.reset_index(drop=True).astype(float)
    y = pd.Series(np.asarray(y, dtype=float)).reset_index(drop=True)
    outer = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    covered: list[bool] = []
    widths: list[float] = []
    per_fold: list[dict] = []

    for fold_index, (train_idx, test_idx) in enumerate(outer.split(X_all), 1):
        X_train = X_all.iloc[train_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        X_test = X_all.iloc[test_idx].reset_index(drop=True)
        actual = y.iloc[test_idx].to_numpy(dtype=float)
        print(f"[fully-nested conformal] fold {fold_index}/{N_SPLITS * N_REPEATS}", flush=True)

        if panel_mode == "original":
            keys_outer = list(ORIGINAL_KEYS)
        else:
            keys_outer, _ = select_panel(panel_mode, X_train, y_train, n_boot=n_boot, seed=RANDOM_STATE + fold_index)

        inner = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=INNER_RANDOM_STATE)
        inner_residuals: list[float] = []
        for inner_train_idx, inner_test_idx in inner.split(X_train):
            X_inner_train = X_train.iloc[inner_train_idx].reset_index(drop=True)
            y_inner_train = y_train.iloc[inner_train_idx].reset_index(drop=True)
            X_inner_test = X_train.iloc[inner_test_idx].reset_index(drop=True)
            inner_actual = y_train.iloc[inner_test_idx].to_numpy(dtype=float)
            if panel_mode == "original":
                keys_inner = list(ORIGINAL_KEYS)
            else:
                keys_inner, _ = select_panel(
                    panel_mode,
                    X_inner_train,
                    y_inner_train,
                    n_boot=n_boot,
                    seed=RANDOM_STATE + fold_index * 100 + len(inner_residuals),
                )
            fitted = make_gp(len(keys_inner)).fit(X_inner_train[keys_inner], y_inner_train)
            inner_pred = np.asarray(fitted.predict(X_inner_test[keys_inner])).ravel()
            inner_residuals.extend(np.abs(inner_actual - inner_pred).tolist())

        q = conformal_quantile(np.asarray(inner_residuals), coverage)
        fitted = make_gp(len(keys_outer)).fit(X_train[keys_outer], y_train)
        pred = np.asarray(fitted.predict(X_test[keys_outer])).ravel()
        error = np.abs(actual - pred)
        covered.extend((error <= q).tolist())
        widths.extend([2.0 * q] * len(test_idx))
        per_fold.append(
            {
                "fold": fold_index,
                "n_features": len(keys_outer),
                "selected_keys": keys_outer,
                "q": _round(q),
                "coverage": _round(float(np.mean(error <= q))),
                "width": _round(2.0 * q),
                "n_calibration": len(inner_residuals),
            }
        )

    return {
        "panel_mode": panel_mode,
        "coverage_target": coverage,
        "nested_coverage": _round(float(np.mean(covered)), 3),
        "nested_mean_width": _round(float(np.mean(widths)), 3),
        "nested_n": len(covered),
        "n_bootstrap_per_selection": n_boot,
        "per_fold": per_fold,
        "method": "fully nested symmetric conformal; per-outer-fold panel selection + inner KFold calibration + inner panel selection",
        "scope": "internal repeated-CV diagnostic; no independent external coverage guarantee",
    }


def write_report(path: Path, report: dict) -> None:
    """Render complete scenario, stability, uncertainty and negative-result report."""
    nested = report["nested_audit"]
    metrics = nested["metrics"]
    original = metrics.get("original_GP", {})
    lines = [
        "# 论文级特征选择与模型比较（Feature-selection audit）",
        "",
        f"> 生成时间：{report['created_at']}",
        "> 本报告只使用单中心 n=125 训练队列；**无独立外部验证**；不用于诊断、治疗或临床决策。",
        "",
        "## 1. 固定协议",
        "",
        f"- 候选：{len(CANDIDATES)} 个实验室指标（不含年龄、性别、编号）；不做删样、不做插补、不做 outlier removal。",
        f"- 外层验证：RepeatedKFold {N_SPLITS}×{N_REPEATS}，seed={RANDOM_STATE}；每个场景共享同一批外层折。",
        f"- Scenario set：`{report['protocol'].get('scenario_set', 'full')}`；实际 scenario count={len(nested['scenario_order'])}；`core` 不等于完整 `full` 22 scenario。",
        f"- 内层调参/选择：每个外层训练折内独立运行；内层 KFold={INNER_SPLITS}，seed={INNER_RANDOM_STATE}。",
        "- 折内流程：scaling → (可选 correlation pruning) → bootstrap stability selection → model/hyperparameter tuning → scoring；外层 test 不参与任何 fit。",
        "- GP：StandardScaler + GaussianProcessRegressor；初始 ConstantKernel(10) * RBF(1) + WhiteKernel(5)，normalize_y=True；每折优化核超参数；n_restarts_optimizer=0；无随机种子搜索。",
        "- 非 GP：Ridge / ElasticNet / SVR / GBR-Huber（GradientBoostingRegressor loss='huber'）/ RandomForest / ExtraTrees；均只在 outer-train 内调参。",
        "- 评分：neg_mean_absolute_error；固定 seed；不用外层测试调参。",
        f"- Stability：nested-boot={report['protocol']['n_bootstrap_nested_per_fold']}；final-boot={report['protocol']['n_bootstrap_final']}；threshold={THRESHOLD}；MIN={MIN_FEATURES}；MAX={MAX_FEATURES}；硬上限={HARD_MAX_FEATURES}；correlation prune |r|>{CORRELATION_THRESHOLD}。",
        "- 排序/tie：频率降序 → canonical 顺序 → key；不足 min 从剩余高频补足；超过 max 截断；输出恢复 canonical 顺序。",
        "- Panel choice rule：候选生产场景中 MAE 改善 ≥ 0.5 岁、R² 不下降、paired per-subject MAE-delta 95% CI 上界 < 0；否则保留 original。",
        "",
        "## 2. 全量数据 Schema 与可重复性",
        "",
        f"- n_samples={report['n_samples']}；n_candidates={report['n_candidates']}；所有特征完整性、单位、门控、边界、标签、分组见 `artifacts/feature_schema.json`。",
        "- 全量数据稳定性仅用于报告/可复现；全量数据选择不用于虚假宣称独立验证；最终生产 panel 选择受上述 nested-CV rule 约束。",
        "",
        "## 3. 全部候选的 Lasso 选择频率（全量数据；前列不是 test-tuned）",
        "",
        "| 特征 | key | 入选频率 |",
        "|---|---|---:|",
    ]
    for key, freq in report["stability"]["frequency"].items():
        lines.append(f"| {KEY_TO_EN.get(key, key)} | `{key}` | {float(freq):.3f} |")
    lines += [
        "",
        "## 4. 嵌套验证：所有场景",
        "",
        "指标 pooled = repeated-CV 每条重复预测；subject = 每名受试者先对重复预测取均值；CI = per-subject bootstrap；paired = vs original_GP。R² 不应超过 1；空值表示不可估计。",
        "",
        "| 场景 | 模型 | panel source | MAE | MAE 95% CI | R² | per-subject MAE | RMSE | n_features | paired improvement | paired Δ CI | fold MAE mean ± sd |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in nested["scenario_order"]:
        metric = metrics[name]
        ci = metric.get("subject_mae_95ci") or [None, None]
        # `paired_mae_delta_95ci` is delta (candidate worse positive); report
        # improvement CI in the table.
        improvement_ci = metric.get("paired_mae_improvement_95ci") or [None, None]
        lines.append(
            f"| `{name}` | {metric['model']} | {metric['panel_source']} | "
            f"{metric.get('mae')} | {ci[0]}–{ci[1]} | {metric.get('r2')} | {metric.get('subject_mae')} | "
            f"{metric.get('rmse')} | {metric.get('n_features')} | {metric.get('mae_improvement_vs_original')} | "
            f"{improvement_ci[0]}–{improvement_ci[1]} | {metric.get('fold_mae_mean')} ± {metric.get('fold_mae_sd')} |"
        )
    lines += ["", "### Conditional original vs fully nested", ""]
    conditional = metrics.get("original_GP", {})
    fully_nested_candidates = [name for name in metrics if name.startswith("nested_") and name.endswith("_GP")]
    lines.append(
        f"- **Conditional original_GP**（panel 已指定；仍在每个 outer-train 内做 GP 超参数调整）："
        f"MAE={conditional.get('mae')}，R²={conditional.get('r2')}，subject MAE={conditional.get('subject_mae')}。"
    )
    for name in fully_nested_candidates:
        metric = metrics[name]
        lines.append(
            f"- **Fully nested `{name}`**（每折重新选择 + 调参）：MAE={metric.get('mae')}，"
            f"R²={metric.get('r2')}，subject MAE={metric.get('subject_mae')}，ΔMAE vs original={metric.get('mae_delta_vs_original')}。"
        )
    lines += [
        "",
        "> **偏差说明**：original panel 是在同一队列上先前选出的，其 conditional 分数偏乐观；"
        "original vs nested 的差值不能证明 original 更优。下面的程序级比较才是可公平解释的部分。",
        "",
        "### 程序级公平比较（fully nested procedures）",
        "",
    ]
    procedure = nested.get("procedure_comparison") or {}
    if procedure.get("available"):
        lines += [
            f"- 准则：{procedure['criterion']}。",
            f"- Point-estimate leader：`{procedure['point_estimate_leader']}`；"
            f"与其 paired 95% CI 不可区分的程序：{procedure['not_distinguishable_from_leader'] or 'none'}。",
            f"- **Recommended procedure**：`{procedure['recommended_procedure']}`；"
            f"per-subject MAE={procedure['recommended_subject_mae']}，pooled MAE={procedure['recommended_mae']}。",
            "",
            "| procedure | k | MAE | R² | per-subject MAE |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in procedure["ranked_by_subject_mae"]:
            lines.append(
                f"| `{row['name']}` | {row['n_features']} | {row['mae']} | {row['r2']} | {row['subject_mae']} |"
            )
        lines += [
            "",
            "> 程序级比较仍是内部 repeated-CV，不是外部验证；推荐程序不等于已证明临床更优。",
            "",
        ]
    else:
        lines += ["程序级比较不可用（场景不足）。", ""]
    lines += [
        "## 5. Fold-local panel stability",
        "",
        "| method | chosen-panel frequency per outer fold | size mean (min–max) |",
        "|---|---:|---:|",
    ]
    # Render per-method feature tables, sorted by observed frequency.  Keep all
    # 41 rows per method in machine-readable JSON; show the complete table for
    # Lasso and explicitly mark unselected zero-frequency candidates.
    for method in STABILITY_METHODS:
        freq = nested.get("stability_frequency_by_method", {}).get(method, {})
        size = nested.get("selected_size_by_method", {}).get(method, {})
        lines += [
            f"### {method}",
            "",
            f"Panel size mean={size.get('mean')}; min={size.get('min')}; max={size.get('max')}.",
            "",
            "| feature | key | frequency |",
            "|---|---|---:|",
        ]
        for key, value in sorted(freq.items(), key=lambda item: (-float(item[1] or 0), item[0])):
            lines.append(f"| {KEY_TO_EN.get(key, key)} | `{key}` | {value if value is not None else '—'} |")
        lines.append("")
    lines += [
        "## 6. Per-fold results",
        "",
        "完整每折 selected keys、MAE/RMSE/R²/bias、内层 best params、GP fitted kernel、per-subject/conditional diagnostics 见 `artifacts/feature_selection.json`。下表列出 original_GP 与主要 nested scenario。",
        "",
    ]
    for name in ("original_GP", "nested_Lasso_stability_GP", "nested_ElasticNet_stability_GP", "nested_correlation_pruned_Lasso_stability_GP"):
        if name not in metrics:
            continue
        lines += [f"### {name}", "", "| repeat | fold | MAE | RMSE | R² | n_features |", "|---:|---:|---:|---:|---:|---:|"]
        for row in metrics[name]["per_fold"]:
            lines.append(
                f"| {row['repeat']} | {row['fold_in_repeat']} | {row['mae']} | {row['rmse']} | {row['r2']} | {row['n_features']} |"
            )
        lines.append("")
    lines += [
        "## 7. Conformal comparison",
        "",
    ]
    conformal = report.get("conformal_comparison")
    if conformal:
        lines += [
            "| evaluation | coverage target | observed coverage | width | n |",
            "|---|---:|---:|---:|---:|",
            f"| conditional original + nested calibration | 0.90 | {conformal['conditional_nested_coverage_90']} | {conformal['conditional_nested_mean_width_90']} | {conformal['conditional_nested_n']} |",
            f"| fully nested panel + calibration + model | 0.90 | {conformal['fully_nested_coverage_90']} | {conformal['fully_nested_mean_width_90']} | {conformal['fully_nested_n']} |",
            "",
            conformal.get("scope", ""),
        ]
    else:
        lines.append("Conformal comparison not run.")
    lines += [
        "",
        "## 8. Subgroup diagnostics (original_GP; per-subject repeated-CV aggregate)",
        "",
    ]
    diagnostics = nested.get("subgroup_diagnostics", {}).get("original_GP_per_subject", {})
    for group, rows in diagnostics.items():
        lines += [f"### {group}", "", "| level | n | MAE | RMSE | R² | bias |", "|---|---:|---:|---:|---:|---:|"]
        for row in rows:
            lines.append(
                f"| {row['level']} | {row.get('n_oof')} | {row.get('mae')} | {row.get('rmse')} | {row.get('r2')} | {row.get('bias')} |"
            )
        lines.append("")
    lines += [
        "## 9. Negative results",
        "",
    ]
    if original:
        original_mae = float(original.get("mae") or float("inf"))
        worse = [name for name in nested["scenario_order"] if name != "original_GP" and float(metrics[name].get("mae") or float("inf")) > original_mae]
        better_point_estimate = [name for name in nested["scenario_order"] if name != "original_GP" and float(metrics[name].get("mae") or float("inf")) < original_mae]
        lines += [
            f"- Original_GP MAE={original.get('mae')}，R²={original.get('r2')}；better raw point estimate scenarios={', '.join(better_point_estimate) or 'none'}。",
            f"- Worse-MAE scenarios={', '.join(worse) or 'none'}。若 raw point estimate更好但未满足 paired + R² + improvement rule，不能宣称可信提升。",
            "- all41_GP、GP_FIXED、GP_ARD、其他模型、stability panels 的负结果全部保留；没有因 test score 删除候选或改 seed。",
            "- 未见结果不等于无预测价值；小样本、单中心、横断面和先前探索性分析限制可推断性。",
        ]
    lines += [
        "",
        "## 10. 决策",
        "",
        "**" + ("保留原面板" if report["decision"] == "retain_original_panel" else "采用新面板") + f"（{report['decision']}）**",
        "",
        report["reason"],
        "",
        "选中面板：",
        "",
        ", ".join(f"`{key}`" for key in report["selected_features"]),
        "",
    ]
    adoption = report.get("adoption")
    if adoption:
        lines += [
            "## 11. 采纳记录（Method B）",
            "",
            f"- 采纳时间：{adoption.get('adopted_at')}",
            f"- 采纳程序：`{adoption.get('procedure')}`（panel source `{adoption.get('panel_source')}`）",
            f"- 最终 k={adoption.get('n_features')}；全量 bootstrap={adoption.get('n_bootstrap')}",
            f"- 依据：{adoption.get('basis')}",
            f"- 偏差说明：{adoption.get('prior_comparison_bias')}",
            f"- 外部验证：{adoption.get('external_validation')}",
            f"- 该程序的 nested 估计：MAE={adoption.get('nested_estimate_of_adopted_procedure', {}).get('mae')}，"
            f"per-subject MAE={adoption.get('nested_estimate_of_adopted_procedure', {}).get('subject_mae')}",
            "",
            "最终面板：",
            "",
            ", ".join(f"`{key}`" for key in report["selected_features"]),
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--docs", type=Path, default=ROOT / "docs")
    parser.add_argument("--boot", type=int, default=300)
    parser.add_argument("--nested-boot", type=int, default=100)
    parser.add_argument("--scenario-set", choices=["full", "core", "minimal"], default="full")
    parser.add_argument("--skip-conformal", action="store_true")
    parser.add_argument(
        "--adopt-procedure",
        action="store_true",
        help=(
            "Adopt the procedure recommended by the existing procedure-level comparison, "
            "refit its panel on all training data, and write selected_features.json. "
            "This is a research deployment decision, not proof the prior panel is worse."
        ),
    )
    args = parser.parse_args()

    df, y, _ = load_dataset(args.data)
    X = df[CANDIDATES].astype(float).reset_index(drop=True)
    y = y.reset_index(drop=True)
    subgroup_frame = df[["subject_id", "age", "sex"]].reset_index(drop=True)

    if args.adopt_procedure:
        report_path = args.artifacts / "feature_selection.json"
        if not report_path.exists():
            raise SystemExit("Run a nested audit before adopting a procedure.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        procedure = (report.get("nested_audit") or {}).get("procedure_comparison") or {}
        recommended = procedure.get("recommended_procedure")
        if not recommended:
            raise SystemExit("No recommended procedure in the existing audit.")
        scenario = next((item for item in SCENARIOS if item["name"] == recommended), None)
        if scenario is None or scenario["model"] != "GP":
            raise SystemExit(
                f"Recommended procedure {recommended!r} is not a deployable isotropic-GP procedure."
            )
        method = scenario["panel"]
        keys, details = select_panel(method, X, y, n_boot=args.boot, seed=RANDOM_STATE)
        if not keys or len(keys) > HARD_MAX_FEATURES:
            raise SystemExit(f"Adopted procedure produced an invalid panel of size {len(keys)}.")
        adopted_at = datetime.now(UTC).isoformat(timespec="seconds")
        report["decision"] = "adopt_fully_nested_panel"
        report["selected_features"] = keys
        report["adoption"] = {
            "adopted_at": adopted_at,
            "procedure": recommended,
            "panel_source": method,
            "n_features": len(keys),
            "n_bootstrap": args.boot,
            "selection_alpha": _round(details.get("alpha")),
            "selection_frequency": {
                key: (details.get("frequency") or {}).get(key) for key in keys
            },
            "basis": (
                "User explicitly requested Method B after the procedure-level comparison. "
                "The recommended procedure is the pre-specified per-subject MAE + parsimony choice; "
                "it is the best reproducible selection procedure among those compared, not a proof "
                "of clinical superiority."
            ),
            "prior_comparison_bias": (
                "The original panel was chosen on this same cohort, so its conditional score is "
                "optimistically biased. Adopting a nested procedure does not prove the prior panel is worse."
            ),
            "external_validation": "none",
            "nested_estimate_of_adopted_procedure": {
                "mae": procedure.get("recommended_mae"),
                "subject_mae": procedure.get("recommended_subject_mae"),
            },
            "caveats": [
                "No independent external validation.",
                "The nested estimate is an internal repeated-CV estimate, not a guarantee for future individuals or centres.",
                "The final full-data panel and its conditional score are still optimistic; do not quote the prior 5.5 as a fair comparison.",
            ],
        }
        report["reason"] = (
            f"用户明确要求采用 Method B：以程序级比较推荐程序 `{recommended}` 的全量重选 panel 作为生产面板。"
            "该决定遵循预先声明的 per-subject MAE + parsimony 规则，不代表 prior original panel 已被证明更差；"
            "无外部验证；采纳程序的 nested 估计仍需与最终全量 conditional 指标分开报告。"
        )
        (args.artifacts / "feature_selection.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        (args.artifacts / "selected_features.json").write_text(
            json.dumps(
                {"selected_features": keys, "decision": report["decision"], "generated_at": adopted_at},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        args.docs.mkdir(parents=True, exist_ok=True)
        write_report(args.docs / "FEATURE_SELECTION.md", report)
        print(
            json.dumps(
                {
                    "decision": report["decision"],
                    "procedure": recommended,
                    "selected": keys,
                    "n_features": len(keys),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    scenario_count = {
        "full": len(SCENARIOS),
        "core": len(CORE_SCENARIO_NAMES),
        "minimal": len(MINIMAL_SCENARIO_NAMES),
    }[args.scenario_set]
    print(
        f"nested comparison: n={len(df)} candidates={X.shape[1]} "
        f"scenarios={scenario_count} scenario_set={args.scenario_set}",
        flush=True,
    )
    nested = nested_compare(
        X,
        y,
        n_boot=args.nested_boot,
        subgroup_frame=subgroup_frame,
        scenario_set=args.scenario_set,
    )
    metrics = nested["metrics"]

    print("full-data stability + schema report ...", flush=True)
    stability = lasso_stability(X, y, n_boot=args.boot, seed=RANDOM_STATE)
    full_elasticnet = elasticnet_stability(X, y, n_boot=args.boot, seed=RANDOM_STATE)
    full_corr = correlation_pruned_stability(X, y, n_boot=args.boot, seed=RANDOM_STATE, base="lasso")
    full_corr_en = correlation_pruned_stability(X, y, n_boot=args.boot, seed=RANDOM_STATE, base="elasticnet")

    conformal_comparison = None
    if not args.skip_conformal:
        print("conditional + fully nested conformal evaluation ...", flush=True)
        from training.train import make_model, nested_conformal_90

        X_original = X[ORIGINAL_KEYS]
        conditional_model = make_model(len(ORIGINAL_KEYS))
        cond_cov, cond_width, cond_n = nested_conformal_90(X_original, y, conditional_model)
        full_nested = evaluate_fully_nested_conformal_90(
            X,
            y,
            panel_mode="lasso_stability",
            n_boot=max(20, args.nested_boot // 2),
            coverage=0.90,
        )
        conformal_comparison = {
            "conditional_nested_coverage_90": cond_cov,
            "conditional_nested_mean_width_90": cond_width,
            "conditional_nested_n": cond_n,
            "conditional_scope": "outer test + inner calibration; original panel and model pre-specified; panel not re-selected",
            "fully_nested_coverage_90": full_nested["nested_coverage"],
            "fully_nested_mean_width_90": full_nested["nested_mean_width"],
            "fully_nested_n": full_nested["nested_n"],
            "fully_nested_per_fold": full_nested["per_fold"],
            "fully_nested_details": full_nested,
            "scope": "internal repeated-CV conformal diagnostics; conditional vs fully nested; no independent external coverage claim",
        }

    # Apply conservative production decision.  No model other than the deployed
    # isotropic GP, no panel with >14 features, and no scenario with a weak
    # result can slip into production without meeting every requirement.
    original_metrics = metrics["original_GP"]
    eligible = []
    for name in ADOPTION_CANDIDATES:
        if name not in metrics:
            continue
        candidate = metrics[name]
        n_features = int(round(float(candidate.get("n_features") or 0)))
        paired_ci = candidate.get("paired_mae_delta_95ci") or [None, None]
        paired_improvement_ci = candidate.get("paired_mae_improvement_95ci") or [None, None]
        mae_improved = float(candidate.get("mae") or float("inf")) <= float(original_metrics["mae"] or float("inf")) - MAE_IMPROVEMENT_REQUIRED
        r2_ok = float(candidate.get("r2") or float("-inf")) >= float(original_metrics["r2"] or float("-inf")) + R2_TOLERANCE
        subject_not_worse = float(candidate.get("subject_mae") or float("inf")) <= float(original_metrics["subject_mae"] or float("inf"))
        paired_supported = paired_ci[1] is not None and paired_ci[1] < 0
        k_ok = 1 <= n_features <= min(HARD_MAX_FEATURES, len(CANDIDATES))
        # `paired_improvement_95ci` is generated for reporting; `paired_supported`
        # above tests the equivalent lower-improvement bound > 0.
        _ = paired_improvement_ci
        eligible.append(
            {
                "name": name,
                "meets_rule": name == "original_GP" or (mae_improved and r2_ok and subject_not_worse and paired_supported and k_ok),
                "mae_improved": mae_improved,
                "r2_ok": r2_ok,
                "subject_not_worse": subject_not_worse,
                "paired_supported": paired_supported,
                "k_ok": k_ok,
            }
        )

    chosen_name = "original_GP"
    for item in eligible:
        if item["name"] == "original_GP":
            continue
        if item["meets_rule"] and float(metrics[item["name"]]["mae"]) < float(metrics[chosen_name]["mae"]):
            chosen_name = item["name"]
    retain_original = chosen_name == "original_GP"
    decision = "retain_original_panel" if retain_original else "adopt_fully_nested_panel"

    if retain_original:
        selected = list(ORIGINAL_KEYS)
        reason = (
            "在预先指定的 prior-comparison 规则下，没有 nested-CV scenario 同时满足：MAE 改善 ≥ 0.5 岁、"
            "R² 不下降、per-subject MAE 不变差、paired per-subject 95% CI 支持改善，"
            "且 k≤14。因此保留 original panel。偏差说明：original panel 是在同一队列上先前选出的，"
            "其 conditional 分数偏乐观，该比较不能证明 original 更优；fully nested 程序之间的公平比较见 "
            "procedure_comparison。仍为内部 repeated-CV，不是外部验证。"
        )
    else:
        scenario = chosen_name
        method = metrics[scenario]["panel_source"]
        # If adopted, re-run selection on all data with the same fold-local
        # method protocol, then freeze it before production fitting.
        selected, _ = select_panel(method, X, y, n_boot=args.nested_boot, seed=RANDOM_STATE)
        reason = (
            f"Scenario `{scenario}` met the pre-specified nested-CV improvement rule; "
            f"panel re-fitted on all training data with method `{method}` after model-choice comparison. "
            "The scenario estimate, rather than a fresh test-set score, remains the relevant honest comparison."
        )

    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_samples": int(len(df)),
        "n_candidates": len(CANDIDATES),
        "candidate_keys": CANDIDATES,
        "candidate_schema_file": "artifacts/feature_schema.json",
        "method": "fully nested bootstrap stability + model + hyperparameter comparison; Lasso / ElasticNet / correlation-pruned stability; scaling inside folds",
        "protocol": {
            "n_splits": N_SPLITS,
            "n_repeats": N_REPEATS,
            "random_state": RANDOM_STATE,
            "inner_splits": INNER_SPLITS,
            "inner_random_state": INNER_RANDOM_STATE,
            "n_bootstrap_final": args.boot,
            "n_bootstrap_nested_per_fold": args.nested_boot,
            "scenario_set": args.scenario_set,
            "scenario_count": len(nested["scenario_order"]),
            "threshold": THRESHOLD,
            "min_features": MIN_FEATURES,
            "max_features": MAX_FEATURES,
            "hard_max_features": HARD_MAX_FEATURES,
            "correlation_threshold": CORRELATION_THRESHOLD,
            "mae_improvement_required": MAE_IMPROVEMENT_REQUIRED,
            "r2_tolerance": R2_TOLERANCE,
            "tie_rules": "frequency desc; canonical order; key; min fill; max truncate; output canonical order",
            "hyperparameter_scoring": "neg_mean_absolute_error",
            "random_state_search": False,
            "test_set_tuning": False,
            "calibration": "inner KFold absolute-residual conformal quantile; outer test untouched",
        },
        "stability": {
            "alpha": stability["alpha"],
            "frequency": stability["frequency"],
            "top_panel": stability["selected"],
            "n_bootstrap_hitting_max_iter": stability["n_bootstrap_hitting_max_iter"],
            "n_bootstrap_convergence_warnings": stability["n_bootstrap_convergence_warnings"],
            "n_lasso_cv_convergence_warnings": stability["n_lasso_cv_convergence_warnings"],
            "full_data_elasticnet": {
                "alpha": full_elasticnet["alpha"],
                "l1_ratio": full_elasticnet["l1_ratio"],
                "frequency": full_elasticnet["frequency"],
            },
            "full_data_correlation_pruned_lasso": {
                key: value
                for key, value in full_corr.items()
                if key in {"frequency", "pool_after_correlation_pruning", "n_pool", "n_pruned"}
            },
            "full_data_correlation_pruned_elasticnet": {
                key: value
                for key, value in full_corr_en.items()
                if key in {"frequency", "pool_after_correlation_pruning", "n_pool", "n_pruned"}
            },
        },
        "nested_audit": nested,
        "conformal_comparison": conformal_comparison,
        "conditional_vs_nested": {
            "conditional_original_GP": metrics["original_GP"],
            "fully_nested_scenarios": {
                name: {key: value for key, value in metric.items() if key != "per_fold"}
                for name, metric in metrics.items()
                if name.startswith("nested_")
            },
            "conditional_conformal_90": (
                {
                    "nested_coverage_90": conformal_comparison["conditional_nested_coverage_90"],
                    "nested_mean_width_90": conformal_comparison["conditional_nested_mean_width_90"],
                    "nested_n": conformal_comparison["conditional_nested_n"],
                }
                if conformal_comparison
                else None
            ),
            "fully_nested_conformal_90": conformal_comparison,
        },
        "negative_results": {
            "scenarios_not_beating_original_mae": [
                name
                for name in metrics
                if name != "original_GP" and float(metrics[name].get("mae") or float("inf")) > float(original_metrics["mae"] or float("inf"))
            ],
            "scenarios_without_supported_paired_improvement": [
                name
                for name in metrics
                if name != "original_GP" and not _paired_supported(metrics[name])
            ],
            "external_validation": "none",
            "clinical_validation": "none",
            "failed_or_rejected_models_retained": True,
        },
        "eligibility_checks": eligible,
        "decision": decision,
        "reason": reason,
        "selected_features": selected,
    }

    args.artifacts.mkdir(parents=True, exist_ok=True)
    (args.artifacts / "feature_selection.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    (args.artifacts / "selected_features.json").write_text(
        json.dumps(
            {"selected_features": selected, "decision": decision, "generated_at": report["created_at"]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    args.docs.mkdir(parents=True, exist_ok=True)
    write_report(args.docs / "FEATURE_SELECTION.md", report)
    print(json.dumps({"decision": decision, "selected": selected, "scenario_count": len(metrics)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
