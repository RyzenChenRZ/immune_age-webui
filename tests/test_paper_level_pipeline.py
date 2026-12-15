from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.shapley import ExactShapleyExplainer
from training.calibration import conformal_quantile
from training.features import FEATURE_SPECS, GROUPS, PANEL_KEYS, RAW_TO_KEY
from training.select_features import (
    CANDIDATES,
    choose_panel,
    choose_panel_pfer,
    choose_procedure,
    correlation_prune,
    select_panel,
)
from training.train import (
    build_demo,
    build_explanation,
    build_feature_metadata,
    make_model,
    selected_keys,
)

REQUIRED_SCHEMA_FIELDS = {
    "key",
    "label_zh",
    "label_en",
    "unit",
    "group",
    "hard_min",
    "hard_max",
    "allow_zero",
    "step",
    "gating",
}


def test_complete_41_feature_candidate_schema() -> None:
    keys = list(RAW_TO_KEY.values())
    assert len(keys) == 41
    assert len(set(keys)) == 41
    assert set(FEATURE_SPECS) == set(keys)
    assert CANDIDATES == keys
    for key in keys:
        spec = FEATURE_SPECS[key]
        assert REQUIRED_SCHEMA_FIELDS <= set(spec), key
        assert spec["key"] == key
        assert spec["label_zh"].strip()
        assert spec["label_en"].strip()
        assert spec["unit"] in {"%", "cells/µL"}
        assert spec["group"] in GROUPS
        assert float(spec["hard_min"]) <= float(spec["hard_max"])
        assert float(spec["step"]) > 0
        assert isinstance(spec["allow_zero"], bool)
        assert spec["gating"].strip()
    assert len({FEATURE_SPECS[key]["label_zh"] for key in keys}) == len(keys)
    assert len({FEATURE_SPECS[key]["label_en"] for key in keys}) == len(keys)
    assert set(PANEL_KEYS) <= set(keys)


@pytest.mark.skipif(not Path("data/immune_age_deidentified.csv").exists(), reason="local-only cohort not shipped")
def test_deidentified_cohort_stays_inside_hard_bounds_when_available() -> None:
    data = pd.read_csv("data/immune_age_deidentified.csv")
    assert len(data) == 125
    for key in CANDIDATES:
        spec = FEATURE_SPECS[key]
        values = data[key].to_numpy(dtype=float)
        assert np.isfinite(values).all()
        assert values.min() >= float(spec["hard_min"]), key
        assert values.max() <= float(spec["hard_max"]), key


def test_choose_panel_threshold_size_tie_rules_and_negative_results() -> None:
    n = len(CANDIDATES)
    zeros = np.zeros(n)
    # Equal zero frequencies are filled in canonical order rather than by an
    # unstable quicksort order; output is restored to canonical order.
    chosen = choose_panel(zeros, min_features=5, max_features=12)
    assert chosen == sorted(CANDIDATES[:5], key=CANDIDATES.index)

    freq = np.zeros(n)
    freq[0] = 0.9
    freq[1] = 0.9
    assert choose_panel(freq, min_features=1, max_features=1, threshold=0.7) == [CANDIDATES[0]]

    freq = np.zeros(n)
    freq[2] = 0.95
    freq[3] = 0.95
    chosen = choose_panel(freq, min_features=1, max_features=1, threshold=0.7)
    assert chosen == [CANDIDATES[2]]

    freq = np.full(n, 0.99)
    chosen = choose_panel(freq, min_features=5, max_features=12)
    assert len(chosen) == 12
    assert len(set(chosen)) == 12
    assert chosen == sorted(chosen, key=CANDIDATES.index)

    chosen = choose_panel(freq, min_features=5, max_features=12, threshold=1.0)
    assert len(chosen) == 5  # no strong hits falls back to min, never silently empty


def test_minimal_scenario_set_is_explicit_subset() -> None:
    from training.select_features import CORE_SCENARIO_NAMES, MINIMAL_SCENARIO_NAMES, SCENARIOS

    names = {scenario["name"] for scenario in SCENARIOS}
    assert MINIMAL_SCENARIO_NAMES == {"baseline_mean", "original_GP", "nested_Lasso_stability_GP"}
    assert MINIMAL_SCENARIO_NAMES <= CORE_SCENARIO_NAMES <= names


def test_choose_panel_min_fallback_is_min_not_hardcoded_ten() -> None:
    n = len(CANDIDATES)
    chosen = choose_panel(np.zeros(n), min_features=3, max_features=8, threshold=0.99)
    assert len(chosen) == 3


def test_pfer_stability_bound_truncation_and_fallback() -> None:
    n = len(CANDIDATES)
    keys, details = choose_panel_pfer(np.ones(n), threshold=0.7, pfer_target=2.0)
    assert len(keys) == details["q_max"] == 5
    assert details["truncated_to_q_max"] is True
    assert details["pfer_bound"] == pytest.approx(25 / (0.4 * n), abs=1e-3)
    assert details["pfer_control_maintained"] is True
    assert keys == CANDIDATES[:5]

    keys, details = choose_panel_pfer(np.zeros(n), threshold=0.7, pfer_target=2.0)
    assert keys == [CANDIDATES[0]]
    assert details["fallback_top1"] is True
    assert details["pfer_bound"] is None
    assert details["pfer_control_maintained"] is False

    scores = np.zeros(n)
    scores[3] = 0.9
    scores[7] = 0.8
    keys, details = choose_panel_pfer(scores, threshold=0.7, pfer_target=2.0)
    assert keys == [CANDIDATES[3], CANDIDATES[7]]
    assert details["n_above_threshold"] == 2
    assert details["pfer_control_maintained"] is True


def test_procedure_comparison_uses_paired_ci_then_parsimony() -> None:
    metrics = {
        "A": {"subject_mae": 5.0, "mae": 5.5, "r2": 0.5, "n_features": 10},
        "B": {"subject_mae": 5.1, "mae": 5.6, "r2": 0.49, "n_features": 6},
        "C": {"subject_mae": 6.0, "mae": 6.5, "r2": 0.3, "n_features": 5},
    }
    pairwise = {
        "A|B": {"delta_95ci": [-0.5, 0.7]},  # indistinguishable -> parsimony picks B
        "A|C": {"delta_95ci": [0.2, 1.8]},  # C significantly worse
    }
    result = choose_procedure(metrics, pairwise, procedure_names=("A", "B", "C"))
    assert result["point_estimate_leader"] == "A"
    assert result["not_distinguishable_from_leader"] == ["B"]
    assert result["recommended_procedure"] == "B"

    metrics["B"]["subject_mae"] = 4.9
    pairwise["A|B"] = {"delta_95ci": [-1.0, -0.1]}  # B significantly better and now leads
    result = choose_procedure(metrics, pairwise, procedure_names=("A", "B", "C"))
    assert result["point_estimate_leader"] == "B"
    assert result["recommended_procedure"] == "B"


def test_correlation_prune_uses_training_data_and_breaks_duplicate_ties() -> None:
    rng = np.random.default_rng(42)
    base = rng.normal(size=80)
    X = pd.DataFrame({"a": base, "b": base.copy(), "c": rng.normal(size=80)})
    y = pd.Series(base + rng.normal(scale=0.1, size=80))
    pool = correlation_prune(X, y, threshold=0.85)
    assert "a" in pool and "c" in pool
    assert not ("a" in pool and "b" in pool)

    X_before = X.copy(deep=True)
    y_before = y.copy(deep=True)
    correlation_prune(X, y)
    pd.testing.assert_frame_equal(X, X_before)
    pd.testing.assert_series_equal(y, y_before)


def test_selection_only_receives_training_fold_and_is_deterministic() -> None:
    n = len(CANDIDATES)
    X_train = pd.DataFrame(np.random.default_rng(42).random((30, n)), columns=CANDIDATES)
    y_train = pd.Series(np.random.default_rng(43).random(30))
    keys1, _ = select_panel("lasso_stability", X_train, y_train, n_boot=10, seed=42)
    keys2, _ = select_panel("lasso_stability", X_train, y_train, n_boot=10, seed=42)
    assert keys1 == keys2
    assert keys1
    assert len(keys1) <= 14
    assert set(keys1) <= set(CANDIDATES)


def test_shared_lasso_result_matches_independent_selection() -> None:
    from training.select_features import lasso_stability

    X = pd.DataFrame(np.random.default_rng(42).random((30, len(CANDIDATES))), columns=CANDIDATES)
    y = pd.Series(np.random.default_rng(43).normal(size=30))
    keys_adhoc, _ = select_panel("lasso_stability", X, y, n_boot=5, seed=42)
    keys_pfer, _ = select_panel("lasso_stability_pfer", X, y, n_boot=5, seed=42)
    shared = lasso_stability(X, y, n_boot=5, seed=42)
    shared_adhoc, _ = select_panel("lasso_stability", X, y, n_boot=5, seed=42, lasso_result=shared)
    shared_pfer, _ = select_panel("lasso_stability_pfer", X, y, n_boot=5, seed=42, lasso_result=shared)
    assert shared_adhoc == keys_adhoc
    assert shared_pfer == keys_pfer


@pytest.mark.parametrize(
    "kind",
    ["lasso_stability", "elasticnet_stability", "correlation_pruned_lasso_stability", "correlation_pruned_elasticnet_stability"],
)
def test_stability_selectors_are_training_only_and_deterministic(kind: str) -> None:
    n = len(CANDIDATES)
    X_train = pd.DataFrame(np.random.default_rng(42).random((30, n)), columns=CANDIDATES)
    y_train = pd.Series(np.random.default_rng(43).normal(size=30))
    keys1, _ = select_panel(kind, X_train, y_train, n_boot=5, seed=42)
    keys2, _ = select_panel(kind, X_train, y_train, n_boot=5, seed=42)
    assert keys1 == keys2
    assert keys1


def test_cluster_bootstrap_mean_ci_resamples_subjects() -> None:
    from training.train import cluster_bootstrap_mean_ci

    values = np.asarray([1, 1, 0, 0, 1, 0, 1, 0], dtype=float)
    ids = np.asarray([0, 0, 1, 1, 2, 2, 3, 3], dtype=int)
    lower, upper = cluster_bootstrap_mean_ci(values, ids, n_boot=200, seed=42)
    assert lower is not None and upper is not None
    assert 0 <= lower <= upper <= 1
    assert cluster_bootstrap_mean_ci(np.asarray([1.0]), np.asarray([0])) == [None, None]


def test_conformal_quantile_finite_sample_rule_not_linear_interpolation() -> None:
    # n=4, coverage=.75 -> k=ceil(5*.75)=4; result is max, not 3.25.
    assert conformal_quantile([1, 2, 3, 4], 0.75) == 4
    # n=9, coverage=.9 -> k=ceil(10*.9)=9; result is max.
    assert conformal_quantile(list(range(1, 10)), 0.9) == 9
    assert conformal_quantile([1, 2, 3, 4], 0.99) == 4  # k=5 clamped to n
    assert conformal_quantile([3, 1, 2], 0.5) == 2
    with pytest.raises(ValueError):
        conformal_quantile([], 0.9)
    with pytest.raises(ValueError):
        conformal_quantile([1], 1.0)


def test_arbitrary_known_panel_metadata_explanation_demo_and_selected_keys(tmp_path) -> None:
    keys = [CANDIDATES[0], CANDIDATES[22], CANDIDATES[40], PANEL_KEYS[0]]
    keys = list(dict.fromkeys(keys))
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.random((20, len(keys))) * 10, columns=keys)
    y = pd.Series(30 + rng.random(20) * 20)
    pipeline = make_model(len(keys)).fit(X, y)

    metadata = build_feature_metadata(X)
    assert [feature["key"] for feature in metadata] == keys
    assert all(feature["in_model"] for feature in metadata)

    explainer, importance, base_value, additivity = build_explanation(X, pipeline)
    assert explainer.n_features == len(keys)
    assert len(explainer.masks) == 2 ** len(keys)
    assert len(importance) == len(keys)
    assert additivity < 1e-7
    assert base_value + sum(explainer.explain(X.iloc[[0]]).values) == pytest.approx(pipeline.predict(X.iloc[[0]])[0])

    demo = build_demo(X, pipeline, explainer)
    assert set(demo["input"]) == set(keys)
    assert set(demo["contributions"]) == set(keys)
    reconstructed = demo["base_value"] + sum(demo["contributions"].values())
    assert reconstructed == pytest.approx(demo["prediction"], abs=0.01)

    payload = {"selected_features": keys}
    (tmp_path / "selected_features.json").write_text(json.dumps(payload), encoding="utf-8")
    assert selected_keys(tmp_path) == keys

    with pytest.raises(SystemExit):
        (tmp_path / "selected_features.json").write_text(json.dumps({"selected_features": keys + [keys[0]]}), encoding="utf-8")
        selected_keys(tmp_path)
    with pytest.raises(SystemExit):
        (tmp_path / "selected_features.json").write_text(json.dumps({"selected_features": ["not_a_feature"]}), encoding="utf-8")
        selected_keys(tmp_path)
    with pytest.raises(SystemExit):
        (tmp_path / "selected_features.json").write_text(json.dumps({"selected_features": CANDIDATES[:15]}), encoding="utf-8")
        selected_keys(tmp_path)


def test_exact_shapley_small_arbitrary_panel_additivity() -> None:
    keys = [CANDIDATES[3], CANDIDATES[17], CANDIDATES[29]]
    X = pd.DataFrame([[1.0, 2.0, 3.0], [4.0, 1.0, 2.0], [3.0, 5.0, 1.0]], columns=keys)
    y = pd.Series([30.0, 45.0, 40.0])
    pipeline = make_model(len(keys)).fit(X, y)
    background = X.median().to_numpy()
    explainer = ExactShapleyExplainer(pipeline, background, keys)
    row = X.iloc[[0]]
    result = explainer.explain(row)
    assert len(result.values) == len(keys)
    assert result.base_value + result.values.sum() == pytest.approx(pipeline.predict(row)[0])
