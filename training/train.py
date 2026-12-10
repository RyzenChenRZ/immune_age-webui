"""Train, evaluate, calibrate and export the immune-age model.

Run:
    uv run python -m training.select_features   # optional audit; writes selected_features.json
    uv run python -m training.train

The final model is a Gaussian-process regressor on a frozen ten-marker panel.
Intervals are calibrated with CV+ conformal residuals; local explanations are
exact Shapley values over all 2**10 feature coalitions.
"""

from __future__ import annotations

import argparse
import json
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
from training.data import DEFAULT_DATA, load_dataset, sha256_file
from training.features import (
    GROUPS,
    KEY_TO_EN,
    KEY_TO_ZH,
    PANEL,
    PANEL_KEYS,
    RAW_TO_KEY,
    UNIT_BY_KEY,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_VERSION = "2.1.0"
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
    if keys != PANEL_KEYS:
        raise SystemExit(
            "selected_features.json contains a panel other than the frozen feature specs. "
            "Add the new feature labels/units/groups to training/features.py before training."
        )
    return keys


def evaluate_oof(X: pd.DataFrame, y: pd.Series, model: Pipeline) -> tuple[np.ndarray, np.ndarray]:
    cv = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    y_true: list[float] = []
    y_pred: list[float] = []
    for train_idx, test_idx in cv.split(X):
        fitted = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
        y_true.extend(y.iloc[test_idx].astype(float).tolist())
        y_pred.extend(np.asarray(fitted.predict(X.iloc[test_idx])).ravel().tolist())
    return np.asarray(y_true), np.asarray(y_pred)


def bootstrap_mae_ci(y_true: np.ndarray, y_pred: np.ndarray) -> list[float]:
    rng = np.random.default_rng(RANDOM_STATE)
    values = []
    n = len(y_true)
    for _ in range(BOOTSTRAP_N):
        idx = rng.integers(0, n, n)
        values.append(mean_absolute_error(y_true[idx], y_pred[idx]))
    return [round(float(np.quantile(values, 0.025)), 3), round(float(np.quantile(values, 0.975)), 3)]


def nested_conformal_90(
    X: pd.DataFrame, y: pd.Series, model: Pipeline
) -> tuple[float, float, int]:
    """Estimate honest 90% interval coverage using calibration inside each fold."""
    outer = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    covered: list[bool] = []
    widths: list[float] = []

    for train_idx, test_idx in outer.split(X):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        inner = KFold(n_splits=5, shuffle=True, random_state=0)
        inner_oof = np.zeros(len(train_idx), dtype=float)
        for inner_train, inner_test in inner.split(X_train):
            fitted = clone(model).fit(X_train.iloc[inner_train], y_train.iloc[inner_train])
            inner_oof[inner_test] = np.asarray(fitted.predict(X_train.iloc[inner_test])).ravel()

        residual = np.abs(y_train.to_numpy() - inner_oof)
        q = float(np.quantile(residual, 0.90))

        fitted = clone(model).fit(X_train, y_train)
        pred = np.asarray(fitted.predict(X.iloc[test_idx])).ravel()
        observed = y.iloc[test_idx].to_numpy()
        covered.extend((np.abs(observed - pred) <= q).tolist())
        widths.extend([2.0 * q] * len(test_idx))

    return round(float(np.mean(covered)), 3), round(float(np.mean(widths)), 3), len(covered)


def build_feature_metadata(X: pd.DataFrame) -> list[dict]:
    features: list[dict] = []
    for spec in PANEL:
        key = str(spec["key"])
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
    background = X.median().to_numpy(dtype=float)
    explainer = ExactShapleyExplainer(pipeline, background, PANEL_KEYS)
    values = explainer.explain_many(X)
    additivity_error = float(
        np.max(np.abs(values.sum(axis=1) + explainer.base_value - pipeline.predict(X)))
    )
    mean_abs = np.abs(values).mean(axis=0)
    panel_by_key = {str(f["key"]): f for f in PANEL}
    importance = []
    for i in np.argsort(-mean_abs):
        key = PANEL_KEYS[int(i)]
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
    # A synthetic profile with visible variation; not a real participant.
    demo_input = {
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
    demo_df = pd.DataFrame([demo_input], columns=PANEL_KEYS)
    pred = float(np.asarray(pipeline.predict(demo_df)).ravel()[0])
    shapley = explainer.explain(demo_df)
    return {
        "input": demo_input,
        "prediction": round(pred, 3),
        "base_value": round(shapley.base_value, 3),
        "contributions": {
            key: round(float(shapley.values[i]), 4) for i, key in enumerate(PANEL_KEYS)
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
    rows = "\n".join(
        f"| {f['label_zh']} (`{f['key']}`) | {f['unit']} | "
        f"{f['p05']} / {f['median']} / {f['p95']} |"
        for f in metadata["features"]
    )
    return f"""# 免疫年龄模型卡（v{metadata['model_version']}）

> 生成时间：{metadata['created_at']}  
> 仅供研究与健康评估，不构成诊断或治疗建议。

## 1. 预期用途

用外周血淋巴细胞亚群估计**实际年龄**，作为研究性“免疫年龄”指标。可选的实龄输入仅用于计算
免疫年龄加速（预测值 − 实龄）；模型本身不使用实龄。

**不用于**：疾病诊断、治疗决策、保险/雇佣决策、个体衰老干预效果判断。

## 2. 数据

- 来源：单中心健康成人外周血淋巴细胞亚群数据（原始数据已去标识化）。
- 样本量：{metadata['training']['n_samples']} 例；年龄 {metadata['training']['age_min']:g}–{metadata['training']['age_max']:g} 岁。
- 特征：10 个冻结面板指标（见下表）。
- 原始数据中的姓名、日期、序号已移除；行顺序已打乱；研究编号重新分配。性别仅保留为 male/female 用于队列描述，不进入模型。

## 3. 特征选择

- 候选：41 个实验室指标。
- 方法：标准化 + LassoCV，再做 bootstrap Lasso 稳定性选择；嵌套 CV 中在每个训练折内重新选择以评估“选择+建模”的真实表现。
- 结论：重新选择没有优于冻结面板，因此保留原 10 项；详见 `docs/FEATURE_SELECTION.md`。

## 4. 模型

- 预处理：`StandardScaler`
- 模型：`GaussianProcessRegressor(kernel=ConstantKernel(10) * RBF(length_scale=1) + WhiteKernel(5), normalize_y=True)`
- 验证：{metadata['training']['cv']}；指标来自 out-of-fold 预测。
- 解释：精确 Shapley，枚举 2^10 个特征子集；基线为训练队列中位数。

## 5. 性能

| 指标 | 值 |
|---|---:|
| MAE | {m['mae']} 岁（95% CI {m['mae_95ci'][0]}–{m['mae_95ci'][1]}） |
| RMSE | {m['rmse']} 岁 |
| R² | {m['r2']} |
| Bias | {m['bias']} 岁 |
| Spearman | {m['spearman']} |
| 均值基线 MAE | {m['baseline_mae']} 岁 |
| 80% 区间覆盖 / 宽度 | {c['coverage_80']} / {c['mean_width_80']} 岁 |
| 90% 区间覆盖 / 宽度 | {c['coverage_90']} / {c['mean_width_90']} 岁 |
| 嵌套校准 90% 覆盖 / 宽度 | {c['nested_coverage_90']} / {c['nested_mean_width_90']} 岁 |

## 6. 输入面板

| 特征 | 单位 | 训练队列 p5 / 中位数 / p95 |
|---|---|---:|
{rows}

> 百分比指标的母门（淋巴细胞 / CD4⁺ / CD8⁺ / 单核细胞 / 白细胞）应以实验室原始报告为准。

## 7. 局限性

- 单中心、横断面、健康成人，n={metadata['training']['n_samples']}；无外部验证。
- 年龄范围 {metadata['training']['age_min']:g}–{metadata['training']['age_max']:g} 岁；范围外属于外推。
- 90% 区间约 ±{c['q90']:.1f} 岁，个体差异很大；不应把单点估计当作精确值。
- 特征选择来自小样本；`CD8⁺ 纯真 T 细胞` 的选择稳定性较弱。
- 未验证与疾病、免疫衰老干预或纵向结局的关系。

## 8. 隐私与伦理

- 应用不持久化用户输入，不记录表单值。
- 模型文件由可信训练流程生成；服务启动时校验 SHA256。
- 原始可识别数据不进入仓库、镜像或日志。

## 9. 版本

- model_version: `{metadata['model_version']}`
- sklearn: `{metadata['sklearn_version']}`
- numpy: `{metadata['numpy_version']}`
- data_sha256: `{metadata['training']['data_sha256'][:16]}…`
- model_sha256: `{metadata.get('artifact_sha256', 'pending')[:16]}…`
"""


def build_data_dictionary(features: list[dict]) -> str:
    by_key = {f["key"]: f for f in features}
    lines = [
        "# 数据字典",
        "",
        "列名使用稳定 ASCII key；原始中文列名仅用于生成去标识化 CSV。",
        "",
        "| key | 中文名 | English | 单位 | 进入模型 | 训练 p5 / 中位数 / p95 |",
        "|---|---|---|---|---|---|",
    ]
    for key in RAW_TO_KEY.values():
        feature = by_key.get(key)
        in_model = "是" if feature else "否"
        stats = f"{feature['p05']} / {feature['median']} / {feature['p95']}" if feature else "—"
        lines.append(
            f"| `{key}` | {KEY_TO_ZH[key]} | {KEY_TO_EN[key]} | "
            f"{UNIT_BY_KEY.get(key, '—')} | {in_model} | {stats} |"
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

    print(f"data: {args.data} rows={len(df)} features={len(keys)}")
    print("running 5x5 repeated CV ...")
    y_true, y_pred = evaluate_oof(X, y, model)

    abs_resid = np.abs(y_true - y_pred)
    q80 = float(np.quantile(abs_resid, 0.80))
    q90 = float(np.quantile(abs_resid, 0.90))
    q95 = float(np.quantile(abs_resid, 0.95))

    metrics = {
        "cv": f"RepeatedKFold({N_SPLITS}x{N_REPEATS}, seed={RANDOM_STATE})",
        "n_samples": int(len(df)),
        "n_oof": int(len(y_true)),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "mae_95ci": bootstrap_mae_ci(y_true, y_pred),
        "rmse": round(float(mean_squared_error(y_true, y_pred) ** 0.5), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 3),
        "bias": round(float(np.mean(y_pred - y_true)), 3),
        "spearman": round(float(spearmanr(y_true, y_pred).statistic), 3),
        "pearson": round(float(pearsonr(y_true, y_pred).statistic), 3),
        "baseline_mae": round(
            float(mean_absolute_error(y_true, np.full_like(y_true, y_true.mean()))), 3
        ),
    }

    print("fitting final pipeline ...")
    final = model.fit(X, y)

    print("calibrating conformal intervals ...")
    nested_cov, nested_width, nested_n = nested_conformal_90(X, y, model)
    conformal = {
        "method": "CV+ conformal, absolute out-of-fold residuals",
        "q80": round(q80, 3),
        "q90": round(q90, 3),
        "q95": round(q95, 3),
        "coverage_80": round(float(np.mean(abs_resid <= q80)), 3),
        "coverage_90": round(float(np.mean(abs_resid <= q90)), 3),
        "coverage_95": round(float(np.mean(abs_resid <= q95)), 3),
        "mean_width_80": round(2 * q80, 3),
        "mean_width_90": round(2 * q90, 3),
        "mean_width_95": round(2 * q95, 3),
        "nested_coverage_90": nested_cov,
        "nested_mean_width_90": nested_width,
        "nested_n": nested_n,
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
            "panel_version": "v3-gp-10",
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
        },
        "model": {
            "class": "sklearn.pipeline.Pipeline",
            "steps": ["StandardScaler", "GaussianProcessRegressor"],
            "kernel": str(final.named_steps["model"].kernel),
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
        "intended_use_zh": "基于外周血淋巴细胞亚群估计研究性免疫年龄。",
        "intended_use_en": "Estimate a research-grade immune age from peripheral blood lymphocyte subsets.",
        "limitations_zh": [
            "单中心、横断面、125 名健康成人；无外部验证。",
            "适用年龄 21–66 岁；范围外为外推。",
            "90% 区间约 ±11 岁，个体差异大。",
            "不能用于疾病诊断或治疗决策。",
        ],
        "limitations_en": [
            "Single-centre, cross-sectional study of 125 healthy adults; no external validation.",
            "Valid for ages 21–66; values outside this range are extrapolation.",
            "The 90% interval is roughly ±11 years; individual variation is large.",
            "Not for diagnosis or treatment decisions.",
        ],
    }

    args.artifacts.mkdir(parents=True, exist_ok=True)
    model_path = args.artifacts / "model.joblib"
    joblib.dump(final, model_path, compress=3)
    metadata["artifact_sha256"] = sha256_file(model_path)

    card = build_model_card(metadata)
    (args.artifacts / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.artifacts / "conformal.json").write_text(
        json.dumps(conformal, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.artifacts / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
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
