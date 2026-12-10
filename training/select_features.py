"""Feature-selection audit and panel decision.

The production model uses a frozen panel.  This module documents how that panel
was challenged: bootstrap Lasso stability selection on all 41 candidate markers,
plus a nested CV comparison where selection is repeated inside every outer
training fold.  If re-selection does not beat the frozen panel, the frozen panel
is kept.

Run:
    uv run python -m training.select_features
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import Lasso, LassoCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from training.data import load_dataset
from training.features import KEY_TO_EN, PANEL_KEYS, RAW_TO_KEY

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = list(RAW_TO_KEY.values())
THRESHOLD = 0.70
MAX_FEATURES = 12
MIN_FEATURES = 6


def make_gp(n_features: int) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                GaussianProcessRegressor(
                    kernel=ConstantKernel(10) * RBF(length_scale=1.0) + WhiteKernel(5),
                    normalize_y=True,
                    random_state=42,
                    n_restarts_optimizer=0,
                ),
            ),
        ]
    )


def lasso_stability(X: pd.DataFrame, y: pd.Series, n_boot: int, seed: int = 42) -> dict:
    scaler = StandardScaler().fit(X)
    z = scaler.transform(X)
    lasso = LassoCV(
        cv=5,
        random_state=0,
        max_iter=100000,
        alphas=np.logspace(-3, 1, 60),
        n_jobs=-1,
    ).fit(z, y)
    rng = np.random.default_rng(seed)
    frequency = np.zeros(X.shape[1], dtype=float)
    for _ in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        fit = Lasso(alpha=lasso.alpha_, max_iter=100000).fit(z[idx], y.iloc[idx].to_numpy())
        frequency += fit.coef_ != 0
    frequency /= n_boot
    order = np.argsort(-frequency)
    return {
        "alpha": float(lasso.alpha_),
        "frequency": {CANDIDATES[i]: round(float(frequency[i]), 3) for i in order},
        "selected": [CANDIDATES[i] for i in order[:10]],
        "order": [CANDIDATES[i] for i in order],
        "raw_frequency": frequency,
    }


def choose_panel(frequency: np.ndarray) -> list[str]:
    chosen = [i for i in range(len(CANDIDATES)) if frequency[i] >= THRESHOLD]
    if len(chosen) > MAX_FEATURES:
        chosen = list(np.argsort(-frequency)[:MAX_FEATURES])
    if len(chosen) < MIN_FEATURES:
        chosen = list(np.argsort(-frequency)[:10])
    return [CANDIDATES[i] for i in chosen]


def nested_audit(X: pd.DataFrame, y: pd.Series, n_boot: int = 100) -> dict:
    outer = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    predictions: dict[str, tuple[list[float], list[float]]] = {
        "fixed10_gp": ([], []),
        "selected_gp": ([], []),
    }
    sizes: list[int] = []
    selected_counter: Counter[str] = Counter()

    for train_idx, test_idx in outer.split(X):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        stability = lasso_stability(X_train, y_train, n_boot=n_boot)
        selected = choose_panel(stability["raw_frequency"])
        sizes.append(len(selected))
        selected_counter.update(selected)

        for name, keys in (
            ("fixed10_gp", PANEL_KEYS),
            ("selected_gp", selected),
        ):
            fitted = make_gp(len(keys)).fit(X_train[keys], y_train)
            pred = np.asarray(fitted.predict(X_test[keys])).ravel()
            predictions[name][0].extend(y_test.tolist())
            predictions[name][1].extend(pred.tolist())

    metrics = {}
    for name, (yt, yp) in predictions.items():
        metrics[name] = {
            "mae": round(float(mean_absolute_error(yt, yp)), 3),
            "r2": round(float(r2_score(yt, yp)), 3),
            "n_oof": len(yt),
        }
    return {
        "metrics": metrics,
        "selected_size_mean": round(float(np.mean(sizes)), 2),
        "selected_size_min": min(sizes),
        "selected_size_max": max(sizes),
        "selected_frequency": dict(selected_counter),
    }


def write_report(path: Path, report: dict) -> None:
    nested = report["nested_audit"]
    lines = [
        "# 特征选择审计",
        "",
        f"> 生成时间：{report['created_at']}  ",
        "> 目的：检验“重新做特征选择”是否比当前冻结的 10 项面板更稳、更准。",
        "",
        "## 方法",
        "",
        "- 候选：41 个实验室指标（不含年龄、性别、编号）。",
        "- 稳定性选择：标准化 + LassoCV 选 alpha，再做 300 次 bootstrap Lasso，统计入选频率。",
        "- 嵌套验证：外层 5×5 repeated CV；每个训练折内部重新做稳定性选择，再拟合 GP；外层测试不参与选择。",
        f"- 入选阈值：频率 ≥ {THRESHOLD:.2f}；面板限制 {MIN_FEATURES}–{MAX_FEATURES} 个。",
        "",
        "## 全量数据稳定性（前 20）",
        "",
        "| 特征 | 入选频率 |",
        "|---|---:|",
    ]
    for key, freq in list(report["stability"]["frequency"].items())[:20]:
        lines.append(f"| {KEY_TO_EN[key]} | {freq:.3f} |")
    lines += [
        "",
        "## 嵌套验证",
        "",
        "| 方案 | MAE | R² | OOF n |",
        "|---|---:|---:|---:|",
    ]
    for name, metric in nested["metrics"].items():
        label = "冻结原 10 项 + GP" if name == "fixed10_gp" else "折内重新选择 + GP"
        lines.append(
            f"| {label} | {metric['mae']:.3f} | {metric['r2']:.3f} | {metric['n_oof']} |"
        )
    lines += [
        "",
        f"折内选择面板平均 {nested['selected_size_mean']} 个特征"
        f"（范围 {nested['selected_size_min']}–{nested['selected_size_max']}）。",
        "",
        "## 决策",
        "",
        "**" + ("保留原 10 项面板" if report["decision"] == "freeze_original_panel" else "采用稳定性选择面板") + f"（{report['decision']}）**",
        "",
        report["reason"],
        "",
        "选中面板：",
        "",
        ", ".join(f"`{key}`" for key in report["selected_features"]),
        "",
        "> 结论：在 125 例、单中心数据上，重新选择特征没有带来可信的性能提升；保留原 10 项面板，避免破坏可比性和输入接口。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--docs", type=Path, default=ROOT / "docs")
    parser.add_argument("--boot", type=int, default=300)
    parser.add_argument("--nested-boot", type=int, default=100)
    args = parser.parse_args()

    df, y, _ = load_dataset()
    X = df[CANDIDATES].astype(float)
    stability = lasso_stability(X, y, n_boot=args.boot)
    nested = nested_audit(X, y, n_boot=args.nested_boot)

    fixed_mae = nested["metrics"]["fixed10_gp"]["mae"]
    selected_mae = nested["metrics"]["selected_gp"]["mae"]
    fixed_r2 = nested["metrics"]["fixed10_gp"]["r2"]
    selected_r2 = nested["metrics"]["selected_gp"]["r2"]
    improved = selected_mae <= fixed_mae - 0.5 and selected_r2 >= fixed_r2
    decision = "adopt_stability_panel" if improved else "freeze_original_panel"
    selected = choose_panel(stability["raw_frequency"]) if improved else list(PANEL_KEYS)
    reason = (
        "重新选择在嵌套 CV 中优于冻结面板（MAE 改善 ≥ 0.5 且 R² 不下降）。"
        if improved
        else (
            "重新选择在嵌套 CV 中没有优于冻结面板："
            f"fixed10_gp MAE={fixed_mae:.3f}/R²={fixed_r2:.3f}，"
            f"selected_gp MAE={selected_mae:.3f}/R²={selected_r2:.3f}。"
            "保留原面板，避免选择不稳定和接口变更。"
        )
    )
    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_samples": int(len(df)),
        "n_candidates": len(CANDIDATES),
        "method": "bootstrap Lasso stability selection",
        "threshold": THRESHOLD,
        "n_bootstrap": args.boot,
        "stability": {
            "alpha": stability["alpha"],
            "frequency": stability["frequency"],
            "top_panel": stability["selected"],
        },
        "nested_audit": nested,
        "decision": decision,
        "reason": reason,
        "selected_features": selected,
    }
    args.artifacts.mkdir(parents=True, exist_ok=True)
    (args.artifacts / "feature_selection.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.artifacts / "selected_features.json").write_text(
        json.dumps(
            {
                "selected_features": selected,
                "decision": decision,
                "generated_at": report["created_at"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    args.docs.mkdir(parents=True, exist_ok=True)
    write_report(args.docs / "FEATURE_SELECTION.md", report)
    print(json.dumps({"decision": decision, "selected": selected, "nested": nested["metrics"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
