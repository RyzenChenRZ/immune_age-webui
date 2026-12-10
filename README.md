# 免疫年龄预测 Web 应用（v2.2.0）

基于外周血免疫指标估计**研究性免疫年龄**。当前输入 **11** 项已选择指标；输出免疫年龄、80%/90% symmetric conformal 参考区间、OOD/可靠性、精确 Shapley 逐项贡献，以及可选“免疫年龄加速”。主页只保留 calculation；方法、完整模型卡、FAQ、diagnostics、limitations 在 `/model-card`。

> **仅供研究与健康评估，不构成诊断或治疗建议。不能用于疾病诊断、治疗、保险、雇佣或其他个体决策。**

## 实际验证范围：practical `core`, not maximal `full`

本 release 的数值来自 **`scenario_set=core`**，不是完整 `full` 22-scenario / maximal bootstrap run。

- **n=125** 单中心、横断面、健康成人；年龄 21–66；无独立 external / prospective / multi-centre / longitudinal validation。
- **候选：41** 个预先指定 laboratory features；k=11；不含 age/sex/id/raw identifier；no test-set tuning；no random-state searching；fixed seed=42；no imputation；no outlier removal。
- **CV**：RepeatedKFold **5×5**；625 repeated-OOF；625 ≠ 625 independent subjects；outer test 不参与 scaling / pruning / selection / model + kernel + hyperparameter tuning / calibration；per-subject aggregate + paired subgroup + conformal diagnostics。
- **实际运行 scenarios：14**；`nested-boot=30`；`boot=100`；inner KFold=5；bootstrap + hyperparameter search + calibration all inside outer-train。
- **Selection**：all41 re-assessed；original10；Lasso + ElasticNet + correlation-pruned stability **implemented in `full`**；本次 `core` 只运行实际 scenario table；already implemented 不等于已运行。
- Conformal **conditional + fully nested** 已运行；calibration `nested-boot=30` + `nested-boot/2` fully-nested inner-selection budget；`boot=100` 是 final full-data stability budget，不是 test tuning。
- **协议**见 [`docs/PROTOCOL.md`](docs/PROTOCOL.md)；完整 per-fold + paired + stability + convergence + negative results 见 `artifacts/feature_selection.json`。

### 决策

**`adopt_fully_nested_panel`**。用户明确要求采用 Method B：以程序级比较推荐程序 `nested_Lasso_stability_GP` 的全量重选 panel 作为生产面板。该决定遵循预先声明的 per-subject MAE + parsimony 规则，不代表 prior original panel 已被证明更差；无外部验证；采纳程序的 nested 估计仍需与最终全量 conditional 指标分开报告。

已采纳推荐程序 `nested_Lasso_stability_GP` 的 panel（k=11）。这是 Method B 的研究性部署决定，不代表 prior 已被证明更差；该程序 nested 估计 MAE=6.602，per-subject MAE=6.233；无外部验证。

### 当前生产 panel（由 Method B 采纳；conditional repeated-CV 仍偏乐观；per-fold scaling + GP hyperparameter inside train）

| 指标 | 值 |
|---|---:|
| MAE | **5.519**（subject-cluster bootstrap 95% CI 4.838–6.277） |
| RMSE | 6.959 |
| R² | **0.475** |
| Bias | -0.209 |
| Pearson / Spearman | 0.689 / 0.676 |
| fold-local mean baseline MAE | 8.173 |
| per-subject MAE | 5.451（95% CI 4.747–6.226） |
| per-subject RMSE / R² / bias | 6.872 / 0.488 / -0.209 |
| per-subject baseline MAE | 8.086 |
| per-fold mean ± sd MAE | 5.519 ± 0.77 |
| per-fold mean ± sd RMSE | 6.908 ± 0.86 |
| per-fold mean ± sd R² | 0.426 ± 0.175 |
| per-fold n | `metrics.per_fold` 25 folds |

### Actual scenario results（lower MAE better；CI per-subject bootstrap；Δ improvement vs original_GP）

| scenario | k | MAE | R² | per-subject MAE | improvement |
|---|---:|---:|---:|---:|---:|
| `baseline_mean` | 10.0 | 8.173 | -0.022 | 8.168 | -2.704 |
| `original_GP_fixed_kernel` | 10.0 | 7.331 | 0.142 | 7.293 | -1.829 |
| `original_GP` | 10.0 | 5.519 | 0.494 | 5.464 | -0.0 |
| `original_GP_ARD` | 10.0 | 5.633 | 0.478 | 5.547 | -0.083 |
| `all41_GP` | 41.0 | 6.27 | 0.337 | 6.171 | -0.707 |
| `original_Ridge` | 10.0 | 5.969 | 0.364 | 5.855 | -0.391 |
| `original_ElasticNet` | 10.0 | 6.0 | 0.362 | 5.901 | -0.437 |
| `original_SVR` | 10.0 | 6.219 | 0.383 | 6.151 | -0.686 |
| `original_GBR_huber` | 10.0 | 5.79 | 0.456 | 5.657 | -0.193 |
| `original_RandomForest` | 10.0 | 5.953 | 0.433 | 5.905 | -0.441 |
| `original_ExtraTrees` | 10.0 | 5.976 | 0.425 | 5.906 | -0.441 |
| `nested_Lasso_stability_GP` | 7.2 | 6.602 | 0.266 | 6.233 | -0.769 |
| `nested_Lasso_stability_PFER_GP` | 4.56 | 7.084 | 0.163 | 6.602 | -1.137 |
| `nested_correlation_pruned_Lasso_stability_GP` | 7.56 | 6.402 | 0.312 | 6.112 | -0.648 |

### Conditional vs fully nested + honest negative results

- **Conditional original_GP**: original panel pre-specified；per-fold GP tuning；not panel re-selection.
- **Fully nested `nested_Lasso_stability_GP`**: per-fold Lasso + panel + scaling + GP + kernel + hyperparameters；no test leakage；value=6.602.
- **Fully nested correlation-pruned Lasso**: value=6.402.
- **Fully nested ElasticNet**: value=not run in this scenario set.
- **GP original vs fixed vs ARD**: original=5.519；fixed=7.331；ARD=5.633.
- **Other models on original panel**: Ridge=5.969；ElasticNet=6.0；SVR=6.219；GBR-Huber=5.79；RandomForest=5.953；ExtraTrees=5.976.
- **all41_GP**: 6.27；diagnostic only；k>14 cannot use exact Shapley.
- **baseline_mean**: 8.173.
- **Original vs nested**：conditional original MAE=5.519；nested Lasso MAE=6.602；nested Corr-Lasso MAE=6.402.
- No hidden losing scenario；no post-hoc test rescue；no claim insignificant=equivalent；no claim unselected=causally invalid；no claim paper-level external/full validation.
- Prior-comparison adoption rule（本 release 未走这条路径）：nested MAE improvement ≥0.5；R² not worse；per-subject MAE not worse；paired per-subject MAE-delta 95% CI upper <0；k≤14。
- 本 release 实际走的是 **Method B 程序级采纳**：由用户明确要求，采用 per-subject MAE + parsimony 规则推荐的 `nested_Lasso_stability_GP`；它不是“prior 已被证明更差”，也不是外部验证。
- **Actual `core` output cannot satisfy a claim that `full` scenarios were run.** Conditional metrics are not fully nested；nested CV is not independent testing.

### 程序级公平比较（修正“沿用上一版”的偏差）

original panel 是在同一队列上先前选出的，其 conditional 分数偏乐观；original-vs-nested 不能证明 original 更优。公平比较只在 fully nested 程序之间进行：

推荐程序 `nested_Lasso_stability_GP`；point-estimate leader `nested_correlation_pruned_Lasso_stability_GP`；与 leader 的 paired 95% CI 不可区分：['nested_Lasso_stability_GP']；推荐程序 per-subject MAE=6.233，pooled MAE=6.602。

| procedure | k | MAE | R² | per-subject MAE |
|---|---:|---:|---:|---:|
| `nested_correlation_pruned_Lasso_stability_GP` | 7.56 | 6.402 | 0.312 | 6.112 |
| `nested_Lasso_stability_GP` | 7.2 | 6.602 | 0.266 | 6.233 |
| `nested_Lasso_stability_PFER_GP` | 4.56 | 7.084 | 0.163 | 6.602 |

> 程序级比较仍是内部 repeated-CV，不是外部验证；推荐程序不等于已证明临床更优。已采纳推荐程序 `nested_Lasso_stability_GP` 的 panel（k=11）。这是 Method B 的研究性部署决定，不代表 prior 已被证明更差；该程序 nested 估计 MAE=6.602，per-subject MAE=6.233；无外部验证。

### Conformal：apparent vs nested vs fully nested

| evaluation | observed 90% coverage | width | scope |
|---|---:|---:|---|
| apparent calibration `apparent_calibration_coverage_90` | 0.902 | 23.14 | residuals used to choose q；not independent test |
| `nested_coverage_90` | 0.915 | 24.291 | inner + outer test；panel/model pre-chosen |
| `nested_coverage_90_ci` | 0.867–0.958 | `nested_mean_width_90_ci` | descriptive per-subject cluster bootstrap；not distribution-free |
| conditional original + nested calibration | 0.917 | 23.953 | full audit；original panel |
| fully nested panel + model + calibration | 0.923 | 28.633 | per-fold panel + inner-calibration panel + model |

- Symmetric `[prediction-q,prediction+q]`；absolute residuals；q80=9.058；q90=11.57；q95=13.865；finite-sample `k=ceil((n+1)*coverage)`, clamped to n.
- **Apparent `coverage_*`** uses residuals used to choose q；**nested** uses inner train + outer test；**fully nested** re-selects panel/model + calibration inside training；**conditional** holds panel pre-chosen.
- 80% apparent=0.802；95% apparent=0.952；nested honest=90%；mean widths separately reported.
- Production q80/q90/q95 calibrated after protocol lock on all training cross-fitted residuals；final model refit；no test-set tuning.
- Internal marginal diagnostics；no per-person / per-subgroup / per-centre guarantee；exchangeability required；repeated-CV dependence；not independent/external；subgroup outputs are descriptive and not multiple-testing corrected.
- Subgroup diagnostics：sex + age bands 21–30 / 31–45 / 46–66；small cells undefined；no test-set tuning based on subgroups.

### Full-data Lasso stability（descriptive；not test-tuned）

| key | frequency |
|---|---:|
| `cd8_central_memory_pct` | 1.0 |
| `classical_monocytes_pct` | 0.9 |
| `cd4_activated_effector_memory_pct` | 0.82 |
| `cd4_cd278_pct` | 0.81 |
| `cd8_cd27_pct` | 0.8 |
| `cd8_t_cells_pct` | 0.75 |
| `polymorphonuclear_myeloid_pct` | 0.75 |
| `cx3cr1_cd27_pos_pct` | 0.74 |
| `cd8_cxcr5_pct` | 0.72 |
| `cd8_cd122_pct` | 0.71 |
| `cd8_t_cells_abs` | 0.7 |
| `cd4_t_cells_pct` | 0.66 |
| `monocyte_like_myeloid_pct` | 0.62 |
| `b_lymphocytes_abs` | 0.44 |
| `cd8_effector_memory_pct` | 0.4 |

Full-data stability uses `boot=100`；fold-local stability across outer folds uses `nested-boot=30`；selection frequency ≠ causal importance；unselected ≠ invalid；zero denotes no observed selection or correlation-pruned ineligibility as recorded.

### Explanation + OOD

- **Exact Shapley**：**2^11 = 2048** coalitions；k≤14；training median baseline；`base_value + Σ contributions = prediction`；max additivity error=0.0；no sampling；no causal/biological claim.
- **OOD**：LedoitWolf Mahalanobis；standardized selected features；p99；per-feature p1/p99 soft + p01/p99 + extrapolation + multivariate OOD；not complete OOD detection.
- **Schema**：41 candidates；labels/units/gating/bounds/groups checks={'n_candidates': 41, 'all_41_candidates': True, 'unique_keys': True, 'feature_specs_complete': True, 'labels_zh_complete': True, 'labels_en_complete': True, 'labels_unique': True, 'units_complete': True, 'groups_valid': True, 'bounds_valid': True, 'steps_positive': True, 'gating_documented': True}；see `artifacts/feature_schema.json`, `docs/DATA_DICTIONARY.md`.
- Current fitted kernel：`1.52**2 * RBF(length_scale=6.19) + WhiteKernel(noise_level=0.409)`；initial kernel=3.16**2 * RBF(length_scale=1) + WhiteKernel(noise_level=5)；GP `normalize_y=True`；n_restarts_optimizer=0；no random-state searching.

### Current selected keys

- `cd8_t_cells_pct`
- `cd8_t_cells_abs`
- `cd8_central_memory_pct`
- `cd4_activated_effector_memory_pct`
- `cd8_cd122_pct`
- `cd8_cd27_pct`
- `cx3cr1_cd27_pos_pct`
- `cd4_cd278_pct`
- `cd8_cxcr5_pct`
- `classical_monocytes_pct`
- `polymorphonuclear_myeloid_pct`

## Quick start

```bash
uv sync
uv run uvicorn app.main:app --reload --port 8000
# http://127.0.0.1:8000
# http://127.0.0.1:8000/model-card
```

Repo ships verified artifacts; cohort data is **not** needed to run.

<details><summary>Windows PowerShell / pip / API</summary>

```powershell
uv sync
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```bash
python -m venv .venv
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d @tests/fixtures/demo_request.json
```

</details>

### API

- `GET /api/v1/meta`：current k features、unit/gating hints、training distributions、metrics、conformal、synthetic `demo.input`、disclaimers。
- `POST /api/v1/predict`：`features` exactly current keys；no missing/extra；hard bounds；unit + percentage parent-gate matching；optional `chronological_age` 18–100；`locale=zh|en`。
- `GET /healthz` / `GET /readyz` / `GET /openapi.json`。
- Full contract [`docs/API.md`](docs/API.md)。

## Reproduce practical core run

Requires local controlled `data/private/source_raw.xlsx` + generated local-only `data/immune_age_deidentified.csv`; neither raw nor de-identified cohort enters Git/Docker.

```bash
uv run python -m scripts.make_deidentified_data
uv run python -m training.select_features --scenario-set core --nested-boot 30 --boot 100
uv run python -m training.train
uv run pytest
uv run ruff check .
uv run python scripts/smoke.py
```

Fixed seeds；no test-set tuning；no random-state searching；artifact SHA256；sklearn version；schema checks；numeric reproducibility checks separate from `created_at`。Generated docs/artifacts list per-fold + scenario + conformal + feature + data audits。

**Maximal run (only if compute allows):**

```bash
uv run python -m training.select_features --scenario-set full --nested-boot 100 --boot 300
uv run python -m training.train
```

Do not describe a `core` output as `full`.

## Deploy Docker

Docker not verified in this environment if Docker CLI/server unavailable.

```bash
docker compose up -d --build
curl -f http://127.0.0.1:8000/readyz
```

Multi-stage non-root read-only Docker；no raw/data/docs/tests in image；CI；SHA256；HTTPS reverse proxy；secrets outside repo；see `docs/DEPLOYMENT.md`. Environment `APP_ENV APP_PORT APP_WORKERS MODEL_DIR LOG_LEVEL`。

## Privacy + limitations

- No input persistence；no form/prediction logging；request-local memory；browser only theme/language；no external requests；no diagnostic/treatment recommendations；synthetic examples。
- Original names/dates/serials removed；rows shuffled；IDs reassigned；de-identification ≠ anonymity；indirect reidentification；ethics + data governance。
- Single-centre n=125 healthy adults；cross-sectional；no external validation；exploratory analyses already occurred；no retrospective prospective pre-registration；no test-set tuning.
- Conditional vs nested outputs reduce leakage but cannot create independence；feature/model selection on same cohort；subgroup checks not causal；conditional conformal not per-subject/subgroup guarantee.
- Age 21–66；in-domain；matching lab unit + parent gate + sample processing；OOD + extrapolation；population/lab shift；uncommon combinations；wide individual intervals；not clinical/treatment/prognostic/insurance/employment use.
- No claim selected features are optimal for clinical use / diagnosis / treatment / external validation；no all41 exact Shapley；no unsupported paper-level claims。
- **Original project history/release is unchanged unless separately committed; this working tree contains regenerated `core` artifacts and docs**。

## Project structure

```text
app/ FastAPI + Jinja + static；simple homepage；detailed model-card
training/ 41 schema；fold-local selection；nested CV；conformal；Shapley；OOD；artifacts
artifacts/ verified aggregate outputs + schema + figures；no cohort data
docs/ protocol；model card；feature selection；data dictionary；API；deployment
tests/ synthetic + artifact + API tests；local-only cohort tests skip if absent
scripts/ de-identification；smoke；production
data/ local-only；private + CSV ignored
```

## License

MIT。见 [`LICENSE`](LICENSE)。
