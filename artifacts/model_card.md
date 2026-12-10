# 免疫年龄模型卡（v2.2.0）

> 生成时间：2026-12-10T06:16:05+00:00
> 仅供研究与健康评估，不构成诊断或治疗建议；不用于疾病诊断、治疗、保险、雇佣或其他个体决策。

## 1. 预期用途

用外周血实验室指标估计**实际年龄**，得到研究性“免疫年龄”；可选实龄输入仅计算 `immune_age_acceleration = prediction - chronological_age`，不进入模型。模型只支持在下方 **in-domain、指标单位/门控一致、年龄 21–66 岁健康成人研究人群** 的研究性估计；OOD/外推会降低可靠性但不能保证检测所有分布偏移。

**不用于**：疾病诊断、治疗决策、临床筛查、疾病严重度、预后、个体衰老干预效果、保险/雇佣决策。区间不是诊断或治疗建议。

## 2. 数据与候选

- 来源：单中心健康成人外周血淋巴细胞亚群与实验室指标；原始数据已去标识化。性别仅用于队列描述/亚组诊断，不进入模型；年龄是目标，不是输入。
- 样本量：125；年龄 21–66；横断面；无独立外部验证。
- 候选：41 个实验室指标；最终输入：11；姓名、日期、序号、原始行序已移除；行打乱、研究编号重新分配；无删样、无插补、无 outlier removal。
- 完整 41 候选 schema、单位、门控、边界、标签、分组：`artifacts/feature_schema.json`、`docs/DATA_DICTIONARY.md`。
- 母门：百分比必须保持实验室原始分母（lymphocytes / CD4+ / CD8+ / monocyte-myeloid / CD14+ / CD45+ / leukocytes 等，以每项 `gating` 和原报告为准）；不要用不同 panel 百分比互相换算。
- 原始 Excel 与 `data/immune_age_deidentified.csv` 均不进入 Git/部署；仍有间接识别与重识别风险。

## 3. 特征选择：完整嵌套审计

### 3.1 协议

- **Scenario set**：`core`；实际 scenario count=14；`core` 不等于完整 `full` 22 scenario；不能把 reduced run 称为 maximal paper-level audit。
- 41 个预先指定候选；scaling、correlation pruning、Lasso/ElasticNet bootstrap stability selection、panel choice、model choice、kernel/hyperparameter tuning、calibration 全部在每个 outer-train 内；outer test 不用于调参。
- 外层：RepeatedKFold 5×5，seed=42；625 个 repeated-OOF；625 predictions 不是 625 个独立受试者。per-subject 指标先对每人的重复预测取均值。
- 内层：KFold=5，仅在 outer-train；scoring=neg_mean_absolute_error；无 random-state searching；固定 seed；no test-set tuning。
- Lasso stability：bootstrap resampling；threshold=0.7；ad hoc 规则 min=5 / max=12；PFER 规则 target=2.0、q_max=floor(sqrt(target·(2π−1)·p))；超过 q_max 时按确定性排序截断，并记录 Meinshausen–Bühlmann bound；k≤14；correlation pruning |r|>0.85。
- Tie：frequency desc → canonical order → key；min fill；max truncate；canonical output order。完整 panel-size、tie、fold-local keys、selection frequency、bootstrap convergence 见 `artifacts/feature_selection.json`。
- 比较：`full` 含 original；all41（仅 point-prediction diagnostic，不能直接做 exact Shapley）；original/fully-nested Lasso + ElasticNet + correlation-pruned stability；GP isotropic/ARD/fixed/internal-tuned；Ridge；ElasticNet；SVR；GBR-Huber；RandomForest；ExtraTrees；fold-local mean baseline；`core` 只运行上述子集，以下表为准。
- Prior-comparison rule（本 release 未走这条）：MAE 改善 ≥0.5、R² 不下降、per-subject MAE 不变差、paired per-subject MAE-delta 95% CI、k≤14；否则保留 original；不能把 conditional score 当成 fully nested。
- 本 release 实际走 **Method B 程序级采纳**：按 per-subject MAE + parsimony 选择 fully nested procedure；不代表 prior 已被证明更差，也没有外部验证。
- 决策：**adopt_fully_nested_panel**。用户明确要求采用 Method B：以程序级比较推荐程序 `nested_Lasso_stability_GP` 的全量重选 panel 作为生产面板。该决定遵循预先声明的 per-subject MAE + parsimony 规则，不代表 prior original panel 已被证明更差；无外部验证；采纳程序的 nested 估计仍需与最终全量 conditional 指标分开报告。
- 采纳记录：已采纳程序 `nested_Lasso_stability_GP` 的全量重选 panel（k=11）；该程序 nested 估计 MAE=6.602，per-subject MAE=6.233；这是 Method B 研究性部署决定，不代表 prior 已被证明更差，也无外部验证。
- 条件估计 vs 完整嵌套：original_GP MAE=5.519 / R²=0.494; see `docs/FEATURE_SELECTION.md`。
- **偏差说明**：original panel 是在同一队列上先前选出的，其 conditional 分数偏乐观；original vs nested 不能证明 original 更优。original_GP is a prior panel chosen on this same cohort. Its conditional repeated-CV score is optimistically biased, so original-vs-nested differences cannot establish that the prior panel is better. Use procedure_comparison for the fair nested-procedure ranking.

### 3.2b 程序级公平比较（fully nested procedures）

推荐程序 `nested_Lasso_stability_GP`；point-estimate leader `nested_correlation_pruned_Lasso_stability_GP`；与 leader 不可区分：['nested_Lasso_stability_GP']。

| procedure | k | MAE | R² | per-subject MAE |
|---|---:|---:|---:|---:|
| `nested_correlation_pruned_Lasso_stability_GP` | 7.56 | 6.402 | 0.312 | 6.112 |
| `nested_Lasso_stability_GP` | 7.2 | 6.602 | 0.266 | 6.233 |
| `nested_Lasso_stability_PFER_GP` | 4.56 | 7.084 | 0.163 | 6.602 |

> 程序级比较仍是内部 repeated-CV，不是外部验证；推荐程序不等于已证明临床更优。

### 3.2 场景结果（越低 MAE 越好；CI 为 per-subject bootstrap）

| scenario | k | MAE | R² | per-subject MAE | per-subject MAE 95% CI |
|---|---:|---:|---:|---:|---:|
| `original_GP` conditional (prior panel) | 10.0 | 5.519 | 0.494 | 5.464 | 4.799–6.182 |
| `nested_correlation_pruned_Lasso_stability_GP` fully nested | 7.56 | 6.402 | 0.312 | 6.112 | 5.38–6.933 |
| `nested_Lasso_stability_GP` fully nested | 7.2 | 6.602 | 0.266 | 6.233 | 5.477–7.073 |
| `nested_Lasso_stability_PFER_GP` fully nested | 4.56 | 7.084 | 0.163 | 6.602 | 5.737–7.491 |

### 3.3 全部 41 候选 + full-data Lasso stability 前 20

full-data stability 只是报告；不能替代 fold-local 无泄漏估计；未列出 ≠ 无预测价值；被剪枝/未选 ≠ 因果无效。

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
| `cd8_activated_effector_memory_pct` | 0.39 |
| `cd8_cd137_pct` | 0.39 |
| `cd4_activated_central_memory_pct` | 0.34 |
| `cd8_activated_central_memory_pct` | 0.34 |
| `cd4_cxcr3_pct` | 0.33 |

### 3.4 亚组与误差

主场景 original_GP per-subject diagnostics；描述性，不据此调参；R² 在小分组/常数组会为空；不做未经校正的多重比较。

| group | level | n | MAE | R² | bias |
|---|---|---:|---:|---:|---:|
| sex | female | 62 | 5.537 | 0.469 | -0.571 |
| sex | male | 63 | 5.367 | 0.506 | 0.147 |
| age_band | 21-30 | 26 | 6.47 | -6.32 | 6.112 |
| age_band | 31-45 | 66 | 3.613 | -0.033 | 1.217 |
| age_band | 46-66 | 33 | 8.324 | -3.822 | -8.042 |

### 3.5 负结果

- `all41`、GP_FIXED、GP_ARD、Ridge/ElasticNet/SVR/boosting/forests、alternative stability panels 未满足 adoption rule 时保留为负结果；不隐藏。
- 不报告只在某些 test fold 好看的结果；不事后改 seed、不删候选、不调 test；未取得外部验证时不声称 paper-level external validation。
- 已知 exploratory history：本队列已有探索性分析；不能回溯宣称 prospective pre-registration。

## 4. 模型

- 预处理：`StandardScaler`（每折只用 inner/outer training）；无 imputation；hard input validation；无 feature scaling leakage。
- 模型：`GaussianProcessRegressor`；isotropic RBF；`normalize_y=True`；alpha=1e-10；n_restarts_optimizer=0。
- 初始 kernel：`3.16**2 * RBF(length_scale=1) + WhiteKernel(noise_level=5)`。
- 每折/最终 hyperparameter tuning：GP kernel hyperparameters optimized per fitted training set by `fmin_l_bfgs_b`；无 test-fold optimization；n_restarts_optimizer=0；fixed random_state=42。
- 最终全量训练 kernel：`1.52**2 * RBF(length_scale=6.19) + WhiteKernel(noise_level=0.409)`。
- log_marginal_likelihood_value=-145.053555；sklearn=1.9.1；numpy=2.5.5。
- OOD：LedoitWolf Mahalanobis on standardized selected features；threshold=p99 training；输入 p1/p99 soft flags + p01/p99 + OOD + extrapolation；OOD 不保证预测失败，也不等于疾病。

## 5. 性能

### 5.1 Conditional original/production panel（panel 已指定；model/calibration 仍 nested）

| 指标 | 值 |
|---|---:|
| MAE | 5.519（subject-cluster bootstrap 95% CI 4.838–6.277） |
| RMSE | 6.959 |
| R² | 0.475 |
| Bias | -0.209 |
| Pearson / Spearman | 0.689 / 0.676 |
| fold-local mean baseline MAE | 8.173 |
| per-subject MAE | 5.451（95% CI 4.747–6.226） |
| per-subject RMSE | 6.872 |
| per-subject R² | 0.488 |
| per-subject bias | -0.209 |
| per-subject baseline MAE | 8.086 |
| repeated-OOF n | 625; per-subject n=125; per-subject repeated count=5.0 |
| per-fold diagnostics | 25 folds with MAE/RMSE/R²/bias + fitted kernel in `metrics.per_fold`; scenario-level folds in `docs/FEATURE_SELECTION.md` |

### 5.2 Conformal intervals

方法：`symmetric split-style conformal margins; repeated-CV absolute-residual calibration; finite-sample conformal quantile; production calibration on all training data; no independent external coverage claim`；symmetric ±q；absolute residuals；finite-sample `k=ceil((n+1)*coverage)`, clamp n；n_calibration=625，但 `n_calibration_independent=false`。repeated-CV residuals 不独立；outer test 不参与本折 calibration；exchangeability 仍需独立 prospective/external 验证。

| coverage | apparent calibration | width apparent | nested honest | width nested |
|---|---:|---:|---:|---:|
| 80% | 0.802 | 18.116 | — | — |
| 90% | 0.902 | 23.14 | 0.915 conditional | 24.291 conditional |
| 95% | 0.952 | 27.73 | — | — |

- `coverage_*` = apparent on residuals used to choose q*；不是 independent test coverage。
- `nested_coverage_90` = inner calibration + outer test；original/production panel pre-chosen；not external。
- Fully nested panel + calibration + model conformal 90%: coverage=0.923; width=28.633.
- Conditional original conformal 90%: coverage=0.917; width=23.953.
- 90% margins production q90=11.57；当前 synthetic/demo 不影响 calibration；用户输入不写日志。
- per-fold + sex/age-band aggregate conformal diagnostics in `artifacts/conformal.json`; no per-subject records or test-set tuning based on subgroups.

### 5.3 Explanation

- 精确 Shapley，枚举 **2048 = 2^11** 个 feature coalitions；无采样；baseline=training median；additivity `base + Σ contributions = prediction`；最大数值误差=0.0。
- Shapley 描述模型对参考背景的局部条件贡献，**不代表因果、生物机制或临床重要性**；相关特征贡献可分配依赖；OOD 下解释不保证稳定。
- Global importance=mean |Shapley| in years over in-domain training rows for the final full-data fit; no causal claim.
- k 上限 14；不用 all41 exact Shapley；不回退采样近似。

## 6. 输入面板

| 特征 | 单位 | 训练队列 p5 / 中位数 / p95 |
|---|---|---:|
| T杀伤/抑制性淋巴细胞（Ts） (`cd8_t_cells_pct`) | % | 16.1 / 34.3 / 48.58 |
| CD8⁺ T 细胞绝对计数 (`cd8_t_cells_abs`) | cells/µL | 307.8 / 640.0 / 1095.0 |
| CD8⁺ 中央记忆 T 细胞 (`cd8_central_memory_pct`) | % | 4.34 / 10.2 / 22.74 |
| CD4⁺ 活化效应记忆 T 细胞 (`cd4_activated_effector_memory_pct`) | % | 0.22 / 1.2 / 3.66 |
| CD8⁺CD122⁺ (`cd8_cd122_pct`) | % | 0.0 / 0.0 / 0.1 |
| CD8+CD27+ (`cd8_cd27_pct`) | % | 41.5 / 68.7 / 89.6 |
| CX3CR1⁻CD27⁺ (`cx3cr1_cd27_pos_pct`) | % | 31.56 / 60.0 / 84.34 |
| CD4⁺CD278⁺ (`cd4_cd278_pct`) | % | 2.318 / 6.21 / 13.942 |
| CD8⁺CXCR5⁺ (`cd8_cxcr5_pct`) | % | 0.076 / 0.59 / 2.634 |
| 经典单核细胞 (`classical_monocytes_pct`) | % | 5.032 / 7.16 / 11.034 |
| 多形核髓系细胞 (`polymorphonuclear_myeloid_pct`) | % | 0.23 / 5.29 / 61.62 |

## 7. 隐私、安全与运维

- 应用不持久化用户输入，不记录表单值/预测结果到业务日志；日志仅方法/路径/状态/延迟/模型版本；浏览器仅保存主题/语言。
- 模型 SHA256 在启动时校验；artifact schema + feature order + sklearn version + finite/range validation；model file trusted generated；read-only deployment；non-root；Docker；CI。
- 主页仅 calculation；method/FAQ/limitations/model details 在 `/model-card`；API `/api/v1/meta`、`/api/v1/predict`、`/healthz`、`/readyz`。
- 输入必须完整且无 extra keys；hard bounds；percentage parent gates；cells/µL vs %；actual age 不进入模型；chronological age validation 18–100。
- 研究/健康评估；不替代医疗专业人员；急性病、异常检验、用药、治疗等问题请联系医疗机构；不提供急救建议。

## 8. 局限性

- 单中心、横断面、健康成人 n=125；无独立外部、无 prospective、无多中心、无纵向结局、无疾病人群验证。
- 年龄 21–66；范围外外推；uncommon/OOD combinations；lab batch/method differences；sex/age subgroup checks 描述性。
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

- `uv lock` / `uv.lock` authoritative；Python 3.12.10；scikit-learn 1.9.1；model_version `2.2.0`。
- data_sha256 `5014c4030bc8c2d2…`；model_sha256 `06e0076e92b7c802…`。
- created_at `2026-12-10T06:16:05+00:00`；protocol + per-fold + scenario + conformal + schema + data audit artifacts accompany this card。
