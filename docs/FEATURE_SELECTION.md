# 论文级特征选择与模型比较（Feature-selection audit）

> 生成时间：2026-12-10T05:14:45+00:00
> 本报告只使用单中心 n=125 训练队列；**无独立外部验证**；不用于诊断、治疗或临床决策。

## 1. 固定协议

- 候选：41 个实验室指标（不含年龄、性别、编号）；不做删样、不做插补、不做 outlier removal。
- 外层验证：RepeatedKFold 5×5，seed=42；每个场景共享同一批外层折。
- Scenario set：`core`；实际 scenario count=14；`core` 不等于完整 `full` 22 scenario。
- 内层调参/选择：每个外层训练折内独立运行；内层 KFold=5，seed=0。
- 折内流程：scaling → (可选 correlation pruning) → bootstrap stability selection → model/hyperparameter tuning → scoring；外层 test 不参与任何 fit。
- GP：StandardScaler + GaussianProcessRegressor；初始 ConstantKernel(10) * RBF(1) + WhiteKernel(5)，normalize_y=True；每折优化核超参数；n_restarts_optimizer=0；无随机种子搜索。
- 非 GP：Ridge / ElasticNet / SVR / GBR-Huber（GradientBoostingRegressor loss='huber'）/ RandomForest / ExtraTrees；均只在 outer-train 内调参。
- 评分：neg_mean_absolute_error；固定 seed；不用外层测试调参。
- Stability：nested-boot=30；final-boot=100；threshold=0.7；MIN=5；MAX=12；硬上限=14；correlation prune |r|>0.85。
- 排序/tie：频率降序 → canonical 顺序 → key；不足 min 从剩余高频补足；超过 max 截断；输出恢复 canonical 顺序。
- Panel choice rule：候选生产场景中 MAE 改善 ≥ 0.5 岁、R² 不下降、paired per-subject MAE-delta 95% CI 上界 < 0；否则保留 original。

## 2. 全量数据 Schema 与可重复性

- n_samples=125；n_candidates=41；所有特征完整性、单位、门控、边界、标签、分组见 `artifacts/feature_schema.json`。
- 全量数据稳定性仅用于报告/可复现；全量数据选择不用于虚假宣称独立验证；最终生产 panel 选择受上述 nested-CV rule 约束。

## 3. 全部候选的 Lasso 选择频率（全量数据；前列不是 test-tuned）

| 特征 | key | 入选频率 |
|---|---|---:|
| CD8+ Central Memory T Cells | `cd8_central_memory_pct` | 1.000 |
| Classical Monocytes | `classical_monocytes_pct` | 0.900 |
| CD4+ Activated Effector Memory T Cells | `cd4_activated_effector_memory_pct` | 0.820 |
| CD4+CD278+ | `cd4_cd278_pct` | 0.810 |
| CD8+CD27+ | `cd8_cd27_pct` | 0.800 |
| CD8+ T Cells | `cd8_t_cells_pct` | 0.750 |
| Polymorphonuclear Myeloid Cells | `polymorphonuclear_myeloid_pct` | 0.750 |
| CX3CR1-CD27+ | `cx3cr1_cd27_pos_pct` | 0.740 |
| CD8+CXCR5+ | `cd8_cxcr5_pct` | 0.720 |
| CD8+CD122+ | `cd8_cd122_pct` | 0.710 |
| Absolute Count of CD8+ T Cells | `cd8_t_cells_abs` | 0.700 |
| CD4+ T Cells | `cd4_t_cells_pct` | 0.660 |
| Monocyte-like Myeloid Cells | `monocyte_like_myeloid_pct` | 0.620 |
| Absolute Count of B Lymphocytes | `b_lymphocytes_abs` | 0.440 |
| CD8+ Effector Memory T Cells | `cd8_effector_memory_pct` | 0.400 |
| CD8+ Activated Effector Memory T Cells | `cd8_activated_effector_memory_pct` | 0.390 |
| CD8+CD137+ | `cd8_cd137_pct` | 0.390 |
| CD4+ Activated Central Memory T Cells | `cd4_activated_central_memory_pct` | 0.340 |
| CD8+ Activated Central Memory T Cells | `cd8_activated_central_memory_pct` | 0.340 |
| CD4+CXCR3+ | `cd4_cxcr3_pct` | 0.330 |
| Absolute Count of CD45+ | `cd45_abs` | 0.330 |
| CD8+CX3CR1+ | `cd8_cx3cr1_pct` | 0.290 |
| CD8+ Naive T Cells | `cd8_naive_pct` | 0.270 |
| CD4+ Effector Memory T Cells | `cd4_effector_memory_pct` | 0.220 |
| CD4+CXCR5+ | `cd4_cxcr5_pct` | 0.220 |
| CD4+ Central Memory T Cells | `cd4_central_memory_pct` | 0.200 |
| CD8+CD39+ | `cd8_cd39_pct` | 0.190 |
| CD14+CD40+/CD14+ | `cd14_cd40_pct` | 0.150 |
| Treg | `treg_pct` | 0.140 |
| CX3CR1-CD27- | `cx3cr1_cd27_neg_pct` | 0.130 |
| CD8+PD1+ | `cd8_pd1_pct` | 0.110 |
| CD45+LIN- | `cd45_lin_neg_pct` | 0.110 |
| B Lymphocytes | `b_lymphocytes_pct` | 0.100 |
| Absolute Count of T Lymphocytes | `t_lymphocytes_abs` | 0.090 |
| NK Cells | `nk_cells_pct` | 0.040 |
| CD4+ Naive T Cells | `cd4_naive_pct` | 0.040 |
| CD27-CD28- | `cd27_cd28_neg_pct` | 0.030 |
| Absolute Count of NK Cells | `nk_cells_abs` | 0.010 |
| CD8+CD28+ | `cd8_cd28_pct` | 0.010 |
| T Lymphocytes | `t_lymphocytes_pct` | 0.000 |
| Absolute Count of CD4+ T Cells | `cd4_t_cells_abs` | 0.000 |

## 4. 嵌套验证：所有场景

指标 pooled = repeated-CV 每条重复预测；subject = 每名受试者先对重复预测取均值；CI = per-subject bootstrap；paired = vs original_GP。R² 不应超过 1；空值表示不可估计。

| 场景 | 模型 | panel source | MAE | MAE 95% CI | R² | per-subject MAE | RMSE | n_features | paired improvement | paired Δ CI | fold MAE mean ± sd |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_mean` | BaselineMean | original | 8.173 | 7.232–9.073 | -0.022 | 8.168 | 9.705 | 10.0 | -2.704 | -3.559–-1.824 | 8.173 ± 1.096 |
| `original_GP_fixed_kernel` | GP_FIXED | original | 7.331 | 6.409–8.163 | 0.142 | 7.293 | 8.895 | 10.0 | -1.829 | -2.58–-1.071 | 7.331 ± 0.968 |
| `original_GP` | GP | original | 5.519 | 4.799–6.182 | 0.494 | 5.464 | 6.827 | 10.0 | -0.0 | -0.0–-0.0 | 5.519 ± 0.786 |
| `original_GP_ARD` | GP_ARD | original | 5.633 | 4.889–6.279 | 0.478 | 5.547 | 6.938 | 10.0 | -0.083 | -0.409–0.258 | 5.633 ± 0.746 |
| `all41_GP` | GP | all | 6.27 | 5.389–6.975 | 0.337 | 6.171 | 7.819 | 41.0 | -0.707 | -1.176–-0.241 | 6.27 ± 0.857 |
| `original_Ridge` | Ridge | original | 5.969 | 5.026–6.686 | 0.364 | 5.855 | 7.659 | 10.0 | -0.391 | -0.826–0.012 | 5.969 ± 0.777 |
| `original_ElasticNet` | ElasticNet | original | 6.0 | 5.097–6.724 | 0.362 | 5.901 | 7.67 | 10.0 | -0.437 | -0.861–-0.042 | 6.0 ± 0.792 |
| `original_SVR` | SVR | original | 6.219 | 5.424–6.875 | 0.383 | 6.151 | 7.544 | 10.0 | -0.686 | -1.076–-0.285 | 6.219 ± 0.798 |
| `original_GBR_huber` | GBR-huber | original | 5.79 | 4.989–6.331 | 0.456 | 5.657 | 7.08 | 10.0 | -0.193 | -0.653–0.284 | 5.79 ± 0.83 |
| `original_RandomForest` | RandomForest | original | 5.953 | 5.225–6.617 | 0.433 | 5.905 | 7.227 | 10.0 | -0.441 | -0.952–0.076 | 5.953 ± 0.944 |
| `original_ExtraTrees` | ExtraTrees | original | 5.976 | 5.21–6.611 | 0.425 | 5.906 | 7.277 | 10.0 | -0.441 | -0.939–0.037 | 5.975 ± 0.847 |
| `nested_Lasso_stability_GP` | GP | lasso_stability | 6.602 | 5.477–7.073 | 0.266 | 6.233 | 8.224 | 7.2 | -0.769 | -1.14–-0.406 | 6.602 ± 0.843 |
| `nested_Lasso_stability_PFER_GP` | GP | lasso_stability_pfer | 7.084 | 5.737–7.491 | 0.163 | 6.602 | 8.784 | 4.56 | -1.137 | -1.654–-0.617 | 7.084 ± 1.073 |
| `nested_correlation_pruned_Lasso_stability_GP` | GP | correlation_pruned_lasso_stability | 6.402 | 5.38–6.933 | 0.312 | 6.112 | 7.964 | 7.56 | -0.648 | -1.018–-0.29 | 6.402 ± 0.858 |

### Conditional original vs fully nested

- **Conditional original_GP**（panel 已指定；仍在每个 outer-train 内做 GP 超参数调整）：MAE=5.519，R²=0.494，subject MAE=5.464。
- **Fully nested `nested_Lasso_stability_GP`**（每折重新选择 + 调参）：MAE=6.602，R²=0.266，subject MAE=6.233，ΔMAE vs original=0.769。
- **Fully nested `nested_Lasso_stability_PFER_GP`**（每折重新选择 + 调参）：MAE=7.084，R²=0.163，subject MAE=6.602，ΔMAE vs original=1.137。
- **Fully nested `nested_correlation_pruned_Lasso_stability_GP`**（每折重新选择 + 调参）：MAE=6.402，R²=0.312，subject MAE=6.112，ΔMAE vs original=0.648。

> **偏差说明**：original panel 是在同一队列上先前选出的，其 conditional 分数偏乐观；original vs nested 的差值不能证明 original 更优。下面的程序级比较才是可公平解释的部分。

### 程序级公平比较（fully nested procedures）

- 准则：lowest per-subject MAE among fully nested procedures; if paired 95% CI vs the point-estimate leader includes zero, prefer the smaller mean panel; then pre-declared order。
- Point-estimate leader：`nested_correlation_pruned_Lasso_stability_GP`；与其 paired 95% CI 不可区分的程序：['nested_Lasso_stability_GP']。
- **Recommended procedure**：`nested_Lasso_stability_GP`；per-subject MAE=6.233，pooled MAE=6.602。

| procedure | k | MAE | R² | per-subject MAE |
|---|---:|---:|---:|---:|
| `nested_correlation_pruned_Lasso_stability_GP` | 7.56 | 6.402 | 0.312 | 6.112 |
| `nested_Lasso_stability_GP` | 7.2 | 6.602 | 0.266 | 6.233 |
| `nested_Lasso_stability_PFER_GP` | 4.56 | 7.084 | 0.163 | 6.602 |

> 程序级比较仍是内部 repeated-CV，不是外部验证；推荐程序不等于已证明临床更优。

## 5. Fold-local panel stability

| method | chosen-panel frequency per outer fold | size mean (min–max) |
|---|---:|---:|
### lasso_stability

Panel size mean=7.2; min=5; max=12.

| feature | key | frequency |
|---|---|---:|
| CD8+ Central Memory T Cells | `cd8_central_memory_pct` | 1.0 |
| CD4+ Activated Effector Memory T Cells | `cd4_activated_effector_memory_pct` | 0.64 |
| CD4+CD278+ | `cd4_cd278_pct` | 0.6 |
| Classical Monocytes | `classical_monocytes_pct` | 0.6 |
| CD8+CD27+ | `cd8_cd27_pct` | 0.48 |
| Polymorphonuclear Myeloid Cells | `polymorphonuclear_myeloid_pct` | 0.48 |
| CD8+CD122+ | `cd8_cd122_pct` | 0.44 |
| Absolute Count of CD8+ T Cells | `cd8_t_cells_abs` | 0.44 |
| CD8+ T Cells | `cd8_t_cells_pct` | 0.44 |
| CX3CR1-CD27+ | `cx3cr1_cd27_pos_pct` | 0.44 |
| CD4+ T Cells | `cd4_t_cells_pct` | 0.36 |
| CD8+CXCR5+ | `cd8_cxcr5_pct` | 0.28 |
| Monocyte-like Myeloid Cells | `monocyte_like_myeloid_pct` | 0.2 |
| Absolute Count of CD45+ | `cd45_abs` | 0.12 |
| CD8+CD137+ | `cd8_cd137_pct` | 0.12 |
| CD8+CX3CR1+ | `cd8_cx3cr1_pct` | 0.12 |
| Absolute Count of B Lymphocytes | `b_lymphocytes_abs` | 0.08 |
| CD8+ Activated Central Memory T Cells | `cd8_activated_central_memory_pct` | 0.08 |
| CD8+ Activated Effector Memory T Cells | `cd8_activated_effector_memory_pct` | 0.08 |
| CD4+ Activated Central Memory T Cells | `cd4_activated_central_memory_pct` | 0.04 |
| CD4+ Central Memory T Cells | `cd4_central_memory_pct` | 0.04 |
| CD8+ Effector Memory T Cells | `cd8_effector_memory_pct` | 0.04 |
| CD8+ Naive T Cells | `cd8_naive_pct` | 0.04 |
| CX3CR1-CD27- | `cx3cr1_cd27_neg_pct` | 0.04 |
| B Lymphocytes | `b_lymphocytes_pct` | 0.0 |
| CD14+CD40+/CD14+ | `cd14_cd40_pct` | 0.0 |
| CD27-CD28- | `cd27_cd28_neg_pct` | 0.0 |
| CD45+LIN- | `cd45_lin_neg_pct` | 0.0 |
| CD4+CXCR3+ | `cd4_cxcr3_pct` | 0.0 |
| CD4+CXCR5+ | `cd4_cxcr5_pct` | 0.0 |
| CD4+ Effector Memory T Cells | `cd4_effector_memory_pct` | 0.0 |
| CD4+ Naive T Cells | `cd4_naive_pct` | 0.0 |
| Absolute Count of CD4+ T Cells | `cd4_t_cells_abs` | 0.0 |
| CD8+CD28+ | `cd8_cd28_pct` | 0.0 |
| CD8+CD39+ | `cd8_cd39_pct` | 0.0 |
| CD8+PD1+ | `cd8_pd1_pct` | 0.0 |
| Absolute Count of NK Cells | `nk_cells_abs` | 0.0 |
| NK Cells | `nk_cells_pct` | 0.0 |
| Absolute Count of T Lymphocytes | `t_lymphocytes_abs` | 0.0 |
| T Lymphocytes | `t_lymphocytes_pct` | 0.0 |
| Treg | `treg_pct` | 0.0 |

### lasso_stability_pfer

Panel size mean=4.56; min=2; max=5.

| feature | key | frequency |
|---|---|---:|
| CD8+ Central Memory T Cells | `cd8_central_memory_pct` | 1.0 |
| CD4+ Activated Effector Memory T Cells | `cd4_activated_effector_memory_pct` | 0.48 |
| Classical Monocytes | `classical_monocytes_pct` | 0.48 |
| CD4+CD278+ | `cd4_cd278_pct` | 0.4 |
| CD8+CD27+ | `cd8_cd27_pct` | 0.4 |
| Absolute Count of CD8+ T Cells | `cd8_t_cells_abs` | 0.32 |
| CD4+ T Cells | `cd4_t_cells_pct` | 0.24 |
| CX3CR1-CD27+ | `cx3cr1_cd27_pos_pct` | 0.24 |
| CD8+CD122+ | `cd8_cd122_pct` | 0.2 |
| Polymorphonuclear Myeloid Cells | `polymorphonuclear_myeloid_pct` | 0.2 |
| CD8+ T Cells | `cd8_t_cells_pct` | 0.16 |
| Absolute Count of CD45+ | `cd45_abs` | 0.08 |
| CD8+CXCR5+ | `cd8_cxcr5_pct` | 0.08 |
| Monocyte-like Myeloid Cells | `monocyte_like_myeloid_pct` | 0.08 |
| Absolute Count of B Lymphocytes | `b_lymphocytes_abs` | 0.04 |
| CD4+ Activated Central Memory T Cells | `cd4_activated_central_memory_pct` | 0.04 |
| CD8+ Activated Central Memory T Cells | `cd8_activated_central_memory_pct` | 0.04 |
| CD8+ Activated Effector Memory T Cells | `cd8_activated_effector_memory_pct` | 0.04 |
| CD8+CX3CR1+ | `cd8_cx3cr1_pct` | 0.04 |
| B Lymphocytes | `b_lymphocytes_pct` | 0.0 |
| CD14+CD40+/CD14+ | `cd14_cd40_pct` | 0.0 |
| CD27-CD28- | `cd27_cd28_neg_pct` | 0.0 |
| CD45+LIN- | `cd45_lin_neg_pct` | 0.0 |
| CD4+ Central Memory T Cells | `cd4_central_memory_pct` | 0.0 |
| CD4+CXCR3+ | `cd4_cxcr3_pct` | 0.0 |
| CD4+CXCR5+ | `cd4_cxcr5_pct` | 0.0 |
| CD4+ Effector Memory T Cells | `cd4_effector_memory_pct` | 0.0 |
| CD4+ Naive T Cells | `cd4_naive_pct` | 0.0 |
| Absolute Count of CD4+ T Cells | `cd4_t_cells_abs` | 0.0 |
| CD8+CD137+ | `cd8_cd137_pct` | 0.0 |
| CD8+CD28+ | `cd8_cd28_pct` | 0.0 |
| CD8+CD39+ | `cd8_cd39_pct` | 0.0 |
| CD8+ Effector Memory T Cells | `cd8_effector_memory_pct` | 0.0 |
| CD8+ Naive T Cells | `cd8_naive_pct` | 0.0 |
| CD8+PD1+ | `cd8_pd1_pct` | 0.0 |
| CX3CR1-CD27- | `cx3cr1_cd27_neg_pct` | 0.0 |
| Absolute Count of NK Cells | `nk_cells_abs` | 0.0 |
| NK Cells | `nk_cells_pct` | 0.0 |
| Absolute Count of T Lymphocytes | `t_lymphocytes_abs` | 0.0 |
| T Lymphocytes | `t_lymphocytes_pct` | 0.0 |
| Treg | `treg_pct` | 0.0 |

### elasticnet_stability

Panel size mean=None; min=None; max=None.

| feature | key | frequency |
|---|---|---:|
| Absolute Count of B Lymphocytes | `b_lymphocytes_abs` | 0.0 |
| B Lymphocytes | `b_lymphocytes_pct` | 0.0 |
| CD14+CD40+/CD14+ | `cd14_cd40_pct` | 0.0 |
| CD27-CD28- | `cd27_cd28_neg_pct` | 0.0 |
| Absolute Count of CD45+ | `cd45_abs` | 0.0 |
| CD45+LIN- | `cd45_lin_neg_pct` | 0.0 |
| CD4+ Activated Central Memory T Cells | `cd4_activated_central_memory_pct` | 0.0 |
| CD4+ Activated Effector Memory T Cells | `cd4_activated_effector_memory_pct` | 0.0 |
| CD4+CD278+ | `cd4_cd278_pct` | 0.0 |
| CD4+ Central Memory T Cells | `cd4_central_memory_pct` | 0.0 |
| CD4+CXCR3+ | `cd4_cxcr3_pct` | 0.0 |
| CD4+CXCR5+ | `cd4_cxcr5_pct` | 0.0 |
| CD4+ Effector Memory T Cells | `cd4_effector_memory_pct` | 0.0 |
| CD4+ Naive T Cells | `cd4_naive_pct` | 0.0 |
| Absolute Count of CD4+ T Cells | `cd4_t_cells_abs` | 0.0 |
| CD4+ T Cells | `cd4_t_cells_pct` | 0.0 |
| CD8+ Activated Central Memory T Cells | `cd8_activated_central_memory_pct` | 0.0 |
| CD8+ Activated Effector Memory T Cells | `cd8_activated_effector_memory_pct` | 0.0 |
| CD8+CD122+ | `cd8_cd122_pct` | 0.0 |
| CD8+CD137+ | `cd8_cd137_pct` | 0.0 |
| CD8+CD27+ | `cd8_cd27_pct` | 0.0 |
| CD8+CD28+ | `cd8_cd28_pct` | 0.0 |
| CD8+CD39+ | `cd8_cd39_pct` | 0.0 |
| CD8+ Central Memory T Cells | `cd8_central_memory_pct` | 0.0 |
| CD8+CX3CR1+ | `cd8_cx3cr1_pct` | 0.0 |
| CD8+CXCR5+ | `cd8_cxcr5_pct` | 0.0 |
| CD8+ Effector Memory T Cells | `cd8_effector_memory_pct` | 0.0 |
| CD8+ Naive T Cells | `cd8_naive_pct` | 0.0 |
| CD8+PD1+ | `cd8_pd1_pct` | 0.0 |
| Absolute Count of CD8+ T Cells | `cd8_t_cells_abs` | 0.0 |
| CD8+ T Cells | `cd8_t_cells_pct` | 0.0 |
| Classical Monocytes | `classical_monocytes_pct` | 0.0 |
| CX3CR1-CD27- | `cx3cr1_cd27_neg_pct` | 0.0 |
| CX3CR1-CD27+ | `cx3cr1_cd27_pos_pct` | 0.0 |
| Monocyte-like Myeloid Cells | `monocyte_like_myeloid_pct` | 0.0 |
| Absolute Count of NK Cells | `nk_cells_abs` | 0.0 |
| NK Cells | `nk_cells_pct` | 0.0 |
| Polymorphonuclear Myeloid Cells | `polymorphonuclear_myeloid_pct` | 0.0 |
| Absolute Count of T Lymphocytes | `t_lymphocytes_abs` | 0.0 |
| T Lymphocytes | `t_lymphocytes_pct` | 0.0 |
| Treg | `treg_pct` | 0.0 |

### correlation_pruned_lasso_stability

Panel size mean=7.56; min=5; max=12.

| feature | key | frequency |
|---|---|---:|
| CD8+ Central Memory T Cells | `cd8_central_memory_pct` | 1.0 |
| CX3CR1-CD27+ | `cx3cr1_cd27_pos_pct` | 0.8 |
| CD4+ Activated Effector Memory T Cells | `cd4_activated_effector_memory_pct` | 0.68 |
| CD8+ T Cells | `cd8_t_cells_pct` | 0.6 |
| CD4+CD278+ | `cd4_cd278_pct` | 0.56 |
| Classical Monocytes | `classical_monocytes_pct` | 0.56 |
| CD8+CD122+ | `cd8_cd122_pct` | 0.48 |
| Polymorphonuclear Myeloid Cells | `polymorphonuclear_myeloid_pct` | 0.48 |
| CD4+ T Cells | `cd4_t_cells_pct` | 0.44 |
| Absolute Count of CD8+ T Cells | `cd8_t_cells_abs` | 0.36 |
| CD8+CXCR5+ | `cd8_cxcr5_pct` | 0.32 |
| CD8+CD27+ | `cd8_cd27_pct` | 0.2 |
| Monocyte-like Myeloid Cells | `monocyte_like_myeloid_pct` | 0.2 |
| Absolute Count of CD45+ | `cd45_abs` | 0.12 |
| CD8+ Activated Central Memory T Cells | `cd8_activated_central_memory_pct` | 0.12 |
| Absolute Count of B Lymphocytes | `b_lymphocytes_abs` | 0.08 |
| CD4+ Activated Central Memory T Cells | `cd4_activated_central_memory_pct` | 0.08 |
| CD8+CD137+ | `cd8_cd137_pct` | 0.08 |
| CX3CR1-CD27- | `cx3cr1_cd27_neg_pct` | 0.08 |
| Absolute Count of T Lymphocytes | `t_lymphocytes_abs` | 0.08 |
| CD4+ Central Memory T Cells | `cd4_central_memory_pct` | 0.04 |
| CD4+CXCR3+ | `cd4_cxcr3_pct` | 0.04 |
| CD8+ Activated Effector Memory T Cells | `cd8_activated_effector_memory_pct` | 0.04 |
| CD8+CX3CR1+ | `cd8_cx3cr1_pct` | 0.04 |
| CD8+ Effector Memory T Cells | `cd8_effector_memory_pct` | 0.04 |
| CD8+ Naive T Cells | `cd8_naive_pct` | 0.04 |
| B Lymphocytes | `b_lymphocytes_pct` | 0.0 |
| CD14+CD40+/CD14+ | `cd14_cd40_pct` | 0.0 |
| CD27-CD28- | `cd27_cd28_neg_pct` | 0.0 |
| CD45+LIN- | `cd45_lin_neg_pct` | 0.0 |
| CD4+CXCR5+ | `cd4_cxcr5_pct` | 0.0 |
| CD4+ Effector Memory T Cells | `cd4_effector_memory_pct` | 0.0 |
| CD4+ Naive T Cells | `cd4_naive_pct` | 0.0 |
| Absolute Count of CD4+ T Cells | `cd4_t_cells_abs` | 0.0 |
| CD8+CD28+ | `cd8_cd28_pct` | 0.0 |
| CD8+CD39+ | `cd8_cd39_pct` | 0.0 |
| CD8+PD1+ | `cd8_pd1_pct` | 0.0 |
| Absolute Count of NK Cells | `nk_cells_abs` | 0.0 |
| NK Cells | `nk_cells_pct` | 0.0 |
| T Lymphocytes | `t_lymphocytes_pct` | 0.0 |
| Treg | `treg_pct` | 0.0 |

### correlation_pruned_elasticnet_stability

Panel size mean=None; min=None; max=None.

| feature | key | frequency |
|---|---|---:|
| Absolute Count of B Lymphocytes | `b_lymphocytes_abs` | 0.0 |
| B Lymphocytes | `b_lymphocytes_pct` | 0.0 |
| CD14+CD40+/CD14+ | `cd14_cd40_pct` | 0.0 |
| CD27-CD28- | `cd27_cd28_neg_pct` | 0.0 |
| Absolute Count of CD45+ | `cd45_abs` | 0.0 |
| CD45+LIN- | `cd45_lin_neg_pct` | 0.0 |
| CD4+ Activated Central Memory T Cells | `cd4_activated_central_memory_pct` | 0.0 |
| CD4+ Activated Effector Memory T Cells | `cd4_activated_effector_memory_pct` | 0.0 |
| CD4+CD278+ | `cd4_cd278_pct` | 0.0 |
| CD4+ Central Memory T Cells | `cd4_central_memory_pct` | 0.0 |
| CD4+CXCR3+ | `cd4_cxcr3_pct` | 0.0 |
| CD4+CXCR5+ | `cd4_cxcr5_pct` | 0.0 |
| CD4+ Effector Memory T Cells | `cd4_effector_memory_pct` | 0.0 |
| CD4+ Naive T Cells | `cd4_naive_pct` | 0.0 |
| Absolute Count of CD4+ T Cells | `cd4_t_cells_abs` | 0.0 |
| CD4+ T Cells | `cd4_t_cells_pct` | 0.0 |
| CD8+ Activated Central Memory T Cells | `cd8_activated_central_memory_pct` | 0.0 |
| CD8+ Activated Effector Memory T Cells | `cd8_activated_effector_memory_pct` | 0.0 |
| CD8+CD122+ | `cd8_cd122_pct` | 0.0 |
| CD8+CD137+ | `cd8_cd137_pct` | 0.0 |
| CD8+CD27+ | `cd8_cd27_pct` | 0.0 |
| CD8+CD28+ | `cd8_cd28_pct` | 0.0 |
| CD8+CD39+ | `cd8_cd39_pct` | 0.0 |
| CD8+ Central Memory T Cells | `cd8_central_memory_pct` | 0.0 |
| CD8+CX3CR1+ | `cd8_cx3cr1_pct` | 0.0 |
| CD8+CXCR5+ | `cd8_cxcr5_pct` | 0.0 |
| CD8+ Effector Memory T Cells | `cd8_effector_memory_pct` | 0.0 |
| CD8+ Naive T Cells | `cd8_naive_pct` | 0.0 |
| CD8+PD1+ | `cd8_pd1_pct` | 0.0 |
| Absolute Count of CD8+ T Cells | `cd8_t_cells_abs` | 0.0 |
| CD8+ T Cells | `cd8_t_cells_pct` | 0.0 |
| Classical Monocytes | `classical_monocytes_pct` | 0.0 |
| CX3CR1-CD27- | `cx3cr1_cd27_neg_pct` | 0.0 |
| CX3CR1-CD27+ | `cx3cr1_cd27_pos_pct` | 0.0 |
| Monocyte-like Myeloid Cells | `monocyte_like_myeloid_pct` | 0.0 |
| Absolute Count of NK Cells | `nk_cells_abs` | 0.0 |
| NK Cells | `nk_cells_pct` | 0.0 |
| Polymorphonuclear Myeloid Cells | `polymorphonuclear_myeloid_pct` | 0.0 |
| Absolute Count of T Lymphocytes | `t_lymphocytes_abs` | 0.0 |
| T Lymphocytes | `t_lymphocytes_pct` | 0.0 |
| Treg | `treg_pct` | 0.0 |

## 6. Per-fold results

完整每折 selected keys、MAE/RMSE/R²/bias、内层 best params、GP fitted kernel、per-subject/conditional diagnostics 见 `artifacts/feature_selection.json`。下表列出 original_GP 与主要 nested scenario。

### original_GP

| repeat | fold | MAE | RMSE | R² | n_features |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 6.632 | 7.989 | 0.435 | 10 |
| 1 | 2 | 5.947 | 7.227 | 0.527 | 10 |
| 1 | 3 | 5.791 | 6.604 | 0.631 | 10 |
| 1 | 4 | 4.31 | 5.476 | 0.515 | 10 |
| 1 | 5 | 4.451 | 5.975 | 0.356 | 10 |
| 2 | 1 | 4.968 | 6.556 | 0.296 | 10 |
| 2 | 2 | 6.462 | 7.488 | 0.497 | 10 |
| 2 | 3 | 5.835 | 7.49 | 0.147 | 10 |
| 2 | 4 | 5.42 | 6.372 | 0.602 | 10 |
| 2 | 5 | 5.128 | 6.269 | 0.547 | 10 |
| 3 | 1 | 4.384 | 6.02 | 0.419 | 10 |
| 3 | 2 | 6.584 | 7.702 | 0.555 | 10 |
| 3 | 3 | 5.724 | 7.058 | 0.008 | 10 |
| 3 | 4 | 5.09 | 6.289 | 0.585 | 10 |
| 3 | 5 | 6.149 | 7.788 | 0.368 | 10 |
| 4 | 1 | 4.588 | 6.206 | 0.393 | 10 |
| 4 | 2 | 6.096 | 7.018 | 0.596 | 10 |
| 4 | 3 | 6.651 | 8.097 | 0.423 | 10 |
| 4 | 4 | 5.018 | 6.302 | 0.378 | 10 |
| 4 | 5 | 5.017 | 5.974 | 0.538 | 10 |
| 5 | 1 | 5.869 | 7.091 | 0.498 | 10 |
| 5 | 2 | 6.279 | 7.695 | 0.115 | 10 |
| 5 | 3 | 3.982 | 4.85 | 0.673 | 10 |
| 5 | 4 | 5.697 | 6.946 | 0.593 | 10 |
| 5 | 5 | 5.899 | 7.009 | 0.477 | 10 |

### nested_Lasso_stability_GP

| repeat | fold | MAE | RMSE | R² | n_features |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 6.997 | 9.249 | 0.243 | 11 |
| 1 | 2 | 7.164 | 8.75 | 0.306 | 5 |
| 1 | 3 | 6.192 | 7.725 | 0.495 | 5 |
| 1 | 4 | 5.312 | 6.46 | 0.325 | 8 |
| 1 | 5 | 6.482 | 7.638 | -0.053 | 5 |
| 2 | 1 | 5.864 | 7.765 | 0.012 | 8 |
| 2 | 2 | 6.587 | 7.866 | 0.445 | 10 |
| 2 | 3 | 7.345 | 9.114 | -0.263 | 5 |
| 2 | 4 | 6.889 | 8.026 | 0.369 | 5 |
| 2 | 5 | 7.083 | 8.207 | 0.224 | 5 |
| 3 | 1 | 5.537 | 7.019 | 0.21 | 8 |
| 3 | 2 | 7.448 | 8.878 | 0.409 | 7 |
| 3 | 3 | 7.408 | 9.644 | -0.852 | 9 |
| 3 | 4 | 4.738 | 5.842 | 0.642 | 5 |
| 3 | 5 | 7.7 | 9.88 | -0.017 | 8 |
| 4 | 1 | 5.212 | 6.361 | 0.362 | 9 |
| 4 | 2 | 6.808 | 8.496 | 0.408 | 12 |
| 4 | 3 | 7.831 | 9.662 | 0.178 | 7 |
| 4 | 4 | 7.127 | 8.513 | -0.135 | 8 |
| 4 | 5 | 7.44 | 9.063 | -0.063 | 5 |
| 5 | 1 | 6.929 | 8.72 | 0.241 | 9 |
| 5 | 2 | 6.274 | 8.178 | -0.0 | 5 |
| 5 | 3 | 5.434 | 6.963 | 0.326 | 5 |
| 5 | 4 | 6.392 | 7.669 | 0.503 | 8 |
| 5 | 5 | 6.863 | 8.274 | 0.271 | 8 |

### nested_correlation_pruned_Lasso_stability_GP

| repeat | fold | MAE | RMSE | R² | n_features |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 6.684 | 8.249 | 0.398 | 9 |
| 1 | 2 | 6.927 | 8.595 | 0.33 | 8 |
| 1 | 3 | 6.644 | 8.505 | 0.388 | 5 |
| 1 | 4 | 5.312 | 6.46 | 0.325 | 8 |
| 1 | 5 | 6.204 | 7.52 | -0.021 | 5 |
| 2 | 1 | 5.864 | 7.765 | 0.012 | 8 |
| 2 | 2 | 6.587 | 7.866 | 0.445 | 10 |
| 2 | 3 | 7.345 | 9.114 | -0.263 | 5 |
| 2 | 4 | 6.841 | 7.916 | 0.386 | 5 |
| 2 | 5 | 7.083 | 8.207 | 0.224 | 5 |
| 3 | 1 | 5.272 | 6.83 | 0.252 | 8 |
| 3 | 2 | 7.5 | 8.691 | 0.433 | 10 |
| 3 | 3 | 7.408 | 9.644 | -0.852 | 9 |
| 3 | 4 | 4.989 | 5.949 | 0.629 | 5 |
| 3 | 5 | 7.972 | 10.06 | -0.054 | 7 |
| 4 | 1 | 5.212 | 6.361 | 0.362 | 9 |
| 4 | 2 | 6.816 | 8.28 | 0.438 | 12 |
| 4 | 3 | 7.451 | 9.331 | 0.234 | 7 |
| 4 | 4 | 5.22 | 6.576 | 0.323 | 10 |
| 4 | 5 | 6.012 | 7.173 | 0.334 | 5 |
| 5 | 1 | 6.706 | 8.211 | 0.327 | 9 |
| 5 | 2 | 6.653 | 8.513 | -0.084 | 5 |
| 5 | 3 | 5.242 | 6.678 | 0.38 | 7 |
| 5 | 4 | 6.392 | 7.669 | 0.503 | 8 |
| 5 | 5 | 5.724 | 7.204 | 0.447 | 10 |

## 7. Conformal comparison

| evaluation | coverage target | observed coverage | width | n |
|---|---:|---:|---:|---:|
| conditional original + nested calibration | 0.90 | 0.917 | 23.953 | 625 |
| fully nested panel + calibration + model | 0.90 | 0.923 | 28.633 | 625 |

internal repeated-CV conformal diagnostics; conditional vs fully nested; no independent external coverage claim

## 8. Subgroup diagnostics (original_GP; per-subject repeated-CV aggregate)

### sex

| level | n | MAE | RMSE | R² | bias |
|---|---:|---:|---:|---:|---:|
| female | 62 | 5.577 | 6.806 | 0.502 | -0.516 |
| male | 63 | 5.353 | 6.698 | 0.509 | 0.072 |

### age_band

| level | n | MAE | RMSE | R² | bias |
|---|---:|---:|---:|---:|---:|
| 21-30 | 26 | 6.706 | 7.734 | -6.607 | 6.382 |
| 31-45 | 66 | 3.729 | 4.743 | -0.055 | 0.92 |
| 46-66 | 33 | 7.955 | 8.974 | -3.341 | -7.701 |

## 9. Negative results

- Original_GP MAE=5.519，R²=0.494；better raw point estimate scenarios=none。
- Worse-MAE scenarios=baseline_mean, original_GP_fixed_kernel, original_GP_ARD, all41_GP, original_Ridge, original_ElasticNet, original_SVR, original_GBR_huber, original_RandomForest, original_ExtraTrees, nested_Lasso_stability_GP, nested_Lasso_stability_PFER_GP, nested_correlation_pruned_Lasso_stability_GP。若 raw point estimate更好但未满足 paired + R² + improvement rule，不能宣称可信提升。
- all41_GP、GP_FIXED、GP_ARD、其他模型、stability panels 的负结果全部保留；没有因 test score 删除候选或改 seed。
- 未见结果不等于无预测价值；小样本、单中心、横断面和先前探索性分析限制可推断性。

## 10. 决策

**采用新面板（adopt_fully_nested_panel）**

用户明确要求采用 Method B：以程序级比较推荐程序 `nested_Lasso_stability_GP` 的全量重选 panel 作为生产面板。该决定遵循预先声明的 per-subject MAE + parsimony 规则，不代表 prior original panel 已被证明更差；无外部验证；采纳程序的 nested 估计仍需与最终全量 conditional 指标分开报告。

选中面板：

`cd8_t_cells_pct`, `cd8_t_cells_abs`, `cd8_central_memory_pct`, `cd4_activated_effector_memory_pct`, `cd8_cd122_pct`, `cd8_cd27_pct`, `cx3cr1_cd27_pos_pct`, `cd4_cd278_pct`, `cd8_cxcr5_pct`, `classical_monocytes_pct`, `polymorphonuclear_myeloid_pct`

## 11. 采纳记录（Method B）

- 采纳时间：2026-12-10T05:48:57+00:00
- 采纳程序：`nested_Lasso_stability_GP`（panel source `lasso_stability`）
- 最终 k=11；全量 bootstrap=100
- 依据：User explicitly requested Method B after the procedure-level comparison. The recommended procedure is the pre-specified per-subject MAE + parsimony choice; it is the best reproducible selection procedure among those compared, not a proof of clinical superiority.
- 偏差说明：The original panel was chosen on this same cohort, so its conditional score is optimistically biased. Adopting a nested procedure does not prove the prior panel is worse.
- 外部验证：none
- 该程序的 nested 估计：MAE=6.602，per-subject MAE=6.233

最终面板：

`cd8_t_cells_pct`, `cd8_t_cells_abs`, `cd8_central_memory_pct`, `cd4_activated_effector_memory_pct`, `cd8_cd122_pct`, `cd8_cd27_pct`, `cx3cr1_cd27_pos_pct`, `cd4_cd278_pct`, `cd8_cxcr5_pct`, `classical_monocytes_pct`, `polymorphonuclear_myeloid_pct`
