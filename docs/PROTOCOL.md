# Paper-level validation protocol

This document is the reproducible protocol for the **v2.2.0 paper-level panel re-audit**. It is a *within-cohort* rigorous validation protocol, not retrospective prospective pre-registration and not external clinical validation. Exploratory analyses on this cohort occurred before this rebuild; no independent test cohort is claimed.

## 1. Scope and claims

- **Question:** On the fixed 125-subject single-centre cross-sectional healthy-adult cohort, can any defensible panel/model scenario improve repeated-CV prediction of chronological age over the original 10-marker Gaussian process, without leakage?
- **Candidates:** all 41 canonical `RAW_TO_KEY` laboratory markers; no age, sex, subject id, date, raw identifier, diagnosis, treatment, or generated clinical feature.
- **Outcome:** chronological age in years; observed range 21–66; no disease outcome.
- **Allowed conclusions:** internal repeated-CV performance, conditional vs fully nested comparison, fold-local selection/stability, paired uncertainty, conformal diagnostics, OOD/Shapley behaviour, negative results, reproducibility.
- **Forbidden conclusions:** diagnosis, treatment, prospective or external validation, clinical utility, causality, biological mechanism, proof that a marker is causally irrelevant, independent test-set performance, perfect calibration for every person/subgroup/centre, or “paper-level external validation”.
- **Disclaimer:** research/wellness assessment only; not diagnosis or treatment advice.

## 2. Data contract

- Input CSV is local-only `data/immune_age_deidentified.csv`; raw `data/private/` is local-only; neither is committed.
- n=125; no duplicated modelling decisions based on raw identifiers; original names/dates/serials removed; rows shuffled; research IDs reassigned; no new subjects added.
- Complete numeric candidate matrix; no imputation; no test rows used to fill missing values; no outlier deletion; no class balancing; no test-set scaling; no test-set feature removal.
- `training.features.FEATURE_SPECS` is the single schema. Verify all 41 keys, unique stable keys/labels, `label_zh`, `label_en`, `unit`, `group`, `gating`, `hard_min`, `hard_max`, `allow_zero`, `step`; verify observed range within hard bounds; verify percentage denominator and cells/µL vs % against original lab report. Hard bounds are input safeguards, not clipping.
- Original percentage gating is not inferred from a key; exact parent population follows original lab report. `CD14+CD40+/CD14+` means CD14+CD40+ numerator over CD14+ denominator; `CD45+LIN-` is CD45+ lineage-negative numerator over CD45+ denominator; other percentage panels require their listed CD4+/CD8+/lymphocyte/monocyte-myeloid parent.
- No sex, age, chronological-age acceleration, or derived leakage feature is a predictor; no random-state searching.

## 3. Fixed splitting and seeds

- **Outer evaluation:** `RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)`; 25 outer test folds; 625 repeated-OOF predictions; 125 subjects ×5 test repetitions; no random re-split searching.
- **Inner selection/tuning/calibration:** inside each outer-train only.
- **Inner hyperparameter CV:** `KFold(n_splits=5, shuffle=True, random_state=0)` for Ridge, ElasticNet, SVR, GBR-Huber, RandomForest, ExtraTrees; inner CV splits for LassoCV / ElasticNetCV are generated inside training only.
- **Conformal inner CV:** `KFold(n_splits=5, shuffle=True, random_state=0)` inside each outer-train.
- **Conformal evaluation:** same outer repeated-CV; 90% symmetric intervals.
- **Bootstrap:** fixed `numpy.default_rng`; per-fold fixed seed offsets `42 + fold`; bootstrap hyperparameter randomness is not searched. Full-data seed=42. Subject-cluster bootstrap CIs use seed=42; B=2000 for production `training.train`, `nested-boot` / `boot` explicitly control audit runs.
- **Reproducibility:** fixed `random_state=42`, no random-state searching, no test-set tuning, no test-score-driven candidate removal, no post-hoc rescue. Record sklearn/numpy/Python versions, data SHA256, artifact SHA256, per-fold outputs, hyperparameters, fitted kernels, convergence diagnostics, negative results. `created_at` differs; numerical outputs are checked separately for reproducibility.
- **Scenario sets:** `full` (default; 22 scenarios); `core` (13; no claim full coverage); `minimal` (3: baseline_mean + original_GP + nested_Lasso_stability_GP; no claim model/stability coverage). A practical bounded run is `uv run python -m training.select_features --scenario-set core --nested-boot 30 --boot 100`, then `uv run python -m training.train`; a truly low-compute run uses `minimal`, lower bootstrap, and `--skip-conformal` for this stage; `training.train` still evaluates its conditional conformal calibration. No reduced mode may be described as `full`, maximal paper-level, or externally validated. `scenario_set`, actual `scenario_count`, `nested-boot`, `boot`, and conformal scope are recorded in artifacts. Worker count is capped at four and can be reduced with `IMMUNE_AGE_N_JOBS=1|2`; no nested `n_jobs=-1`.

## 4. Leakage prevention

For every outer fold, **fit only on outer-train**; transform only outer-test with statistics learned on outer-train; choose correlation-pruned panels using outer-train only; compute univariate relevance using outer-train target only; run scaler + LassoCV / ElasticNetCV on outer-train only; bootstrap only outer-train rows; run inner-CV hyperparameter tuning on outer-train only; tune GP kernel hyperparameters on outer-train only; compute conformal residuals using inner held-out predictions generated inside outer-train only; evaluate only after q, panel, scaling, model, hyperparameters are fixed. Outer test must not influence thresholds, panel size, features, kernels, regularization, model choice for that fold, calibration q, OOD center/precision/threshold for evaluation claims, or output processing based on test performance.

Conditional scenarios hold panel pre-specified, but still require model + calibration inside training folds; fully nested scenarios additionally re-select panel per fold. Full-data selection/training/calibration for final deployment occurs only after protocol lock; it is not used to revise inner-CV scores retrospectively. **Final production metrics are not independent test metrics.**

## 5. Pre-specified panels

1. `original`: original ten `PANEL_KEYS`, comparator.
2. `all`: all 41, diagnostic only; cannot use exact Shapley (k>14); no production adoption without separate exact explanation constraint.
3. `lasso_stability`: standardize outer-train; `LassoCV` selects alpha on outer-train with inner CV; bootstrap Lasso; choose nonzero frequency panel.
4. `lasso_stability_pfer`: same bootstrap frequencies, but the panel size is error-controlled: with `threshold=0.70` and `PFER_target=2`, `q_max=floor(sqrt(PFER*(2*pi-1)*p))`; if more than `q_max` features pass, the top `q_max` by the deterministic rank are kept. Because the kept set is a subset of the thresholded set, the Meinshausen-Bühlmann bound `q^2/((2*pi-1)*p)` still applies and is recorded. If nothing passes, top-1 fallback is recorded and the guarantee is marked not maintained.
5. `elasticnet_stability`: standardize outer-train; `ElasticNetCV` selects alpha + l1_ratio on outer-train; bootstrap ElasticNet; choose nonzero panel.
6. `correlation_pruned_lasso_stability`: greedily remove correlated features using outer-train Pearson correlation; retain feature with stronger absolute outer-train age association; tie canonical; then Lasso stability on retained pool. Correlation threshold |r|>0.85.
7. `correlation_pruned_elasticnet_stability`: same pool; ElasticNet stability.

### Panel size, thresholds, tie rules

- `threshold=0.70` bootstrap selection frequency; `PFER_target=2.0` for the PFER procedure.
- Ad hoc stability rule: `min_features=5`; `max_features=12`; `hard_max_features=14`; `min_features=min(...,n_pool)`; `max_features=min(...,n_pool,14)`.
- If no feature reaches threshold or fewer than min reach threshold, fill from remaining features by frequency. If more than max reach threshold, truncate.
- Rank `(-frequency, canonical_index, key)`. Canonical order is `RAW_TO_KEY` insertion order. `numpy.argsort(kind='stable')` equivalent ordering. Output restored to canonical order.
- Empty panels rejected; duplicates rejected; unknown keys rejected; k≤14 required by exact Shapley. No silently rescued all41 panel. Size changes are reported; no post-hoc test tuning.

### Fair procedure-level comparison

The original ten-feature panel was chosen on this same cohort before this audit. Its conditional repeated-CV score is therefore optimistically biased, and comparing it with a procedure that must re-select inside every outer fold is not a fair benchmark. It is still reported as a **prior comparator**, but not used as the benchmark for ranking reproducible selection procedures.

Only fully nested procedures (Lasso stability, PFER Lasso stability, ElasticNet stability, correlation-pruned Lasso/ElasticNet stability) are ranked for the scientific comparison. Criterion: lowest per-subject MAE; if a contender's paired subject-bootstrap 95% CI versus the point-estimate leader includes zero, the procedures are not distinguishable and the smaller mean panel is preferred (parsimony), then the pre-declared order. This remains an internal repeated-CV comparison, not external validation, and a recommended procedure is not proof of clinical superiority. `original_GP` remains the deployed prior panel unless the user explicitly adopts a different panel after reviewing this evidence.

## 6. Models and hyperparameter search

Shared-fold comparison; no scenario-specific random splits; no test tuning.

### Baseline and GP

- `baseline_mean`: fold-local training mean; no scaling; no test mean.
- `original_GP` / `nested_*_GP`: `StandardScaler + GaussianProcessRegressor`.
- Kernel initial value: `ConstantKernel(10) * RBF(length_scale=1) + WhiteKernel(5)`.
- `normalize_y=True`; `alpha=1e-10`; `n_restarts_optimizer=0`; `optimizer="fmin_l_bfgs_b"`; `random_state=42`.
- GP optimizes amplitude, length_scale(s), noise per training fold; **GP_ARD** uses per-feature length scales; **original_GP_fixed_kernel** disables kernel optimization; **original_GP_fixed_kernel vs original_GP vs original_GP_ARD** are pre-specified negative-result comparisons.
- `original_GP_ARD`: isotropic vs ARD on original; `nested_Lasso_stability_GP_ARD`: nested Lasso panel + ARD comparison.
- Kernel `kernel_`, `kernel`, `kernel_initial`, `kernel_fitted`, optimizer status/nit, `log_marginal_likelihood_value_` are recorded; optimization failure is reported, not hidden.
- Convergence warnings in Lasso / ElasticNet are recorded in audit output where available; no claim that warning-free equals external validity. Optimization success is not predictive validation.

### Non-GP scenarios

- `Ridge`: StandardScaler + Ridge; alpha grid `logspace(-3,3,25)`, MAE inner scoring.
- `ElasticNet`: StandardScaler + ElasticNet(max_iter=100000); alpha `logspace(-3,1,15)`; l1_ratio `[.1,.5,.9,1]`; MAE.
- `SVR`: StandardScaler + SVR; C `[1,10,100]`; epsilon `[.1,1]`; gamma `[scale,.1]`; MAE.
- `GBR-huber`: `GradientBoostingRegressor(loss="huber", n_estimators=200, subsample=.8, random_state=42)`; learning_rate `[.03,.05,.1]`; max_depth `[1,2]`; min_samples_leaf `[3,5]`; MAE.
- `RandomForest`: `RandomForestRegressor(n_estimators=400, random_state=42)`; max_depth `[4,None]`; min_samples_leaf `[1,3]`; max_features `[sqrt,1.0]`; MAE.
- `ExtraTrees`: `ExtraTreesRegressor(n_estimators=400, random_state=42)`; max_depth `[4,None]`; min_samples_leaf `[1,3]`; max_features `[sqrt,1.0]`; MAE.
- Non-GP comparisons do not silently replace production GP; adoption requires separate artifact/deployment contract review in addition to statistical rule.

## 7. Conditional vs fully nested estimates

- **Conditional:** original/production panel pre-specified; per-fold scaling + GP kernel + conformal calibration inside training; panel itself not re-selected. `original_GP`, `conditional_original_GP`, `nested_coverage_90` for chosen panel.
- **Fully nested:** per outer-fold panel selection + scaling + model + hyperparameter tuning + calibration; no test leakage. `nested_Lasso_stability_GP`, `nested_ElasticNet_stability_GP`, `nested_correlation_pruned_*`, `nested_Lasso_stability_*`, `evaluate_fully_nested_conformal_90`, `fully_nested_*`.
- Conformal **conditional nested calibration**: original panel; inner KFold calibration + outer test; panel/model pre-specified.
- Conformal **fully nested**: per outer test, re-run panel selection on outer-train; generate inner OOF residuals on outer-train; re-run panel selection inside inner training for inner residuals; choose q; evaluate outer test.
- Headline `conditional` metrics cannot be called full-selection nested; headline `nested_*` results cannot be called external.

## 8. Metrics and uncertainty

- **Primary:** MAE years. **Secondary:** RMSE; R²; bias; Pearson; Spearman; fold-local mean baseline; original baseline; improvement vs original; per-fold MAE/RMSE/R²/bias; per-fold panel size/keys; per-fold hyperparameters.
- **Repeated-CV pooled:** all 625 repeated OOF rows; not 625 independent subjects. Repeated-CV CIs overstate independence if treated as iid; provided CIs explicitly resample **subjects**.
- **Per-subject:** average repeated predictions per subject; per-subject MAE/RMSE/R²/bias/baseline; per-subject bootstrap 95% CI for MAE; n=125 cluster units. Per-subject aggregated predictions can hide repeated-CV variance; both reported.
- **Paired:** per-subject absolute-error candidate-minus-original paired subject bootstrap 95% CI; candidate improvement = negative delta; same outer partitions; paired CI does not prove external superiority.
- **Subgroup:** pre-specified sex (male/female); age bands 21–30,31–45,46–66; per-subject diagnostic; no test-set tuning; no causal interpretation; no multiple-comparison correction claimed; small cells have unstable/undefined R².
- **Conformal:** symmetric absolute residual intervals `[prediction-q, prediction+q]`; q80/q90/q95; conditional apparent `coverage_*` on residuals used to choose q; honest `nested_*` inner + outer test; fully nested panel + model + calibration; per-fold q/coverage/width; per-subject; sex/age-band conformal; widths; conditional vs nested.
- Conformal order-statistic rule `k=ceil((n+1)*coverage)`, clamp `k` to `[1,n]`, on sorted finite absolute residuals; **not linear interpolation**. Finite sample formula does not itself establish exchangeability.
- Conformal claims are marginal/internal diagnostics unless separate assumptions are shown; no claim conditional coverage per subgroup; no independent external guarantee; repeated-CV residuals are not independent; no distribution-free claim for fully nested repeated-CV output without additional theory.
- Production deployment calibration: final q80/q90/q95 computed from cross-fitted residuals on all training data after panel/model choice; final model refit on all training data; no final test-set tuning. Honest performance remains nested-CV estimate, not calibration-on-test.

## 9. Explanation and OOD

- Final `ExactShapleyExplainer`, exhaustive `2^k`, k≤14; deterministic; no sampling; no shap dependency.
- Reference profile=training median for selected features; symmetric treatment absent features; additive `base_value + sum(phi_i)=prediction`; tolerance check; output in years; no causal claim.
- OOD: LedoitWolf Mahalanobis on standardized selected training features; center + shrinkage precision; threshold p99; evaluate validation/test OOD without refitting OOD on test; plus per-feature p1/p99 soft flags and p01/p99 diagnostics + age extrapolation + OOD flag; no claim complete OOD detection.
- Synthetic demo uses generated in-domain-ish profile; not a real patient; no user data persistence; no test-set tuning based on demo.

## 10. Production decision rule (pre-specified)

`ADOPTION_CANDIDATES` includes original + fully nested original/stability scenarios on deployed isotropic GP only. Adopt a non-original panel **only if**:

1. `nested MAE <= original nested MAE - 0.5` years;
2. `nested R² >= original nested R²`;
3. `nested per-subject MAE <= original per-subject MAE`;
4. paired per-subject MAE-delta 95% CI upper bound `< 0` (candidate improves);
5. `1 <= k <= 14`, known unique keys, no added external data, no test-set tuning;
6. production artifact + API + exact Shapley + OOD + calibration + docs + tests + Docker/CI verified.

Otherwise `decision=retain_original_panel`, `selected_features=PANEL_KEYS`. A raw point-estimate win insufficient. No external claims. If chosen, re-run panel selection on full training only after protocol lock, then final production fit + calibration + explanation + OOD + artifacts; report both scenario estimate and conditional final metrics, not invent a test score.

### 10b. Procedure-level adoption (Method B)

The prior panel was chosen on this cohort, so its conditional score is optimistic and the prior-comparison rule above is biased toward it. A separate procedure-level comparison ranks only fully nested procedures by per-subject MAE; when a contender's paired 95% CI versus the leader includes zero, the smaller panel is preferred (parsimony). Adopting the recommended procedure is an explicit research deployment decision, **not** evidence that the prior panel is worse. The `adoption` record stores the procedure, panel source, final k, nested estimate, conditional final metrics and the absence of external validation. v2.2.0 adopted `nested_Lasso_stability_GP` this way; artifacts record `decision=adopt_fully_nested_panel`.

## 11. Negative results

Report all candidates in `docs/FEATURE_SELECTION.md` + `artifacts/feature_selection.json`; all scenarios; losing models/panels; worse folds; wider intervals; poorer subgroups; unstable selections; convergence problems; OOD; undercoverage/overcoverage; inability to establish external validation. Simplicity/usability can motivate retaining original only under stated rule; cannot convert an insignificant difference into evidence of equality or causality. No claim that the original panel is biologically optimal, diagnostic, treatment-related, externally validated, or sufficient for clinical use.
