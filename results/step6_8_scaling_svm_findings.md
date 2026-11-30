# Scaling options, LinearSVC diagnosis and scale-up estimate (pilot)

All numbers: validation partition of the 200K pilot (train 119,000 / val 21,000), proportions in [0, 1].
Every transformer is fitted on training rows only, inside the sklearn Pipeline. CPU capped at 8 workers.
Sources: `results/step6_pilot_scaler_comparison.csv`, `results/step6_pilot_scaler_table.csv`,
`results/step8_svm_diag.csv`, `results/step4_scaleup_plan.csv`, `results/step4_scaleup_anchors.csv`.

## 1. Scaling options (discussion question 4)

Score = F1 (Attack positive) for binary, macro F1 otherwise. KNN on 119,000 rows, RBF SVC on a 20,000-row stratified subsample, LinearSVC = primal, one-vs-rest, n_jobs=8.

| task | model | none | Standard | log1p+Standard | Quantile |
|---|---|---|---|---|---|
| binary | KNN | **0.9877** | 0.9851 | 0.9864 | 0.9864 |
| binary | SVM RBF | 0.7960 | 0.9230 | **0.9504** | 0.9151 |
| binary | SVM linear | **0.9444** | 0.9128 | 0.9145 | 0.9070 |
| category | KNN | **0.7363** | 0.6270 | 0.6417 | 0.6485 |
| category | SVM RBF | 0.3604 | 0.5823 | **0.5974** | 0.5341 |
| category | SVM linear | 0.4401 | 0.5155 | **0.5837** | 0.5802 |
| attack type | KNN | **0.7740** | 0.6826 | 0.6656 | 0.7247 |
| attack type | SVM RBF | 0.0120 | 0.5660 | **0.6278** | 0.5813 |
| attack type | SVM linear | 0.3493 | 0.5353 | 0.6020 | **0.6780** |

Observations
* The features are non-negative and heavily right-skewed (skewness up to 345; `header_length` up to 9.8e6). StandardScaler leaves those outliers in place.
* SVMs need scaling: unscaled RBF SVC collapses on 34 classes (0.012).
* KNN is best **unscaled**: raw magnitudes act as an implicit feature weighting that favours a few large-range, discriminative columns; every scaler gives all 46 columns, including 12 quasi-constant ones, equal weight. The assignment requires scaling for KNN, so the final KNN uses the best scaled option (Quantile) and the unscaled score is reported as a reference.

## 2. Why LinearSVC was slow (34 classes)

| variant | n=30K fit s | n=119K fit s | 119K macro F1 | n_iter_max (max_iter) |
|---|---|---|---|---|
| Standard, dual=auto (pilot baseline) | 102.9 | 636.0 (Step 7) | 0.5084 (Step 7) | 2048 (5000) at 30K |
| Standard, dual=True | 111.3 | - | - | 5000 (5000), ConvergenceWarning |
| Standard, dual=False, tol=1e-3 | 17.6 | - | - | 1060 |
| Standard, primal, OvR n_jobs=8 | 28.0 | 108.9 | 0.5353 | 4108 |
| log1p+Standard, primal, OvR n_jobs=8 | 11.9 | 34.1 | 0.6020 | 182 |
| Quantile, primal, OvR n_jobs=8 | 9.2 | **30.6** | **0.6780** | 43 |

* `dual="auto"` already resolves to the primal problem (n_samples >> n_features); dual=True is not faster and hits max_iter.
* The cost is the **conditioning of the input**: with StandardScaler the primal solver needs thousands of iterations; after a Quantile transform it needs 43. Parallel OvR adds about x3.
* Result: 636 s to 30.6 s (x21), macro F1 0.508 to 0.678.

## 3. Other SVM formulations (34 classes, 119K)

| variant | fit s | predict s | macro F1 |
|---|---|---|---|
| LinearSVC, Quantile | 30.6 | 0.11 | 0.678 |
| Nystroem(500) + LinearSVC, log1p | 142.5 | 0.32 | 0.678 |
| Nystroem(1000) + LinearSVC, log1p | 298.5 | 0.75 | 0.685 |
| Nystroem(1000) + LinearSVC, Quantile | 352.8 | 0.68 | **0.718** |
| SGDClassifier(hinge), log1p | 2.1 | 0.02 | 0.560 |
| SGDClassifier(hinge), Quantile | 4.3 | 0.09 | 0.636 |
| Nystroem(1000) + SGD(hinge), Quantile | 9.1 | 0.34 | 0.596 |
| RBF SVC (exact), log1p | 92.1 | 120.1 | 0.647 |
| RBF SVC (exact), Quantile | 118.1 | 124.7 | 0.669 |

SGD(hinge) is about 7x faster than LinearSVC but loses about 0.04 macro F1, and its score is unstable across sizes (0.608 / 0.663 / 0.636 at 30K / 60K / 119K). Since LinearSVC now scales with p = 0.88, SGD is not needed.

## 4. Scale-up estimate

Cost model `t = t_pilot * (n_train / 119,000)^p`, prediction is also linear in the number of evaluated rows. Tuning grids: KNN 16, DT 30, RBF 16, linear 5, RF 12, XGB 12 configurations per task; 3 tasks; plus the final test evaluation. RBF SVC keeps its 20K training cap. XGBoost fit exponent is set to 1.0 as an upper bound.

| total records | train / val / test | estimated total | largest share |
|---|---|---|---|
| 200K (pilot) | 119K / 21K / 60K | 0.5 h | RBF predict |
| 500K | 298K / 53K / 150K | 1.2 h | RBF, KNN |
| 1M | 595K / 105K / 300K | 2.6 h | RBF 0.9 h, KNN 0.7 h |
| 2M | 1.19M / 210K / 600K | 6.1 h | KNN 2.3 h, RBF 1.8 h |
| 3M | 1.79M / 315K / 900K | 10.4 h | KNN 4.8 h, RBF 2.7 h |
| 5M | 2.98M / 525K / 1.5M | 21.2 h | KNN 12.0 h |

The 7 rarest attack classes (883 to 4,100 training rows) are already used in full by the pilot, so a larger sample only adds rows to the 27 larger classes.
