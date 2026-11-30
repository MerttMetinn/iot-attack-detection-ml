"""Build the deliverable notebook notebooks/iot_attack_detection.ipynb.

The heavy computation lives in src/ scripts (resumable, ~8 h in total). The
notebook documents every step, can re-run all of it (RUN_EXPERIMENTS = True),
and by default loads the recorded results and renders every table and figure.

    python build_notebook.py            # write the notebook
    jupyter nbconvert --to notebook --execute --inplace ../notebooks/iot_attack_detection.ipynb
"""
from __future__ import annotations

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

import config
import report_text

MD, CODE = "md", "code"


def cells():
    yield MD, """# IoT Network Attack Detection with Machine Learning

**Course:** AI for Cybersecurity &nbsp;|&nbsp; **Dataset:** IoT flow dataset (CICIoT2023 feature set; 33 attack types + benign)

Three classification tasks over the **same 46 features** and the **same row partitions**:

| Task | Target | Classes | Selection metric (validation) |
|---|---|---|---|
| 1 - Binary | `attack_flag` | 2 | F1, positive class = Attack |
| 2 - Category | `attack_step` | 5 | macro F1 |
| 3 - Attack type | `attack_name` | 34 | macro F1 |

Models: KNN, Decision Tree, SVM (RBF `SVC`, one-vs-one, and `LinearSVC`, one-vs-rest),
Random Forest and XGBoost. Samples: a 200K pilot, then 1M and 2M records (the largest
feasible on this machine). All metric values in this notebook are **proportions in [0, 1]**.

**Protocol rules enforced throughout**
- The three target columns are dropped from `X`; no target is used to predict another.
- Imputer and scalers are fitted on **training rows only**, inside an sklearn `Pipeline`.
- Hyperparameters and model choices come from the **validation** partition, never from test.
- All 34 canonical classes are retained in every partition of every sample.
- No identical feature vector appears in both training and evaluation partitions.
- `RANDOM_STATE = 42` everywhere; package versions and hardware are recorded below."""

    yield MD, """## How this notebook is organised

The full pipeline takes about 8 hours (most of it KNN prediction on the 2M sample), so it
was executed as resumable scripts in `src/` (one result file per model x task x setting,
`results/runs/`). This notebook

* explains every step and shows the code that implements it (`src/` modules),
* with `RUN_EXPERIMENTS = True` re-runs the complete pipeline in the original order,
* with the default `RUN_EXPERIMENTS = False` loads the recorded results and renders all
  tables and figures.

The numbers quoted in the text refer to the recorded run."""

    yield CODE, """import sys, pathlib, subprocess, json
SRC = pathlib.Path.cwd().parent / "src"
sys.path.insert(0, str(SRC))

import config                      # also caps BLAS/OpenMP threads at config.N_JOBS = 8
import numpy as np, pandas as pd
from IPython.display import Image, Markdown, display
from config import RANDOM_STATE, TARGET_COLUMNS, TASKS

config.set_global_seed(RANDOM_STATE)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda v: f"{v:.4f}")
R, F = config.RESULTS_DIR, config.FIGURES_DIR
print("RANDOM_STATE =", RANDOM_STATE, "| N_JOBS =", config.N_JOBS)
print("targets excluded from X:", TARGET_COLUMNS)

RUN_EXPERIMENTS = False   # True: re-run everything below (~8 h, resumable)"""

    yield CODE, """# Complete pipeline in execution order. Every script skips work whose result already exists.
PIPELINE = [
    ["ingest_parquet.py"],                                   # CSV -> float64 Parquet mirror
    ["profiling.py"], ["report_step1.py"],                   # Step 1: profile
    ["report_step2.py"],                                     # Step 2: labels
    ["run_step3.py"], ["report_step3.py"],                   # Step 3: cleaning, duplicates
    ["run_step45.py", "--total", "200000", "--tag", "pilot"],
    ["run_step45.py", "--total", "1000000", "--tag", "n1m"],
    ["run_step45.py", "--total", "2000000", "--tag", "n2m"],  # Steps 4-5: samples, splits
    ["run_step7.py", "--tag", "pilot"],                      # pilot baselines (StandardScaler)
    ["run_scaling_compare.py"],                              # Step 6: scaling options
    ["run_svm_diag.py", "--sizes", "30000"],
    ["run_svm_diag.py", "--sizes", "30000,60000,119000"],    # LinearSVC diagnosis
    ["run_scaling_probe.py"], ["plan_scaleup.py", "--rbf-variant", "svc_rbf_log1p",
                               "--rbf-scaler", "log1p_standard"],   # scale-up plan
    ["run_tuning.py", "--tag", "pilot"],
    ["run_tuning.py", "--tag", "n1m"],
    ["run_tuning.py", "--tag", "n2m", "--final-models", "dt,xgb,svm_linear,rf,svm_rbf,knn"],
    ["report_results.py"], ["plot_confusions.py"],
    ["analysis_discussion.py"], ["analysis_overfit.py"],
]
if RUN_EXPERIMENTS:
    for step in PIPELINE:
        print(">>", " ".join(step), flush=True)
        subprocess.run([sys.executable, *step], cwd=SRC, check=True)
else:
    print("RUN_EXPERIMENTS = False -> using recorded results in", R)"""

    yield MD, "## 0. Environment, seeds and hardware"
    yield CODE, """ENV = json.loads((R / "environment.json").read_text())
print(f"Python {ENV['python']['version']} | {ENV['os']['system']} {ENV['os']['release']} | "
      f"{ENV['cpu']['physical_cores']} cores / {ENV['cpu']['logical_cores']} threads | "
      f"{ENV['memory']['total_gb']} GB RAM | GPU: {ENV['gpu']}")
pd.Series(ENV["packages"], name="version").to_frame()"""

    yield MD, """## 1. Getting to know the data

The raw files are CSV (9.27 GB train, 3.97 GB test; 32,688,174 and 13,998,405 rows; 49
columns). They were profiled in one streaming pass and mirrored to Parquet at **float64**
precision (a float32 copy would round e.g. `iat` and fabricate 22.5% false duplicates).
Findings: 46 numeric features + 3 targets, **no NaN and no +-inf values**, no identifier or
monotonic counter column, no single feature that separates the classes perfectly, and 12
quasi-constant columns (kept; they are harmless for trees and examined in the scaling study)."""
    yield CODE, """cols = pd.read_csv(R / "step1_columns.csv")
print(cols.groupby("split")[["n_null", "n_posinf", "n_neginf"]].sum())
cols[cols.split == "train"].head(12)"""
    yield CODE, """dist = pd.read_csv(R / "step1_label_distribution.csv")
display(dist.head(40))
Image(F / "step1_class_distribution.png", width=900)"""
    yield CODE, "pd.read_csv(R / 'step1_leakage_screening.csv').head(15)"

    yield MD, """## 2. Label normalization and target derivation

`labels.normalize_label` lower-cases, trims and unifies `-`/`_`/space separators, then applies
an explicit alias table (`benigntraffic` -> `benign`, `ddos-rstfin_flood` -> `ddos-rstfinflood`).
Every label is checked against `ATTACK_STEPS`; the code asserts exactly **34 canonical
classes**. In this release all 34 raw labels were already canonical (0 unmapped, 0 records
relabelled). `attack_flag` and `attack_step` are derived from the canonical `attack_name`;
a check over all 46.7M records found **0 disagreements** with the supplied columns."""
    yield CODE, """import labels as L
mapping = pd.read_csv(R / "step2_label_mapping.csv")
# raw labels -> canonical names -> exactly the 34 ATTACK_STEPS classes (assert)
L.assert_canonical(L.normalize_series(mapping["raw_label"]).unique())
print(len(L.ATTACK_STEPS), "canonical classes; categories:", L.STEP_ORDER,
      "| relabelled raw values:", int(mapping["changed"].sum()))
mapping"""

    yield MD, """## 3. Cleaning, duplicates and conflicting labels

* Invalid values: none (0 NaN / inf), so **0 records removed or modified**; a median
  `SimpleImputer` is still part of every pipeline.
* Duplicates are detected on the float64 feature vectors with two independent 64-bit hashes
  (0 collisions, verified exactly on a sample). Training partition: 20 duplicate rows removed
  (32,688,174 -> 32,688,154). **Conflicting labels** (same features, different label): 0.
* Test partition: 3 duplicate rows removed (13,998,405 -> 13,998,402). Partition overlap: 11
  test rows whose feature vector also occurs in training were removed (-> 13,998,391).
  Validation is drawn from the de-duplicated training rows, so it cannot overlap training."""
    yield CODE, """print(json.dumps(json.loads((R / "step3_summary.json").read_text()), indent=1)[:1500])
pd.read_csv(R / "step3_class_counts.csv")"""

    yield MD, """## 4. Sampling - pilot 200K, then 1M and 2M

The full data are imbalanced 5,710 : 1. Each sample keeps the supplied 70/30 train/test ratio.

* **Training pool** (train + validation): per-class **cap** - every record of a class up to
  a cap C, C chosen by binary search so the total hits the target. Rare classes are taken
  whole, frequent ones capped (C = 4,501 / 26,482 / 57,218 for 200K / 1M / 2M).
* **Test**: proportional to the real class mix (so test metrics describe realistic traffic),
  with a floor of 50 records per class so rare-class metrics are not based on 1-2 records.
* Per-class random streams `default_rng([42, class])`; only row indices are stored.

*Consequence:* the seven rarest classes (750-3,485 training rows) are already complete in
the pilot; larger samples only add rows to the 27 larger classes, so the training imbalance
grows with the sample (about 6:1 at 200K, 35:1 at 1M, 76:1 at 2M)."""
    yield CODE, """for tag in ("pilot", "n1m", "n2m"):
    s = json.loads((R / f"step45_{tag}_summary.json").read_text())
    print(f"{tag:6s} rows {s['n_rows']} | cap {s['train_cap_per_class']:,} | "
          f"min class rows {s['min_class_rows']} | classes {s['n_classes_present']}")"""

    yield MD, """## 5. Partitioning

The supplied train/test split is kept. A validation subset (15% of the training pool) is
split off **stratified by `attack_name`**, which also stratifies both coarser targets because
they are functions of `attack_name`. All three tasks and all models use the same row indices
(`data/splits/<tag>_{train,val,test}.npy`). Partition-level class counts of the largest sample:"""
    yield CODE, """counts = pd.read_csv(R / "step45_n2m_class_counts.csv", index_col=0)
display(pd.read_csv(R / "step45_n2m_flag_counts.csv", index_col=0))
display(pd.read_csv(R / "step45_n2m_step_counts.csv", index_col=0))
counts[["train", "val", "test", "attack_step"]]"""

    yield MD, """## 6. Preprocessing pipelines and scaling

Every estimator is an sklearn `Pipeline`: `SimpleImputer(median)` -> optional scaler -> model,
so every transformer is fitted on training rows only. Trees use no scaling. For KNN and SVM
four options were compared on the pilot validation set: none, `StandardScaler`, signed
`log1p` + `StandardScaler`, and `QuantileTransformer(normal)`. Selected (best **scaled**
option per family, the assignment requires scaling): KNN Quantile, LinearSVC Quantile,
RBF SVC log1p + Standard. Class imbalance: `class_weight="balanced"` for DT and both SVMs,
`"balanced_subsample"` for Random Forest and balanced `sample_weight` for XGBoost; no
resampling."""
    yield CODE, """tbl = pd.read_csv(R / "step6_pilot_scaler_table.csv")
tbl"""
    yield MD, """**LinearSVC diagnosis.** The pilot baseline LinearSVC needed 636 s on 119,000 rows (34
classes). `dual="auto"` already selects the primal problem; the cost came from the ill-conditioned
input. With a QuantileTransformer the solver needs 43 instead of thousands of iterations; the
one-vs-rest problems run in parallel (`OneVsRestClassifier(n_jobs=8)`): 31 s and macro F1
0.678 instead of 0.508. `SGDClassifier(hinge)` was 7x faster but 0.04 worse and unstable;
Nystroem + LinearSVC was best (0.718) but 11x slower and is reported as a pilot finding only."""
    yield CODE, """diag = pd.read_csv(R / "step8_svm_diag.csv")
diag.pivot_table(index="variant", columns="n_train", values=["fit_s", "macro_f1"]).round(3)"""

    yield MD, """## 7. Baseline models

The pilot baselines (library defaults, StandardScaler for KNN and SVM) were the first
end-to-end run; they are kept for reference. In the tuning runs below every grid contains
the default configuration, so baseline and tuned scores come from the same protocol."""
    yield CODE, "pd.read_csv(R / 'step7_pilot_baseline.csv')[['task','model','n_train','fit_s','predict_s','accuracy','f1','macro_f1']]"

    yield MD, """## 8. Hyperparameter tuning (validation set only)

| Model | Grid (per task) | Training rows for tuning |
|---|---|---|
| KNN | k {3,5,7,11} x metric {euclidean, manhattan} x weights {uniform, distance} = 16 | full training partition |
| Decision Tree | max_depth {8,16,24,32,None} x min_samples_leaf {1,5,20} x criterion {gini, entropy} = 30 | stratified <= 300,000, refit on all rows |
| RBF SVC | C {0.1,1,10,100} x gamma {scale, 0.005, 0.05, 0.5} = 16 | stratified 20,000 (also final model) |
| LinearSVC | C {0.01, 0.1, 1, 10, 100} = 5 | full training partition |
| Random Forest | n_estimators {100,300} x max_depth {None,30,15} x max_features {sqrt, 0.5} = 12 | stratified <= 300,000, refit on all rows |
| XGBoost | n_estimators {200,500} x max_depth {6,10} x learning_rate {0.1,0.3} x reg_lambda {1,10} = 16 | stratified <= 300,000, refit on all rows |

* **RBF SVC capacity constraint:** training cost is roughly quadratic to cubic in the number
  of rows, one-vs-one gives 561 binary problems on 34 classes and prediction time grows with
  the number of support vectors; the SVC is therefore trained on a 20,000-row stratified
  subset at every sample size. This is an algorithmic capacity constraint, not a choice of
  convenience, and it explains why the SVC does not benefit from larger samples.
* **KNN shortcut:** per metric, `kneighbors` is run once with k = 11; predictions for smaller k
  and both weightings are derived from that neighbour list with sklearn's voting rule (verified
  identical to `predict` on the pilot). Reported KNN prediction times come from a normal
  `predict` of the final model.
* **XGBoost weighting:** the first runs were unweighted. At 1M the rare-class F1 of XGBoost fell
  (34-class macro F1 0.867 -> 0.834) as the training imbalance grew; with balanced sample
  weights it rose to 0.873. All reported XGBoost results are weighted; the unweighted runs are
  kept in `results/runs/tune_<tag>_xgb_unweighted/`."""
    yield CODE, """import run_tuning as T
bt = pd.read_csv(R / "step8_n2m_baseline_vs_tuned.csv")
bt"""
    yield CODE, """hp = json.loads((R / "final_n2m_hyperparameters.json").read_text())
pd.DataFrame({k: {"scaling": v["scaling"], "params": v["params"]} for k, v in hp.items()}).T"""

    yield MD, """## 9. Test evaluation - 2M sample (Tables 1-3)

Each selected configuration is fitted once and evaluated once on the 600,000-record test
partition of the 2M sample; all models see the same test rows. Two SVM rows are shown;
the row used as "SVM" in the report is the variant with the better **validation** score per
task (RBF SVC for binary and five classes, LinearSVC for 34 classes). Random Forest and
XGBoost are the additional models."""
    yield CODE, """t1 = pd.read_csv(R / "table1_binary.csv"); t1"""
    yield CODE, """s = pd.read_csv(R / "final_n2m_summary.csv")
s[s.task == "binary"][["label", "roc_auc", "pr_auc"]]"""
    yield CODE, "pd.read_csv(R / 'table2_category.csv')"
    yield CODE, "pd.read_csv(R / 'table3_attack_type.csv')"
    yield MD, """### Per-class results and confusion matrices

Per-class precision / recall / F1 / support for every model and task are in
`results/final_n2m/<task>__<model>__per_class.csv`; confusion matrices (counts) in
`..__confusion.csv` and as row-normalised heatmaps in `figures/n2m/report_cm_*.png`
(34 classes grouped by category; cells with a share >= 0.05 are labelled)."""
    yield CODE, """for task in ("category", "attack_type"):
    pc = pd.read_csv(R / "final_n2m" / f"{task}__rf__per_class.csv")
    display(Markdown(f"**Random Forest, {task}**")); display(pc)"""
    yield CODE, "Image(F / 'n2m' / 'report_cm_binary__xgb.png', width=420)"
    yield CODE, "Image(F / 'n2m' / 'report_cm_category__rf.png', width=520)"
    yield CODE, "Image(F / 'n2m' / 'report_cm_attack_type__rf.png', width=1000)"
    yield CODE, """pd.read_csv(R / "discussion" / "q3_top_pairs_count_rf.csv")"""

    yield MD, """## 10. Timing (Table 4)

`Train (s)` is the fit of the whole pipeline (imputer + scaler + model) on the final training
rows (1,190,000; RBF SVC 20,000). `Predict (s)` is one call of `predict` on the complete test
partition as a **single batch of 600,000 records**, preprocessing included; ms/sample =
predict seconds / 600,000 x 1000. CPU estimators use at most 8 worker processes/threads
(AMD 16-core laptop CPU); XGBoost runs on the RTX 5070 laptop GPU. Repeated KNN predictions
with identical work varied by about 25% (2,174-2,793 s), so timings are indicative to that
precision."""
    yield CODE, "pd.read_csv(R / 'table4_timing.csv')"

    yield MD, """## 11. Scaling experiment - 200K vs 1M vs 2M

Each sample is a separate result set with its own tuning and its own test set (60K / 300K /
600K records drawn with the same policy), so the points are not measured on identical test
rows."""
    yield CODE, """lc = pd.read_csv(R / "learning_curve.csv")
lc.pivot_table(index=["task", "label"], columns="total_records", values="test_score")"""
    yield CODE, "Image(F / 'learning_curve_score.png', width=1000)"
    yield CODE, "Image(F / 'learning_curve_fit_time.png', width=1000)"
    yield CODE, "Image(F / 'learning_curve_predict_time.png', width=1000)"

    yield MD, "## 12. Discussion"
    yield CODE, """display(pd.read_csv(R / "discussion" / "q3_within_category.csv"))
display(pd.read_csv(R / "discussion" / "q6_rare_class_f1.csv"))
display(pd.read_csv(R / "discussion" / "q7_tradeoff.csv"))
Image(F / "q5_complexity_sweep.png", width=1000)"""
    for i, (q, a) in enumerate(report_text.DISCUSSION, 1):
        yield MD, "### Q%d. %s\n\n%s" % (i, q, a)

    yield MD, """## Reproducibility

* Seeds: `RANDOM_STATE = 42` (numpy, python, sklearn estimators, XGBoost, sampling streams
  `default_rng([42, class])`, validation split, stratified subsets).
* Package versions and hardware: section 0 and `results/environment.json`.
* Final hyperparameters: `results/final_<tag>_hyperparameters.json`.
* Partition-level class counts: `results/step45_<tag>_{class,step,flag}_counts.csv`.
* Every model result: `results/runs/tune_<tag>/<key>.json`.

## References

- Neto, E. C. P., Dadkhah, S., Ferreira, R., Zohourian, A., Lu, R., Ghorbani, A. A. (2023).
  CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment.
  *Sensors*, 23(13), 5941. https://doi.org/10.3390/s23135941
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825-2830.
- Chen, T., Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*, 785-794.
- No external code was copied; all code in `src/` was written for this assignment."""


def main() -> None:
    nb = new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                 "language": "python"}
    for kind, src in cells():
        nb.cells.append(new_markdown_cell(src) if kind == MD else new_code_cell(src))
    path = config.PROJECT_ROOT / "notebooks" / "iot_attack_detection.ipynb"
    nbformat.write(nb, path)
    print("wrote", path, len(nb.cells), "cells")


if __name__ == "__main__":
    main()
