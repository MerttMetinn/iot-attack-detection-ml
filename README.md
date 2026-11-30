# IoT Network Attack Detection with Machine Learning

**Binary, 5-class and 34-class classification of 46.7M IoT flow records with KNN, Decision Tree, SVM, Random Forest and XGBoost**

This project trains and compares six supervised classifiers on IoT network flows with the
[CICIoT2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html) feature set. It covers three tasks
of increasing detail, all using the same features and the same row partitions:

| Task | Target | Classes | Question |
| --- | --- | ---: | --- |
| 1 – Binary | `attack_flag` | 2 | Is this flow benign or an attack? |
| 2 – Category | `attack_step` | 5 | benign, reconnaissance, infection, persistence or action? |
| 3 – Attack type | `attack_name` | 34 | Which of 33 attacks (or benign)? |

The study starts with a 200K-record pilot and scales up to 1M and 2M records. The 2M sample is the
largest that fit the compute budget, and it is the one reported below.

Built as an assignment for an **AI for Cybersecurity** course.

**Report:** [`report/report.pdf`](report/report.pdf) (Turkish version: [`report/report_tr.pdf`](report/report_tr.pdf)) ·
**Notebook:** [`notebooks/iot_attack_detection.ipynb`](notebooks/iot_attack_detection.ipynb)

---

## Key findings

- **Tree ensembles win every task.** XGBoost is best for binary (F1 **0.998**) and 5-class (macro F1
  **0.875**). Random Forest is best for 34-class (macro F1 **0.900**). They are also among the fastest
  models at inference time.
- **Accuracy hides the hard part.** Every model scores at least 0.98 weighted F1 on the 5-class task,
  because DDoS/DoS/Mirai floods make up 95.8% of the data and are almost perfectly separable. The
  real difficulty is in a few small classes: web attacks, backdoor malware, reconnaissance scans, and
  benign traffic that resembles them. Only macro F1 and per-class scores expose this.
- **The rarest classes separate the models.** On the 8 rarest attack types, Random Forest reaches
  F1 0.68–0.80, while both SVMs stay below 0.12.
- **Scaling matters for SVM, not for KNN.** Unscaled, RBF SVC collapses to 0.012 macro F1. With
  log1p + StandardScaler it reaches 0.628. A QuantileTransformer also cut LinearSVC training time
  from 636 s to 31 s and raised its macro F1 from 0.51 to 0.68. KNN, on the other hand, was best
  unscaled.
- **Class weighting becomes essential at scale.** Capping large classes makes training imbalance grow
  with sample size (6:1 at 200K, 76:1 at 2M). Unweighted XGBoost lost rare-class F1 as the sample
  grew (0.867 → 0.834).
- **KNN is the bottleneck.** It needs 3.6–4.7 ms per record, versus under 0.013 ms for the tree models.
  Most of the 5.7 h runtime of the 2M experiment is spent on KNN prediction.

### Results on the 2M sample (600,000 test records)

| Model | Binary F1 | 5-class macro F1 | 34-class macro F1 | Predict (ms/record, 34-class) |
| --- | ---: | ---: | ---: | ---: |
| KNN | 0.9951 | 0.6476 | 0.7226 | 3.62 |
| Decision Tree | 0.9972 | 0.8103 | 0.8402 | 0.0005 |
| SVM – RBF SVC (OvO) | 0.9931 | 0.6381 | 0.5910 | 0.79 |
| SVM – LinearSVC (OvR) | 0.9931 | 0.5452 | 0.6004 | 0.0063 |
| Random Forest | 0.9975 | 0.8647 | **0.9002** | 0.0123 |
| XGBoost (GPU) | **0.9984** | **0.8751** | 0.8835 | 0.0063 |

Values are proportions. Attack is the positive class for binary F1. Prediction timing includes
preprocessing. The full tables are in `results/`:
[`table1_binary.csv`](results/table1_binary.csv) ·
[`table2_category.csv`](results/table2_category.csv) ·
[`table3_attack_type.csv`](results/table3_attack_type.csv) ·
[`table4_timing.csv`](results/table4_timing.csv).

<p align="center">
  <img src="figures/n2m/report_cm_attack_type__rf.png" width="720" alt="Random Forest 34-class confusion matrix">
</p>

---

## Method

**Data.** The supplied files hold 32.7M training and 14.0M test records with 46 numeric flow features
each. The data is extremely imbalanced: the largest class has 5,710 times as many records as the
smallest. There were no NaN or infinite values. Labels were normalised against the instructor's
`ATTACK_STEPS` mapping, and all 34 canonical classes were verified. All three targets are derived
from `attack_name` and dropped from the features for every task.

**Duplicates.** Rows are compared at float64 precision using two independent 64-bit hashes. This
removed 23 exact duplicates, plus 11 test rows that also appear in training. A float32 comparison
would have produced 22.5% false duplicates.

**Sampling.** The supplied train/test split is kept.
- *Training pool:* a per-class cap chosen by binary search, so rare classes are included in full and
  none can be lost.
- *Test sample:* follows the natural class mix, with a floor of 50 records per class.
- *Validation:* 15% of the training pool, stratified by `attack_name`.
- All tasks and models use the same row indices.

| Sample | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Pilot | 119,000 | 21,000 | 60,000 |
| 1M | 595,000 | 105,000 | 300,000 |
| 2M | 1,190,000 | 210,000 | 600,000 |

**Models and tuning.**
- Every model is an sklearn `Pipeline` (imputer → optional scaler → model), fitted on training rows only.
- Hyperparameters were selected on the validation set: F1 for binary, macro F1 for the multiclass
  tasks. Each grid includes the library defaults as the baseline. The test set was used once.
- RBF SVC is trained on a 20,000-row stratified subset, because kernel SVM does not scale to millions
  of rows. Tree models are tuned on up to 300K rows and refitted on the full training set.
- Class weighting is used instead of resampling: `balanced` for DT and the SVMs,
  `balanced_subsample` for RF, and per-row weights for XGBoost.

Selected hyperparameters: [`results/final_n2m_hyperparameters.json`](results/final_n2m_hyperparameters.json)
(pilot and 1M results are in the same folder).

## Limitations

- **Optimistic scores.** The train/test split is random at the record level, so flows from the same
  capture, session and device appear on both sides. A capture-, device- or time-based split would be
  a stronger test, but the CSVs carry no metadata for it.
- **Rebalanced training sample.** Models are trained on a class-capped 4.3% of the training file and
  evaluated on the natural mix.
- **Noisy rare-class metrics.** With only 50 test records, one record moves recall by 2 points.

## Repository layout

```
src/            pipeline code, one script per step (see the notebook for execution order)
notebooks/      executed notebook that documents and orchestrates the pipeline
results/        result tables (CSV/JSON); runs/ holds one JSON per model x task x configuration,
                final_<tag>/ per-class tables and confusion matrices, discussion/ extra analyses
figures/        confusion matrices per sample (figures/<tag>/), learning curves, complexity sweep
report/         PDF reports (English and Turkish)
```

Sample tags: `pilot` = 200K, `n1m` = 1M, `n2m` = 2M records.

## Reproducing

1. Create the environment (Python 3.14):

   ```
   python -m venv .venv
   .venv/Scripts/python -m pip install -r requirements.txt
   ```

2. Put the dataset CSVs (`training-flow.csv`, `test-flow.csv`, about 13 GB) in `IOT_intrusion_dataset/`.
   They are not included in this repository.
3. Open the notebook:
   - With `RUN_EXPERIMENTS = False` (the default), it renders every table and figure from the stored
     results in `results/`.
   - With `RUN_EXPERIMENTS = True`, it runs the full pipeline (about 8 h). Results are saved as they
     finish, so an interrupted run resumes where it stopped.
4. `python src/build_report.py` rebuilds the PDF report (requires Chrome or Edge).

The Parquet mirror, row-index files and test predictions (`data/`, `*.npy`) are regenerated by the
pipeline from the CSVs with fixed seeds and are not tracked.

**Environment:**
- Seed: `RANDOM_STATE = 42`.
- Hardware: 16-core AMD laptop CPU, 31.3 GB RAM, NVIDIA RTX 5070 Laptop GPU (XGBoost only), Windows 11.
- Package versions: [`requirements.txt`](requirements.txt).

## References

- E. C. P. Neto et al., "CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT
  environment," *Sensors*, 23(13), 5941, 2023. https://doi.org/10.3390/s23135941
- F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, 12, 2011.
- T. Chen, C. Guestrin, "XGBoost: A scalable tree boosting system," *ACM SIGKDD*, 2016.
