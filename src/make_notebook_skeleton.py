"""Generate the deliverable notebook skeleton (section headings only).

Run once; afterwards the notebook is edited in Jupyter. Re-running overwrites
it, so it refuses if the notebook already has code output.
"""
from __future__ import annotations

import json
from pathlib import Path

import config

MD = "markdown"
CODE = "code"

CELLS = [
    (MD, """# IoT Network Attack Detection with Machine Learning

**Course:** AI for Cybersecurity &nbsp;&nbsp;|&nbsp;&nbsp; **Dataset:** IoT flow dataset (33 attack types + benign)

Three classification tasks over the **same features** and the **same row partitions**:

| Task | Target | Classes | Selection metric |
|---|---|---|---|
| 1 - Binary | `attack_flag` | 2 | F1 (positive class = Attack) |
| 2 - Category | `attack_step` | 5 | macro F1 |
| 3 - Attack type | `attack_name` | 34 | macro F1 |

**Protocol rules enforced throughout**
- All three target columns are dropped from `X`; no target predicts another.
- Imputer / scaler / selector are fit on **training data only**.
- Hyperparameters and model choice come from validation / CV, **never** from test.
- All 34 canonical classes are retained through sampling.
- No identical feature vector appears in both train and val/test.
- `RANDOM_STATE = 42` everywhere."""),

    (MD, "## 0. Environment, seeds and hardware"),
    (CODE, """import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))

import config
from config import RANDOM_STATE, TARGET_COLUMNS, TASKS
config.set_global_seed(RANDOM_STATE)
print("RANDOM_STATE =", RANDOM_STATE)
print("targets excluded from X:", TARGET_COLUMNS)"""),
    (CODE, """import env_info, json
ENV = env_info.save(config.RESULTS_DIR / "environment.json")
print(env_info.summary_line(ENV))
print(json.dumps(ENV["packages"], indent=2))"""),

    (MD, """## 1. Getting to know the data

Raw files are ~14 GB of CSV, so the profiling pass streams record batches and
reduces them into running accumulators - the full table is never in memory.
The same pass writes a `float32` Parquet mirror used by every later step."""),
    (CODE, """# Already executed as a script (see logs/step1_profile.log); load the result.
import json
PROFILE = json.loads((config.RESULTS_DIR / "step1_raw_profile.json").read_text())
for lbl, p in PROFILE["files"].items():
    print(f"{lbl}: {p['n_rows']:,} rows x {p['n_columns']} cols, "
          f"{p['size_bytes']/1024**3:.2f} GB, parsed in {p['elapsed_s']}s")"""),
    (CODE, "# column list, dtypes, NaN / inf counts, min / max / mean\n"),
    (CODE, "# raw label value counts + attack_name x attack_step x attack_flag cross-tab\n"),
    (CODE, "# constant / ID-like / leakage-candidate column screening\n"),

    (MD, "## 2. Label normalization and target derivation"),
    (CODE, "# normalize_label(), ATTACK_STEPS check, assert 34 canonical classes\n"),

    (MD, "## 3. Cleaning, duplicates and conflicting labels"),
    (CODE, "# NaN / inf handling, duplicate counts, train<->val/test hash overlap removal\n"),

    (MD, "## 4. Sampling (pilot ~200k, then scaled up)"),
    (CODE, "# class-aware sampling with a floor for rare classes and a cap for large ones\n"),

    (MD, "## 5. Partitioning (given train/test + stratified validation)"),
    (CODE, "# stratified validation split on attack_name; row indices persisted to data/splits/\n"),

    (MD, "## 6. Preprocessing pipelines"),
    (CODE, "# ColumnTransformer / Pipeline; StandardScaler for KNN+SVM, none for trees\n"),

    (MD, "## 7. Baseline models (4 models x 3 tasks)"),
    (CODE, "# default hyperparameters, validation metrics, train/predict timing\n"),

    (MD, "## 8. Hyperparameter tuning"),
    (CODE, "# validation / CV search; selection metric F1 (binary) and macro F1 (multiclass)\n"),

    (MD, "## 9. Test-set evaluation (one pass, selected configurations only)"),
    (CODE, "# Tables 1-3, confusion matrices, ROC-AUC / PR-AUC for the binary task\n"),

    (MD, "## 10. Timing results (Table 4)"),
    (CODE, "# train s, predict s, predict ms/sample for all 12 task-model pairs\n"),

    (MD, "## 11. Scaling experiment (pilot vs largest sample)"),
    (CODE, ""),

    (MD, """## 12. Discussion

1. Best model per task - is it the same across all three?
2. How performance changes as the target gets finer; why the metrics are not comparable across target definitions.
3. Most confused attack types in Task 3; do the confusions survive the 5-class grouping?
4. Effect of feature scaling on KNN and SVM.
5. Hyperparameters vs overfitting, generalization and compute cost.
6. What macro F1 and weighted F1 say about minority classes.
7. Best performance / inference-time trade-off per task.
8. Limits of random row-based splitting for network traffic; device-, session-, capture- and time-based alternatives."""),

    (MD, """## References

- Dataset: *CICIoT2023* - Neto, E. C. P., Dadkhah, S., Ferreira, R., Zohourian, A., Lu, R., Ghorbani, A. A. (2023). CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment. *Sensors*, 23(13), 5941. **(to be confirmed against the course handout)**
- scikit-learn, pandas, numpy, pyarrow, xgboost - versions recorded in `results/environment.json`."""),
]


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == CODE:
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.14.3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    out = config.PROJECT_ROOT / "notebooks" / "iot_attack_detection.ipynb"
    if out.exists():
        nb = json.loads(out.read_text(encoding="utf-8"))
        if any(c.get("outputs") for c in nb["cells"]):
            raise SystemExit("refusing to overwrite %s - it already has outputs" % out)
    out.write_text(json.dumps(build(), indent=1), encoding="utf-8")
    print("wrote %s (%d cells)" % (out, len(CELLS)))


if __name__ == "__main__":
    main()
