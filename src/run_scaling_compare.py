"""Step 6 - scaling options for KNN and SVM (discussion question 4).

Four options, compared on the validation partition for all three tasks:
``none``, ``standard`` (StandardScaler), ``log1p_standard`` (signed log1p,
then StandardScaler) and ``quantile`` (QuantileTransformer, normal output).
Every transformer is fitted on training rows only, inside the pipeline.

Models: KNN (full pilot training partition), RBF SVC (stratified subsample,
quadratic cost) and the linear SVM (LinearSVC, primal, OvR with n_jobs=8).
Each (task, model, scaling) is one resumable job, see jobs.py.

Writes results/step6_<tag>_scaler_comparison.csv (long) and
results/step6_<tag>_scaler_table.csv (task x model rows, one column per option).
The final pipeline uses the best *scaled* option per model family (the
assignment requires KNN and SVM to be scaled); ``none`` is kept as reference.
"""
from __future__ import annotations

import config  # noqa: F401  (sets the thread caps before numpy loads)

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

import evaluation as EV
import jobs
import models as M
import run_step7 as R7

EXPERIMENT = "scaler_compare"
TASKS = ("binary", "category", "attack_type")


def _linear_svm(scaling):
    est = LinearSVC(C=1.0, dual=False, tol=1e-4, max_iter=5000, class_weight="balanced",
                    random_state=config.RANDOM_STATE)
    return M._pipe(OneVsRestClassifier(est, n_jobs=config.N_JOBS), scaling)


# key -> (label, builder(scaling), training rows cap or None)
MODELS = {
    "knn": ("KNN (k=5, euclidean)", lambda s: M.knn(scale=s), None),
    "svm_rbf": ("SVM RBF (SVC, OvO)", lambda s: M.svm_rbf(scale=s), M.SVM_RBF_SUBSAMPLE),
    "svm_linear": ("SVM linear (LinearSVC, OvR)", _linear_svm, None),
}


def worker(key: str, tag: str) -> None:
    jobs.cap_threads()
    config.set_global_seed()
    task, model, scaling = key.split("__")
    label, builder, cap = MODELS[model]

    data = R7.load_pilot(tag, log=lambda m: None)
    X_tr, y_tr = data["train"]["X"], data["train"]["y"][task]
    X_ev, y_ev = data["val"]["X"], data["val"]["y"][task]
    if cap is not None and cap < len(y_tr):
        sub = M.stratified_subsample(y_tr, cap, config.RANDOM_STATE)
        X_tr, y_tr = X_tr[sub], y_tr[sub]

    pipe = builder(scaling)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe, y_pred, fit_s, pred_s = EV.fit_predict(pipe, X_tr, y_tr, X_ev)
    n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)

    if task == "binary":
        met = EV.binary_metrics(y_ev, y_pred, None, pos_label=1)
        score_name = "f1"
    else:
        met = EV.multiclass_metrics(y_ev, y_pred,
                                    labels=list(range(len(R7.TASK_CLASSES[task]))))
        score_name = "macro_f1"

    rec = {
        "key": key, "status": "ok", "task": task, "model_key": model, "model": label,
        "scaling": scaling, "n_train": int(len(y_tr)), "n_eval": int(len(y_ev)),
        "fit_s": fit_s, "predict_s": pred_s,
        "predict_ms_per_sample": 1000 * pred_s / len(y_ev),
        "selection_metric": score_name, "score": met[score_name],
        "convergence_warnings": int(n_conv), **met,
        "pipeline": [name for name, _ in pipe.steps],
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    jobs.ResultStore(EXPERIMENT).save(key, rec)
    print("%-11s %-28s %-15s fit %8.2fs  predict %6.2fs  %s %.4f  convwarn %d"
          % (task, label, scaling, fit_s, pred_s, score_name, met[score_name], n_conv))


def summarize(tag: str) -> pd.DataFrame:
    df = pd.DataFrame(jobs.ResultStore(EXPERIMENT).all())
    if df.empty:
        return df
    df.to_csv(config.RESULTS_DIR / ("step6_%s_scaler_comparison.csv" % tag), index=False)
    ok = df[df["status"] == "ok"]
    table = ok.pivot_table(index=["task", "model"], columns="scaling", values="score")
    table = table.reindex(columns=[s for s in M.SCALERS if s in table.columns])
    scaled = [c for c in table.columns if c != "none"]
    table["best_scaled"] = table[scaled].idxmax(axis=1)
    table.to_csv(config.RESULTS_DIR / ("step6_%s_scaler_table.csv" % tag))
    return table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default=None)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--scalers", default=",".join(M.SCALERS))
    ap.add_argument("--timeout", type=float, default=1200)
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()

    if a.worker:
        worker(a.worker, a.tag)
        return

    log = jobs.Logger("step6_scaler_compare")
    keys = ["%s__%s__%s" % (t, m, s) for t in a.tasks.split(",")
            for m in a.models.split(",") for s in a.scalers.split(",")]
    jobs.run_jobs(__file__, EXPERIMENT, keys, a.timeout, log,
                  extra_args=["--tag", a.tag], retry_failed=a.retry_failed)
    table = summarize(a.tag)
    pd.set_option("display.width", 200)
    log("\n" + table.round(4).to_string())


if __name__ == "__main__":
    main()
