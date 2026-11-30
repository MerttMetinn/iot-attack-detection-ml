"""Steps 8-10 - hyperparameter tuning, test evaluation and timing, per sample.

    python run_tuning.py --tag pilot      # 200K
    python run_tuning.py --tag n1m        # 1M
    python run_tuning.py --tag n2m        # 2M

Protocol (identical for every sample tag; each tag is its own result set)
--------------------------------------------------------------------------
* Selection uses the **validation** partition only: F1 (Attack positive) for
  the binary task, macro F1 for the 5- and 34-class tasks. Every grid contains
  the library-default (baseline) configuration, so "baseline vs tuned" is read
  off the same run.
* Class imbalance: DT and both SVMs use class_weight="balanced", RF
  "balanced_subsample", XGBoost sample_weight="balanced" (computed on the
  rows it is fitted on). XGBoost was first run unweighted; on the 1M sample
  its rare-class F1 fell as the training imbalance grew (rare classes are
  already used in full, the cap on large classes rises with N), so it was
  re-run weighted on every sample. The unweighted runs are kept in
  results/runs/tune_<tag>_xgb_unweighted/.
* Scaling (Step 6 decision): KNN QuantileTransformer, LinearSVC
  QuantileTransformer, RBF SVC signed log1p + StandardScaler, trees none.
  Every transformer is fitted on training rows only, inside the Pipeline.
* Training rows used for **tuning**:
    KNN, LinearSVC ................ the full training partition
    DT, RF, XGBoost ............... stratified subset of at most 300,000 rows
                                    (stratified on attack_name, same rows for
                                    all three tasks); the selected configuration
                                    is then refitted on the full training
                                    partition
    RBF SVC ....................... stratified subset of 20,000 rows, for tuning
                                    *and* the final model: algorithmic capacity
                                    constraint (O(n^2)-O(n^3) training, one-vs-
                                    one = 561 binary problems on 34 classes,
                                    prediction cost grows with the number of
                                    support vectors)
* KNN tuning: for each metric, ``kneighbors`` is run once on the validation
  rows with the largest k of the grid; the predictions for every smaller k and
  for uniform / distance weighting are derived from that single neighbour list
  (same voting rule as scikit-learn, including its tie-breaking). Neighbours
  do not depend on the labels, so one search serves all three tasks. The KNN
  prediction time reported in the timing table comes from the final model's
  normal ``predict`` on the test set.
* Final evaluation: the selected configuration is fitted once and evaluated
  once on the test partition of the same sample; all models see the same test
  rows. Fit and predict times include the whole pipeline (imputer + scaler).
* CPU: at most 8 workers (config.N_JOBS). Single-threaded estimators (DT, RBF
  SVC) run as 8 parallel processes, multi-threaded ones one at a time.
* Every result is written to results/runs/tune_<tag>/<key>.json the moment it
  is finished; a restart skips everything that already exists.
"""
from __future__ import annotations

import config  # noqa: F401  (sets the thread caps before numpy loads)

import argparse
import json
import re
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

import dataset as DS
import evaluation as EV
import jobs
import labels as L
import models as M

TASKS = ("binary", "category", "attack_type")
CLASSES = {"binary": ["benign", "attack"], "category": L.STEP_ORDER,
           "attack_type": sorted(L.ATTACK_STEPS)}

TREE_TUNE_ROWS = 300_000
RBF_ROWS = M.SVM_RBF_SUBSAMPLE

SCALING = {"knn": "quantile", "svm_linear": "quantile", "svm_rbf": "log1p_standard",
           "dt": "none", "rf": "none", "xgb": "none"}

LABELS = {"knn": "KNN", "dt": "Decision Tree", "svm_rbf": "SVM (RBF SVC, OvO)",
          "svm_linear": "SVM (LinearSVC, OvR)", "rf": "Random Forest",
          "xgb": "XGBoost (GPU)", "knn_unscaled": "KNN (no scaling, reference)"}

GRIDS = {
    "knn": [dict(n_neighbors=k, metric=m, weights=w) for k in (3, 5, 7, 11)
            for m in ("euclidean", "manhattan") for w in ("uniform", "distance")],
    "dt": [dict(max_depth=d, min_samples_leaf=l, criterion=c)
           for d in (8, 16, 24, 32, None) for l in (1, 5, 20) for c in ("gini", "entropy")],
    "svm_rbf": [dict(C=c, gamma=g) for c in (0.1, 1, 10, 100)
                for g in ("scale", 0.005, 0.05, 0.5)],
    "svm_linear": [dict(C=c) for c in (0.01, 0.1, 1, 10, 100)],
    "rf": [dict(n_estimators=n, max_depth=d, max_features=f) for n in (100, 300)
           for d in (None, 30, 15) for f in ("sqrt", 0.5)],
    "xgb": [dict(n_estimators=n, max_depth=d, learning_rate=lr, reg_lambda=rl)
            for n in (200, 500) for d in (6, 10) for lr in (0.1, 0.3) for rl in (1, 10)],
}
BASELINE = {
    "knn": dict(n_neighbors=5, metric="euclidean", weights="uniform"),
    "dt": dict(max_depth=None, min_samples_leaf=1, criterion="gini"),
    "svm_rbf": dict(C=1, gamma="scale"),
    "svm_linear": dict(C=1),
    "rf": dict(n_estimators=100, max_depth=None, max_features="sqrt"),
    "xgb": dict(n_estimators=200, max_depth=6, learning_rate=0.3, reg_lambda=1),
}
SHORT = {"n_neighbors": "k", "metric": "m", "weights": "w", "max_depth": "d",
         "min_samples_leaf": "leaf", "criterion": "crit", "C": "C", "gamma": "g",
         "n_estimators": "n", "max_features": "mf", "learning_rate": "lr",
         "reg_lambda": "l2"}
TIMEOUT = {"knnnb": 4 * 3600, "svm_linear": 1800, "dt": 900, "svm_rbf": 3600,
           "rf": 3600, "xgb": 1800, "final": 4 * 3600}


def cfg_id(params: dict) -> str:
    return "_".join("%s%s" % (SHORT[k], v) for k, v in params.items())


def experiment(tag: str) -> str:
    return "tune_%s" % tag


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
def build(model: str, params: dict, n_classes: int):
    if model == "knn":
        return M.knn(scale=SCALING["knn"], **params)
    if model == "knn_unscaled":
        return M.knn(scale="none", **params)
    if model == "dt":
        return M.decision_tree(**params)
    if model == "rf":
        return M.random_forest(**params)
    if model == "xgb":
        return M.xgboost(n_classes=n_classes, **params)
    if model == "svm_rbf":
        return M.svm_rbf(scale=SCALING["svm_rbf"], **params)
    if model == "svm_linear":
        est = LinearSVC(dual=False, tol=1e-4, max_iter=5000, class_weight="balanced",
                        random_state=config.RANDOM_STATE, **params)
        return M._pipe(OneVsRestClassifier(est, n_jobs=config.N_JOBS), SCALING["svm_linear"])
    raise ValueError(model)


def train_rows(model: str, data: dict, stage: str):
    """Row positions of the training partition used for this model and stage."""
    y = data["train"]["y"]["attack_type"]
    if model == "svm_rbf":
        return M.stratified_subsample(y, RBF_ROWS, config.RANDOM_STATE)
    if model in ("dt", "rf", "xgb") and stage == "tune":
        return M.stratified_subsample(y, TREE_TUNE_ROWS, config.RANDOM_STATE)
    return None  # all rows


def fit_params(model: str, y_tr) -> dict:
    """XGBoost has no class_weight; give it balanced per-row weights instead."""
    if model == "xgb":
        return {"model__sample_weight": compute_sample_weight("balanced", y_tr)}
    return {}


def score_of(task: str, met: dict) -> float:
    return met["f1"] if task == "binary" else met["macro_f1"]


def metrics_for(task: str, y_true, y_pred, scores=None) -> dict:
    if task == "binary":
        return EV.binary_metrics(y_true, y_pred, scores, pos_label=1)
    return EV.multiclass_metrics(y_true, y_pred, labels=list(range(len(CLASSES[task]))))


# --------------------------------------------------------------------------
# workers
# --------------------------------------------------------------------------
class Ctx:
    """Per-process cache: data and training subsets."""

    def __init__(self, tag: str):
        self.tag = tag
        self.data = DS.load(tag)
        self.store = jobs.ResultStore(experiment(tag))
        self._rows = {}

    def train(self, model: str, stage: str):
        key = (model if model in ("svm_rbf", "dt", "rf", "xgb") else "all", stage)
        if key not in self._rows:
            self._rows[key] = train_rows(model, self.data, stage)
        idx = self._rows[key]
        X = self.data["train"]["X"]
        return (np.asarray(X) if idx is None else np.asarray(X[idx])), idx


def worker_grid(ctx: Ctx, key: str) -> None:
    _, task, model, cid = key.split("__")
    params = next(p for p in GRIDS[model] if cfg_id(p) == cid)
    X_tr, idx = ctx.train(model, "tune")
    y_tr = ctx.data["train"]["y"][task]
    y_tr = y_tr if idx is None else y_tr[idx]
    X_ev, y_ev = np.asarray(ctx.data["val"]["X"]), ctx.data["val"]["y"][task]

    pipe = build(model, params, len(CLASSES[task]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe, y_pred, fit_s, pred_s = EV.fit_predict(pipe, X_tr, y_tr, X_ev,
                                                     **fit_params(model, y_tr))
    met = metrics_for(task, y_ev, y_pred)
    rec = {"key": key, "status": "ok", "stage": "tune", "task": task, "model": model,
           "sample_weight": "balanced" if model == "xgb" else None,
           "params": params, "is_baseline": params == BASELINE[model],
           "scaling": SCALING[model], "n_train": int(len(y_tr)), "n_eval": int(len(y_ev)),
           "fit_s": fit_s, "predict_s": pred_s, "score": score_of(task, met),
           "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning)
                                       for w in caught),
           **met, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    ctx.store.save(key, rec)
    print("%-11s %-10s %-34s fit %7.1fs pred %6.1fs score %.4f"
          % (task, model, cid, fit_s, pred_s, rec["score"]))


def knn_vote(nb_labels, nb_dist, k: int, weights: str, n_classes: int):
    """scikit-learn's KNN vote on the first k neighbours -> (pred, proba)."""
    lab = nb_labels[:, :k]
    n = lab.shape[0]
    if weights == "uniform":
        w = np.ones(lab.shape, dtype=np.float64)
    else:
        d = nb_dist[:, :k]
        with np.errstate(divide="ignore"):
            w = 1.0 / d
        zero = np.isinf(w).any(axis=1)
        w[zero] = np.isinf(w[zero]).astype(np.float64)  # exact matches only
    votes = np.zeros((n, n_classes))
    rows = np.repeat(np.arange(n), k)
    np.add.at(votes, (rows, lab.ravel()), w.ravel())
    proba = votes / votes.sum(axis=1, keepdims=True)
    return votes.argmax(axis=1), proba  # argmax = lowest class on ties, as sklearn


def worker_knn(ctx: Ctx, key: str) -> None:
    """One neighbour search per metric; all k / weights / tasks derived."""
    metric = key.split("__")[1]
    kmax = max(p["n_neighbors"] for p in GRIDS["knn"])
    X_tr, _ = ctx.train("knn", "tune")
    X_ev = np.asarray(ctx.data["val"]["X"])
    y_dummy = ctx.data["train"]["y"]["attack_type"]

    pipe = build("knn", dict(n_neighbors=kmax, metric=metric, weights="uniform"), 34)
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_dummy)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    Z = pipe[:-1].transform(X_ev)
    dist, nb = pipe[-1].kneighbors(Z, n_neighbors=kmax)
    search_s = time.perf_counter() - t0

    check = {}
    for task in TASKS:
        y_tr = ctx.data["train"]["y"][task]
        y_ev = ctx.data["val"]["y"][task]
        nb_lab = y_tr[nb].astype(np.int64)
        for p in GRIDS["knn"]:
            if p["metric"] != metric:
                continue
            y_pred, proba = knn_vote(nb_lab, dist, p["n_neighbors"], p["weights"],
                                     len(CLASSES[task]))
            met = metrics_for(task, y_ev, y_pred)
            gk = "tune__%s__knn__%s" % (task, cfg_id(p))
            ctx.store.save(gk, {
                "key": gk, "status": "ok", "stage": "tune", "task": task, "model": "knn",
                "params": p, "is_baseline": p == BASELINE["knn"], "scaling": SCALING["knn"],
                "n_train": int(len(y_tr)), "n_eval": int(len(y_ev)),
                "fit_s": fit_s, "predict_s": None,
                "shared_neighbor_search_s": search_s, "score": score_of(task, met),
                **met, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        # sanity check of the derivation against sklearn's own predict
        # (cheap on the pilot; skipped on large samples)
        if len(y_ev) <= 50_000:
            ref = build("knn", dict(n_neighbors=5, metric=metric, weights="uniform"),
                        len(CLASSES[task])).fit(X_tr, y_tr)
            for w in ("uniform", "distance"):
                ref.set_params(model__weights=w)
                der, _ = knn_vote(nb_lab, dist, 5, w, len(CLASSES[task]))
                check["%s_k5_%s" % (task, w)] = float((ref.predict(X_ev) == der).mean())

    ctx.store.save(key, {"key": key, "status": "ok", "metric": metric, "k_max": kmax,
                         "fit_s": fit_s, "neighbor_search_s": search_s,
                         "n_train": int(len(X_tr)), "n_eval": int(len(X_ev)),
                         "derivation_agreement_with_sklearn": check,
                         "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    print("knn %-9s fit %.1fs  kneighbors(k=%d) %.1fs  check %s"
          % (metric, fit_s, kmax, search_s, check))


def select(store: jobs.ResultStore, task: str, model: str) -> dict:
    recs = [store.get("tune__%s__%s__%s" % (task, model, cfg_id(p))) for p in GRIDS[model]]
    ok = [r for r in recs if r and r.get("status") == "ok"]
    if not ok:
        raise RuntimeError("no tuning results for %s/%s" % (task, model))
    # best validation score; ties -> cheaper fit
    best = max(ok, key=lambda r: (round(r["score"], 6), -(r["fit_s"] or 0)))
    base = next((r for r in ok if r["is_baseline"]), None)
    return {"best": best, "baseline": base, "n_configs": len(GRIDS[model]),
            "n_ok": len(ok), "n_failed": len(GRIDS[model]) - len(ok)}


def worker_final(ctx: Ctx, key: str) -> None:
    _, task, model = key.split("__")
    tuned_model = "knn" if model == "knn_unscaled" else model
    sel = select(ctx.store, task, tuned_model)
    params = sel["best"]["params"]
    n_classes = len(CLASSES[task])

    X_tr, idx = ctx.train(model if model != "knn_unscaled" else "knn", "final")
    y_tr = ctx.data["train"]["y"][task]
    y_tr = y_tr if idx is None else y_tr[idx]
    X_te, y_te = np.asarray(ctx.data["test"]["X"]), ctx.data["test"]["y"][task]

    pipe = build(model, params, n_classes)
    pipe, y_pred, fit_s, pred_s = EV.fit_predict(pipe, X_tr, y_tr, X_te,
                                                 **fit_params(model, y_tr))
    scores = EV.decision_scores(pipe, X_te) if task == "binary" else None
    met = metrics_for(task, y_te, y_pred, scores)

    out_dir = config.RESULTS_DIR / ("final_%s" % ctx.tag)
    fig_dir = config.FIGURES_DIR / ctx.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = "%s__%s" % (task, model)
    np.save(out_dir / ("%s__y_pred.npy" % stem), y_pred.astype(np.int16))
    names = CLASSES[task]
    cm = EV.confusion_df(y_te, y_pred, names)
    cm.to_csv(out_dir / ("%s__confusion.csv" % stem))
    EV.per_class_table(y_te, y_pred, names).to_csv(out_dir / ("%s__per_class.csv" % stem),
                                                   index=False)
    if task == "attack_type":
        EV.top_confusions(cm, k=15).to_csv(out_dir / ("%s__top_confusions.csv" % stem),
                                           index=False)
    EV.plot_confusion(EV.confusion_df(y_te, y_pred, names, normalize="true"),
                      fig_dir / ("cm_%s.png" % stem),
                      "%s - %s (%s, test, row-normalized)" % (LABELS[model], task, ctx.tag))

    base = sel["baseline"]
    rec = {
        "key": key, "status": "ok", "stage": "final", "tag": ctx.tag, "task": task,
        "model": model, "label": LABELS[model],
        "scaling": "none" if model == "knn_unscaled" else SCALING[model],
        "params": params, "sample_weight": "balanced" if model == "xgb" else None,
        "n_configs": sel["n_configs"], "n_configs_failed": sel["n_failed"],
        "tuning_rows": sel["best"]["n_train"], "val_rows": sel["best"]["n_eval"],
        "val_score_tuned": sel["best"]["score"],
        "val_score_baseline": base["score"] if base else None,
        "baseline_params": BASELINE[tuned_model],
        "n_train_final": int(len(y_tr)), "n_test": int(len(y_te)),
        "fit_s": fit_s, "predict_s": pred_s,
        "predict_ms_per_sample": 1000 * pred_s / len(y_te),
        "refit_on_full_train": idx is None and sel["best"]["n_train"] < len(y_tr),
        **met, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    ctx.store.save(key, rec)
    print("FINAL %-11s %-13s fit %8.1fs predict %7.1fs  test %s %.4f  (val %.4f)"
          % (task, model, fit_s, pred_s, "f1" if task == "binary" else "macro_f1",
             score_of(task, met), sel["best"]["score"]))


def worker(keys: str, tag: str) -> None:
    jobs.cap_threads()
    config.set_global_seed()
    ctx = Ctx(tag)
    for key in keys.split(","):
        if ctx.store.done(key):
            continue
        kind = key.split("__")[0]
        {"tune": worker_grid, "knnnb": worker_knn, "final": worker_final}[kind](ctx, key)


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def chunks(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def grid_keys(task, model):
    return ["tune__%s__%s__%s" % (task, model, cfg_id(p)) for p in GRIDS[model]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default=None)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--stages", default="knn,svm_linear,dt,svm_rbf,rf,xgb,final")
    ap.add_argument("--final-models",
                    default="dt,xgb,svm_linear,rf,svm_rbf,knn,knn_unscaled",
                    help="final evaluations to run, in this order")
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()

    if a.worker:
        worker(a.worker, a.tag)
        return

    jobs.keep_awake()
    log = jobs.Logger("tune_%s" % a.tag)
    log("=== run_tuning tag=%s stages=%s" % (a.tag, a.stages))
    DS.build(a.tag, log=log)
    exp = experiment(a.tag)
    run = lambda batches, kind, par: jobs.run_batches(  # noqa: E731
        __file__, exp, batches, TIMEOUT[kind], log, extra_args=["--tag", a.tag],
        parallel=par, retry_failed=a.retry_failed)

    t_start = time.perf_counter()
    for stage in a.stages.split(","):
        t0 = time.perf_counter()
        log("--- stage %s" % stage)
        if stage == "knn":
            run([["knnnb__euclidean"], ["knnnb__manhattan"]], "knnnb", 1)
        elif stage in ("dt", "svm_rbf"):      # single-threaded: 8 processes
            size = 6 if stage == "dt" else 2
            run([c for t in TASKS for c in chunks(grid_keys(t, stage), size)], stage,
                config.N_JOBS)
        elif stage in ("svm_linear", "rf", "xgb"):  # multi-threaded: one at a time
            run([c for t in TASKS for c in chunks(grid_keys(t, stage), 4)], stage, 1)
        elif stage == "final":
            order = a.final_models.split(",")
            run([["final__%s__%s" % (t, m)] for m in order for t in TASKS], "final", 1)
        log("--- stage %s done in %.1f min" % (stage, (time.perf_counter() - t0) / 60))
    log("=== all stages done in %.1f min" % ((time.perf_counter() - t_start) / 60))


if __name__ == "__main__":
    main()
