"""Step 8 prep - why is LinearSVC slow, and which SVM formulation scales.

Pilot baseline: LinearSVC (34 classes, 119,000 x 46, StandardScaler) needed
636 s. This script separates the possible causes:

* solver formulation: ``dual="auto"`` (resolves to the primal problem when
  n_samples > n_features) vs. an explicit ``dual=True``, and the tolerance;
* convergence: ConvergenceWarning count and ``n_iter_`` versus ``max_iter``;
* conditioning of the input: the features are heavily right-skewed (skewness
  up to 345, header_length up to 9.8e6, no negative values), so StandardScaler
  alone leaves extreme outliers; signed log1p + StandardScaler and
  QuantileTransformer are tried;
* parallelism: liblinear trains the 34 one-vs-rest problems sequentially;
  ``OneVsRestClassifier(n_jobs=8)`` spreads them over 8 processes;
* alternatives: Nystroem RBF approximation + linear SVM, and
  ``SGDClassifier(loss="hinge")`` (a linear SVM fitted by SGD, linear cost
  in n, OvR classes in parallel). A small RBF SVC is kept as the reference.

All transformers are fitted on training rows only (inside the pipeline);
metrics are on the validation partition. Each (size, variant) is one resumable
job, see jobs.py.

    python run_svm_diag.py --sizes 30000
    python run_svm_diag.py --sizes 119000 --variants lsvc_std_primal_ovr8,...
"""
from __future__ import annotations

import config  # noqa: F401  (sets the thread caps before numpy loads)

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC, LinearSVC

import evaluation as EV
import jobs
import models as M
import run_step7 as R7

EXPERIMENT = "svm_diag"


def _lsvc(dual="auto", tol=1e-4, max_iter=5000):
    return LinearSVC(C=1.0, dual=dual, tol=tol, max_iter=max_iter,
                     class_weight="balanced", random_state=config.RANDOM_STATE)


def _ovr(est):
    return OneVsRestClassifier(est, n_jobs=config.N_JOBS)


def _sgd():
    return SGDClassifier(loss="hinge", alpha=1e-4, max_iter=1000, tol=1e-3,
                         class_weight="balanced", n_jobs=config.N_JOBS,
                         random_state=config.RANDOM_STATE)


def _nys(n):
    return ("nystroem", Nystroem(kernel="rbf", n_components=n,
                                 random_state=config.RANDOM_STATE))


def _build(scaling, model, extra=()):
    pipe = M._pipe(model, scaling)
    for step in extra:  # inserted just before the model
        pipe.steps.insert(len(pipe.steps) - 1, step)
    return pipe


# key -> (description, builder)
VARIANTS = {
    "lsvc_std_auto": ("LinearSVC, StandardScaler, dual=auto (pilot baseline)",
                      lambda: _build("standard", _lsvc())),
    "lsvc_std_dualtrue": ("LinearSVC, StandardScaler, dual=True",
                          lambda: _build("standard", _lsvc(dual=True))),
    "lsvc_std_primal_tol1e3": ("LinearSVC, StandardScaler, dual=False, tol=1e-3",
                               lambda: _build("standard", _lsvc(dual=False, tol=1e-3))),
    "lsvc_std_primal_ovr8": ("LinearSVC, StandardScaler, dual=False, OvR n_jobs=8",
                             lambda: _build("standard", _ovr(_lsvc(dual=False)))),
    "lsvc_log1p_primal_ovr8": ("LinearSVC, log1p+StandardScaler, dual=False, OvR n_jobs=8",
                               lambda: _build("log1p_standard", _ovr(_lsvc(dual=False)))),
    "lsvc_quantile_primal_ovr8": ("LinearSVC, QuantileTransformer, dual=False, OvR n_jobs=8",
                                  lambda: _build("quantile", _ovr(_lsvc(dual=False)))),
    "nys500_lsvc_log1p": ("Nystroem(500) + LinearSVC, log1p+StandardScaler, OvR n_jobs=8",
                          lambda: _build("log1p_standard", _ovr(_lsvc(dual=False)),
                                         [_nys(500)])),
    "nys1000_lsvc_log1p": ("Nystroem(1000) + LinearSVC, log1p+StandardScaler, OvR n_jobs=8",
                           lambda: _build("log1p_standard", _ovr(_lsvc(dual=False)),
                                          [_nys(1000)])),
    "sgd_hinge_std": ("SGDClassifier(hinge), StandardScaler",
                      lambda: _build("standard", _sgd())),
    "sgd_hinge_log1p": ("SGDClassifier(hinge), log1p+StandardScaler",
                        lambda: _build("log1p_standard", _sgd())),
    "sgd_hinge_quantile": ("SGDClassifier(hinge), QuantileTransformer",
                           lambda: _build("quantile", _sgd())),
    "nys1000_sgd_log1p": ("Nystroem(1000) + SGDClassifier(hinge), log1p+StandardScaler",
                          lambda: _build("log1p_standard", _sgd(), [_nys(1000)])),
    "nys1000_lsvc_quantile": ("Nystroem(1000) + LinearSVC, QuantileTransformer, OvR n_jobs=8",
                              lambda: _build("quantile", _ovr(_lsvc(dual=False)),
                                             [_nys(1000)])),
    "nys1000_sgd_quantile": ("Nystroem(1000) + SGDClassifier(hinge), QuantileTransformer",
                             lambda: _build("quantile", _sgd(), [_nys(1000)])),
    "svc_rbf_quantile": ("SVC RBF (OvO), QuantileTransformer - reference",
                         lambda: _build("quantile",
                                        SVC(kernel="rbf", C=1.0, gamma="scale",
                                            cache_size=1000, class_weight="balanced",
                                            random_state=config.RANDOM_STATE))),
    "svc_rbf_std": ("SVC RBF (OvO), StandardScaler - reference",
                    lambda: _build("standard", SVC(kernel="rbf", C=1.0, gamma="scale",
                                                   cache_size=1000, class_weight="balanced",
                                                   random_state=config.RANDOM_STATE))),
    "svc_rbf_log1p": ("SVC RBF (OvO), log1p+StandardScaler - reference",
                      lambda: _build("log1p_standard",
                                     SVC(kernel="rbf", C=1.0, gamma="scale",
                                         cache_size=1000, class_weight="balanced",
                                         random_state=config.RANDOM_STATE))),
}


def _solver_info(model) -> dict:
    """n_iter_ / max_iter / tol / dual of the fitted linear model(s)."""
    inner = model.estimators_ if isinstance(model, OneVsRestClassifier) else [model]
    est = inner[0]
    n_iter = [int(np.max(e.n_iter_)) for e in inner if hasattr(e, "n_iter_")]
    out = {"max_iter": getattr(est, "max_iter", None), "tol": getattr(est, "tol", None),
           "dual_param": str(getattr(est, "dual", None))}
    if n_iter:
        cap = out["max_iter"] if (out["max_iter"] or 0) > 0 else None  # SVC: -1 = no cap
        out.update(n_iter_max=max(n_iter), n_iter_mean=float(np.mean(n_iter)),
                   n_problems_at_max_iter=(int(sum(i >= cap for i in n_iter))
                                           if cap else 0))
    return out


def worker(key: str, task: str, tag: str) -> None:
    jobs.cap_threads()
    config.set_global_seed()
    _, size_s, variant = key.split("__", 2)
    size = int(size_s[1:])
    desc, builder = VARIANTS[variant]

    data = R7.load_pilot(tag, log=lambda m: None)
    X_tr, y_tr = data["train"]["X"], data["train"]["y"][task]
    X_ev, y_ev = data["val"]["X"], data["val"]["y"][task]
    sub = M.stratified_subsample(y_tr, size, config.RANDOM_STATE)
    X_tr, y_tr = X_tr[sub], y_tr[sub]
    n_classes = len(R7.TASK_CLASSES[task])

    pipe = builder()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe, y_pred, fit_s, pred_s = EV.fit_predict(pipe, X_tr, y_tr, X_ev)
    n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    met = EV.multiclass_metrics(y_ev, y_pred, labels=list(range(n_classes)))

    rec = {
        "key": key, "status": "ok", "task": task, "variant": variant,
        "description": desc, "n_train": int(len(y_tr)), "n_eval": int(len(y_ev)),
        "fit_s": fit_s, "predict_s": pred_s,
        "predict_ms_per_sample": 1000 * pred_s / len(y_ev),
        "convergence_warnings": int(n_conv),
        **_solver_info(pipe[-1]), **met,
        "pipeline": [name for name, _ in pipe.steps],
        "n_jobs": config.N_JOBS,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    jobs.ResultStore(EXPERIMENT).save(key, rec)
    print("%-28s n=%-7d fit %8.2fs  predict %6.2fs  macro_f1 %.4f  acc %.4f  "
          "convwarn %d  n_iter_max %s"
          % (variant, len(y_tr), fit_s, pred_s, met["macro_f1"], met["accuracy"],
             n_conv, rec.get("n_iter_max", "-")))


def summarize() -> pd.DataFrame:
    recs = jobs.ResultStore(EXPERIMENT).all()
    df = pd.DataFrame(recs)
    if df.empty:
        return df
    cols = [c for c in ["n_train", "variant", "status", "fit_s", "predict_s", "macro_f1",
                        "accuracy", "convergence_warnings", "n_iter_max", "n_iter_mean",
                        "n_problems_at_max_iter", "max_iter", "tol", "dual_param",
                        "description"] if c in df.columns]
    df = df[cols].sort_values(["n_train", "variant"])
    df.to_csv(config.RESULTS_DIR / "step8_svm_diag.csv", index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default=None)
    ap.add_argument("--task", default="attack_type")
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--sizes", default="30000")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()

    if a.worker:
        worker(a.worker, a.task, a.tag)
        return

    log = jobs.Logger("step8_svm_diag")
    keys = ["%s__n%d__%s" % (a.task, int(s), v) for s in a.sizes.split(",")
            for v in a.variants.split(",")]
    jobs.run_jobs(__file__, EXPERIMENT, keys, a.timeout, log,
                  extra_args=["--task", a.task, "--tag", a.tag],
                  retry_failed=a.retry_failed)
    df = summarize()
    pd.set_option("display.width", 220)
    log("\n" + df.drop(columns=["description"], errors="ignore").to_string(index=False))
    log("wrote %s" % (config.RESULTS_DIR / "step8_svm_diag.csv"))


if __name__ == "__main__":
    main()
