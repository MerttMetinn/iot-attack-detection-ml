"""Step 6 - preprocessing pipelines and model factory.

Protocol
--------
* Every estimator is wrapped in an sklearn ``Pipeline``, so ``fit`` touches
  training rows only and the fitted imputer/scaler are reused unchanged on
  validation and test data.
* ``SimpleImputer`` is present even though this dataset has no missing values
  (Step 3): it costs nothing and keeps the pipeline correct for other releases.
* Scaling is applied **only** for KNN and SVM. Tree-based models
  (Decision Tree, Random Forest, XGBoost) are scale-invariant, so they run on
  raw features. The scaling choice is a named option (``SCALERS``):
  ``none``, ``standard``, ``log1p_standard`` (signed log1p, then
  StandardScaler) and ``quantile`` (QuantileTransformer). Every transformer is
  fitted on training rows only, inside the pipeline.
* Class imbalance is handled with ``class_weight="balanced"`` where the
  estimator supports it, never by resampling the evaluation data.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer, StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from config import N_JOBS, RANDOM_STATE


@dataclass
class ModelSpec:
    """One model as it appears in the results tables."""
    key: str
    label: str
    needs_scaling: bool
    builder: object
    # cap on training rows; None = use the whole training partition
    train_subsample: int | None = None
    # the model answers predict_proba / decision_function (for ROC-AUC, PR-AUC)
    has_scores: bool = True
    notes: str = ""
    tuned_params: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# scaling options
# --------------------------------------------------------------------------
def signed_log1p(X):
    """sign(x) * log1p(|x|): compresses heavy right tails, defined for x < 0."""
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


SCALERS = ("none", "standard", "log1p_standard", "quantile")


def scaler_steps(scaling) -> list:
    """Pipeline steps for a scaling option; bool kept for older callers."""
    if scaling is True:
        scaling = "standard"
    elif scaling is False or scaling is None:
        scaling = "none"
    if scaling == "none":
        return []
    if scaling == "standard":
        return [("scaler", StandardScaler())]
    if scaling == "log1p_standard":
        return [("log1p", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
                ("scaler", StandardScaler())]
    if scaling == "quantile":
        return [("scaler", QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                               subsample=200_000,
                                               random_state=RANDOM_STATE))]
    raise ValueError("unknown scaling option %r" % (scaling,))


def _pipe(estimator, scaling) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    steps += scaler_steps(scaling)
    steps.append(("model", estimator))
    return Pipeline(steps)


# --------------------------------------------------------------------------
# baseline configurations (library defaults unless stated)
# --------------------------------------------------------------------------
def knn(scale=True, **kw) -> Pipeline:
    params = dict(n_neighbors=5, weights="uniform", metric="minkowski", p=2, n_jobs=N_JOBS)
    params.update(kw)
    return _pipe(KNeighborsClassifier(**params), scale)


def decision_tree(**kw) -> Pipeline:
    params = dict(criterion="gini", random_state=RANDOM_STATE, class_weight="balanced")
    params.update(kw)
    return _pipe(DecisionTreeClassifier(**params), False)


def svm_rbf(scale=True, **kw) -> Pipeline:
    params = dict(kernel="rbf", C=1.0, gamma="scale", cache_size=1000,
                  class_weight="balanced", random_state=RANDOM_STATE)
    params.update(kw)
    return _pipe(SVC(**params), scale)


def svm_linear(scale=True, **kw) -> Pipeline:
    params = dict(C=1.0, dual="auto", class_weight="balanced",
                  random_state=RANDOM_STATE, max_iter=5000)
    params.update(kw)
    return _pipe(LinearSVC(**params), scale)


def random_forest(**kw) -> Pipeline:
    params = dict(n_estimators=100, n_jobs=N_JOBS, random_state=RANDOM_STATE,
                  class_weight="balanced_subsample")
    params.update(kw)
    return _pipe(RandomForestClassifier(**params), False)


def xgboost(n_classes: int = 2, use_gpu: bool = True, **kw) -> Pipeline:
    from xgboost import XGBClassifier

    params = dict(
        n_estimators=200, max_depth=6, learning_rate=0.3,
        tree_method="hist", device="cuda" if use_gpu else "cpu",
        random_state=RANDOM_STATE, verbosity=0, n_jobs=N_JOBS,
    )
    if n_classes > 2:
        params.update(objective="multi:softprob", num_class=n_classes)
    else:
        params.update(objective="binary:logistic")
    params.update(kw)
    return _pipe(XGBClassifier(**params), False)


# --------------------------------------------------------------------------
# the model line-up used for every task
# --------------------------------------------------------------------------
# SVM note: SVC has roughly quadratic training cost and its multiclass
# strategy is one-vs-one (34 classes -> 561 binary problems), so the RBF
# variant is fitted on a stratified subsample. LinearSVC is one-vs-rest and
# scales linearly, so it runs on the full training partition. Both are
# reported; the assignment's "SVM" row uses the stronger of the two.
SVM_RBF_SUBSAMPLE = 20_000


def model_lineup(n_classes: int, rbf_subsample: int = SVM_RBF_SUBSAMPLE,
                 use_gpu: bool = True) -> list:
    return [
        ModelSpec("knn", "KNN", True, lambda: knn(scale=True)),
        ModelSpec("dt", "Decision Tree", False, lambda: decision_tree()),
        ModelSpec("svm_rbf", "SVM (RBF SVC, OvO)", True, lambda: svm_rbf(scale=True),
                  train_subsample=rbf_subsample, has_scores=False,
                  notes="fitted on a stratified subsample of %s rows" % format(
                      rbf_subsample, ",")),
        ModelSpec("svm_linear", "SVM (LinearSVC, OvR)", True,
                  lambda: svm_linear(scale=True), has_scores=True,
                  notes="decision_function only, no probabilities"),
        ModelSpec("rf", "Random Forest", False, lambda: random_forest()),
        ModelSpec("xgb", "XGBoost (GPU)", False,
                  lambda: xgboost(n_classes=n_classes, use_gpu=use_gpu),
                  notes="device=cuda, tree_method=hist"),
    ]


# unscaled counterparts, for discussion question 4
def scaling_ablation(rbf_subsample: int = SVM_RBF_SUBSAMPLE) -> list:
    return [
        ModelSpec("knn_unscaled", "KNN (no scaling)", False, lambda: knn(scale=False)),
        ModelSpec("knn", "KNN (StandardScaler)", True, lambda: knn(scale=True)),
        ModelSpec("svm_rbf_unscaled", "SVM RBF (no scaling)", False,
                  lambda: svm_rbf(scale=False), train_subsample=rbf_subsample,
                  has_scores=False),
        ModelSpec("svm_rbf", "SVM RBF (StandardScaler)", True,
                  lambda: svm_rbf(scale=True), train_subsample=rbf_subsample,
                  has_scores=False),
    ]


def stratified_subsample(y: np.ndarray, n: int, seed: int = RANDOM_STATE) -> np.ndarray:
    """Indices of a class-stratified subsample, every class kept."""
    if n >= len(y):
        return np.arange(len(y))
    classes, counts = np.unique(y, return_counts=True)
    share = counts / counts.sum()
    alloc = np.maximum(1, np.floor(share * n)).astype(int)
    alloc = np.minimum(alloc, counts)
    # distribute the rounding remainder to the largest classes
    short = n - int(alloc.sum())
    if short > 0:
        for i in np.argsort(-counts):
            if short == 0:
                break
            room = counts[i] - alloc[i]
            take = min(room, short)
            alloc[i] += take
            short -= take
    out = []
    for i, c in enumerate(classes):
        pool = np.flatnonzero(y == c)
        rng = np.random.default_rng([seed, int(c)])
        out.append(pool if alloc[i] >= len(pool)
                   else rng.choice(pool, size=int(alloc[i]), replace=False))
    idx = np.concatenate(out)
    idx.sort()
    return idx
