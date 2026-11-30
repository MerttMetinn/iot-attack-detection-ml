"""Metrics, timing and confusion-matrix helpers shared by Steps 7-11.

Metric convention: every value is a **proportion in [0, 1]**, never a
percentage, unless a column name says otherwise.

Timing convention: ``fit_seconds`` and ``predict_seconds`` are measured around
the *whole pipeline*, so imputation and scaling are **included** in both.
``predict_ms_per_sample`` = predict_seconds / n_samples * 1000, measured on one
single batch covering the whole evaluation partition.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


@dataclass
class RunResult:
    task: str
    model: str
    config: str                 # "baseline" or "tuned"
    n_train: int
    n_eval: int
    fit_seconds: float
    predict_seconds: float
    metrics: dict
    params: dict = field(default_factory=dict)
    notes: str = ""

    @property
    def predict_ms_per_sample(self) -> float:
        return 1000.0 * self.predict_seconds / self.n_eval

    def row(self) -> dict:
        return {
            "task": self.task, "model": self.model, "config": self.config,
            "n_train": self.n_train, "n_eval": self.n_eval,
            "fit_s": round(self.fit_seconds, 3),
            "predict_s": round(self.predict_seconds, 3),
            "predict_ms_per_sample": round(self.predict_ms_per_sample, 5),
            **{k: (round(v, 6) if isinstance(v, float) else v)
               for k, v in self.metrics.items()},
            "notes": self.notes,
        }


def fit_predict(pipeline, X_tr, y_tr, X_ev, **fit_params):
    """Fit and predict, timing the full pipeline (preprocessing included)."""
    t0 = time.perf_counter()
    pipeline.fit(X_tr, y_tr, **fit_params)
    fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_pred = pipeline.predict(X_ev)
    pred_s = time.perf_counter() - t0
    return pipeline, y_pred, fit_s, pred_s


def decision_scores(pipeline, X, positive_index: int = 1):
    """Scores for ROC-AUC / PR-AUC, or None if the model offers none."""
    est = pipeline[-1] if hasattr(pipeline, "__getitem__") else pipeline
    if hasattr(est, "predict_proba"):
        try:
            p = pipeline.predict_proba(X)
            return p[:, positive_index] if p.ndim == 2 and p.shape[1] == 2 else p
        except (AttributeError, NotImplementedError):
            pass
    if hasattr(est, "decision_function"):
        try:
            return pipeline.decision_function(X)
        except (AttributeError, NotImplementedError):
            pass
    return None


def binary_metrics(y_true, y_pred, scores=None, pos_label: int = 1) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[pos_label], average="binary", pos_label=pos_label,
        zero_division=0,
    )
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(p), "recall": float(r), "f1": float(f1),
        "balanced_f1_macro": float(f1_score(y_true, y_pred, average="macro",
                                            zero_division=0)),
    }
    if scores is not None:
        s = np.asarray(scores)
        if s.ndim == 1:
            out["roc_auc"] = float(roc_auc_score(y_true, s))
            out["pr_auc"] = float(average_precision_score(y_true, s))
    return out


def multiclass_metrics(y_true, y_pred, labels=None) -> dict:
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    wp, wr, wf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf1),
        "weighted_precision": float(wp), "weighted_recall": float(wr),
        "weighted_f1": float(wf1),
    }


def per_class_table(y_true, y_pred, class_names) -> pd.DataFrame:
    rep = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, output_dict=True, zero_division=0,
    )
    rows = []
    for name in class_names:
        d = rep[name]
        rows.append({"class": name, "precision": d["precision"], "recall": d["recall"],
                     "f1": d["f1-score"], "support": int(d["support"])})
    return pd.DataFrame(rows)


def confusion_df(y_true, y_pred, class_names, normalize: str | None = None) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))),
                          normalize=normalize)
    return pd.DataFrame(cm, index=class_names, columns=class_names)


def top_confusions(cm: pd.DataFrame, k: int = 15) -> pd.DataFrame:
    """Most frequent off-diagonal (true -> predicted) pairs."""
    arr = cm.to_numpy(dtype=float).copy()
    np.fill_diagonal(arr, 0.0)
    flat = np.argsort(arr.ravel())[::-1][:k]
    rows = []
    for f in flat:
        i, j = divmod(int(f), arr.shape[1])
        if arr[i, j] <= 0:
            continue
        rows.append({
            "true_class": cm.index[i], "predicted_class": cm.columns[j],
            "count": int(arr[i, j]) if float(arr[i, j]).is_integer() else arr[i, j],
            "share_of_true_class": float(arr[i, j] / max(cm.iloc[i].sum(), 1e-12)),
        })
    return pd.DataFrame(rows)


def plot_confusion(cm: pd.DataFrame, path, title: str, normalized: bool = True,
                   figsize=None, annot=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    n = len(cm)
    if figsize is None:
        figsize = (max(6.0, 0.42 * n + 3.5), max(5.0, 0.38 * n + 3.0))
    if annot is None:
        annot = n <= 12

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm, ax=ax, cmap="rocket_r", square=True,
        vmin=0, vmax=1 if normalized else None,
        annot=annot, fmt=".2f" if normalized else "d",
        annot_kws={"size": 8},
        cbar_kws={"label": "row-normalized share" if normalized else "records"},
        linewidths=0.3, linecolor="white",
    )
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
