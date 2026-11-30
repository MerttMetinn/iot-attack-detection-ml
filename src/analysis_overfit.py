"""Discussion question 5 - complexity sweeps: train vs validation score and cost.

Pilot sample, 34-class task (macro F1). One hyperparameter is varied at a time,
the others stay at the tuned/baseline values:

  Decision Tree   max_depth        (training rows: full pilot train, 119,000)
  KNN             n_neighbors      (Quantile scaling, euclidean, uniform)
  RBF SVC         gamma, C = 10    (20,000-row stratified subset, log1p+Standard)

Training-set scores are computed on a fixed 20,000-row stratified subset of the
training rows the model was fitted on (KNN and SVC prediction is expensive), the
validation score on the full validation partition. The gap between the two is
the overfitting signal.

Writes results/discussion/q5_complexity_sweep.csv and figures/q5_complexity_sweep.png
"""
from __future__ import annotations

import config  # noqa: F401

import time

import numpy as np
import pandas as pd

import dataset as DS
import evaluation as EV
import jobs
import models as M

TASK = "attack_type"
LABELS34 = list(range(34))


def macro(y, p) -> float:
    return EV.multiclass_metrics(y, p, labels=LABELS34)["macro_f1"]


def run(rows, model, param, value, pipe, X_tr, y_tr, X_ev, y_ev, sub):
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    val = macro(y_ev, pipe.predict(X_ev))
    pred_s = time.perf_counter() - t0
    train = macro(y_tr[sub], pipe.predict(X_tr[sub]))
    extra = {}
    est = pipe[-1]
    if hasattr(est, "get_n_leaves"):
        extra["size"] = int(est.get_n_leaves())
    elif hasattr(est, "n_support_"):
        extra["size"] = int(est.n_support_.sum())
    rows.append({"model": model, "param": param, "value": str(value), "train_macro_f1": train,
                 "val_macro_f1": val, "gap": train - val, "fit_s": fit_s,
                 "predict_val_s": pred_s, **extra})
    print("%-8s %-10s %-6s train %.4f  val %.4f  fit %6.1fs  pred %6.1fs  %s"
          % (model, param, value, train, val, fit_s, pred_s, extra))


def main() -> None:
    import sys
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(config.RESULTS_DIR / "discussion" / "q5_complexity_sweep.csv"))
        return
    jobs.cap_threads()
    config.set_global_seed()
    d = DS.load("pilot")
    X, y = np.asarray(d["train"]["X"]), d["train"]["y"][TASK]
    X_ev, y_ev = np.asarray(d["val"]["X"]), d["val"]["y"][TASK]
    sub = M.stratified_subsample(y, 20_000, config.RANDOM_STATE)
    rows = []

    for depth in (2, 4, 6, 8, 12, 16, 24, 32, None):
        run(rows, "dt", "max_depth", depth, M.decision_tree(max_depth=depth),
            X, y, X_ev, y_ev, sub)
    for k in (1, 3, 5, 11, 21, 51):
        run(rows, "knn", "n_neighbors", k, M.knn(scale="quantile", n_neighbors=k),
            X, y, X_ev, y_ev, sub)
    Xs, ys = X[sub], y[sub]
    all_rows = np.arange(len(ys))
    for g in (0.005, 0.05, 0.5, 5.0):
        run(rows, "svm_rbf", "gamma", g, M.svm_rbf(scale="log1p_standard", C=10, gamma=g),
            Xs, ys, X_ev, y_ev, all_rows)

    df = pd.DataFrame(rows)
    out = config.RESULTS_DIR / "discussion"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "q5_complexity_sweep.csv", index=False)
    plot(df)


def plot(df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("dt", "Decision Tree: max_depth"), ("knn", "KNN: n_neighbors (k)"),
              ("svm_rbf", "RBF SVC: gamma (C = 10)")]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.1), sharey=True)
    for ax, (m, title) in zip(axes, panels):
        g = df[df["model"] == m]
        x = np.arange(len(g))
        ax.plot(x, g["train_macro_f1"], color="#eb6834", linewidth=2, marker="o",
                markersize=6, markeredgecolor="white", label="training rows")
        ax.plot(x, g["val_macro_f1"], color="#2a78d6", linewidth=2, marker="o",
                markersize=6, markeredgecolor="white", label="validation")
        ax.set_xticks(x)
        def lab(v):
            s = str(v)
            if s in ("None", "nan"):
                return "none"
            return s[:-2] if s.endswith(".0") else s
        ax.set_xticklabels([lab(v) for v in g["value"]], fontsize=8)
        ax.set_title(title, fontsize=9.5, loc="left", color="#0b0b0b")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors="#52514e", labelsize=8)
    axes[0].set_ylabel("macro F1, 34 classes (proportion)", fontsize=8.5, color="#52514e")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    fig.suptitle("Model complexity vs. training and validation score (pilot, 34-class task)",
                 fontsize=11, x=0.01, ha="left", color="#0b0b0b")
    fig.tight_layout(rect=(0, 0.09, 1, 0.92))
    fig.savefig(config.FIGURES_DIR / "q5_complexity_sweep.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
