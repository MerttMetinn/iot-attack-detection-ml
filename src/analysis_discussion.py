"""Step 12 - analyses behind the discussion questions (largest sample).

Writes results/discussion/:
  q3_top_pairs_count.csv        most frequent 34-class confusions (records)
  q3_top_pairs_rate.csv         largest confusions as a share of the true class
  q3_within_category.csv        share of 34-class errors that stay inside one category
  q3_collapsed_vs_5class.csv    34-class predictions collapsed to categories vs the
                                dedicated 5-class model (per-category recall)
  q6_macro_vs_weighted.csv      macro vs weighted F1 and the gap, per task x model
  q6_rare_class_f1.csv          per-class F1 of the rarest classes, per model
  q7_tradeoff.csv               test score vs predict ms/sample, Pareto flag
"""
from __future__ import annotations

import config  # noqa: F401

import argparse

import numpy as np
import pandas as pd

import labels as L
import run_tuning as T

MODELS = ["knn", "dt", "svm_rbf", "svm_linear", "rf", "xgb"]


def load_cm(tag, task, model):
    return pd.read_csv(config.RESULTS_DIR / ("final_%s" % tag) /
                       ("%s__%s__confusion.csv" % (task, model)), index_col=0)


def pairs(cm: pd.DataFrame, by: str, k: int = 15) -> pd.DataFrame:
    counts = cm.to_numpy(dtype=float)
    rate = counts / counts.sum(axis=1, keepdims=True)
    key = (counts if by == "count" else rate).copy()
    np.fill_diagonal(key, 0)
    rows = []
    for f in np.argsort(-key.ravel())[:k]:
        i, j = divmod(int(f), key.shape[1])
        t, p = cm.index[i], cm.columns[j]
        rows.append({"true_class": t, "predicted_class": p, "records": int(counts[i, j]),
                     "share_of_true_class": rate[i, j],
                     "true_category": L.ATTACK_STEPS[t], "predicted_category": L.ATTACK_STEPS[p],
                     "same_category": L.ATTACK_STEPS[t] == L.ATTACK_STEPS[p]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="n2m")
    a = ap.parse_args()
    out = config.RESULTS_DIR / "discussion"
    out.mkdir(exist_ok=True)
    summary = pd.read_csv(config.RESULTS_DIR / ("final_%s_summary.csv" % a.tag))

    # ---- Q3 ---------------------------------------------------------------
    within, collapsed = [], []
    for m in MODELS:
        cm = load_cm(a.tag, "attack_type", m)
        err = cm.to_numpy(dtype=float)
        np.fill_diagonal(err, 0)
        step = np.array([L.ATTACK_STEPS[c] for c in cm.index])
        same = step[:, None] == step[None, :]
        within.append({"model": T.LABELS[m], "errors": int(err.sum()),
                       "within_category_errors": int(err[same].sum()),
                       "within_category_share": err[same].sum() / err.sum()})
        steps = pd.Series(step, index=cm.index)
        col = cm.T.groupby(steps).sum().T.groupby(steps).sum()
        c5 = load_cm(a.tag, "category", m)
        col = col.reindex(index=c5.index, columns=c5.columns)
        for c in c5.index:
            collapsed.append({"model": T.LABELS[m], "category": c,
                              "recall_34class_collapsed": col.loc[c, c] / col.loc[c].sum(),
                              "recall_5class_model": c5.loc[c, c] / c5.loc[c].sum(),
                              "support": int(c5.loc[c].sum())})
        if m in ("rf", "xgb"):
            pairs(cm, "count").assign(model=T.LABELS[m]).to_csv(
                out / ("q3_top_pairs_count_%s.csv" % m), index=False)
            pairs(cm, "rate").assign(model=T.LABELS[m]).to_csv(
                out / ("q3_top_pairs_rate_%s.csv" % m), index=False)
    pd.DataFrame(within).to_csv(out / "q3_within_category.csv", index=False)
    pd.DataFrame(collapsed).to_csv(out / "q3_collapsed_vs_5class.csv", index=False)

    # ---- Q6 ---------------------------------------------------------------
    mc = summary[summary["task"] != "binary"].copy()
    mc["weighted_minus_macro"] = mc["weighted_f1"] - mc["macro_f1"]
    mc[["task", "label", "accuracy", "macro_f1", "weighted_f1", "weighted_minus_macro"]] \
        .to_csv(out / "q6_macro_vs_weighted.csv", index=False)
    counts = pd.read_csv(config.RESULTS_DIR / ("step45_%s_class_counts.csv" % a.tag),
                         index_col=0)
    rare = counts.sort_values("train").head(8).index
    rows = []
    for m in MODELS:
        pc = pd.read_csv(config.RESULTS_DIR / ("final_%s" % a.tag) /
                         ("attack_type__%s__per_class.csv" % m), index_col=0)
        for c in rare:
            rows.append({"class": c, "model": T.LABELS[m], "f1": pc.loc[c, "f1"],
                         "support_test": int(pc.loc[c, "support"]),
                         "train_rows": int(counts.loc[c, "train"])})
    pd.DataFrame(rows).pivot_table(index=["class", "train_rows", "support_test"],
                                   columns="model", values="f1") \
        .sort_index(level="train_rows").to_csv(out / "q6_rare_class_f1.csv")

    # ---- Q7 ---------------------------------------------------------------
    s = summary[~summary["label"].str.contains("reference")].copy()
    s["score"] = np.where(s["task"] == "binary", s["f1"], s["macro_f1"])
    s["pareto"] = False
    for task, g in s.groupby("task"):
        for i, r in g.iterrows():
            dominated = ((g["score"] >= r["score"]) &
                         (g["predict_ms_per_sample"] <= r["predict_ms_per_sample"]) &
                         ((g["score"] > r["score"]) |
                          (g["predict_ms_per_sample"] < r["predict_ms_per_sample"]))).any()
            s.loc[i, "pareto"] = not dominated
    s[["task", "label", "score", "predict_ms_per_sample", "fit_s", "pareto"]] \
        .sort_values(["task", "score"], ascending=[True, False]) \
        .to_csv(out / "q7_tradeoff.csv", index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
