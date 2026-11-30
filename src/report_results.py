"""Steps 9-12 - result tables and learning curve across sample sizes.

Reads the final (test) and tuning (validation) JSONs of every tuning run and writes

  results/final_<tag>_summary.csv          one row per task x model, test metrics + times
  results/step8_<tag>_baseline_vs_tuned.csv validation score, baseline vs tuned
  results/final_<tag>_hyperparameters.json selected configuration per task x model
  results/learning_curve.csv               200K / 1M / 2M, score + times per task x model
  figures/learning_curve_score.png         test score vs sample size, one panel per task
  figures/learning_curve_time.png          fit and predict time vs sample size
  results/table1_binary.csv ... table4_timing.csv
                                           Tables 1-4, from the largest sample whose
                                           18 final evaluations are all complete

All metric values are proportions in [0, 1].
"""
from __future__ import annotations

import config  # noqa: F401

import json

import numpy as np
import pandas as pd

import jobs
import run_tuning as T

TAGS = [("pilot", 200_000), ("n1m", 1_000_000), ("n2m", 2_000_000)]
MODELS = ["knn", "dt", "svm_rbf", "svm_linear", "rf", "xgb"]
# fixed categorical order (reference palette, light mode) - colour follows the model
COLORS = {"knn": "#2a78d6", "dt": "#eb6834", "svm_rbf": "#1baf7a", "svm_linear": "#eda100",
          "rf": "#e87ba4", "xgb": "#008300"}
TASK_TITLE = {"binary": "Binary (F1, Attack positive)", "category": "5 categories (macro F1)",
              "attack_type": "34 attack types (macro F1)"}


def finals(tag: str) -> pd.DataFrame:
    recs = [r for r in jobs.ResultStore(T.experiment(tag)).all()
            if r.get("stage") == "final" and r.get("status") == "ok"]
    df = pd.DataFrame(recs)
    if not df.empty:
        df["score"] = np.where(df["task"] == "binary", df["f1"], df["macro_f1"])
    return df


def complete(df: pd.DataFrame) -> bool:
    if df.empty:
        return False
    have = set(zip(df["task"], df["model"]))
    return all((t, m) in have for t in T.TASKS for m in MODELS)


def per_tag(tag: str, df: pd.DataFrame) -> None:
    cols = ["task", "label", "scaling", "n_train_final", "n_test", "fit_s", "predict_s",
            "predict_ms_per_sample", "accuracy", "precision", "recall", "f1", "roc_auc",
            "pr_auc", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
            "val_score_baseline", "val_score_tuned", "tuning_rows", "refit_on_full_train"]
    df[[c for c in cols if c in df.columns]].to_csv(
        config.RESULTS_DIR / ("final_%s_summary.csv" % tag), index=False)

    bt = df[df["model"] != "knn_unscaled"][["task", "label", "val_score_baseline",
                                            "val_score_tuned", "tuning_rows", "n_configs"]]
    bt = bt.assign(gain=bt["val_score_tuned"] - bt["val_score_baseline"])
    bt.to_csv(config.RESULTS_DIR / ("step8_%s_baseline_vs_tuned.csv" % tag), index=False)

    hp = {"%s/%s" % (r.task, r.model): {"params": r.params, "scaling": r.scaling,
                                        "baseline_params": r.baseline_params,
                                        "random_state": config.RANDOM_STATE}
          for r in df.itertuples()}
    (config.RESULTS_DIR / ("final_%s_hyperparameters.json" % tag)).write_text(
        json.dumps(hp, indent=2, default=str), encoding="utf-8")


def main_tables(tag: str, df: pd.DataFrame) -> None:
    order = {m: i for i, m in enumerate(MODELS + ["knn_unscaled"])}
    df = df.assign(_o=df["model"].map(order)).sort_values(["task", "_o"])
    r4 = lambda x: x.round(4)  # noqa: E731
    t1 = df[df["task"] == "binary"][["label", "accuracy", "precision", "recall", "f1"]]
    t2 = df[df["task"] == "category"][["label", "accuracy", "macro_precision",
                                       "macro_recall", "macro_f1", "weighted_f1"]]
    t3 = df[df["task"] == "attack_type"][["label", "accuracy", "macro_precision",
                                          "macro_recall", "macro_f1", "weighted_f1"]]
    t4 = df[df["model"] != "knn_unscaled"][["task", "label", "fit_s", "predict_s",
                                            "predict_ms_per_sample"]]
    for name, t in (("table1_binary", t1), ("table2_category", t2),
                    ("table3_attack_type", t3), ("table4_timing", t4)):
        r4(t.set_index(t.columns[0])).to_csv(config.RESULTS_DIR / ("%s.csv" % name))
    (config.RESULTS_DIR / "tables_source.json").write_text(
        json.dumps({"tag": tag, "note": "Tables 1-4 come from the largest sample with all "
                    "18 final evaluations complete"}, indent=2), encoding="utf-8")


def learning_curve(frames: dict) -> pd.DataFrame:
    rows = []
    for tag, total in TAGS:
        df = frames.get(tag)
        if df is None or df.empty:
            continue
        for r in df[df["model"].isin(MODELS)].itertuples():
            rows.append({"tag": tag, "total_records": total, "task": r.task, "model": r.model,
                         "label": r.label, "n_train_final": r.n_train_final, "n_test": r.n_test,
                         "test_score": r.score, "accuracy": r.accuracy, "fit_s": r.fit_s,
                         "predict_s": r.predict_s,
                         "predict_ms_per_sample": r.predict_ms_per_sample})
    lc = pd.DataFrame(rows)
    lc.to_csv(config.RESULTS_DIR / "learning_curve.csv", index=False)
    return lc


def _axes_style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#b5b4ae")
    ax.spines["bottom"].set_color("#b5b4ae")
    ax.tick_params(colors="#52514e", labelsize=8)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_learning_curve(lc: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if lc.empty:
        return
    sizes = sorted(lc["total_records"].unique())
    ticks = {200_000: "200K", 1_000_000: "1M", 2_000_000: "2M"}

    def panel_set(fname, panels, ylabel, logy, title):
        # own y-range per panel: binary scores sit in 0.99-1.00 and would be
        # flattened by the multiclass range
        fig, axes = plt.subplots(1, len(panels), figsize=(3.05 * len(panels), 3.1))
        axes = np.atleast_1d(axes)
        for ax, (task, col, sub) in zip(axes, panels):
            g = lc[lc["task"] == task]
            for m in MODELS:
                s = g[g["model"] == m].sort_values("total_records")
                if s.empty:
                    continue
                ax.plot(s["total_records"], s[col], color=COLORS[m], linewidth=2,
                        marker="o", markersize=6, markeredgecolor="white",
                        markeredgewidth=1.2, label=s["label"].iloc[0])
            ax.set_xscale("log")
            ax.set_xticks(sizes)
            ax.set_xticklabels([ticks.get(s, str(s)) for s in sizes])
            ax.minorticks_off()
            if logy:
                ax.set_yscale("log")
            ax.set_title(sub, fontsize=9.5, color="#0b0b0b", loc="left")
            ax.set_xlabel("total sample size", fontsize=8.5, color="#52514e")
            _axes_style(ax)
        axes[0].set_ylabel(ylabel, fontsize=8.5, color="#52514e")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.5)
        fig.suptitle(title, fontsize=11, color="#0b0b0b", x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.13, 1, 0.94))
        fig.savefig(config.FIGURES_DIR / fname, dpi=220)
        plt.close(fig)

    panel_set("learning_curve_score.png",
              [(t, "test_score", TASK_TITLE[t]) for t in T.TASKS],
              "test score (proportion)", False,
              "Test performance of the tuned models vs. sample size")
    panel_set("learning_curve_fit_time.png",
              [(t, "fit_s", TASK_TITLE[t].split(" (")[0]) for t in T.TASKS],
              "fit time, s (log scale)", True,
              "Training time of the final model vs. sample size (pipeline included)")
    panel_set("learning_curve_predict_time.png",
              [(t, "predict_s", TASK_TITLE[t].split(" (")[0]) for t in T.TASKS],
              "predict time (test), s, log scale", True,
              "Prediction time vs. sample size (test set grows with the sample)")


def main() -> None:
    frames = {}
    for tag, _ in TAGS:
        df = finals(tag)
        frames[tag] = df
        if not df.empty:
            per_tag(tag, df)
            print("%-6s %2d final results%s" % (tag, len(df), "  (complete)"
                                                if complete(df) else ""))
    done = [t for t, _ in TAGS if complete(frames[t])]
    if done:
        main_tables(done[-1], frames[done[-1]])
        print("Tables 1-4 from: %s" % done[-1])
    lc = learning_curve(frames)
    plot_learning_curve(lc)
    if not lc.empty:
        pd.set_option("display.width", 220)
        print(lc.pivot_table(index=["task", "label"], columns="tag",
                             values="test_score").round(4).to_string())


if __name__ == "__main__":
    main()
