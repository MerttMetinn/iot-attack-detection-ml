"""Report-quality confusion matrices from the saved confusion CSVs (no re-fitting).

Classes are grouped by category (benign, reconnaissance, infection, persistence,
action) with separator lines, a single-hue sequential scale (row-normalised share),
empty cells left white, the diagonal value printed for every class and off-diagonal
shares >= 5% printed so the main confusions can be read off directly.

Writes figures/<tag>/report_cm_<task>__<model>.png
"""
from __future__ import annotations

import config  # noqa: F401

import argparse

import numpy as np
import pandas as pd

import labels as L
import run_tuning as T


def ordered(classes):
    return sorted(classes, key=lambda c: (L.STEP_ORDER.index(L.ATTACK_STEPS[c]), c))


def plot(cm: pd.DataFrame, title: str, path, task: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    if task == "attack_type":
        order = ordered(cm.index)
        cm = cm.loc[order, order]
    share = cm.div(cm.sum(axis=1), axis=0).to_numpy(dtype=float)
    n = len(cm)
    cmap = LinearSegmentedColormap.from_list("blue", ["#eef4fc", "#2a78d6", "#0b2f5e"])
    shown = np.ma.masked_where(share == 0, share)

    # sized for print: the PDF shows the 34-class matrix ~18 cm wide, the others half that
    big = n > 5
    figsize = (7.6, 7.6) if big else ((3.7, 3.2) if n == 5 else (3.2, 2.7))
    fs_tick, fs_ann = (5.6, 4.3) if big else (7, 8)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(shown, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax.set_facecolor("white")
    for i in range(n):
        for j in range(n):
            v = share[i, j]
            if (i == j and v > 0) or v >= 0.05:
                ax.text(j, i, "1.00" if v >= 0.995 else ("%.2f" % v).lstrip("0"),
                        ha="center", va="center", fontsize=fs_ann,
                        color="white" if v > 0.55 else "#0b0b0b")
    if task == "attack_type":
        steps = [L.ATTACK_STEPS[c] for c in cm.index]
        for k in range(1, n):
            if steps[k] != steps[k - 1]:
                ax.axhline(k - 0.5, color="#52514e", linewidth=0.9)
                ax.axvline(k - 0.5, color="#52514e", linewidth=0.9)
        short = {"benign": "benign", "reconnaissance": "recon", "infection": "infect",
                 "persistence": "persist", "action": "action"}
        labels = ["%s  [%s]" % (c, short[L.ATTACK_STEPS[c]]) for c in cm.index]
    else:
        labels = list(cm.index)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(cm.columns, rotation=90, fontsize=fs_tick)
    ax.set_yticklabels(labels, fontsize=fs_tick)
    ax.set_xlabel("predicted class", fontsize=fs_tick + 1, color="#52514e")
    ax.set_ylabel("true class", fontsize=fs_tick + 1, color="#52514e")
    ax.set_title(title, fontsize=fs_tick + 2.5, loc="left", color="#0b0b0b")
    for s in ax.spines.values():
        s.set_color("#b5b4ae")
    cb = fig.colorbar(im, ax=ax, fraction=0.035 if big else 0.046, pad=0.02)
    cb.set_label("share of true class", fontsize=fs_tick, color="#52514e")
    cb.ax.tick_params(labelsize=fs_tick - 0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")  # vector copy for the PDF
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="n2m")
    a = ap.parse_args()
    src = config.RESULTS_DIR / ("final_%s" % a.tag)
    out = config.FIGURES_DIR / a.tag
    for task in ("binary", "category", "attack_type"):
        for m in ["knn", "dt", "svm_rbf", "svm_linear", "rf", "xgb"]:
            cm = pd.read_csv(src / ("%s__%s__confusion.csv" % (task, m)), index_col=0)
            plot(cm, "%s - %s task (%s sample, test set)" % (
                T.LABELS[m], {"binary": "binary", "category": "five-class",
                              "attack_type": "34-class"}[task], a.tag),
                 out / ("report_cm_%s__%s.png" % (task, m)), task)
    print("wrote", out)


if __name__ == "__main__":
    main()
