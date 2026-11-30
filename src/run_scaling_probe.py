"""Empirical cost-scaling probe, used to plan the scale-up (Step 4 / Step 11).

For every model the 34-class task (the most expensive of the three) is trained
at several training-set sizes with the evaluation set held fixed. Fitting a
power law ``t = a * n^p`` to the measurements gives each model's real exponent
on this hardware, which is what the scale-up proposal is based on - rather than
textbook complexity.

Writes results/step8_scaling_probe.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import config
import evaluation as EV
import models as M
import run_step7 as R7

SIZES = (15_000, 30_000, 60_000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--task", default="attack_type")
    ap.add_argument("--sizes", default=",".join(str(s) for s in SIZES))
    ap.add_argument("--models", default="knn,dt,svm_rbf,svm_linear,rf,xgb")
    a = ap.parse_args()

    log_fh = open(config.LOGS_DIR / "step8_scaling_probe.log", "w", encoding="utf-8")

    def log(msg) -> None:
        print(msg, flush=True)
        log_fh.write(str(msg) + "\n")
        log_fh.flush()

    config.set_global_seed()
    data = R7.load_pilot(a.tag, log=log)
    want = set(a.models.split(","))
    sizes = [int(s) for s in a.sizes.split(",")]
    n_classes = len(R7.TASK_CLASSES[a.task])

    X_tr_full, y_tr_full = data["train"]["X"], data["train"]["y"][a.task]
    X_ev, y_ev = data["val"]["X"], data["val"]["y"][a.task]

    rows = []
    for n in sizes:
        sub = M.stratified_subsample(y_tr_full, n, config.RANDOM_STATE)
        Xs, ys = X_tr_full[sub], y_tr_full[sub]
        log("train size %s (actual %s)" % (format(n, ","), format(len(sub), ",")))
        for spec in M.model_lineup(n_classes):
            if spec.key not in want:
                continue
            # the probe sets the size itself; ignore the spec's own subsample cap
            pipe = spec.builder()
            try:
                pipe, y_pred, fit_s, pred_s = EV.fit_predict(pipe, Xs, ys, X_ev)
            except Exception as exc:
                log("  %-22s FAILED: %s" % (spec.label, exc))
                continue
            met = EV.multiclass_metrics(y_ev, y_pred, labels=list(range(n_classes)))
            rows.append({
                "task": a.task, "model": spec.label, "model_key": spec.key,
                "n_train": len(sub), "n_eval": len(y_ev),
                "fit_s": fit_s, "predict_s": pred_s,
                "predict_ms_per_sample": 1000 * pred_s / len(y_ev),
                "macro_f1": met["macro_f1"], "accuracy": met["accuracy"],
            })
            log("  %-22s fit %8.2fs  predict %7.2fs  macro_f1 %.4f"
                % (spec.label, fit_s, pred_s, met["macro_f1"]))

    df = pd.DataFrame(rows)

    # add the already measured full-pilot point from Step 7
    base_path = config.RESULTS_DIR / ("step7_%s_baseline.csv" % a.tag)
    if base_path.exists():
        b = pd.read_csv(base_path)
        b = b[(b["task"] == a.task) & b["model_key"].isin(want)]
        for r in b.itertuples():
            if r.model_key == "svm_rbf":
                continue  # Step 7 fitted it on a capped subsample, not comparable
            df.loc[len(df)] = {
                "task": a.task, "model": r.model, "model_key": r.model_key,
                "n_train": r.n_train, "n_eval": r.n_eval,
                "fit_s": r.fit_s, "predict_s": r.predict_s,
                "predict_ms_per_sample": r.predict_ms_per_sample,
                "macro_f1": r.macro_f1, "accuracy": r.accuracy,
            }

    df = df.sort_values(["model_key", "n_train"])
    out = config.RESULTS_DIR / "step8_scaling_probe.csv"
    df.to_csv(out, index=False)

    # ---- power-law exponents -------------------------------------------
    log("\npower-law exponents  t = a * n^p  (log-log least squares)")
    expo = []
    for key, g in df.groupby("model_key"):
        if len(g) < 2:
            continue
        ln = np.log(g["n_train"].to_numpy(dtype=float))
        for what in ("fit_s", "predict_s"):
            t = g[what].to_numpy(dtype=float)
            ok = t > 0
            if ok.sum() < 2:
                continue
            p, c = np.polyfit(ln[ok], np.log(t[ok]), 1)
            expo.append({"model_key": key, "model": g["model"].iloc[0],
                         "quantity": what, "exponent": p, "coef": float(np.exp(c)),
                         "n_points": int(ok.sum())})
            log("  %-12s %-11s p = %5.2f   a = %.3e" % (key, what, p, np.exp(c)))
    pd.DataFrame(expo).to_csv(config.RESULTS_DIR / "step8_scaling_exponents.csv",
                              index=False)
    log("\n%s" % df.to_string())
    log_fh.close()


if __name__ == "__main__":
    main()
