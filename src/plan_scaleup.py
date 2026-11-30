"""Step 4 / 11 - scale-up proposal from measured cost exponents.

Cost model (per task, per model), all anchored on measured pilot timings:

    r          = n_train(N) / n_train(pilot)
    fit(N)     = fit_pilot * r ** p_fit
    predict(N) = predict_pilot * (n_eval(N) / n_eval(pilot)) * r ** p_predict

``p_fit`` / ``p_predict`` are the exponents of ``t = a * n^p`` fitted on the
34-class task at several training sizes (Step 8 probe and the SVM diagnosis).
Prediction is linear in the number of evaluated rows and, for KNN and kernel
SVM, grows with the training size as well.

Total time for one candidate size N =
    sum over 3 tasks and 6 models of
        grid_size * (fit + predict on validation)      (tuning)
      + fit + predict on test                          (final evaluation)

The RBF SVC keeps its stratified training cap (default 20,000 rows) at every
N, so its fit cost is constant and its prediction grows only with the number
of evaluated rows. XGBoost's measured fit exponent is replaced by 1.0 (upper
bound), because its pilot-range fits are dominated by GPU start-up time. The grid sizes
are the planned Step 8 search spaces (see GRID below); they are an assumption
of this estimate and are written to the output next to the numbers.

Writes results/step4_scaleup_plan.csv
"""
from __future__ import annotations

import config  # noqa: F401

import argparse

import numpy as np
import pandas as pd

import jobs

PILOT = {"train": 119_000, "val": 21_000, "test": 60_000}
SHARE = {k: v / sum(PILOT.values()) for k, v in PILOT.items()}

# planned Step 8 search spaces (number of configurations per task)
GRID = {
    "knn": 16,         # k in {3,5,7,11} x metric {euclidean, manhattan} x weights {uniform, distance}
    "dt": 30,          # max_depth 5 values x min_samples_leaf 3 x criterion 2
    "svm_rbf": 16,     # C 4 x gamma 4, on the capped subsample
    "svm_linear": 5,   # C in {0.01, 0.1, 1, 10, 100}
    "rf": 12,          # n_estimators 2 x max_depth 3 x max_features 2
    "xgb": 12,         # n_estimators 2 x max_depth 3 x learning_rate 2
}
TASKS = ("binary", "category", "attack_type")


def power_law(sizes, times) -> float:
    sizes, times = np.asarray(sizes, float), np.asarray(times, float)
    ok = times > 0
    return float(np.polyfit(np.log(sizes[ok]), np.log(times[ok]), 1)[0])


def anchors(tag: str, lin_variant: str, rbf_variant: str, lin_scaler: str,
            knn_scaler: str, rbf_scaler: str) -> pd.DataFrame:
    """Pilot fit/predict seconds per (task, model) + exponents."""
    rows = []
    # trees: Step 7 baseline timings and Step 8 probe exponents
    base = pd.read_csv(config.RESULTS_DIR / ("step7_%s_baseline.csv" % tag))
    expo = pd.read_csv(config.RESULTS_DIR / "step8_scaling_exponents.csv")
    ex = {(r.model_key, r.quantity): r.exponent for r in expo.itertuples()}
    for r in base.itertuples():
        if r.model_key in ("dt", "rf", "xgb"):
            p_fit = ex[(r.model_key, "fit_s")]
            if r.model_key == "xgb":
                # 15K-119K fits are dominated by fixed GPU start-up cost (p ~ 0.05),
                # which says nothing about larger n; assume linear as an upper bound
                p_fit = max(p_fit, 1.0)
            rows.append({"task": r.task, "model_key": r.model_key, "fit_s": r.fit_s,
                         "predict_s": r.predict_s, "n_train": r.n_train,
                         "p_fit": p_fit,
                         "p_predict": max(ex[(r.model_key, "predict_s")], 0.0),
                         "source": "step7 baseline + step8 probe"})

    # KNN / SVM: scaler comparison timings with the chosen scaler
    sc = pd.DataFrame(jobs.ResultStore("scaler_compare").all())
    sc = sc[sc["status"] == "ok"]
    diag = pd.DataFrame(jobs.ResultStore("svm_diag").all())
    diag = diag[diag["status"] == "ok"]

    def diag_expo(variant):
        g = diag[diag["variant"] == variant].sort_values("n_train")
        return (power_law(g["n_train"], g["fit_s"]),
                max(power_law(g["n_train"], g["predict_s"]), 0.0))

    p_lin = diag_expo(lin_variant)
    p_rbf = diag_expo(rbf_variant)
    plan = {"knn": (knn_scaler, (ex[("knn", "fit_s")], ex[("knn", "predict_s")]),
                    "scaler comparison + step8 probe"),
            "svm_linear": (lin_scaler, p_lin, "scaler comparison + svm diagnosis %s"
                           % lin_variant),
            # training rows stay capped, so neither fit nor the per-row predict
            # cost (number of support vectors) grows with N
            "svm_rbf": (rbf_scaler, (0.0, 0.0),
                        "scaler comparison + svm diagnosis %s (fit capped)" % rbf_variant)}
    for key, (scaler, (pf, pp), src) in plan.items():
        g = sc[(sc["model_key"] == key) & (sc["scaling"] == scaler)]
        for r in g.itertuples():
            rows.append({"task": r.task, "model_key": key, "fit_s": r.fit_s,
                         "predict_s": r.predict_s, "n_train": r.n_train,
                         "p_fit": pf, "p_predict": pp, "source": src})
    return pd.DataFrame(rows)


def estimate(anc: pd.DataFrame, total: int) -> dict:
    n_tr, n_val, n_te = (int(total * SHARE[k]) for k in ("train", "val", "test"))
    r = n_tr / PILOT["train"]
    per_model, tune_s, final_s = {}, 0.0, 0.0
    for a in anc.itertuples():
        fit = a.fit_s * r ** a.p_fit
        pred_val = a.predict_s * (n_val / PILOT["val"]) * r ** a.p_predict
        pred_te = a.predict_s * (n_te / PILOT["val"]) * r ** a.p_predict
        t_tune = GRID[a.model_key] * (fit + pred_val)
        t_final = fit + pred_te
        tune_s += t_tune
        final_s += t_final
        per_model[a.model_key] = per_model.get(a.model_key, 0.0) + t_tune + t_final
    out = {"total_records": total, "n_train": n_tr, "n_val": n_val, "n_test": n_te,
           "tuning_h": tune_s / 3600, "final_eval_h": final_s / 3600,
           "total_h": (tune_s + final_s) / 3600}
    out.update({"%s_h" % k: v / 3600 for k, v in per_model.items()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--sizes", default="200000,500000,1000000,2000000,5000000")
    ap.add_argument("--lin-variant", default="lsvc_quantile_primal_ovr8")
    ap.add_argument("--rbf-variant", default="svc_rbf_quantile")
    ap.add_argument("--lin-scaler", default="quantile")
    ap.add_argument("--knn-scaler", default="quantile")
    ap.add_argument("--rbf-scaler", default="quantile")
    a = ap.parse_args()

    anc = anchors(a.tag, a.lin_variant, a.rbf_variant, a.lin_scaler, a.knn_scaler,
                  a.rbf_scaler)
    missing = {(t, m) for t in TASKS for m in GRID} - set(zip(anc["task"], anc["model_key"]))
    if missing:
        raise SystemExit("missing pilot anchors: %s" % sorted(missing))
    anc.to_csv(config.RESULTS_DIR / "step4_scaleup_anchors.csv", index=False)

    plan = pd.DataFrame([estimate(anc, int(s)) for s in a.sizes.split(",")])
    plan["grid_sizes"] = str(GRID)
    plan.to_csv(config.RESULTS_DIR / "step4_scaleup_plan.csv", index=False)
    pd.set_option("display.width", 220)
    print(anc.drop(columns="source").round(3).to_string(index=False))
    print()
    print(plan.drop(columns="grid_sizes").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
