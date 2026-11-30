"""Step 7 - baseline models: 6 models x 3 tasks on the pilot sample.

Trains on the sampled training rows, selects/reports on the **validation**
rows. The test partition is not touched here (assignment section 5).

Writes
  results/step7_<tag>_baseline.csv      one row per task-model pair
  results/step7_<tag>_baseline.json     same, plus parameters
  logs/step7_<tag>.log
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import config
import dataio
import evaluation as EV
import labels as L
import models as M

TASK_CLASSES = {
    "binary": ["benign", "attack"],
    "category": L.STEP_ORDER,
    "attack_type": sorted(L.ATTACK_STEPS),
}


def load_pilot(tag: str, log=print):
    """Feature matrices and the three target vectors for train / val / test."""
    train_pq = config.INTERIM_DIR / "train_f64.parquet"
    test_pq = config.INTERIM_DIR / "test_f64.parquet"
    feats = dataio.feature_columns(train_pq)
    classes = sorted(L.ATTACK_STEPS)
    code_of = {c: i for i, c in enumerate(classes)}
    step_code = {s: i for i, s in enumerate(L.STEP_ORDER)}

    out = {}
    t0 = time.perf_counter()
    for part, pq_path in (("train", train_pq), ("val", train_pq), ("test", test_pq)):
        idx = dataio.load_split("%s_%s" % (tag, part))
        df = dataio.read_rows(pq_path, idx, columns=feats + ["attack_name"])
        names = L.normalize_series(df.pop("attack_name"))
        y_name = names.map(code_of).to_numpy(dtype=np.int16)
        out[part] = {
            "X": df.to_numpy(dtype=np.float64),
            "y": {
                "attack_type": y_name,
                "category": names.map(L.ATTACK_STEPS).map(step_code).to_numpy(np.int8),
                "binary": np.fromiter((L.attack_flag_of(n) for n in names),
                                      dtype=np.int8, count=len(names)),
            },
            "n": len(df),
        }
    log("loaded %s rows in %.1fs (train %s / val %s / test %s)" % (
        format(sum(o["n"] for o in out.values()), ","), time.perf_counter() - t0,
        format(out["train"]["n"], ","), format(out["val"]["n"], ","),
        format(out["test"]["n"], ",")))
    out["features"] = feats
    return out


def run_one(spec: M.ModelSpec, task: str, data: dict, eval_part: str = "val",
            log=print) -> EV.RunResult:
    classes = TASK_CLASSES[task]
    X_tr, y_tr = data["train"]["X"], data["train"]["y"][task]
    X_ev, y_ev = data[eval_part]["X"], data[eval_part]["y"][task]

    notes = spec.notes
    if spec.train_subsample is not None and spec.train_subsample < len(y_tr):
        sub = M.stratified_subsample(y_tr, spec.train_subsample, config.RANDOM_STATE)
        X_tr, y_tr = X_tr[sub], y_tr[sub]
        notes = (notes + "; " if notes else "") + "train subsample %s rows" % format(
            len(sub), ",")

    pipe = spec.builder()
    pipe, y_pred, fit_s, pred_s = EV.fit_predict(pipe, X_tr, y_tr, X_ev)

    if task == "binary":
        scores = EV.decision_scores(pipe, X_ev) if spec.has_scores else None
        met = EV.binary_metrics(y_ev, y_pred, scores, pos_label=1)
    else:
        met = EV.multiclass_metrics(y_ev, y_pred, labels=list(range(len(classes))))

    res = EV.RunResult(
        task=task, model=spec.label, config="baseline",
        n_train=len(y_tr), n_eval=len(y_ev),
        fit_seconds=fit_s, predict_seconds=pred_s, metrics=met,
        params={k: str(v) for k, v in pipe[-1].get_params().items()},
        notes=notes,
    )
    key = "f1" if task == "binary" else "macro_f1"
    log("  %-22s %-12s fit %8.2fs  predict %7.2fs  %s %.4f  acc %.4f"
        % (spec.label, task, fit_s, pred_s, key, met[key], met["accuracy"]))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--eval-part", default="val", choices=["val", "test"])
    ap.add_argument("--models", default="", help="comma-separated model keys")
    ap.add_argument("--tasks", default="binary,category,attack_type")
    ap.add_argument("--rbf-subsample", type=int, default=M.SVM_RBF_SUBSAMPLE)
    a = ap.parse_args()

    log_fh = open(config.LOGS_DIR / ("step7_%s.log" % a.tag), "w", encoding="utf-8")

    def log(msg) -> None:
        print(msg, flush=True)
        log_fh.write(str(msg) + "\n")
        log_fh.flush()

    config.set_global_seed()
    data = load_pilot(a.tag, log=log)
    tasks = a.tasks.split(",")
    want = set(a.models.split(",")) if a.models else None

    rows, blobs = [], []
    for task in tasks:
        n_classes = len(TASK_CLASSES[task])
        log("task %s (%d classes)" % (task, n_classes))
        for spec in M.model_lineup(n_classes, rbf_subsample=a.rbf_subsample):
            if want and spec.key not in want:
                continue
            try:
                res = run_one(spec, task, data, eval_part=a.eval_part, log=log)
            except Exception as exc:  # keep the sweep alive, record the failure
                log("  %-22s %-12s FAILED: %s" % (spec.label, task, exc))
                rows.append({"task": task, "model": spec.label, "config": "baseline",
                             "error": str(exc)[:300]})
                continue
            r = res.row()
            r["model_key"] = spec.key
            rows.append(r)
            blobs.append({**r, "params": res.params})

    df = pd.DataFrame(rows)
    out_csv = config.RESULTS_DIR / ("step7_%s_baseline.csv" % a.tag)
    df.to_csv(out_csv, index=False)
    (config.RESULTS_DIR / ("step7_%s_baseline.json" % a.tag)).write_text(
        json.dumps(blobs, indent=2), encoding="utf-8")

    log("\n%s" % df.to_string())
    log("\nwrote %s" % out_csv)
    log_fh.close()


if __name__ == "__main__":
    main()
