"""Step 6 - feature scaling ablation for KNN and SVM (discussion question 4).

Same rows, same models, only the StandardScaler step toggled. Tree-based
models are excluded because they are scale-invariant by construction.

Writes results/step6_<tag>_scaling_ablation.csv
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

import config
import evaluation as EV
import models as M
import run_step7 as R7


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--tasks", default="binary,category,attack_type")
    ap.add_argument("--rbf-subsample", type=int, default=M.SVM_RBF_SUBSAMPLE)
    a = ap.parse_args()

    log_fh = open(config.LOGS_DIR / ("step6_scaling_%s.log" % a.tag), "w",
                  encoding="utf-8")

    def log(msg) -> None:
        print(msg, flush=True)
        log_fh.write(str(msg) + "\n")
        log_fh.flush()

    config.set_global_seed()
    data = R7.load_pilot(a.tag, log=log)

    rows = []
    for task in a.tasks.split(","):
        log("task %s" % task)
        for spec in M.scaling_ablation(rbf_subsample=a.rbf_subsample):
            try:
                res = R7.run_one(spec, task, data, eval_part="val", log=log)
            except Exception as exc:
                log("  %s %s FAILED: %s" % (spec.label, task, exc))
                rows.append({"task": task, "model": spec.label, "error": str(exc)[:300]})
                continue
            r = res.row()
            r["model_key"] = spec.key
            r["scaled"] = spec.needs_scaling
            r["family"] = "KNN" if "knn" in spec.key else "SVM RBF"
            rows.append(r)

    df = pd.DataFrame(rows)
    out = config.RESULTS_DIR / ("step6_%s_scaling_ablation.csv" % a.tag)
    df.to_csv(out, index=False)
    log("\n%s" % df.to_string())
    log("\nwrote %s" % out)
    log_fh.close()


if __name__ == "__main__":
    main()
