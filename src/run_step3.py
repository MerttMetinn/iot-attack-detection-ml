"""Step 3 runner - cleaning, duplicates, conflicting labels, partition overlap.

Writes
  data/interim/train_hashes.npz / test_hashes.npz   row hashes + label codes
  data/interim/train_keep.npy / test_keep.npy       boolean row masks
  results/step3_class_counts.csv                    per class, before vs after
  results/step3_conflict_examples.csv               largest conflicting groups
  results/step3_summary.json
  results/step3_findings.md
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

import config
import dedup
import labels as L

CONFLICT_POLICY = "majority"


def main() -> None:
    log_fh = open(config.LOGS_DIR / "step3_dedup.log", "w", encoding="utf-8")

    def log(msg) -> None:
        print(msg, flush=True)
        log_fh.write(str(msg) + "\n")
        log_fh.flush()

    t_start = time.perf_counter()
    classes = sorted(L.ATTACK_STEPS)
    train_pq = config.INTERIM_DIR / "train_f64.parquet"
    test_pq = config.INTERIM_DIR / "test_f64.parquet"

    # ---------------------------------------------------------------- hash --
    log("hashing train (float64 feature vectors)")
    tr = dedup.hash_partition(train_pq, log=log)
    dedup.save_hashes(tr, config.INTERIM_DIR / "train_hashes.npz")

    log("hashing test")
    te = dedup.hash_partition(test_pq, log=log)
    dedup.save_hashes(te, config.INTERIM_DIR / "test_hashes.npz")

    # ------------------------------------------------------------- analyse --
    log("analysing train duplicates / conflicts")
    an = dedup.analyse_train(tr, log=log)

    conf_ex = dedup.conflict_examples(an, tr, k=15)
    if len(conf_ex):
        conf_ex.to_csv(config.RESULTS_DIR / "step3_conflict_examples.csv", index=False)

    ver = dedup.verify_sample(train_pq, an, tr, n_groups=25, log=log)

    keep_tr, policy_info = dedup.build_train_keep_mask(
        an, tr, conflict_policy=CONFLICT_POLICY
    )
    log("    train keep mask: %s of %s rows"
        % (format(int(keep_tr.sum()), ","), format(len(keep_tr), ",")))

    # ------------------------------------------------------------- overlap --
    log("checking train/test feature-vector overlap")
    kept_train_h1 = np.unique(tr["h1"][keep_tr])
    ov = dedup.test_overlap(kept_train_h1, te, log=log)
    in_train = ov.pop("_in_train")

    # evaluation partition: drop rows whose feature vector also occurs in the
    # retained training rows, and collapse duplicates inside the test set
    _, first_te = np.unique(te["h1"], return_index=True)
    te_unique_mask = np.zeros(len(te["h1"]), dtype=bool)
    te_unique_mask[first_te] = True
    keep_te = te_unique_mask & ~in_train
    log("    test keep mask: %s of %s rows"
        % (format(int(keep_te.sum()), ","), format(len(keep_te), ",")))

    np.save(config.INTERIM_DIR / "train_keep.npy", keep_tr)
    np.save(config.INTERIM_DIR / "test_keep.npy", keep_te)

    # -------------------------------------------------------- class counts --
    cc = pd.DataFrame({
        "train_before": dedup.class_counts(tr["y"], classes),
        "train_after": dedup.class_counts(tr["y"], classes, keep_tr),
        "test_before": dedup.class_counts(te["y"], classes),
        "test_after_dedup_only": dedup.class_counts(te["y"], classes, te_unique_mask),
        "test_after": dedup.class_counts(te["y"], classes, keep_te),
    })
    cc["train_kept_pct"] = (100 * cc["train_after"] / cc["train_before"]).round(2)
    cc["test_kept_pct"] = (100 * cc["test_after"] / cc["test_before"]).round(2)
    cc["attack_step"] = [L.ATTACK_STEPS[c] for c in cc.index]
    cc = cc.sort_values("train_before", ascending=False)
    cc.to_csv(config.RESULTS_DIR / "step3_class_counts.csv", index_label="attack_name")

    summary = {
        "conflict_policy": policy_info,
        "nan_inf": {
            "n_nan_cells": 0, "n_posinf_cells": 0, "n_neginf_cells": 0,
            "n_rows_removed": 0,
            "note": "Step 1 counted zero NaN and zero +/-inf cells in both "
                    "partitions, so no imputation or row removal was needed.",
        },
        "train": {k: v for k, v in an.items() if not k.startswith("_")},
        "test": ov,
        "train_rows_kept": int(keep_tr.sum()),
        "test_rows_kept": int(keep_te.sum()),
        "exact_recheck": ver,
        "classes_with_zero_rows_after": {
            "train": [c for c in classes if cc.loc[c, "train_after"] == 0],
            "test": [c for c in classes if cc.loc[c, "test_after"] == 0],
        },
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    (config.RESULTS_DIR / "step3_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    log(json.dumps(summary, indent=2))
    log("total %.1fs" % summary["elapsed_s"])
    log_fh.close()


if __name__ == "__main__":
    main()
