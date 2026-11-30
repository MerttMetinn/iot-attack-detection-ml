"""Steps 4 and 5 runner - sampling and partitioning.

Pilot design (assignment section 1: "approximately 200,000 records" in total):

    total ~= 200,000, keeping the supplied 70/30 train/test ratio
      train + validation  ~= 140,000   class-capped (rare classes taken whole)
      test                ~=  60,000   proportional to the real mix, with a floor
      validation          =  15% of the training pool, stratified on attack_name

Only row *indices* are written, into ``data/splits/``, so all three tasks and
every model are guaranteed to see identical rows.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import config
import dataio
import labels as L
import sampling
import splits as SP

TRAIN_FRACTION = 0.70
TEST_FLOOR = 50


def build(total: int, tag: str, val_fraction: float = SP.VAL_FRACTION,
          test_floor: int = TEST_FLOOR, log=print) -> dict:
    classes = sorted(L.ATTACK_STEPS)
    rs = config.RANDOM_STATE

    ytr = np.load(config.INTERIM_DIR / "train_hashes.npz")["y"]
    yte = np.load(config.INTERIM_DIR / "test_hashes.npz")["y"]
    keep_tr = np.load(config.INTERIM_DIR / "train_keep.npy")
    keep_te = np.load(config.INTERIM_DIR / "test_keep.npy")

    avail_tr = pd.Series(
        np.bincount(ytr[keep_tr], minlength=len(classes)), index=classes)
    avail_te = pd.Series(
        np.bincount(yte[keep_te], minlength=len(classes)), index=classes)

    n_train_pool = int(round(total * TRAIN_FRACTION))
    n_test = total - n_train_pool

    alloc_tr = sampling.cap_allocation(avail_tr, n_train_pool)
    alloc_te = sampling.proportional_floor_allocation(avail_te, n_test, floor=test_floor)
    log("  allocation: train pool %s (cap policy), test %s (proportional, floor %d)"
        % (format(int(alloc_tr.sum()), ","), format(int(alloc_te.sum()), ","), test_floor))

    idx_pool = sampling.draw_indices(ytr, keep_tr, classes, alloc_tr, rs)
    idx_test = sampling.draw_indices(yte, keep_te, classes, alloc_te, rs + 1)

    idx_train, idx_val, singles = SP.stratified_val_split(
        idx_pool, ytr, val_fraction=val_fraction, seed=rs)
    if singles:
        log("  classes too small to stratify, forced into train: %s"
            % [classes[c] for c in singles])

    dataio.save_split("%s_train" % tag, idx_train)
    dataio.save_split("%s_val" % tag, idx_val)
    dataio.save_split("%s_test" % tag, idx_test)
    log("  rows -> train %s | val %s | test %s | total %s" % (
        format(len(idx_train), ","), format(len(idx_val), ","),
        format(len(idx_test), ","),
        format(len(idx_train) + len(idx_val) + len(idx_test), ",")))

    # ---------------------------------------------------------- bookkeeping --
    parts = {
        "train": SP.counts_by_target(ytr, idx_train, classes),
        "val": SP.counts_by_target(ytr, idx_val, classes),
        "test": SP.counts_by_target(yte, idx_test, classes),
    }
    name_tbl = pd.DataFrame({p: parts[p]["attack_name"] for p in parts})
    name_tbl["attack_step"] = [L.ATTACK_STEPS[c] for c in name_tbl.index]
    name_tbl["attack_flag"] = [L.attack_flag_of(c) for c in name_tbl.index]
    name_tbl["train_available"] = avail_tr
    name_tbl["test_available"] = avail_te
    name_tbl["total"] = name_tbl[["train", "val", "test"]].sum(axis=1)
    name_tbl = name_tbl.sort_values("total", ascending=False)
    name_tbl.to_csv(config.RESULTS_DIR / ("step45_%s_class_counts.csv" % tag),
                    index_label="attack_name")

    step_tbl = pd.DataFrame({p: parts[p]["attack_step"] for p in parts}).reindex(L.STEP_ORDER)
    flag_tbl = pd.DataFrame({p: parts[p]["attack_flag"] for p in parts}).reindex([0, 1])
    step_tbl.to_csv(config.RESULTS_DIR / ("step45_%s_step_counts.csv" % tag),
                    index_label="attack_step")
    flag_tbl.to_csv(config.RESULTS_DIR / ("step45_%s_flag_counts.csv" % tag),
                    index_label="attack_flag")

    alloc_tbl_tr = sampling.allocation_table(avail_tr, alloc_tr)
    alloc_tbl_te = sampling.allocation_table(avail_te, alloc_te)
    alloc_tbl_tr.to_csv(config.RESULTS_DIR / ("step45_%s_alloc_train.csv" % tag),
                        index_label="attack_name")
    alloc_tbl_te.to_csv(config.RESULTS_DIR / ("step45_%s_alloc_test.csv" % tag),
                        index_label="attack_name")

    # ------------------------------------------------------------- integrity --
    assert len(np.intersect1d(idx_train, idx_val)) == 0, "train/val index overlap"
    assert (name_tbl[["train", "val", "test"]] > 0).all().all(), \
        "a class is missing from a partition"
    assert len(np.unique(idx_train)) == len(idx_train)
    assert len(np.unique(idx_test)) == len(idx_test)

    summary = {
        "tag": tag,
        "random_state": rs,
        "requested_total": total,
        "train_fraction_of_total": TRAIN_FRACTION,
        "val_fraction_of_train_pool": val_fraction,
        "test_floor_per_class": test_floor,
        "train_cap_per_class": int(alloc_tr.max()),
        "n_rows": {"train": int(len(idx_train)), "val": int(len(idx_val)),
                   "test": int(len(idx_test)),
                   "total": int(len(idx_train) + len(idx_val) + len(idx_test))},
        "n_classes_present": {p: int((parts[p]["attack_name"] > 0).sum()) for p in parts},
        "min_class_rows": {p: int(parts[p]["attack_name"].min()) for p in parts},
        "pool_available": {"train": int(avail_tr.sum()), "test": int(avail_te.sum())},
        "sampled_share_of_available_pct": {
            "train": round(100 * float(alloc_tr.sum()) / float(avail_tr.sum()), 4),
            "test": round(100 * float(alloc_te.sum()) / float(avail_te.sum()), 4),
        },
        "classes_forced_into_train": [classes[c] for c in singles],
    }
    (config.RESULTS_DIR / ("step45_%s_summary.json" % tag)).write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return {"summary": summary, "name_tbl": name_tbl,
            "step_tbl": step_tbl, "flag_tbl": flag_tbl}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=200_000)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--val-fraction", type=float, default=SP.VAL_FRACTION)
    ap.add_argument("--test-floor", type=int, default=TEST_FLOOR)
    a = ap.parse_args()

    log_fh = open(config.LOGS_DIR / ("step45_%s.log" % a.tag), "w", encoding="utf-8")

    def log(msg) -> None:
        print(msg, flush=True)
        log_fh.write(str(msg) + "\n")
        log_fh.flush()

    log("building sample '%s' with total ~%s" % (a.tag, format(a.total, ",")))
    res = build(a.total, a.tag, a.val_fraction, a.test_floor, log=log)
    log(json.dumps(res["summary"], indent=2))
    log("\nper-class counts:\n%s" % res["name_tbl"].to_string())
    log("\nattack_step:\n%s" % res["step_tbl"].to_string())
    log("\nattack_flag:\n%s" % res["flag_tbl"].to_string())
    log_fh.close()


if __name__ == "__main__":
    main()
