"""Step 3 - cleaning, duplicates, conflicting labels, train/eval overlap.

Everything is driven by two independent 64-bit row hashes of the **float64**
feature vector (``pandas.util.hash_pandas_object`` with two different hash
keys), computed in a streaming pass over the Parquet mirrors.

Why hashes: comparing 46.7M x 46 float64 rows pairwise is impossible; hashing
reduces the problem to integer grouping. One 64-bit hash already gives an
expected collision count of n^2 / 2^65 = 5.9e-5 over 46.7M rows. The second
hash is kept purely to *prove* that: every group that hash #1 declares
identical is re-checked against hash #2, and the number of disagreeing groups
is reported (expected: 0). A sample of groups is additionally verified by
re-reading the raw float64 values and comparing them exactly.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import config
import labels as L

HASH_KEY_A = "0123456789123456"   # pandas requires a 16-character key
HASH_KEY_B = "9d7bcf1a3e5f082c"
BATCH_ROWS = 2_000_000


def feature_columns(parquet_path) -> list:
    names = pq.ParquetFile(parquet_path).schema_arrow.names
    return [c for c in names if c not in L_TARGETS]


L_TARGETS = ("attack_name", "attack_flag", "attack_step")


def hash_partition(parquet_path, log=print) -> dict:
    """Stream a Parquet partition and return row hashes + label codes."""
    parquet_path = Path(parquet_path)
    feats = feature_columns(parquet_path)
    cats = sorted(L.ATTACK_STEPS)
    code_of = {c: i for i, c in enumerate(cats)}

    ha, hb, yc = [], [], []
    n = 0
    t0 = time.perf_counter()
    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=feats + ["attack_name"]):
        df = batch.to_pandas()
        names = L.normalize_series(df.pop("attack_name"))
        ha.append(pd.util.hash_pandas_object(df, index=False, hash_key=HASH_KEY_A).to_numpy())
        hb.append(pd.util.hash_pandas_object(df, index=False, hash_key=HASH_KEY_B).to_numpy())
        yc.append(names.map(code_of).to_numpy(dtype=np.int8))
        n += len(df)
        if len(ha) % 5 == 0:
            log("    hashed %s rows (%.0fs)" % (format(n, ","), time.perf_counter() - t0))
    log("    hashed %s rows total (%.1fs)" % (format(n, ","), time.perf_counter() - t0))
    return {
        "h1": np.concatenate(ha),
        "h2": np.concatenate(hb),
        "y": np.concatenate(yc),
        "classes": cats,
        "features": feats,
        "n_rows": n,
    }


def save_hashes(d: dict, path) -> None:
    np.savez(path, h1=d["h1"], h2=d["h2"], y=d["y"])


def load_hashes(path) -> dict:
    z = np.load(path)
    return {"h1": z["h1"], "h2": z["h2"], "y": z["y"],
            "classes": sorted(L.ATTACK_STEPS), "n_rows": len(z["h1"])}


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
def _nunique_per_group(g: np.ndarray, val: np.ndarray, n_groups: int):
    """Distinct `val` count inside every group, plus the distinct-pair count.

    Pure numpy: one lexsort, then count (group, value) transitions. Much
    cheaper in time and memory than a pandas groupby over tens of millions of
    rows with millions of groups.
    """
    order = np.lexsort((val, g))
    gs, vs = g[order], val[order]
    new = np.empty(len(gs), dtype=bool)
    new[0] = True
    np.logical_or(gs[1:] != gs[:-1], vs[1:] != vs[:-1], out=new[1:])
    nuniq = np.bincount(gs[new], minlength=n_groups)
    return nuniq, int(new.sum())


def analyse_train(d: dict, log=print) -> dict:
    """Duplicate / conflict structure of the training partition."""
    h1, h2, y = d["h1"], d["h2"], d["y"]
    n = len(h1)

    t0 = time.perf_counter()
    uniq, first_idx, inv, counts = np.unique(
        h1, return_index=True, return_inverse=True, return_counts=True
    )
    inv = inv.ravel().astype(np.int64, copy=False)
    n_groups = len(uniq)
    log("    grouped %s rows into %s feature vectors (%.1fs)"
        % (format(n, ","), format(n_groups, ","), time.perf_counter() - t0))

    # --- collision self-check: hash #2 must agree inside every hash #1 group
    t0 = time.perf_counter()
    h2_nuniq, _ = _nunique_per_group(inv, h2, n_groups)
    n_collision_groups = int((h2_nuniq > 1).sum())
    log("    hash-collision groups (hash#2 disagrees): %d (%.1fs)"
        % (n_collision_groups, time.perf_counter() - t0))

    t0 = time.perf_counter()
    y_nuniq, n_unique_pairs = _nunique_per_group(inv, y.astype(np.int64), n_groups)
    log("    label-per-group pass (%.1fs)" % (time.perf_counter() - t0))

    # --- duplicates
    dup_groups = counts > 1
    n_dup_rows = int(counts[dup_groups].sum() - dup_groups.sum())  # rows beyond the first

    # full-row duplicates = identical features *and* identical label
    n_fullrow_dup_rows = n - n_unique_pairs

    # --- conflicting labels: one feature vector, several labels
    conflict_groups = y_nuniq > 1
    n_conflict_groups = int(conflict_groups.sum())
    n_conflict_rows = int(counts[conflict_groups].sum())
    conflict_g_ids = np.flatnonzero(conflict_groups)

    return {
        "n_rows": n,
        "n_unique_feature_vectors": int(len(uniq)),
        "n_duplicate_rows_feature_only": n_dup_rows,
        "n_duplicate_rows_full_row": n_fullrow_dup_rows,
        "n_conflict_groups": n_conflict_groups,
        "n_conflict_rows": n_conflict_rows,
        "n_hash_collision_groups": n_collision_groups,
        "_uniq": uniq,
        "_inv": inv,
        "_counts": counts,
        "_first_idx": first_idx,
        "_conflict_g_ids": conflict_g_ids,
        "_y_nuniq": y_nuniq,
    }


def conflict_examples(an: dict, d: dict, k: int = 10) -> pd.DataFrame:
    """Largest conflicting groups with their label mix."""
    inv, y, counts = an["_inv"], d["y"], an["_counts"]
    gids = an["_conflict_g_ids"]
    if len(gids) == 0:
        return pd.DataFrame()
    order = gids[np.argsort(-counts[gids])][:k]
    sel = pd.DataFrame({"g": inv, "y": y})
    sel = sel[sel["g"].isin(order)]
    cats = d["classes"]
    rows = []
    for g, grp in sel.groupby("g"):
        vc = grp["y"].value_counts()
        rows.append({
            "group": int(g),
            "n_rows": int(len(grp)),
            "n_labels": int(len(vc)),
            "labels": ", ".join("%s=%d" % (cats[int(c)], v) for c, v in vc.items()),
        })
    return pd.DataFrame(rows).sort_values("n_rows", ascending=False)


def verify_sample(parquet_path, an: dict, d: dict, n_groups: int = 25,
                  log=print) -> dict:
    """Re-read actual float64 rows of some duplicate groups and compare exactly."""
    counts, inv = an["_counts"], an["_inv"]
    dup_gids = np.flatnonzero(counts > 1)
    if len(dup_gids) == 0:
        return {"groups_checked": 0, "mismatches": 0}
    rng = np.random.default_rng(config.RANDOM_STATE)
    pick = rng.choice(dup_gids, size=min(n_groups, len(dup_gids)), replace=False)

    wanted_rows = {}
    for g in pick:
        idx = np.flatnonzero(inv == g)[:4]  # at most 4 rows per group
        for i in idx:
            wanted_rows[int(i)] = int(g)
    want = np.array(sorted(wanted_rows), dtype=np.int64)

    feats = feature_columns(parquet_path)
    pf = pq.ParquetFile(parquet_path)
    collected, offset = [], 0
    for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=feats):
        lo, hi = offset, offset + batch.num_rows
        inside = want[(want >= lo) & (want < hi)]
        if len(inside):
            arr = batch.to_pandas().to_numpy()[inside - lo]
            collected.append(pd.DataFrame(arr, index=inside, columns=feats))
        offset = hi
        if offset > want.max():
            break
    got = pd.concat(collected)
    got["__g"] = [wanted_rows[i] for i in got.index]

    mism = 0
    for g, grp in got.groupby("__g"):
        vals = grp[feats].to_numpy()
        if not np.array_equal(np.broadcast_to(vals[0], vals.shape), vals):
            mism += 1
    log("    exact float64 re-check: %d groups, %d mismatches" % (len(pick), mism))
    return {"groups_checked": int(len(pick)), "mismatches": int(mism)}


def build_train_keep_mask(an: dict, d: dict, conflict_policy: str = "majority"):
    """One row per unique feature vector.

    conflict_policy
      'majority' - keep the first row carrying the most frequent label of the
                   group; ties broken by the lowest class code (deterministic)
      'drop'     - discard every row of a conflicting group
    """
    inv, y = an["_inv"], d["y"]
    n_groups = len(an["_uniq"])
    keep = np.zeros(len(y), dtype=bool)

    # non-conflicting groups: keep the first occurrence
    conflict = np.zeros(n_groups, dtype=bool)
    conflict[an["_conflict_g_ids"]] = True
    simple_first = an["_first_idx"][~conflict]
    keep[simple_first] = True

    resolved = {}
    if conflict.any() and conflict_policy == "majority":
        sel = pd.DataFrame({"g": inv, "y": y, "i": np.arange(len(y))})
        sel = sel[np.isin(sel["g"].to_numpy(), an["_conflict_g_ids"])]
        # most frequent label per group, deterministic tie-break on class code
        cnt = sel.groupby(["g", "y"], sort=True).size().rename("n").reset_index()
        cnt = cnt.sort_values(["g", "n", "y"], ascending=[True, False, True])
        winner = cnt.drop_duplicates("g")[["g", "y"]]
        chosen = sel.merge(winner, on=["g", "y"], how="inner")
        first_rows = chosen.groupby("g", sort=False)["i"].min().to_numpy()
        keep[first_rows] = True
        resolved = {"n_groups_resolved": int(len(first_rows))}
    elif conflict.any():
        resolved = {"n_groups_dropped": int(conflict.sum())}

    return keep, {"conflict_policy": conflict_policy, **resolved}


def test_overlap(train_uniq_h1: np.ndarray, test_d: dict, log=print) -> dict:
    """Which evaluation rows carry a feature vector that also occurs in train."""
    t0 = time.perf_counter()
    in_train = np.isin(test_d["h1"], train_uniq_h1, assume_unique=False)
    log("    train/test overlap: %s of %s rows (%.2f%%) in %.1fs"
        % (format(int(in_train.sum()), ","), format(len(in_train), ","),
           100 * in_train.mean(), time.perf_counter() - t0))

    # duplicates inside the evaluation partition itself
    uniq_te, counts_te = np.unique(test_d["h1"], return_counts=True)
    return {
        "n_rows": int(len(in_train)),
        "n_overlapping_train": int(in_train.sum()),
        "pct_overlapping_train": float(100 * in_train.mean()),
        "n_unique_feature_vectors": int(len(uniq_te)),
        "n_internal_duplicate_rows": int(len(in_train) - len(uniq_te)),
        "_in_train": in_train,
    }


def class_counts(y: np.ndarray, classes: list, mask=None) -> pd.Series:
    yy = y if mask is None else y[mask]
    vc = pd.Series(yy).value_counts().reindex(range(len(classes)), fill_value=0)
    vc.index = classes
    return vc.astype("int64")
