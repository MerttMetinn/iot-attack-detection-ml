"""Step 1 - single streaming pass over the raw CSVs.

The raw files total ~14 GB, so nothing is ever fully materialised: pyarrow
reads record batches and numpy/pandas reduce each batch into running
accumulators.

Collected per file:
  * row count, column list, dtypes
  * per-column NaN / +inf / -inf counts
  * per-column min / max / mean / std over finite values
  * per-column distinct-value count (exact up to DISTINCT_CAP, else ">cap")
  * monotonic-nondecreasing flag -> ID / counter column candidates
  * raw label value counts for all three target columns
  * attack_name x attack_step x attack_flag cross-tabulation
  * per-class (attack_name) min / max / mean per feature -> leakage screening
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

TARGET_COLUMNS = ["attack_name", "attack_flag", "attack_step"]
DISTINCT_CAP = 20_000
BLOCK_SIZE = 128 << 20  # 128 MiB CSV blocks


class ColumnAccumulator:
    """Running statistics for one numeric column."""

    __slots__ = (
        "n_null", "n_posinf", "n_neginf", "n_finite", "vmin", "vmax",
        "vsum", "vsumsq", "distinct", "distinct_overflow",
        "nondecreasing", "prev_last",
    )

    def __init__(self) -> None:
        self.n_null = 0
        self.n_posinf = 0
        self.n_neginf = 0
        self.n_finite = 0
        self.vmin = math.inf
        self.vmax = -math.inf
        self.vsum = 0.0
        self.vsumsq = 0.0
        self.distinct = set()
        self.distinct_overflow = False
        self.nondecreasing = True
        self.prev_last = None

    def update(self, arr: np.ndarray) -> None:
        self.n_null += int(np.isnan(arr).sum())
        self.n_posinf += int(np.isposinf(arr).sum())
        self.n_neginf += int(np.isneginf(arr).sum())

        finite = arr[np.isfinite(arr)]
        if finite.size:
            self.n_finite += finite.size
            self.vmin = min(self.vmin, float(finite.min()))
            self.vmax = max(self.vmax, float(finite.max()))
            self.vsum += float(finite.sum(dtype=np.float64))
            self.vsumsq += float(np.square(finite).sum(dtype=np.float64))

            if not self.distinct_overflow:
                self.distinct.update(np.unique(finite).tolist())
                if len(self.distinct) > DISTINCT_CAP:
                    self.distinct_overflow = True
                    self.distinct = set()

            if self.nondecreasing:
                if self.prev_last is not None and finite[0] < self.prev_last:
                    self.nondecreasing = False
                elif finite.size > 1 and bool(np.any(np.diff(finite) < 0)):
                    self.nondecreasing = False
                self.prev_last = float(finite[-1])

    def as_dict(self) -> dict:
        mean = self.vsum / self.n_finite if self.n_finite else None
        std = None
        if self.n_finite > 1 and mean is not None:
            var = max(self.vsumsq / self.n_finite - mean * mean, 0.0)
            std = math.sqrt(var)
        return {
            "n_null": self.n_null,
            "n_posinf": self.n_posinf,
            "n_neginf": self.n_neginf,
            "n_finite": self.n_finite,
            "min": None if self.vmin == math.inf else self.vmin,
            "max": None if self.vmax == -math.inf else self.vmax,
            "mean": mean,
            "std": std,
            "n_distinct": (
                ">%d" % DISTINCT_CAP if self.distinct_overflow else len(self.distinct)
            ),
            "is_constant": (not self.distinct_overflow) and len(self.distinct) <= 1,
            "nondecreasing": self.nondecreasing,
        }


def read_header(path) -> list:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return next(fh).strip().split(",")


def infer_dtypes_from_head(path, n_bytes=32 << 20) -> dict:
    """pyarrow's own type inference on the first n_bytes of the file.

    Used only for the report ("column list and data types"); the profiling
    pass itself forces float64 so the accumulators stay consistent.
    """
    import io

    with open(path, "rb") as fh:
        blob = fh.read(n_bytes)
    blob = blob[: blob.rfind(b"\n") + 1]  # drop the truncated last line
    table = pacsv.read_csv(io.BytesIO(blob))
    return {f.name: str(f.type) for f in table.schema}


def profile_file(path, label: str, log=print, max_batches=None, parquet_path=None) -> dict:
    path = Path(path)
    columns = read_header(path)
    feature_cols = [c for c in columns if c not in TARGET_COLUMNS]

    col_types = {c: pa.float64() for c in feature_cols}
    col_types["attack_name"] = pa.string()
    col_types["attack_step"] = pa.string()
    col_types["attack_flag"] = pa.string()

    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=BLOCK_SIZE),
        convert_options=pacsv.ConvertOptions(column_types=col_types),
    )

    acc = {c: ColumnAccumulator() for c in feature_cols}
    name_counts = Counter()
    flag_counts = Counter()
    step_counts = Counter()
    triple_counts = Counter()
    label_nulls = {c: 0 for c in TARGET_COLUMNS}

    # per-class feature stats (leakage screening)
    cls_count = Counter()
    cls_min, cls_max, cls_sum, cls_finite = {}, {}, {}, {}

    # optional float32 Parquet mirror so later steps do not re-parse the CSV
    writer = None
    if parquet_path is not None:
        import pyarrow.parquet as pq

        pq_schema = pa.schema(
            [pa.field(c, pa.float32()) for c in feature_cols]
            + [
                pa.field("attack_name", pa.string()),
                pa.field("attack_flag", pa.string()),
                pa.field("attack_step", pa.string()),
            ]
        )
        writer = pq.ParquetWriter(str(parquet_path), pq_schema, compression="zstd")

    n_rows = 0
    n_batches = 0
    t0 = time.perf_counter()

    while True:
        if max_batches is not None and n_batches >= max_batches:
            break
        try:
            batch = reader.read_next_batch()
        except StopIteration:
            break
        n_batches += 1
        n_rows += batch.num_rows

        feat_arrays = {}
        for col in feature_cols:
            arr = batch.column(col).to_numpy(zero_copy_only=False)
            arr = np.asarray(arr, dtype=np.float64)
            acc[col].update(arr)
            feat_arrays[col] = arr

        names = pd.Series(batch.column("attack_name").to_pylist(), dtype="object")
        steps = pd.Series(batch.column("attack_step").to_pylist(), dtype="object")
        flags = pd.Series(batch.column("attack_flag").to_pylist(), dtype="object")
        for col, ser in (("attack_name", names), ("attack_step", steps), ("attack_flag", flags)):
            label_nulls[col] += int(ser.isna().sum())
        names = names.fillna("<NA>")
        steps = steps.fillna("<NA>")
        flags = flags.fillna("<NA>")
        name_counts.update(names.tolist())
        step_counts.update(steps.tolist())
        flag_counts.update(flags.tolist())
        triple_counts.update(zip(names.tolist(), steps.tolist(), flags.tolist()))

        feats = pd.DataFrame(feat_arrays)
        feats = feats.replace([np.inf, -np.inf], np.nan)
        feats["__cls"] = names.to_numpy()
        grp = feats.groupby("__cls", observed=True)
        gmin, gmax = grp.min(), grp.max()
        gsum, gcnt = grp.sum(min_count=1), grp.count()
        gsize = grp.size()
        for cls in gsize.index:
            cls_count[cls] += int(gsize.loc[cls])
            mn = gmin.loc[cls].to_numpy(dtype=np.float64)
            mx = gmax.loc[cls].to_numpy(dtype=np.float64)
            sm = np.nan_to_num(gsum.loc[cls].to_numpy(dtype=np.float64), nan=0.0)
            ct = gcnt.loc[cls].to_numpy(dtype=np.float64)
            if cls not in cls_min:
                cls_min[cls], cls_max[cls] = mn, mx
                cls_sum[cls], cls_finite[cls] = sm, ct
            else:
                cls_min[cls] = np.fmin(cls_min[cls], mn)
                cls_max[cls] = np.fmax(cls_max[cls], mx)
                cls_sum[cls] = cls_sum[cls] + sm
                cls_finite[cls] = cls_finite[cls] + ct

        if writer is not None:
            arrays = [pa.array(feat_arrays[c], type=pa.float32()) for c in feature_cols]
            arrays += [
                pa.array(names.to_numpy(), type=pa.string()),
                pa.array(flags.to_numpy(), type=pa.string()),
                pa.array(steps.to_numpy(), type=pa.string()),
            ]
            writer.write_table(pa.Table.from_arrays(arrays, schema=writer.schema))

        if n_batches % 10 == 0:
            el = time.perf_counter() - t0
            log("  [%s] batch %d, %s rows, %.0fs" % (label, n_batches, format(n_rows, ","), el))

    if writer is not None:
        writer.close()
        log("  [%s] parquet -> %s (%.2f GB)"
            % (label, parquet_path, Path(parquet_path).stat().st_size / 1024 ** 3))

    elapsed = time.perf_counter() - t0
    log("  [%s] done: %s rows, %d batches, %.1fs"
        % (label, format(n_rows, ","), n_batches, elapsed))

    per_class = {}
    for cls in cls_count:
        ct = cls_finite[cls]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(ct > 0, cls_sum[cls] / np.where(ct > 0, ct, 1.0), np.nan)
        per_class[cls] = {
            "n": cls_count[cls],
            "min": [None if np.isnan(v) else float(v) for v in cls_min[cls]],
            "max": [None if np.isnan(v) else float(v) for v in cls_max[cls]],
            "mean": [None if np.isnan(v) else float(v) for v in mean],
        }

    return {
        "file": str(path),
        "label": label,
        "size_bytes": path.stat().st_size,
        "n_rows": n_rows,
        "n_batches": n_batches,
        "n_columns": len(columns),
        "columns": columns,
        "feature_columns": feature_cols,
        "inferred_dtypes": infer_dtypes_from_head(path),
        "elapsed_s": round(elapsed, 1),
        "column_stats": {c: acc[c].as_dict() for c in feature_cols},
        "label_nulls": label_nulls,
        "attack_name_counts": dict(name_counts.most_common()),
        "attack_step_counts": dict(step_counts.most_common()),
        "attack_flag_counts": dict(flag_counts.most_common()),
        "name_step_flag_counts": {"|".join(k): v for k, v in triple_counts.most_common()},
        "per_class_feature_stats": per_class,
    }


def main(max_batches=None, suffix="", write_parquet=False) -> None:
    import config

    out_json = config.RESULTS_DIR / ("step1_raw_profile%s.json" % suffix)
    log_path = config.LOGS_DIR / ("step1_profile%s.log" % suffix)
    log_fh = open(log_path, "w", encoding="utf-8")

    def log(msg) -> None:
        print(msg, flush=True)
        log_fh.write(str(msg) + "\n")
        log_fh.flush()

    report = {"random_state": config.RANDOM_STATE, "files": {}}
    for label, path in (("train", config.TRAIN_CSV), ("test", config.TEST_CSV)):
        log("profiling %s: %s (%.2f GB)" % (label, path, path.stat().st_size / 1024 ** 3))
        pq_path = config.INTERIM_DIR / ("%s_raw.parquet" % label) if write_parquet else None
        report["files"][label] = profile_file(
            path, label, log=log, max_batches=max_batches, parquet_path=pq_path
        )

    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log("wrote %s" % out_json)
    log_fh.close()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--max-batches", type=int, default=None,
                    help="debug: stop after N batches per file")
    ap.add_argument("--suffix", default="", help="suffix for output filenames")
    ap.add_argument("--parquet", action="store_true",
                    help="also write a float32 Parquet mirror to data/interim/")
    a = ap.parse_args()
    main(max_batches=a.max_batches, suffix=a.suffix, write_parquet=a.parquet)
