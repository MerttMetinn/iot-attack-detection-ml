"""CSV -> Parquet mirror of the raw partitions, at full float64 precision.

Why float64: Step 3 has to decide whether two records are *identical*. A
float32 mirror rounds e.g. iat = 83343831.92013878 to 83343832.0, which would
merge records that are not actually equal and manufacture both duplicates and
"conflicting labels". Duplicate and conflict detection therefore runs on
float64; models may still be fed float32 at fit time (cast in memory).

Labels stay as strings here - normalization happens in Step 2 (labels.py).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

import config
from profiling import TARGET_COLUMNS, read_header

BLOCK_SIZE = 128 << 20
ROW_GROUP_ROWS = 1 << 20  # ~1M rows per row group


def convert(csv_path: Path, out_path: Path, log=print) -> dict:
    columns = read_header(csv_path)
    feature_cols = [c for c in columns if c not in TARGET_COLUMNS]

    col_types = {c: pa.float64() for c in feature_cols}
    for t in TARGET_COLUMNS:
        col_types[t] = pa.string()

    schema = pa.schema(
        [pa.field(c, pa.float64()) for c in feature_cols]
        + [pa.field(t, pa.string()) for t in TARGET_COLUMNS]
    )

    reader = pacsv.open_csv(
        csv_path,
        read_options=pacsv.ReadOptions(block_size=BLOCK_SIZE),
        convert_options=pacsv.ConvertOptions(column_types=col_types),
    )
    writer = pq.ParquetWriter(
        str(out_path), schema, compression="zstd", compression_level=3,
        use_dictionary=[t.encode() for t in TARGET_COLUMNS],
    )

    n_rows = n_batches = 0
    t0 = time.perf_counter()
    while True:
        try:
            batch = reader.read_next_batch()
        except StopIteration:
            break
        n_batches += 1
        n_rows += batch.num_rows
        table = pa.Table.from_arrays(
            [batch.column(c) for c in feature_cols]
            + [batch.column(t) for t in TARGET_COLUMNS],
            schema=schema,
        )
        writer.write_table(table, row_group_size=ROW_GROUP_ROWS)
        if n_batches % 20 == 0:
            log("  batch %d, %s rows, %.0fs"
                % (n_batches, format(n_rows, ","), time.perf_counter() - t0))
    writer.close()
    el = time.perf_counter() - t0
    size_gb = out_path.stat().st_size / 1024 ** 3
    log("  -> %s : %s rows, %.2f GB, %.1fs" % (out_path.name, format(n_rows, ","), size_gb, el))
    return {"rows": n_rows, "size_gb": size_gb, "seconds": round(el, 1)}


def verify(out_path: Path, csv_path: Path, log=print) -> None:
    """Spot-check: first 5 CSV data rows must survive the round trip exactly."""
    import csv as _csv

    pf = pq.ParquetFile(out_path)
    head = next(pf.iter_batches(batch_size=5)).to_pydict()
    with open(csv_path, "r", encoding="utf-8") as fh:
        rdr = _csv.reader(fh)
        header = next(rdr)
        raw = [next(rdr) for _ in range(5)]

    bad = 0
    for i, row in enumerate(raw):
        for j, col in enumerate(header):
            want, got = row[j], head[col][i]
            if col in TARGET_COLUMNS:
                ok = want == got
            else:
                ok = float(want) == float(got)
            if not ok:
                bad += 1
                log("  MISMATCH row %d col %s: csv=%r parquet=%r" % (i, col, want, got))
    log("  verify: %d mismatches in 5 rows x %d cols" % (bad, len(header)))
    if bad:
        raise SystemExit("parquet conversion is not lossless")


def main() -> None:
    log_path = config.LOGS_DIR / "ingest_parquet.log"
    fh = open(log_path, "w", encoding="utf-8")

    def log(msg) -> None:
        print(msg, flush=True)
        fh.write(str(msg) + "\n")
        fh.flush()

    for label, csv_path in (("train", config.TRAIN_CSV), ("test", config.TEST_CSV)):
        out = config.INTERIM_DIR / ("%s_f64.parquet" % label)
        log("converting %s -> %s" % (csv_path.name, out.name))
        convert(csv_path, out, log=log)
        verify(out, csv_path, log=log)
    fh.close()


if __name__ == "__main__":
    main()
