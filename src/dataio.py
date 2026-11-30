"""Row-indexed reading from the Parquet mirrors.

The sampled experiment partitions are stored as *row index* arrays, not as
copies of the data, so every task and every model provably sees the same rows
(assignment section 4 item 5). This module turns such an index array back into
a DataFrame without loading the full partition.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TARGETS = ("attack_name", "attack_flag", "attack_step")
BATCH_ROWS = 2_000_000


def feature_columns(parquet_path) -> list:
    names = pq.ParquetFile(parquet_path).schema_arrow.names
    return [c for c in names if c not in TARGETS]


def read_rows(parquet_path, row_idx: np.ndarray, columns=None,
              dtype=None) -> pd.DataFrame:
    """Gather the given global row positions, preserving their given order.

    row_idx may be unsorted and is returned in the order supplied.
    """
    parquet_path = Path(parquet_path)
    row_idx = np.asarray(row_idx, dtype=np.int64)
    if columns is None:
        columns = feature_columns(parquet_path) + ["attack_name"]

    order = np.argsort(row_idx, kind="stable")
    wanted = row_idx[order]

    pf = pq.ParquetFile(parquet_path)
    chunks, offset, cursor = [], 0, 0
    for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=list(columns)):
        lo, hi = offset, offset + batch.num_rows
        end = cursor
        while end < len(wanted) and wanted[end] < hi:
            end += 1
        if end > cursor:
            local = wanted[cursor:end] - lo
            chunks.append(batch.take(local).to_pandas())
            cursor = end
        offset = hi
        if cursor >= len(wanted):
            break
    if not chunks:
        return pd.DataFrame(columns=list(columns))

    df = pd.concat(chunks, ignore_index=True)
    # undo the sort so the caller's order is restored
    inverse = np.empty(len(order), dtype=np.int64)
    inverse[order] = np.arange(len(order))
    df = df.iloc[inverse].reset_index(drop=True)

    if dtype is not None:
        feats = [c for c in df.columns if c not in TARGETS]
        df[feats] = df[feats].astype(dtype)
    return df


def load_split(name: str, splits_dir=None) -> np.ndarray:
    import config

    splits_dir = Path(splits_dir or config.SPLITS_DIR)
    return np.load(splits_dir / ("%s.npy" % name))


def save_split(name: str, idx: np.ndarray, splits_dir=None) -> Path:
    import config

    splits_dir = Path(splits_dir or config.SPLITS_DIR)
    splits_dir.mkdir(parents=True, exist_ok=True)
    path = splits_dir / ("%s.npy" % name)
    np.save(path, np.asarray(idx, dtype=np.int64))
    return path
