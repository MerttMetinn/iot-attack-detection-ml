"""Cached feature matrices per sample tag (pilot, n1m, n2m, ...).

The first call reads the sampled rows from the Parquet mirror (run_step7.
load_pilot, which works for any tag) and stores plain .npy files under
data/interim/arrays_<tag>/. Later calls memory-map them, so the many short
worker processes of a tuning run share one copy through the OS page cache
instead of each re-reading the 32M-row Parquet file.
"""
from __future__ import annotations

import config

import numpy as np

import run_step7 as R7

PARTS = ("train", "val", "test")
TASKS = ("binary", "category", "attack_type")


def cache_dir(tag: str):
    return config.INTERIM_DIR / ("arrays_%s" % tag)


def build(tag: str, log=print) -> None:
    d = cache_dir(tag)
    if (d / "done.flag").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    data = R7.load_pilot(tag, log=log)
    for part in PARTS:
        np.save(d / ("X_%s.npy" % part), data[part]["X"])
        for task in TASKS:
            np.save(d / ("y_%s_%s.npy" % (task, part)), data[part]["y"][task])
    (d / "features.txt").write_text("\n".join(data["features"]), encoding="utf-8")
    (d / "done.flag").write_text("ok", encoding="utf-8")


def load(tag: str) -> dict:
    """{'train': {'X': ..., 'y': {task: ...}}, 'val': ..., 'test': ...}"""
    d = cache_dir(tag)
    if not (d / "done.flag").exists():
        build(tag, log=lambda m: None)
    out = {}
    for part in PARTS:
        out[part] = {
            "X": np.load(d / ("X_%s.npy" % part), mmap_mode="r"),
            "y": {t: np.load(d / ("y_%s_%s.npy" % (t, part))) for t in TASKS},
        }
    out["features"] = (d / "features.txt").read_text(encoding="utf-8").split("\n")
    return out
