"""Step 5 - partitioning.

The supplied train/test split is kept as given. A validation subset is carved
out of the *training* partition only, stratified by ``attack_name`` (the finest
target), which automatically stratifies the 5-class and 2-class targets as
well because both are deterministic functions of ``attack_name``.

Row indices are persisted so all three tasks and every model use identical
rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import labels as L

VAL_FRACTION = 0.15


def stratified_val_split(idx: np.ndarray, y_codes: np.ndarray,
                         val_fraction: float = VAL_FRACTION,
                         seed: int = 42):
    """Split sampled training rows into train / validation, stratified by class.

    Classes with a single record cannot be stratified; they are forced into
    the training side (and reported by the caller) so that no class vanishes
    from training.
    """
    y = y_codes[idx]
    vc = pd.Series(y).value_counts()
    singles = set(vc[vc < 2].index)

    if singles:
        keep = ~np.isin(y, list(singles))
        forced_train = idx[~keep]
        idx_s, y_s = idx[keep], y[keep]
    else:
        forced_train = np.empty(0, dtype=np.int64)
        idx_s, y_s = idx, y

    tr, va = train_test_split(
        idx_s, test_size=val_fraction, random_state=seed, stratify=y_s, shuffle=True
    )
    tr = np.sort(np.concatenate([tr, forced_train]))
    va = np.sort(va)
    return tr.astype(np.int64), va.astype(np.int64), sorted(singles)


def counts_by_target(y_codes: np.ndarray, idx: np.ndarray, classes: list) -> dict:
    """Class counts for all three targets over the same rows."""
    y = y_codes[idx]
    names = pd.Series([classes[c] for c in y], dtype="object")
    by_name = names.value_counts().reindex(classes, fill_value=0)
    by_step = (names.map(L.ATTACK_STEPS).value_counts()
               .reindex(L.STEP_ORDER, fill_value=0))
    by_flag = (names.map(lambda n: L.attack_flag_of(n)).value_counts()
               .reindex([0, 1], fill_value=0))
    return {"attack_name": by_name, "attack_step": by_step, "attack_flag": by_flag}
