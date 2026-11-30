"""Step 4 - reproducible, class-aware sampling.

Two allocation policies, both deterministic given RANDOM_STATE:

``cap_allocation`` (training pool)
    take every record of the rare classes and cap the large ones, i.e.
    ``n_c = min(available_c, C)`` with C found by binary search so the total
    lands on the requested size. Flattens a 5710:1 imbalance without ever
    discarding a rare class.

``proportional_floor_allocation`` (evaluation pool)
    keep the original class proportions - so test metrics still describe the
    real traffic mix - but give every class a floor, otherwise the rarest
    classes would get 1-2 records and their per-class precision/recall would
    be noise. Rows above the floor are scaled down to hit the target.

Both guarantee: every one of the 34 classes keeps at least one record in every
partition, and the row *indices* are what gets persisted, so all three tasks
and every model see exactly the same rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def cap_allocation(available: pd.Series, n_target: int) -> pd.Series:
    """n_c = min(available_c, C); C chosen by binary search to hit n_target."""
    total = int(available.sum())
    if n_target >= total:
        return available.astype("int64").copy()

    lo, hi = 1, int(available.max())
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        got = int(np.minimum(available.to_numpy(), mid).sum())
        if got <= n_target:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    cap = best if best is not None else 1
    alloc = np.minimum(available.to_numpy(), cap)

    # hand out the few remaining slots to the classes that are still capped,
    # largest first, so the total matches n_target exactly
    remaining = n_target - int(alloc.sum())
    if remaining > 0:
        head = np.argsort(-available.to_numpy())
        for i in head:
            if remaining == 0:
                break
            room = int(available.iloc[i]) - int(alloc[i])
            take = min(room, remaining)
            alloc[i] += take
            remaining -= take
    return pd.Series(alloc, index=available.index, dtype="int64")


def proportional_floor_allocation(available: pd.Series, n_target: int,
                                  floor: int) -> pd.Series:
    """Proportional to `available`, but at least `floor` per class."""
    avail = available.to_numpy().astype("int64")
    total = int(avail.sum())
    if n_target >= total:
        return available.astype("int64").copy()

    floor_eff = np.minimum(floor, avail)              # cannot exceed what exists
    if int(floor_eff.sum()) >= n_target:
        # target too small for the floor: shrink the floor proportionally
        scale = n_target / int(floor_eff.sum())
        alloc = np.maximum(1, np.floor(floor_eff * scale)).astype("int64")
    else:
        share = avail / total
        alloc = np.maximum(floor_eff, np.round(share * n_target)).astype("int64")
        alloc = np.minimum(alloc, avail)
        # scale down only the classes that sit above their floor
        for _ in range(100):
            excess = int(alloc.sum()) - n_target
            if excess <= 0:
                break
            movable = alloc - floor_eff
            pool = int(movable.sum())
            if pool <= 0:
                break
            cut = np.floor(movable * (excess / pool)).astype("int64")
            alloc -= cut
            still = int(alloc.sum()) - n_target
            if still > 0:
                order = np.argsort(-(alloc - floor_eff))
                for i in order:
                    if still == 0:
                        break
                    room = int(alloc[i] - floor_eff[i])
                    take = min(room, still)
                    alloc[i] -= take
                    still -= take
                break

    # top up if we undershot, respecting availability
    deficit = n_target - int(alloc.sum())
    if deficit > 0:
        order = np.argsort(-(avail - alloc))
        for i in order:
            if deficit == 0:
                break
            room = int(avail[i] - alloc[i])
            take = min(room, deficit)
            alloc[i] += take
            deficit -= take
    return pd.Series(alloc, index=available.index, dtype="int64")


def draw_indices(y: np.ndarray, eligible: np.ndarray, classes: list,
                 alloc: pd.Series, seed: int) -> np.ndarray:
    """Sample `alloc[c]` row positions of class c from the eligible rows.

    A separate, class-indexed RNG stream keeps the draw for one class
    independent of how many classes were drawn before it, so changing the
    allocation of one class does not reshuffle the others.
    """
    picked = []
    for code, cls in enumerate(classes):
        k = int(alloc.get(cls, 0))
        if k <= 0:
            continue
        pool = np.flatnonzero(eligible & (y == code))
        if k >= len(pool):
            picked.append(pool)
            continue
        rng = np.random.default_rng([seed, code])
        picked.append(rng.choice(pool, size=k, replace=False))
    out = np.concatenate(picked) if picked else np.empty(0, dtype=np.int64)
    out.sort()
    return out.astype(np.int64)


def allocation_table(available: pd.Series, alloc: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"available": available, "sampled": alloc})
    df["sampled_pct_of_available"] = (100 * df["sampled"] / df["available"]).round(2)
    df["share_of_sample_pct"] = (100 * df["sampled"] / df["sampled"].sum()).round(4)
    df["share_of_available_pct"] = (100 * df["available"] / df["available"].sum()).round(4)
    return df
