"""Balanced sampling and leak-free splitting."""

import numpy as np


def find_cap(counts, target):
    """Smallest per-group cap such that sum(min(count, cap)) reaches the target.

    Large groups get trimmed down to the cap, small groups keep everything.
    If the counts add up to less than the target, nothing is capped.
    """
    counts = np.asarray(counts)
    if counts.sum() <= target:
        return int(counts.max())
    lo, hi = 1, int(counts.max())
    while lo < hi:
        mid = (lo + hi) // 2
        if np.minimum(counts, mid).sum() >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def sample_capped(df, target, by, seed=0):
    """Sample up to `target` rows, capping each group in column `by`.

    Returns the sample (in random order) and the cap that was used.
    """
    counts = df[by].value_counts()
    cap = find_cap(counts.to_numpy(), target)
    shuffled = df.sample(frac=1.0, random_state=seed)
    capped = shuffled.groupby(by, sort=False).head(cap)
    if len(capped) > target:
        capped = capped.sample(n=target, random_state=seed)
    return capped.reset_index(drop=True), cap


def split_by_group(df, group_col, val_fraction, seed=0):
    """Split rows into train and validation so that no group is in both.

    Photos from the same capture sequence are near duplicates. Keeping each
    sequence on one side stops the validation score from looking better
    than it really is.
    """
    groups = df[group_col]
    unique = groups.unique()
    rng = np.random.default_rng(seed)
    val_groups = unique[rng.random(len(unique)) < val_fraction]
    is_val = groups.isin(set(val_groups))
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)
