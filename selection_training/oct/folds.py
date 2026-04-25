from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def make_folds(
    df: pd.DataFrame,
    k: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    if k < 2:
        raise ValueError(f"K must be >= 2 for K-fold CV (got {k}).")
    n = len(df)
    if n < k:
        raise ValueError(f"Not enough rows ({n}) for K={k} folds.")

    rng = np.random.default_rng(seed)
    order = np.arange(n)
    rng.shuffle(order)
    fold_sizes = np.full(k, n // k, dtype=int)
    fold_sizes[: n % k] += 1

    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    cursor = 0
    for size in fold_sizes:
        test_idx = order[cursor : cursor + size]
        train_idx = np.concatenate([order[:cursor], order[cursor + size :]])
        folds.append((np.sort(train_idx), np.sort(test_idx)))
        cursor += size
    return folds
