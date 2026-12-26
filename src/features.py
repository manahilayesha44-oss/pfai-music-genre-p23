"""Stratified splitting and train-only standardization utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


class StandardScalerNumPy:
    """Fit mean and standard deviation strictly on training data."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScalerNumPy":
        X_arr = np.asarray(X, dtype=np.float64)
        self.mean_ = X_arr.mean(axis=0)
        std = X_arr.std(axis=0)
        self.std_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StandardScalerNumPy must be fitted before transform.")
        X_arr = np.asarray(X, dtype=np.float64)
        return (X_arr - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Perform a reproducible stratified train/test split using NumPy."""
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []

    for cls in np.unique(y):
        cls_idx = np.flatnonzero(y == cls)
        shuffled = rng.permutation(cls_idx)
        n_test = max(1, int(round(len(shuffled) * test_size)))
        test_idx.append(shuffled[:n_test])
        train_idx.append(shuffled[n_test:])

    tr = rng.permutation(np.concatenate(train_idx))
    te = rng.permutation(np.concatenate(test_idx))
    return X[tr], X[te], y[tr], y[te]


def encode_targets(df: pd.DataFrame, target_col: str) -> tuple[np.ndarray, np.ndarray]:
    """Encode string target labels as contiguous integer IDs."""
    categories = np.sort(df[target_col].astype(str).unique())
    mapping = {label: idx for idx, label in enumerate(categories)}
    y = df[target_col].astype(str).map(mapping).to_numpy(dtype=np.int64)
    return y, categories
