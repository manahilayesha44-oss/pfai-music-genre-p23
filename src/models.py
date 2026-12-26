"""From-scratch NumPy K-Nearest Neighbors classifier (Euclidean & Manhattan)."""

from __future__ import annotations

import numpy as np


class ScratchKNNClassifier:
    """Batched KNN classifier implemented in NumPy without sklearn estimators."""

    def __init__(
        self,
        k: int = 5,
        metric: str = "euclidean",
        batch_euclidean: int = 500,
        batch_manhattan: int = 100,
    ) -> None:
        if k < 1:
            raise ValueError("k must be >= 1.")
        if metric not in {"euclidean", "manhattan"}:
            raise ValueError("metric must be 'euclidean' or 'manhattan'.")
        self.k = k
        self.metric = metric
        self.batch_euclidean = batch_euclidean
        self.batch_manhattan = batch_manhattan
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.n_classes_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ScratchKNNClassifier":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        if len(X_arr) != len(y_arr) or len(X_arr) == 0:
            raise ValueError("X and y must be non-empty and equal length.")
        if self.k > len(X_arr):
            raise ValueError("k cannot exceed the number of training samples.")
        self.X_train_ = X_arr
        self.y_train_ = y_arr
        self.n_classes_ = int(y_arr.max()) + 1
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.X_train_ is None or self.y_train_ is None:
            raise RuntimeError("Call fit before predict.")
        X_test = np.asarray(X, dtype=np.float64)
        if X_test.ndim != 2 or X_test.shape[1] != self.X_train_.shape[1]:
            raise ValueError("Feature dimension mismatch between train and test.")

        batch_size = (
            self.batch_euclidean if self.metric == "euclidean" else self.batch_manhattan
        )
        train_sq = np.sum(self.X_train_ ** 2, axis=1)[None, :]
        preds: list[np.ndarray] = []

        for start in range(0, len(X_test), batch_size):
            batch = X_test[start : start + batch_size]
            if self.metric == "euclidean":
                dist = (
                    np.sum(batch ** 2, axis=1)[:, None]
                    - 2.0 * (batch @ self.X_train_.T)
                    + train_sq
                )
                dist = np.maximum(dist, 0.0)
            else:
                dist = np.abs(batch[:, None, :] - self.X_train_[None, :, :]).sum(axis=2)

            neighbor_idx = np.argpartition(dist, self.k - 1, axis=1)[:, : self.k]
            votes = self.y_train_[neighbor_idx]
            batch_preds = np.array(
                [np.bincount(row, minlength=self.n_classes_).argmax() for row in votes],
                dtype=np.int64,
            )
            preds.append(batch_preds)

        return np.concatenate(preds)
