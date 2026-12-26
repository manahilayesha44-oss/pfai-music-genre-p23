"""Evaluation, timing/memory benchmarking, and baseline helpers."""

from __future__ import annotations

import time
import tracemalloc
from typing import Callable
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def benchmark_predict(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float | np.ndarray]:
    """Measure accuracy, macro-F1, wall-clock time, and peak memory."""
    tracemalloc.start()
    t0 = time.perf_counter()
    y_pred = predict_fn(X_test)
    elapsed_s = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "runtime_s": float(elapsed_s),
        "peak_memory_mb": float(peak_bytes / (1024 * 1024)),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }


def majority_baseline_predict(y_train: np.ndarray, n_test: int) -> np.ndarray:
    """Always predict the most frequent training class."""
    majority_class = int(np.bincount(y_train).argmax())
    return np.full(n_test, majority_class, dtype=np.int64)
