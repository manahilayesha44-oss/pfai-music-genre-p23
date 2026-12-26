"""Pytest suite covering cleaning, scaling, KNN, evaluation, and edge cases."""

import numpy as np
import pandas as pd
import pytest

from src.cleaning import SpotifyCleaner
from src.evaluate import benchmark_predict, majority_baseline_predict
from src.features import StandardScalerNumPy
from src.models import ScratchKNNClassifier

FEATS = ["danceability", "energy", "tempo"]


def test_cleaner_deduplicates_and_creates_target() -> None:
    df = pd.DataFrame(
        {
            "track_id": ["t1", "t1", "t2", "t3"],
            "track_name": ["A", "A", "B", "B"],
            "artist_name": ["X", "X", "Y", "Y"],
            "popularity": [80, 80, 20, 20],
            "danceability": [0.5, 0.5, 0.7, 0.7],
            "energy": [0.6, 0.6, 0.8, 0.8],
            "tempo": [120.0, 120.0, 125.0, 125.0],
        }
    )
    cleaner = SpotifyCleaner(features=FEATS, popularity_threshold=50)
    cleaned, report = cleaner.clean(df)

    assert len(cleaned) == 1
    assert report.after_id_dedupe == 2
    assert report.after_name_artist_dedupe == 1
    assert cleaned["popularity_class"].iloc[0] == "high_popularity"


def test_cleaner_rejects_empty_and_missing_columns() -> None:
    cleaner = SpotifyCleaner(features=FEATS)
    with pytest.raises(ValueError):
        cleaner.clean(pd.DataFrame())

    bad_df = pd.DataFrame({"track_id": ["t1"], "popularity": [50]})
    with pytest.raises(ValueError):
        cleaner.clean(bad_df)


def test_scaler_zero_variance_and_knn_single_row() -> None:
    X_train = np.array([[0.0, 5.0, 100.0], [1.0, 5.0, 200.0], [0.1, 5.0, 105.0]])
    y_train = np.array([0, 1, 0])

    scaler = StandardScalerNumPy()
    X_tr_s = scaler.fit_transform(X_train)
    assert np.all(np.isfinite(X_tr_s))
    assert np.allclose(X_tr_s[:, 1], 0.0)

    X_te_s = scaler.transform(np.array([[0.05, 5.0, 102.0]]))
    clf = ScratchKNNClassifier(k=1, metric="euclidean").fit(X_tr_s, y_train)
    preds = clf.predict(X_te_s)
    assert preds.shape == (1,)
    assert preds[0] == 0

    maj = majority_baseline_predict(y_train, 2)
    assert maj.tolist() == [0, 0]
    metrics = benchmark_predict(clf.predict, X_te_s, np.array([0]))
    assert 0.0 <= metrics["accuracy"] <= 1.0
