"""Training, scaling benchmark, CV k selection, GridSearchCV, and MLflow runner."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time
import tracemalloc
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.cleaning import SpotifyCleaner
from src.data_loader import load_spotify_csv
from src.eda import generate_eda_plots
from src.evaluate import benchmark_predict, majority_baseline_predict
from src.features import StandardScalerNumPy, encode_targets
from src.models import ScratchKNNClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("p23.train")


def load_config(config_path: str | Path) -> dict:
    with Path(config_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main(config_path: str = "config.yaml", max_rows: int | None = None) -> None:
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    paths = cfg["paths"]
    ds = cfg["dataset"]
    knn_cfg = cfg["knn"]

    processed_dir = Path(paths["processed_dir"])
    figures_dir = Path(paths["figures_dir"])
    artifacts_dir = Path(paths["artifacts_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_spotify_csv(paths["raw_data"])
    cleaner = SpotifyCleaner(
        features=ds["features"],
        target_col=ds["target_col"],
        id_col=ds["id_col"],
        dedupe_cols=ds["dedupe_cols"],
    )
    clean_df, report = cleaner.clean(raw_df)
    if max_rows is not None and len(clean_df) > max_rows:
        clean_df = clean_df.sample(n=max_rows, random_state=seed).reset_index(drop=True)

    cleaned_csv = processed_dir / "spotify_cleaned.csv"
    clean_df.to_csv(cleaned_csv, index=False)
    generate_eda_plots(clean_df, ds["features"], ds["target_col"], figures_dir)

    features = list(ds["features"])
    work_X = clean_df[features].copy()
    for col in features:
        if not pd.api.types.is_numeric_dtype(work_X[col]):
            codes, _ = pd.factorize(work_X[col].astype(str), sort=True)
            work_X[col] = codes.astype(np.float64)
    X = work_X.to_numpy(dtype=np.float64)
    y, classes = encode_targets(clean_df, ds["target_col"])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(ds["test_size"]),
        stratify=y,
        random_state=seed,
    )

    scaler = StandardScalerNumPy().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    mlflow_uri = paths.get("mlflow_uri", "file:./mlruns")
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(ds["experiment_name"])

    # 1. Majority baseline
    maj_res = benchmark_predict(
        lambda x: majority_baseline_predict(y_train, len(x)),
        X_test,
        y_test,
    )
    logger.info(
        "Majority baseline | acc=%.4f macro_f1=%.4f time=%.4fs",
        maj_res["accuracy"],
        maj_res["macro_f1"],
        maj_res["runtime_s"],
    )

    # 2. Scaling & metric ablation (train-only CV to pick k)
    cv = StratifiedKFold(n_splits=int(knn_cfg["cv_folds"]), shuffle=True, random_state=seed)
    candidates = [int(k) for k in knn_cfg["k_candidates"]]
    best_k = int(knn_cfg["default_k"])
    best_cv_f1 = -1.0

    scaling_rows: list[dict] = []
    for scaled_flag, X_tr_use, X_te_use in [
        ("unscaled", X_train, X_test),
        ("scaled", X_train_s, X_test_s),
    ]:
        for metric in ("euclidean", "manhattan"):
            for k in candidates:
                fold_scores: list[float] = []
                for tr_idx, val_idx in cv.split(X_tr_use, y_train):
                    model = ScratchKNNClassifier(
                        k=k,
                        metric=metric,
                        batch_euclidean=int(knn_cfg["batch_euclidean"]),
                        batch_manhattan=int(knn_cfg["batch_manhattan"]),
                    ).fit(X_tr_use[tr_idx], y_train[tr_idx])
                    val_pred = model.predict(X_tr_use[val_idx])
                    from sklearn.metrics import f1_score

                    fold_scores.append(
                        float(f1_score(y_train[val_idx], val_pred, average="macro", zero_division=0))
                    )
                cv_f1 = float(np.mean(fold_scores))

                knn_test = ScratchKNNClassifier(
                    k=k,
                    metric=metric,
                    batch_euclidean=int(knn_cfg["batch_euclidean"]),
                    batch_manhattan=int(knn_cfg["batch_manhattan"]),
                ).fit(X_tr_use, y_train)
                test_res = benchmark_predict(knn_test.predict, X_te_use, y_test)
                scaling_rows.append(
                    {
                        "representation": scaled_flag,
                        "metric": metric,
                        "k": k,
                        "cv_macro_f1": cv_f1,
                        "test_accuracy": test_res["accuracy"],
                        "test_macro_f1": test_res["macro_f1"],
                        "runtime_s": test_res["runtime_s"],
                        "peak_memory_mb": test_res["peak_memory_mb"],
                    }
                )
                if scaled_flag == "scaled" and metric == knn_cfg["metric"] and cv_f1 > best_cv_f1:
                    best_cv_f1 = cv_f1
                    best_k = k

    scaling_df = pd.DataFrame(scaling_rows)
    scaling_csv = processed_dir / "knn_scaling_table.csv"
    scaling_df.to_csv(scaling_csv, index=False)

    # 3. Log Scratch KNN run to MLflow
    scratch_best = ScratchKNNClassifier(
        k=best_k,
        metric=knn_cfg["metric"],
        batch_euclidean=int(knn_cfg["batch_euclidean"]),
        batch_manhattan=int(knn_cfg["batch_manhattan"]),
    ).fit(X_train_s, y_train)
    scratch_res = benchmark_predict(scratch_best.predict, X_test_s, y_test)

    with mlflow.start_run(run_name=f"scratch_knn_k{best_k}"):
        mlflow.log_params(
            {
                "model": "ScratchKNNClassifier",
                "k": best_k,
                "metric": knn_cfg["metric"],
                "rows_cleaned": len(clean_df),
                            }
        )
        mlflow.log_metrics(
            {
                "accuracy": float(scratch_res["accuracy"]),
                "macro_f1": float(scratch_res["macro_f1"]),
                "runtime_s": float(scratch_res["runtime_s"]),
                "peak_memory_mb": float(scratch_res["peak_memory_mb"]),
                "cv_macro_f1": float(best_cv_f1),
            }
        )
        mlflow.log_artifact(str(scaling_csv))

    # 4. Library baselines + GridSearchCV
    pipelines = {
        "knn_pipe": (
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [best_k, 11], "clf__metric": ["euclidean", "manhattan"]},
        ),
        "logreg_pipe": (
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]),
            {"clf__C": [0.1, 1.0, 10.0]},
        ),
        "rf_pipe": (
            Pipeline([("clf", RandomForestClassifier(random_state=seed, n_jobs=-1))]),
            {"clf__n_estimators": [100, 200], "clf__max_depth": [None, 12]},
        ),
    }

    bench_rows: list[dict] = [
        {
            "model": "majority_baseline",
            "accuracy": maj_res["accuracy"],
            "macro_f1": maj_res["macro_f1"],
            "runtime_s": maj_res["runtime_s"],
            "peak_memory_mb": maj_res["peak_memory_mb"],
        },
        {
            "model": f"scratch_knn_k{best_k}",
            "accuracy": scratch_res["accuracy"],
            "macro_f1": scratch_res["macro_f1"],
            "runtime_s": scratch_res["runtime_s"],
            "peak_memory_mb": scratch_res["peak_memory_mb"],
        },
    ]

    for name, (pipe, grid) in pipelines.items():
        search = GridSearchCV(pipe, grid, cv=3, scoring="f1_macro", n_jobs=-1)
        tracemalloc.start()
        t0 = time.perf_counter()
        search.fit(X_train, y_train)
        elapsed_s = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        res = benchmark_predict(search.best_estimator_.predict, X_test, y_test)
        bench_rows.append(
            {
                "model": name,
                "best_params": json.dumps(search.best_params_),
                "fit_time_s": float(elapsed_s),
                "accuracy": res["accuracy"],
                "macro_f1": res["macro_f1"],
                "runtime_s": res["runtime_s"],
                "peak_memory_mb": res["peak_memory_mb"],
            }
        )
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"model": name, **{k: str(v) for k, v in search.best_params_.items()}})
            mlflow.log_metrics(
                {
                    "accuracy": float(res["accuracy"]),
                    "macro_f1": float(res["macro_f1"]),
                    "runtime_s": float(res["runtime_s"]),
                    "peak_memory_mb": float(res["peak_memory_mb"]),
                    "fit_time_s": float(elapsed_s),
                }
            )

    bench_df = pd.DataFrame(bench_rows)
    bench_csv = processed_dir / "model_benchmark.csv"
    bench_df.to_csv(bench_csv, index=False)

    # 5. Save artifacts for Streamlit app
    artifact_path = artifacts_dir / "artifacts.npz"
    np.savez_compressed(
        artifact_path,
        features=np.array(features, dtype=object),
        lo=X_train.min(axis=0),
        hi=X_train.max(axis=0),
        mean=X_train.mean(axis=0),
        mu=scaler.mean_,
        sd=scaler.std_,
        X_train_s=X_train_s,
        y_train=y_train,
        classes=classes,
        k=np.array(best_k, dtype=np.int64),
    )

    summary = {
        "cleaning_report": report.__dict__,
        "best_k": best_k,
        "best_cv_macro_f1": best_cv_f1,
        "artifacts": str(artifact_path),
        "benchmark_csv": str(bench_csv),
        "scaling_csv": str(scaling_csv),
    }
    (processed_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Training complete. Summary: %s", json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run P23 training & benchmarking pipeline.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional row cap for a fast smoke run (e.g., 5000).",
    )
    args = parser.parse_args()
    main(config_path=args.config, max_rows=args.max_rows)


