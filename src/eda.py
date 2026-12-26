"""Generate labelled EDA visualizations for P23."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def generate_eda_plots(
    df: pd.DataFrame,
    features: list[str],
    target_col: str,
    output_dir: str | Path,
) -> None:
    """Save class-balance chart, correlation heatmap, and feature boxplots."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4))
    order = df[target_col].value_counts().index
    sns.countplot(data=df, y=target_col, order=order)
    plt.title("Track Count per Popularity Class (After Deduplication)")
    plt.xlabel("Number of Tracks")
    plt.ylabel("Class")
    plt.tight_layout()
    plt.savefig(out / "class_balance.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 8))
    corr = df[features].corr(numeric_only=True)
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0)
    plt.title("Audio Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(out / "feature_correlation_heatmap.png", dpi=150)
    plt.close()

    n_cols = 3
    n_rows = (len(features) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes_flat = axes.ravel()
    for ax, feat in zip(axes_flat, features):
        sns.boxplot(data=df, x=target_col, y=feat, ax=ax)
        ax.set_title(f"{feat} by Class")
        ax.tick_params(axis="x", rotation=20)
    for ax in axes_flat[len(features) :]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out / "features_by_class.png", dpi=150)
    plt.close()
