"""Dataset ingestion with explicit error handling and logging."""

from __future__ import annotations

import logging
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)


def load_spotify_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load the raw Spotify audio-features CSV from disk."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset at {path} is empty.")

    logger.info("Loaded %d rows and %d columns from %s", df.shape[0], df.shape[1], path)
    return df
