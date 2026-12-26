"""Reusable data-cleaning pipeline for Spotify tracks popularity classification."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class CleaningReport:
    """Track row counts across each cleaning step for reporting."""

    initial_rows: int
    after_dropna: int
    after_id_dedupe: int
    after_name_artist_dedupe: int


class SpotifyCleaner:
    """Clean Spotify tracks and prevent duplicate leakage before splitting."""

    def __init__(
        self,
        features: list[str],
        target_col: str = "popularity_class",
        popularity_col: str = "popularity",
        popularity_threshold: float = 50.0,
        id_col: str = "track_id",
        dedupe_cols: list[str] | None = None,
    ) -> None:
        self.features = features
        self.target_col = target_col
        self.popularity_col = popularity_col
        self.popularity_threshold = popularity_threshold
        self.id_col = id_col
        self.dedupe_cols = dedupe_cols or ["track_name", "artist_name"]

    def clean(self, df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
        """Drop missing values, deduplicate tracks, and create binary popularity target."""
        if df.empty:
            raise ValueError("Input DataFrame is empty.")

        required = set(
            self.features + [self.popularity_col, self.id_col] + self.dedupe_cols
        )
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        initial_rows = len(df)
        work = df.dropna(subset=list(required)).copy()
        after_dropna = len(work)

        work = work.drop_duplicates(subset=[self.id_col], keep="first")
        after_id_dedupe = len(work)

        work = work.drop_duplicates(subset=self.dedupe_cols, keep="first")
        after_name_artist_dedupe = len(work)

        work[self.target_col] = (
            work[self.popularity_col] >= self.popularity_threshold
        ).map({True: "high_popularity", False: "low_popularity"})

        report = CleaningReport(
            initial_rows=initial_rows,
            after_dropna=after_dropna,
            after_id_dedupe=after_id_dedupe,
            after_name_artist_dedupe=after_name_artist_dedupe,
        )
        logger.info("Cleaning summary: %s", report)
        return work.reset_index(drop=True), report
