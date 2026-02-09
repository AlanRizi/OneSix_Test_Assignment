"""Preprocessing pipeline for Waimea Bay wave-height forecasting.

This module provides:
- A class-based preprocessor with fit/transform APIs.
- Time-ordered splitting for train/validation/test.
- A CLI entrypoint to export processed datasets and metadata.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration for preprocessing behavior."""

    date_col: str = "date"
    target_col: str = "wave_height_51201h"
    clip_lower_quantile: float = 0.005
    clip_upper_quantile: float = 0.995


class WaveDataPreprocessor:
    """Preprocesses aligned daily wave/buoy data for modeling.

    Design choices:
    - Date-sorted processing with duplicate-date removal.
    - Feature imputation via forward-fill, then training medians.
    - Outlier clipping using train-set quantile bounds.
    """

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()
        self._validate_config()

        self.feature_columns_: list[str] = []
        self.feature_medians_: dict[str, float] = {}
        self.feature_clip_bounds_: dict[str, tuple[float, float]] = {}
        self.is_fitted_: bool = False

    def _validate_config(self) -> None:
        lower = self.config.clip_lower_quantile
        upper = self.config.clip_upper_quantile
        if not (0.0 <= lower < upper <= 1.0):
            raise ValueError(
                "Invalid clipping quantiles. Expected 0 <= lower < upper <= 1."
            )

    def _coerce_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Normalize schema and dtypes."""

        if self.config.date_col not in frame.columns:
            raise KeyError(
                f"Expected date column '{self.config.date_col}' in input frame."
            )

        df = frame.copy()
        df[self.config.date_col] = pd.to_datetime(
            df[self.config.date_col], errors="coerce"
        )
        df = df.dropna(subset=[self.config.date_col])
        df = df.sort_values(self.config.date_col)
        df = df.drop_duplicates(subset=[self.config.date_col], keep="last")
        df = df.reset_index(drop=True)

        for col in df.columns:
            if col == self.config.date_col:
                continue
            df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    def fit(self, frame: pd.DataFrame) -> "WaveDataPreprocessor":
        """Learn feature medians and clipping bounds from training data."""

        df = self._coerce_frame(frame)
        excluded = {self.config.date_col, self.config.target_col}
        self.feature_columns_ = [c for c in df.columns if c not in excluded]
        if not self.feature_columns_:
            raise ValueError("No feature columns found after excluding date/target.")

        feature_df = df[[self.config.date_col, *self.feature_columns_]].copy()
        feature_df = feature_df.sort_values(self.config.date_col).set_index(
            self.config.date_col
        )

        # Forward-fill preserves causality within each split.
        feature_df = feature_df.ffill()

        medians: dict[str, float] = {}
        for col in self.feature_columns_:
            median = float(feature_df[col].median(skipna=True))
            if np.isnan(median):
                median = 0.0
            medians[col] = median

        feature_df = feature_df.fillna(medians)

        clip_bounds: dict[str, tuple[float, float]] = {}
        for col in self.feature_columns_:
            low = float(feature_df[col].quantile(self.config.clip_lower_quantile))
            high = float(feature_df[col].quantile(self.config.clip_upper_quantile))
            if low > high:
                low, high = high, low
            clip_bounds[col] = (low, high)

        self.feature_medians_ = medians
        self.feature_clip_bounds_ = clip_bounds
        self.is_fitted_ = True
        return self

    def transform(
        self,
        frame: pd.DataFrame,
        include_target: bool = True,
        drop_target_na: bool = False,
    ) -> pd.DataFrame:
        """Apply learned preprocessing state to a new frame."""

        if not self.is_fitted_:
            raise RuntimeError("Preprocessor must be fitted before transform.")

        df = self._coerce_frame(frame)

        # Ensure all fitted feature columns exist.
        for col in self.feature_columns_:
            if col not in df.columns:
                df[col] = np.nan

        ordered_cols = [self.config.date_col, *self.feature_columns_]
        if include_target and self.config.target_col in df.columns:
            ordered_cols.append(self.config.target_col)

        df = df[ordered_cols].copy()
        df = df.sort_values(self.config.date_col).reset_index(drop=True)

        features = df[[self.config.date_col, *self.feature_columns_]].copy()
        features = features.set_index(self.config.date_col)
        features = features.ffill()
        features = features.fillna(self.feature_medians_)

        for col, (low, high) in self.feature_clip_bounds_.items():
            features[col] = features[col].clip(lower=low, upper=high)

        output = features.reset_index()

        if include_target:
            if self.config.target_col in df.columns:
                aligned_target = (
                    df[[self.config.date_col, self.config.target_col]]
                    .set_index(self.config.date_col)
                    .reindex(output[self.config.date_col])
                )
                output[self.config.target_col] = aligned_target[
                    self.config.target_col
                ].values
            else:
                output[self.config.target_col] = np.nan

            if drop_target_na:
                output = output[output[self.config.target_col].notna()].reset_index(
                    drop=True
                )

        return output

    def fit_transform(
        self,
        frame: pd.DataFrame,
        include_target: bool = True,
        drop_target_na: bool = False,
    ) -> pd.DataFrame:
        """Fit and transform in one call."""

        return self.fit(frame).transform(
            frame, include_target=include_target, drop_target_na=drop_target_na
        )

    def to_metadata(self) -> dict[str, Any]:
        """Serialize preprocessing state to a JSON-compatible dictionary."""

        if not self.is_fitted_:
            raise RuntimeError("Preprocessor must be fitted before serialization.")
        return {
            "date_col": self.config.date_col,
            "target_col": self.config.target_col,
            "clip_lower_quantile": self.config.clip_lower_quantile,
            "clip_upper_quantile": self.config.clip_upper_quantile,
            "feature_columns": self.feature_columns_,
            "feature_medians": self.feature_medians_,
            "feature_clip_bounds": {
                col: [low, high]
                for col, (low, high) in self.feature_clip_bounds_.items()
            },
        }

    @classmethod
    def from_metadata(cls, metadata: dict[str, Any]) -> "WaveDataPreprocessor":
        """Recreate a fitted preprocessor from metadata."""

        config = PreprocessingConfig(
            date_col=metadata["date_col"],
            target_col=metadata["target_col"],
            clip_lower_quantile=float(metadata["clip_lower_quantile"]),
            clip_upper_quantile=float(metadata["clip_upper_quantile"]),
        )
        obj = cls(config=config)
        obj.feature_columns_ = list(metadata["feature_columns"])
        obj.feature_medians_ = {
            k: float(v) for k, v in dict(metadata["feature_medians"]).items()
        }
        obj.feature_clip_bounds_ = {
            k: (float(v[0]), float(v[1]))
            for k, v in dict(metadata["feature_clip_bounds"]).items()
        }
        obj.is_fitted_ = True
        return obj


def temporal_split(
    frame: pd.DataFrame,
    date_col: str = "date",
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
) -> dict[str, pd.DataFrame]:
    """Chronologically split a dataframe into train/validation/test."""

    if not (0.0 < train_fraction < 1.0):
        raise ValueError("train_fraction must be between 0 and 1.")
    if not (0.0 <= val_fraction < 1.0):
        raise ValueError("val_fraction must be between 0 and 1.")
    if train_fraction + val_fraction >= 1.0:
        raise ValueError("train_fraction + val_fraction must be less than 1.")

    df = frame.copy()
    if date_col not in df.columns:
        raise KeyError(f"Expected date column '{date_col}'.")
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)

    n_rows = len(df)
    if n_rows < 10:
        raise ValueError("Not enough rows to create robust time-based splits.")

    train_end = int(n_rows * train_fraction)
    val_end = train_end + int(n_rows * val_fraction)

    # Guarantee each split has at least one row.
    train_end = max(1, min(train_end, n_rows - 2))
    val_end = max(train_end + 1, min(val_end, n_rows - 1))

    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = df.iloc[val_end:].reset_index(drop=True)
    return {"train": train_df, "val": val_df, "test": test_df}


def run_preprocessing_pipeline(
    input_path: Path,
    output_dir: Path,
    config: PreprocessingConfig,
    train_fraction: float,
    val_fraction: float,
) -> None:
    """Load raw data, preprocess by split, and write outputs."""

    df = pd.read_csv(input_path, na_values=["NA"])
    splits = temporal_split(
        frame=df,
        date_col=config.date_col,
        train_fraction=train_fraction,
        val_fraction=val_fraction,
    )

    preprocessor = WaveDataPreprocessor(config=config)
    preprocessor.fit(splits["train"])

    processed = {
        split_name: preprocessor.transform(
            split_df, include_target=True, drop_target_na=True
        )
        for split_name, split_df in splits.items()
    }
    processed["full"] = preprocessor.transform(df, include_target=True, drop_target_na=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_df in processed.items():
        output_path = output_dir / f"{split_name}_preprocessed.csv"
        split_df.to_csv(output_path, index=False)

    metadata = preprocessor.to_metadata()
    metadata["input_path"] = str(input_path)
    metadata["row_counts"] = {name: len(part) for name, part in processed.items()}
    metadata["split_fractions"] = {
        "train_fraction": train_fraction,
        "val_fraction": val_fraction,
        "test_fraction": 1.0 - train_fraction - val_fraction,
    }

    metadata_path = output_dir / "preprocessing_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))

    print("Preprocessing complete.")
    print(f"Input file : {input_path}")
    print(f"Output dir : {output_dir}")
    for name, part in processed.items():
        min_date = part[config.date_col].min() if len(part) else None
        max_date = part[config.date_col].max() if len(part) else None
        print(f"{name:>5}: rows={len(part):4d}, date_range={min_date} -> {max_date}")
    print(f"Metadata   : {metadata_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build command-line parser."""

    parser = argparse.ArgumentParser(
        description="Preprocess wide buoy data for Waimea wave forecasting."
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=Path("data/wide.csv"),
        help="Path to input wide CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/preprocessing"),
        help="Directory where preprocessed files and metadata will be written.",
    )
    parser.add_argument(
        "--date-col",
        type=str,
        default="date",
        help="Date column name.",
    )
    parser.add_argument(
        "--target-col",
        type=str,
        default="wave_height_51201h",
        help="Target column name.",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.7,
        help="Fraction of rows used for training (chronological split).",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.15,
        help="Fraction of rows used for validation (chronological split).",
    )
    parser.add_argument(
        "--clip-lower-quantile",
        type=float,
        default=0.005,
        help="Lower quantile for feature clipping.",
    )
    parser.add_argument(
        "--clip-upper-quantile",
        type=float,
        default=0.995,
        help="Upper quantile for feature clipping.",
    )
    return parser


def main() -> None:
    """Run CLI preprocessing."""

    parser = build_arg_parser()
    args = parser.parse_args()

    config = PreprocessingConfig(
        date_col=args.date_col,
        target_col=args.target_col,
        clip_lower_quantile=args.clip_lower_quantile,
        clip_upper_quantile=args.clip_upper_quantile,
    )
    run_preprocessing_pipeline(
        input_path=args.input_path,
        output_dir=args.output_dir,
        config=config,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
    )


if __name__ == "__main__":
    main()
