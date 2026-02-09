"""Feature engineering pipeline for Waimea Bay wave-height forecasting.

Creates:
- Lag features (e.g., 1/2/3/7/14 days).
- Rolling window statistics (mean/std/max over 3/7/14 days).
- Calendar features (month, day_of_year, season flags).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    """Configuration for feature-generation behavior."""

    date_col: str = "date"
    target_col: str = "wave_height_51201h"
    lag_days: tuple[int, ...] = (1, 2, 3, 7, 14)
    rolling_windows: tuple[int, ...] = (3, 7, 14)
    lag_source_cols: tuple[str, ...] = (
        "wave_height_51201h",
        "wave_height_51000h",
        "wave_height_51101h",
        "wave_height_46402t",
    )
    drop_rows_with_na_features: bool = True


class WaveFeatureEngineer:
    """Feature generator for daily wave and buoy series."""

    def __init__(self, config: FeatureEngineeringConfig | None = None) -> None:
        self.config = config or FeatureEngineeringConfig()
        self._validate_config()

        self.source_columns_: list[str] = []
        self.generated_feature_columns_: list[str] = []
        self.is_fitted_: bool = False

    def _validate_config(self) -> None:
        if not self.config.lag_days:
            raise ValueError("lag_days cannot be empty.")
        if not self.config.rolling_windows:
            raise ValueError("rolling_windows cannot be empty.")
        if any(x <= 0 for x in self.config.lag_days):
            raise ValueError("All lag_days values must be positive.")
        if any(x <= 0 for x in self.config.rolling_windows):
            raise ValueError("All rolling_windows values must be positive.")

    def _coerce_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Normalize schema and ordering."""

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
        return df

    def fit(self, frame: pd.DataFrame) -> "WaveFeatureEngineer":
        """Resolve available source columns and define output features."""

        df = self._coerce_frame(frame)
        self.source_columns_ = [c for c in self.config.lag_source_cols if c in df.columns]
        if not self.source_columns_:
            raise ValueError(
                "None of lag_source_cols are present in input frame. "
                f"Requested={self.config.lag_source_cols}"
            )

        generated: list[str] = []
        for col in self.source_columns_:
            for lag in self.config.lag_days:
                generated.append(f"{col}_lag_{lag}d")
            for window in self.config.rolling_windows:
                generated.append(f"{col}_roll_mean_{window}d")
                generated.append(f"{col}_roll_std_{window}d")
                generated.append(f"{col}_roll_max_{window}d")

        generated.extend(
            [
                "month",
                "day_of_year",
                "is_winter",
                "is_spring",
                "is_summer",
                "is_fall",
            ]
        )

        self.generated_feature_columns_ = generated
        self.is_fitted_ = True
        return self

    def transform(
        self,
        frame: pd.DataFrame,
        drop_rows_with_na_features: bool | None = None,
    ) -> pd.DataFrame:
        """Generate engineered features for input dataframe."""

        if not self.is_fitted_:
            raise RuntimeError("Feature engineer must be fitted before transform.")

        drop_na_rows = (
            self.config.drop_rows_with_na_features
            if drop_rows_with_na_features is None
            else drop_rows_with_na_features
        )

        df = self._coerce_frame(frame)
        output = df.copy()

        # Use only historical values for lags/rolling.
        lag_base = output[self.source_columns_].copy()
        lag_base = lag_base.ffill()

        for col in self.source_columns_:
            for lag in self.config.lag_days:
                output[f"{col}_lag_{lag}d"] = lag_base[col].shift(lag)

            shifted = lag_base[col].shift(1)
            for window in self.config.rolling_windows:
                rolling_obj = shifted.rolling(window=window, min_periods=window)
                output[f"{col}_roll_mean_{window}d"] = rolling_obj.mean()
                output[f"{col}_roll_std_{window}d"] = rolling_obj.std()
                output[f"{col}_roll_max_{window}d"] = rolling_obj.max()

        month = output[self.config.date_col].dt.month
        output["month"] = month
        output["day_of_year"] = output[self.config.date_col].dt.dayofyear
        output["is_winter"] = month.isin([12, 1, 2]).astype(int)
        output["is_spring"] = month.isin([3, 4, 5]).astype(int)
        output["is_summer"] = month.isin([6, 7, 8]).astype(int)
        output["is_fall"] = month.isin([9, 10, 11]).astype(int)

        if drop_na_rows:
            output = output.dropna(subset=self.generated_feature_columns_).reset_index(
                drop=True
            )

        return output

    def fit_transform(
        self,
        frame: pd.DataFrame,
        drop_rows_with_na_features: bool | None = None,
    ) -> pd.DataFrame:
        """Fit and transform in one call."""

        return self.fit(frame).transform(
            frame, drop_rows_with_na_features=drop_rows_with_na_features
        )

    def to_metadata(self) -> dict[str, Any]:
        """Serialize feature-engineering state to JSON-compatible dictionary."""

        if not self.is_fitted_:
            raise RuntimeError("Feature engineer must be fitted before serialization.")

        return {
            "date_col": self.config.date_col,
            "target_col": self.config.target_col,
            "lag_days": list(self.config.lag_days),
            "rolling_windows": list(self.config.rolling_windows),
            "requested_lag_source_cols": list(self.config.lag_source_cols),
            "resolved_lag_source_cols": self.source_columns_,
            "drop_rows_with_na_features": self.config.drop_rows_with_na_features,
            "generated_feature_columns": self.generated_feature_columns_,
        }


def _read_split_csv(path: Path, date_col: str) -> pd.DataFrame:
    """Read split CSV and parse date column."""

    return pd.read_csv(path, parse_dates=[date_col]).sort_values(date_col).reset_index(
        drop=True
    )


def _subset_by_dates(
    full_featured: pd.DataFrame,
    split_df: pd.DataFrame,
    date_col: str,
) -> pd.DataFrame:
    """Align full featured data to a split's exact date set."""

    split_dates = set(pd.to_datetime(split_df[date_col]).dt.normalize())
    out = full_featured[
        pd.to_datetime(full_featured[date_col]).dt.normalize().isin(split_dates)
    ].copy()
    out = out.sort_values(date_col).reset_index(drop=True)
    return out


def run_feature_pipeline(
    preprocessed_dir: Path,
    output_dir: Path,
    config: FeatureEngineeringConfig,
) -> None:
    """Build features from preprocessed files and save outputs."""

    required_files = {
        "train": preprocessed_dir / "train_preprocessed.csv",
        "val": preprocessed_dir / "val_preprocessed.csv",
        "test": preprocessed_dir / "test_preprocessed.csv",
        "full": preprocessed_dir / "full_preprocessed.csv",
    }
    missing = [str(path) for path in required_files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing preprocessed input files:\n- " + "\n- ".join(missing)
        )

    splits_raw = {
        name: _read_split_csv(path, config.date_col)
        for name, path in required_files.items()
    }

    engineer = WaveFeatureEngineer(config=config)
    engineer.fit(splits_raw["full"])

    # Build on full timeline to preserve historical continuity at split boundaries.
    full_featured = engineer.transform(
        splits_raw["full"], drop_rows_with_na_features=False
    )

    split_featured: dict[str, pd.DataFrame] = {}
    for name in ("train", "val", "test"):
        part = _subset_by_dates(
            full_featured=full_featured,
            split_df=splits_raw[name],
            date_col=config.date_col,
        )
        if config.target_col in part.columns:
            part = part[part[config.target_col].notna()].copy()

        if config.drop_rows_with_na_features:
            part = part.dropna(subset=engineer.generated_feature_columns_).copy()

        part = part.sort_values(config.date_col).reset_index(drop=True)
        split_featured[name] = part

    output_dir.mkdir(parents=True, exist_ok=True)
    full_out_path = output_dir / "full_featured.csv"
    full_featured.to_csv(full_out_path, index=False)

    out_paths = {"full": full_out_path}
    for name, part in split_featured.items():
        out_path = output_dir / f"{name}_featured.csv"
        part.to_csv(out_path, index=False)
        out_paths[name] = out_path

    metadata = engineer.to_metadata()
    metadata["input_dir"] = str(preprocessed_dir)
    metadata["output_dir"] = str(output_dir)
    metadata["row_counts"] = {
        "full": len(full_featured),
        **{name: len(df) for name, df in split_featured.items()},
    }
    metadata["files"] = {k: str(v) for k, v in out_paths.items()}
    metadata_path = output_dir / "feature_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))

    print("Feature engineering complete.")
    print(f"Input dir : {preprocessed_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Lag sources: {engineer.source_columns_}")
    print(f"Generated features: {len(engineer.generated_feature_columns_)}")
    for name, df in {"full": full_featured, **split_featured}.items():
        dmin = df[config.date_col].min() if len(df) else None
        dmax = df[config.date_col].max() if len(df) else None
        print(f"{name:>5}: rows={len(df):4d}, date_range={dmin} -> {dmax}")
    print(f"Metadata : {metadata_path}")


def _parse_int_tuple(value: str) -> tuple[int, ...]:
    """Parse comma-separated integers into a tuple."""

    parts = [x.strip() for x in value.split(",") if x.strip()]
    if not parts:
        raise ValueError("Expected at least one integer value.")
    return tuple(int(x) for x in parts)


def _parse_str_tuple(value: str) -> tuple[str, ...]:
    """Parse comma-separated strings into a tuple."""

    parts = [x.strip() for x in value.split(",") if x.strip()]
    if not parts:
        raise ValueError("Expected at least one non-empty string.")
    return tuple(parts)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build command-line parser."""

    parser = argparse.ArgumentParser(
        description="Create lag/rolling/calendar features for Waimea forecasting."
    )
    parser.add_argument(
        "--preprocessed-dir",
        type=Path,
        default=Path("outputs/preprocessing"),
        help="Directory with *_preprocessed.csv files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/feature_engineering"),
        help="Directory where featured CSVs and metadata will be written.",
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
        "--lag-days",
        type=str,
        default="1,2,3,7,14",
        help="Comma-separated lag days.",
    )
    parser.add_argument(
        "--rolling-windows",
        type=str,
        default="3,7,14",
        help="Comma-separated rolling window sizes.",
    )
    parser.add_argument(
        "--lag-source-cols",
        type=str,
        default="wave_height_51201h,wave_height_51000h,wave_height_51101h,wave_height_46402t",
        help="Comma-separated source columns for lag/rolling features.",
    )
    parser.add_argument(
        "--keep-na-feature-rows",
        action="store_true",
        help="Keep rows even when engineered features contain NA values.",
    )
    return parser


def main() -> None:
    """CLI entrypoint."""

    parser = build_arg_parser()
    args = parser.parse_args()

    config = FeatureEngineeringConfig(
        date_col=args.date_col,
        target_col=args.target_col,
        lag_days=_parse_int_tuple(args.lag_days),
        rolling_windows=_parse_int_tuple(args.rolling_windows),
        lag_source_cols=_parse_str_tuple(args.lag_source_cols),
        drop_rows_with_na_features=not args.keep_na_feature_rows,
    )
    run_feature_pipeline(
        preprocessed_dir=args.preprocessed_dir,
        output_dir=args.output_dir,
        config=config,
    )


if __name__ == "__main__":
    main()
