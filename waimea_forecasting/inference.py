"""Inference pipeline for Waimea Bay wave-height forecasting.

This module is inference-only:
- Loads a trained model artifact.
- Runs predictions on input feature data.
- Optionally evaluates predictions if actual target values are present.
- Saves prediction outputs and an inference-period plot.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class InferenceConfig:
    """Inference configuration loaded from artifact or CLI."""

    date_col: str = "date"
    target_col: str = "wave_height_51201h"
    threshold_m: float = 3.0


class WavePredictor:
    """Class-based inference wrapper for trained wave-height models."""

    def __init__(self, model_artifact_path: Path) -> None:
        self.model_artifact_path = model_artifact_path
        self.model_: Any | None = None
        self.model_name_: str | None = None
        self.feature_columns_: list[str] = []
        self.config_: InferenceConfig | None = None
        self._load_artifact()

    def _load_artifact(self) -> None:
        if not self.model_artifact_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {self.model_artifact_path}")

        payload = joblib.load(self.model_artifact_path)
        if "model" not in payload or "feature_columns" not in payload:
            raise ValueError(
                "Invalid artifact payload: expected keys 'model' and 'feature_columns'."
            )

        self.model_ = payload["model"]
        self.model_name_ = payload.get("model_name", "unknown_model")
        self.feature_columns_ = list(payload["feature_columns"])
        self.config_ = InferenceConfig(
            date_col=payload.get("date_col", "date"),
            target_col=payload.get("target_col", "wave_height_51201h"),
            threshold_m=float(payload.get("threshold_m", 3.0)),
        )

    def _assert_ready(self) -> None:
        if self.model_ is None or self.config_ is None:
            raise RuntimeError("Predictor is not loaded correctly.")

    def _prepare_input(self, frame: pd.DataFrame) -> pd.DataFrame:
        self._assert_ready()
        cfg = self.config_
        assert cfg is not None

        if cfg.date_col not in frame.columns:
            raise KeyError(f"Missing date column '{cfg.date_col}' in input data.")

        df = frame.copy()
        df[cfg.date_col] = pd.to_datetime(df[cfg.date_col], errors="coerce")
        df = df.dropna(subset=[cfg.date_col]).sort_values(cfg.date_col).reset_index(
            drop=True
        )

        missing_features = [c for c in self.feature_columns_ if c not in df.columns]
        if missing_features:
            raise KeyError(
                "Input data is missing required feature columns:\n- "
                + "\n- ".join(missing_features)
            )
        return df

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Run inference on a dataframe with required feature columns."""

        self._assert_ready()
        cfg = self.config_
        assert cfg is not None
        assert self.model_ is not None

        df = self._prepare_input(frame)
        x = df[self.feature_columns_]
        preds = self.model_.predict(x)

        out = pd.DataFrame(
            {
                cfg.date_col: df[cfg.date_col],
                "prediction": preds,
            }
        )
        if cfg.target_col in df.columns:
            out["actual"] = df[cfg.target_col].values
        return out

    def evaluate_predictions(self, prediction_df: pd.DataFrame) -> dict[str, float] | None:
        """Compute regression and event metrics if actuals are present."""

        self._assert_ready()
        cfg = self.config_
        assert cfg is not None

        if "actual" not in prediction_df.columns:
            return None

        eval_df = prediction_df.dropna(subset=["actual"]).copy()
        if eval_df.empty:
            return None

        y_true = eval_df["actual"].to_numpy()
        y_pred = eval_df["prediction"].to_numpy()

        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        mape = float(mean_absolute_percentage_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))

        true_event = y_true >= cfg.threshold_m
        pred_event = y_pred >= cfg.threshold_m
        tp = int(np.sum(true_event & pred_event))
        fp = int(np.sum(~true_event & pred_event))
        tn = int(np.sum(~true_event & ~pred_event))
        fn = int(np.sum(true_event & ~pred_event))
        accuracy = float((tp + tn) / max(tp + tn + fp + fn, 1))
        precision = float(tp / max(tp + fp, 1))
        recall = float(tp / max(tp + fn, 1))
        f1 = float(2 * precision * recall / max(precision + recall, 1e-12))

        return {
            "rmse": rmse,
            "mae": mae,
            "mape": mape,
            "r2": r2,
            "event_threshold_m": float(cfg.threshold_m),
            "event_accuracy": accuracy,
            "event_precision": precision,
            "event_recall": recall,
            "event_f1": f1,
        }

    def plot_predictions(
        self,
        prediction_df: pd.DataFrame,
        output_path: Path,
        metrics: dict[str, float] | None = None,
    ) -> None:
        """Save inference-period prediction plot."""

        self._assert_ready()
        cfg = self.config_
        assert cfg is not None

        fig, ax = plt.subplots(figsize=(13, 5))
        ax.plot(
            prediction_df[cfg.date_col],
            prediction_df["prediction"],
            color="#e34a33",
            linewidth=1.8,
            label="Prediction",
        )

        if "actual" in prediction_df.columns and prediction_df["actual"].notna().any():
            ax.plot(
                prediction_df[cfg.date_col],
                prediction_df["actual"],
                color="#08519c",
                linewidth=1.4,
                label="Actual",
            )

        ax.axhline(
            cfg.threshold_m,
            color="crimson",
            linestyle="--",
            linewidth=1.2,
            label=f"{cfg.threshold_m:.1f}m threshold",
        )

        start_date = prediction_df[cfg.date_col].min()
        end_date = prediction_df[cfg.date_col].max()
        ax.axvspan(start_date, end_date, color="#fee8c8", alpha=0.35)

        ax.set_title(f"Inference Period Prediction ({self.model_name_})")
        ax.set_xlabel("Date")
        ax.set_ylabel("Wave height (m)")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left")

        if metrics is not None:
            text = (
                f"RMSE: {metrics['rmse']:.3f}\n"
                f"MAE : {metrics['mae']:.3f}\n"
                f"MAPE: {100 * metrics['mape']:.2f}%\n"
                f"R2  : {metrics['r2']:.3f}"
            )
            ax.text(
                0.99,
                0.02,
                text,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=10,
                bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
            )

        fig.tight_layout()
        fig.savefig(output_path, dpi=160)
        plt.close(fig)

    def save_outputs(
        self,
        prediction_df: pd.DataFrame,
        output_dir: Path,
        metrics: dict[str, float] | None = None,
    ) -> None:
        """Persist inference predictions, optional metrics, and plot."""

        self._assert_ready()
        cfg = self.config_
        assert cfg is not None

        output_dir.mkdir(parents=True, exist_ok=True)
        csv_dir = output_dir / "csvs" / "inference"
        plots_dir = output_dir / "plots" / "inference"
        metrics_dir = output_dir / "metrics" / "inference"
        csv_dir.mkdir(parents=True, exist_ok=True)
        plots_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir.mkdir(parents=True, exist_ok=True)

        pred_path = csv_dir / "inference_predictions.csv"
        prediction_df.to_csv(pred_path, index=False)

        metric_path = metrics_dir / "inference_metrics.json"
        if metrics is None:
            metric_path.write_text(
                json.dumps(
                    {"message": "Actual target not available. Metrics not computed."},
                    indent=2,
                )
            )
        else:
            metric_path.write_text(json.dumps(metrics, indent=2))

        plot_path = plots_dir / "inference_prediction_period.png"
        self.plot_predictions(prediction_df, output_path=plot_path, metrics=metrics)

        print("Inference complete.")
        print(f"Model       : {self.model_artifact_path}")
        print(f"Predictions : {pred_path}")
        print(f"Metrics     : {metric_path}")
        print(f"Plot        : {plot_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for inference."""

    parser = argparse.ArgumentParser(
        description="Run inference using a trained Waimea forecasting model."
    )
    repo_root = Path(__file__).resolve().parent.parent
    parser.add_argument(
        "--model-artifact",
        type=Path,
        default=repo_root / "outputs" / "bestmodel" / "best_model.joblib",
        help="Path to trained model artifact (.joblib).",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=repo_root / "outputs" / "feature_engineering" / "test_featured.csv",
        help="Input CSV with date + required feature columns.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "outputs",
        help="Directory to save inference outputs.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    predictor = WavePredictor(model_artifact_path=args.model_artifact)
    input_df = pd.read_csv(args.input_csv)
    pred_df = predictor.predict_frame(input_df)
    metrics = predictor.evaluate_predictions(pred_df)
    predictor.save_outputs(prediction_df=pred_df, output_dir=args.output_dir, metrics=metrics)


if __name__ == "__main__":
    main()
