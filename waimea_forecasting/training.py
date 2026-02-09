"""Train and compare multiple models for Waimea wave-height forecasting.

Models:
- XGBoost Regressor
- LightGBM Regressor
- Linear Regression

Outputs saved to the model-training folder:
- Per-model artifacts and prediction CSVs.
- Comparison metrics in JSON/CSV.
- Side-by-side plots:
  1) Test-period predictions for each model.
  2) Training/validation loss curves for each model.
  3) Bar-chart metric comparison across models.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from xgboost import XGBRegressor

# Ensure script can run headlessly.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class TrainConfig:
    """Training and evaluation configuration."""

    date_col: str = "date"
    target_col: str = "wave_height_51201h"
    threshold_m: float = 3.0
    random_state: int = 42
    n_estimators: int = 1200
    learning_rate: float = 0.03
    max_depth: int = 4
    subsample: float = 0.85
    colsample_bytree: float = 0.85
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 80


class MultiModelWaveTrainer:
    """End-to-end multi-model trainer for the featured wave dataset."""

    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        self.feature_columns_: list[str] = []
        self.results_: dict[str, dict[str, Any]] = {}
        self.best_model_name_: str | None = None

    def _read_split(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(f"Missing required input file: {path}")
        df = pd.read_csv(path, parse_dates=[self.config.date_col])
        if self.config.target_col not in df.columns:
            raise KeyError(
                f"Target column '{self.config.target_col}' missing in {path}"
            )
        return df.sort_values(self.config.date_col).reset_index(drop=True)

    def load_featured_data(self, featured_dir: Path) -> dict[str, pd.DataFrame]:
        """Load train/validation/test featured datasets."""

        paths = {
            "train": featured_dir / "train_featured.csv",
            "val": featured_dir / "val_featured.csv",
            "test": featured_dir / "test_featured.csv",
        }
        return {name: self._read_split(path) for name, path in paths.items()}

    def _split_xy(
        self, df: pd.DataFrame, feature_columns: list[str]
    ) -> tuple[pd.DataFrame, pd.Series]:
        x = df[feature_columns].copy()
        y = df[self.config.target_col].copy()
        return x, y

    def _compute_regression_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> dict[str, float]:
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        mape = float(mean_absolute_percentage_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))
        return {"rmse": rmse, "mae": mae, "mape": mape, "r2": r2}

    def _compute_event_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> dict[str, float]:
        threshold = self.config.threshold_m
        true_event = y_true >= threshold
        pred_event = y_pred >= threshold

        tp = int(np.sum(true_event & pred_event))
        fp = int(np.sum(~true_event & pred_event))
        tn = int(np.sum(~true_event & ~pred_event))
        fn = int(np.sum(true_event & ~pred_event))

        accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        return {
            "event_threshold_m": float(threshold),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }

    def _fit_xgboost(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> tuple[Any, dict[str, list[float]]]:
        model = XGBRegressor(
            n_estimators=self.config.n_estimators,
            learning_rate=self.config.learning_rate,
            max_depth=self.config.max_depth,
            subsample=self.config.subsample,
            colsample_bytree=self.config.colsample_bytree,
            reg_alpha=self.config.reg_alpha,
            reg_lambda=self.config.reg_lambda,
            random_state=self.config.random_state,
            objective="reg:squarederror",
            tree_method="hist",
            eval_metric="rmse",
            early_stopping_rounds=self.config.early_stopping_rounds,
            n_jobs=-1,
        )
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_train, y_train), (x_val, y_val)],
            verbose=False,
        )

        evals = model.evals_result()
        curves = {
            "train": list(evals["validation_0"]["rmse"]),
            "val": list(evals["validation_1"]["rmse"]),
        }
        return model, curves

    def _fit_lightgbm(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> tuple[Any, dict[str, list[float]]]:
        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=self.config.n_estimators,
            learning_rate=self.config.learning_rate,
            max_depth=self.config.max_depth,
            subsample=self.config.subsample,
            colsample_bytree=self.config.colsample_bytree,
            reg_alpha=self.config.reg_alpha,
            reg_lambda=self.config.reg_lambda,
            random_state=self.config.random_state,
            n_jobs=-1,
            verbosity=-1,
        )

        model.fit(
            x_train,
            y_train,
            eval_set=[(x_train, y_train), (x_val, y_val)],
            eval_names=["train", "val"],
            eval_metric="rmse",
            callbacks=[
                lgb.early_stopping(
                    stopping_rounds=self.config.early_stopping_rounds,
                    verbose=False,
                ),
                lgb.log_evaluation(period=0),
            ],
        )

        evals = model.evals_result_
        curves = {
            "train": list(evals["train"]["rmse"]),
            "val": list(evals["val"]["rmse"]),
        }
        return model, curves

    def _fit_linear_regression(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        _: pd.DataFrame,
        __: pd.Series,
    ) -> tuple[Any, dict[str, list[float]]]:
        model = LinearRegression(n_jobs=-1)
        model.fit(x_train, y_train)
        # Linear regression has no iterative loss curve in this API.
        return model, {"train": [], "val": []}

    def train_all_models(self, splits: dict[str, pd.DataFrame]) -> dict[str, dict[str, Any]]:
        """Train all configured models and collect metrics/predictions."""

        train_df = splits["train"]
        val_df = splits["val"]
        test_df = splits["test"]

        self.feature_columns_ = [
            c
            for c in train_df.columns
            if c not in [self.config.date_col, self.config.target_col]
        ]

        x_train, y_train = self._split_xy(train_df, self.feature_columns_)
        x_val, y_val = self._split_xy(val_df, self.feature_columns_)
        x_test, y_test = self._split_xy(test_df, self.feature_columns_)

        fitters = {
            "xgboost": self._fit_xgboost,
            "lightgbm": self._fit_lightgbm,
            "linear_regression": self._fit_linear_regression,
        }

        results: dict[str, dict[str, Any]] = {}
        for model_name, fit_fn in fitters.items():
            model, curves = fit_fn(x_train, y_train, x_val, y_val)
            val_pred = model.predict(x_val)
            test_pred = model.predict(x_test)

            val_metrics = self._compute_regression_metrics(y_val.to_numpy(), val_pred)
            test_metrics = self._compute_regression_metrics(y_test.to_numpy(), test_pred)
            event_metrics = self._compute_event_metrics(y_test.to_numpy(), test_pred)

            # Unified best-iteration handling where available.
            best_iteration = None
            for attr in ("best_iteration", "best_iteration_"):
                if hasattr(model, attr):
                    raw = getattr(model, attr)
                    if raw is not None:
                        best_iteration = int(raw)
                        break

            best_val_rmse = None
            if curves["val"]:
                best_val_rmse = float(np.min(curves["val"]))

            results[model_name] = {
                "model": model,
                "curves": curves,
                "best_iteration": best_iteration,
                "best_validation_rmse_from_curve": best_val_rmse,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "test_event_metrics": event_metrics,
                "val_predictions": pd.DataFrame(
                    {
                        self.config.date_col: val_df[self.config.date_col],
                        "actual": y_val.to_numpy(),
                        "prediction": val_pred,
                    }
                ),
                "test_predictions": pd.DataFrame(
                    {
                        self.config.date_col: test_df[self.config.date_col],
                        "actual": y_test.to_numpy(),
                        "prediction": test_pred,
                    }
                ),
            }

        self.results_ = results

        # Choose best model by validation RMSE.
        rmse_rank = sorted(
            [(name, payload["val_metrics"]["rmse"]) for name, payload in results.items()],
            key=lambda x: x[1],
        )
        self.best_model_name_ = rmse_rank[0][0]
        return results

    def _plot_test_period_side_by_side(
        self,
        output_path: Path,
    ) -> None:
        """Side-by-side test-period prediction plot for all models."""

        if not self.results_:
            raise RuntimeError("No model results available. Train models first.")

        model_order = ["xgboost", "lightgbm", "linear_regression"]
        fig, axes = plt.subplots(1, 3, figsize=(21, 5), sharey=True)
        threshold = self.config.threshold_m

        for ax, model_name in zip(axes, model_order):
            payload = self.results_[model_name]
            pred_df = payload["test_predictions"]
            metrics = payload["test_metrics"]

            ax.plot(
                pred_df[self.config.date_col],
                pred_df["actual"],
                label="Actual",
                color="#08519c",
                linewidth=1.6,
            )
            ax.plot(
                pred_df[self.config.date_col],
                pred_df["prediction"],
                label="Prediction",
                color="#e34a33",
                linewidth=1.6,
            )
            ax.axhline(
                threshold,
                color="crimson",
                linestyle="--",
                linewidth=1.2,
                label=f"{threshold:.1f}m threshold",
            )
            ax.set_title(model_name.replace("_", " ").title())
            ax.set_xlabel("Test / Prediction period")
            ax.grid(alpha=0.25)

            text = (
                f"RMSE: {metrics['rmse']:.3f}\n"
                f"MAE : {metrics['mae']:.3f}\n"
                f"R2  : {metrics['r2']:.3f}"
            )
            ax.text(
                0.98,
                0.02,
                text,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=10,
                bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
            )

        axes[0].set_ylabel("Wave height (m)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
        fig.suptitle("Test/Prediction Period: Actual vs Predicted (All Models)", y=1.08)
        fig.tight_layout()
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        plt.close(fig)

    def _plot_loss_curves_side_by_side(self, output_path: Path) -> None:
        """Side-by-side training/validation loss plot for all models."""

        if not self.results_:
            raise RuntimeError("No model results available. Train models first.")

        model_order = ["xgboost", "lightgbm", "linear_regression"]
        fig, axes = plt.subplots(1, 3, figsize=(21, 5))

        for ax, model_name in zip(axes, model_order):
            payload = self.results_[model_name]
            curves = payload["curves"]

            if curves["train"] and curves["val"]:
                train_curve = np.array(curves["train"], dtype=float)
                val_curve = np.array(curves["val"], dtype=float)
                rounds = np.arange(1, len(train_curve) + 1)

                best_idx = int(np.argmin(val_curve))
                best_val = float(val_curve[best_idx])

                ax.plot(rounds, train_curve, label="Train RMSE", linewidth=1.6)
                ax.plot(rounds, val_curve, label="Val RMSE", linewidth=1.6)
                ax.scatter(
                    best_idx + 1,
                    best_val,
                    color="crimson",
                    s=35,
                    zorder=4,
                    label=f"Best val RMSE={best_val:.3f}",
                )
                ax.set_xlabel("Iteration")
                ax.set_ylabel("RMSE")
                ax.grid(alpha=0.25)
                ax.legend(loc="upper right")
                ax.set_title(model_name.replace("_", " ").title())
            else:
                # Linear regression has no iterative loss curve.
                metrics = payload["val_metrics"]
                ax.axis("off")
                ax.text(
                    0.5,
                    0.6,
                    "Linear Regression\nhas no iterative\nloss curve.",
                    ha="center",
                    va="center",
                    fontsize=12,
                )
                ax.text(
                    0.5,
                    0.35,
                    f"Val RMSE: {metrics['rmse']:.3f}\nVal MAE: {metrics['mae']:.3f}",
                    ha="center",
                    va="center",
                    fontsize=11,
                )

        fig.suptitle("Model Loss Comparison (Train/Validation)", y=1.04)
        fig.tight_layout()
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        plt.close(fig)

    def _plot_metric_bars(self, output_path: Path) -> None:
        """Bar chart comparison across models using validation/test RMSE and MAE."""

        if not self.results_:
            raise RuntimeError("No model results available. Train models first.")

        model_order = ["xgboost", "lightgbm", "linear_regression"]
        val_rmse = [self.results_[m]["val_metrics"]["rmse"] for m in model_order]
        test_rmse = [self.results_[m]["test_metrics"]["rmse"] for m in model_order]
        val_mae = [self.results_[m]["val_metrics"]["mae"] for m in model_order]
        test_mae = [self.results_[m]["test_metrics"]["mae"] for m in model_order]

        x = np.arange(len(model_order))
        width = 0.2

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(x - 1.5 * width, val_rmse, width=width, label="Val RMSE")
        ax.bar(x - 0.5 * width, test_rmse, width=width, label="Test RMSE")
        ax.bar(x + 0.5 * width, val_mae, width=width, label="Val MAE")
        ax.bar(x + 1.5 * width, test_mae, width=width, label="Test MAE")

        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("_", " ").title() for m in model_order], rotation=0)
        ax.set_ylabel("Error (lower is better)")
        ax.set_title("Validation/Test Error Comparison by Model")
        ax.legend(loc="upper right")
        ax.grid(axis="y", alpha=0.25)

        # Annotate test RMSE on bars for quick scan.
        for idx, value in enumerate(test_rmse):
            ax.text(
                x[idx] - 0.5 * width,
                value + 0.005,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        fig.tight_layout()
        fig.savefig(output_path, dpi=160)
        plt.close(fig)

    def save_outputs(
        self,
        output_dir: Path,
        splits: dict[str, pd.DataFrame],
    ) -> None:
        """Persist models, predictions, metrics, and comparison plots."""

        if not self.results_ or self.best_model_name_ is None:
            raise RuntimeError("No results to save. Run train_all_models() first.")

        output_dir.mkdir(parents=True, exist_ok=True)
        models_dir = output_dir / "bestmodel"
        csv_dir = output_dir / "csvs" / "training"
        plots_dir = output_dir / "plots" / "training"
        metrics_dir = output_dir / "metrics" / "training"
        models_dir.mkdir(parents=True, exist_ok=True)
        csv_dir.mkdir(parents=True, exist_ok=True)
        plots_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir.mkdir(parents=True, exist_ok=True)

        comparison_rows: list[dict[str, Any]] = []
        for model_name, payload in self.results_.items():
            model_artifact_path = models_dir / f"{model_name}_model.joblib"
            joblib.dump(
                {
                    "model_name": model_name,
                    "model": payload["model"],
                    "feature_columns": self.feature_columns_,
                    "date_col": self.config.date_col,
                    "target_col": self.config.target_col,
                    "threshold_m": self.config.threshold_m,
                },
                model_artifact_path,
            )

            payload["val_predictions"].to_csv(
                csv_dir / f"{model_name}_val_predictions.csv", index=False
            )
            payload["test_predictions"].to_csv(
                csv_dir / f"{model_name}_test_predictions.csv", index=False
            )

            comparison_rows.append(
                {
                    "model": model_name,
                    "val_rmse": payload["val_metrics"]["rmse"],
                    "val_mae": payload["val_metrics"]["mae"],
                    "val_r2": payload["val_metrics"]["r2"],
                    "test_rmse": payload["test_metrics"]["rmse"],
                    "test_mae": payload["test_metrics"]["mae"],
                    "test_r2": payload["test_metrics"]["r2"],
                    "event_f1": payload["test_event_metrics"]["f1"],
                    "best_iteration": payload["best_iteration"],
                    "best_validation_rmse_from_curve": payload[
                        "best_validation_rmse_from_curve"
                    ],
                }
            )

        comparison_df = pd.DataFrame(comparison_rows).sort_values("val_rmse").reset_index(
            drop=True
        )
        comparison_csv_path = csv_dir / "model_comparison.csv"
        comparison_df.to_csv(comparison_csv_path, index=False)

        best_payload = self.results_[self.best_model_name_]
        best_model_path = models_dir / "best_model.joblib"
        joblib.dump(
            {
                "model_name": self.best_model_name_,
                "model": best_payload["model"],
                "feature_columns": self.feature_columns_,
                "date_col": self.config.date_col,
                "target_col": self.config.target_col,
                "threshold_m": self.config.threshold_m,
            },
            best_model_path,
        )

        metrics_payload = {
            "best_model": self.best_model_name_,
            "feature_count": len(self.feature_columns_),
            "prediction_period": {
                "start": str(splits["test"][self.config.date_col].min().date()),
                "end": str(splits["test"][self.config.date_col].max().date()),
            },
            "models": {
                name: {
                    "val_metrics": payload["val_metrics"],
                    "test_metrics": payload["test_metrics"],
                    "test_event_metrics": payload["test_event_metrics"],
                    "best_iteration": payload["best_iteration"],
                    "best_validation_rmse_from_curve": payload[
                        "best_validation_rmse_from_curve"
                    ],
                }
                for name, payload in self.results_.items()
            },
        }
        metrics_path = metrics_dir / "metrics.json"
        metrics_path.write_text(json.dumps(metrics_payload, indent=2))

        prediction_plot = plots_dir / "models_test_period_comparison.png"
        loss_plot = plots_dir / "models_loss_curve_comparison.png"
        metric_plot = plots_dir / "models_metric_comparison.png"

        self._plot_test_period_side_by_side(prediction_plot)
        self._plot_loss_curves_side_by_side(loss_plot)
        self._plot_metric_bars(metric_plot)

        print("Multi-model training complete.")
        print(f"Best model: {self.best_model_name_}")
        print(f"Comparison CSV: {comparison_csv_path}")
        print(f"Metrics JSON  : {metrics_path}")
        print(f"Best model    : {best_model_path}")
        print(f"Prediction plot: {prediction_plot}")
        print(f"Loss plot      : {loss_plot}")
        print(f"Metric plot    : {metric_plot}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        description="Train XGBoost, LightGBM, and Linear Regression for Waimea forecast."
    )
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent

    parser.add_argument(
        "--featured-dir",
        type=Path,
        default=repo_root / "outputs" / "feature_engineering",
        help="Directory containing train_featured.csv, val_featured.csv, test_featured.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "outputs",
        help="Directory to store model artifacts and plots.",
    )
    parser.add_argument("--date-col", type=str, default="date")
    parser.add_argument("--target-col", type=str, default="wave_height_51201h")
    parser.add_argument("--threshold-m", type=float, default=3.0)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=1200)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--subsample", type=float, default=0.85)
    parser.add_argument("--colsample-bytree", type=float, default=0.85)
    parser.add_argument("--reg-alpha", type=float, default=0.0)
    parser.add_argument("--reg-lambda", type=float, default=1.0)
    parser.add_argument("--early-stopping-rounds", type=int, default=80)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    config = TrainConfig(
        date_col=args.date_col,
        target_col=args.target_col,
        threshold_m=args.threshold_m,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        reg_alpha=args.reg_alpha,
        reg_lambda=args.reg_lambda,
        early_stopping_rounds=args.early_stopping_rounds,
    )

    trainer = MultiModelWaveTrainer(config=config)
    splits = trainer.load_featured_data(args.featured_dir)
    trainer.train_all_models(splits)
    trainer.save_outputs(output_dir=args.output_dir, splits=splits)


if __name__ == "__main__":
    main()
