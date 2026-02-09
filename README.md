# Waimea Bay Wave Forecasting

## Overview
This project builds a modular, class-based forecasting pipeline for daily wave height at **Waimea Bay** (`wave_height_51201h`).

The implementation is package-first and split into four stages:
1. Preprocessing
2. Feature engineering
3. Multi-model training/comparison
4. Inference

All stage outputs are written to the `outputs/` directory.

## Answers to Part 1: Open Questions

### 1) Business & Decision Framing
Before starting, I would align closely with WSL on how this forecast will be used operationally.

- I would ask how far in advance WSL needs confidence to make a go/no-go event decision.
- I would clarify the business impact of errors:
- Cost of a false positive (event scheduled, waves do not arrive).
- Cost of a false negative (missed big-wave opportunity).
- I would confirm whether safety, insurance, or liability requirements impose minimum confidence thresholds.
- I would ask whether WSL prefers probabilistic forecasts or a clear binary outcome ("contestable/not contestable").
- I would define success upfront, such as forecast accuracy, advance notice, confidence calibration, and operational or financial savings.

### 2) Enrichment: Additional Data Sources
While buoy data provides a strong foundation, it is not sufficient on its own for reliable big-wave forecasting.

- Wind data: incorporate wind speed and direction both locally and upstream.
- Upper-atmosphere wind data: include because it strongly influences swell generation.
- Storm and pressure systems: use atmospheric pressure fields to identify swell-generating storms, and track storm intensity, trajectory, and duration.
- Oceanographic models: integrate outputs from models such as NOAA WaveWatch III to capture long-range swell propagation that buoys alone cannot.
- Local geography: include bathymetry near Waimea Bay, reef structure, and shoreline orientation to translate offshore swell into surfable waves.
- Historical event labels: tag historical surfable Waimea days and known contest or big-wave days to anchor model outputs to real outcomes.
- Ongoing use: ingest these sources daily via APIs, retrain or recalibrate seasonally, and support short-term nowcasting with real-time updates.

### 3) Data Integrity: Handling Missing Data
Given the realities of ocean instrumentation, I would treat missing data carefully.

- First determine whether missing values are random or due to systematic outages.
- For short gaps, apply time-series interpolation or rolling methods.
- For longer gaps, borrow signal from correlated nearby buoys or use model-based imputation.
- For critical gaps, avoid forcing predictions and instead surface reduced confidence explicitly.

### 4) Forecasting Approach
If communicating directly to the WSL CEO, I would frame it this way: ocean waves are driven by complex natural systems, so no single model is ever perfect. The approach should combine physical ocean models, machine learning, and probability so forecasts are scientifically grounded and operationally useful.

- Physics-based models: wave propagation models similar to NOAA's, most reliable at longer horizons (7-14 days).
- Statistical/machine-learning models: gradient boosting or LSTM-style time-series models, strongest at short-to-medium horizons (1-7 days), and useful for learning relationships between distant buoys and Waimea conditions.
- Ensemble forecasting: combine models into a single forecast and output probabilities such as "65% chance waves exceed 3m in 5 days."
- Decision layer: translate outputs into green (contest likely), yellow (monitor closely), red (unlikely).
- Why this works: physics provides credibility and stability, ML adds local precision, and probabilistic outputs support risk-based decisions.

### 5) Communication: Delivering Results to WSL
To be effective, the forecast must directly support decision-making.

- Executive dashboard: forecasted wave height, probability of exceeding 3m, confidence bands, and 7-14 day outlook.
- Automated alerts: email, Slack, or SMS notifications triggered when probability crosses decision thresholds (for example, >70%).
- Weekly forecast brief: summary of what changed, key sources of confidence/uncertainty, and a clear recommended action.
- Human commentary: expert surf-forecaster notes layered on top of model output.

## Package Structure
Core package: `waimea_forecasting/`

- `waimea_forecasting/preprocessing.py`
  - `PreprocessingConfig`
  - `WaveDataPreprocessor`
- `waimea_forecasting/feature_engineering.py`
  - `FeatureEngineeringConfig`
  - `WaveFeatureEngineer`
- `waimea_forecasting/training.py`
  - `TrainConfig`
  - `MultiModelWaveTrainer`
- `waimea_forecasting/inference.py`
  - `InferenceConfig`
  - `WavePredictor`

## Setup
From project root:

```bash
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

Notes:
- `requirements.txt` is provided for standard environment setup.
- `--no-build-isolation` is used because this environment has restricted network access.
- If Matplotlib cache warnings appear, set `MPLCONFIGDIR=/tmp/mpl_cache` for plotting commands.

## Run Pipeline (Package-Only)
Run each stage in order:

```bash
python -m waimea_forecasting.preprocessing
python -m waimea_forecasting.feature_engineering
MPLCONFIGDIR=/tmp/mpl_cache python -m waimea_forecasting.training
MPLCONFIGDIR=/tmp/mpl_cache python -m waimea_forecasting.inference
```

One-shot command:

```bash
MPLCONFIGDIR=/tmp/mpl_cache \
python -m waimea_forecasting.preprocessing && \
python -m waimea_forecasting.feature_engineering && \
python -m waimea_forecasting.training && \
python -m waimea_forecasting.inference
```

## Output Layout
All generated artifacts are under `outputs/`:

```text
outputs/
  preprocessing/
    train_preprocessed.csv
    val_preprocessed.csv
    test_preprocessed.csv
    full_preprocessed.csv
    preprocessing_metadata.json
  feature_engineering/
    train_featured.csv
    val_featured.csv
    test_featured.csv
    full_featured.csv
    feature_metadata.json
  bestmodel/
    best_model.joblib
    xgboost_model.joblib
    lightgbm_model.joblib
    linear_regression_model.joblib
  csvs/
    training/
      model_comparison.csv
      *_val_predictions.csv
      *_test_predictions.csv
    inference/
      inference_predictions.csv
  metrics/
    training/
      metrics.json
    inference/
      inference_metrics.json
  plots/
    training/
      models_test_period_comparison.png
      models_loss_curve_comparison.png
      models_metric_comparison.png
    inference/
      inference_prediction_period.png
```

## Models Trained
Training compares three models:
- `xgboost`
- `lightgbm`
- `linear_regression`

Best model is selected by **lowest validation RMSE** and saved as:
- `outputs/bestmodel/best_model.joblib`

## Latest Run Summary
From `outputs/csvs/training/model_comparison.csv`:

- `xgboost`: val RMSE `0.2618`, test RMSE `0.2468` (best)
- `linear_regression`: val RMSE `0.2651`, test RMSE `0.2666`
- `lightgbm`: val RMSE `0.2667`, test RMSE `0.2560`

Inference metrics are in:
- `outputs/metrics/inference/inference_metrics.json`

## CLI Overrides
You can override default paths/params from CLI. Examples:

```bash
python -m waimea_forecasting.preprocessing \
  --input-path data/wide.csv \
  --output-dir outputs/preprocessing

python -m waimea_forecasting.feature_engineering \
  --preprocessed-dir outputs/preprocessing \
  --output-dir outputs/feature_engineering

python -m waimea_forecasting.training \
  --featured-dir outputs/feature_engineering \
  --output-dir outputs

python -m waimea_forecasting.inference \
  --model-artifact outputs/bestmodel/best_model.joblib \
  --input-csv outputs/feature_engineering/test_featured.csv \
  --output-dir outputs
```

## Future Enhancements
This section highlights current design assumptions and the next steps I would pursue with additional time.

### Design Assumptions (Current Implementation)
- `Target assumption`: Waimea Bay is represented by `wave_height_51201h`, inferred from `station_id=51201h`.
- `Data cadence assumption`: daily aggregated values are sufficient for operational planning in this first version.
- `Missing data assumption`: forward-fill plus train-derived statistics is acceptable for baseline robustness.
- `Split assumption`: a single chronological split (`train/val/test`) is enough for initial model selection.
- `Feature scope assumption`: lag/rolling/calendar features capture most short-to-medium horizon signal in this baseline.
- `Model scope assumption`: three models (`xgboost`, `lightgbm`, `linear_regression`) are sufficient for first-pass benchmarking.
- `Decision threshold assumption`: `3m` is treated as the operational big-wave threshold across evaluation.

### Next Steps with Additional Time
- Add external drivers: wind fields, pressure systems, storm tracks, WaveWatch outputs, and local bathymetry signals.
- Build horizon-specific models (for example 1-day, 3-day, 7-day, 14-day forecasts) instead of a single setup.
- Move from point forecasts to probabilistic forecasts (quantiles/prediction intervals) with calibration checks.
- Implement rolling-origin backtesting across multiple seasons/years for more stable out-of-sample validation.
- Add advanced time-series models (sequence models and hybrid physics+ML ensembles) and compare by horizon.
- Introduce richer event-focused metrics tied to WSL business costs (false alarm vs missed-event weighting).
- Add uncertainty-aware alerting rules and dashboard-ready outputs for operational decision support.
- Productionize the pipeline with tests, CI, data validation checks, drift monitoring, and scheduled retraining.

## Reproducibility Notes
- Time-based split is used (no random shuffling).
- Feature generation includes lags (`1,2,3,7,14`), rolling stats (`3,7,14`), and calendar features.
- Training saves metrics, predictions, plots, and all model artifacts for auditability.
