# Air Quality Forecasting

**Benchmarking deep learning vs. classical ML, and a zero-shot time-series foundation model, for multi-horizon PM2.5 prediction on the Beijing Multi-Site Air Quality dataset.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikit-learn&logoColor=white)

---

## Table of Contents

- [Context \& Objective](#context--objective)
- [Methodology](#methodology)
  - [Data Preparation](#data-preparation)
  - [Feature Engineering by Model Type](#feature-engineering-by-model-type)
  - [Models Compared](#models-compared)
  - [Hyperparameter Optimization](#hyperparameter-optimization)
- [Key Results](#key-results)
- [Zero-Shot Foundation Model: Timestral](#zero-shot-foundation-model-timestral)
- [Random Forest Feature Importance](#random-forest-feature-importance)
- [Residual Analysis](#residual-analysis)
- [Cross-Station Generalization](#cross-station-generalization)
- [Limitations \& Future Work](#limitations--future-work)
- [Reproducibility](#reproducibility)
- [License](#license)

---

## Context & Objective

Fine particulate matter (PM2.5) is one of the most critical air pollutants affecting public health. Particles smaller than 2.5 µm penetrate deep into the lungs and bloodstream, contributing to cardiovascular and respiratory diseases. Accurate short-term forecasting of PM2.5 concentrations could enable early warnings and inform public health decisions.

This project uses the [Beijing Multi-Site Air Quality dataset](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) from the UCI Machine Learning Repository:

- **12 monitoring stations** across Beijing (urban, suburban, rural)
- **4 years** of hourly measurements (March 2013 – February 2017)
- **~35,000 hourly records** per station
- Features include pollutants (SO2, NO2, CO, O3) as well as meteorological variables (temperature, pressure, dew point, wind speed/direction, rainfall)

### Design Choices

- **PM10 excluded from features**: PM10 (particles < 10 µm) is a superset of PM2.5 by definition. Including it would introduce a definitional overlap that inflates apparent model performance without adding predictive signal.
- **Aotizhongxin as reference station**: all models are trained exclusively on Aotizhongxin, a representative urban station, then evaluated for spatial generalization across all 12 stations.
- **Prediction horizon**: 6 hours ahead (t+1 through t+6), providing an actionable forecasting window for public health alerts.

---

## Methodology

### Data Preparation

Strict protocols are followed to prevent data leakage and respect the temporal nature of the data:

1. **Forward-fill** missing values (`ffill`) applied *before* splitting - avoids look-ahead leakage from interpolation methods that use future values.
2. **Temporal split** (70/15/15) - training, validation, and test sets are sliced chronologically. No shuffling, which would break temporal causality.
3. **StandardScaler** fit exclusively on the training set - validation and test sets are transformed using training statistics only.
4. **Cyclical encoding** for hour and month - `sin/cos` transforms so the model understands that hour 23 wraps to hour 0, and December wraps to January.
5. **One-hot encoding** for wind direction - a categorical variable with no ordinal relationship.

### Feature Engineering by Model Type

Different model architectures require different input representations:

| Aspect | Random Forest | LSTM / Transformer |
|---|---|---|
| **Input structure** | Flat vector with explicit lag features | Sliding window of raw time steps |
| **Lag features** | `PM2.5_lag_{1,2,3,6,12,24}` | Not needed - the model learns temporal dependencies directly from the sequence |
| **Target** | `PM2.5_t+1` through `PM2.5_t+6` (multi-output) | 6-step horizon vector |
| **Target transform** | StandardScaler | `log1p` -> StandardScaler |
| **Window size** | N/A | Tuned via Optuna (LSTM: 6h, Transformer: 12h) |

PM2.5 has a heavy-tailed distribution with occasional extreme spikes. Training on raw values causes the loss to be dominated by high-concentration events, while the model underperforms on typical values. Applying `log1p` compresses the scale asymmetrically, forcing the model to allocate representational capacity more evenly across the concentration range, improving RMSE on both normal and extreme episodes.

### Models Compared

Four models are benchmarked, chosen to span the complexity spectrum:

| Model | Role | Key Properties |
|---|---|---|
| **Naive (Persistence)** | Baseline | Predicts the current PM2.5 value for all future horizons. Any model failing to beat this adds no value. |
| **Random Forest** | Classical ML | Handles non-linear relationships without explicit temporal modeling. |
| **LSTM** | Sequential deep learning | Learns temporal dependencies through gated memory cells. |
| **Transformer** | Attention-based deep learning | Self-attention mechanism that can model long-range dependencies. |
| **Timestral** (Mistral AI) | Zero-shot foundation model | Pretrained time-series model, used as-is: no training, fine-tuning or tuning on this dataset. See [dedicated section](#zero-shot-foundation-model-timestral). |

### Hyperparameter Optimization

Deep learning models are tuned using **Optuna** with Bayesian optimization:

- **Trials**: 40 per model
- **Pruning**: `MedianPruner` (7 startup trials, 10 warmup steps)
- **Early stopping**: patience of 10 epochs during training within each trial
- **Hyperparameters space**: chosen after iterations to focus search on promising regions
  
**Tuned hyperparameters:**

| Hyperparameter | LSTM Search Space | Best | Transformer Search Space | Best |
|---|---|---|---|---|
| Learning rate | `[1e-6, 1e-2]` (log) | 1.19e-4 | `[1e-6, 1e-2]` (log) | 1.15e-4 |
| Hidden / d_model | `{16, 32, 64, 128}` | 64 | `{32, 64, 128}` | 32 |
| Num layers | `[1, 4]` | 1 | `[1, 3]` | 1 |
| Dropout | `[0.3, 0.5]` | 0.46 | `[0.3, 0.6]` | 0.30 |
| Window size | `{6, 12, 18, 24}` | 6 | `{12, 18, 24, 30}` | 12 |
| Attention heads | - | - | `{1, 2, 4, 8}` | 8 |

**Random Forest** uses `GridSearchCV` with a 5-split `TimeSeriesSplit` (expanding window, with a 6-hour gap between train and validation folds to avoid target overlap) over `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, and `max_features`. Unlike the deep learning models, the RF search space is small and fully discrete (108 combinations), making exhaustive grid search practical — every configuration is evaluated, guaranteeing the optimum is found without relying on sampling heuristics.

<p align="center">
  <img src="results/figures/lstm_optuna_history.png" width="45%" alt="LSTM Optuna optimization history"/>
  <img src="results/figures/transformer_optuna_history.png" width="45%" alt="Transformer Optuna optimization history"/>
</p>
<p align="center"><em>Optuna optimization history - LSTM (left) vs Transformer (right)</em></p>

<p align="center">
  <img src="results/figures/lstm_optuna_importances.png" width="45%" alt="LSTM hyperparameter importances"/>
  <img src="results/figures/transformer_optuna_importances.png" width="45%" alt="Transformer hyperparameter importances"/>
</p>
<p align="center"><em>Hyperparameter importance - LSTM (left) vs Transformer (right)</em></p>

---

## Key Results

All models are evaluated on the Aotizhongxin test set (last 15% of the time series). Metrics are averaged across the 6 prediction horizons (t+1 through t+6).

| Rank | Model | RMSE (µg/m³) | MAE (µg/m³) |
|:---:|---|:---:|:---:|
| 1 | **Timestral-209M** (zero-shot, with covariates) | **41.27** | **21.93** |
| 2 | Random Forest | 41.70 | 22.93 |
| 3 | Transformer | 43.38 | 23.59 |
| 4 | LSTM | 45.22 | 25.51 |
| 5 | Naive (Persistence) | 46.27 | 24.77 |

> Naive, Random Forest and Timestral are evaluated on the exact same 5,255 forecast origins. The LSTM and Transformer skip their first `window_size - 1` origins (5,244 and 5,238 origins); recomputing every model on the 5,238 common origins changes all metrics by less than 0.1 µg/m³ and leaves the ranking unchanged.

<p align="center">
  <img src="results/figures/metrics/metrics_comparison.png" width="70%" alt="RMSE and MAE comparison across models"/>
</p>
<p align="center"><em>RMSE and MAE comparison (sorted best to worst)</em></p>

Breaking down performance by individual prediction horizon (t+1 through t+6) reveals how each model degrades as the forecast window extends:
<p align="center">
  <img src="results/figures/metrics/per_horizon_metrics.png" width="90%" alt="RMSE and MAE by prediction horizon"/>
</p>

<p align="center"><em>Per-horizon RMSE (left) and MAE (right) - all models degrade with horizon, but at different rates</em></p>
 Timestral has the lowest MAE at every horizon. Its RMSE is clearly lower at t+1 (18.8 vs 20.4 for the Random Forest), then stays within 1 µg/m³ of the Random Forest's from t+2 to t+6. Among trained models, Random Forest maintains its lead across all 6 horizons. The LSTM starts with the worst t+1 error (~25 µg/m³ vs ~20 for RF) but start beating the naive baseline at t+4 for MAE and t+3 for RMSE.


**Main observations:**

- **Timestral, used zero-shot, edges out every trained model.** Its MAE gain over the Random Forest is statistically significant, but its RMSE gain is not (see [dedicated section](#zero-shot-foundation-model-timestral)).
- **Among trained models, Random Forest dominates**, beating all deep learning models. Tree-based models with well-engineered lag features can outperform deep learning architectures on time-series forecasting tasks, especially on moderate-sized datasets. Source: https://arxiv.org/abs/2207.08815
- **Transformer outperforms LSTM**.
- **LSTM barely beats the naive baseline** on RMSE (45.22 vs 46.27) while performing worse 
  on MAE. Combined with the residual analysis below (systematic underprediction of spikes, 
  shifted prediction curve on non-peak pollution hours), this points to a "delayed follower" 
  behavior: rather than actively forecasting changes, the model appears to lag behind 
  the true signal by a few hours.
- The LSTM's Optuna-selected window size of only 6 hours (vs 12 for the Transformer) suggests it struggles to leverage longer context.

<p align="center">
  <img src="results/figures/predictions/rf_predictions.png" width="45%" alt="Random Forest predictions"/>
  <img src="results/figures/predictions/transformer_predictions.png" width="45%" alt="Transformer predictions"/>
</p>
<p align="center">
  <img src="results/figures/predictions/lstm_predictions.png" width="45%" alt="LSTM predictions"/>
  <img src="results/figures/predictions/naive_predictions.png" width="45%" alt="Naive predictions"/>
</p>
<p align="center"><em>Predictions vs ground truth (first 200 hours of test set) - RF (top-left), Transformer (top-right), LSTM (bottom-left), Naive (bottom-right)</em></p>

<p align="center">
  <img src="results/figures/lstm_loss_curve.png" width="45%" alt="LSTM training loss curve"/>
  <img src="results/figures/transformer_loss_curve.png" width="45%" alt="Transformer training loss curve"/>
</p>
<p align="center"><em>Training and validation loss curves - LSTM (left) vs Transformer (right)</em></p>

---

## Zero-Shot Foundation Model: Timestral

[Timestral](https://mistral.ai/news/timestral/) is a family of open-weight time-series foundation models released by Mistral AI in October 2026 (5M to 209M parameters, [code](https://github.com/mistralai/timestral) under Apache 2.0, weights under a modified MIT license). It is pretrained on a large, mostly synthetic corpus and forecasts any series out of the box, returning 21 quantiles per step.

The question here: **can a generic pretrained model, never trained on this data, match models built and tuned specifically for Aotizhongxin?**

### Protocol

- **Zero-shot**: no training, fine-tuning or hyperparameter search. The model receives raw PM2.5 values (no scaling or `log1p`, since Timestral normalizes internally).
- **Same test set as the other models**: for each of the 5,255 test origins *t*, the model receives the previous **512 hours** of PM2.5 (ending at *t* included; this context may reach back into the training period, which is past data) and forecasts t+1 to t+6. The point forecast is the **median**.
- **Covariates** (optional) give it the same information as the other models:
  - *past covariates*, known up to *t* only: SO2, NO2, CO, O3, TEMP, PRES, DEWP, RAIN, WSPM. PM10 stays excluded, as for every other model;
  - *known future covariates*, given up to t+6: `hour_sin/cos`, `month_sin/cos`. The calendar is known in advance, so this is not leakage;
  - wind direction is left out, since Timestral expects numeric covariates rather than one-hot columns.
- The configuration reported in the main results and figures (**209M + covariates**) was **fixed before seeing its test score**: it is the largest model and the one with the same information as the other models. The other runs below are an ablation, not a selection.

### Ablation: model size × covariates

| Model | Covariates | RMSE (µg/m³) | MAE (µg/m³) | 80% band coverage | CPU inference time |
|---|:---:|:---:|:---:|:---:|:---:|
| Timestral-5M | – | 44.03 | 23.95 | 79.5% | 5 s |
| Timestral-209M | – | 43.37 | 23.35 | 79.8% | 74 s |
| Timestral-5M | ✓ | 41.84 | 22.66 | 80.7% | 4 min |
| **Timestral-209M** | ✓ | **41.27** | **21.93** | 82.3% | 1 h 51 min |

*Inference on a 10-core Apple Silicon CPU (Apple's MPS GPU backend is not supported: Timestral computes its scaling statistics in float64).*

- **Covariates matter more than size**: they lower RMSE by ~2 µg/m³, against ~0.6 for going from 5M to 209M parameters. This partially answers the multivariate vs. autoregressive question: exogenous features carry real signal beyond PM2.5's own history.
- **With PM2.5 history alone**, Timestral already beats the Naive baseline and the LSTM, and the 209M matches the trained Transformer (43.37 vs 43.38).
- **The 5M model gets most of the way** for a fraction of the cost: 41.84 RMSE in 4 minutes, against 1 h 51 for the 209M.

### Is the gain over the Random Forest real?

The gap is small, so it is tested with a **paired moving-block bootstrap** (24-hour blocks to respect temporal autocorrelation, 2,000 resamples, same origins for both models):

| Metric | Timestral − RF | 95% confidence interval | Conclusion |
|---|:---:|:---:|---|
| MAE | −1.00 µg/m³ | [−1.76, −0.31] | Significantly better |
| RMSE | −0.43 µg/m³ | [−2.21, +1.30] | **Not significant**: a tie with the Random Forest |

### Uncertainty and errors

<p align="center">
  <img src="results/figures/predictions/timestral_predictions.png" width="90%" alt="Timestral predictions with 10%-90% quantile band"/>
</p>
<p align="center"><em>Timestral-209M median forecast and 10%-90% quantile band (t+1, first 200 hours of the test set)</em></p>

- **Calibrated uncertainty**: the 10%-90% band contains the true value 82.3% of the time (nominal: 80%), between 80.8% at t+1 and 83.2% at t+4. None of the other models in this benchmark provides a prediction interval.
- **Fewer missed spikes**: when true PM2.5 exceeds 250 µg/m³, the t+1 forecast underestimates by 6.1 µg/m³ on average, against 16.5 for the Random Forest (330 hours).
- **Limits**:
  - this is a single station and a single test period;
  - inference with covariates is slow on CPU;
  - the weights' license is not a standard open-source license (it reportedly excludes companies above a revenue threshold), so check it before any commercial use.

---

## Random Forest Feature Importance

The Random Forest provides a built-in ranking of the most predictive features. This transparency is a major advantage over neural network models.

<p align="center">
  <img src="results/figures/rf_feature_importance.png" width="75%" alt="Random Forest top 20 feature importances"/>
</p>
<p align="center"><em>Top 20 feature importances (MDI - Mean Decrease in Impurity)</em></p>

- **Recent PM2.5 lags dominate** (`PM2.5_lag_1`, `PM2.5_lag_2`, `PM2.5`) - the strongest predictor of PM2.5 is its own recent past, which is not surprising for a highly autocorrelated process.
- **CO is the top non-PM2.5 feature** - CO and PM2.5 share common combustion sources (vehicles, heating), making it a strong proxy.
- **Meteorological features** (dew point, temperature, pressure) carry meaningful signal, confirming that atmospheric conditions influence particulate dispersion.
- **Cyclical time features** (`hour_sin`, `hour_cos`) appear in the top 20, validating the cyclical encoding strategy.

---

## Residual Analysis

Residual analysis goes beyond aggregate metrics to diagnose *how* and *why* each model fails. All plots show the 1-hour-ahead prediction (t+1).

### Residuals vs True Value (Heteroscedasticity)

<p align="center">
  <img src="results/figures/residuals/residuals_scatter.png" width="80%" alt="Residual scatter plot for all models"/>
</p>
<p align="center"><em>Residuals (predicted − true) vs true PM2.5 value</em></p>

- The **LSTM** shows a strong **negative bias at high concentrations** (residuals trending below zero for true values > 300 µg/m³). This means it systematically underpredicts pollution spikes. This could be a dangerous failure mode for a health-warning system.
- The **Random Forest** shows the tightest residual band, with relatively symmetric errors.
- **Timestral** underpredicts the most extreme hours (> 500 µg/m³, 17 hours) by 31 µg/m³ on average, about as much as the Naive baseline (30) and far less than the Random Forest (87).

### Residual Distribution

<p align="center">
  <img src="results/figures/residuals/residuals_histogram.png" width="80%" alt="Residual histogram for all models"/>
</p>
<p align="center"><em>Distribution of residuals (density)</em></p>

- The **Random Forest** has the sharpest, most symmetric distribution.
- The **LSTM** distribution has a heavier negative tail, confirming the systematic underprediction of high values.
- Both deep learning models show heavier tails than RF, indicating greater sensitivity to extreme events.

### Autocorrelation of Residuals

<p align="center">
  <img src="results/figures/residuals/residuals_autocorrelation.png" width="80%" alt="Residual autocorrelation for all models"/>
</p>
<p align="center"><em>Autocorrelation function of residuals (up to 48 lags = 48 hours)</em></p>



- **Naive and Random Forest residuals are close to white noise**: autocorrelation drops 
  near zero within 2-3 lags, meaning these models extract essentially all the exploitable 
  short-term signal - little structure is left unexplained.
- **The LSTM shows strong, slowly-decaying autocorrelation**: a high correlation at lag 1 
  that only returns within the confidence band after several hours. The model's errors are correlated, meaning 
  the model has not fully captured all the temporal dependencies.
- **Timestral's residuals are the closest to white noise**: its lag-1 autocorrelation is 0.04, against 0.27 for the Random Forest and 0.30 for the Naive baseline. Its errors carry almost no exploitable temporal structure.
- **The Transformer sits between RF and LSTM**: its autocorrelation decays faster than 
  the LSTM's but not as sharply as RF's, suggesting attention captures more of the 
  short-term dynamics than the LSTM but not as well as the Random Forest.

---

## Cross-Station Generalization

A key test of model robustness: models trained on **Aotizhongxin only** are evaluated on all 12 stations **without retraining**. Stations are grouped by typology (urban, suburban, rural).

> Timestral is not included in this comparison yet: evaluating the 209M model with covariates takes about 2 hours per station on CPU.

<p align="center">
  <img src="results/figures/metrics/cross_station_comparison.png" width="90%" alt="Cross-station RMSE comparison grouped by station typology"/>
</p>
<p align="center"><em>RMSE across all 12 stations, grouped by urban / suburban / rural typology</em></p>

**Key findings:**

- **The model ranking is stable across urban stations**: Random Forest consistently leads, followed by Transformer, then LSTM and Naive. This suggests the learned patterns generalize well within similar pollution regimes.
- **In suburban stations (Wanliu, Shunyi), the performance gap widens**: the Random Forest's advantage increases on these more complex sites and the LSTM performance is degraded most significantly.
- **In rural stations (Dingling, Huairou), the performance gap narrows considerably**: the Naive baseline nearly matches the Random Forest.
- **The LSTM suffers the most from domain shift**: its RMSE degrades significantly on out-of-distribution stations. This aligns with its lower capacity and "follower" behavior.
- The Transformer shows more **graceful degradation** across stations than the LSTM, suggesting its attention mechanism captures more generalizable patterns.

---

## Limitations & Future Work

This project has several known limitations that present opportunities for future improvement:

1. **Partial multivariate vs. autoregressive ablation**: the Timestral ablation shows that exogenous features (weather, pollutants) lower RMSE by about 2 µg/m³ for that model. The same ablation has not been run for the trained models.

2. **Single-station training**: while the spatial generalization test is informative, a multi-station or station-aware training scheme could further improve performance.

3. **No evaluation on future target variables**: While we evaluate on $PM_{2.5}$, we do not evaluate the model's ability to predict future values of other variables (e.g. CO, $O_3$, $\text{SO}_2$, $\text{NO}_2$) using current or past values of all available variables.

4. **Extreme value prediction**: No explicit evaluation of extreme value prediction was performed. Future work could extend the evaluation to include metrics that specifically target the model's ability to predict extreme values.

5. **Timestral is evaluated zero-shot only**: fine-tuning it on Beijing data, or giving it wind direction as a categorical covariate, could improve it further. Its cross-station generalization has not been evaluated yet.

6. **Single-seed training**: models are trained with a single random seed. While the overall ranking (RF > Transformer > LSTM ≈ Naive) shows large enough margins to be robust, multi-seed runs would strengthen these claims.

---

## Reproducibility

### Repository Structure

```
air-quality-forecasting/
├── data/
│   └── raw/                          # Raw CSV files (gitignored, download via script)
├── notebooks/
│   └── 01_exploration.ipynb          # Exploratory data analysis
├── src/
│   ├── data.py                       # Data loading, preprocessing, feature engineering
│   ├── train.py                      # Full training pipeline (RF + LSTM + Transformer)
│   ├── evaluate.py                   # Generate all evaluation figures
│   ├── cross_station_eval.py         # Cross-station generalization evaluation
│   ├── timestral_eval.py             # Zero-shot evaluation of Timestral (Mistral AI)
│   ├── download_data.sh              # Script to download raw data from UCI
│   └── models/
│       ├── baselines.py              # Random Forest with GridSearchCV
│       ├── lstm.py                   # LSTM model, training loop, Optuna tuning
│       └── transformer.py            # Transformer model, training loop, Optuna tuning
├── results/
│   ├── figures/                      # All generated plots
│   │   ├── metrics/                  # Metrics comparison, cross-station
│   │   ├── predictions/             # Prediction vs true plots, horizon analysis
│   │   └── residuals/               # Scatter, histogram, autocorrelation
│   ├── metrics.json                  # RMSE/MAE for all models (Aotizhongxin)
│   ├── cross_station_metrics.json    # RMSE/MAE across all 12 stations
│   ├── timestral_metrics.json        # RMSE/MAE/coverage for each Timestral configuration
│   ├── lstm_best_params.json         # Best LSTM hyperparameters from Optuna
│   └── transformer_best_params.json  # Best Transformer hyperparameters from Optuna
├── requirements.txt
├── LICENSE
└── README.md
```

### Setup

```bash
# Clone the repository
git clone https://github.com/TomSchippke/air-quality-forecasting.git
cd air-quality-forecasting

# Create and activate a virtual environment
python -m venv env
source env/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download the dataset
bash src/download_data.sh
```

### Running the Pipeline

```bash
# Step 1: Train all models (RF + LSTM + Transformer) and compute metrics
python -m src.train

# Step 2: Evaluate Timestral zero-shot (the weights are downloaded from Hugging Face on first run)
python -m src.timestral_eval --model Timestral-5M
python -m src.timestral_eval --model Timestral-209M
python -m src.timestral_eval --model Timestral-5M --covariates
python -m src.timestral_eval --model Timestral-209M --covariates   # ~2 h on CPU

# Step 3: Generate all evaluation figures (predictions, residuals, comparisons)
python -m src.evaluate

# Step 4: Run cross-station generalization evaluation
python -m src.cross_station_eval
```

> Step 2 is optional: `src.evaluate` skips Timestral if its results are missing. The configuration shown in the figures is set by `TIMESTRAL_RUN` in `src/evaluate.py`.

> **Note**: Training includes Optuna hyperparameter tuning, which can take several hours depending on hardware. Set `TUNE_LSTM = False` and `TUNE_TRANSFORMER = False` in `src/train.py` to skip tuning and use saved parameters.

---

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.
