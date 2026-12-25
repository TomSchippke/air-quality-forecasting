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
2. **Temporal split by date** - train: March 2013 → August 2015 (2.5 years); validation: September 2015 → February 2016 (6 months, including the 2015-16 heating season); test: March 2016 → February 2017, **one full year** so that every season is evaluated. No shuffling, which would break temporal causality.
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
| **Window size** | N/A | Tuned via Optuna (LSTM: 12h, Transformer: 12h) |

PM2.5 has a heavy-tailed distribution with occasional extreme spikes. Training on raw values causes the loss to be dominated by high-concentration events, while the model underperforms on typical values. Applying `log1p` compresses the scale asymmetrically, forcing the model to allocate representational capacity more evenly across the concentration range, improving RMSE on both normal and extreme episodes.

### Models Compared

Four models are benchmarked, chosen to span the complexity spectrum:

| Model | Role | Key Properties |
|---|---|---|
| **Naive (Persistence)** | Baseline | Predicts the current PM2.5 value for all future horizons. Any model failing to beat this adds no value. |
| **Ridge** | Linear baseline | Ridge regression on the Random Forest's features (lags, pollutants, weather, calendar), one linear model per horizon. Regularisation chosen by the same expanding-window CV, refit on train + val. |
| **Random Forest** | Classical ML | Handles non-linear relationships without explicit temporal modeling. |
| **LSTM** | Sequential deep learning | Learns temporal dependencies through gated memory cells. |
| **Transformer** | Attention-based deep learning | Self-attention mechanism that can model long-range dependencies. |
| **Patch Transformer** | PatchTST-style deep learning | Patches of 24 h as tokens, RevIN normalization per window, channel independence, predicts the change from the last observed value. |
| **Toto** (Datadog) | Zero-shot foundation model | Pretrained time-series model, used univariate and zero-shot, as a second foundation-model reference. |
| **Timestral** (Mistral AI) | Zero-shot foundation model | Pretrained time-series model, used as-is: no training, fine-tuning or tuning on this dataset. See [dedicated section](#zero-shot-foundation-model-timestral). |

### Hyperparameter Optimization

Deep learning models are tuned using **Optuna** with Bayesian optimization:

- **Trials**: 40 per model
- **Pruning**: `MedianPruner` (7 startup trials, 10 warmup steps)
- **Early stopping**: patience of 10 epochs during training within each trial
- **Hyperparameters space**: chosen after iterations to focus search on promising regions
- **Seed robustness** (all three networks): Optuna scores each trial with a single seed, and the validation RMSE of one configuration moves by several µg/m³ from seed to seed. The 8 best trials are therefore re-trained with 3 seeds and the best **mean** validation RMSE wins (`--rescore-top-k 8` for the Transformers, `--rescore-lstm-top-k 8` for the LSTM). Each network is then refit on train + validation with 3 seeds and reported as the average of the 3 (`SeedEnsemble`), never as a hand-picked seed. All three networks share one training recipe: AdamW with tuned weight decay, linear warmup + cosine schedule, gradient clipping, batch 64, and Optuna scores every trial on the validation RMSE in µg/m³. The LSTM was first tuned with Adam at a constant learning rate (batch 16, scored on the log loss); retuned under the shared recipe (`--lstm-recipe shared --tune-lstm`), it is better on validation (58.36 vs 58.88 mean RMSE over 3 seeds), so the shared recipe was kept.
  
**Tuned hyperparameters:**

| Hyperparameter | LSTM Search Space | Best | Transformer Search Space | Best |
|---|---|---|---|---|
| Learning rate | `[1e-6, 1e-2]` (log) | 4.03e-3 | `[1e-6, 1e-2]` (log) | 1.08e-3 |
| Hidden / d_model | `{16, 32, 64, 128}` | 128 | `{32, 64, 128}` | 64 |
| Num layers | `[1, 4]` | 3 | `[1, 3]` | 2 |
| Dropout | `[0.3, 0.5]` | 0.37 | `[0.3, 0.6]` | 0.48 |
| Window size | `{6, 12, 18, 24}` | 12 | `{12, 18, 24, 30}` | 12 |
| Attention heads | - | - | `{1, 2, 4, 8}` | 2 |
| Weight decay (AdamW) | `[1e-5, 1e-2]` (log) | 3.13e-3 | `[1e-5, 1e-2]` (log) | 4.22e-5 |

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

All models are evaluated on the Aotizhongxin test year (March 2016 – February 2017, 8,754 forecast origins). Metrics are averaged across the 6 prediction horizons (t+1 through t+6).

| Rank | Model | RMSE (µg/m³) | MAE (µg/m³) |
|:---:|---|:---:|:---:|
| 1 | **Timestral-209M** (zero-shot, with covariates) | **38.03** | **20.50** |
| 2 | Random Forest | 38.51 | 21.82 |
| 3 | Ridge (linear baseline) | 39.10 | 22.98 |
| 4 | Transformer (average of 3 seeds) | 39.30 | 22.09 |
| 5 | Patch Transformer (average of 3 seeds) | 40.60 | 22.52 |
| 6 | LSTM (average of 3 seeds) | 41.01 | 23.41 |
| 7 | Toto (zero-shot, univariate) | 41.02 | 22.57 |
| 8 | Naive (Persistence) | 42.14 | 22.95 |

> Naive, Ridge, Random Forest, Timestral and Toto are evaluated on the exact same 8,754 forecast origins. The sequence models skip their first `window_size - 1` origins (LSTM and Transformer 8,737, Patch Transformer 8,653). Recomputed on the 8,653 common origins, every RMSE moves by at most 0.56 µg/m³; the top three keep their order, while the LSTM, the Patch Transformer and Toto fall within 0.25 µg/m³ of each other (40.45, 40.60, 40.68), so their order is not meaningful.

<p align="center">
  <img src="results/figures/metrics/metrics_comparison.png" width="70%" alt="RMSE and MAE comparison across models"/>
</p>
<p align="center"><em>RMSE and MAE comparison (sorted best to worst)</em></p>

Breaking down performance by individual prediction horizon (t+1 through t+6) reveals how each model degrades as the forecast window extends:
<p align="center">
  <img src="results/figures/metrics/per_horizon_metrics.png" width="90%" alt="RMSE and MAE by prediction horizon"/>
</p>

<p align="center"><em>Per-horizon RMSE (left) and MAE (right) - all models degrade with horizon, but at different rates</em></p>
 Timestral has the lowest MAE at every horizon. Its RMSE is clearly lower at t+1 (17.6 vs 19.0 for the Random Forest), then stays within 1 µg/m³ of the Random Forest's from t+2 to t+6. Among trained models, Random Forest maintains its lead across all 6 horizons. At t+1 the LSTM and the Transformer are worse than the naive baseline (24.1 and 22.2 vs 19.3 µg/m³); the LSTM starts beating it at t+3 for RMSE and t+4 for MAE, the Transformer at t+3, and at t+6 the Transformer almost matches the Random Forest (50.2 vs 50.0).


**Main observations:**

- **Timestral, used zero-shot, edges out every trained model.** Its MAE gain over the Random Forest is statistically significant, but its RMSE gain is not (see [dedicated section](#zero-shot-foundation-model-timestral)).
- **A linear model is already a strong baseline.** The ridge regression on the forest's features reaches 39.10 RMSE (+7.2% over persistence), ahead of every trained network. Paired moving-block bootstrap (24 h blocks, 2,000 resamples): against the Random Forest, RMSE +0.60 µg/m³, 95% CI [−0.21, +1.46], a tie, but MAE +1.16 [+0.76, +1.59], significantly worse; against the Transformer (on its 8,737 origins), RMSE −0.18 [−1.32, +0.93], a tie, and MAE +0.89 [+0.28, +1.53], worse. Least squares targets the mean, which is what RMSE rewards: on MAE the ridge is no better than persistence (22.98 vs 22.95). By horizon it is the best trained model at t+1 (+5.1% over persistence, vs +1.4% for the forest) and falls behind the forest from t+2 (+9.0% vs +10.6% at t+6). Its regularisation is negligible (alpha = 0.001, the low end of the grid): with ~26,000 rows (train + val) and 35 features, plain least squares does not overfit.
- **Among trained models, Random Forest leads**, ahead of all deep learning models, though the Transformer and the ridge are within statistical noise on RMSE. Tree-based models with well-engineered lag features can outperform deep learning architectures on time-series forecasting tasks, especially on moderate-sized datasets. Source: https://arxiv.org/abs/2207.08815
- **The point-wise Transformer comes within noise of the Random Forest** (39.30 vs 38.51; paired moving-block bootstrap on RMSE: +0.8 µg/m³, 95% CI [−0.5, +2.0]). Model selection mattered as much as the architecture: Optuna's single-seed winner (validation RMSE 51.5) averaged 54.3 over 3 seeds, the level of the Naive baseline, and only tied it on test (42.18 vs 42.14). Re-scoring the 8 best trials over 3 seeds picked a stable configuration (52.6 ± 0.3 on validation), and averaging its 3 seeds gives 39.30 (one seed alone: 40.25 ± 0.77). The test set played no part in this choice. It is still 15% worse than persistence at t+1, but matches the Random Forest at t+6.
- **The Patch Transformer fixes the t+1 weakness but gains less overall** (40.60; one seed: 40.82 ± 0.04): predicting the change from the last observed value makes persistence its starting point (−2.4% at t+1, against −15% for the Transformer), but its gain at longer horizons is smaller (+4.5% at t+6, against +10.3%). The same multi-seed selection barely changed it (40.55 before): unlike the point-wise Transformer, it hardly depends on the seed.
- **LSTM barely beats the naive baseline** on RMSE (41.01 vs 42.14) while performing worse 
  on MAE. Combined with the residual analysis below (systematic underprediction of spikes, 
  shifted prediction curve on non-peak pollution hours), this points to a "delayed follower" 
  behavior: rather than actively forecasting changes, the model appears to lag behind 
  the true signal by a few hours.
- The LSTM's Optuna-selected window is short (12 hours, like the Transformer; 6 hours under its original recipe), so it never sees the previous day.
- **Neither the recipe nor the selection rescued the LSTM**: retuned under the Transformers' recipe, with the multi-seed selection, the refit on train + validation and 3 averaged seeds, it moves from 41.43 to 41.01 only. Its early stopping still fires after 2 or 3 epochs, its seeds are the most dispersed (one seed: 42.53 ± 1.50), and it is 25% worse than persistence at t+1: it overfits almost immediately, which points at the architecture rather than the training setup.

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
- **Same test set as the other models**: for each of the 8,754 test origins *t*, the model receives the previous **512 hours** of PM2.5 (ending at *t* included; for the first test origins, this context reaches back into the validation period, which is past data, never into the training period) and forecasts t+1 to t+6. The point forecast is the **median**.
- **Covariates** (optional) give it the same information as the other models:
  - *past covariates*, known up to *t* only: SO2, NO2, CO, O3, TEMP, PRES, DEWP, RAIN, WSPM. PM10 stays excluded, as for every other model;
  - *known future covariates*, given up to t+6: `hour_sin/cos`, `month_sin/cos`. The calendar is known in advance, so this is not leakage;
  - wind direction is left out, since Timestral expects numeric covariates rather than one-hot columns.
- The configuration reported in the main results and figures (**209M + covariates**) was **fixed before seeing its test score**: it is the largest model and the one with the same information as the other models. The other runs below are an ablation, not a selection.

### Ablation: model size × covariates

| Model | Covariates | RMSE (µg/m³) | MAE (µg/m³)
|---|:---:|:---:|:---:|
| Timestral-5M | no | 40.16 | 22.16 |
| Timestral-209M | no | 39.72 | 21.72 |
| Timestral-5M | yes | 38.45 | 21.13 |
| **Timestral-209M** | yes | **38.03** | **20.50** |

- **Covariates matter more than size**: they lower RMSE by ~1.7 µg/m³, against ~0.4 for going from 5M to 209M parameters. This partially answers the multivariate vs. autoregressive question: exogenous features carry real signal beyond PM2.5's own history.
- **With PM2.5 history alone**, Timestral is already on par with the best trained neural network: the univariate 209M (39.72) is close to the Transformer (39.30), behind the Random Forest (38.51).

### Is the gain over the Random Forest real?

The gap is small, so it is tested with a **paired moving-block bootstrap** (24-hour blocks to respect temporal autocorrelation, 2,000 resamples, same origins for both models):

| Metric | Timestral − RF | 95% confidence interval | Conclusion |
|---|:---:|:---:|---|
| MAE | −1.32 µg/m³ | [−1.86, −0.76] | Significantly better |
| RMSE | −0.48 µg/m³ | [−1.75, +0.76] | **Not significant**: a tie with the Random Forest |

### Uncertainty and errors

<p align="center">
  <img src="results/figures/predictions/timestral_predictions.png" width="90%" alt="Timestral predictions with 10%-90% quantile band"/>
</p>
<p align="center"><em>Timestral-209M median forecast and 10%-90% quantile band (t+1, first 200 hours of the test set)</em></p>

- **Calibrated uncertainty**: the 10%-90% band contains the true value 82.5% of the time (nominal: 80%), between 81.1% at t+1 and 83.2% at t+4. Toto, the only other model with a prediction interval, under-covers (73.6%).
- **Fewer missed spikes**: when true PM2.5 exceeds 250 µg/m³, the t+1 forecast underestimates by 6.1 µg/m³ on average, against 18.0 for the Random Forest (447 hours).
- **Limits**:
  - this is a single station and a single test year;
  - inference with covariates is slow on CPU;
  - the weights' license is not a standard open-source license (it reportedly excludes companies above a revenue threshold), so check it before any commercial use.

---

## Random Forest Feature Importance

The Random Forest provides a built-in ranking of the most predictive features. This transparency is a major advantage over neural network models.

<p align="center">
  <img src="results/figures/rf_feature_importance.png" width="75%" alt="Random Forest top 20 feature importances"/>
</p>
<p align="center"><em>Top 20 feature importances (MDI - Mean Decrease in Impurity)</em></p>

- **The current PM2.5 value dominates** (~83% of the total importance): the forest essentially learns a correction to persistence. The 12 h and 24 h lags are the next PM2.5 features.
- **NO2 and wind speed are the top non-PM2.5 features** - NO2 shares combustion sources with PM2.5 (traffic, heating), and wind speed drives dispersion.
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

- The **LSTM** and even more the **Transformer** show a strong **negative bias at high concentrations** (residuals trending below zero for true values > 300 µg/m³). They systematically underpredict pollution spikes, which could be a dangerous failure mode for a health-warning system. Training on `log1p` contributes: back-transforming a log-space mean gives a geometric mean, below the arithmetic one (Jensen).
- The **Random Forest** shows the tightest residual band, with relatively symmetric errors.
- **Timestral** underpredicts the most extreme hours (> 500 µg/m³, 17 hours) by 31 µg/m³ on average, about as much as the Naive baseline (30) and far less than the Random Forest (85).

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
- **Timestral's residuals are the closest to white noise**: its lag-1 autocorrelation is 0.04 (Toto: 0.03), against 0.25 for the Random Forest and 0.27 for the Naive baseline. Its errors carry almost no exploitable temporal structure.
- **The Transformer's residuals are also strongly autocorrelated** (0.51 at lag 1, against 0.62
  for the LSTM): like the LSTM, it lags behind the signal.
  The **Patch Transformer** (0.27) is at the level of the Naive baseline, consistent with its
  persistence-anchored design.

---

## Cross-Station Generalization

A key test of model robustness: models trained on **Aotizhongxin only** are evaluated on all 12 stations **without retraining**. Stations are grouped by typology (urban, suburban, rural).

> Timestral is not included in this comparison yet: evaluating the 209M model with covariates takes about 2.5 hours per station on CPU.

<p align="center">
  <img src="results/figures/metrics/cross_station_comparison.png" width="90%" alt="Cross-station RMSE comparison grouped by station typology"/>
</p>
<p align="center"><em>RMSE across all 12 stations, grouped by urban / suburban / rural typology</em></p>

**Key findings:**

- **On urban stations, the Random Forest, the ridge and the Transformer are within about 1 µg/m³ of each other**: each has the lowest RMSE on 2 of the 6, and their average skill over the Naive baseline on the 5 other urban sites is +7.3% (forest), +7.6% (ridge) and +7.7% (Transformer). The Patch Transformer follows; the LSTM stays around the Naive level. The learned patterns generalize well within similar pollution regimes.
- **The linear baseline transfers as well as the forest**: average skill +6.6% on suburban sites (forest +6.9%) and +3.2% on rural ones (forest +2.5%), and it is the only model that beats the Naive baseline on all 12 stations, Dingling included (35.02 vs 35.37). A linear map of the current value and lags extrapolates to other pollution levels more gracefully than trees, which cannot predict outside the range seen in training.
- **In suburban stations, the Random Forest keeps its advantage** (up to 10.3% RMSE skill over Naive on Shunyi), while the LSTM degrades most significantly (Changping: 44.6 vs 35.7 for Naive).
- **In rural stations (Dingling, Huairou), the performance gap narrows considerably**: on Dingling the Naive baseline even beats the Random Forest (35.37 vs 35.81), though not the ridge (35.02).
- **The LSTM suffers the most from domain shift**: rural stations have about half the NO2 of Aotizhongxin for only ~18% less PM2.5, so its covariates "say" clean air and it underpredicts. Its mean error at t+1 goes from −3.8 µg/m³ on Aotizhongxin to about −9 on suburban and rural sites. This aligns with its short 12 h window and "follower" behavior.
- **The Patch Transformer degrades the most gracefully among neural networks**: per-window normalization (RevIN) and the residual on the last value make it insensitive to a station's pollution level. It stays above the Naive baseline on average in every group and beats the Random Forest on Huairou (32.90 vs 33.28). The point-wise Transformer, which reads the pollution level from the covariates, degrades out of town (average skill +0.9% on suburban and −9.4% on rural sites).

---

## Limitations & Future Work

This project has several known limitations that present opportunities for future improvement:

1. **Partial multivariate vs. autoregressive ablation**: the Timestral ablation shows that exogenous features (weather, pollutants) lower RMSE by about 1.7 µg/m³ for that model. The same ablation has not been run for the trained models.

2. **Single-station training**: while the spatial generalization test is informative, a multi-station or station-aware training scheme could further improve performance.

3. **No evaluation on future target variables**: While we evaluate on $PM_{2.5}$, we do not evaluate the model's ability to predict future values of other variables (e.g. CO, $O_3$, $\text{SO}_2$, $\text{NO}_2$) using current or past values of all available variables.

4. **Extreme value prediction**: beyond the bias above 250 µg/m³ and the residual plots, no metric specifically targets extreme values (e.g. hit rate of alert thresholds, or calibration of the prediction band during spikes).

5. **Timestral is evaluated zero-shot only**: fine-tuning it on Beijing data, or giving it wind direction as a categorical covariate, could improve it further. Its cross-station generalization has not been evaluated yet.

6. **Seeds and validation**: every network is the average of 3 seeds, with hyperparameters chosen on the mean validation RMSE over 3 seeds among Optuna's 8 best trials. The Optuna trials themselves were scored with a single seed, so a configuration outside that top 8 could still be better on average. The 6-month validation period is a heating season, where every model gains much more over the Naive baseline than on the test year (Patch Transformer: about 12% vs 2.9% skill), so validation scores are a good selector but a poor estimate of test performance. Rolling-origin evaluation across seasons would make both more robust.

7. **Test-informed protocol changes**: every choice was made on validation, but some changes to the protocol were triggered by test results: moving from a 70/15/15 split to a full-year test (after the best validation network was the worst on test), and re-scoring Optuna's trials over 3 seeds (after the tuned Transformer only tied the Naive baseline on test). The final protocol is clean, the path to it is not entirely; a fresh test period or rolling-origin evaluation would remove that doubt.

8. **Linear baselines**: a ridge regression on the forest's features is included, and ties the forest and the Transformer on RMSE. DLinear (Zeng et al., 2023), a linear model on a raw window rather than hand-made lags, is not, and would tell whether the networks' window inputs add anything over a linear map of the same window.

9. **Possible pretraining contamination**: the UCI Beijing dataset is a public benchmark, so it may be part of Timestral's or Toto's pretraining corpora. This has not been verified; evaluating on a period after their training cutoff, or on stations absent from public benchmarks, would rule it out. The Timestral comparison also mixes pretraining with context length (512 h vs 12–96 h for the trained networks).

10. **Label overlap at split boundaries**: targets (t+1…t+6) are built before the chronological split, so the last 6 rows of each period carry labels from the first hours of the next one (6 of about 30,000 training labels for the Random Forest). A 6-row embargo at each boundary would remove it.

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
│   ├── toto_eval.py                  # Zero-shot evaluation of Toto (Datadog), separate environment
│   ├── patch_sweep.py                # Patch length / stride sweep on validation (Patch Transformer)
│   ├── log_input_experiment.py       # Ablation: log1p(PM2.5) as Transformer input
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
│   ├── toto_metrics.json             # RMSE/MAE/coverage for Toto
│   ├── random_forest_grid_search_results.csv  # Full RF grid search (CV scores)
│   ├── <net>_best_params.json        # Selected hyperparameters (lstm, transformer, patch_transformer)
│   ├── <net>_optuna_trials.json      # All Optuna trials (single-seed validation scores)
│   ├── <net>_rescore.json            # Top 8 trials re-scored over 3 seeds
│   ├── <net>_seeds.json              # Test metrics of each seed and of their average
│   ├── patch_sweep.json              # Patch length / stride sweep (validation)
│   └── log_input_experiment.json     # log1p-input ablation
├── requirements.txt
├── requirements-toto.txt             # Separate environment for Toto (conflicting pins)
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
# Step 1: Train all models (RF + LSTM + Transformer) with the saved hyperparameters and compute metrics
python -m src.train
python -m src.train --need-patch --skip-lstm                       # Patch Transformer
# Rerun Optuna (several hours): add --tune-lstm and/or --tune-transformer
# Re-score Optuna's 8 best trials over 3 seeds (reads results/<model>_optuna_trials.json)
python -m src.train --rescore-top-k 8 --skip-lstm                 # Transformer
python -m src.train --need-patch --rescore-top-k 8 --skip-lstm    # Patch Transformer
python -m src.train --lstm-recipe shared --tune-lstm --rescore-lstm-top-k 8 --skip-transformer   # LSTM (Optuna + re-scoring)

# Step 2: Evaluate Timestral zero-shot (the weights are downloaded from Hugging Face on first run)
python -m src.timestral_eval --model Timestral-5M
python -m src.timestral_eval --model Timestral-209M
python -m src.timestral_eval --model Timestral-5M --covariates
python -m src.timestral_eval --model Timestral-209M --covariates   # ~2.5 h on CPU

# Step 3: Evaluate Toto zero-shot, in its own environment (toto-ts pins conflict with requirements.txt)
python -m venv env-toto
env-toto/bin/pip install -r requirements-toto.txt
env-toto/bin/pip install --no-deps toto-ts==0.2.0 gluonts==0.17.0
env-toto/bin/python -m src.toto_eval

# Step 4: Generate all evaluation figures (predictions, residuals, comparisons)
python -m src.evaluate

# Step 5: Run cross-station generalization evaluation
python -m src.cross_station_eval

# Optional, validation-only sweep and test-labelled ablation
python -m src.patch_sweep
python -m src.log_input_experiment
```

> Steps 2 and 3 are optional: `src.evaluate` skips Timestral and Toto if their results are missing. The configurations shown in the figures are set by `TIMESTRAL_RUN` and `TOTO_RUN` in `src/evaluate.py`.

> **Note**: By default `src.train` reuses the saved hyperparameters (`results/<net>_best_params.json`) and the saved Random Forest if present. Rerunning Optuna (`--tune-lstm`, `--tune-transformer`) can take several hours depending on hardware.

---

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.
