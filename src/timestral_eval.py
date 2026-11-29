'''
Zero-shot evaluation of Mistral's Timestral foundation model on the Aotizhongxin test set.

The forecast origins are the exact same as the Naive and Random Forest evaluation in train.py
(rows of the test set after dropna). The LSTM and Transformer are evaluated on a slightly smaller
subset (their first window_size - 1 origins are skipped), so the comparison with them is near-exact.
No training or fine-tuning: the model only sees the PM2.5 history (and optionally covariates) up to t.
'''

import argparse
import json
import os
import time
import numpy as np
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error
from timestral import TimestralForecaster

from src.data import load_and_preprocess, add_lag_features, temporal_split

############################### GLOBAL PARAMETERS ###############################

HORIZON = 6
TARGET = "PM2.5"
# Observed only up to t (PM10 still excluded, as for the other models).
# Wind direction is left out: Timestral expects numeric covariates, not one-hot columns.
PAST_COVARIATES = ["SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
# Calendar features are known in advance over the forecast horizon
KNOWN_COVARIATES = ["hour_sin", "hour_cos", "month_sin", "month_cos"]


def build_windows(series: np.ndarray, origins: np.ndarray, context_length: int, extra: int = 0) -> np.ndarray:
    '''
    Gather, for every origin t, the values from t - context_length + 1 to t + extra.

    Args:
        series (np.ndarray): (T,) or (C, T) array.
        origins (np.ndarray): Indices of the forecast origins.
        context_length (int): Number of past steps (t included).
        extra (int): Number of future steps to append (for known covariates).

    Returns:
        np.ndarray: (B, T_ctx) or (B, C, T_ctx) array.
    '''
    offsets = np.arange(-context_length + 1, extra + 1)
    idx = origins[:, None] + offsets[None, :]
    return series[..., idx].transpose(1, 0, 2) if series.ndim == 2 else series[idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Timestral-209M", choices=["Timestral-5M", "Timestral-28M", "Timestral-123M", "Timestral-209M"])
    parser.add_argument("--context", type=int, default=512, help="Context length in hours")
    parser.add_argument("--covariates", action="store_true", help="Use exogenous past covariates and calendar known covariates")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N origins (smoke test)")
    args = parser.parse_args()

    # MPS is not supported: Timestral computes its scaling statistics in float64
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = load_and_preprocess(location="Aotizhongxin")
    df = add_lag_features(df=df, target=TARGET, lags=[1, 2, 3, 6, 12, 24], horizon=HORIZON)
    _, _, test_df = temporal_split(df)
    test_df = test_df.dropna()  # keep the original index: it gives the position of t in df

    horizon_columns = [f"{TARGET}_t+{l}" for l in range(1, HORIZON + 1)]
    origins = test_df.index.to_numpy()
    y_true = test_df[horizon_columns].to_numpy()
    if args.limit:
        origins, y_true = origins[:args.limit], y_true[:args.limit]

    # For the first origins the context reaches back into the validation period: past data, so no leakage
    assert origins.min() - args.context + 1 >= 0, "Context too long for the first test origin"

    target = df[TARGET].to_numpy(dtype=np.float32)
    past_cov = df[PAST_COVARIATES].to_numpy(dtype=np.float32).T
    known_cov = df[KNOWN_COVARIATES].to_numpy(dtype=np.float32).T

    forecaster = TimestralForecaster.from_pretrained(f"mistralai/{args.model}", device=device)

    medians, q10, q90 = [], [], []
    start = time.time()
    for i in range(0, len(origins), args.batch_size):
        batch = origins[i:i + args.batch_size]
        kwargs = {}
        if args.covariates:
            kwargs["past_covariates"] = build_windows(past_cov, batch, args.context)
            kwargs["known_covariates"] = build_windows(known_cov, batch, args.context, extra=HORIZON)
        forecast = forecaster.forecast(build_windows(target, batch, args.context), prediction_length=HORIZON, **kwargs)
        medians.append(torch.as_tensor(forecast.median)[:, 0, :].cpu().numpy())
        q10.append(torch.as_tensor(forecast.quantile(0.1))[:, 0, :].cpu().numpy())
        q90.append(torch.as_tensor(forecast.quantile(0.9))[:, 0, :].cpu().numpy())
    elapsed = time.time() - start

    y_pred = np.concatenate(medians)
    y_q10, y_q90 = np.concatenate(q10), np.concatenate(q90)

    name = f"timestral_{args.model.split('-')[1].lower()}_ctx{args.context}" + ("_cov" if args.covariates else "")
    result = {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE_per_horizon": [float(np.sqrt(mean_squared_error(y_true[:, h], y_pred[:, h]))) for h in range(HORIZON)],
        "MAE_per_horizon": [float(mean_absolute_error(y_true[:, h], y_pred[:, h])) for h in range(HORIZON)],
        # Share of true values inside the 10%-90% quantile band (nominal: 80%)
        "coverage_80": float(np.mean((y_true >= y_q10) & (y_true <= y_q90))),
        "n_origins": int(len(origins)),
        "inference_seconds": round(elapsed, 1),
        "device": device,
    }

    print(f"{name}: RMSE={result['RMSE']:.2f}, MAE={result['MAE']:.2f}, coverage_80={result['coverage_80']:.2f} ({elapsed:.0f}s on {device})")

    if args.limit is None:
        os.makedirs("results/predictions", exist_ok=True)
        np.save(f"results/predictions/{name}_y_true.npy", y_true)
        np.save(f"results/predictions/{name}_y_pred.npy", y_pred)
        np.save(f"results/predictions/{name}_y_q10.npy", y_q10)
        np.save(f"results/predictions/{name}_y_q90.npy", y_q90)
        path = "results/timestral_metrics.json"
        metrics = {}
        if os.path.exists(path):
            with open(path, "r") as f:
                metrics = json.load(f)
        metrics[name] = result
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
