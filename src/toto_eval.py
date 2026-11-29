'''
Zero-shot evaluation of Datadog's Toto foundation model on the Aotizhongxin test set.

Same protocol as src/timestral_eval.py: the forecast origins are the exact same as the Naive,
Random Forest and Timestral evaluations, and the model only sees the data up to t.
Toto is natively multivariate: with --covariates, the past covariates are given as extra variates
(Toto forecasts them jointly with PM2.5, only PM2.5 is kept), and the calendar features are given as
exogenous variables whose future values are injected during autoregressive decoding.

Toto has pinned dependencies that conflict with requirements.txt, so it runs in its own environment
(see requirements-toto.txt).
'''

import argparse
import json
import os
import time
import numpy as np
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error
from toto.data.util.dataset import MaskedTimeseries
from toto.inference.forecaster import TotoForecaster
from toto.model.toto import Toto

from src.data import load_and_preprocess, add_lag_features, temporal_split

############################### GLOBAL PARAMETERS ###############################

HORIZON = 6
TARGET = "PM2.5"
# Same covariates as Timestral: observed only up to t (PM10 and wind direction excluded)
PAST_COVARIATES = ["SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
# Calendar features are known in advance over the forecast horizon (exogenous variables, last variates)
KNOWN_COVARIATES = ["hour_sin", "hour_cos", "month_sin", "month_cos"]


def build_windows(series: np.ndarray, origins: np.ndarray, context_length: int, extra: int = 0) -> np.ndarray:
    '''
    Gather, for every origin t, the values from t - context_length + 1 to t + extra.

    Args:
        series (np.ndarray): (C, T) array.
        origins (np.ndarray): Indices of the forecast origins.
        context_length (int): Number of past steps (t included).
        extra (int): Number of future steps to append (for known covariates).

    Returns:
        np.ndarray: (B, C, T_ctx) array.
    '''
    offsets = np.arange(-context_length + 1, extra + 1)
    idx = origins[:, None] + offsets[None, :]
    return series[:, idx].transpose(1, 0, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Toto-Open-Base-1.0")
    parser.add_argument("--context", type=int, default=512, help="Context length in hours")
    parser.add_argument("--covariates", action="store_true", help="Use exogenous past covariates and calendar known covariates")
    parser.add_argument("--num-samples", type=int, default=256, help="Sampled trajectories per origin (quantiles are computed from them)")
    parser.add_argument("--batch-size", type=int, default=16, help="Origins per forward pass")
    # Effective batch = batch_size * samples_per_batch * variates: lower it with --covariates to stay in memory
    parser.add_argument("--samples-per-batch", type=int, default=256, help="Trajectories sampled per forward pass")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: cuda if available, else cpu)")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N origins (smoke test)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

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

    columns = [TARGET] + (PAST_COVARIATES + KNOWN_COVARIATES if args.covariates else [])
    num_exogenous = len(KNOWN_COVARIATES) if args.covariates else 0
    values = df[columns].to_numpy(dtype=np.float32).T
    known_cov = df[KNOWN_COVARIATES].to_numpy(dtype=np.float32).T
    timestamps = (df["datetime"].astype("int64") // 10**9).to_numpy()
    # Every variate gets the same timestamps (hourly data)
    timestamps = np.broadcast_to(timestamps, values.shape)

    toto = Toto.from_pretrained(f"Datadog/{args.model}").to(device)
    forecaster = TotoForecaster(toto.model)

    medians, q10, q90 = [], [], []
    start = time.time()
    for i in range(0, len(origins), args.batch_size):
        batch = origins[i:i + args.batch_size]
        series = torch.from_numpy(build_windows(values, batch, args.context)).to(device)
        inputs = MaskedTimeseries(
            series=series,
            padding_mask=torch.ones_like(series, dtype=torch.bool),
            id_mask=torch.zeros_like(series, dtype=torch.int),  # all variates belong to the same multivariate series
            timestamp_seconds=torch.from_numpy(build_windows(timestamps, batch, args.context)).to(device),
            time_interval_seconds=torch.full(series.shape[:2], 3600, device=device, dtype=torch.int),
            num_exogenous_variables=num_exogenous,
        )
        future_exogenous = None
        if args.covariates:
            future_exogenous = torch.from_numpy(build_windows(known_cov, batch + HORIZON, HORIZON)).to(device)
        with torch.inference_mode():
            forecast = forecaster.forecast(
                inputs,
                prediction_length=HORIZON,
                num_samples=args.num_samples,
                samples_per_batch=args.samples_per_batch,
                future_exogenous_variables=future_exogenous,
            )
        # PM2.5 is the first variate
        medians.append(forecast.median[:, 0, :].cpu().numpy())
        q10.append(forecast.quantile(0.1)[:, 0, :].cpu().numpy())
        q90.append(forecast.quantile(0.9)[:, 0, :].cpu().numpy())
        print(f"  {min(i + args.batch_size, len(origins))}/{len(origins)} origins ({time.time() - start:.0f}s)", flush=True)
    elapsed = time.time() - start

    y_pred = np.concatenate(medians)
    y_q10, y_q90 = np.concatenate(q10), np.concatenate(q90)

    name = f"toto_ctx{args.context}" + ("_cov" if args.covariates else "")
    result = {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE_per_horizon": [float(np.sqrt(mean_squared_error(y_true[:, h], y_pred[:, h]))) for h in range(HORIZON)],
        "MAE_per_horizon": [float(mean_absolute_error(y_true[:, h], y_pred[:, h])) for h in range(HORIZON)],
        # Share of true values inside the 10%-90% quantile band (nominal: 80%)
        "coverage_80": float(np.mean((y_true >= y_q10) & (y_true <= y_q90))),
        "n_origins": int(len(origins)),
        "num_samples": args.num_samples,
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
        path = "results/toto_metrics.json"
        metrics = {}
        if os.path.exists(path):
            with open(path, "r") as f:
                metrics = json.load(f)
        metrics[name] = result
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
