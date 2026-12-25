'''
Sweep of patch length and stride for the patched Transformer, judged on the validation set only.

Every configuration keeps the other Optuna hyperparameters (results/patch_transformer_best_params.json), is trained
once (seed 0) on the training set with early stopping on validation, and is scored by its validation RMSE in µg/m³,
the metric reported on the test set (the log-space validation loss transferred poorly to the test set).
The test set is never used here: the chosen configuration then goes through the usual recipe in src/train.py.

Usage: python -m src.patch_sweep [--window 168]
'''

import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import (
    AirQualityLSTMDataset,
    add_lag_features,
    load_and_preprocess,
    scale_features,
    scale_target,
    split_X_y_seq,
    temporal_split,
)
from src.models.transformer import (
    build_transformer,
    target_stats_from_scalers,
    train_transformer,
)

HORIZON = 6
FEATURE_TO_DROP = ["datetime", "station", "No", "day", "year"]
# (patch_len, stride): no overlap (stride = patch_len), half overlap (current), and denser strides
CONFIGS = [(6, 6), (6, 3), (12, 12), (12, 6), (12, 3), (24, 24), (24, 12), (24, 6), (48, 24)]
OUT = "results/patch_sweep.json"
MAX_WINDOW = 168 # longest window compared: every configuration is scored on the origins this one can reach

parser = argparse.ArgumentParser()
parser.add_argument("--window", type=int, default=None, help="Input window in hours (default: the Optuna best)")
args = parser.parse_args()

# Same preprocessing as src/train.py (sequence models only)
df = add_lag_features(df=load_and_preprocess(location="Aotizhongxin"), target="PM2.5", lags=[1, 2, 3, 6, 12, 24], horizon=HORIZON)
train_df, val_df, test_df = [d.dropna().reset_index(drop=True) for d in temporal_split(df)]
lag_columns = [f"PM2.5_lag_{l}" for l in [1, 2, 3, 6, 12, 24]]
horizon_columns = [f"PM2.5_t+{l}" for l in range(1, HORIZON + 1)]
drop = FEATURE_TO_DROP + lag_columns + horizon_columns
(X_train, y_train), (X_val, y_val), (X_test, y_test) = [split_X_y_seq(d, to_drop=drop, include_PM10=False) for d in (train_df, val_df, test_df)]
X_train, X_val, _, scaler_seq = scale_features(X_train, X_val, X_test)
y_train, y_val, _, target_scaler = scale_target(np.log1p(y_train), np.log1p(y_val), np.log1p(y_test))
target_stats = target_stats_from_scalers(scaler_seq, target_scaler)

with open("results/patch_transformer_best_params.json", "r") as f:
    base_params = json.load(f)
window = args.window or base_params["window_size"]
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

results = json.load(open(OUT)) if os.path.exists(OUT) else {}
for patch_len, stride in CONFIGS:
    key = f"W{window}_P{patch_len}_S{stride}"
    if key in results:
        print(f"{key}: already done, skipped")
        continue
    if (window - patch_len) % stride != 0:
        print(f"{key}: window - patch_len not divisible by stride, skipped")
        continue

    params = dict(base_params, window_size=window, patch_len=patch_len, stride=stride)
    train_loader = DataLoader(AirQualityLSTMDataset(X=X_train, y=y_train, input_window=window, horizon=HORIZON), batch_size=64, shuffle=True)
    val_loader = DataLoader(AirQualityLSTMDataset(X=X_val, y=y_val, input_window=window, horizon=HORIZON), batch_size=64, shuffle=False)

    torch.manual_seed(0)
    model = build_transformer(params, n_features=X_train.shape[1], horizon=HORIZON, need_patch=True, target_stats=target_stats)
    start = time.time()
    history = train_transformer(
        model=model, train_loader=train_loader, val_loader=val_loader, n_epochs=40, lr=params["lr"], patience=10,
        device=device, recall=False, model_path="results/models/patch_sweep_tmp.pth", figure_path=None,
        weight_decay=params.get("weight_decay", 0.0), grad_clip=1.0, warmup_cosine=True,
    )

    # Validation metrics on the raw scale (µg/m³)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x_batch, y_batch in val_loader:
            preds.append(model(x_batch.to(device)).cpu().numpy())
            trues.append(y_batch.numpy())
    to_raw = lambda a: np.expm1(target_scaler.inverse_transform(a.reshape(-1, 1)).reshape(a.shape))
    # Score every window on the same origins: a shorter window starts earlier in the validation period
    # (and Dec 2015 is very polluted), so drop its first MAX_WINDOW - window origins
    skip = MAX_WINDOW - window
    y_pred, y_true = to_raw(np.concatenate(preds))[skip:], to_raw(np.concatenate(trues))[skip:]
    err = y_pred - y_true
    results[key] = {
        "window_size": window, "patch_len": patch_len, "stride": stride,
        "n_patches": (window - patch_len) // stride + 1,
        "val_origins": len(y_true),
        "val_loss": float(min(history["val_loss"])), # log space, on all the windows of this configuration
        "best_epoch": history["best_epoch"],
        "val_RMSE": float(np.sqrt((err ** 2).mean())),
        "val_MAE": float(np.abs(err).mean()),
        "val_RMSE_per_horizon": np.sqrt((err ** 2).mean(axis=0)).round(2).tolist(),
        "val_bias": float(err.mean()),
        "train_seconds": round(time.time() - start, 1),
    }
    print(f"{key}: val RMSE {results[key]['val_RMSE']:.2f}, val loss {results[key]['val_loss']:.4f}", flush=True)
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)

if os.path.exists("results/models/patch_sweep_tmp.pth"):
    os.remove("results/models/patch_sweep_tmp.pth")

print("\nRanking by validation RMSE (µg/m³):")
for key, r in sorted(results.items(), key=lambda kv: kv[1]["val_RMSE"]):
    print(f"  {key:16s} RMSE {r['val_RMSE']:6.2f}  MAE {r['val_MAE']:6.2f}  loss {r['val_loss']:.4f}  ({r['n_patches']} patches, {r['train_seconds']:.0f}s)")
