'''
Ablation: point-wise Transformer with log1p(PM2.5) as input.

The point-wise Transformer predicts log1p(PM2.5) but receives raw (standardised) PM2.5 as input, so it has to learn
the log mapping itself. On the test set it over-predicts at t+1 when PM2.5 is high (+8 % in relative terms
around 200 µg/m³) and under-predicts slightly on clean hours: a level-dependent calibration error.
Hypothesis: that error comes from the input/output scale mismatch. This script retrains the same model
(same hyperparameters, same recipe and seeds as src/train.py) with log1p applied to the PM2.5 input column only.

This hypothesis was formed by analysing the test set, so the result is reported as an ablation, not as model selection.
Nothing of the main results is overwritten: outputs go to results/log_input_experiment.json and
results/predictions/transformer_loginput_*.npy.

Usage: python -m src.log_input_experiment
'''

import json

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
from src.models.transformer import build_transformer, train_transformer

HORIZON = 6
SEEDS = [0, 1, 2]
NAME = "transformer_loginput"
FEATURE_TO_DROP = ["datetime", "station", "No", "day", "year"]

# Same preprocessing as src/train.py (sequence models)
df = add_lag_features(df=load_and_preprocess(location="Aotizhongxin"), target="PM2.5", lags=[1, 2, 3, 6, 12, 24], horizon=HORIZON)
train_df, val_df, test_df = [d.dropna().reset_index(drop=True) for d in temporal_split(df)]
lag_columns = [f"PM2.5_lag_{l}" for l in [1, 2, 3, 6, 12, 24]]
horizon_columns = [f"PM2.5_t+{l}" for l in range(1, HORIZON + 1)]
drop = FEATURE_TO_DROP + lag_columns + horizon_columns
(X_train, y_train), (X_val, y_val), (X_test, y_test) = [split_X_y_seq(d, to_drop=drop, include_PM10=False) for d in (train_df, val_df, test_df)]

# The only change: the PM2.5 input is in the same space as the target
for X in (X_train, X_val, X_test):
    X["PM2.5"] = np.log1p(X["PM2.5"])

X_train, X_val, X_test, _ = scale_features(X_train, X_val, X_test)
y_train, y_val, y_test, target_scaler = scale_target(np.log1p(y_train), np.log1p(y_val), np.log1p(y_test))
to_raw = lambda a: np.expm1(target_scaler.inverse_transform(a.reshape(-1, 1)).reshape(a.shape))

with open("results/transformer_best_params.json", "r") as f:
    params = json.load(f)
window = params["window_size"]
device = "cuda" if torch.cuda.is_available() else "cpu" # same device as src/train.py for the point-wise Transformer

make_loader = lambda X, y, shuffle: DataLoader(AirQualityLSTMDataset(X=X, y=y, input_window=window, horizon=HORIZON), batch_size=64, shuffle=shuffle)
train_loader, val_loader = make_loader(X_train, y_train, True), make_loader(X_val, y_val, False)
train_val_loader = make_loader(np.concatenate([X_train, X_val], axis=0), np.concatenate([y_train, y_val], axis=0), True)
test_loader = make_loader(X_test, y_test, False)
training_kwargs = dict(n_epochs=40, lr=params["lr"], patience=10, device=device, recall=False,
                       weight_decay=params.get("weight_decay", 0.0), grad_clip=1.0, warmup_cosine=True)


def predict(model, loader):
    model.to(device)
    model.eval()
    with torch.no_grad():
        preds = [model(x.to(device)).cpu().numpy() for x, _ in loader]
        trues = [y.numpy() for _, y in loader]
    return np.concatenate(preds), np.concatenate(trues) # scaled log space


runs = []
for seed in SEEDS:
    # 1. Train on train, early stopping on val: number of epochs and validation scores
    torch.manual_seed(seed)
    model = build_transformer(params, n_features=X_train.shape[1], horizon=HORIZON, need_patch=False)
    history = train_transformer(model=model, train_loader=train_loader, val_loader=val_loader,
                                model_path=f"results/models/{NAME}_seed{seed}.pth", figure_path=None, **training_kwargs)
    val_pred, val_true = [to_raw(a) for a in predict(model, val_loader)]
    # 2. Refit on train + val for that number of epochs
    torch.manual_seed(seed)
    model = build_transformer(params, n_features=X_train.shape[1], horizon=HORIZON, need_patch=False)
    train_transformer(model=model, train_loader=train_val_loader, val_loader=None, model_path=f"results/models/{NAME}_seed{seed}.pth",
                      figure_path=None, fixed_epochs=history["best_epoch"], **training_kwargs)
    test_scaled, test_true = predict(model, test_loader)
    test_pred, test_true = to_raw(test_scaled), to_raw(test_true)
    runs.append({
        "seed": seed, "val_loss": float(min(history["val_loss"])), "epochs": history["best_epoch"],
        "val_RMSE": float(np.sqrt(((val_pred - val_true) ** 2).mean())),
        "test_RMSE": float(np.sqrt(((test_pred - test_true) ** 2).mean())),
        "test_MAE": float(np.abs(test_pred - test_true).mean()),
        "scaled": test_scaled, "true": test_true,
    })
    print(f"seed {seed}: val loss {runs[-1]['val_loss']:.4f}, val RMSE {runs[-1]['val_RMSE']:.2f}, test RMSE {runs[-1]['test_RMSE']:.2f}", flush=True)

# Same rule as src/train.py: average of the seeds (SeedEnsemble averages in the scaled log space)
ens_pred, ens_true = to_raw(np.mean([r["scaled"] for r in runs], axis=0)), runs[0]["true"]
np.save(f"results/predictions/{NAME}_y_pred.npy", ens_pred)
np.save(f"results/predictions/{NAME}_y_true.npy", ens_true)
out = {
    "ensemble_seeds": SEEDS, "RMSE": float(np.sqrt(((ens_pred - ens_true) ** 2).mean())), "MAE": float(np.abs(ens_pred - ens_true).mean()),
    "RMSE_mean": float(np.mean([r["test_RMSE"] for r in runs])), "RMSE_std": float(np.std([r["test_RMSE"] for r in runs])),
    "runs": [{k: v for k, v in r.items() if k not in ("scaled", "true")} for r in runs],
}
with open("results/log_input_experiment.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
