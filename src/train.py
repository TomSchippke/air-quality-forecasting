import argparse
import json
import os

import joblib
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader

from src.data import (
    AirQualityLSTMDataset,
    add_lag_features,
    load_and_preprocess,
    scale_features,
    scale_target,
    split_X_y_rf,
    split_X_y_seq,
    temporal_split,
)
from src.models.baselines import train_random_forest, train_ridge
from src.models.lstm import LSTMForecaster, tune_lstm
from src.models.transformer import (
    SeedEnsemble,
    build_transformer,
    rescore_candidates,
    target_stats_from_scalers,
    train_transformer,
    tune_transformer,
)

############################### GLOBAL PARAMETERS ###############################

HORIZON = 6
INCLUDE_PM10 = False
TUNE_LSTM = False # default: reuse the saved hyperparameters; --tune-lstm reruns Optuna
TUNE_TRANSFORMER = False # same, with --tune-transformer
NEED_PATCH = False # True: the Transformer section trains the patched Transformer (saved as "patch_transformer")
TRAIN_LSTM = True # False: keep the saved LSTM model and results untouched
FEATURE_TO_DROP = ["datetime", "station", "No", "day", "year"]

# Command-line overrides, e.g. `python -m src.train --need-patch --tune-transformer --skip-lstm`
parser = argparse.ArgumentParser()
parser.add_argument("--need-patch", action="store_true", help="Train the patched Transformer instead of the point-wise one")
parser.add_argument("--tune-transformer", action="store_true", help="Run Optuna for the (patched) Transformer")
parser.add_argument("--skip-lstm", action="store_true", help="Do not retrain nor re-evaluate the LSTM")
parser.add_argument("--skip-transformer", action="store_true", help="Do not retrain nor re-evaluate the (patched) Transformer")
parser.add_argument("--rescore-top-k", type=int, default=0, help="Transformer: re-score the top-k saved Optuna trials over SEEDS and keep the best mean val RMSE")
parser.add_argument("--rescore-lstm-top-k", type=int, default=0, help="LSTM: same re-scoring, from results/lstm_optuna_trials.json")
parser.add_argument("--tune-lstm", action="store_true", help="Run Optuna for the LSTM, even with --rescore-lstm-top-k (then re-scores the new trials)")
parser.add_argument("--lstm-recipe", choices=["adam", "shared"], default="shared",
                    help="adam: Adam, constant LR, batch 16, scored on the log loss; shared: the Transformers' recipe and RMSE objective")
parser.add_argument("--reuse-seed-models", action="store_true", help="Load the saved per-seed models instead of training them (rebuilds the seed ensemble)")
parser.add_argument("--residual", action="store_true", help="Point-wise Transformer anchored on y(t): predicts the change from the last value (saved as \"transformer_residual\")")
args = parser.parse_args()
NEED_PATCH = NEED_PATCH or args.need_patch
TUNE_TRANSFORMER = TUNE_TRANSFORMER or args.tune_transformer
TRAIN_LSTM = TRAIN_LSTM and not args.skip_lstm
TRAIN_TRANSFORMER = not args.skip_transformer
RESIDUAL = args.residual and not NEED_PATCH # the patched Transformer is already anchored (residual=True by default)
TRANSFORMER_NAME = "patch_transformer" if NEED_PATCH else ("transformer_residual" if RESIDUAL else "transformer")

# Training protocol shared by every network (LSTM, Transformer, patched Transformer):
# - same data as the Random Forest: epochs chosen on val, then refit on train + val;
# - several seeds, averaged into one model (SeedEnsemble): the reported score does not depend on a lucky seed.
# Optimiser recipe, shared by default: AdamW (weight decay tuned), warmup + cosine schedule, gradient clipping,
# batch of 64. `--lstm-recipe adam` keeps the LSTM's original recipe (Adam, constant LR, batch of 16) as an ablation.
SEEDS = [0, 1, 2]


############################### LOAD AND PROCESS THE DATA ###############################

df = load_and_preprocess(
    location="Aotizhongxin"
)

df = add_lag_features(
    df=df,
    target="PM2.5",
    lags=[1,2,3,6,12,24],
    horizon=HORIZON
)

train_df, val_df, test_df = temporal_split(df)

train_df = train_df.dropna().reset_index(drop=True)
val_df = val_df.dropna().reset_index(drop=True)
test_df = test_df.dropna().reset_index(drop=True)


### seq data
lag_columns = [f"PM2.5_lag_{l}" for l in [1, 2, 3, 6, 12, 24]]
horizon_columns = [f"PM2.5_t+{l}" for l in range(1, HORIZON + 1)]
X_train_seq, y_train_seq = split_X_y_seq(train_df, to_drop=FEATURE_TO_DROP + lag_columns + horizon_columns, include_PM10=INCLUDE_PM10)
X_val_seq, y_val_seq = split_X_y_seq(val_df, to_drop=FEATURE_TO_DROP + lag_columns + horizon_columns, include_PM10=INCLUDE_PM10)
X_test_seq, y_test_seq = split_X_y_seq(test_df, to_drop=FEATURE_TO_DROP + lag_columns + horizon_columns, include_PM10=INCLUDE_PM10)

### rf data
X_train_rf, y_train_rf = split_X_y_rf(train_df, horizon_columns=horizon_columns, include_PM10=INCLUDE_PM10)
X_val_rf, y_val_rf = split_X_y_rf(val_df, horizon_columns=horizon_columns, include_PM10=INCLUDE_PM10)
X_test_rf, y_test_rf = split_X_y_rf(test_df, horizon_columns=horizon_columns, include_PM10=INCLUDE_PM10)


X_train_rf, X_val_rf, X_test_rf, scaler_rf = scale_features(X_train_rf, X_val_rf, X_test_rf)
X_train_seq, X_val_seq, X_test_seq, scaler_seq = scale_features(X_train_seq, X_val_seq, X_test_seq)

y_train_rf, y_val_rf, y_test_rf, target_scaler_rf = scale_target(y_train_rf, y_val_rf, y_test_rf)

# Apply log1p transformation for sequence models
y_train_seq = np.log1p(y_train_seq)
y_val_seq = np.log1p(y_val_seq)
y_test_seq = np.log1p(y_test_seq)
y_train_seq, y_val_seq, y_test_seq, target_scaler_seq = scale_target(y_train_seq, y_val_seq, y_test_seq)

os.makedirs("results/scalers", exist_ok=True)
joblib.dump(scaler_rf, "results/scalers/scaler_rf.joblib")
joblib.dump(scaler_seq, "results/scalers/scaler_seq.joblib")
joblib.dump(target_scaler_rf, "results/scalers/target_scaler_rf.joblib")
joblib.dump(target_scaler_seq, "results/scalers/target_scaler_seq.joblib")

# Sequence datasets and loaders are built later, once each network's window size is known

print("=========================================")
print(f"Random Forest Features are ({len(scaler_rf.feature_names_in_)}) : {list(scaler_rf.feature_names_in_)}")
print(f"LSTM / Transformers Features are ({len(scaler_seq.feature_names_in_)}) : {list(scaler_seq.feature_names_in_)}")
print("=========================================")
print("End of data preprocessing")
print("=========================================")


############################### MODEL TRAINING ###############################

## Random forest model
rf_model = train_random_forest(
    X_test_train=np.concatenate([X_train_rf, X_val_rf], axis=0),
    y_test_train=np.concatenate([y_train_rf, y_val_rf], axis=0),
    horizon=HORIZON,
    recall=True # load results/models/random_forest_best.joblib if it exists; delete it to rerun the grid search
)

## Linear baseline: ridge on the same features and data as the forest (fast, always retrained)
ridge_model = train_ridge(
    np.concatenate([X_train_rf, X_val_rf], axis=0),
    np.concatenate([y_train_rf, y_val_rf], axis=0),
    horizon=HORIZON,
)

target_stats = target_stats_from_scalers(scaler_seq, target_scaler_seq) # target scaler statistics (and inputs of the patched Transformer)
to_raw = lambda a: np.expm1(target_scaler_seq.inverse_transform(a.reshape(-1, 1)).reshape(a.shape)) # scaled log space -> µg/m³


def train_seed_ensemble(name: str, params: dict, build_fn, recipe: dict, device: str, figure_path: str = None):
    """
    Train one network per seed with the shared protocol, and average them into one model.

    For each seed: train on train with early stopping on val (gives the number of epochs and the validation
    RMSE), then refit a fresh model on train + val for that number of epochs. The refits are averaged (SeedEnsemble).
    With --reuse-seed-models, the saved refits are loaded instead of trained.

    Returns:
        tuple[SeedEnsemble, list[dict]]: The averaged model, and one dict per seed (seed, val loss, val RMSE, epochs, model).
    """
    window = params["window_size"]
    training_kwargs = dict(
        n_epochs=40, # also the length of the lr schedule, identical in the val run and in the refit
        lr=params["lr"],
        patience=10,
        device=device,
        recall=False,
        weight_decay=params.get("weight_decay", 0.0),
        grad_clip=recipe["grad_clip"],
        warmup_cosine=recipe["warmup_cosine"],
    )
    make_loader = lambda X, y, shuffle: DataLoader(AirQualityLSTMDataset(X=X, y=y, input_window=window, horizon=HORIZON), batch_size=recipe["batch_size"], shuffle=shuffle)
    train_loader, val_loader = make_loader(X_train_seq, y_train_seq, True), make_loader(X_val_seq, y_val_seq, False)
    # Train and val are consecutive in time, so the concatenation is one continuous series (as for the Random Forest)
    train_val_loader = make_loader(np.concatenate([X_train_seq, X_val_seq], axis=0), np.concatenate([y_train_seq, y_val_seq], axis=0), True)

    previous_seeds = {}
    if args.reuse_seed_models and os.path.exists(f"results/{name}_seeds.json"):
        with open(f"results/{name}_seeds.json", "r") as f:
            previous_seeds = {run["seed"]: run for run in json.load(f)["runs"]}

    seed_runs = []
    for seed in SEEDS:
        if args.reuse_seed_models:
            # The saved per-seed models are the refits on train + val: load them, keep the validation scores of their run
            model = build_fn(params)
            model.load_state_dict(torch.load(f"results/models/{name}_seed{seed}.pth", map_location="cpu", weights_only=True))
            prev = previous_seeds.get(seed, {})
            seed_runs.append({"seed": seed, "best_val_loss": prev.get("val_loss"), "val_RMSE": prev.get("val_RMSE"), "epochs": prev.get("epochs"), "model": model})
            continue
        # 1. Train on train, early stopping on val: gives the number of epochs
        torch.manual_seed(seed)
        model = build_fn(params)
        history = train_transformer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            model_path=f"results/models/{name}_seed{seed}.pth",
            figure_path=figure_path if seed == SEEDS[0] else None,
            **training_kwargs
        )
        model.eval()
        with torch.no_grad():
            val_pred = np.concatenate([model(x.to(device)).cpu().numpy() for x, _ in val_loader])
            val_true = np.concatenate([y.numpy() for _, y in val_loader])
        val_rmse = float(np.sqrt(mean_squared_error(to_raw(val_true), to_raw(val_pred)))) # µg/m³, before the refit
        # 2. Refit a fresh model on train + val for that number of epochs
        torch.manual_seed(seed)
        model = build_fn(params)
        train_transformer(
            model=model,
            train_loader=train_val_loader,
            val_loader=None,
            model_path=f"results/models/{name}_seed{seed}.pth",
            figure_path=None,
            fixed_epochs=history["best_epoch"],
            **training_kwargs
        )
        seed_runs.append({"seed": seed, "best_val_loss": min(history["val_loss"]), "val_RMSE": val_rmse, "epochs": history["best_epoch"], "model": model})

    # Average the seeds into one model: no seed is picked, so the score is not a lucky (or unlucky) draw
    ensemble = SeedEnsemble([run["model"] for run in seed_runs])
    torch.save(ensemble.state_dict(), f"results/models/{name}_best.pth")
    print(f"{name}: seed ensemble of {len(seed_runs)} models (seeds {SEEDS})")
    return ensemble, seed_runs


def rescore_saved_trials(name: str, top_k: int, build_fn, recipe: dict, device: str, max_window: int) -> dict:
    """
    Re-score the top_k saved Optuna trials of a network over SEEDS (validation only) and save the winner's parameters.
    """
    with open(f"results/{name}_optuna_trials.json", "r") as f:
        optuna_trials = json.load(f)
    best_params, scores = rescore_candidates(
        candidates=optuna_trials,
        X_train=X_train_seq,
        y_train=y_train_seq,
        X_val=X_val_seq,
        y_val=y_val_seq,
        n_features=X_train_seq.shape[1],
        horizon=HORIZON,
        seeds=SEEDS,
        top_k=top_k,
        device=device,
        target_stats=target_stats,
        recipe=recipe,
        build_fn=build_fn,
        max_window=max_window,
    )
    with open(f"results/{name}_best_params.json", "w") as f:
        json.dump(best_params, f, indent=4)
    with open(f"results/{name}_rescore.json", "w") as f:
        json.dump(scores, f, indent=2)
    return best_params


## LSTM model
# Default: the Transformers' recipe ("shared"), which beat the original Adam recipe on validation
# (mean RMSE over 3 seeds: 58.36 vs 58.88). Same protocol too: refit on train + val, average of SEEDS.
LSTM_RECIPES = {
    "adam": {"batch_size": 16, "grad_clip": None, "warmup_cosine": False},
    "shared": {"batch_size": 64, "grad_clip": 1.0, "warmup_cosine": True, "tune_weight_decay": True}, # = TRANSFORMER_RECIPE
}
LSTM_RECIPE = LSTM_RECIPES[args.lstm_recipe]
lstm_space = lambda trial: { # same search space as tune_lstm
    "lr": trial.suggest_float("lr", 1e-6, 1e-2, log=True),
    "hidden_size": trial.suggest_categorical("hidden_size", [16, 32, 64, 128]),
    "num_layers": trial.suggest_int("num_layers", 1, 4),
    "dropout": trial.suggest_float("dropout", 0.3, 0.5),
    "window_size": trial.suggest_categorical("window_size", [6, 12, 18, 24]),
}
LSTM_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
build_lstm = lambda params: LSTMForecaster(
    n_features=X_train_seq.shape[1],
    hidden_size=params["hidden_size"],
    num_layers=params["num_layers"],
    horizon=HORIZON,
    dropout=params["dropout"],
)
if TRAIN_LSTM:
    if args.lstm_recipe == "shared" and (args.tune_lstm or (TUNE_LSTM and not args.rescore_lstm_top_k)):
        # Same recipe and objective (validation RMSE in µg/m³) as the Transformers
        best_lstm_params = tune_transformer(
            X_train=X_train_seq, y_train=y_train_seq, X_val=X_val_seq, y_val=y_val_seq,
            n_features=X_train_seq.shape[1], horizon=HORIZON, n_trials=40, device=LSTM_DEVICE,
            target_stats=target_stats, recipe=LSTM_RECIPE, name="lstm", space_fn=lstm_space, build_fn=build_lstm, max_window=24,
        )
        with open("results/lstm_best_params.json", "w") as f:
            json.dump(best_lstm_params, f, indent=4)
    if args.rescore_lstm_top_k > 0:
        # Optuna scores each LSTM trial with one seed: re-score the best ones over SEEDS
        best_lstm_params = rescore_saved_trials("lstm", args.rescore_lstm_top_k, build_lstm, LSTM_RECIPE, LSTM_DEVICE, max_window=24)
    elif args.lstm_recipe == "shared" and (args.tune_lstm or TUNE_LSTM):
        pass # tuned above
    elif args.tune_lstm or TUNE_LSTM:
        best_lstm_params = tune_lstm(
            X_train=X_train_seq,
            y_train=y_train_seq,
            X_val=X_val_seq,
            y_val=y_val_seq,
            n_features=X_train_seq.shape[1],
            horizon=HORIZON,
            n_trials=40
        )
        with open("results/lstm_best_params.json", "w") as f:
            json.dump(best_lstm_params, f, indent=4)
    else:
        try:
            with open("results/lstm_best_params.json", "r") as f:
                best_lstm_params = json.load(f)
                print("Loaded Optuna best parameters for LSTM")
        except FileNotFoundError:
            print("No Optuna parameters found, using default LSTM architecture")
            best_lstm_params = {"hidden_size": 128, "num_layers": 2, "dropout": 0.4, "lr": 1e-4, "window_size": 48}
    best_lstm_params.setdefault("window_size", 48)
    lstm_model, lstm_seed_runs = train_seed_ensemble("lstm", best_lstm_params, build_lstm, LSTM_RECIPE, LSTM_DEVICE, figure_path="results/figures/lstm_loss_curve.png")


## Transformer model (point-wise or patched, see NEED_PATCH)
params_path = f"results/{TRANSFORMER_NAME}_best_params.json"
TRANSFORMER_RECIPE = {"batch_size": 64, "grad_clip": 1.0, "warmup_cosine": True, "tune_weight_decay": True} # same recipe for both Transformers
# The patched Transformer encodes every channel separately: about 3x faster on Apple GPU (MPS) than on CPU
trans_device = "cuda" if torch.cuda.is_available() else "cpu"
if NEED_PATCH and torch.backends.mps.is_available():
    trans_device = "mps"
build_trans = lambda params: build_transformer({**params, "residual": True} if RESIDUAL else params, n_features=X_train_seq.shape[1], horizon=HORIZON, need_patch=NEED_PATCH, target_stats=target_stats)
if TRAIN_TRANSFORMER:
    if TUNE_TRANSFORMER:
        best_trans_params = tune_transformer(
            name=TRANSFORMER_NAME,
            build_fn=build_trans,
            X_train=X_train_seq,
            y_train=y_train_seq,
            X_val=X_val_seq,
            y_val=y_val_seq,
            n_features=X_train_seq.shape[1],
            horizon=HORIZON,
            n_trials=40, # same budget for both Transformers
            need_patch=NEED_PATCH,
            target_stats=target_stats,
            recipe=TRANSFORMER_RECIPE,
            device=trans_device
        )
        with open(params_path, "w") as f:
            json.dump(best_trans_params, f, indent=4)
    if args.rescore_top_k > 0:
        # A single-seed Optuna score is mostly noise: re-score the best trials over SEEDS
        best_trans_params = rescore_saved_trials(TRANSFORMER_NAME, args.rescore_top_k, build_trans, TRANSFORMER_RECIPE, trans_device, max_window=168 if NEED_PATCH else 30)
    elif not TUNE_TRANSFORMER:
        try:
            with open(params_path, "r") as f:
                best_trans_params = json.load(f)
                print(f"Loaded Optuna best parameters for {TRANSFORMER_NAME}")
        except FileNotFoundError:
            print(f"No Optuna parameters found, using default {TRANSFORMER_NAME} architecture")
            best_trans_params = {"d_model": 128, "nhead": 8, "num_layers": 2, "dropout": 0.3, "lr": 1e-5, "window_size": 48}
            if NEED_PATCH:
                best_trans_params = {"d_model": 64, "nhead": 4, "num_layers": 2, "dropout": 0.2, "lr": 1e-3, "window_size": 96, "patch_len": 16, "use_covariates": True}
    best_trans_params.setdefault("window_size", 48)
    if RESIDUAL:
        best_trans_params["residual"] = True
        with open(params_path, "w") as f:
            json.dump(best_trans_params, f, indent=4)
    transformer_model, seed_runs = train_seed_ensemble(TRANSFORMER_NAME, best_trans_params, build_trans, TRANSFORMER_RECIPE, trans_device, figure_path=f"results/figures/{TRANSFORMER_NAME}_loss_curve.png")


############################### QUICK MODEL EVALUATION ###############################

print("=========================================")
print("Starting model evaluation...")
print("=========================================")


# Update the saved metrics rather than overwrite them: models that were not retrained keep their results
metrics = {}
if os.path.exists("results/metrics.json"):
    with open("results/metrics.json", "r") as f:
        metrics = json.load(f)

def compute_and_save(y_true, y_pred, model_name: str, scaler=None, is_log_target=False) -> dict:
    '''
    Compute RMSE and MAE and save the predictions and true values.

    Args:
        y_true (np.ndarray): True values.
        y_pred (np.ndarray): Predicted values.
        model_name (str): Name of the model.
        scaler: The scaler used to unscale the data.

    Returns:
        dict: Dictionary containing RMSE and MAE.
    '''
    import os
    os.makedirs("results/predictions", exist_ok=True)
    
    if scaler is not None:
        if scaler.n_features_in_ == 1 and len(y_true.shape) == 2 and y_true.shape[1] > 1:
            orig_shape_true = y_true.shape
            orig_shape_pred = y_pred.shape
            y_true = scaler.inverse_transform(y_true.flatten().reshape(-1, 1)).reshape(orig_shape_true)
            y_pred = scaler.inverse_transform(y_pred.flatten().reshape(-1, 1)).reshape(orig_shape_pred)
        else:
            y_true = scaler.inverse_transform(y_true)
            y_pred = scaler.inverse_transform(y_pred)

    if is_log_target:
        y_true = np.expm1(y_true)
        y_pred = np.expm1(y_pred)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    np.save(f"results/predictions/{model_name}_y_true.npy", y_true)
    np.save(f"results/predictions/{model_name}_y_pred.npy", y_pred)
    return {"RMSE": rmse, "MAE": mae}


### Random Forest evaluation
y_pred_rf = rf_model.predict(X_test_rf)
metrics["random_forest"] = compute_and_save(y_test_rf, y_pred_rf, "rf", target_scaler_rf)

### Ridge evaluation
metrics["ridge"] = compute_and_save(y_test_rf, ridge_model.predict(X_test_rf), "ridge", target_scaler_rf)

print("Generating Random Forest Feature Importance plot...")
import matplotlib.pyplot as plt

feature_names = scaler_rf.feature_names_in_
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]
top_n = 20
top_indices = indices[:top_n]

plt.figure(figsize=(12, 8))
plt.title(f"Random Forest - Top {top_n} Feature Importances", fontsize=16, fontweight="bold")
bars = plt.bar(range(top_n), importances[top_indices], align="center", color="#2ecc71", edgecolor="black", alpha=0.8)
plt.xticks(range(top_n), [feature_names[i] for i in top_indices], rotation=45, ha="right", fontsize=11)
plt.ylabel("Importance Score", fontsize=12, fontweight="bold")

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.002, round(yval, 3), ha='center', va='bottom', fontsize=9, rotation=45)

plt.tight_layout()
plt.grid(axis='y', alpha=0.3)
os.makedirs("results/figures", exist_ok=True)
plt.savefig("results/figures/rf_feature_importance.png")
plt.close()
print("Saved Random Forest Feature Importance plot to results/figures/rf_feature_importance.png")



### Naive Baseline evaluation
y_true_naive = test_df[horizon_columns].values
y_pred_naive = np.tile(test_df[["PM2.5"]].values, (1, HORIZON))
metrics["naive"] = compute_and_save(y_true_naive, y_pred_naive, "naive", scaler=None)


def evaluate_seed_ensemble(name: str, model, seed_runs: list[dict], window: int, device: str) -> None:
    """
    Test metrics of the averaged model (saved as the model's predictions) and of every seed, to show the seed spread.
    """
    test_loader = DataLoader(AirQualityLSTMDataset(X=X_test_seq, y=y_test_seq, input_window=window, horizon=HORIZON), batch_size=64, shuffle=False)
    predict = lambda m: np.concatenate([m.to(device).eval()(x.to(device)).detach().cpu().numpy() for x, _ in test_loader])
    with torch.no_grad():
        y_true = np.concatenate([y.numpy() for _, y in test_loader])
        metrics[name] = compute_and_save(y_true, predict(model), name, target_scaler_seq, is_log_target=True)
        y_true_raw = to_raw(y_true)
        seed_metrics = []
        for run in seed_runs:
            y_pred_seed = to_raw(predict(run["model"]))
            seed_metrics.append({
                "seed": run["seed"],
                "val_loss": run["best_val_loss"],
                "val_RMSE": run["val_RMSE"],
                "epochs": run["epochs"],
                "RMSE": float(np.sqrt(mean_squared_error(y_true_raw, y_pred_seed))),
                "MAE": float(mean_absolute_error(y_true_raw, y_pred_seed)),
            })
    with open(f"results/{name}_seeds.json", "w") as f:
        json.dump({
            "ensemble": dict(metrics[name], seeds=SEEDS), # the reported model: average of the seeds
            "runs": seed_metrics,
            "RMSE_mean": float(np.mean([m["RMSE"] for m in seed_metrics])),
            "RMSE_std": float(np.std([m["RMSE"] for m in seed_metrics])),
            "MAE_mean": float(np.mean([m["MAE"] for m in seed_metrics])),
            "MAE_std": float(np.std([m["MAE"] for m in seed_metrics])),
        }, f, indent=2)


### LSTM evaluation
if TRAIN_LSTM:
    evaluate_seed_ensemble("lstm", lstm_model, lstm_seed_runs, best_lstm_params["window_size"], LSTM_DEVICE)

### Transformer evaluation
if TRAIN_TRANSFORMER:
    evaluate_seed_ensemble(TRANSFORMER_NAME, transformer_model, seed_runs, best_trans_params["window_size"], "cuda" if torch.cuda.is_available() else "cpu")


### Save 
with open("results/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("=========================================")
print("Metrics : ")
print("=========================================")

for model, metric in metrics.items():
    print(f"{model}: RMSE={metric['RMSE']}, MAE={metric['MAE']}")

print("=========================================")
print("End of model evaluation")
print("=========================================")
