'''
This is 
'''

import copy
import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import optuna
import optuna.visualization.matplotlib as optuna_vis
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data import AirQualityLSTMDataset


class PositionalEncoding(nn.Module):
    '''
    Positional encoding adds information about the position of each token in the sequence.
    This is done by adding a vector of sines and cosines to the input embeddings.
    The formula for positional encoding is:
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    where pos is the position of the token in the sequence and i is the dimension of the vector.
    '''

    def __init__(self, d_model: int, max_len: int = 500): 
        """
        Initialize the positional encoding.

        Args:
            d_model (int): Dimension of the model.
            max_len (int): Maximum length of the sequence.
        """
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # register_buffer used to store a non trainable matrix 


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the positional encoding.

        Args:
            x (torch.Tensor): Input tensor of shape (batch, seq_len, d_model).

        Returns:
            torch.Tensor: Output tensor of shape (batch, seq_len, d_model).
        """
        return x + self.pe[:, : x.size(1)]


class TransformerForecaster(nn.Module):

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        horizon: int = 6,
        dropout: float = 0.2,
        residual: bool = False,
        target_stats: dict = None,
    ):
        """
        Initialize the TransformerForecast.

        Args:
            n_features (int): Number of features.
            d_model (int): Dimension of the model. Should be divisible by nhead.
            nhead (int): Number of heads.
            num_layers (int): Number of layers.
            dim_feedforward (int): Dimension of the feedforward network.
            horizon (int): Number of timesteps to predict.
            dropout (float): Dropout rate.
            residual (bool): Whether to predict the change from the last observed value y(t) instead of the value
                itself (anchored on y(t), as the patched Transformer). Persistence is then the starting point.
            target_stats (dict): Required with residual (see target_stats_from_scalers), to move y(t) to the target space.
        """
        super().__init__()

        self.residual = residual
        if residual:
            assert target_stats is not None, "residual=True needs target_stats"
            self.target_idx = target_stats["target_idx"]
            for name in ["x_mean", "x_std", "y_mean", "y_std"]:
                self.register_buffer(name, torch.tensor(float(target_stats[name])))

        self.embedding = nn.Linear(n_features, d_model) # maps input features to d_model dimension
        self.pos_encoding = PositionalEncoding(d_model) # adds positional encoding to the input

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, # d_model / nhead dimension for each head
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True, # so inputs are in shape (batch, sequence, features) instead of (sequence, batch, features)
        )
        
        self.encoder = nn.TransformerEncoder( # no causal mask needed: the input window only contains past observations (t-W+1..t), targets are never fed in
            encoder_layer, 
            num_layers=num_layers # number of stacked encoder layers
        )

        self.fc = nn.Linear(d_model, horizon) # output linear layer


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the transformer.

        Args:
            x (torch.Tensor): Input tensor of shape (batch, input_window, n_features).

        Returns:
            torch.Tensor: Output tensor of shape (batch, horizon).
        """
        if self.residual:
            # y(t) in the target space: StandardScaler(log1p(PM2.5)), shape (batch, 1)
            last_value = torch.log1p((x[:, -1, self.target_idx] * self.x_std + self.x_mean).clamp(min=0))
            last_value = ((last_value - self.y_mean) / self.y_std).unsqueeze(-1)
        x = self.embedding(x)
        x = self.pos_encoding(x)
        x = self.encoder(x)
        last_step = x[:, -1, :]
        out = self.fc(last_step)
        if self.residual:
            return last_value + out # change from y(t): persistence is the starting point
        return out


class PatchTransformerForecaster(nn.Module):
    '''
    PatchTST-style Transformer (Nie et al., 2023):
    - one token = one patch of patch_len consecutive time steps of a single feature;
    - channel independence: every feature is patched and encoded separately, with shared weights;
    - RevIN: every window is normalised by its own mean and std, and the forecast is de-normalised
      with the statistics of the target's window;
    - residual (optional): the network predicts the change from the last observed value y(t),
      so persistence is the starting point and only the correction is learnt;
    - pre-LayerNorm encoder layers (norm_first), more stable to train than post-LN.
    The target channel is first moved to the target space (StandardScaler(log1p(PM2.5))) so that
    the forecast can be de-normalised with its statistics.
    '''

    def __init__(
        self,
        n_features: int,
        target_stats: dict,
        input_window: int = 96,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        horizon: int = 6,
        dropout: float = 0.2,
        use_covariates: bool = True,
        residual: bool = True,
    ):
        """
        Initialize the PatchTransformerForecaster.

        Args:
            n_features (int): Number of features.
            target_stats (dict): Index of the target in the features and scaler statistics (see target_stats_from_scalers).
            input_window (int): Number of past time steps given to the model.
            patch_len (int): Number of time steps in one patch.
            stride (int): Step between the starts of two consecutive patches (stride < patch_len means overlap).
            d_model (int): Dimension of the model. Should be divisible by nhead.
            nhead (int): Number of heads.
            num_layers (int): Number of layers.
            dim_feedforward (int): Dimension of the feedforward network.
            horizon (int): Number of timesteps to predict.
            dropout (float): Dropout rate.
            use_covariates (bool): Whether to encode the numeric covariates too (False: univariate, target history only).
            residual (bool): Whether to predict the change from the last observed value instead of the value itself.
        """
        super().__init__()

        # The last patch must end exactly at t, otherwise unfold silently drops the most recent time steps
        assert (input_window - patch_len) % stride == 0, "input_window - patch_len must be divisible by stride"
        self.patch_len = patch_len
        self.stride = stride
        self.use_covariates = use_covariates
        self.residual = residual
        n_patches = (input_window - patch_len) // stride + 1
        # Wind direction one-hot columns are not encoded: a 0/1 series makes a poor patch (as for Timestral)
        self.covariate_idx = target_stats["covariate_idx"]
        n_channels = 1 + len(self.covariate_idx) if use_covariates else 1

        # Scaler statistics stored as buffers, so they are saved with the weights
        self.target_idx = target_stats["target_idx"]
        for name in ["x_mean", "x_std", "y_mean", "y_std"]:
            self.register_buffer(name, torch.tensor(float(target_stats[name])))

        self.embedding = nn.Linear(patch_len, d_model) # one token = one patch of one feature
        self.pos_embedding = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02) # learnable, as in PatchTST
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True, # pre-LN
        )
        self.encoder = nn.TransformerEncoder( # no mask: patches only cover the past
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model), # final norm, needed with pre-LN
            enable_nested_tensor=False # not supported with norm_first, avoids a warning
        )

        self.fc = nn.Linear(n_channels * n_patches * d_model, horizon) # flatten head over all channels and patches


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the PatchTST-style transformer.

        Args:
            x (torch.Tensor): Input tensor of shape (batch, input_window, n_features).

        Returns:
            torch.Tensor: Output tensor of shape (batch, horizon), in the target space.
        """
        # Target history in the target space: StandardScaler(log1p(PM2.5))
        target = torch.log1p((x[:, :, self.target_idx] * self.x_std + self.x_mean).clamp(min=0))
        target = ((target - self.y_mean) / self.y_std).unsqueeze(-1)
        last_value = target[:, -1, :] # y(t) in the target space, (batch, 1)
        if self.use_covariates:
            x = torch.cat([target, x[:, :, self.covariate_idx]], dim=-1)
        else:
            x = target

        # RevIN: normalise every channel by the statistics of its own window
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False) + 1e-5
        x = (x - mean) / std

        # Channel independence: every channel becomes its own sequence of patches
        batch, _, n_channels = x.shape
        x = x.permute(0, 2, 1).reshape(batch * n_channels, -1) # (batch * channels, input_window)
        patches = x.unfold(1, self.patch_len, self.stride)      # (batch * channels, n_patches, patch_len)
        z = self.dropout(self.embedding(patches) + self.pos_embedding)
        z = self.encoder(z)                                     # (batch * channels, n_patches, d_model)

        out = self.fc(z.reshape(batch, -1))
        if self.residual:
            return last_value + out * std[:, :, 0] # change from y(t), on the scale of the target window
        return out * std[:, :, 0] + mean[:, :, 0] # de-normalise with the target window's statistics


def target_stats_from_scalers(feature_scaler, target_scaler, target: str = "PM2.5") -> dict:
    """
    Statistics the patched Transformer needs to move the target channel to the target space.

    Args:
        feature_scaler: StandardScaler fitted on the sequence features.
        target_scaler: StandardScaler fitted on log1p(target).
        target (str): The target variable.

    Returns:
        dict: Index of the target and of the numeric covariates in the features, and the scalers' means and stds.
    """
    names = list(feature_scaler.feature_names_in_)
    idx = names.index(target)
    return {
        "target_idx": idx,
        "covariate_idx": [i for i, n in enumerate(names) if n != target and not n.startswith("wd_")],
        "x_mean": feature_scaler.mean_[idx],
        "x_std": feature_scaler.scale_[idx],
        "y_mean": target_scaler.mean_[0],
        "y_std": target_scaler.scale_[0],
    }


def build_transformer(params: dict, n_features: int, horizon: int = 6, need_patch: bool = False, target_stats: dict = None) -> nn.Module:
    """
    Build the Transformer or the patched Transformer from a dict of hyperparameters.

    Args:
        params (dict): Hyperparameters (Optuna best params or defaults).
        n_features (int): Number of features.
        horizon (int): Number of timesteps to predict.
        need_patch (bool): Whether to build the patched Transformer.
        target_stats (dict): Required by the patched Transformer (see target_stats_from_scalers).

    Returns:
        nn.Module: The model.
    """
    if need_patch:
        return PatchTransformerForecaster(
            n_features=n_features,
            target_stats=target_stats,
            input_window=params["window_size"],
            patch_len=params["patch_len"],
            stride=params.get("stride", params["patch_len"] // 2), # default: half-overlapping patches, as in PatchTST
            d_model=params["d_model"],
            nhead=params["nhead"],
            num_layers=params["num_layers"],
            dropout=params["dropout"],
            horizon=horizon,
            use_covariates=params.get("use_covariates", True),
        )
    return TransformerForecaster(
        n_features=n_features,
        d_model=params["d_model"],
        nhead=params["nhead"],
        num_layers=params["num_layers"],
        dropout=params["dropout"],
        horizon=horizon,
        residual=params.get("residual", False),
        target_stats=target_stats,
    )


class SeedEnsemble(nn.Module):
    '''
    Average of the same model trained with different seeds.
    With one validation period and one seed, the test score of a Transformer moves by about 1.5 µg/m³ from seed
    to seed, as much as the gaps between models. Averaging the seeds reports the model, not a lucky (or unlucky) draw.
    The outputs are averaged in the scaled log space the models are trained in.
    '''

    def __init__(self, members: list[nn.Module]):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([m(x) for m in self.members]).mean(0)


def load_seed_ensemble(state_path: str, params: dict, n_features: int, horizon: int = 6, need_patch: bool = False, target_stats: dict = None, build_fn=None) -> nn.Module:
    """
    Load a model saved by train.py: a SeedEnsemble (keys "members.<i>.") or, for older runs, a single model.
    build_fn(params) builds one member (default: build_transformer); pass one for other networks, e.g. the LSTM.
    """
    if build_fn is None:
        build_fn = lambda p: build_transformer(p, n_features=n_features, horizon=horizon, need_patch=need_patch, target_stats=target_stats)
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    n_members = len({k.split(".")[1] for k in state if k.startswith("members.")})
    if n_members == 0:
        model = build_fn(params)
    else:
        model = SeedEnsemble([build_fn(params) for _ in range(n_members)])
    model.load_state_dict(state)
    model.eval()
    return model



def train_transformer(
    model: nn.Module,
    train_loader,
    val_loader,
    n_epochs: int = 50,
    lr: float = 1e-3,
    patience: int = 5,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    recall: bool = False,
    model_path: str = "results/models/transformer_best.pth",
    figure_path: str = "results/figures/transformer_loss_curve.png",
    trial: optuna.Trial = None,
    weight_decay: float = 0.0,
    grad_clip: float = None,
    warmup_cosine: bool = False,
    fixed_epochs: int = None,
) -> dict:
    """
    Train the transformer model.

    Args:
        model (nn.Module): The transformer model to train.
        train_loader: The training data loader.
        val_loader: The validation data loader.
        n_epochs (int): The number of epochs to train for.
        lr (float): The learning rate.
        patience (int): The patience for early stopping.
        device (str): The device to train on.
        recall (bool): Whether to recall the model.
        model_path (str): The path to save the model.
        figure_path (str): The path to save the figure (None: no figure).
        trial (optuna.Trial): The Optuna trial, for pruning.
        weight_decay (float): AdamW weight decay (0.0: same as Adam).
        grad_clip (float): Max gradient norm (None: no clipping).
        warmup_cosine (bool): Linear warmup over the first epoch, then cosine decay to 0 at n_epochs.
        fixed_epochs (int): Train for exactly this many epochs, without validation nor early stopping
            (used to refit on train + val). The schedule still spans n_epochs, so the learning rate follows
            the same trajectory as in the run that chose fixed_epochs.

    Returns:
        dict: Training and validation losses, and "best_epoch" (number of epochs of the kept weights).
    """
    
    if recall and os.path.exists(model_path):
        print("=========================================")
        print(f"Model already existing found here: {model_path}...")
        print("=========================================")
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        return {}

    print("=========================================")
    print("Starting Transformer training...")
    print("=========================================")

    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    scheduler = None
    if warmup_cosine:
        # The schedule is defined on the fraction of n_epochs done, so it does not depend on the dataset size
        steps_per_epoch = len(train_loader)
        def lr_factor(step):
            progress = step / steps_per_epoch
            if progress < 1:
                return max(progress, 1e-3)
            return 0.5 * (1 + math.cos(math.pi * min((progress - 1) / max(n_epochs - 1, 1), 1.0)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    best_val_loss = float('inf')
    epoch_without_improvement = 0
    history = {"train_loss": [], "val_loss": [], "best_epoch": None}
    best_state = None

    for epoch in range(fixed_epochs if fixed_epochs is not None else n_epochs):
        model.train() 
        train_loss = 0

        for x_batch, y_batch in train_loader:

            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            y_pred = model(x_batch) 
            loss = criterion(y_pred, y_batch)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            train_loss += loss.item() * x_batch.size(0) 
        train_loss /= len(train_loader.dataset)

        if fixed_epochs is not None:
            history["train_loss"].append(train_loss)
            print(f"Epoch {epoch+1}/{fixed_epochs} (refit) - Train Loss: {train_loss:.4f}")
            continue

        model.eval()
        val_loss = 0 

        with torch.no_grad(): 
            for x_batch, y_batch in val_loader:

                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                y_pred = model(x_batch)
                loss = criterion(y_pred, y_batch)
                val_loss += loss.item() * x_batch.size(0)
        val_loss /= len(val_loader.dataset)

        history["train_loss"].append(train_loss)
        if trial is not None:
            trial.report(val_loss, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
                
        history["val_loss"].append(val_loss)
        print(f"Epoch {epoch+1}/{n_epochs} - Train Loss: {train_loss:.4f} - Validation Loss: {val_loss:.4f}")

        if val_loss < best_val_loss: 
            best_val_loss = val_loss 
            epoch_without_improvement = 0 
            best_state = copy.deepcopy(model.state_dict()) # deepcopy: state_dict() only holds references to the live weights
            history["best_epoch"] = epoch + 1
        else: 
            epoch_without_improvement += 1 
            if epoch_without_improvement >= patience: 
                print(f"Early stopping at epoch {epoch+1}") 
                break 

    if fixed_epochs is None:
        model.load_state_dict(best_state) 
    else:
        history["best_epoch"] = fixed_epochs

    os.makedirs(os.path.dirname(model_path), exist_ok=True) 
    torch.save(model.state_dict(), model_path) 

    if figure_path is None:
        return history

    os.makedirs(os.path.dirname(figure_path), exist_ok=True) 
    plt.figure(figsize=(10, 5)) 
    plt.plot(history["train_loss"], label="Train Loss") 
    plt.plot(history["val_loss"], label="Validation Loss") 
    plt.title(f"{model.__class__.__name__} Training and Validation Loss") 
    plt.xlabel("Epoch") 
    plt.ylabel("MSE Loss") 
    plt.legend() 
    plt.grid(True) 
    plt.savefig(figure_path) 
    plt.close() 

    print("=========================================")
    print(f"Saved transformer loss curve to {figure_path}")
    
    return history

def tune_transformer(
    X_train,
    y_train,
    X_val,
    y_val,
    n_features: int,
    horizon: int = 6,
    n_trials: int = 10,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    need_patch: bool = False,
    target_stats: dict = None,
    recipe: dict = None,
    name: str = None,
    space_fn=None,
    build_fn=None,
    max_window: int = None,
) -> dict:
    """
    Optuna hyperparameter tuning for Transformer model (or any network, through space_fn and build_fn).

    Args:
        X_train: Training features.
        y_train: Training targets.
        X_val: Validation features.
        y_val: Validation targets.
        n_features (int): Number of features.
        horizon (int): Number of timesteps to predict.
        n_trials (int): Number of trials.
        device (str): The device to train on.
        need_patch (bool): Whether to tune the patched Transformer instead of the point-wise one.
        target_stats (dict): Required by the patched Transformer (see target_stats_from_scalers).
        recipe (dict): Training recipe (batch_size, grad_clip, warmup_cosine, tune_weight_decay). None: original recipe.
        name (str): Prefix of the saved files. Default: "patch_transformer" or "transformer".
        space_fn: trial -> params, to tune another network (e.g. the LSTM) with the same recipe and objective.
        build_fn: params -> model, used with space_fn. Default: build_transformer.
        max_window (int): Largest window_size of the search space (every trial is scored on the same origins).

    Returns:
        dict: A dictionary containing the best hyperparameters.
    """
    name = name or ("patch_transformer" if need_patch else "transformer")
    if build_fn is None:
        build_fn = lambda p: build_transformer(p, n_features=n_features, horizon=horizon, need_patch=need_patch, target_stats=target_stats)
    recipe = recipe or {"batch_size": 16, "grad_clip": None, "warmup_cosine": False, "tune_weight_decay": False}
    print("=========================================")
    print(f"Starting Optuna Hyperparameter Tuning for {name}...")
    print("=========================================")

    def objective(trial):
        """
        Objective function for Optuna hyperparameter tuning.

        Args:
            trial (optuna.Trial): The Optuna trial object.

        Returns:
            float: The best validation loss.
        """
        if space_fn is not None:
            params = space_fn(trial)
        elif need_patch:
            # Longer context is affordable since one token covers patch_len hours.
            # Every window_size is a multiple of 24 and patch_len divides 24, so (window_size - patch_len) is
            # divisible by the stride, whether the patches overlap by half (stride_div = 2) or not at all (1).
            params = {
                "lr": trial.suggest_float("lr", 3e-5, 3e-3, log=True),
                "d_model": trial.suggest_categorical("d_model", [32, 64, 128]),
                "nhead": trial.suggest_categorical("nhead", [2, 4]),
                "num_layers": trial.suggest_int("num_layers", 1, 3),
                "dropout": trial.suggest_float("dropout", 0.1, 0.4),
                "window_size": trial.suggest_categorical("window_size", [48, 96, 168]),
                "patch_len": trial.suggest_categorical("patch_len", [6, 12, 24]),
                "use_covariates": trial.suggest_categorical("use_covariates", [True, False]),
            }
            params["stride"] = params["patch_len"] // trial.suggest_categorical("stride_div", [1, 2])
        else:
            params = {
                "lr": trial.suggest_float("lr", 1e-6, 1e-2, log=True),
                "d_model": trial.suggest_categorical("d_model", [32, 64, 128]),
                "nhead": trial.suggest_categorical("nhead", [1, 2, 4, 8]),
                "num_layers": trial.suggest_int("num_layers", 1, 3),
                "dropout": trial.suggest_float("dropout", 0.3, 0.6),
                "window_size": trial.suggest_categorical("window_size", [12, 18, 24, 30]),
            }
        params["weight_decay"] = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True) if recipe["tune_weight_decay"] else 0.0
        window_size = params["window_size"]

        training_data_toch = AirQualityLSTMDataset(
            X=X_train,
            y=y_train,
            input_window=window_size,
            horizon=horizon
        )

        val_data_toch = AirQualityLSTMDataset(
            X=X_val,
            y=y_val,
            input_window=window_size,
            horizon=horizon
        )

        train_loader = DataLoader(dataset=training_data_toch, batch_size=recipe["batch_size"], shuffle=True)
        val_loader = DataLoader(dataset=val_data_toch, batch_size=recipe["batch_size"], shuffle=False)

        torch.manual_seed(trial.number) # reproducible trials
        model = build_fn(params)

        history = train_transformer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            n_epochs=40, 
            lr=params["lr"],
            patience=10,
            device=device,
            recall=False,
            # Scratch file: writing to {name}_best.pth would overwrite the final model with the last trial
            model_path=f"results/models/{name}_optuna_trial.pth",
            figure_path=None, # one figure per trial is not needed
            trial=trial,
            weight_decay=params["weight_decay"],
            grad_clip=recipe["grad_clip"],
            warmup_cosine=recipe["warmup_cosine"]
        )
        # Score: validation RMSE in µg/m³, the metric reported on the test set (the log-space loss transferred
        # poorly to it). Every trial is scored on the same origins: a shorter window starts earlier in the
        # validation period, so its first (max_window - window_size) origins are dropped.
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                preds.append(model(x_batch.to(device)).cpu())
                trues.append(y_batch)
        to_raw = lambda a: torch.expm1(a * target_stats["y_std"] + target_stats["y_mean"])
        skip = max_window - window_size
        err = to_raw(torch.cat(preds))[skip:] - to_raw(torch.cat(trues))[skip:]
        trial.set_user_attr("params", params)
        trial.set_user_attr("val_loss", min(history["val_loss"]))
        return float(torch.sqrt((err ** 2).mean()))

    max_window = max_window or (168 if need_patch else 30) # largest window_size of the search space above
    study = optuna.create_study(
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=7, n_warmup_steps=10, interval_steps=1)
    )
    study.optimize(objective, n_trials=n_trials)
    if os.path.exists(f"results/models/{name}_optuna_trial.pth"):
        os.remove(f"results/models/{name}_optuna_trial.pth")

    # Keep every finished trial, so that the best candidates can be re-scored over several seeds (rescore_candidates)
    finished = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    with open(f"results/{name}_optuna_trials.json", "w") as f:
        json.dump([{"number": t.number, "value": t.value, "params": t.user_attrs["params"]} for t in finished], f, indent=2)

    print("Best hyperparameters found by Optuna: ", study.best_params)
    best_params = dict(study.best_trial.user_attrs["params"]) # includes the derived stride
    best_params["val_RMSE"] = study.best_value
    best_params.setdefault("weight_decay", 0.0)

    # Save visualizations
    os.makedirs("results/figures", exist_ok=True)
    
    optuna_vis.plot_optimization_history(study)
    plt.tight_layout()
    plt.savefig(f"results/figures/{name}_optuna_history.png")
    plt.close()

    optuna_vis.plot_param_importances(study)
    plt.tight_layout()
    plt.savefig(f"results/figures/{name}_optuna_importances.png")
    plt.close()

    return best_params


def rescore_candidates(
    candidates: list[dict],
    X_train,
    y_train,
    X_val,
    y_val,
    n_features: int,
    horizon: int = 6,
    seeds: list[int] = [0, 1, 2],
    top_k: int = 8,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    need_patch: bool = False,
    target_stats: dict = None,
    recipe: dict = None,
    build_fn=None,
    max_window: int = None,
) -> tuple[dict, list[dict]]:
    """
    Re-score the top_k Optuna trials over several seeds and keep the best mean validation RMSE.

    Optuna scores every trial with a single seed. For the point-wise Transformer the validation RMSE of one
    configuration moves by several µg/m³ from seed to seed, so the single-seed winner is mostly the luckiest draw.
    Each candidate is trained again with every seed (train only, early stopping on val, same recipe as the search)
    and is ranked on the mean validation RMSE in µg/m³. The test set is never used.

    Args:
        candidates (list[dict]): Finished trials, as saved by tune_transformer ({"number", "value", "params"}).
        seeds (list[int]): Seeds used for every candidate.
        top_k (int): Number of best single-seed trials to re-score.
        build_fn: builds a model from params (default: build_transformer); used to re-score the LSTM too.
        max_window (int): Largest window of the search space: every candidate is scored on the same validation origins.
        (other arguments: as in tune_transformer)

    Returns:
        tuple[dict, list[dict]]: The best parameters (with their mean and std validation RMSE), and every score.
    """
    recipe = recipe or {"batch_size": 16, "grad_clip": None, "warmup_cosine": False}
    if max_window is None:
        max_window = 168 if need_patch else 30 # same common validation origins as in tune_transformer
    if build_fn is None:
        build_fn = lambda p: build_transformer(p, n_features=n_features, horizon=horizon, need_patch=need_patch, target_stats=target_stats)
    to_raw = lambda a: torch.expm1(a * target_stats["y_std"] + target_stats["y_mean"])
    scores = []
    for cand in sorted(candidates, key=lambda c: c["value"])[:top_k]:
        params = cand["params"]
        window_size = params["window_size"]
        train_loader = DataLoader(AirQualityLSTMDataset(X=X_train, y=y_train, input_window=window_size, horizon=horizon), batch_size=recipe["batch_size"], shuffle=True)
        val_loader = DataLoader(AirQualityLSTMDataset(X=X_val, y=y_val, input_window=window_size, horizon=horizon), batch_size=recipe["batch_size"], shuffle=False)
        rmses = []
        for seed in seeds:
            torch.manual_seed(seed)
            model = build_fn(params)
            train_transformer(
                model=model, train_loader=train_loader, val_loader=val_loader, n_epochs=40, lr=params["lr"], patience=10,
                device=device, recall=False, model_path="results/models/rescore_scratch.pth", figure_path=None,
                weight_decay=params.get("weight_decay", 0.0), grad_clip=recipe["grad_clip"], warmup_cosine=recipe["warmup_cosine"],
            )
            model.eval()
            with torch.no_grad():
                preds = torch.cat([model(x.to(device)).cpu() for x, _ in val_loader])
                trues = torch.cat([y for _, y in val_loader])
            skip = max_window - window_size
            err = to_raw(preds)[skip:] - to_raw(trues)[skip:]
            rmses.append(float(torch.sqrt((err ** 2).mean())))
        scores.append({"trial": cand["number"], "optuna_val_RMSE": cand["value"], "val_RMSE_seeds": rmses,
                       "val_RMSE_mean": float(np.mean(rmses)), "val_RMSE_std": float(np.std(rmses)), "params": params})
        print(f"Trial {cand['number']}: single-seed {cand['value']:.2f} -> seeds {[round(r, 2) for r in rmses]} (mean {np.mean(rmses):.2f})")
    if os.path.exists("results/models/rescore_scratch.pth"):
        os.remove("results/models/rescore_scratch.pth")

    best = min(scores, key=lambda s: s["val_RMSE_mean"])
    best_params = dict(best["params"])
    best_params.setdefault("weight_decay", 0.0)
    best_params.update({"val_RMSE": best["val_RMSE_mean"], "val_RMSE_std": best["val_RMSE_std"], "optuna_trial": best["trial"],
                        "selection": f"top {top_k} Optuna trials re-scored on the mean validation RMSE over seeds {seeds}"})
    return best_params, scores
