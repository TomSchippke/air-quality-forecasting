'''
This file contains baseline models for the air quality forecasting task.
They will be used to compare against the more sophisticated models in this project.
'''

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit


def train_ridge(X_train_val, y_train_val, horizon: int = 6, model_path: str = "results/models/ridge.joblib") -> Ridge:
    """
    Linear baseline: ridge regression on the Random Forest's features (lags, pollutants, weather, calendar),
    one linear model per horizon (multi-output). Same protocol as the forest: the regularisation strength is
    chosen by expanding-window CV with a `horizon` gap, then the model is refit on train + val.
    Features and targets must already be standardised (they are, in src/train.py).
    """
    gs = GridSearchCV(
        estimator=Ridge(),
        param_grid={"alpha": np.logspace(-3, 4, 15)},
        cv=TimeSeriesSplit(n_splits=5, gap=horizon),
        scoring="neg_root_mean_squared_error",
        refit=True,
    )
    gs.fit(X_train_val, y_train_val)
    print(f"Ridge: best alpha = {gs.best_params_['alpha']:.3g}, CV RMSE (scaled) = {-gs.best_score_:.4f}")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(gs.best_estimator_, model_path)
    return gs.best_estimator_


def train_random_forest(
    X_test_train: pd.DataFrame, 
    y_test_train: pd.DataFrame, 
    random_state: int = 42,
    recall: bool = False,
    horizon: int = 6,
    model_path: str = "results/models/random_forest_best.joblib",
    param_grid: dict[str, list[int]] = {
        'n_estimators': [100, 200, 500],
        'max_depth': [15, 25, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2, 4],
        'max_features': [1.0, 'sqrt']
    }
) -> RandomForestRegressor:
    
    if recall and os.path.exists(model_path):
        print("=========================================")
        print(f"Model already existing found here : {model_path}...")
        print("=========================================")
        return joblib.load(model_path)
    
    print("=========================================")
    print("Starting random forest grid search...")
    print("=========================================")

    # Expanding-window CV: each fold trains on the past and validates on the block right after it.
    # The gap drops `horizon` rows between train and validation so the t+1..t+horizon targets
    # of the last training rows do not overlap with the validation period.
    tscv = TimeSeriesSplit(n_splits=5, gap=horizon)

    gs = GridSearchCV(
        estimator=RandomForestRegressor(
            random_state=random_state,
            criterion="squared_error"
        ),
        param_grid=param_grid,
        cv=tscv,
        refit = True,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        verbose=2
    )
        
    gs.fit(X_test_train, y_test_train)
    best_rf = gs.best_estimator_
    best_params = gs.best_params_
    best_score = gs.best_score_
    
    results_df = pd.DataFrame(gs.cv_results_)
    results_df = results_df.sort_values(by='rank_test_score')
    results_df.to_csv("results/random_forest_grid_search_results.csv", index=False)

    print("=========================================")
    print(f"Best parameters: {best_params}")
    print(f"Best cross-validation score: {best_score:.3f}")
    
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(best_rf, model_path)
    print(f"Best model saved in : {model_path}")
    
    print("=========================================")
    print("END of Random Forest training.")
    print("=========================================")

    return best_rf
    
    
