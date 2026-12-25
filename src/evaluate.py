import json
import os

import matplotlib.pyplot as plt
import numpy as np

# Timestral configuration shown in the figures (zero-shot, see src/timestral_eval.py).
# Fixed a priori: largest model + covariates, i.e. the same information as the other models.
TIMESTRAL_RUN = "timestral_209m_ctx512_cov"
# Toto configuration shown in the figures (zero-shot, see src/toto_eval.py).
TOTO_RUN = "toto_ctx512"


def main():

    print("=========================================")
    print("Starting figure generation from metrics...")
    print("=========================================")

    os.makedirs("results/figures", exist_ok=True)
    
    print("Loading metrics from results/metrics.json...")
    with open("results/metrics.json", "r") as f:
        metrics = json.load(f)

    # Add the Timestral zero-shot run if it has been evaluated
    if os.path.exists("results/timestral_metrics.json"):
        with open("results/timestral_metrics.json", "r") as f:
            timestral_metrics = json.load(f)
        if TIMESTRAL_RUN in timestral_metrics:
            metrics["timestral"] = timestral_metrics[TIMESTRAL_RUN]

    # Add the Toto zero-shot run if it has been evaluated
    if os.path.exists("results/toto_metrics.json"):
        with open("results/toto_metrics.json", "r") as f:
            toto_metrics = json.load(f)
        if TOTO_RUN in toto_metrics:
            metrics["toto"] = toto_metrics[TOTO_RUN]
        
    # Sort models by RMSE (lowest to highest, meaning best to worst)
    sorted_metrics = sorted(metrics.items(), key=lambda item: item[1]["RMSE"])
    models = [item[0].upper() for item in sorted_metrics]
    rmse_vals = [item[1]["RMSE"] for item in sorted_metrics]
    mae_vals = [item[1]["MAE"] for item in sorted_metrics]
    
    x = np.arange(len(models))
    width = 0.35

    # 1. Bar chart comparing RMSE and MAE
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Using a modern palette
    color_rmse = '#1E88E5' # vibrant blue
    color_mae = '#FFC107'  # vibrant amber
    
    rects1 = ax.bar(x - width/2, rmse_vals, width, label='RMSE', color=color_rmse, edgecolor='black', linewidth=0.5)
    rects2 = ax.bar(x + width/2, mae_vals, width, label='MAE', color=color_mae, edgecolor='black', linewidth=0.5)

    # Add numeric labels on top of the bars
    ax.bar_label(rects1, padding=3, fmt='%.1f', fontsize=10, fontweight='bold')
    ax.bar_label(rects2, padding=3, fmt='%.1f', fontsize=10, fontweight='bold')
    
    # Ensure there is enough space on the y-axis for the labels
    max_val = max(max(rmse_vals), max(mae_vals))
    ax.set_ylim(0, max_val * 1.15)

    ax.set_ylabel('Scores (PM2.5 µg/m³)', fontsize=12, fontweight='bold')
    ax.set_title('Comparison of RMSE and MAE between Models (Best to Worst)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    
    metrics_plot_path = "results/figures/metrics/metrics_comparison.png"
    plt.savefig(metrics_plot_path)
    plt.close()
    print(f"Saved metrics comparison to {metrics_plot_path}")

    # 1b. Per-horizon RMSE breakdown
    print("Generating per-horizon RMSE breakdown plot...")
    
    model_files = {
        "Naive": ("results/predictions/naive_y_true.npy", "results/predictions/naive_y_pred.npy"),
        "Random Forest": ("results/predictions/rf_y_true.npy", "results/predictions/rf_y_pred.npy"),
        "Ridge": ("results/predictions/ridge_y_true.npy", "results/predictions/ridge_y_pred.npy"),
        "LSTM": ("results/predictions/lstm_y_true.npy", "results/predictions/lstm_y_pred.npy"),
        "Transformer": ("results/predictions/transformer_y_true.npy", "results/predictions/transformer_y_pred.npy"),
        "Timestral": (f"results/predictions/{TIMESTRAL_RUN}_y_true.npy", f"results/predictions/{TIMESTRAL_RUN}_y_pred.npy"),
        "Patch Transformer": ("results/predictions/patch_transformer_y_true.npy", "results/predictions/patch_transformer_y_pred.npy"),
        "Toto": (f"results/predictions/{TOTO_RUN}_y_true.npy", f"results/predictions/{TOTO_RUN}_y_pred.npy"),
    }
    
    model_colors = {
        "Naive": "#95a5a6",
        "Random Forest": "#2ecc71",
        "Ridge": "#7f8c8d",
        "LSTM": "#e74c3c",
        "Transformer": "#3498db",
        "Timestral": "#9b59b6",
        "Patch Transformer": "#e67e22",
        "Toto": "#e91e63",
    }
    
    horizons = np.arange(1, 7)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    for model_name, (true_path, pred_path) in model_files.items():
        try:
            y_true = np.load(true_path)
            y_pred = np.load(pred_path)
            
            rmse_per_h = []
            mae_per_h = []
            for h in range(6):
                errors = y_pred[:, h] - y_true[:, h]
                rmse_per_h.append(np.sqrt(np.mean(errors ** 2)))
                mae_per_h.append(np.mean(np.abs(errors)))
            
            color = model_colors[model_name]
            ax1.plot(horizons, rmse_per_h, marker='o', label=model_name, color=color, linewidth=2, markersize=6)
            ax2.plot(horizons, mae_per_h, marker='s', label=model_name, color=color, linewidth=2, markersize=6)
        except FileNotFoundError:
            print(f"  Skipping {model_name} (predictions not found)")
    
    ax1.set_xlabel("Prediction Horizon (hours ahead)", fontsize=12, fontweight='bold')
    ax1.set_ylabel("RMSE (µg/m³)", fontsize=12, fontweight='bold')
    ax1.set_title("RMSE by Prediction Horizon", fontsize=14, fontweight='bold')
    ax1.set_xticks(horizons)
    ax1.set_xticklabels([f"t+{h}" for h in horizons])
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.set_xlabel("Prediction Horizon (hours ahead)", fontsize=12, fontweight='bold')
    ax2.set_ylabel("MAE (µg/m³)", fontsize=12, fontweight='bold')
    ax2.set_title("MAE by Prediction Horizon", fontsize=14, fontweight='bold')
    ax2.set_xticks(horizons)
    ax2.set_xticklabels([f"t+{h}" for h in horizons])
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    horizon_metrics_path = "results/figures/metrics/per_horizon_metrics.png"
    plt.savefig(horizon_metrics_path, dpi=150)
    plt.close()
    print(f"Saved per-horizon metrics to {horizon_metrics_path}")

    # 2. Random Forest Predictions
    print("Generating Random Forest prediction plot...")
    rf_true = np.load("results/predictions/rf_y_true.npy")
    rf_pred = np.load("results/predictions/rf_y_pred.npy")
    
    plt.figure(figsize=(14, 6))
    # We plot the first 200 points to keep the chart readable
    rf_true_curve = rf_true[:200, 0] if len(rf_true.shape) > 1 else rf_true[:200]
    rf_pred_curve = rf_pred[:200, 0] if len(rf_pred.shape) > 1 else rf_pred[:200]
    
    plt.plot(rf_true_curve, label="True PM2.5", color="blue", linewidth=1.5)
    plt.plot(rf_pred_curve, label="Predicted PM2.5", color="red", linestyle="--", linewidth=1.5)
    plt.title("Random Forest: Real vs Predicted (First 200 hours)")
    plt.xlabel("Hours")
    plt.ylabel("PM2.5 (µg/m³)")
    plt.legend()
    plt.grid(True)
    
    rf_plot_path = "results/figures/predictions/rf_predictions.png"
    plt.savefig(rf_plot_path)
    plt.close()
    print(f"Saved Random Forest predictions plot to {rf_plot_path}")
    
    # 3. LSTM Predictions
    print("Generating LSTM prediction plot...")
    lstm_true = np.load("results/predictions/lstm_y_true.npy")
    lstm_pred = np.load("results/predictions/lstm_y_pred.npy")
    
    plt.figure(figsize=(14, 6))
    # The LSTM outputs an array of shape (N, 6) because horizon=6.
    # We will plot the 1-hour ahead prediction (index 0) for the first 200 windows.
    plt.plot(lstm_true[:200, 0], label="True PM2.5 (t+1)", color="blue", linewidth=1.5)
    plt.plot(lstm_pred[:200, 0], label="Predicted PM2.5 (t+1)", color="red", linestyle="--", linewidth=1.5)
    plt.title("LSTM: Real vs Predicted 1-hour ahead (First 200 windows)")
    plt.xlabel("Time Window")
    plt.ylabel("PM2.5 (µg/m³)")
    plt.legend()
    plt.grid(True)
    
    lstm_plot_path = "results/figures/predictions/lstm_predictions.png"
    plt.savefig(lstm_plot_path)
    plt.close()
    print(f"Saved LSTM predictions plot to {lstm_plot_path}")

    # 4. Plot evolution of prediction horizons
    print("Generating LSTM prediction horizons plot...")
    plt.figure(figsize=(14, 8))
    
    # We want to plot the True values and the predictions for horizons 1 to 6
    # To align them on the same target time T:
    # lstm_true[T, 0] is the true value at target time T.
    # lstm_pred[T - h, h] is the prediction for T made h+1 hours ago.
    
    T_start = 150
    T_end = 350
    time_axis = np.arange(T_start, T_end)
    
    true_curve = lstm_true[T_start:T_end, 0]
    
    plt.plot(time_axis, true_curve, label="True PM2.5", color="black", linewidth=2.5)
    
    colors = ['#ffb3b3', '#ff8080', '#ff4d4d', '#e60000', '#b30000', '#800000']
    
    for h in range(6):
        curve_h = []
        for T in time_axis:
            if T - h >= 0:
                curve_h.append(lstm_pred[T - h, h])
            else:
                curve_h.append(np.nan)
        plt.plot(time_axis, curve_h, label=f"Prediction at t-{h+1}h", color=colors[h], alpha=0.9, linewidth=1.5)
        
    plt.title("LSTM: Impact of the prediction horizon (Hours 150 to 350)")
    plt.xlabel("Time (Target Time T)")
    plt.ylabel("PM2.5 (µg/m³)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    horizon_plot_path = "results/figures/predictions/lstm_horizons.png"
    plt.savefig(horizon_plot_path)
    plt.close()
    print(f"Saved LSTM horizons plot to {horizon_plot_path}")

    # 5. Transformer Predictions
    print("Generating Transformer prediction plot...")
    try:
        transformer_true = np.load("results/predictions/transformer_y_true.npy")
        transformer_pred = np.load("results/predictions/transformer_y_pred.npy")
        
        plt.figure(figsize=(14, 6))
        plt.plot(transformer_true[:200, 0], label="True PM2.5 (t+1)", color="blue", linewidth=1.5)
        plt.plot(transformer_pred[:200, 0], label="Predicted PM2.5 (t+1)", color="red", linestyle="--", linewidth=1.5)
        plt.title("Transformer: Real vs Predicted 1-hour ahead (First 200 windows)")
        plt.xlabel("Time Window")
        plt.ylabel("PM2.5 (µg/m³)")
        plt.legend()
        plt.grid(True)
        
        transformer_plot_path = "results/figures/predictions/transformer_predictions.png"
        plt.savefig(transformer_plot_path)
        plt.close()
        print(f"Saved Transformer predictions plot to {transformer_plot_path}")

        # 6. Plot evolution of prediction horizons for Transformer
        print("Generating Transformer prediction horizons plot...")
        plt.figure(figsize=(14, 8))
        
        T_start = 200
        T_end = 300
        time_axis = np.arange(T_start, T_end)
        
        true_curve = transformer_true[T_start:T_end, 0]
        
        plt.plot(time_axis, true_curve, label="True PM2.5", color="black", linewidth=2.5)
        
        colors = ['#ffb3b3', '#ff8080', '#ff4d4d', '#e60000', '#b30000', '#800000']
        
        for h in range(6):
            curve_h = []
            for T in time_axis:
                if T - h >= 0:
                    curve_h.append(transformer_pred[T - h, h])
                else:
                    curve_h.append(np.nan)
            plt.plot(time_axis, curve_h, label=f"Prediction at t-{h+1}h", color=colors[h], alpha=0.9, linewidth=1.5)
            
        plt.title("Transformer: Impact of the prediction horizon (Hours 200 to 300)")
        plt.xlabel("Time (Target Time T)")
        plt.ylabel("PM2.5 (µg/m³)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        trans_horizon_plot_path = "results/figures/predictions/transformer_horizons.png"
        plt.savefig(trans_horizon_plot_path)
        plt.close()
        print(f"Saved Transformer horizons plot to {trans_horizon_plot_path}")

        # 7. Residual Analysis (Scatter plot of True vs Residuals for t+1)
        print("Generating Residual Analysis scatter plot...")
        plt.figure(figsize=(12, 8))
        
        # Load RF predictions
        rf_true_res = np.load("results/predictions/rf_y_true.npy")[:, 0]
        rf_pred_res = np.load("results/predictions/rf_y_pred.npy")[:, 0]
        rf_residuals = rf_pred_res - rf_true_res
        
        # Load Transformer predictions
        transformer_true_res = np.load("results/predictions/transformer_y_true.npy")[:, 0]
        transformer_pred_res = np.load("results/predictions/transformer_y_pred.npy")[:, 0]
        transformer_residuals = transformer_pred_res - transformer_true_res
        
        # Load Naive predictions
        naive_true_res = np.load("results/predictions/naive_y_true.npy")[:, 0]
        naive_pred_res = np.load("results/predictions/naive_y_pred.npy")[:, 0]
        naive_residuals = naive_pred_res - naive_true_res
        
        # Load Ridge (linear baseline) predictions
        ridge_true_res = np.load("results/predictions/ridge_y_true.npy")[:, 0]
        ridge_residuals = np.load("results/predictions/ridge_y_pred.npy")[:, 0] - ridge_true_res

        # Load Timestral predictions (None if not evaluated yet)
        try:
            timestral_true_res = np.load(f"results/predictions/{TIMESTRAL_RUN}_y_true.npy")[:, 0]
            timestral_pred_res = np.load(f"results/predictions/{TIMESTRAL_RUN}_y_pred.npy")[:, 0]
            timestral_residuals = timestral_pred_res - timestral_true_res
        except FileNotFoundError:
            timestral_residuals = None

        # Load LSTM predictions
        try:
            lstm_true_res = np.load("results/predictions/lstm_y_true.npy")[:, 0]
            lstm_pred_res = np.load("results/predictions/lstm_y_pred.npy")[:, 0]
            lstm_residuals = lstm_pred_res - lstm_true_res
        except FileNotFoundError:
            lstm_true_res = []
            lstm_residuals = []

        # Load patched Transformer predictions (None if not trained yet)
        try:
            patch_true_res = np.load("results/predictions/patch_transformer_y_true.npy")[:, 0]
            patch_pred_res = np.load("results/predictions/patch_transformer_y_pred.npy")[:, 0]
            patch_residuals = patch_pred_res - patch_true_res
        except FileNotFoundError:
            patch_residuals = None

        # Load Toto predictions (None if not evaluated yet)
        try:
            toto_true_res = np.load(f"results/predictions/{TOTO_RUN}_y_true.npy")[:, 0]
            toto_pred_res = np.load(f"results/predictions/{TOTO_RUN}_y_pred.npy")[:, 0]
            toto_residuals = toto_pred_res - toto_true_res
        except FileNotFoundError:
            toto_residuals = None
        
        fig, axes = plt.subplots(2, 4, figsize=(26, 10), sharex=True, sharey=True)
        axes = axes.flatten()
        
        # Plot Naive
        axes[0].scatter(naive_true_res, naive_residuals, alpha=0.4, label="Naive", color="#95a5a6", s=15, edgecolors='none')
        axes[0].axhline(0, color='black', linestyle='--', linewidth=2)
        axes[0].set_title("Naive")
        axes[0].grid(True, alpha=0.3)
        
        # Plot RF
        axes[1].scatter(rf_true_res, rf_residuals, alpha=0.4, label="Random Forest", color="#2ecc71", s=15, edgecolors='none')
        axes[1].axhline(0, color='black', linestyle='--', linewidth=2)
        axes[1].set_title("Random Forest")
        axes[1].grid(True, alpha=0.3)
        
        # Plot LSTM
        if len(lstm_residuals) > 0:
            axes[2].scatter(lstm_true_res, lstm_residuals, alpha=0.4, label="LSTM", color="#e74c3c", s=15, edgecolors='none')
        axes[2].axhline(0, color='black', linestyle='--', linewidth=2)
        axes[2].set_title("LSTM")
        axes[2].grid(True, alpha=0.3)
        
        # Plot Transformer
        axes[3].scatter(transformer_true_res, transformer_residuals, alpha=0.4, label="Transformer", color="#3498db", s=15, edgecolors='none')
        axes[3].axhline(0, color='black', linestyle='--', linewidth=2)
        axes[3].set_title("Transformer")
        axes[3].grid(True, alpha=0.3)

        # Plot Timestral
        if timestral_residuals is not None:
            axes[4].scatter(timestral_true_res, timestral_residuals, alpha=0.4, label="Timestral", color="#9b59b6", s=15, edgecolors='none')
        axes[4].axhline(0, color='black', linestyle='--', linewidth=2)
        axes[4].set_title("Timestral (zero-shot)")
        axes[4].grid(True, alpha=0.3)

        # Plot patched Transformer
        if patch_residuals is not None:
            axes[5].scatter(patch_true_res, patch_residuals, alpha=0.4, label="Patch Transformer", color="#e67e22", s=15, edgecolors='none')
            axes[5].axhline(0, color='black', linestyle='--', linewidth=2)
            axes[5].set_title("Patch Transformer")
            axes[5].grid(True, alpha=0.3)
        else:
            axes[5].axis("off")

        # Plot Toto
        if toto_residuals is not None:
            axes[6].scatter(toto_true_res, toto_residuals, alpha=0.4, label="Toto", color="#e91e63", s=15, edgecolors='none')
        axes[6].axhline(0, color='black', linestyle='--', linewidth=2)
        axes[6].set_title("Toto (zero-shot)")
        axes[6].grid(True, alpha=0.3)

        # Plot Ridge
        axes[7].scatter(ridge_true_res, ridge_residuals, alpha=0.4, label="Ridge", color="#7f8c8d", s=15, edgecolors='none')
        axes[7].axhline(0, color='black', linestyle='--', linewidth=2)
        axes[7].set_title("Ridge (linear baseline)")
        axes[7].grid(True, alpha=0.3)
        
        fig.suptitle("Residual Analysis (1-hour ahead): Error vs True PM2.5 Value", fontsize=16, fontweight="bold")
        fig.text(0.5, 0.04, "True PM2.5 Value (µg/m³)", ha='center', fontsize=12, fontweight="bold")
        fig.text(0.04, 0.5, "Residual (Predicted - True)", va='center', rotation='vertical', fontsize=12, fontweight="bold")
        
        residual_plot_path = "results/figures/residuals/residuals_scatter.png"
        plt.savefig(residual_plot_path)
        plt.close()
        print(f"Saved Residual scatter plot to {residual_plot_path}")
        
        # 8. Residual Distribution (Histogram)
        print("Generating Residual Distribution histogram...")
        fig, axes = plt.subplots(2, 4, figsize=(26, 10), sharex=True, sharey=True)
        axes = axes.flatten()
        
        axes[0].hist(naive_residuals, bins=50, alpha=0.6, color="#95a5a6", edgecolor='black', density=True)
        axes[0].axvline(0, color='black', linestyle='--', linewidth=2)
        axes[0].set_title("Naive")
        axes[0].grid(True, alpha=0.3)
        
        axes[1].hist(rf_residuals, bins=50, alpha=0.6, color="#2ecc71", edgecolor='black', density=True)
        axes[1].axvline(0, color='black', linestyle='--', linewidth=2)
        axes[1].set_title("Random Forest")
        axes[1].grid(True, alpha=0.3)
        
        if len(lstm_residuals) > 0:
            axes[2].hist(lstm_residuals, bins=50, alpha=0.6, color="#e74c3c", edgecolor='black', density=True)
        axes[2].axvline(0, color='black', linestyle='--', linewidth=2)
        axes[2].set_title("LSTM")
        axes[2].grid(True, alpha=0.3)
        
        axes[3].hist(transformer_residuals, bins=50, alpha=0.6, color="#3498db", edgecolor='black', density=True)
        axes[3].axvline(0, color='black', linestyle='--', linewidth=2)
        axes[3].set_title("Transformer")
        axes[3].grid(True, alpha=0.3)

        if timestral_residuals is not None:
            axes[4].hist(timestral_residuals, bins=50, alpha=0.6, color="#9b59b6", edgecolor='black', density=True)
        axes[4].axvline(0, color='black', linestyle='--', linewidth=2)
        axes[4].set_title("Timestral (zero-shot)")
        axes[4].grid(True, alpha=0.3)

        if patch_residuals is not None:
            axes[5].hist(patch_residuals, bins=50, alpha=0.6, color="#e67e22", edgecolor='black', density=True)
            axes[5].axvline(0, color='black', linestyle='--', linewidth=2)
            axes[5].set_title("Patch Transformer")
            axes[5].grid(True, alpha=0.3)
        else:
            axes[5].axis("off")

        if toto_residuals is not None:
            axes[6].hist(toto_residuals, bins=50, alpha=0.6, color="#e91e63", edgecolor='black', density=True)
        axes[6].axvline(0, color='black', linestyle='--', linewidth=2)
        axes[6].set_title("Toto (zero-shot)")
        axes[6].grid(True, alpha=0.3)

        axes[7].hist(ridge_residuals, bins=50, alpha=0.6, color="#7f8c8d", edgecolor='black', density=True)
        axes[7].axvline(0, color='black', linestyle='--', linewidth=2)
        axes[7].set_title("Ridge (linear baseline)")
        axes[7].grid(True, alpha=0.3)
        
        fig.suptitle("Distribution of Residuals (1-hour ahead)", fontsize=16, fontweight="bold")
        fig.text(0.5, 0.04, "Residual (Predicted - True)", ha='center', fontsize=12, fontweight="bold")
        fig.text(0.04, 0.5, "Density", va='center', rotation='vertical', fontsize=12, fontweight="bold")
        
        hist_plot_path = "results/figures/residuals/residuals_histogram.png"
        plt.savefig(hist_plot_path)
        plt.close()
        print(f"Saved Residual histogram plot to {hist_plot_path}")

        # 10. Autocorrelation of Residuals
        print("Generating Residual Autocorrelation plot...")
        from statsmodels.graphics.tsaplots import plot_acf
        
        fig, axes = plt.subplots(8, 1, figsize=(14, 32), sharex=True)
        
        plot_acf(naive_residuals, lags=48, ax=axes[0], color="#95a5a6", title="Naive Residuals Autocorrelation")
        plot_acf(rf_residuals, lags=48, ax=axes[1], color="#2ecc71", title="Random Forest Residuals Autocorrelation")
        if len(lstm_residuals) > 0:
            plot_acf(lstm_residuals, lags=48, ax=axes[2], color="#e74c3c", title="LSTM Residuals Autocorrelation")
        plot_acf(transformer_residuals, lags=48, ax=axes[3], color="#3498db", title="Transformer Residuals Autocorrelation")
        if timestral_residuals is not None:
            plot_acf(timestral_residuals, lags=48, ax=axes[4], color="#9b59b6", title="Timestral (zero-shot) Residuals Autocorrelation")
        if patch_residuals is not None:
            plot_acf(patch_residuals, lags=48, ax=axes[5], color="#e67e22", title="Patch Transformer Residuals Autocorrelation")
        if toto_residuals is not None:
            plot_acf(toto_residuals, lags=48, ax=axes[6], color="#e91e63", title="Toto (zero-shot) Residuals Autocorrelation")
        plot_acf(ridge_residuals, lags=48, ax=axes[7], color="#7f8c8d", title="Ridge (linear baseline) Residuals Autocorrelation")
        
        for ax in axes:
            ax.grid(True, alpha=0.3)
            ax.set_ylabel("Autocorrelation")
        
        axes[7].set_xlabel("Lags (hours)")
        plt.tight_layout()
        
        acf_plot_path = "results/figures/residuals/residuals_autocorrelation.png"
        plt.savefig(acf_plot_path)
        plt.close()
        print(f"Saved Residual ACF plot to {acf_plot_path}")

    except FileNotFoundError:
        print("Transformer predictions not found. Skipping Transformer plots.")

    # 9. Naive Baseline Predictions
    print("Generating Naive Baseline prediction plot...")
    try:
        naive_true = np.load("results/predictions/naive_y_true.npy")
        naive_pred = np.load("results/predictions/naive_y_pred.npy")
        
        plt.figure(figsize=(14, 6))
        plt.plot(naive_true[:200, 0], label="True PM2.5 (t+1)", color="blue", linewidth=1.5)
        plt.plot(naive_pred[:200, 0], label="Predicted PM2.5 (t+1)", color="red", linestyle="--", linewidth=1.5)
        plt.title("Naive Baseline: Real vs Predicted 1-hour ahead (First 200 hours)")
        plt.xlabel("Hours")
        plt.ylabel("PM2.5 (µg/m³)")
        plt.legend()
        plt.grid(True)
        
        naive_plot_path = "results/figures/predictions/naive_predictions.png"
        plt.savefig(naive_plot_path)
        plt.close()
        print(f"Saved Naive Baseline predictions plot to {naive_plot_path}")
    except FileNotFoundError:
        print("Naive predictions not found. Skipping Naive plots.")

    # 10. Timestral Predictions (median + 10%-90% quantile band)
    print("Generating Timestral prediction plot...")
    try:
        timestral_true = np.load(f"results/predictions/{TIMESTRAL_RUN}_y_true.npy")
        timestral_pred = np.load(f"results/predictions/{TIMESTRAL_RUN}_y_pred.npy")
        timestral_q10 = np.load(f"results/predictions/{TIMESTRAL_RUN}_y_q10.npy")
        timestral_q90 = np.load(f"results/predictions/{TIMESTRAL_RUN}_y_q90.npy")

        plt.figure(figsize=(14, 6))
        plt.fill_between(np.arange(200), timestral_q10[:200, 0], timestral_q90[:200, 0], color="red", alpha=0.15, label="10%-90% quantile band")
        plt.plot(timestral_true[:200, 0], label="True PM2.5 (t+1)", color="blue", linewidth=1.5)
        plt.plot(timestral_pred[:200, 0], label="Predicted PM2.5 (t+1, median)", color="red", linestyle="--", linewidth=1.5)
        plt.title("Timestral (zero-shot): Real vs Predicted 1-hour ahead (First 200 hours)")
        plt.xlabel("Hours")
        plt.ylabel("PM2.5 (µg/m³)")
        plt.legend()
        plt.grid(True)

        timestral_plot_path = "results/figures/predictions/timestral_predictions.png"
        plt.savefig(timestral_plot_path)
        plt.close()
        print(f"Saved Timestral predictions plot to {timestral_plot_path}")
    except FileNotFoundError:
        print("Timestral predictions not found. Skipping Timestral plots.")

    # 11. Patched Transformer Predictions
    print("Generating Patch Transformer prediction plot...")
    try:
        patch_true = np.load("results/predictions/patch_transformer_y_true.npy")
        patch_pred = np.load("results/predictions/patch_transformer_y_pred.npy")

        plt.figure(figsize=(14, 6))
        plt.plot(patch_true[:200, 0], label="True PM2.5 (t+1)", color="blue", linewidth=1.5)
        plt.plot(patch_pred[:200, 0], label="Predicted PM2.5 (t+1)", color="red", linestyle="--", linewidth=1.5)
        plt.title("Patch Transformer: Real vs Predicted 1-hour ahead (First 200 windows)")
        plt.xlabel("Time Window")
        plt.ylabel("PM2.5 (µg/m³)")
        plt.legend()
        plt.grid(True)

        patch_plot_path = "results/figures/predictions/patch_transformer_predictions.png"
        plt.savefig(patch_plot_path)
        plt.close()
        print(f"Saved Patch Transformer predictions plot to {patch_plot_path}")
    except FileNotFoundError:
        print("Patch Transformer predictions not found. Skipping Patch Transformer plots.")

    # 12. Toto Predictions (median + 10%-90% quantile band)
    print("Generating Toto prediction plot...")
    try:
        toto_true = np.load(f"results/predictions/{TOTO_RUN}_y_true.npy")
        toto_pred = np.load(f"results/predictions/{TOTO_RUN}_y_pred.npy")
        toto_q10 = np.load(f"results/predictions/{TOTO_RUN}_y_q10.npy")
        toto_q90 = np.load(f"results/predictions/{TOTO_RUN}_y_q90.npy")

        plt.figure(figsize=(14, 6))
        plt.fill_between(np.arange(200), toto_q10[:200, 0], toto_q90[:200, 0], color="red", alpha=0.15, label="10%-90% quantile band")
        plt.plot(toto_true[:200, 0], label="True PM2.5 (t+1)", color="blue", linewidth=1.5)
        plt.plot(toto_pred[:200, 0], label="Predicted PM2.5 (t+1, median)", color="red", linestyle="--", linewidth=1.5)
        plt.title("Toto (zero-shot): Real vs Predicted 1-hour ahead (First 200 hours)")
        plt.xlabel("Hours")
        plt.ylabel("PM2.5 (µg/m³)")
        plt.legend()
        plt.grid(True)

        toto_plot_path = "results/figures/predictions/toto_predictions.png"
        plt.savefig(toto_plot_path)
        plt.close()
        print(f"Saved Toto predictions plot to {toto_plot_path}")
    except FileNotFoundError:
        print("Toto predictions not found. Skipping Toto plots.")

    print("=========================================")
    print("End of figure generation.")
    print("=========================================")

if __name__ == "__main__":
    main()
