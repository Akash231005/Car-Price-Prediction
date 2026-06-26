"""
train.py
--------
Trains six regression models on the processed CarDekho data, evaluates
each on the held-out test set, saves comparison plots + metrics.txt to
reports/, and persists the best-performing model to models/model.pkl.

Run directly (after preprocess.py has been run at least once):
    python src/train.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless backend — safe for scripts/servers
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocess import run_pipeline, PROCESSED_DIR, MODELS_DIR, BASE_DIR

REPORTS_DIR = os.path.join(BASE_DIR, "reports")
PLOTS_DIR = os.path.join(REPORTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


def load_processed_data():
    """Load the train/test CSVs produced by preprocess.py."""
    X_train = pd.read_csv(os.path.join(PROCESSED_DIR, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_DIR, "y_train.csv")).iloc[:, 0]
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).iloc[:, 0]
    return X_train, X_test, y_train, y_test


def evaluate_model(name, model, X_tr, X_te, y_tr, y_te):
    """Train model and return a dict of evaluation metrics + the fitted model."""
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    mae = mean_absolute_error(y_te, y_pred)
    mse = mean_squared_error(y_te, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_te, y_pred)

    print(f"{'-'*55}")
    print(f"  Model  : {name}")
    print(f"  MAE    : Rs.{mae:,.0f}")
    print(f"  RMSE   : Rs.{rmse:,.0f}")
    print(f"  R2     : {r2:.4f}")

    return {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Trained Model": model,
        "y_pred": y_pred,
    }


def train_all_models(X_train, X_test, y_train, y_test):
    """Train the 6 models used in the original notebook and return their results."""
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10),
        "Lasso Regression": Lasso(alpha=10),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42
        ),
    }

    results = {}
    for name, model in models.items():
        print(f"\nTraining {name}...")
        results[name] = evaluate_model(name, model, X_train, X_test, y_train, y_test)

    return results


def build_comparison_table(results: dict) -> pd.DataFrame:
    comparison = pd.DataFrame([
        {k: v for k, v in r.items() if k not in ("Trained Model", "y_pred")}
        for r in results.values()
    ])
    comparison = comparison.set_index("Model").sort_values("R2", ascending=False)
    return comparison


def save_plots(comparison: pd.DataFrame, best_name: str, results: dict, y_test: pd.Series):
    best_result = results[best_name]
    y_pred_best = best_result["y_pred"]

    # 1. Model comparison — R2 and RMSE side by side
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    comparison["R2"].sort_values().plot(kind="barh", ax=axes[0], color="steelblue")
    axes[0].set_title("Model Comparison - R2 Score", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("R2 Score")

    comparison["RMSE"].sort_values(ascending=False).plot(kind="barh", ax=axes[1], color="salmon")
    axes[1].set_title("Model Comparison - RMSE (lower is better)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("RMSE (Rs.)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "model_comparison.png"), dpi=120)
    plt.close()

    # 2. Actual vs Predicted — best model
    plt.figure(figsize=(10, 7))
    plt.scatter(y_test, y_pred_best, alpha=0.4, color="steelblue", edgecolors="navy", s=20)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2, label="Perfect Prediction")
    plt.xlim(0, 5_000_000)
    plt.ylim(0, 5_000_000)
    plt.xlabel("Actual Selling Price (Rs.)", fontsize=13)
    plt.ylabel("Predicted Selling Price (Rs.)", fontsize=13)
    plt.title(f"Actual vs Predicted - {best_name}", fontsize=15, fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "actual_vs_predicted.png"), dpi=120)
    plt.close()

    # 3. Residual plot — best model
    residuals = y_test.values - y_pred_best
    plt.figure(figsize=(10, 6))
    plt.scatter(y_pred_best, residuals, alpha=0.4, color="purple", s=15)
    plt.axhline(y=0, color="red", linestyle="--", lw=2)
    plt.xlim(0, 5_000_000)
    plt.xlabel("Predicted Selling Price (Rs.)", fontsize=13)
    plt.ylabel("Residuals (Actual - Predicted)", fontsize=13)
    plt.title(f"Residual Plot - {best_name}", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "residual_plot.png"), dpi=120)
    plt.close()

    # 4. Feature importance — best model (only if it has feature_importances_)
    best_model = best_result["Trained Model"]
    if hasattr(best_model, "feature_importances_"):
        feature_columns = joblib.load(os.path.join(MODELS_DIR, "feature_columns.pkl"))
        imp = pd.Series(best_model.feature_importances_, index=feature_columns)
        plt.figure(figsize=(10, 6))
        imp.nlargest(10).plot(kind="barh", color="red")
        plt.title(f"Top 10 Important Features - {best_name}", fontsize=15, fontweight="bold")
        plt.xlabel("Feature Importance Score")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=120)
        plt.close()

    print(f"\nPlots saved to {PLOTS_DIR}")


def save_metrics(comparison: pd.DataFrame, best_name: str):
    metrics_path = os.path.join(REPORTS_DIR, "metrics.txt")
    with open(metrics_path, "w") as f:
        f.write("CarDekho Used Car Price Prediction — Model Metrics\n")
        f.write("=" * 55 + "\n\n")
        f.write(comparison.to_string())
        f.write("\n\n")
        f.write(f"Best Model: {best_name}\n")
        f.write(f"R2 Score : {comparison.loc[best_name, 'R2']:.4f}\n")
        f.write(f"MAE      : Rs.{comparison.loc[best_name, 'MAE']:,.0f}\n")
        f.write(f"RMSE     : Rs.{comparison.loc[best_name, 'RMSE']:,.0f}\n")
    print(f"Metrics saved to {metrics_path}")


def main():
    # Ensure processed data exists; regenerate if missing
    x_train_path = os.path.join(PROCESSED_DIR, "X_train.csv")
    if not os.path.exists(x_train_path):
        print("Processed data not found — running preprocessing pipeline first.\n")
        run_pipeline()

    X_train, X_test, y_train, y_test = load_processed_data()
    print(f"Loaded processed data — Train: {X_train.shape}, Test: {X_test.shape}\n")

    results = train_all_models(X_train, X_test, y_train, y_test)

    comparison = build_comparison_table(results)
    print("\n" + "=" * 55)
    print("MODEL COMPARISON (sorted by R2)")
    print("=" * 55)
    print(comparison)

    best_name = comparison["R2"].idxmax()
    best_model = results[best_name]["Trained Model"]
    print(f"\nBest Model: {best_name}  (R2 = {comparison.loc[best_name, 'R2']:.4f})")

    # Save best model
    model_path = os.path.join(MODELS_DIR, "model.pkl")
    joblib.dump(best_model, model_path)
    print(f"Saved best model to {model_path}")

    # Plots + metrics
    save_plots(comparison, best_name, results, y_test)
    save_metrics(comparison, best_name)


if __name__ == "__main__":
    main()
