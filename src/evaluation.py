"""
Model Evaluation and Benchmark Comparison Module
================================================
Computes comprehensive metrics and generates publication figures:
- Regression: MAE, MSE, RMSE, R^2, Train vs Test gap, Residual Analysis
- Classification: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix
- Complexity vs Interpretability trade-off analysis
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)

os.environ['MPLCONFIGDIR'] = '/tmp/mplconfig'
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)


def evaluate_regression_models(models, X_train, y_train, X_test, y_test):
    """
    Evaluate regression models on train and test splits.
    Returns DataFrame summary and generates residual visualizations.
    """
    results = []
    predictions = {}
    
    for name, model in models.items():
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        predictions[name] = y_pred_test
        
        train_mae = mean_absolute_error(y_train, y_pred_train)
        test_mae = mean_absolute_error(y_test, y_pred_test)
        
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        
        overfit_gap_r2 = train_r2 - test_r2
        
        results.append({
            "Model": name,
            "Train MAE": train_mae,
            "Test MAE": test_mae,
            "Train RMSE": train_rmse,
            "Test RMSE": test_rmse,
            "Train R²": train_r2,
            "Test R²": test_r2,
            "Overfitting Gap (ΔR²)": overfit_gap_r2
        })
        
    df_results = pd.DataFrame(results).set_index("Model")
    
    # 1. Plot Model Performance Comparison
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    df_results[["Train R²", "Test R²"]].plot(kind="bar", ax=axes[0], colormap="viridis")
    axes[0].set_title("Coefficient of Determination (R²)", fontsize=13, fontweight='bold')
    axes[0].set_ylabel("R² Score")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, linestyle="--", alpha=0.6)
    
    df_results[["Train RMSE", "Test RMSE"]].plot(kind="bar", ax=axes[1], colormap="magma")
    axes[1].set_title("Root Mean Squared Error (RMSE)", fontsize=13, fontweight='bold')
    axes[1].set_ylabel("Rating Units")
    axes[1].grid(True, linestyle="--", alpha=0.6)
    
    df_results[["Train MAE", "Test MAE"]].plot(kind="bar", ax=axes[2], colormap="cividis")
    axes[2].set_title("Mean Absolute Error (MAE)", fontsize=13, fontweight='bold')
    axes[2].set_ylabel("Rating Units")
    axes[2].grid(True, linestyle="--", alpha=0.6)
    
    for ax in axes:
        ax.set_xticklabels(df_results.index, rotation=35, ha="right")
        
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/07_model_performance_comparison_reg.png", dpi=300)
    plt.close(fig)
    
    # 2. Residual Analysis for Key Models
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    for i, (name, y_pred) in enumerate(predictions.items()):
        if i >= 6:
            break
        residuals = y_test - y_pred
        ax = axes[i]
        sns.scatterplot(x=y_pred, y=residuals, alpha=0.2, ax=ax, color="#1f77b4")
        ax.axhline(0, color="red", linestyle="--", lw=1.5)
        ax.set_title(f"Residuals: {name} (Test)", fontsize=12, fontweight='bold')
        ax.set_xlabel("Predicted Player Rating")
        ax.set_ylabel("Residual (Actual - Predicted)")
        ax.set_ylim(-3.0, 3.0)
        
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/08_residual_analysis.png", dpi=300)
    plt.close(fig)
    
    return df_results, predictions


def evaluate_classification_models(models, X_train, y_train, X_test, y_test):
    """
    Evaluate classification models on is_high_performer.
    Returns DataFrame summary and generates ROC, PR, and Confusion Matrix plots.
    """
    results = []
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    for name, model in models.items():
        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_proba = model.decision_function(X_test)
        else:
            y_proba = y_pred
            
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc
        })
        
        # Plot ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")
        
        # Plot PR curve
        p_curve, r_curve, _ = precision_recall_curve(y_test, y_proba)
        axes[1].plot(r_curve, p_curve, label=f"{name} (PR-AUC={pr_auc:.3f})")
        
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.6)
    axes[0].set_title("Receiver Operating Characteristic (ROC) Curves", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=9)
    
    axes[1].set_title("Precision-Recall (PR) Curves", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=9)
    
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/09_classification_evaluation.png", dpi=300)
    plt.close(fig)
    
    df_results = pd.DataFrame(results).set_index("Model")
    return df_results
