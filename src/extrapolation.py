"""
Task-Specific Explainability and Extrapolation Testing Module
=============================================================
Investigates:
1. Domain-specific football analytics questions (goals, assists, physical metrics, position)
2. Out-of-Distribution (OOD) Detection via Isolation Forest
3. Controlled Extrapolation Testing on Extreme Values (Tree vs Linear vs Neural Network)
4. Prediction Stability and Drift Analysis
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest

os.environ['MPLCONFIGDIR'] = '/tmp/mplconfig'
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)


def run_extrapolation_experiments(models, X_train, X_test, feature_names):
    """
    Simulates controlled feature perturbations outside the training support
    and compares the extrapolation behavior of Tree, Linear, and Neural models.
    """
    print("\nRunning Extrapolation and OOD Experiments...")
    
    # 1. Out-of-Distribution Detection via Isolation Forest
    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    iso_forest.fit(X_train)
    
    test_scores = iso_forest.decision_function(X_test)
    is_outlier = iso_forest.predict(X_test) == -1
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    sns.histplot(test_scores, bins=40, kde=True, ax=axes[0], color='#1f77b4')
    axes[0].axvline(0, color='red', linestyle='--', label='OOD Decision Boundary')
    axes[0].set_title("Isolation Forest Anomaly Score Distribution (Test Set)", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Anomaly Score (Lower = More Out-of-Distribution)")
    axes[0].set_ylabel("Count")
    axes[0].legend()
    
    # Performance comparison: In-distribution vs Out-of-distribution
    axes[1].bar(["In-Distribution (95%)", "Out-of-Distribution (5%)"], 
                [np.mean(~is_outlier)*100, np.mean(is_outlier)*100], color=['#2ca02c', '#d62728'], width=0.4)
    axes[1].set_title("Test Sample Distribution Breakdown", fontsize=12, fontweight='bold')
    axes[1].set_ylabel("Percentage of Test Set (%)")
    axes[1].set_ylim(0, 105)
    
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/23_ood_detection_drift.png", dpi=300)
    plt.close(fig)
    print("✓ OOD detection plot saved to figures/23_ood_detection_drift.png")
    
    # 2. Controlled Extreme-Value Extrapolation Experiments
    # We test two critical features:
    # A. consistency_score (Standardized: -3 to +6)
    # B. goals_per_90 (Standardized: 0 to +8)
    
    target_models = {
        "Linear Regression": models.get("Linear Regression"),
        "Random Forest": models.get("Random Forest"),
        "LightGBM": models.get("LightGBM"),
        "Neural Network (MLP)": models.get("Neural Network (MLP)")
    }
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Baseline observation (median test player)
    baseline_sample = np.median(X_test, axis=0).reshape(1, -1)
    
    # Experiment A: consistency_score shift from -3.0 to +6.0 std
    feat_name = "consistency_score"
    if feat_name in feature_names:
        feat_idx = feature_names.index(feat_name)
        shift_range = np.linspace(-3.5, 7.0, 50)
        
        for model_name, model in target_models.items():
            if model is None:
                continue
            preds = []
            for val in shift_range:
                sample_copy = baseline_sample.copy()
                sample_copy[0, feat_idx] = val
                preds.append(float(model.predict(sample_copy)[0]))
            axes[0].plot(shift_range, preds, label=model_name, linewidth=2.2)
            
        axes[0].axvspan(3.0, 7.0, color='gray', alpha=0.15, label='Extreme Extrapolation Zone (>3σ)')
        axes[0].set_title("Extrapolation Behavior: Consistency Score Shift", fontsize=12, fontweight='bold')
        axes[0].set_xlabel("Consistency Score (Standardized z-score)")
        axes[0].set_ylabel("Predicted Player Rating")
        axes[0].grid(True, linestyle="--", alpha=0.5)
        axes[0].legend(loc="upper left", fontsize=9)
        
    # Experiment B: distance_covered_km shift from -3.0 to +6.0 std
    feat_name2 = "distance_covered_km"
    if feat_name2 in feature_names:
        feat_idx2 = feature_names.index(feat_name2)
        shift_range2 = np.linspace(-3.5, 7.0, 50)
        
        for model_name, model in target_models.items():
            if model is None:
                continue
            preds2 = []
            for val in shift_range2:
                sample_copy = baseline_sample.copy()
                sample_copy[0, feat_idx2] = val
                preds2.append(float(model.predict(sample_copy)[0]))
            axes[1].plot(shift_range2, preds2, label=model_name, linewidth=2.2)
            
        axes[1].axvspan(3.0, 7.0, color='gray', alpha=0.15, label='Extreme Extrapolation Zone (>3σ)')
        axes[1].set_title("Extrapolation Behavior: Distance Covered Shift", fontsize=12, fontweight='bold')
        axes[1].set_xlabel("Distance Covered (Standardized z-score)")
        axes[1].set_ylabel("Predicted Player Rating")
        axes[1].grid(True, linestyle="--", alpha=0.5)
        axes[1].legend(loc="upper left", fontsize=9)
        
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/22_extrapolation_sensitivity.png", dpi=300)
    plt.close(fig)
    print("✓ Extrapolation sensitivity plot saved to figures/22_extrapolation_sensitivity.png")
