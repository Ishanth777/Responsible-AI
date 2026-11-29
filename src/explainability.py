"""
Core Explainable AI (XAI) Module
================================
Implements state-of-the-art model explainability:
1. Global Permutation Feature Importance (with standard deviation error bars)
2. MDI Tree-based vs Permutation Importance Comparison
3. SHAP (TreeExplainer & KernelExplainer)
   - Global Beeswarm & Bar Summary
   - Dependence Plots with Interaction Detection
   - Local Explanations (Waterfall, Force, and Decision Plots for 3 Player Archetypes)
   - Cross-Model SHAP Comparison across DT, RF, XGB, LGBM, MLP
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import permutation_importance
import shap

os.environ['MPLCONFIGDIR'] = '/tmp/mplconfig'
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)
RANDOM_STATE = 42


def compute_permutation_importance(model, X_test, y_test, feature_names, n_repeats=10):
    """
    Compute model-agnostic permutation feature importance on the unseen test set.
    """
    print("Computing Permutation Feature Importance (10 repeats)...")
    result = permutation_importance(
        model, X_test, y_test, n_repeats=n_repeats, random_state=RANDOM_STATE,
        scoring='r2', n_jobs=-1
    )
    
    sorted_idx = result.importances_mean.argsort()[::-1]
    top_n = 20
    top_indices = sorted_idx[:top_n]
    
    top_features = [feature_names[i] for i in top_indices]
    top_means = result.importances_mean[top_indices]
    top_stds = result.importances_std[top_indices]
    
    # Plot Permutation Importance with Error Bars
    fig, ax = plt.subplots(figsize=(12, 8))
    y_pos = np.arange(len(top_features))
    ax.barh(y_pos, top_means, xerr=top_stds, align='center', color='#1f77b4', alpha=0.85, ecolor='black', capsize=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Decrease in R² Score on Test Split", fontsize=11, fontweight='bold')
    ax.set_title(f"Top 20 Permutation Feature Importance ({model.__class__.__name__})", fontsize=13, fontweight='bold')
    ax.grid(True, linestyle="--", alpha=0.6)
    
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/10_permutation_importance.png", dpi=300)
    plt.close(fig)
    print("✓ Permutation importance figure saved to figures/10_permutation_importance.png")
    
    # Compare with MDI (Mean Decrease in Impurity) if tree model
    if hasattr(model, 'feature_importances_'):
        mdi_importances = model.feature_importances_
        top_mdi_idx = mdi_importances.argsort()[::-1][:top_n]
        top_mdi_feats = [feature_names[i] for i in top_mdi_idx]
        top_mdi_vals = mdi_importances[top_mdi_idx]
        
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        axes[0].barh(np.arange(top_n), top_means, xerr=top_stds, color='#1f77b4', alpha=0.85, capsize=4)
        axes[0].set_yticks(np.arange(top_n))
        axes[0].set_yticklabels(top_features, fontsize=10)
        axes[0].invert_yaxis()
        axes[0].set_title("Test-Set Permutation Importance (R² drop)", fontsize=12, fontweight='bold')
        axes[0].grid(True, linestyle="--", alpha=0.6)
        
        axes[1].barh(np.arange(top_n), top_mdi_vals, color='#ff7f0e', alpha=0.85)
        axes[1].set_yticks(np.arange(top_n))
        axes[1].set_yticklabels(top_mdi_feats, fontsize=10)
        axes[1].invert_yaxis()
        axes[1].set_title("In-Sample MDI Gini/Variance Impurity Importance", fontsize=12, fontweight='bold')
        axes[1].grid(True, linestyle="--", alpha=0.6)
        
        plt.tight_layout()
        fig.savefig(f"{FIG_DIR}/11_mdi_vs_permutation.png", dpi=300)
        plt.close(fig)
        print("✓ MDI vs Permutation comparison saved to figures/11_mdi_vs_permutation.png")
        
    return top_features, top_means, top_stds


def compute_shap_explanations(best_tree_model, mlp_model, X_train, X_test, feature_names):
    """
    Comprehensive SHAP game-theoretic attribution analysis.
    """
    print("\nComputing TreeExplainer on LightGBM...")
    explainer_lgb = shap.TreeExplainer(best_tree_model)
    shap_values_lgb = explainer_lgb(X_test)
    
    # 1. Global Beeswarm Plot
    fig = plt.figure(figsize=(12, 8))
    shap.plots.beeswarm(shap_values_lgb, max_display=20, show=False)
    plt.title("SHAP Global Summary Beeswarm Plot (LightGBM on Test Set)", fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/12_shap_beeswarm.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("✓ SHAP Beeswarm saved to figures/12_shap_beeswarm.png")
    
    # 2. Global Bar Plot
    fig = plt.figure(figsize=(12, 8))
    shap.plots.bar(shap_values_lgb, max_display=20, show=False)
    plt.title("SHAP Global Mean |SHAP Value| (Feature Impact on Player Rating)", fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/13_shap_bar_global.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("✓ SHAP Bar Plot saved to figures/13_shap_bar_global.png")
    
    # 3. Dependence Plots for Top Features
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    top_dep_feats = ["consistency_score", "pressure_resistance", "distance_covered_km", "market_value_eur"]
    
    for i, feat in enumerate(top_dep_feats):
        if feat in feature_names:
            col_idx = feature_names.index(feat)
            ax = axes[i]
            # Custom scatter for dependence with interaction color
            x_vals = X_test[:, col_idx]
            y_vals = shap_values_lgb.values[:, col_idx]
            scatter = ax.scatter(x_vals, y_vals, c=X_test[:, feature_names.index("offensive_contribution")], 
                                 cmap="viridis", alpha=0.6, s=15)
            ax.set_title(f"SHAP Dependence: {feat}", fontsize=12, fontweight='bold')
            ax.set_xlabel(f"{feat} (Standardized)")
            ax.set_ylabel(f"SHAP value for {feat}")
            ax.grid(True, linestyle="--", alpha=0.5)
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label("offensive_contribution")
            
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/14_shap_dependence_plots.png", dpi=300)
    plt.close(fig)
    print("✓ SHAP Dependence plots saved to figures/14_shap_dependence_plots.png")
    
    # 4. Local Explanations for 3 Archetypes
    # Find High Performer, Low Performer, and Median Performer
    preds = best_tree_model.predict(X_test)
    high_idx = int(np.argmax(preds))
    low_idx = int(np.argmin(preds))
    median_val = np.median(preds)
    mid_idx = int(np.argmin(np.abs(preds - median_val)))
    
    # A. High Performer Waterfall
    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values_lgb[high_idx], max_display=12, show=False)
    plt.title(f"Local SHAP Waterfall: Star Performer (Predicted: {preds[high_idx]:.2f})", fontsize=12, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/15_shap_waterfall_high.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    # B. Low Performer Waterfall
    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values_lgb[low_idx], max_display=12, show=False)
    plt.title(f"Local SHAP Waterfall: Struggling Appearance (Predicted: {preds[low_idx]:.2f})", fontsize=12, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/16_shap_waterfall_low.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    # C. Average Midfielder Waterfall
    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values_lgb[mid_idx], max_display=12, show=False)
    plt.title(f"Local SHAP Waterfall: Typical Performance (Predicted: {preds[mid_idx]:.2f})", fontsize=12, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/17_shap_waterfall_mid.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    # D. Decision Plot for top 10 test samples
    fig = plt.figure(figsize=(12, 7))
    sample_sub = np.random.choice(len(X_test), 15, replace=False)
    shap.decision_plot(explainer_lgb.expected_value, shap_values_lgb.values[sample_sub], feature_names=feature_names, show=False)
    plt.title("SHAP Decision Plot: Cumulative Attributions for 15 Sampled Players", fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/19_shap_decision_plot.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("✓ Local SHAP explanations saved to figures/")
    
    # 5. Cross-Model SHAP Attribution Comparison
    print("\nComputing Cross-Model SHAP attributions...")
    # Compute mean absolute SHAP for RF, DT, and LightGBM
    models_to_compare = {
        "LightGBM": best_tree_model
    }
    
    # Also KernelExplainer on MLP (using sample of 50 background points and 50 test points for efficiency)
    background = shap.sample(X_train, 50, random_state=RANDOM_STATE)
    mlp_explainer = shap.KernelExplainer(mlp_model.predict, background)
    test_sub = X_test[:50]
    mlp_shap_vals = mlp_explainer.shap_values(test_sub, nsamples=100)
    
    # Compare feature importance rankings
    lgb_importance = np.abs(shap_values_lgb.values[:50]).mean(axis=0)
    mlp_importance = np.abs(mlp_shap_vals).mean(axis=0)
    
    df_cross = pd.DataFrame({
        "LightGBM_SHAP": lgb_importance,
        "MLP_Kernel_SHAP": mlp_importance
    }, index=feature_names)
    
    top_cross = df_cross.sort_values(by="LightGBM_SHAP", ascending=False).head(15)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    top_cross.plot(kind="bar", ax=ax, colormap="tab10")
    ax.set_title("Cross-Model SHAP Attribution Comparison: LightGBM vs Neural Network (MLP)", fontsize=13, fontweight='bold')
    ax.set_ylabel("Mean |SHAP Value|")
    ax.set_xticklabels(top_cross.index, rotation=45, ha="right")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/20_shap_cross_model_comparison.png", dpi=300)
    plt.close(fig)
    print("✓ Cross-model SHAP comparison saved to figures/20_shap_cross_model_comparison.png")
    
    return shap_values_lgb
