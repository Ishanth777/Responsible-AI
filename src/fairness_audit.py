"""
Responsible AI Fairness and Bias Audit Module
==============================================
Implements:
1. Group-wise prediction error analysis across age groups and positions
2. Demographic Parity, Equal Opportunity, Equalized Odds (via Fairlearn)
3. Group-wise MAE, RMSE, and systematic over/under-prediction detection
4. Fairness-accuracy trade-off visualization
5. Responsible AI limitations and recommendations
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.environ['MPLCONFIGDIR'] = '/tmp/mplconfig'
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)


def compute_groupwise_regression_errors(model, X_test, y_test, sensitive_df, feature_names, model_name="LightGBM"):
    """
    Analyze prediction errors across protected groups for regression.
    Groups: Age Group, Position.
    """
    y_pred = model.predict(X_test)
    residuals = y_test - y_pred
    
    sensitive_df = sensitive_df.copy()
    sensitive_df['y_true'] = y_test
    sensitive_df['y_pred'] = y_pred
    sensitive_df['residual'] = residuals
    sensitive_df['abs_error'] = np.abs(residuals)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. MAE by Position
    pos_errors = sensitive_df.groupby('position')['abs_error'].agg(['mean', 'std', 'count']).reset_index()
    pos_errors.columns = ['Position', 'MAE', 'Std', 'N']
    axes[0, 0].bar(pos_errors['Position'], pos_errors['MAE'], yerr=pos_errors['Std'],
                   color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'], capsize=5, alpha=0.85)
    axes[0, 0].set_title(f"Group-Wise MAE by Position ({model_name})", fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel("Mean Absolute Error (Rating Units)")
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)
    for j, row in pos_errors.iterrows():
        axes[0, 0].annotate(f"n={row['N']}", (row['Position'], row['MAE']+row['Std']+0.01),
                           ha='center', fontsize=9, color='gray')
    
    # 2. MAE by Age Group
    age_errors = sensitive_df.groupby('age_group')['abs_error'].agg(['mean', 'std', 'count']).reset_index()
    age_errors.columns = ['Age Group', 'MAE', 'Std', 'N']
    axes[0, 1].bar(age_errors['Age Group'], age_errors['MAE'], yerr=age_errors['Std'],
                   color=['#9467bd', '#8c564b', '#e377c2'], capsize=5, alpha=0.85)
    axes[0, 1].set_title(f"Group-Wise MAE by Age Group ({model_name})", fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel("Mean Absolute Error (Rating Units)")
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)
    for j, row in age_errors.iterrows():
        axes[0, 1].annotate(f"n={row['N']}", (row['Age Group'], row['MAE']+row['Std']+0.01),
                           ha='center', fontsize=9, color='gray')
    
    # 3. Residual Distribution by Position (Signed — reveals systematic bias)
    for pos in ['Goalkeeper', 'Defender', 'Midfielder', 'Forward']:
        subset = sensitive_df[sensitive_df['position'] == pos]['residual']
        if len(subset) > 0:
            sns.kdeplot(subset, label=f"{pos} (mean={subset.mean():.3f})", ax=axes[1, 0], linewidth=2)
    axes[1, 0].axvline(0, color='black', linestyle='--', lw=1.5)
    axes[1, 0].set_title("Residual Distribution by Position (Signed Errors)", fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel("Residual (Actual - Predicted)")
    axes[1, 0].legend(fontsize=9)
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)
    
    # 4. Residual Distribution by Age Group (Signed)
    for ag in sensitive_df['age_group'].dropna().unique():
        subset = sensitive_df[sensitive_df['age_group'] == ag]['residual']
        if len(subset) > 0:
            sns.kdeplot(subset, label=f"{ag} (mean={subset.mean():.3f})", ax=axes[1, 1], linewidth=2)
    axes[1, 1].axvline(0, color='black', linestyle='--', lw=1.5)
    axes[1, 1].set_title("Residual Distribution by Age Group (Signed Errors)", fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel("Residual (Actual - Predicted)")
    axes[1, 1].legend(fontsize=9)
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/24_fairness_groupwise_errors.png", dpi=300)
    plt.close(fig)
    print("✓ Fairness group-wise error analysis saved to figures/24_fairness_groupwise_errors.png")
    
    return pos_errors, age_errors, sensitive_df


def compute_classification_fairness(clf_model, X_test, y_test_clf, sensitive_df, model_name="LightGBM"):
    """
    Compute classification fairness metrics using Fairlearn:
    - Demographic Parity Difference
    - Equalized Odds Difference
    - Group-wise FPR and FNR
    """
    from fairlearn.metrics import (
        demographic_parity_difference,
        equalized_odds_difference,
        MetricFrame
    )
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    y_pred_clf = clf_model.predict(X_test)
    
    sensitive_col = sensitive_df['position'].values
    
    # MetricFrame for grouped evaluation
    metric_frame = MetricFrame(
        metrics={
            "Accuracy": accuracy_score,
            "Precision": lambda y, p: precision_score(y, p, zero_division=0),
            "Recall": lambda y, p: recall_score(y, p, zero_division=0),
            "F1": lambda y, p: f1_score(y, p, zero_division=0)
        },
        y_true=y_test_clf,
        y_pred=y_pred_clf,
        sensitive_features=sensitive_col
    )
    
    grouped_metrics = metric_frame.by_group
    
    # Demographic parity and equalized odds
    dp_diff = demographic_parity_difference(y_test_clf, y_pred_clf, sensitive_features=sensitive_col)
    eo_diff = equalized_odds_difference(y_test_clf, y_pred_clf, sensitive_features=sensitive_col)
    
    # Also do age group
    age_col = sensitive_df['age_group'].values
    
    metric_frame_age = MetricFrame(
        metrics={
            "Accuracy": accuracy_score,
            "Precision": lambda y, p: precision_score(y, p, zero_division=0),
            "Recall": lambda y, p: recall_score(y, p, zero_division=0),
            "F1": lambda y, p: f1_score(y, p, zero_division=0)
        },
        y_true=y_test_clf,
        y_pred=y_pred_clf,
        sensitive_features=age_col
    )
    
    grouped_metrics_age = metric_frame_age.by_group
    
    dp_diff_age = demographic_parity_difference(y_test_clf, y_pred_clf, sensitive_features=age_col)
    eo_diff_age = equalized_odds_difference(y_test_clf, y_pred_clf, sensitive_features=age_col)
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    grouped_metrics.plot(kind='bar', ax=axes[0], colormap='Set2', width=0.7)
    axes[0].set_title(f"Classification Metrics by Position ({model_name})\nDP Diff={dp_diff:.3f}, EO Diff={eo_diff:.3f}",
                      fontsize=12, fontweight='bold')
    axes[0].set_ylabel("Metric Value")
    axes[0].set_xticklabels(grouped_metrics.index, rotation=30, ha='right')
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="lower right", fontsize=9)
    
    grouped_metrics_age.plot(kind='bar', ax=axes[1], colormap='Set2', width=0.7)
    axes[1].set_title(f"Classification Metrics by Age Group ({model_name})\nDP Diff={dp_diff_age:.3f}, EO Diff={eo_diff_age:.3f}",
                      fontsize=12, fontweight='bold')
    axes[1].set_ylabel("Metric Value")
    axes[1].set_xticklabels(grouped_metrics_age.index, rotation=30, ha='right')
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="lower right", fontsize=9)
    
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/25_fairlearn_classification_fairness.png", dpi=300)
    plt.close(fig)
    print("✓ Fairlearn classification fairness saved to figures/25_fairlearn_classification_fairness.png")
    
    fairness_summary = {
        "position_metrics": grouped_metrics,
        "age_metrics": grouped_metrics_age,
        "demographic_parity_diff_position": dp_diff,
        "equalized_odds_diff_position": eo_diff,
        "demographic_parity_diff_age": dp_diff_age,
        "equalized_odds_diff_age": eo_diff_age,
    }
    
    return fairness_summary


def compute_nationality_fairness(model, X_test, y_test, sensitive_df, model_name="LightGBM"):
    """
    Analyze prediction errors across top-10 most represented nationalities.
    """
    y_pred = model.predict(X_test)
    sensitive_df = sensitive_df.copy()
    sensitive_df['abs_error'] = np.abs(y_test - y_pred)
    sensitive_df['residual'] = y_test - y_pred
    
    top_nations = sensitive_df['nationality'].value_counts().head(10).index
    subset = sensitive_df[sensitive_df['nationality'].isin(top_nations)]
    
    nation_errors = subset.groupby('nationality').agg(
        MAE=('abs_error', 'mean'),
        Mean_Residual=('residual', 'mean'),
        N=('abs_error', 'count')
    ).sort_values('MAE', ascending=False).reset_index()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ['#d62728' if r > 0 else '#2ca02c' for r in nation_errors['Mean_Residual']]
    bars = ax.bar(nation_errors['nationality'], nation_errors['MAE'], color=colors, alpha=0.85, width=0.6)
    ax.set_title(f"Group-Wise MAE by Nationality (Top 10, {model_name})\nRed=Underpredicted (bias against), Green=Overpredicted",
                 fontsize=12, fontweight='bold')
    ax.set_ylabel("Mean Absolute Error (Rating Units)")
    ax.set_xticklabels(nation_errors['nationality'], rotation=35, ha='right')
    ax.grid(True, linestyle="--", alpha=0.5)
    
    for i, row in nation_errors.iterrows():
        ax.annotate(f"n={row['N']}", (i, row['MAE']+0.005), ha='center', fontsize=9, color='gray')
    
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/26_fairness_nationality.png", dpi=300)
    plt.close(fig)
    print("✓ Nationality fairness plot saved to figures/26_fairness_nationality.png")
    
    return nation_errors
