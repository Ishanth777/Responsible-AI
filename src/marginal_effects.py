"""
Marginal and Local Effect Curves Module
========================================
Implements:
1. Partial Dependence Plots (PDP)
2. Accumulated Local Effects (ALE) via PyALE
3. Individual Conditional Expectation (ICE)
Compares all three methods across 5 core features to expose nonlinearities
and explain the critical advantages of ALE when features are correlated.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay
from PyALE import ale

os.environ['MPLCONFIGDIR'] = '/tmp/mplconfig'
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)


def compute_pdp_ice_ale(model, X_train, X_test, feature_names, df_train_raw, top_features=None):
    """
    Computes and plots PDP, ICE, and ALE curves for top features.
    """
    if top_features is None:
        top_features = ["consistency_score", "pressure_resistance", "distance_covered_km", "goals_per_90", "market_value_eur"]
        
    # Filter features that exist in feature_names
    valid_feats = [f for f in top_features if f in feature_names]
    n_feats = len(valid_feats)
    
    print(f"Generating PDP, ICE, and ALE curves for: {valid_feats}")
    
    # 1. Scikit-learn PartialDependenceDisplay for PDP and ICE
    fig, axes = plt.subplots(n_feats, 3, figsize=(18, 4 * n_feats))
    
    # Create DataFrame for model prediction with column names
    X_test_df = pd.DataFrame(X_test, columns=feature_names)
    X_train_df = pd.DataFrame(X_train, columns=feature_names)
    
    for i, feat in enumerate(valid_feats):
        feat_idx = feature_names.index(feat)
        
        # A. PDP + ICE on axes[i, 0]
        # PartialDependenceDisplay computes both PDP (average) and ICE (individual lines)
        display = PartialDependenceDisplay.from_estimator(
            model,
            X_test,
            features=[feat_idx],
            feature_names=feature_names,
            kind="both",  # both PDP and ICE
            subsample=50, # 50 individual ICE curves for clarity
            random_state=42,
            ax=axes[i, 0],
            line_kw={"color": "red", "linewidth": 2.5, "label": "PDP (Average)"},
            ice_lines_kw={"color": "#1f77b4", "alpha": 0.2, "linewidth": 0.8}
        )
        axes[i, 0].set_title(f"PDP & ICE: {feat}", fontsize=12, fontweight='bold')
        axes[i, 0].set_xlabel(f"{feat} (Standardized)")
        axes[i, 0].set_ylabel("Predicted Player Rating")
        axes[i, 0].grid(True, linestyle="--", alpha=0.5)
        
        # B. Pure PDP with Confidence/Range on axes[i, 1]
        display_pdp = PartialDependenceDisplay.from_estimator(
            model,
            X_test,
            features=[feat_idx],
            feature_names=feature_names,
            kind="average",
            ax=axes[i, 1],
            line_kw={"color": "#2ca02c", "linewidth": 2.5}
        )
        axes[i, 1].set_title(f"PDP Marginal Effect: {feat}", fontsize=12, fontweight='bold')
        axes[i, 1].set_xlabel(f"{feat} (Standardized)")
        axes[i, 1].set_ylabel("Average Partial Effect")
        axes[i, 1].grid(True, linestyle="--", alpha=0.5)
        
        # C. Accumulated Local Effects (ALE) on axes[i, 2]
        # PyALE calculates local differences within window bins
        try:
            # ALE wrapper requires DataFrame and model.predict
            ale_eff = ale(
                X=X_train_df.sample(2000, random_state=42),
                model=model,
                feature=[feat],
                grid_size=20,
                include_CI=True,
                C=0.95,
                plot=False
            )
            # Plot ALE
            ax_ale = axes[i, 2]
            ax_ale.plot(ale_eff.index, ale_eff['eff'], color='#9467bd', linewidth=2.5, label="ALE Local Effect")
            if 'lowerCI_95%' in ale_eff.columns and 'upperCI_95%' in ale_eff.columns:
                ax_ale.fill_between(ale_eff.index, ale_eff['lowerCI_95%'], ale_eff['upperCI_95%'], 
                                   color='#9467bd', alpha=0.2, label="95% CI")
            ax_ale.set_title(f"ALE (Accumulated Local Effects): {feat}", fontsize=12, fontweight='bold')
            ax_ale.set_xlabel(f"{feat} (Standardized)")
            ax_ale.set_ylabel("Main Effect on Rating")
            ax_ale.grid(True, linestyle="--", alpha=0.5)
            ax_ale.legend(loc="upper left", fontsize=9)
        except Exception as e:
            axes[i, 2].text(0.5, 0.5, f"ALE Computation Note: {str(e)[:40]}", ha='center', va='center')
            axes[i, 2].set_title(f"ALE: {feat}", fontsize=12)
            
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/21_pdp_ale_ice_comparison.png", dpi=300)
    plt.close(fig)
    print("✓ PDP, ICE, and ALE comparison saved to figures/21_pdp_ale_ice_comparison.png")
