"""
Master Orchestrator: End-to-End XAI Pipeline Execution
======================================================
Loads pre-trained models and serialized preprocessors, then runs:
1. Model Evaluation and Comparison (Regression + Classification)
2. Permutation Feature Importance
3. SHAP Global and Local Explanations (TreeExplainer + KernelExplainer)
4. Cross-Model SHAP Comparison
5. PDP, ALE, and ICE Marginal Effect Curves
6. Extrapolation and OOD Testing
7. Fairness and Responsible AI Audit
8. Summary Tables and Final Comparison
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib

os.environ['MPLCONFIGDIR'] = '/tmp/mplconfig'
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from data_pipeline import load_and_preprocess_pipeline
from evaluation import evaluate_regression_models, evaluate_classification_models
from explainability import compute_permutation_importance, compute_shap_explanations
from marginal_effects import compute_pdp_ice_ale
from extrapolation import run_extrapolation_experiments
from fairness_audit import (
    compute_groupwise_regression_errors,
    compute_classification_fairness,
    compute_nationality_fairness
)

FIG_DIR = "figures"
MODEL_DIR = "models"


def load_all_models():
    """Load all serialized models from disk."""
    models_reg = {}
    models_clf = {}
    
    reg_names = [
        ("Linear_Regression_reg", "Linear Regression"),
        ("Decision_Tree_reg", "Decision Tree"),
        ("Random_Forest_reg", "Random Forest"),
        ("XGBoost_reg", "XGBoost"),
        ("LightGBM_reg", "LightGBM"),
        ("Neural_Network_MLP_reg", "Neural Network (MLP)")
    ]
    
    clf_names = [
        ("Logistic_Regression_clf", "Logistic Regression"),
        ("Decision_Tree_clf", "Decision Tree"),
        ("Random_Forest_clf", "Random Forest"),
        ("XGBoost_clf", "XGBoost"),
        ("LightGBM_clf", "LightGBM"),
        ("Neural_Network_MLP_clf", "Neural Network (MLP)")
    ]
    
    for fname, display_name in reg_names:
        path = os.path.join(MODEL_DIR, f"{fname}.joblib")
        if os.path.exists(path):
            models_reg[display_name] = joblib.load(path)
            print(f"  Loaded {display_name} (reg)")
    
    for fname, display_name in clf_names:
        path = os.path.join(MODEL_DIR, f"{fname}.joblib")
        if os.path.exists(path):
            models_clf[display_name] = joblib.load(path)
            print(f"  Loaded {display_name} (clf)")
    
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.joblib"))
    
    return models_reg, models_clf, feature_names


def main():
    print("=" * 70)
    print("END-TO-END EXPLAINABLE AI PIPELINE — FIFA WC 2026")
    print("=" * 70)
    
    # 1. Load preprocessed data
    print("\n[1/8] Loading and preprocessing data...")
    data = load_and_preprocess_pipeline()
    X_train = data['X_train']
    X_val = data['X_val']
    X_test = data['X_test']
    y_reg_train = data['y_reg_train']
    y_reg_val = data['y_reg_val']
    y_reg_test = data['y_reg_test']
    y_clf_train = data['y_clf_train']
    y_clf_val = data['y_clf_val']
    y_clf_test = data['y_clf_test']
    feature_names = data['feature_names']
    sensitive_test = data['sensitive_test']
    
    # 2. Load models
    print("\n[2/8] Loading trained models...")
    models_reg, models_clf, saved_feature_names = load_all_models()
    
    # 3. Model Evaluation
    print("\n[3/8] Evaluating models...")
    reg_results, reg_preds = evaluate_regression_models(
        models_reg, X_train, y_reg_train, X_test, y_reg_test
    )
    print("\n=== REGRESSION RESULTS ===")
    print(reg_results.to_string(float_format="%.4f"))
    
    clf_results = evaluate_classification_models(
        models_clf, X_train, y_clf_train, X_test, y_clf_test
    )
    print("\n=== CLASSIFICATION RESULTS ===")
    print(clf_results.to_string(float_format="%.4f"))
    
    # Save results tables
    reg_results.to_csv("figures/regression_results.csv")
    clf_results.to_csv("figures/classification_results.csv")
    
    # 4. Permutation Importance (on best model: LightGBM)
    print("\n[4/8] Computing Permutation Feature Importance...")
    best_reg_model = models_reg.get("LightGBM", models_reg.get("XGBoost"))
    top_feats, top_means, top_stds = compute_permutation_importance(
        best_reg_model, X_test, y_reg_test, feature_names
    )
    
    # 5. SHAP Explanations
    print("\n[5/8] Computing SHAP Explanations...")
    mlp_model = models_reg.get("Neural Network (MLP)")
    shap_values = compute_shap_explanations(
        best_reg_model, mlp_model, X_train, X_test, feature_names
    )
    
    # 6. PDP, ALE, ICE
    print("\n[6/8] Computing PDP, ALE, and ICE curves...")
    # Use top features from permutation importance
    pdp_features = top_feats[:5] if len(top_feats) >= 5 else top_feats
    compute_pdp_ice_ale(
        best_reg_model, X_train, X_test, feature_names,
        df_train_raw=data['train_df_raw'],
        top_features=pdp_features
    )
    
    # 7. Extrapolation Testing
    print("\n[7/8] Running Extrapolation and OOD Testing...")
    run_extrapolation_experiments(models_reg, X_train, X_test, feature_names)
    
    # 8. Fairness Audit
    print("\n[8/8] Running Fairness and Responsible AI Audit...")
    pos_errors, age_errors, test_audit_df = compute_groupwise_regression_errors(
        best_reg_model, X_test, y_reg_test, sensitive_test, feature_names
    )
    print("\nGroup-wise MAE by Position:")
    print(pos_errors.to_string(index=False))
    print("\nGroup-wise MAE by Age Group:")
    print(age_errors.to_string(index=False))
    
    best_clf_model = models_clf.get("LightGBM", models_clf.get("XGBoost"))
    fairness_summary = compute_classification_fairness(
        best_clf_model, X_test, y_clf_test, sensitive_test
    )
    print(f"\nDemographic Parity Diff (Position): {fairness_summary['demographic_parity_diff_position']:.4f}")
    print(f"Equalized Odds Diff (Position): {fairness_summary['equalized_odds_diff_position']:.4f}")
    print(f"Demographic Parity Diff (Age): {fairness_summary['demographic_parity_diff_age']:.4f}")
    print(f"Equalized Odds Diff (Age): {fairness_summary['equalized_odds_diff_age']:.4f}")
    
    nation_errors = compute_nationality_fairness(
        best_reg_model, X_test, y_reg_test, sensitive_test
    )
    
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE — All figures saved to figures/")
    print("=" * 70)
    
    return reg_results, clf_results


if __name__ == "__main__":
    main()
