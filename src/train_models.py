"""
Model Training Module
=====================
Trains three categories of models on preprocessed FIFA WC 2026 data:
A. Intrinsically Explainable: Linear/Logistic Regression, Decision Tree
B. Ensemble: Random Forest with OOB evaluation
C. Advanced ML: XGBoost, LightGBM, MLP Neural Network

All models are serialized via joblib for reproducibility.
"""

import os
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

os.environ['MPLCONFIGDIR'] = '/tmp/mplconfig'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier

import sys
sys.path.insert(0, os.path.dirname(__file__))
from data_pipeline import load_and_preprocess_pipeline

MODEL_DIR = "models"
FIG_DIR = "figures"
RANDOM_STATE = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def train_all_models():
    """Train and save all models."""
    data = load_and_preprocess_pipeline()
    X_train = data['X_train']
    X_val = data['X_val']
    y_reg_train = data['y_reg_train']
    y_reg_val = data['y_reg_val']
    y_clf_train = data['y_clf_train']
    y_clf_val = data['y_clf_val']
    feature_names = data['feature_names']

    models_reg = {}
    models_clf = {}

    # === CATEGORY A: INTRINSICALLY EXPLAINABLE ===
    print("=" * 60)
    print("TRAINING CATEGORY A: INTRINSICALLY EXPLAINABLE MODELS")
    print("=" * 60)

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_reg_train)
    models_reg["Linear Regression"] = lr

    # Logistic Regression
    logr = LogisticRegression(max_iter=500, C=1.0, random_state=RANDOM_STATE, solver='lbfgs')
    logr.fit(X_train, y_clf_train)
    models_clf["Logistic Regression"] = logr

    # Decision Tree (Depth-limited for interpretability)
    dt_reg = DecisionTreeRegressor(max_depth=4, min_samples_leaf=50, random_state=RANDOM_STATE)
    dt_reg.fit(X_train, y_reg_train)
    models_reg["Decision Tree"] = dt_reg

    dt_clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=50, random_state=RANDOM_STATE)
    dt_clf.fit(X_train, y_clf_train)
    models_clf["Decision Tree"] = dt_clf

    print("  [✓] Linear Regression & Logistic Regression trained.")
    print("  [✓] Decision Tree Regressor & Classifier (depth=4) trained.")

    # Decision Tree Visualization
    fig, ax = plt.subplots(figsize=(24, 10))
    plot_tree(dt_reg, feature_names=feature_names, filled=True, rounded=True,
              fontsize=7, ax=ax, proportion=True, impurity=True)
    ax.set_title("Decision Tree Regressor (max_depth=4) — Player Rating Prediction", fontsize=14, fontweight='bold')
    fig.savefig(f"{FIG_DIR}/09_decision_tree_visualization.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("  [✓] Decision Tree visualization saved to figures/09_decision_tree_visualization.png")

    # === CATEGORY B: ENSEMBLE LEARNING ===
    print(f"\n{'=' * 60}")
    print("TRAINING CATEGORY B: ENSEMBLE LEARNING (RANDOM FOREST)")
    print("=" * 60)

    rf_reg = RandomForestRegressor(
        n_estimators=200, max_depth=12, min_samples_leaf=10,
        oob_score=True, n_jobs=-1, random_state=RANDOM_STATE
    )
    rf_reg.fit(X_train, y_reg_train)
    models_reg["Random Forest"] = rf_reg

    rf_clf = RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=10,
        oob_score=True, n_jobs=-1, random_state=RANDOM_STATE
    )
    rf_clf.fit(X_train, y_clf_train)
    models_clf["Random Forest"] = rf_clf

    print(f"  [✓] Random Forest trained. Reg OOB R²: {rf_reg.oob_score_:.4f} | Clf OOB Acc: {rf_clf.oob_score_:.4f}")

    # === CATEGORY C: ADVANCED ML ===
    print(f"\n{'=' * 60}")
    print("TRAINING CATEGORY C: ADVANCED MACHINE LEARNING (XGBOOST, LIGHTGBM, MLP)")
    print("=" * 60)

    # XGBoost
    xgb_reg = XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
        n_jobs=-1, random_state=RANDOM_STATE, verbosity=0
    )
    xgb_reg.fit(X_train, y_reg_train, eval_set=[(X_val, y_reg_val)], verbose=False)
    models_reg["XGBoost"] = xgb_reg

    xgb_clf = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
        n_jobs=-1, random_state=RANDOM_STATE, verbosity=0, eval_metric='logloss'
    )
    xgb_clf.fit(X_train, y_clf_train, eval_set=[(X_val, y_clf_val)], verbose=False)
    models_clf["XGBoost"] = xgb_clf
    print("  [✓] XGBoost Regressor & Classifier trained.")

    # LightGBM
    lgb_reg = LGBMRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
        n_jobs=-1, random_state=RANDOM_STATE, verbose=-1
    )
    lgb_reg.fit(X_train, y_reg_train, eval_set=[(X_val, y_reg_val)])
    models_reg["LightGBM"] = lgb_reg

    lgb_clf = LGBMClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
        n_jobs=-1, random_state=RANDOM_STATE, verbose=-1
    )
    lgb_clf.fit(X_train, y_clf_train, eval_set=[(X_val, y_clf_val)])
    models_clf["LightGBM"] = lgb_clf
    print("  [✓] LightGBM Regressor & Classifier trained.")

    # Neural Network (MLP)
    mlp_reg = MLPRegressor(
        hidden_layer_sizes=(64, 32), activation='relu', solver='adam',
        max_iter=300, early_stopping=True, validation_fraction=0.15,
        random_state=RANDOM_STATE, batch_size=256, learning_rate_init=0.001
    )
    mlp_reg.fit(X_train, y_reg_train)
    models_reg["Neural Network (MLP)"] = mlp_reg

    mlp_clf = MLPClassifier(
        hidden_layer_sizes=(64, 32), activation='relu', solver='adam',
        max_iter=300, early_stopping=True, validation_fraction=0.15,
        random_state=RANDOM_STATE, batch_size=256, learning_rate_init=0.001
    )
    mlp_clf.fit(X_train, y_clf_train)
    models_clf["Neural Network (MLP)"] = mlp_clf
    print("  [✓] Multi-Layer Perceptron (64-32 ReLU) trained.")

    # Serialize all
    for name, model in models_reg.items():
        fname = name.replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(model, os.path.join(MODEL_DIR, f"{fname}_reg.joblib"))

    for name, model in models_clf.items():
        fname = name.replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(model, os.path.join(MODEL_DIR, f"{fname}_clf.joblib"))

    joblib.dump(feature_names, os.path.join(MODEL_DIR, "feature_names.joblib"))
    joblib.dump(data['preprocessor'], os.path.join(MODEL_DIR, "preprocessor.joblib"))
    print(f"\n  [✓] All models and transformers serialized to {MODEL_DIR}/")


if __name__ == "__main__":
    train_all_models()
