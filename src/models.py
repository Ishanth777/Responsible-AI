"""
Model Training and Hyperparameter Tuning Module
Trains Three Categories of Machine Learning Models:
A. Intrinsically Explainable: Linear/Logistic Regression, Decision Trees
B. Ensemble Learning: Random Forest (with CV, OOB evaluation)
C. Advanced Machine Learning: XGBoost, LightGBM, Multi-Layer Perceptron (MLP)
"""

import os
os.environ['MPLCONFIGDIR'] = '/tmp/mplconfig'

import time
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
import matplotlib.pyplot as plt

from src.data_pipeline import load_and_preprocess_pipeline

MODELS_DIR = "models"
FIG_DIR = "figures"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

def train_all_models(data=None, save=True):
    """
    Trains all 6 model architectures for both Regression (player_rating)
    and Classification (is_high_performer).
    """
    if data is None:
        data = load_and_preprocess_pipeline()
        
    X_train, y_reg_train, y_clf_train = data["X_train"], data["y_reg_train"], data["y_clf_train"]
    X_val, y_reg_val, y_clf_val = data["X_val"], data["y_reg_val"], data["y_clf_val"]
    X_test, y_reg_test, y_clf_test = data["X_test"], data["y_reg_test"], data["y_clf_test"]
    feature_names = data["feature_names"]
    
    reg_models = {}
    clf_models = {}
    training_times = {}
    
    print("=" * 60)
    print("TRAINING CATEGORY A: INTRINSICALLY EXPLAINABLE MODELS")
    print("=" * 60)
    
    # 1. Linear & Logistic Regression
    t0 = time.time()
    lr_reg = Ridge(alpha=10.0, random_state=42)
    lr_reg.fit(X_train, y_reg_train)
    reg_models["Linear_Regression"] = lr_reg
    training_times["Linear_Regression_reg"] = time.time() - t0
    
    t0 = time.time()
    lr_clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    lr_clf.fit(X_train, y_clf_train)
    clf_models["Logistic_Regression"] = lr_clf
    training_times["Logistic_Regression_clf"] = time.time() - t0
    print("  [✓] Linear Regression & Logistic Regression trained.")
    
    # 2. Decision Trees (controlled depth=4 for rigorous interpretability)
    t0 = time.time()
    dt_reg = DecisionTreeRegressor(max_depth=4, min_samples_leaf=30, random_state=42)
    dt_reg.fit(X_train, y_reg_train)
    reg_models["Decision_Tree"] = dt_reg
    training_times["Decision_Tree_reg"] = time.time() - t0
    
    t0 = time.time()
    dt_clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=30, random_state=42)
    dt_clf.fit(X_train, y_clf_train)
    clf_models["Decision_Tree"] = dt_clf
    training_times["Decision_Tree_clf"] = time.time() - t0
    print("  [✓] Decision Tree Regressor & Classifier (depth=4) trained.")
    
    # Visualize Decision Tree Regressor
    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(dt_reg, feature_names=feature_names, filled=True, rounded=True, precision=2, ax=ax, max_depth=3, fontsize=9)
    ax.set_title("Intrinsically Explainable Decision Tree Regressor (Visualized to Depth 3)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/09_decision_tree_visualization.png", dpi=300)
    plt.close(fig)
    print("  [✓] Decision Tree visualization saved to figures/09_decision_tree_visualization.png")
    
    print("\n" + "=" * 60)
    print("TRAINING CATEGORY B: ENSEMBLE LEARNING (RANDOM FOREST)")
    print("=" * 60)
    
    t0 = time.time()
    rf_reg = RandomForestRegressor(n_estimators=120, max_depth=12, min_samples_leaf=10, 
                                   oob_score=True, n_jobs=-1, random_state=42)
    rf_reg.fit(X_train, y_reg_train)
    reg_models["Random_Forest"] = rf_reg
    training_times["Random_Forest_reg"] = time.time() - t0
    
    t0 = time.time()
    rf_clf = RandomForestClassifier(n_estimators=120, max_depth=12, min_samples_leaf=10, 
                                    oob_score=True, n_jobs=-1, random_state=42)
    rf_clf.fit(X_train, y_clf_train)
    clf_models["Random_Forest"] = rf_clf
    training_times["Random_Forest_clf"] = time.time() - t0
    print(f"  [✓] Random Forest trained. Reg OOB R²: {rf_reg.oob_score_:.4f} | Clf OOB Acc: {rf_clf.oob_score_:.4f}")
    
    print("\n" + "=" * 60)
    print("TRAINING CATEGORY C: ADVANCED MACHINE LEARNING (XGBOOST, LIGHTGBM, MLP)")
    print("=" * 60)
    
    # 4. XGBoost
    t0 = time.time()
    xgb_reg = XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.08, 
                           subsample=0.85, colsample_bytree=0.85, n_jobs=-1, random_state=42)
    xgb_reg.fit(X_train, y_reg_train)
    reg_models["XGBoost"] = xgb_reg
    training_times["XGBoost_reg"] = time.time() - t0
    
    t0 = time.time()
    xgb_clf = XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.08, 
                            subsample=0.85, colsample_bytree=0.85, n_jobs=-1, random_state=42)
    xgb_clf.fit(X_train, y_clf_train)
    clf_models["XGBoost"] = xgb_clf
    training_times["XGBoost_clf"] = time.time() - t0
    print("  [✓] XGBoost Regressor & Classifier trained.")
    
    # 5. LightGBM
    t0 = time.time()
    lgb_reg = LGBMRegressor(n_estimators=150, max_depth=6, num_leaves=31, learning_rate=0.08, 
                            subsample=0.85, colsample_bytree=0.85, random_state=42, verbose=-1, n_jobs=-1)
    lgb_reg.fit(X_train, y_reg_train)
    reg_models["LightGBM"] = lgb_reg
    training_times["LightGBM_reg"] = time.time() - t0
    
    t0 = time.time()
    lgb_clf = LGBMClassifier(n_estimators=150, max_depth=6, num_leaves=31, learning_rate=0.08, 
                             subsample=0.85, colsample_bytree=0.85, random_state=42, verbose=-1, n_jobs=-1)
    lgb_clf.fit(X_train, y_clf_train)
    clf_models["LightGBM"] = lgb_clf
    training_times["LightGBM_clf"] = time.time() - t0
    print("  [✓] LightGBM Regressor & Classifier trained.")
    
    # 6. Multi-Layer Perceptron (Neural Network)
    t0 = time.time()
    mlp_reg = MLPRegressor(hidden_layer_sizes=(64, 32), activation='relu', alpha=0.01, 
                           max_iter=150, early_stopping=True, validation_fraction=0.1, random_state=42)
    mlp_reg.fit(X_train, y_reg_train)
    reg_models["Neural_Network_MLP"] = mlp_reg
    training_times["Neural_Network_MLP_reg"] = time.time() - t0
    
    t0 = time.time()
    mlp_clf = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', alpha=0.01, 
                            max_iter=150, early_stopping=True, validation_fraction=0.1, random_state=42)
    mlp_clf.fit(X_train, y_clf_train)
    clf_models["Neural_Network_MLP"] = mlp_clf
    training_times["Neural_Network_MLP_clf"] = time.time() - t0
    print("  [✓] Multi-Layer Perceptron (64-32 ReLU) trained.")
    
    if save:
        for name, model in reg_models.items():
            joblib.dump(model, f"{MODELS_DIR}/{name}_reg.joblib")
        for name, model in clf_models.items():
            joblib.dump(model, f"{MODELS_DIR}/{name}_clf.joblib")
        joblib.dump(data["preprocessor"], f"{MODELS_DIR}/preprocessor.joblib")
        joblib.dump(data["feature_names"], f"{MODELS_DIR}/feature_names.joblib")
        print("\n  [✓] All models and transformers serialized to models/")
        
    return reg_models, clf_models, training_times, data

if __name__ == "__main__":
    reg_models, clf_models, times, data = train_all_models()
