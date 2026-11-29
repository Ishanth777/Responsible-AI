"""
Data Preprocessing, Feature Engineering, and Group-Aware Splitting Pipeline
FIFA World Cup 2026 Player Performance Dataset
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

DATA_PATH = "data/fifa_world_cup_2026_player_performance.csv"

def get_age_group(age):
    if age < 24:
        return "Youth (<24)"
    elif age <= 29:
        return "Prime (24-29)"
    else:
        return "Veteran (>=30)"

def load_and_preprocess_pipeline(data_path=DATA_PATH, random_state=42):
    """
    Loads raw data, filters active players, constructs targets,
    performs group-aware train-val-test split (70:15:15 by match_id),
    and fits a strict ColumnTransformer without data leakage.
    """
    df = pd.read_csv(data_path)
    
    # Filter active players (minutes_played > 0)
    # Rationale: Unused substitutes with 0 minutes have degenerate 0 ratings and zero stats
    active_mask = df['minutes_played'] > 0
    df_active = df[active_mask].copy().reset_index(drop=True)
    
    # Feature Engineering
    # 1. Age group for fairness auditing
    df_active['age_group'] = df_active['age'].apply(get_age_group)
    
    # 2. Per-90 standardized rates
    df_active['goals_per_90'] = (df_active['goals'] / df_active['minutes_played']) * 90.0
    df_active['assists_per_90'] = (df_active['assists'] / df_active['minutes_played']) * 90.0
    df_active['shots_per_90'] = (df_active['shots'] / df_active['minutes_played']) * 90.0
    df_active['tackles_per_90'] = (df_active['tackles'] / df_active['minutes_played']) * 90.0
    
    # 3. Targets
    # Primary: Continuous Player Rating (Regression)
    y_reg = df_active['player_rating'].values
    
    # Secondary: High-Performance Match (Classification: Rating >= 7.0)
    # In professional football scouting, ratings >= 7.0 denote an outstanding match
    y_clf = (df_active['player_rating'] >= 7.0).astype(int).values
    
    # Define features to strictly exclude to prevent leakage and spurious identity memorization
    leakage_and_id_cols = [
        # Direct target leakage
        'player_rating', 'performance_score',
        # Tournament-level future lookahead leakage
        'tournament_rating', 'total_goals_tournament', 'total_assists_tournament',
        'total_minutes_tournament', 'player_of_match_awards',
        # Arbitrary identifiers
        'player_id', 'player_name', 'jersey_number', 'club_name',
        # Match metadata not intrinsic to player tactical profile
        'match_id', 'match_date', 'stadium', 'city'
    ]
    
    # Protected / Sensitive attributes for fairness auditing (keep separately)
    sensitive_df = df_active[['position', 'age_group', 'nationality', 'team']].copy()
    
    # Predictor candidates
    feature_cols = [c for c in df_active.columns if c not in leakage_and_id_cols]
    X_df = df_active[feature_cols].copy()
    
    # Categorical and numerical separation
    cat_cols = ['position', 'preferred_foot', 'tournament_stage', 'match_result']
    num_cols = [c for c in feature_cols if c not in cat_cols and c not in ['age_group', 'nationality', 'team', 'opponent_team']]
    
    # Keep only defined predictors
    X_df = X_df[cat_cols + num_cols]
    
    # Group-Aware Splitting by match_id (70% train, 15% val, 15% test)
    # Prevents intra-match tactical correlations and shared match outcomes from leaking across folds
    groups = df_active['match_id'].values
    
    gss1 = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=random_state)
    train_idx, temp_idx = next(gss1.split(X_df, y_reg, groups=groups))
    
    temp_groups = groups[temp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=random_state)
    val_rel_idx, test_rel_idx = next(gss2.split(temp_idx, groups=temp_groups))
    
    val_idx = temp_idx[val_rel_idx]
    test_idx = temp_idx[test_rel_idx]
    
    # Verify zero group leakage
    train_matches = set(groups[train_idx])
    val_matches = set(groups[val_idx])
    test_matches = set(groups[test_idx])
    assert len(train_matches.intersection(val_matches)) == 0, "Train-Val match leakage detected!"
    assert len(train_matches.intersection(test_matches)) == 0, "Train-Test match leakage detected!"
    assert len(val_matches.intersection(test_matches)) == 0, "Val-Test match leakage detected!"
    
    # Build Scikit-Learn ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), cat_cols)
        ]
    )
    
    # Fit strictly on train fold
    X_train_df = X_df.iloc[train_idx]
    X_val_df = X_df.iloc[val_idx]
    X_test_df = X_df.iloc[test_idx]
    
    X_train = preprocessor.fit_transform(X_train_df)
    X_val = preprocessor.transform(X_val_df)
    X_test = preprocessor.transform(X_test_df)
    
    # Extract transformed feature names
    cat_encoder = preprocessor.named_transformers_['cat']
    cat_feature_names = list(cat_encoder.get_feature_names_out(cat_cols))
    all_feature_names = num_cols + cat_feature_names
    
    data_dict = {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_reg_train": y_reg[train_idx], "y_reg_val": y_reg[val_idx], "y_reg_test": y_reg[test_idx],
        "y_clf_train": y_clf[train_idx], "y_clf_val": y_clf[val_idx], "y_clf_test": y_clf[test_idx],
        "feature_names": all_feature_names,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "preprocessor": preprocessor,
        "sensitive_train": sensitive_df.iloc[train_idx].reset_index(drop=True),
        "sensitive_val": sensitive_df.iloc[val_idx].reset_index(drop=True),
        "sensitive_test": sensitive_df.iloc[test_idx].reset_index(drop=True),
        "train_df_raw": X_train_df.reset_index(drop=True),
        "test_df_raw": X_test_df.reset_index(drop=True),
        "split_counts": {
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
            "train_matches": len(train_matches),
            "val_matches": len(val_matches),
            "test_matches": len(test_matches)
        }
    }
    
    return data_dict

if __name__ == "__main__":
    data = load_and_preprocess_pipeline()
    print("Preprocessing completed successfully:")
    print(f"  Train samples: {data['split_counts']['train']:,} ({data['split_counts']['train_matches']} matches)")
    print(f"  Val samples:   {data['split_counts']['val']:,} ({data['split_counts']['val_matches']} matches)")
    print(f"  Test samples:  {data['split_counts']['test']:,} ({data['split_counts']['test_matches']} matches)")
    print(f"  Feature count after encoding: {len(data['feature_names'])}")
    print(f"  High-performance match rate (test): {np.mean(data['y_clf_test'])*100:.2f}%")
