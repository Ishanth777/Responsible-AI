# AAT Sheet: End-to-End Explainable AI (XAI) Audit on High-Dimensional Tabular Data

**Course:** Responsible and Explainable AI  
**Dataset:** FIFA World Cup 2026 Player Performance Dataset (`data/fifa_world_cup_2026_player_performance.csv`)  
**Executable Notebook:** [`notebooks/FIFA_WC2026_XAI_Audit.ipynb`](notebooks/FIFA_WC2026_XAI_Audit.ipynb)  
**Full Research Report:** [`report/research_report.md`](report/research_report.md)

---

## Team Members

| Name | USN |
|------|-----|
| **Ishanth G** | `1BM24CD023` |
| **Kruthika S** | `1BM24CD031` |
| **Aditi** | `1BM24CD002` |
| **S Rahul** | `1BM24CD054` |

---

## Dataset Summary

- **Raw Size:** 54,600 player-match rows × 75 columns
- **Active Player Filtering:** Filtered to `minutes_played > 0` (**31,558** active rows), removing 23,042 unused-substitute rows with degenerate 0.0 ratings.
- **Leakage Prevention:** Removed direct/lookahead leakage columns (`performance_score`, `tournament_rating`, `total_goals_tournament`, `total_assists_tournament`, `total_minutes_tournament`, `player_of_match_awards`) and arbitrary IDs (`player_id`, `player_name`, `jersey_number`, `club_name`, `match_id`, `match_date`, `stadium`, `city`).
- **Targets:**
  - **Regression:** `player_rating` (continuous)
  - **Classification:** `is_high_performer` (`player_rating >= 7.0`, 18.0% positive rate on test set)

---

## Part 1: Model Training & Baseline Setup

### 1.1 Group-Aware Split & Preprocessing (`Pipeline` + `ColumnTransformer`)
- **Splitting:** `GroupShuffleSplit` grouped by `match_id` (zero match overlap verified across all splits):
  - **Train:** 22,085 samples (735 matches)
  - **Validation:** 4,739 samples (157 matches)
  - **Holdout Test:** 4,734 samples (158 matches)
- **Preprocessing (`ColumnTransformer` inside `sklearn.pipeline.Pipeline`):**
  - Numeric features: `StandardScaler()`
  - Categorical features (`position`, `preferred_foot`, `tournament_stage`, `match_result`): `OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')`
  - **Total Encoded Features:** 69

### 1.2 Trained Model Families (Verified via End-to-End `Pipeline`)

| Category | Model | Test MAE | Test RMSE | Train R² | Test R² |
|---|---|---:|---:|---:|---:|
| **Model A (Interpretable Baseline)** | `DecisionTreeRegressor(max_depth=4)` | 0.5082 | 0.6351 | 0.2691 | 0.2363 |
| **Model A (Linear Baseline)** | `LinearRegression` | 0.4938 | 0.6156 | 0.3038 | 0.2827 |
| **Model B (Bagging Ensemble)** | `RandomForestRegressor` (200 trees, OOB R²=0.2980) | 0.4950 | 0.6180 | 0.4546 | 0.2770 |
| **Model C (Boosting)** | `XGBRegressor` | 0.4961 | 0.6195 | 0.5296 | 0.2735 |
| **Model C (Boosting)** | `LGBMRegressor` | 0.4953 | 0.6182 | 0.4521 | 0.2765 |
| **Model C (Neural)** | `MLPRegressor` (64-32, early stopping) | 0.5189 | 0.6478 | 0.3108 | 0.2055 |

---

## Part 2: Core Practical Tasks

### Task 1: Global Feature Importance via Permutation Importance
- **Implementation:** `sklearn.inspection.permutation_importance` on the holdout test set (`scoring='r2'`, `n_repeats=10`, `random_state=42`).
- **Top 5 Features (LightGBM):**
  1. `market_value_eur` — ΔR² = `0.0553 ± 0.0031`
  2. `consistency_score` — ΔR² = `0.0466 ± 0.0019`
  3. `goals_per_90` — ΔR² = `0.0335 ± 0.0015`
  4. `match_result_W` — ΔR² = `0.0191 ± 0.0023`
  5. `possession_impact` — ΔR² = `0.0176 ± 0.0018`
- **Figures:** `figures/10_permutation_importance.png`, `figures/11_mdi_vs_permutation.png`

### Task 2: Game-Theoretic Attributions with SHAP
- **Implementation:**
  - **Global Explanations:** `shap.TreeExplainer` beeswarm & global mean |SHAP| bar plots (`figures/12_shap_beeswarm.png`, `figures/13_shap_bar_global.png`), plus dependence plots (`figures/14_shap_dependence_plots.png`).
  - **Local Explanations:** Waterfall plots for high-, mid-, and low-rated players (`figures/15_shap_waterfall_high.png`, `figures/16_shap_waterfall_low.png`, `figures/17_shap_waterfall_mid.png`) and decision plot (`figures/19_shap_decision_plot.png`).
  - **Cross-Model Comparison:** `TreeExplainer` (LightGBM, XGBoost, Random Forest) vs `KernelExplainer` (MLP) (`figures/20_shap_cross_model_comparison.png`).

### Task 3: Tree-Specific Explainability & Extrapolation Testing
- **Tree-Specific Explainability:**
  - Shallow `DecisionTreeRegressor(max_depth=4)` structure visualized (`figures/09_decision_tree_visualization.png`) for transparent rule auditing.
  - Comparison of Mean Decrease in Impurity (MDI) vs Permutation Importance (`figures/11_mdi_vs_permutation.png`), highlighting split-frequency bias in tree ensembles toward high-cardinality continuous features.
- **Extrapolation & Out-of-Distribution (OOD) Testing:**
  - **OOD Detection:** `IsolationForest(contamination=0.05)` anomaly score distribution (`figures/23_ood_detection_drift.png`).
  - **Controlled Extrapolation:** Perturbing `consistency_score` and `distance_covered_km` from `-3.5σ` to `+7.0σ` (`figures/22_extrapolation_sensitivity.png`), demonstrating that tree ensembles (Random Forest, LightGBM) clamp/plateau outside the training support while Linear Regression and MLP extrapolate unboundedly.

### Task 4: Marginal & Local Effect Curves (PDP, ICE, and ALE)
- **Implementation:** Side-by-side comparison of **PDP + ICE** (`PartialDependenceDisplay.from_estimator(..., kind="both")`) and **ALE** (`PyALE.ale`) across the top 5 features (`market_value_eur`, `consistency_score`, `goals_per_90`, `match_result_W`, `possession_impact`).
- **Key Insight:** ALE removes correlation bias present in PDP when predictors (such as `market_value_eur` and `consistency_score`) are correlated, while ICE curves reveal individual-level heterogeneity across player positions and match contexts.
- **Figure:** `figures/21_pdp_ale_ice_comparison.png`
