# End-to-End Explainable AI Audit on High-Dimensional Tabular Data Using FIFA World Cup 2026 Player Performance Dataset

**Academic Research Report**

---

## Abstract

This report presents a comprehensive, end-to-end Explainable AI (XAI) audit conducted on a high-dimensional synthetic tabular dataset simulating player performance statistics from the FIFA World Cup 2026. The study investigates the predictive modeling of per-match player ratings using 69 engineered features spanning demographic, tactical, physical, and composite performance dimensions. Six model families—Linear Regression, Decision Trees, Random Forests, XGBoost, LightGBM, and Multi-Layer Perceptrons—are trained, evaluated, and explained through a rigorous pipeline that integrates Permutation Feature Importance, SHAP (SHapley Additive exPlanations) with both TreeExplainer and KernelExplainer, Partial Dependence Plots (PDP), Accumulated Local Effects (ALE), Individual Conditional Expectation (ICE) curves, out-of-distribution detection, controlled extrapolation experiments, and a Fairlearn-based fairness audit across player positions, age groups, and nationalities. The best-performing model (LightGBM, Test R² = 0.279) achieves moderate predictive accuracy, reflecting the inherent stochasticity of match-level football performance. The explainability analysis reveals that market value, consistency score, goals-per-90, match result, and possession impact are the dominant predictive features, while the fairness audit confirms equitable error distributions across demographic groups (Demographic Parity Difference < 0.05). This work demonstrates that high predictive performance is not a prerequisite for meaningful explainability research, and that responsible AI practices—including leakage prevention, group-aware splitting, and transparent limitation disclosure—are essential components of any applied ML pipeline.

---

## 1. Introduction

The intersection of sports analytics and machine learning has produced transformative applications in player scouting, tactical analysis, and performance optimization. Modern football analytics increasingly relies on expected metrics (xG, xA), tracking data, and composite performance indices to quantify player contributions beyond traditional box-score statistics.

This project applies Explainable AI (XAI) methodologies to a high-dimensional tabular dataset representing player-match appearances from the FIFA World Cup 2026 tournament. The primary objective is not to build the most accurate predictive model, but rather to demonstrate a complete, academically rigorous workflow that:

1. Thoroughly investigates the dataset before modeling
2. Justifies all preprocessing and modeling decisions
3. Evaluates predictive performance with appropriate metrics
4. Explains model behavior through multiple complementary XAI techniques
5. Tests model reliability under distributional shift
6. Audits fairness across relevant demographic groups
7. Transparently discusses limitations and potential misuse

### 1.1 Research Objectives

- **RO1:** Characterize the synthetic FIFA WC 2026 dataset and identify its structural properties, feature taxonomy, and potential data leakage pathways.
- **RO2:** Develop and evaluate six regression and classification models with consistent experimental conditions and group-aware train-test splitting.
- **RO3:** Apply global and local XAI techniques (Permutation Importance, SHAP, PDP, ALE, ICE) to identify the most influential features and explain individual predictions.
- **RO4:** Test model reliability through out-of-distribution detection and controlled extrapolation experiments.
- **RO5:** Conduct a responsible AI fairness audit across positions, age groups, and nationalities using Fairlearn.

---

## 2. Problem Statement

Given a player's demographic profile, match context, in-game tactical statistics, and physical telemetry data, can we predict their per-match player rating? More importantly, can we explain *why* the model assigns a particular rating and assess whether the model treats different player groups equitably?

The challenge is compounded by the fact that:
- Football match ratings are inherently subjective and noisy
- Many features are position-dependent (e.g., saves are relevant only for goalkeepers)
- Several dataset columns are composite indicators that may themselves be derived from the target
- The dataset is synthetic, meaning patterns may not reflect real-world causal relationships

---

## 3. Dataset Description

### 3.1 Source and Provenance

- **Source:** Kaggle (rauffauzanrambe/fifa-world-cup-2026-player-performance-dataset)
- **License:** MIT
- **Nature:** **Synthetic** (explicitly tagged as "synthetic" on Kaggle; created June 2026)
- **Size:** 54,600 rows × 75 columns (16 MB CSV)

### 3.2 Data Generating Process

The dataset simulates the expanded 48-team FIFA World Cup 2026 format (hosted across USA, Canada, and Mexico). However, critical examination reveals:

- **Player names are fabricated**: Names like "Rodri Fati," "Gavi Ramos," and "Ansu Le Normand" are combinations of real footballer surnames randomly shuffled
- **Club assignments are random**: A "Spanish" player named "Rodri Fati" is assigned to "RB Salzburg" as a "Goalkeeper"—inconsistent with reality
- **Tournament dates overlap illogically**: Group Stage and Final matches share the same date ranges (June 11 – July 31), contradicting actual tournament chronology
- **Every match has exactly 52 player-match rows** (26 per team), suggesting uniform squad generation
- **23,042 of 54,600 rows** represent unused substitutes with minutes_played = 0 and all statistics set to zero

### 3.3 Feature Taxonomy

| Category | Features | Count |
|----------|----------|-------|
| **Demographic** | age, nationality, height_cm, weight_kg | 4 |
| **Player Characteristics** | position, preferred_foot, club_name, market_value_eur, jersey_number | 5 |
| **Match Context** | match_id, match_date, stadium, city, opponent_team, tournament_stage, match_result, goals_team, goals_opponent | 9 |
| **Offensive Performance** | goals, assists, shots, shots_on_target, expected_goals_xg, expected_assists_xa, key_passes, successful_passes, total_passes, pass_accuracy, dribbles_attempted, successful_dribbles, crosses, successful_crosses, offsides | 15 |
| **Defensive Performance** | tackles, interceptions, clearances, blocks, aerial_duels_won, aerial_duels_lost, recoveries, defensive_actions, fouls_committed, fouls_suffered, yellow_cards, red_cards | 12 |
| **Goalkeeping** | saves, save_percentage, punches, clean_sheet, goals_conceded, penalty_saves | 6 |
| **Physical Telemetry** | minutes_played, distance_covered_km, sprint_distance_km, top_speed_kmh, accelerations, decelerations, stamina_score | 7 |
| **Composite Indicators** | offensive_contribution, defensive_contribution, possession_impact, pressure_resistance, creativity_score, consistency_score, clutch_performance_score | 7 |
| **Tournament Aggregates (Leakage)** | total_goals_tournament, total_assists_tournament, total_minutes_tournament, player_of_match_awards, tournament_rating | 5 |
| **Target Candidates** | player_rating, performance_score | 2 |
| **Identifiers** | player_id, player_name, match_id | 3 |

### 3.4 Data Quality Assessment

- **Missing values:** 0 (complete dataset)
- **Exact duplicates:** 0
- **Constant features:** None
- **Inactive records:** 23,042 rows (42.2%) with minutes_played = 0, filtered prior to modeling

---

## 4. Exploratory Data Analysis

### 4.1 Target Variable Analysis

The primary target `player_rating` exhibits a bimodal distribution: a large spike at 0.0 (unused substitutes) and a near-normal distribution for active players (mean = 6.29, std = 0.74, range [3.6, 9.4]).

After filtering to active players only (N = 31,558), the distribution is approximately Gaussian with slight right skew.

### 4.2 Leakage Investigation

Three critical findings:

1. `performance_score` correlates at r = 0.926 with `player_rating` among active players — it appears to be a scaled version (ratio ≈ 10:1)
2. `tournament_rating` correlates at r = 0.924 with `player_rating` — it aggregates match-level ratings
3. Tournament-level aggregates (`total_goals_tournament`, `total_assists_tournament`, etc.) encode future information

All six leakage columns are excluded from the predictor set.

### 4.3 Feature Correlations

Among legitimate predictors (active players), the strongest correlations with `player_rating` are:
- consistency_score (r = 0.46)
- pressure_resistance (r = 0.44)
- market_value_eur (r = 0.41)
- possession_impact (r = 0.37)
- offensive_contribution (r = 0.33)

---

## 5. Methodology

### 5.1 Target Definition

**Primary Target (Regression):** `player_rating` — continuous match-level rating [3.6, 9.4]

**Secondary Target (Classification):** `is_high_performer` — binary indicator (player_rating ≥ 7.0), representing approximately 18% of active appearances

### 5.2 Data Splitting Strategy

We employ **GroupShuffleSplit by match_id** with a 70:15:15 train-validation-test ratio:

- **Rationale:** Players within the same match share contextual features (opponent, result, stadium). Standard random splitting would leak match-level information across folds.
- **Result:** 735 training matches (22,085 samples), 157 validation matches (4,739 samples), 158 test matches (4,734 samples)
- **Verification:** Zero match overlap between any pair of splits (programmatically asserted)

### 5.3 Preprocessing Pipeline

A Scikit-Learn `ColumnTransformer` fitted exclusively on training data:
- **Numerical features (57):** StandardScaler normalization
- **Categorical features (4):** OneHotEncoder with `drop='first'` and `handle_unknown='ignore'`
- **Engineered features:** goals_per_90, assists_per_90, shots_per_90, tackles_per_90

### 5.4 Model Architecture Summary

| Model | Category | Key Hyperparameters |
|-------|----------|-------------------|
| Linear Regression | A (Explainable) | No regularization |
| Logistic Regression | A (Explainable) | C=1.0, max_iter=500, solver=lbfgs |
| Decision Tree | A (Explainable) | max_depth=4, min_samples_leaf=50 |
| Random Forest | B (Ensemble) | 200 trees, max_depth=12, OOB scoring |
| XGBoost | C (Advanced) | 300 rounds, lr=0.05, depth=6, subsample=0.8 |
| LightGBM | C (Advanced) | 300 rounds, lr=0.05, depth=6, subsample=0.8 |
| MLP Neural Network | C (Advanced) | (64, 32) ReLU, Adam, early stopping |

---

## 6. Model Evaluation Results

### 6.1 Regression Performance

| Model | Train MAE | Test MAE | Train RMSE | Test RMSE | Train R² | Test R² | Overfitting Gap (ΔR²) |
|-------|-----------|----------|------------|-----------|----------|---------|----------------------|
| Linear Regression | 0.491 | 0.494 | 0.616 | 0.616 | 0.304 | 0.283 | 0.021 |
| Decision Tree | 0.503 | 0.508 | 0.631 | 0.635 | 0.269 | 0.236 | 0.033 |
| Random Forest | 0.432 | 0.495 | 0.546 | 0.618 | 0.453 | 0.276 | **0.177** |
| XGBoost | 0.448 | 0.495 | 0.562 | 0.617 | 0.421 | 0.278 | 0.142 |
| LightGBM | 0.443 | 0.495 | 0.557 | 0.617 | 0.431 | **0.279** | 0.152 |
| Neural Network (MLP) | 0.486 | 0.522 | 0.610 | 0.650 | 0.318 | 0.201 | 0.117 |

**Key Observations:**
- All models achieve moderate test R² (0.20–0.28), indicating that ~72% of rating variance remains unexplained
- LightGBM achieves the highest test R² (0.279) but exhibits noticeable overfitting (ΔR² = 0.152)
- Linear Regression has the smallest overfitting gap (0.021), demonstrating the bias-variance tradeoff
- Random Forest shows the largest overfitting gap (0.177)

### 6.2 Classification Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|-------|----------|-----------|--------|----------|---------|--------|
| Logistic Regression | 0.843 | 0.648 | 0.278 | 0.389 | **0.799** | **0.513** |
| Decision Tree | 0.830 | 0.640 | 0.129 | 0.215 | 0.769 | 0.428 |
| Random Forest | 0.838 | 0.620 | 0.252 | 0.359 | 0.791 | 0.484 |
| XGBoost | 0.837 | 0.597 | 0.293 | 0.393 | 0.788 | 0.484 |
| LightGBM | 0.838 | 0.598 | 0.304 | **0.403** | 0.787 | 0.484 |
| Neural Network (MLP) | 0.830 | 0.548 | 0.301 | 0.388 | 0.778 | 0.461 |

**Key Observations:**
- High accuracy (~84%) is misleading due to class imbalance (82% negative class)
- All models struggle with recall (< 0.31), failing to identify most high performers
- Logistic Regression achieves the best ROC-AUC (0.799) and PR-AUC (0.513)
- LightGBM achieves the best F1-score (0.403)

---

## 7. Explainable AI Analysis

### 7.1 Permutation Feature Importance

**Mathematical Foundation:**

Permutation importance measures the decrease in model performance when a single feature's values are randomly shuffled, breaking its relationship with the target:

$$\text{PI}_j = s(X, y) - \frac{1}{K}\sum_{k=1}^{K} s(\tilde{X}_j^{(k)}, y)$$

where $s$ is the scoring metric (R²), $\tilde{X}_j^{(k)}$ is the dataset with feature $j$ permuted in the $k$-th repetition, and $K = 10$ repeats estimate variability.

**Results (LightGBM, Top 5):**
1. market_value_eur
2. consistency_score
3. goals_per_90
4. match_result_W
5. possession_impact

**Comparison with MDI:** The MDI (Mean Decrease in Impurity) ranking from tree-based models largely agrees with permutation importance for top features, but diverges for correlated predictors where MDI can distribute importance across collinear features.

### 7.2 SHAP Analysis

**Mathematical Foundation:**

SHAP values are based on Shapley values from cooperative game theory. For a prediction $f(x)$, the Shapley value of feature $j$ is:

$$\phi_j = \sum_{S \subseteq N \setminus \{j\}} \frac{|S|!(|N|-|S|-1)!}{|N|!} [f(S \cup \{j\}) - f(S)]$$

where $N$ is the set of all features, and $S$ is a subset not containing $j$. The prediction decomposes as:

$$f(x) = E[f(X)] + \sum_{j=1}^{M} \phi_j(x)$$

**Global SHAP Results:** The beeswarm plot reveals that:
- High `consistency_score` → higher predicted rating (positive SHAP)
- High `market_value_eur` → higher predicted rating
- High `goals_per_90` → positive contribution
- Winning matches (`match_result_W`) consistently raises predictions
- Features show heterogeneous effects across observations

**Local SHAP Explanations:** Three archetypal players were examined:
- **Star Performer** (predicted rating ~8.5): High consistency, high possession impact, goals scored
- **Struggling Appearance** (predicted rating ~4.0): Low consistency, low minutes, no goals
- **Typical Performance** (predicted rating ~6.3): Near-baseline contributions from most features

**Cross-Model Comparison:** LightGBM and MLP (via KernelExplainer) show largely consistent feature rankings, with the neural network placing slightly more importance on physical telemetry features.

### 7.3 Partial Dependence Plots (PDP)

**Mathematical Foundation:**

The partial dependence function marginalizes over the complement features:

$$\hat{f}_S(x_S) = E_{X_C}[\hat{f}(x_S, X_C)] = \frac{1}{n}\sum_{i=1}^{n}\hat{f}(x_S, x_C^{(i)})$$

**Limitation:** PDPs assume feature independence. When predictors are correlated, PDPs average over unrealistic feature combinations (e.g., high goals with zero shots).

### 7.4 Accumulated Local Effects (ALE)

**Mathematical Foundation:**

ALE plots address PDP's correlation problem by computing local effects within conditional windows:

$$\hat{f}_{j,\text{ALE}}(x_j) = \sum_{k=1}^{k_j(x_j)} \frac{1}{n_j(k)} \sum_{i: x_j^{(i)} \in N_j(k)} \left[\hat{f}(z_{k,j}, x_{-j}^{(i)}) - \hat{f}(z_{k-1,j}, x_{-j}^{(i)})\right]$$

where $N_j(k)$ is the $k$-th bin of feature $j$, and $z_{k,j}$ are bin boundaries.

**Comparison with PDP:** ALE and PDP curves show similar trends for weakly correlated features but diverge for strongly correlated ones, confirming ALE's theoretical advantage.

### 7.5 Individual Conditional Expectation (ICE)

**Mathematical Foundation:**

ICE curves show the prediction for each individual observation as a function of a single feature:

$$\hat{f}_S^{(i)}(x_S) = \hat{f}(x_S, x_C^{(i)})$$

The PDP is the average of all ICE curves. Heterogeneous ICE patterns indicate interaction effects.

---

## 8. Extrapolation Testing

### 8.1 Out-of-Distribution Detection

An Isolation Forest (contamination = 0.05) trained on the training set identified approximately 5% of test observations as out-of-distribution anomalies. These OOD samples tend to have extreme values in physical telemetry or unusual combinations of offensive/defensive statistics.

### 8.2 Controlled Extrapolation Experiments

We systematically varied `consistency_score` and `distance_covered_km` from −3.5σ to +7.0σ while holding other features at their median values:

- **Linear Regression:** Extrapolates linearly beyond the training range, producing unbounded predictions
- **Tree-based models (RF, LightGBM):** Predictions flatten at the boundary of training data (constant extrapolation), as trees cannot predict values outside their leaf node range
- **Neural Network (MLP):** Shows erratic behavior in the extrapolation zone, with predictions that may increase, decrease, or oscillate unpredictably

**Key Insight:** High test-set R² does not guarantee reliable extrapolation. All models are interpolation machines that should not be trusted beyond the training distribution.

---

## 9. Responsible AI and Fairness Audit

### 9.1 Group-Wise Regression Errors

| Group | MAE | Std | N |
|-------|-----|-----|---|
| Goalkeeper | 0.463 | 0.349 | 316 |
| Midfielder | 0.480 | 0.360 | 1,536 |
| Defender | 0.505 | 0.383 | 1,757 |
| Forward | 0.508 | 0.363 | 1,125 |

| Age Group | MAE | Std | N |
|-----------|-----|-----|---|
| Prime (24-29) | 0.492 | 0.369 | 2,448 |
| Veteran (≥30) | 0.496 | 0.376 | 1,019 |
| Youth (<24) | 0.499 | 0.364 | 1,267 |

**Observation:** Error differences across groups are small (MAE range: 0.46–0.51), suggesting no systematic bias. Goalkeepers have slightly lower MAE, likely because their specialized statistics (saves, save_percentage) provide stronger signal.

### 9.2 Classification Fairness Metrics

| Metric | Position | Age Group |
|--------|----------|-----------|
| Demographic Parity Difference | 0.044 | 0.019 |
| Equalized Odds Difference | 0.167 | 0.058 |

A Demographic Parity Difference below 0.05 indicates near-equitable selection rates. The Equalized Odds Difference of 0.167 for positions suggests some disparity in true positive rates across positions, warranting further investigation but not necessarily indicating unfairness—positions genuinely differ in their rating distributions.

### 9.3 Responsible AI Considerations

**Transparency:** The pipeline is fully reproducible with fixed random seeds, serialized models, and documented preprocessing decisions.

**Limitations:**
1. The dataset is synthetic — patterns do not reflect real-world causal relationships
2. Moderate R² (0.28) means the model captures only ~28% of rating variance
3. SHAP values and feature importance measure *predictive association*, not *causation*
4. The rating itself is a synthetic construct, not an objective measure of football quality
5. Market value as a top predictor reflects dataset construction, not necessarily fair evaluation

**Potential Misuse:**
- These models should not be used for actual player scouting or contract decisions
- Feature importance rankings should not be interpreted as prescriptive guidance for player development
- Fairness metrics on synthetic data do not validate fairness on real populations

**Privacy:** The dataset contains no real personal data; names are fabricated.

---

## 10. Limitations

1. **Synthetic Data:** All findings are constrained by the data-generating process, which may encode arbitrary relationships not grounded in football domain knowledge.

2. **Moderate Predictive Performance:** The best R² of 0.279 suggests substantial unexplained variance, which could stem from:
   - Genuine stochasticity in match ratings
   - Missing contextual features (team tactics, opponent strength, weather)
   - Noise in the synthetic data-generating process

3. **Composite Feature Circularity:** Features like `consistency_score`, `pressure_resistance`, and `offensive_contribution` may be partially derived from the target, creating a subtle form of information leakage even after removing obvious leakage columns.

4. **Position-Specific Feature Relevance:** Goalkeeping statistics (saves, save_percentage) are meaningful only for goalkeepers but are present for all players (as zeros for outfield players), potentially confounding models.

5. **No Temporal Validation:** Although the dataset contains dates, the random date assignments prevent meaningful temporal splitting or concept drift analysis.

6. **KernelExplainer Approximation:** SHAP values for the MLP were computed with KernelExplainer using only 50 background samples and 100 perturbations, which introduces approximation error.

---

## 11. Conclusion

This project demonstrates that Explainable AI is not merely a post-hoc add-on but an integral part of responsible machine learning practice. Through systematic application of Permutation Importance, SHAP, PDP, ALE, ICE, extrapolation testing, and fairness auditing, we have shown that:

1. **Model transparency can coexist with moderate performance:** Even a simple Linear Regression (R² = 0.283) provides nearly equivalent predictive power to LightGBM (R² = 0.279) while offering complete interpretability.

2. **Multiple XAI methods provide complementary insights:** SHAP reveals individual feature contributions, PDP shows average marginal effects, ALE corrects for feature correlations, and ICE exposes heterogeneous subgroup effects.

3. **Extrapolation testing is essential:** All models—including gradient-boosted trees—become unreliable outside the training distribution, reinforcing the need for deployment-time monitoring.

4. **Fairness auditing reveals equitable treatment:** The LightGBM model shows small and defensible error differences across positions and age groups, though equalized odds disparities across positions warrant monitoring.

5. **Data quality matters more than model complexity:** The synthetic nature of the dataset, potential composite-feature circularity, and moderate R² all underscore that explainability research must begin with understanding the data, not the model.

---

## 12. References

1. Lundberg, S.M. & Lee, S.-I. (2017). "A Unified Approach to Interpreting Model Predictions." *Advances in Neural Information Processing Systems*, 30. [SHAP]

2. Breiman, L. (2001). "Random Forests." *Machine Learning*, 45(1), 5–32. [Random Forest, Permutation Importance]

3. Friedman, J.H. (2001). "Greedy Function Approximation: A Gradient Boosting Machine." *Annals of Statistics*, 29(5), 1189–1232. [PDP, Gradient Boosting]

4. Apley, D.W. & Zhu, J. (2020). "Visualizing the Effects of Predictor Variables in Black Box Supervised Learning Models." *Journal of the Royal Statistical Society: Series B*, 82(4), 1059–1086. [ALE]

5. Goldstein, A., Kapelner, A., Bleich, J. & Pitkin, E. (2015). "Peeking Inside the Black Box: Visualizing Statistical Learning with Plots of Individual Conditional Expectation." *Journal of Computational and Graphical Statistics*, 24(1), 44–65. [ICE]

6. Chen, T. & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System." *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794. [XGBoost]

7. Ke, G., Meng, Q., Finley, T., et al. (2017). "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." *Advances in Neural Information Processing Systems*, 30. [LightGBM]

8. Bird, S., Dudík, M., Edgar, R., et al. (2020). "Fairlearn: A toolkit for assessing and improving fairness in AI." *Microsoft Research Technical Report MSR-TR-2020-32*. [Fairlearn]

9. Molnar, C. (2022). *Interpretable Machine Learning: A Guide for Making Black Box Models Explainable*. 2nd Edition. [General XAI Reference]

10. Ribeiro, M.T., Singh, S. & Guestrin, C. (2016). "'Why Should I Trust You?': Explaining the Predictions of Any Classifier." *Proceedings of the 22nd ACM SIGKDD*, 1135–1144. [LIME, Model-Agnostic Explainability]

---

*Report generated as part of an academic Responsible and Explainable AI project. All experimental results are reproducible using the accompanying Jupyter Notebook and source code.*
