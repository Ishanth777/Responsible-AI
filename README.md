# End-to-End Explainable AI Audit
## FIFA World Cup 2026 Player Performance Dataset

An academically rigorous, fully reproducible Explainable AI (XAI) pipeline for high-dimensional tabular data analysis.

### Team Members
- **Ishanth G** (`1BM24CD023`)
- **Kruthika S** (`1BM24CD031`)
- **Aditi** (`1BM24CD002`)
- **S Rahul** (`1BM24CD054`)

See [`AAT_Sheet.md`](AAT_Sheet.md) for the complete Assignment Brief & AAT Sheet summary.

### Project Structure

```
rea/
├── data/                           # Raw dataset
│   └── fifa_world_cup_2026_player_performance.csv
├── src/                            # Modular Python source code
│   ├── eda.py                      # Exploratory Data Analysis
│   ├── data_pipeline.py            # Preprocessing & group-aware splitting
│   ├── train_models.py             # Model training (6 families)
│   ├── evaluation.py               # Evaluation metrics & comparison
│   ├── explainability.py           # SHAP & Permutation Importance
│   ├── marginal_effects.py         # PDP, ALE, ICE curves
│   ├── extrapolation.py            # OOD detection & extrapolation testing
│   ├── fairness_audit.py           # Fairlearn-based fairness audit
│   └── run_pipeline.py             # Master orchestrator
├── notebooks/                      # Jupyter Notebook
│   └── FIFA_WC2026_XAI_Audit.ipynb
├── models/                         # Serialized trained models (joblib)
├── figures/                        # All generated visualizations (28 PNG)
└── report/                         # Academic research report
    └── research_report.md
```

### Quick Start

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn plotly scikit-learn xgboost lightgbm shap fairlearn PyALE joblib

# Run the full pipeline
python src/train_models.py    # Train all models
python src/run_pipeline.py    # Execute XAI pipeline + fairness audit
```

### Models Trained
| Category | Models |
|----------|--------|
| Explainable | Linear Regression, Logistic Regression, Decision Tree |
| Ensemble | Random Forest (200 trees, OOB) |
| Advanced | XGBoost, LightGBM, MLP Neural Network (64-32) |

### XAI Techniques Applied
- Permutation Feature Importance (model-agnostic)
- SHAP: TreeExplainer (global + local) & KernelExplainer (MLP)
- Partial Dependence Plots (PDP)
- Accumulated Local Effects (ALE)
- Individual Conditional Expectation (ICE)
- Extrapolation & OOD Testing (Isolation Forest)
- Fairlearn Fairness Audit (Demographic Parity, Equalized Odds)

### Key Findings
- Best regression model: LightGBM (Test R² = 0.279)
- Top predictive features: market_value_eur, consistency_score, goals_per_90
- Fairness: Demographic Parity Difference < 0.05 across positions and age groups
- All models are unreliable in extrapolation zones (>3σ from training distribution)

**Random Seed:** 42 | **License:** MIT | **Python:** 3.13+
