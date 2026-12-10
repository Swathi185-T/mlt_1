# Explainable Remaining Useful Life Estimation and Failure Prediction of Turbofan Engines using Ensemble Learning on Multivariate Sensor Data

**Short Title:** Explainable Ensemble Learning for Remaining Useful Life Prediction of Turbofan Engines using NASA C-MAPSS

---

## 1. Project Overview
This project implements an end-to-end predictive maintenance and aircraft engine health monitoring system for turbofan engines operating across multiple flight regimes using the **NASA C-MAPSS FD002** dataset. It estimates **Remaining Useful Life (RUL)** via regression, predicts **30-cycle imminent failure** via binary classification, evaluates **Ensemble Learning** models against conventional machine learning baselines using strict engine-wise cross-validation, explains predictions using **SHAP**, and serves real-time causal inference through an interactive **Streamlit** dashboard (**Turbofan Engine Health Intelligence System**).

## 2. Abstract
Multi-condition turbofan engine degradation poses significant challenges because sensor baselines shift dramatically across altitude, Mach number, and throttle settings. In this work, raw multivariate time-series telemetry from 260 training and 259 test engines in NASA C-MAPSS FD002 is conditioned on six empirically identified operating regimes, filtered for non-informative channels, and enriched with strictly causal rolling-window statistics, ordinary-least-squares slopes, lags, and sensor deltas. Leakage-free 5-fold `GroupKFold` cross-validation (grouped by `unit_id`) and official held-out test evaluation demonstrate how approved Ensemble Learning methods—Random Forest, Extra Trees, XGBoost, LightGBM, and Group-OOF Stacking Ensembles—compare against single baselines (Ridge Regression, Logistic Regression, SVR/SVC, Decision Trees), while SHAP attributes predictions back to physical sensors and engineered degradation trends.

## 3. Problem Statement
Unplanned aircraft engine failures cause severe safety risks and operational disruptions, whereas premature scheduled part replacements inflate maintenance costs. Given multivariate sensor streams recorded under varying flight conditions, the problem is twofold:
1. Estimate the continuous **Remaining Useful Life (RUL)** in operating cycles.
2. Predict whether an engine will fail within the next **30 operating cycles** under class imbalance, prioritizing high recall without excessive false alarms.

## 4. Objectives
1. Estimate Remaining Useful Life (RUL) of turbofan engines using regression.
2. Predict whether an engine will fail within the next 30 operating cycles using classification.
3. Compare multiple conventional machine learning and Ensemble Learning models.
4. Investigate whether Ensemble Learning models improve predictive performance.
5. Explain global and local model predictions using SHAP.
6. Develop an interactive, causal Streamlit predictive maintenance dashboard.

## 5. Dataset Description & Source
- **Dataset:** NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) — Subset **FD002**
- **Official Repository:** [NASA Ames Prognostics Data Repository](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/#turbofan)
- **Catalog Listing:** [Data.gov C-MAPSS Jet Engine Simulated Data](https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data)
- **Provenance Note:** Exact download source and fallback mirror details (if official NASA archive URLs are unavailable) are logged automatically in `data/raw/dataset_source.json`.

### Dataset Download Instructions
```bash
python scripts/download_data.py
```
If automated network access is unavailable, manually download `CMAPSSData.zip` from the NASA Prognostics Data Repository and place `train_FD002.txt`, `test_FD002.txt`, and `RUL_FD002.txt` inside `data/raw/`.

### Dataset Structure
- `train_FD002.txt`: 53,759 rows × 26 columns (260 run-to-failure engines)
- `test_FD002.txt`: 33,991 rows × 26 columns (259 truncated test engines)
- `RUL_FD002.txt`: 259 ground-truth RUL values at the final observed cycle of each test engine (range: 6–194 cycles)
- **26 Columns:** `unit_id`, `cycle`, `setting_1`–`setting_3`, `sensor_1`–`sensor_21`
- **6 Operating Conditions:** Empirically verified distinct `(setting_1, setting_2, setting_3)` flight regimes.

## 6. Technologies Used
Python 3.14, Pandas, NumPy, SciPy, Scikit-learn, XGBoost, LightGBM, SHAP, Matplotlib, Seaborn, Plotly, Streamlit, PyYAML, Joblib, Pytest.

## 7. System Architecture
See [docs/system_architecture.md](docs/system_architecture.md) for the architecture diagram and module-level data flow.

```
turbofan-rul-prediction/
├── app.py                     # Streamlit Dashboard Entrypoint
├── configs/                   # YAML configs (main, features, models)
├── data/                      # raw/, interim/, processed/
├── dashboard/                 # Modular Streamlit pages & cached components
├── docs/                      # Technical documentation
├── models/                    # Saved preprocessing, regression & classification artifacts
├── notebooks/                 # 01–08 reproducible analysis notebooks
├── outputs/                   # figures/, reports/, tables/, predictions/
├── scripts/                   # CLI scripts for each pipeline step
├── src/                       # Core modular Python library
└── tests/                     # Pytest automated test suite
```

## 8. Complete Methodology
1. **Exploratory Data Analysis (`scripts/run_eda.py`):** Audits missing values (0), duplicates (0), cycle contiguity, sensor variance, correlations, and operating-condition behavior.
2. **RUL Labeling (`src/preprocessing/rul_labeling.py`):** Computes `RUL = max_cycle - cycle` with piecewise-linear capping `RUL_capped = min(RUL, 125)` for training, and reconstructs test RUL via `RUL_at_last_observed_cycle + (last_cycle - cycle)`. Binary target: `failure_within_30_cycles = 1` if `RUL <= 30`.
3. **Data Preprocessing (`scripts/run_preprocessing.py`):** Removes 4 sensors constant within every operating regime (`sensor_1`, `sensor_5`, `sensor_18`, `sensor_19`), maps 6 operating conditions deterministically without K-Means, and applies per-regime `StandardScaler` fitted strictly on training data.
4. **Feature Engineering (`scripts/run_feature_engineering.py`):** Generates strictly causal rolling means, rolling standard deviations, rolling OLS slopes (`windows = 5, 10, 30`), causal lags (`1, 2, 3, 5`), and sensor deltas (`1, 5`) per `unit_id` (273 total features).
5. **Feature Selection (`scripts/run_feature_selection.py`):** Runs correlation filtering (`|r| > 0.95`), Mutual Information, Recursive Feature Elimination (RFE), and optional PCA strictly inside training folds.
6. **Engine-Wise Validation (`src/validation/group_split.py`):** 5-fold `GroupKFold` on `unit_id` guaranteeing zero engine overlap.
7. **Machine Learning & Ensemble Learning (`scripts/train_models.py`):**
   - *Regression:* Ridge, SVR, Decision Tree, Random Forest, Extra Trees, XGBoost, LightGBM, and Stacking Regressor (Ridge meta-learner via GroupKFold OOF).
   - *Classification:* Logistic Regression, SVC, Decision Tree, Random Forest, Extra Trees, XGBoost, LightGBM, and Stacking Classifier (Logistic Regression meta-learner via GroupKFold OOF).
8. **Class Imbalance Handling:** Balanced class weights (`class_weight='balanced'`, `scale_pos_weight`) and OOF CV decision threshold tuning (`0.10–0.90`). Zero SMOTE or k-NN oversampling used.
9. **Evaluation (`scripts/evaluate_models.py`):** Reports RMSE, MAE, R², official asymmetric NASA Score (`d = y_pred - y_true`), uncapped RUL metrics, Accuracy, Precision, Recall, F1, F2, ROC-AUC, PR-AUC, and confusion matrices.
10. **SHAP Explainability (`scripts/run_shap.py`):** Computes TreeExplainer / end-to-end PermutationExplainer attributions, beeswarm, bar, and waterfall plots.
11. **Streamlit Dashboard (`app.py`):** Interactive 9-section White + Blue **Turbofan Engine Health Intelligence System** (`Overview`, `Engine Selection & History`, `RUL Prediction`, `Failure Prediction`, `Sensor Monitoring`, `Model Comparison`, `Explainable AI`, `Maintenance Alerts`, `About Project`) enforcing strict causal inference (`cycle <= selected_cycle`) and health rules (`Healthy > 80`, `30 <= Warning <= 80`, `Critical < 30`).

## 9. Installation & Execution Commands
```bash
# Install dependencies
pip install -r requirements.txt -r requirements-dev.txt

# Run individual stages
python scripts/download_data.py
python scripts/run_eda.py
python scripts/run_preprocessing.py
python scripts/run_feature_engineering.py
python scripts/run_feature_selection.py
python scripts/train_models.py
python scripts/evaluate_models.py
python scripts/run_shap.py

# Or run the complete pipeline
python scripts/run_pipeline.py

# Launch Streamlit dashboard
streamlit run app.py

# Run unit tests
pytest -v
```

## 10. Experimental Results Summary
On the official **259-engine held-out NASA C-MAPSS FD002 test set**:
- **Best RUL Regression Model:** `XGBoost` — `RMSE = 13.693`, `MAE = 9.978`, `R² = 0.8983`, `NASA Score = 862.75` (vs `Ridge` baseline `RMSE = 18.654`, `NASA Score = 1720.07`). On 5-fold `GroupKFold` CV, `Stacking Ensemble` achieved the lowest OOF RMSE (`14.948`).
- **Best Failure Classification Model (<=30 cycles):** `XGBoost` (CV-tuned threshold `0.45`) — `Accuracy = 96.53%`, `Precision = 87.14%`, `Recall = 100.00%` (`0` missed failures), `F1 = 0.9313`, `ROC-AUC = 0.9984`, `PR-AUC = 0.9952`.
- **Ablation Highlights:** Causal rolling/slope/lag/delta engineering reduced LightGBM OOF RMSE from `19.580` to `14.960`; regime-conditioned `StandardScaler` (`14.890`) outperformed `MinMaxScaler` (`15.054`); `RFE` reduced features from `273` to `35` while preserving accuracy (`14.960` vs `14.916`).

Full tables and SHAP attributions are documented in [docs/experiment_results.md](docs/experiment_results.md) and [outputs/reports/shap_report.md](outputs/reports/shap_report.md).

## 11. Limitations & Future Scope
- **Limitations:** Sensor channels remain physically correlated even after collinearity filtering, affecting linear/SHAP attribution allocation; FD002 represents simulated degradation rather than real airline sensor noise/dropouts; SVR/SVC require deterministic subsampling (`15,000` rows) for $O(N^2)$ training efficiency.
- **Future Scope:** Multi-subset generalization across FD001–FD004, conformal prediction intervals for calibrated RUL uncertainty bounds, and online drift detection for unseen flight regimes.

## 12. Research Contribution
Demonstrates a leakage-free, strictly causal predictive maintenance pipeline on multi-regime C-MAPSS FD002 data combining regime-conditioned scaling, vectorized causal slope/rolling features, Group-OOF Stacking Ensembles, recall-oriented threshold calibration, and end-to-end SHAP explainability.

## 13. References
1. A. Saxena, K. Goebel, D. Simon, and N. Eklund, *"Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation,"* PHM08, 2008.
2. T. Chen and C. Guestrin, *"XGBoost: A Scalable Tree Boosting System,"* KDD, 2016.
3. G. Ke et al., *"LightGBM: A Highly Efficient Gradient Boosting Decision Tree,"* NeurIPS, 2017.
4. S. M. Lundberg and S.-I. Lee, *"A Unified Approach to Interpreting Model Predictions (SHAP),"* NeurIPS, 2017.
