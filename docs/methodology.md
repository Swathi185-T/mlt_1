# Methodology Documentation (Steps 1–11)

## Step 1: Exploratory Data Analysis
- Inspects raw shapes, data types, missing values (0), duplicate rows (0), cycle sequences, operational settings, sensor distributions, correlation heatmap, and operating-condition comparisons (`outputs/reports/eda_report.md`, `outputs/figures/eda/`).

## Step 2: Remaining Useful Life (RUL) Labeling
- **Training:** `RUL = max_cycle(unit_id) - cycle`; piecewise-linear cap `RUL_capped = min(RUL, 125)`.
- **Test Reconstruction:** Uses `RUL_FD002.txt` so every test cycle receives `RUL_at_cycle = RUL_at_last_observed_cycle + (last_observed_cycle - cycle)`. Never assumes failure at the last observed test cycle.
- **Failure Target:** `failure_within_30_cycles = 1` if `RUL <= 30` else `0`.

## Step 3: Preprocessing
- **Sensor Filtering:** Removes sensors constant globally or constant within every operating regime (`sensor_1, sensor_5, sensor_18, sensor_19`).
- **Operating-Condition Identification:** Deterministic rounded setting combinations `(round(setting_1, 0), round(setting_2, 2), round(setting_3, 0))` with nearest-centroid fallback on standardized settings (no K-Means).
- **Regime-Conditioned Normalization:** Fits per-regime `StandardScaler` (and compares `MinMaxScaler` in Experiment 2) strictly on training data.

## Step 4: Causal Feature Engineering
- Computed independently per `unit_id` sorted by `cycle`, using only past and current readings:
  - Rolling Mean (`windows = 5, 10, 30`)
  - Rolling Std (`windows = 5, 10, 30`)
  - Rolling OLS Slope (`windows = 5, 10, 30`)
  - Causal Lags (`1, 2, 3, 5`, clamped to cycle 1 at trajectory start)
  - Sensor Deltas (`1, 5`)
  - Total features generated: 273 (`17` normalized sensors + `1` operating condition + `17 × 15` engineered time-series features).

## Step 5 & 6: Leakage-Safe Feature Selection & GroupKFold Validation
- **Engine-Wise Splitting:** 5-fold `GroupKFold` grouped by `unit_id`, ensuring zero engine overlap between training and validation folds.
- **In-Fold Selection:** Correlation filtering (`|r| > 0.95`) followed by RFE (`n_features = 35`) is fitted strictly inside each training fold. Mutual Information and PCA are evaluated in controlled experiments.

## Step 7 & 8: Modeling & Class Imbalance Handling
- **Regression:** Ridge (baseline), SVR, Decision Tree, Random Forest, Extra Trees, XGBoost, LightGBM, and Group-OOF Stacking Regressor (Ridge meta-learner).
- **Classification:** Logistic Regression (baseline), SVC, Decision Tree, Random Forest, Extra Trees, XGBoost, LightGBM, and Group-OOF Stacking Classifier (Logistic Regression meta-learner).
- **Class Imbalance:** Handled via class weights (`class_weight='balanced'`, `scale_pos_weight`) and out-of-fold CV threshold sweeping (`0.10–0.90`) optimizing recall/F2 trade-off without SMOTE.

## Step 9–11: Evaluation, SHAP Explainability & Dashboard
- Evaluates RMSE, MAE, R², and the official asymmetric NASA scoring function (`d = y_pred - y_true`), plus classification Accuracy, Precision, Recall, F1, F2, ROC-AUC, and PR-AUC.
- Explains final selected models with SHAP (TreeExplainer / end-to-end PermutationExplainer for Stacking Ensemble).
- Serves real-time causal inference through the Streamlit **Turbofan Engine Health Intelligence System**.
