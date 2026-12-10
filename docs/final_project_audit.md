# Final Project Audit — NASA C-MAPSS FD002 Predictive Maintenance

**Audit Date:** 2026-12-10  
**Workspace:** `D:\MLTPROJECT`

---

## 1. Methodology & Component Verification (18-Point Checklist)

| # | Component | Status | Verification Evidence |
| --- | --- | --- | --- |
| 1 | NASA FD002 acquisition & validation | **Verified Complete** | `src/data/download_dataset.py`, `load_data.py`, `validate_data.py`; `outputs/reports/dataset_validation.json` (`train=53759x26`, `test=33991x26`, `260` train / `259` test engines, `0` missing/dups, `6` regimes, mirror fallback disclosed in `data/raw/dataset_source.json`). |
| 2 | Exploratory Data Analysis | **Verified Complete** | `src/visualization/eda_plots.py`; 9 plots in `outputs/figures/eda/`, `outputs/reports/eda_report.md`. |
| 3 | RUL labeling & test reconstruction | **Verified Complete** | `src/preprocessing/rul_labeling.py`; piecewise cap `125`; test RUL reconstructed from `RUL_FD002.txt`; 3 plots in `outputs/figures/eda/`. |
| 4 | Operating-condition identification | **Verified Complete** | `src/preprocessing/operating_conditions.py`; deterministic rounding + centroid fallback without K-Means; verified 6 exact regimes. |
| 5 | Sensor filtering & normalization | **Verified Complete** | `sensor_filtering.py` removed 4 constant-within-regime sensors (`sensor_1`, `sensor_5`, `sensor_18`, `sensor_19`); `normalization.py` fits per-regime `StandardScaler` on training data only. |
| 6 | Causal rolling feature engineering | **Verified Complete** | `src/features/` generates 273 strictly causal features (rolling mean/std/OLS slope for windows 5, 10, 30; lags 1, 2, 3, 5; deltas 1, 5). |
| 7 | Fold-safe feature selection | **Verified Complete** | `src/selection/` implements Correlation Filtering (`np.corrcoef`), Mutual Information, RFE, and PCA experiment strictly inside training folds (`273 -> ~237 -> 35`). |
| 8 | Engine-wise GroupKFold validation | **Verified Complete** | `src/validation/group_split.py`, `leakage_checks.py`; 5-fold `GroupKFold` by `unit_id`, fold map saved in `outputs/tables/group_kfold_assignments.csv`. |
| 9 | Regression model development | **Verified Complete** | 8 approved models trained & tuned (`ridge`, `svr`, `decision_tree`, `random_forest`, `extra_trees`, `xgboost`, `lightgbm`, `stacking`) in `models/regression/`. |
| 10 | Classification model development | **Verified Complete** | 8 approved models trained & tuned (`logistic_regression`, `svc`, `decision_tree`, `random_forest`, `extra_trees`, `xgboost`, `lightgbm`, `stacking`) in `models/classification/`. |
| 11 | Stacking Ensemble | **Verified Complete** | `src/models/stacking_models.py` (`GroupStackingRegressor` / `GroupStackingClassifier`) using GroupKFold out-of-fold predictions and approved linear/logistic meta-learners. |
| 12 | Class imbalance handling | **Verified Complete** | Balanced class weights (`class_weight='balanced'`, `scale_pos_weight`) and OOF CV threshold sweep (`0.10–0.90`); zero SMOTE/k-NN. |
| 13 | Model evaluation & NASA score | **Verified Complete** | `src/evaluation/nasa_score.py` verified exact PHM08 formula; `regression_test_comparison.csv` & `classification_test_comparison.csv` match all reported metrics (`XGBoost` test RMSE `13.693`, NASA `862.75`, PR-AUC `0.9952`, Recall `100%`). |
| 14 | Controlled ablation studies | **Verified Complete** | `outputs/tables/ablation_experiments.csv` (11 rows across Experiments 1, 2, and 4). |
| 15 | SHAP explainability | **Verified Complete** | `src/explainability/`; 6 plots in `outputs/figures/shap/`, `outputs/reports/shap_report.md`, and importance CSVs. |
| 16 | Streamlit deployment | **Needs Redesign & Fixes** | Existing `app.py` and `dashboard/` use dark/default styling, lack the 9th page (`About Project`), lack PR curve & confusion matrix on Failure Prediction, lack Waterfall & family contributions & narrative on Explainable AI, and lack trend plots on Engine History. |
| 17 | Automated testing | **Verified Complete (Expandable)** | 16/16 unit tests in `tests/` pass; expand coverage to all 9 dashboard pages and causal UI verification. |
| 18 | Documentation | **Partial (Audit/Completion Pending)** | `README.md` and `docs/*.md` exist; `docs/final_project_audit.md` (this file) and `docs/final_completion_report.md` required, plus `outputs/reports/reproducibility_manifest.json` missing from interrupted run. |

---

## 2. Verification of Reported Experimental Results & Leakage Audit
- **Regression (`outputs/tables/regression_test_comparison.csv`):** `xgboost` RMSE `13.6934`, MAE `9.9775`, R² `0.8983`, NASA Score `862.75`; `stacking` RMSE `13.9114`, MAE `9.8761`; `ridge` baseline RMSE `18.6536`.
- **Classification (`outputs/tables/classification_test_comparison.csv`):** `xgboost` at CV threshold `0.45`: Accuracy `96.53%`, Precision `87.14%`, Recall `100.00%` (`61/61` failures detected, `FN=0`, `TP=61`, `FP=9`, `TN=189`), F1 `0.9313`, ROC-AUC `0.9984`, PR-AUC `0.9952`.
- **No Test-Set Leakage:** Hyperparameters (`tuned_hyperparameters.json`) and decision thresholds (`training_manifest.json`) were selected exclusively on training engines via GroupKFold CV.
- **Prohibited Algorithm Scan:** Automated repository scan confirmed zero prohibited algorithms (`FIND-S`, `Candidate Elimination`, `ANN/MLP`, `Naive Bayes`, `EM`, `K-Means`, `k-NN`, `LWR`, `GMM`, `KNNImputer`, `SMOTE`). Only a docstring comment in `classification_models.py` referenced `"no SMOTE"`.

---

## 3. Identified Issues & Required Improvements
1. **Missing `outputs/reports/reproducibility_manifest.json`:** Must be generated using `record_reproducibility_manifest` without retraining models.
2. **Missing per-model test probability/prediction files for dashboard Failure Prediction charts:** Update `src/evaluation/model_comparison.py` to save `outputs/predictions/test_last_cycle_probabilities.csv` (and `test_last_cycle_regression_predictions.csv`) by evaluating already-saved models (no retraining).
3. **Dashboard Theme & Visual System:** Replace dark card styling (`#0f172a`) and default Streamlit theme with `.streamlit/config.toml` + custom CSS implementing the unified **White + Blue Aviation Predictive Intelligence** system (`#F4F8FD`, `#FFFFFF`, `#2563EB`, `#142B4A`, `#60A5FA`, `#E8F1FF`, `#172B4D`, `#64748B`, `#DCE6F2`).
4. **Missing Dashboard Section (`About Project`):** Add `dashboard/about_project.py` as the 9th sidebar navigation item.
5. **Dashboard Page Completeness & Performance:**
   - Add aviation SVG logo + status header in `app.py` / `dashboard/components.py`.
   - Add historical sensor trend chart on `Engine Selection & History`.
   - Add precision/recall summary, test confusion matrix, and interactive Plotly Precision-Recall curve on `Failure Prediction`.
   - Add cached SHAP background sampling, Plotly Waterfall plot, rolling feature family contributions, saved SHAP bar/beeswarm/waterfall integration, and `"Why did the model make this prediction?"` narrative on `Explainable AI`.
   - Ensure consistent White + Blue styling across all 9 pages, Plotly charts, metric cards, alerts, tables, and controls.
6. **Expanded Automated Verification:** Add tests covering all 9 dashboard pages via `AppTest`, causal slicing verification, and prohibited-algorithm checks.
