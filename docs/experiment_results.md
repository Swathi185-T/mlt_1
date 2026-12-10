# Experimental Results — NASA C-MAPSS FD002

All metrics below are directly observed outputs from `scripts/train_models.py`, `scripts/evaluate_models.py`, and `scripts/run_shap.py`.

## 1. Regression Evaluation

### 1.1 Official Held-Out Test Set (259 Engines, Capped RUL <= 125)
| Model | Test RMSE | Test MAE | Test R² | Total NASA Score | Mean NASA Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| **xgboost** | **13.693** | 9.978 | **0.8983** | **862.75** | **3.331** |
| **extra_trees** | 13.772 | 10.013 | 0.8971 | 899.10 | 3.471 |
| **stacking** | 13.911 | **9.876** | 0.8950 | 970.21 | 3.746 |
| **random_forest** | 14.025 | 9.980 | 0.8933 | 960.66 | 3.709 |
| **lightgbm** | 14.185 | 10.049 | 0.8909 | 1034.99 | 3.996 |
| **svr** | 16.444 | 11.053 | 0.8533 | 53205.55 | 205.427 |
| **decision_tree** | 16.609 | 12.237 | 0.8504 | 1581.99 | 6.108 |
| **ridge (baseline)** | 18.654 | 15.092 | 0.8113 | 1720.07 | 6.641 |

*Uncapped-RUL Evaluation (`xgboost` on raw uncapped `RUL_FD002.txt`):* `RMSE = 26.402`, `MAE = 17.390`, `R² = 0.7590`, `Total NASA Score = 8,238.70`.

### 1.2 5-Fold Engine-Wise GroupKFold Cross-Validation (260 Training Engines)
| Model | Mean Fold RMSE ± Std | OOF RMSE | OOF MAE | OOF R² |
| --- | ---: | ---: | ---: | ---: |
| **stacking** | **14.943 ± 0.443** | **14.948** | **10.644** | **0.8713** |
| **lightgbm** | 14.969 ± 0.441 | 14.975 | 10.716 | 0.8708 |
| **xgboost** | 15.095 ± 0.378 | 15.099 | 10.930 | 0.8687 |
| **random_forest** | 15.516 ± 0.649 | 15.527 | 11.161 | 0.8611 |
| **extra_trees** | 16.360 ± 0.701 | 16.372 | 12.002 | 0.8456 |
| **svr** | 16.689 ± 0.515 | 16.696 | 12.004 | 0.8394 |
| **decision_tree** | 18.557 ± 0.675 | 18.567 | 13.294 | 0.8014 |
| **ridge (baseline)** | 20.277 ± 0.620 | 20.285 | 16.147 | 0.7630 |

## 2. Classification Evaluation (Failure Within 30 Cycles, Official 259-Engine Test Set)
Class distribution in training set: `8,060` failure-positive cycles (`14.99%`) vs `45,699` non-failure cycles (`85.01%`), ratio `5.67:1`.

| Model | CV-Opt Threshold | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC | TP / FP / FN / TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **xgboost** | 0.45 | **0.9653** | **0.8714** | **1.0000** | **0.9313** | **0.9713** | **0.9984** | **0.9952** | 61 / 9 / 0 / 189 |
| **lightgbm** | 0.20 | 0.9614 | 0.8592 | **1.0000** | 0.9242 | 0.9683 | 0.9983 | 0.9945 | 61 / 10 / 0 / 188 |
| **stacking** | 0.55 | 0.9575 | 0.8571 | 0.9836 | 0.9160 | 0.9554 | 0.9978 | 0.9934 | 60 / 10 / 1 / 188 |
| **random_forest** | 0.50 | 0.9459 | 0.8219 | 0.9836 | 0.8955 | 0.9464 | 0.9973 | 0.9922 | 60 / 13 / 1 / 185 |
| **logistic_regression** | 0.55 | 0.9459 | 0.8219 | 0.9836 | 0.8955 | 0.9464 | 0.9969 | 0.9908 | 60 / 13 / 1 / 185 |
| **svc** | 0.10 | 0.9421 | 0.8108 | 0.9836 | 0.8889 | 0.9434 | 0.9955 | 0.9869 | 60 / 14 / 1 / 184 |
| **extra_trees** | 0.50 | 0.9228 | 0.7595 | 0.9836 | 0.8571 | 0.9288 | 0.9930 | 0.9836 | 60 / 19 / 1 / 179 |
| **decision_tree** | 0.30 | 0.9537 | 0.8356 | **1.0000** | 0.9104 | 0.9621 | 0.9931 | 0.9768 | 61 / 12 / 0 / 186 |

## 3. Research Ablation Studies (5-Fold GroupKFold OOF)
| Experiment | Variant | Features | OOF RMSE | OOF MAE | OOF R² | OOF NASA Score |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Exp1: Raw Sensors Only | `ridge` | 18 | 21.627 | 17.337 | 0.7306 | 611,542.4 |
| Exp1: Raw Sensors Only | `lightgbm` | 18 | 19.580 | 14.364 | 0.7792 | 790,531.0 |
| Exp1: Engineered Features | `ridge` | 35 | 20.283 | 16.144 | 0.7630 | 564,621.7 |
| Exp1: Engineered Features | `lightgbm` | 35 | **14.960** | **10.616** | **0.8711** | **272,558.6** |
| Exp2: Normalization | `LightGBM_standard` | 273 | **14.890** | **10.544** | **0.8723** | **266,450.1** |
| Exp2: Normalization | `LightGBM_minmax` | 273 | 15.054 | 10.695 | 0.8695 | 276,109.0 |
| Exp4: Feature Selection | `all` | 273 | 14.916 | 10.572 | 0.8718 | 270,207.9 |
| Exp4: Feature Selection | `correlation` | 237 | 14.914 | 10.620 | 0.8719 | 268,079.4 |
| Exp4: Feature Selection | `rfe_after_corr` | 35 | 14.960 | 10.616 | 0.8711 | 272,558.6 |
| Exp4: Feature Selection | `mutual_info` | 45 | 15.732 | 11.166 | 0.8574 | 314,131.8 |
| Exp4: Feature Selection | `pca` | 124 | 18.007 | 13.296 | 0.8132 | 521,377.3 |

## 4. Key Takeaways
1. **Causal Feature Engineering** delivered the largest gain: LightGBM OOF RMSE dropped from `19.580` to `14.960` (`-23.6%` error).
2. **Ensemble Learning Outperforms Baselines:** All tree-based ensembles (`XGBoost`, `Extra Trees`, `Stacking`, `Random Forest`, `LightGBM`) substantially beat `Ridge` (`18.654` test RMSE), `Decision Tree` (`16.609`), and `SVR` (`16.444`).
3. **Stacking vs Individual Ensembles:** On 5-fold CV, `Stacking` achieved the lowest OOF RMSE (`14.948`), while on the 259-engine test set `XGBoost` achieved the lowest RMSE (`13.693`) and NASA Score (`862.75`) and `Stacking` achieved the lowest MAE (`9.876`).
4. **Recall-Oriented Failure Detection:** `XGBoost` (`th=0.45`) and `LightGBM` (`th=0.20`) achieved `100%` recall (`0` missed failures out of `61` failing engines) with `0.995` PR-AUC on the official test set.
