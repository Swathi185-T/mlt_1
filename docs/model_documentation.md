# Model Documentation & Academic Compliance

## 1. Approved Models Implemented
| Pipeline | Baseline | Single / Kernel Models | Ensemble Learning Models |
| --- | --- | --- | --- |
| **Regression (RUL)** | Ridge Regression | SVR (RBF, subsampled 15k for $O(N^2)$ scaling), Decision Tree Regressor | Random Forest, Extra Trees, XGBoost, LightGBM, Stacking Ensemble (Ridge meta-learner) |
| **Classification (<=30 Cycles)** | Logistic Regression | SVC (RBF, Platt probability, subsampled 15k), Decision Tree Classifier | Random Forest, Extra Trees, XGBoost, LightGBM, Stacking Ensemble (Logistic Regression meta-learner) |

## 2. Prohibited Algorithms Compliance
None of the following prohibited techniques are used anywhere in code, experiments, or dashboard:
- FIND-S, Candidate Elimination
- Artificial Neural Networks / MLP / Deep Neural Networks
- Naive Bayes, Bayesian Networks
- Expectation-Maximization (EM), Gaussian Mixture Models
- K-Means, k-Nearest Neighbours (k-NN), Locally Weighted Regression
- KNNImputer, SMOTE

## 3. Stacking Ensemble Architecture
Both `GroupStackingRegressor` and `GroupStackingClassifier` generate out-of-fold predictions using 5-fold `GroupKFold` on `unit_id` so the meta-learner (`Ridge` for regression, `LogisticRegression(class_weight='balanced')` for classification) never sees in-sample predictions from the same engine during meta-training. Base learners are then refitted on 100% of the training fold.
