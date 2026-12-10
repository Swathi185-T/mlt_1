# System Architecture — Turbofan Engine Health Intelligence System

```mermaid
flowchart LR
    A["Raw FD002 Files<br/>(train, test, RUL)"] --> B["Validation & RUL Labeling<br/>(src/data, rul_labeling)"]
    B --> C["Regime ID, Sensor Filter<br/>& Regime Scaler<br/>(src/preprocessing)"]
    C --> D["Causal Feature Pipeline<br/>Rolling Mean/Std/Slope, Lags, Deltas<br/>(src/features)"]
    D --> E["5-Fold GroupKFold<br/>& In-Fold Feature Selection<br/>(src/validation, src/selection)"]
    E --> F["Regression & Classification<br/>Baselines + Ensembles + Stacking<br/>(src/models)"]
    F --> G["Evaluation & NASA Score<br/>(src/evaluation)"]
    F --> H["SHAP Explainability<br/>(src/explainability)"]
    C --> I["Streamlit Dashboard<br/>(app.py + dashboard/)"]
    D --> I
    F --> I
    H --> I
```

## Key Architectural Guarantees
1. **Training-Inference Parity:** `TurbofanPredictor` (`src/models/predict.py`) executes the exact saved `FD002Preprocessor`, `FD002FeatureEngineer`, and `FoldFeatureSelector` artifacts used during training.
2. **Strict Causality:** Dashboard cycle selection slices `cycle <= selected_cycle` prior to feature engineering, guaranteeing zero future sensor readings enter inference.
3. **Engine-Wise Isolation:** All cross-validation, hyperparameter tuning, and stacking out-of-fold predictions use `GroupKFold(groups=unit_id)`.
