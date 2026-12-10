# User Guide — Running Pipeline, Tests, and Dashboard

## 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
```

## 2. Step-by-Step CLI Execution
```bash
python scripts/download_data.py
python scripts/run_eda.py
python scripts/run_preprocessing.py
python scripts/run_feature_engineering.py
python scripts/run_feature_selection.py
python scripts/train_models.py
python scripts/evaluate_models.py
python scripts/run_shap.py
```
Or run the full end-to-end pipeline:
```bash
python scripts/run_pipeline.py
```

## 3. Launch Interactive Dashboard
```bash
streamlit run app.py
```

## 4. Run Automated Test Suite
```bash
pytest -v
```
