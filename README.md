# Machine Learning-Based Predictive Analytics for Loan Default Risk

MSc (Data Science) dissertation project. An end-to-end loan default prediction
system: a fully reproducible analysis notebook, a leakage-free scikit-learn /
XGBoost training pipeline, and a Streamlit web app that serves the exact model
the notebook produces.

**Live demo:** https://loan-default-app2026.streamlit.app

- **Dataset:** [Kaggle Loan Default Dataset](https://www.kaggle.com/datasets/yasserh/loan-default-dataset)
  (`yasserh/loan-default-dataset`, 148,670 records, 34 features)
- **Task:** binary classification — `Status = 1` (default, 24.6%) vs `Status = 0` (non-default)
- **Deployed model:** XGBoost inside an `imblearn` pipeline (median/mode imputation,
  ordinal + one-hot encoding, SMOTE applied only within training data)

## Repository structure

```
├── notebook/
│   ├── Financial_Risk_Assessment_Framework_ProductionReady.ipynb
│   └── notebook_requirements.txt
├── app/
│   ├── app.py                              # Streamlit application
│   ├── preprocessor.joblib                 # fitted ColumnTransformer (imputation + encoding)
│   ├── xgb_model.json                      # trained XGBoost model (native format)
│   ├── input_schema.json                   # field names, categories, numeric ranges for the form
│   ├── final_test_metrics.json             # held-out test metrics shown in the app
│   ├── notebook_vs_app_consistency_check.py
│   └── requirements.txt
└── README.md
```

## Results (held-out test set, deployed model)

| Metric | Value |
|---|---|
| Accuracy | 0.8990 |
| Balanced accuracy | 0.8109 |
| Precision | 0.9310 |
| Recall | 0.6373 |
| F1 score | 0.7566 |
| ROC-AUC | 0.8971 |

Model selection used ROC-AUC rather than accuracy, since the dataset is
imbalanced. XGBoost outperformed Random Forest, Gradient Boosting, and a
logistic regression baseline at the model-selection stage.

## Key methodological points

1. **Leakage audit.** An early version produced implausibly perfect scores.
   The cause: `Interest_rate_spread` is missing for almost exactly the default
   rate (24.6%), so its missingness acted as a target proxy. It and two other
   post-origination variables (`rate_of_interest`, `Upfront_charges`) are
   excluded before any model fitting, and all preprocessing is fit on the
   training split only, inside a `Pipeline`/`ColumnTransformer`.

2. **`credit_type` excluded from the deployed model.** The encoded
   `credit_type_EQUI` indicator is associated with default in 99.993% of its
   15,298 occurrences — assessed as a data-validity artefact of this dataset
   rather than a generalisable risk signal. An ablation test confirmed the
   model loses almost nothing without it (ROC-AUC 0.8972 → 0.8971).

3. **Split model artifacts.** The preprocessor is pickled normally
   (`preprocessor.joblib`); the XGBoost model is saved via its own
   `save_model()` JSON format (`xgb_model.json`). Pickling the combined
   pipeline embeds XGBoost's C++ Booster as a raw binary blob, which raised
   `XGBoostError: input stream corrupted` on Windows even with matching
   library versions. The notebook and the app load the same two files, so
   their predictions are identical by construction.

## Run the app

```bash
cd app
python -m venv venv
# Windows PowerShell:  venv\Scripts\Activate.ps1
# macOS/Linux:         source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. Fill in the form and click
**Assess Risk** to get a prediction, a risk band, and a SHAP waterfall
explaining the individual prediction.

To verify the app serves the same model as the notebook:

```bash
python notebook_vs_app_consistency_check.py
```

This runs four fixed test cases through the exact artifacts the app loads and
prints predictions alongside the notebook's reference values.

## Run the notebook

```bash
cd notebook
python -m venv venv
# activate as above
pip install -r notebook_requirements.txt
```

Open the notebook in Jupyter or VS Code and run all cells top to bottom. The
dataset is downloaded automatically via `kagglehub` (or place `Loan_Default.csv`
in the `notebook/` folder as a local fallback). The final sections regenerate
all four artifacts used by the app.

## Disclaimer

This is an academic demonstrator built for an MSc dissertation. It must not be
used for real lending or credit decisions. Model behaviour reflects a single
public dataset with known data-validity caveats, documented in the notebook.
