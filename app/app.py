"""
Financial Risk Assessment Framework -- Loan Default Prediction
Streamlit demonstrator app.

Loads the same preprocessor + XGBoost model artifacts produced and validated in
the project notebook (Section 14), so predictions here match the notebook's
results exactly.
"""

import json

import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
import xgboost as xgb

APP_DIR = Path(__file__).parent

# Page config
st.set_page_config(
    page_title="Loan Default Risk Assessment",
    page_icon="\U0001F4CA",
    layout="wide",
)

# Cached loaders

@st.cache_resource
def load_pipeline():
    """
    Loads the preprocessor and XGBoost model as two SEPARATE artifacts rather
    than one combined pickled Pipeline.
    """
    
    preprocessor = joblib.load(APP_DIR / "preprocessor.joblib")
    model = xgb.XGBClassifier()
    model.load_model(str(APP_DIR / "xgb_model.json"))
    return preprocessor, model


@st.cache_data
def load_schema():
    with open(APP_DIR / "input_schema.json") as f:
        return json.load(f)


@st.cache_data
def load_metrics():
    try:
        with open(APP_DIR / "final_test_metrics.json") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


try:
    preprocessor, model = load_pipeline()
    schema = load_schema()
except FileNotFoundError as e:
    st.error(
        f"Model artifact not found: {e.filename}. "
        "Run the notebook through Section 15 to generate preprocessor.joblib, "
        "xgb_model.json and input_schema.json, then place them alongside app.py."
    )
    st.stop()
metrics = load_metrics()

FRIENDLY_LABELS = {
    "loan_limit": "Loan Limit Type",
    "Gender": "Gender",
    "approv_in_adv": "Pre-approved",
    "loan_type": "Loan Type",
    "loan_purpose": "Loan Purpose",
    "Credit_Worthiness": "Credit Worthiness Tier",
    "open_credit": "Open Credit Line",
    "business_or_commercial": "Business / Commercial Use",
    "Neg_ammortization": "Negative Amortization",
    "interest_only": "Interest-Only Loan",
    "lump_sum_payment": "Lump Sum Payment",
    "construction_type": "Construction Type",
    "occupancy_type": "Occupancy Type",
    "Secured_by": "Secured By",
    "co-applicant_credit_type": "Co-applicant Credit Type",
    "submission_of_application": "Submission Method",
    "Region": "Region",
    "Security_Type": "Security Type",
    "age": "Applicant Age Band",
    "total_units": "Total Units",
    "loan_amount": "Loan Amount ($)",
    "term": "Loan Term (months)",
    "property_value": "Property Value ($)",
    "income": "Annual Income ($)",
    "Credit_Score": "Credit Score",
    "LTV": "Loan-to-Value Ratio (%)",
    "dtir1": "Debt-to-Income Ratio (%)",
}


def label(col):
    return FRIENDLY_LABELS.get(col, col)


# Header
st.title("Loan Default Risk Assessment")
st.caption(
    "MSc Dissertation Project -- Machine Learning-Based Predictive Analytics "
    "System for Financial Risk Assessment"
)

with st.expander("About this tool / model information", expanded=False):
    st.markdown(
        """
    This is an academic demonstrator built for an MSc dissertation. It predicts the
    probability that a loan applicant will **default**, using an XGBoost classifier
    trained on the [Kaggle Loan Default dataset](https://www.kaggle.com/datasets/yasserh/loan-default-dataset)
    (148,670 records).

    **Modelling notes:**
    - Preprocessing (imputation, encoding) was fit only on the training split to
    avoid data leakage into the held-out test set.
    - Class imbalance was addressed with SMOTE, applied only within training folds.
    - The `credit_type` feature was deliberately **excluded** from this deployed
    model: it showed a near-perfect association with default in the raw data,
    assessed as a likely data-validity artefact rather than a genuine,
    generalisable risk signal.
    """


    )
    if metrics:
        cols = st.columns(len(metrics))
        for c, (k, v) in zip(cols, metrics.items()):
            c.metric(k, f"{v:.3f}")
    st.warning(
        "This tool is for academic demonstration only and must not be used "
        "for real lending or credit decisions."
    )

st.divider()

# Input form
schema_num = schema["numeric_ranges"]


def num_input(col, step=None):
    r = schema_num[col]
    default = r["median"]
    lo, hi = r["min"], r["max"]
    if step is None:
        step = max((hi - lo) / 100, 1)
    return st.number_input(
        label(col), min_value=float(lo), max_value=float(hi), value=float(default), step=float(step)
    )


st.subheader("Applicant & Loan Details")
with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Applicant**")
        gender = st.selectbox(label("Gender"), schema["nominal_categories"]["Gender"])
        age = st.selectbox(label("age"), schema["ordinal_categories"]["age"], index=2)
        income = num_input("income", step=500)
        credit_score = num_input("Credit_Score", step=1)
        credit_worthiness = st.selectbox(
            label("Credit_Worthiness"), schema["nominal_categories"]["Credit_Worthiness"]
        )
        coapp_credit = st.selectbox(
            label("co-applicant_credit_type"), schema["nominal_categories"]["co-applicant_credit_type"]
        )

    with c2:
        st.markdown("**Loan**")
        loan_amount = num_input("loan_amount", step=1000)
        term = num_input("term", step=12)
        loan_type = st.selectbox(label("loan_type"), schema["nominal_categories"]["loan_type"])
        loan_purpose = st.selectbox(label("loan_purpose"), schema["nominal_categories"]["loan_purpose"])
        loan_limit = st.selectbox(label("loan_limit"), schema["nominal_categories"]["loan_limit"])
        business_or_commercial = st.selectbox(
            label("business_or_commercial"), schema["nominal_categories"]["business_or_commercial"]
        )
        approv_in_adv = st.selectbox(
            label("approv_in_adv"), schema["nominal_categories"]["approv_in_adv"]
        )

    with c3:
        st.markdown("**Property & Terms**")
        property_value = num_input("property_value", step=1000)
        ltv = num_input("LTV", step=0.5)
        dtir1 = num_input("dtir1", step=0.5)
        total_units = st.selectbox(label("total_units"), schema["ordinal_categories"]["total_units"])
        occupancy_type = st.selectbox(
            label("occupancy_type"), schema["nominal_categories"]["occupancy_type"]
        )
        secured_by = st.selectbox(label("Secured_by"), schema["nominal_categories"]["Secured_by"])
        construction_type = st.selectbox(
            label("construction_type"), schema["nominal_categories"]["construction_type"]
        )

    with st.expander("Additional / administrative fields"):
        d1, d2, d3 = st.columns(3)
        with d1:
            open_credit = st.selectbox(label("open_credit"), schema["nominal_categories"]["open_credit"])
            neg_ammortization = st.selectbox(
                label("Neg_ammortization"), schema["nominal_categories"]["Neg_ammortization"]
            )
        with d2:
            interest_only = st.selectbox(
                label("interest_only"), schema["nominal_categories"]["interest_only"]
            )
            lump_sum_payment = st.selectbox(
                label("lump_sum_payment"), schema["nominal_categories"]["lump_sum_payment"]
            )
        with d3:
            submission_of_application = st.selectbox(
                label("submission_of_application"),
                schema["nominal_categories"]["submission_of_application"],
            )
            region = st.selectbox(label("Region"), schema["nominal_categories"]["Region"])
            security_type = st.selectbox(
                label("Security_Type"), schema["nominal_categories"]["Security_Type"]
            )

    submitted = st.form_submit_button("Assess Risk", use_container_width=True, type="primary")

# Prediction
if submitted:
    input_row = pd.DataFrame([{
        "loan_limit": loan_limit,
        "Gender": gender,
        "approv_in_adv": approv_in_adv,
        "loan_type": loan_type,
        "loan_purpose": loan_purpose,
        "Credit_Worthiness": credit_worthiness,
        "open_credit": open_credit,
        "business_or_commercial": business_or_commercial,
        "loan_amount": loan_amount,
        "term": term,
        "Neg_ammortization": neg_ammortization,
        "interest_only": interest_only,
        "lump_sum_payment": lump_sum_payment,
        "property_value": property_value,
        "construction_type": construction_type,
        "occupancy_type": occupancy_type,
        "Secured_by": secured_by,
        "total_units": total_units,
        "income": income,
        "Credit_Score": credit_score,
        "co-applicant_credit_type": coapp_credit,
        "age": age,
        "submission_of_application": submission_of_application,
        "LTV": ltv,
        "Region": region,
        "Security_Type": security_type,
        "dtir1": dtir1,
    }])

    # Lightweight sanity check
    implied_ltv = (loan_amount / property_value) * 100 if property_value else None
    if implied_ltv is not None and abs(implied_ltv - ltv) > 15:
        st.info(
            f"Note: loan amount / property value implies an LTV of ~{implied_ltv:.1f}%, "
            f"which differs notably from the entered LTV of {ltv:.1f}%. "
            "Prediction will proceed using the entered LTV."
        )

    Xt_pred = preprocessor.transform(input_row)
    pred = model.predict(Xt_pred)[0]
    prob_default = model.predict_proba(Xt_pred)[0, 1]

    st.divider()
    st.subheader("Result")

    r1, r2 = st.columns([1, 2])
    with r1:
        if pred == 1:
            st.error(f"### Predicted: DEFAULT\nP(default) = {prob_default:.1%}")
        else:
            st.success(f"### Predicted: NON-DEFAULT\nP(default) = {prob_default:.1%}")

        if prob_default < 0.25:
            band, color = "Low risk", "green"
        elif prob_default < 0.5:
            band, color = "Moderate risk", "orange"
        elif prob_default < 0.75:
            band, color = "High risk", "orange"
        else:
            band, color = "Very high risk", "red"
        st.markdown(f"**Risk band:** :{color}[{band}]")
        st.progress(min(float(prob_default), 1.0))

    with r2:
        st.markdown("**Why this prediction? (SHAP feature contributions)**")
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer(Xt_pred)
            feature_names = preprocessor.get_feature_names_out()

            sv = shap_values[0]
            sv.feature_names = [label(n.split("__", 1)[-1]) for n in feature_names]

            fig, ax = plt.subplots(figsize=(7, 5))
            shap.plots.waterfall(sv, max_display=10, show=False)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        except Exception as e:
            st.warning(f"SHAP explanation unavailable for this input: {e}")

    with st.expander("Raw input sent to the model"):
        st.dataframe(input_row.T.rename(columns={0: "value"}))
