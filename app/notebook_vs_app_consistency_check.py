"""
Notebook vs. App consistency check.


    cd app
    venv\\Scripts\\Activate.ps1      (Windows PowerShell)
    python notebook_vs_app_consistency_check.py


"""

import joblib
import pandas as pd
from xgboost import XGBClassifier

preprocessor = joblib.load("preprocessor.joblib")
model = XGBClassifier()
model.load_model("xgb_model.json")

test_cases = {
    "Case 1: Strong applicant (expect low risk)": {
        "loan_limit": "cf", "Gender": "Male", "approv_in_adv": "pre",
        "loan_type": "type1", "loan_purpose": "p1", "Credit_Worthiness": "l1",
        "open_credit": "nopc", "business_or_commercial": "nob/c",
        "loan_amount": 150000, "term": 360, "Neg_ammortization": "not_neg",
        "interest_only": "not_int", "lump_sum_payment": "not_lpsm",
        "property_value": 400000, "construction_type": "sb", "occupancy_type": "pr",
        "Secured_by": "home", "total_units": "1U", "income": 12000,
        "Credit_Score": 820, "co-applicant_credit_type": "CIB",
        "age": "35-44", "submission_of_application": "to_inst", "LTV": 37.5,
        "Region": "south", "Security_Type": "direct", "dtir1": 18.0,
    },
    "Case 2: Weak applicant (expect high risk)": {
        "loan_limit": "ncf", "Gender": "Female", "approv_in_adv": "nopre",
        "loan_type": "type3", "loan_purpose": "p3", "Credit_Worthiness": "l2",
        "open_credit": "opc", "business_or_commercial": "b/c",
        "loan_amount": 400000, "term": 360, "Neg_ammortization": "neg_amm",
        "interest_only": "int_only", "lump_sum_payment": "lpsm",
        "property_value": 420000, "construction_type": "mh", "occupancy_type": "ir",
        "Secured_by": "land", "total_units": "1U", "income": 2800,
        "Credit_Score": 520, "co-applicant_credit_type": "EXP",
        "age": "25-34", "submission_of_application": "not_inst", "LTV": 95.2,
        "Region": "North", "Security_Type": "Indriect", "dtir1": 55.0,
    },
    "Case 3: Borderline / moderate applicant": {
        "loan_limit": "cf", "Gender": "Joint", "approv_in_adv": "nopre",
        "loan_type": "type2", "loan_purpose": "p2", "Credit_Worthiness": "l1",
        "open_credit": "nopc", "business_or_commercial": "nob/c",
        "loan_amount": 296500, "term": 360, "Neg_ammortization": "not_neg",
        "interest_only": "not_int", "lump_sum_payment": "not_lpsm",
        "property_value": 418000, "construction_type": "sb", "occupancy_type": "sr",
        "Secured_by": "home", "total_units": "1U", "income": 5760,
        "Credit_Score": 699, "co-applicant_credit_type": "CIB",
        "age": "45-54", "submission_of_application": "to_inst", "LTV": 75.1,
        "Region": "central", "Security_Type": "direct", "dtir1": 39.0,
    },
    "Case 4: Edge values (min/near-min numeric ranges)": {
        "loan_limit": "cf", "Gender": "Sex Not Available", "approv_in_adv": "pre",
        "loan_type": "type1", "loan_purpose": "p4", "Credit_Worthiness": "l1",
        "open_credit": "nopc", "business_or_commercial": "nob/c",
        "loan_amount": 16500, "term": 96, "Neg_ammortization": "not_neg",
        "interest_only": "not_int", "lump_sum_payment": "not_lpsm",
        "property_value": 8000, "construction_type": "sb", "occupancy_type": "pr",
        "Secured_by": "home", "total_units": "1U", "income": 500,
        "Credit_Score": 500, "co-applicant_credit_type": "CIB",
        "age": "<25", "submission_of_application": "to_inst", "LTV": 2.1,
        "Region": "south", "Security_Type": "direct", "dtir1": 5.0,
    },
}

results = []
for name, fields in test_cases.items():
    row = pd.DataFrame([fields])
    Xt = preprocessor.transform(row)
    pred = model.predict(Xt)[0]
    prob = model.predict_proba(Xt)[0, 1]
    results.append({
        "Case": name,
        "Prediction": "Default" if pred == 1 else "Non-default",
        "P(default)": round(float(prob), 4),
    })

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
print()
print("Expected reference values (from the notebook run):")
print("  Case 1: Non-default | 0.0947")
print("  Case 2: Default     | 0.9986")
print("  Case 3: Non-default | 0.3208")
print("  Case 4: Default     | 0.7648")
