import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"

YES_NO = ["Yes", "No"]
ADD_ON = ["No", "Yes", "No internet service"]
PAYMENT_METHODS = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📞", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text())
    return {"threshold": 0.5}


st.title("Telco Customer Churn Predictor")
st.write(
    "Enter customer information to estimate the probability that the "
    "customer will churn."
)

if not MODEL_PATH.exists():
    st.error("The saved model was not found. Run `python src/train.py` first.")
    st.stop()

model = load_model()
metadata = load_metadata()
expected_features = metadata.get("features")

with st.sidebar:
    st.header("Decision settings")
    threshold = st.slider(
        "Churn decision threshold",
        min_value=0.10,
        max_value=0.90,
        value=float(metadata.get("threshold", 0.5)),
        step=0.05,
        help=(
            "Lower values flag more customers as possible churners. "
            "Higher values are more selective."
        ),
    )
    st.caption("Model: logistic regression (class weight balanced)")

st.subheader("Customer information")

with st.form("customer_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox(
            "Senior citizen",
            [0, 1],
            format_func=lambda value: "Yes" if value == 1 else "No",
        )
        partner = st.selectbox("Has partner", YES_NO)
        dependents = st.selectbox("Has dependents", YES_NO)
        tenure = st.number_input("Tenure in months", 0, 72, 12, step=1)
        phone_service = st.selectbox("Phone service", YES_NO)
        multiple_lines = st.selectbox(
            "Multiple lines", ["No", "Yes", "No phone service"]
        )

    with col2:
        internet_service = st.selectbox(
            "Internet service", ["DSL", "Fiber optic", "No"]
        )
        online_security = st.selectbox("Online security", ADD_ON)
        online_backup = st.selectbox("Online backup", ADD_ON)
        device_protection = st.selectbox("Device protection", ADD_ON)
        tech_support = st.selectbox("Technical support", ADD_ON)
        streaming_tv = st.selectbox("Streaming TV", ADD_ON)
        streaming_movies = st.selectbox("Streaming movies", ADD_ON)

    with col3:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless billing", YES_NO)
        payment_method = st.selectbox("Payment method", PAYMENT_METHODS)
        monthly_charges = st.number_input(
            "Monthly charges", min_value=0.0, value=70.0, step=1.0
        )
        total_charges = st.number_input(
            "Total charges", min_value=0.0, value=840.0, step=10.0
        )

    submitted = st.form_submit_button("Predict churn", type="primary")

if submitted:
    customer = pd.DataFrame(
        [
            {
                "gender": gender,
                "SeniorCitizen": senior_citizen,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }
        ]
    )

    if expected_features:
        missing = [name for name in expected_features if name not in customer.columns]
        if missing:
            st.error(f"The form is missing columns the model expects: {missing}")
            st.stop()
        customer = customer[expected_features]

    probability = float(model.predict_proba(customer)[0, 1])
    will_churn = probability >= threshold

    st.divider()
    st.subheader("Prediction")

    result_col, probability_col = st.columns(2)
    with result_col:
        if will_churn:
            st.error("Prediction: customer may churn")
        else:
            st.success("Prediction: customer likely to stay")
    with probability_col:
        st.metric("Estimated churn probability", f"{probability:.1%}")

    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(
        f"The prediction uses a threshold of {threshold:.0%}. "
        "This is a model estimate, not a certainty."
    )

    with st.expander("View submitted customer data"):
        st.dataframe(customer, width="stretch")
