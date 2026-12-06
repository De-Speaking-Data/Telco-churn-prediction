from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent


class TelcoChurnPredictor:
    ADDON_COLS = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    CATEGORICAL = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService',
                   'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
                   'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod']

    def __init__(self, model_path='best_xgb_churn_model.pkl', config_path='churn_config.pkl'):
        self.model = joblib.load(model_path)
        cfg = joblib.load(config_path)
        self.columns = cfg['feature_columns']
        self.threshold = cfg['threshold']

    def _encode(self, df):
        df = df.drop(columns=[c for c in ['customerID', 'Churn'] if c in df.columns]).copy()
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
        for c in self.ADDON_COLS:
            df[c] = df[c].replace('No internet service', 'No')
        df['MultipleLines'] = df['MultipleLines'].replace('No phone service', 'No')
        enc = pd.get_dummies(df, columns=self.CATEGORICAL)
        return enc.reindex(columns=self.columns, fill_value=0).astype(float)

    def predict_proba(self, raw_df):
        return self.model.predict_proba(self._encode(raw_df))[:, 1]

    def predict_one(self, raw_data):
        p = float(self.predict_proba(pd.DataFrame([raw_data]))[0])
        flag = int(p >= self.threshold)
        return {'Churn_Probability': round(p, 4), 'Predicted_Churn': flag,
                'Status': "High Risk (intervention suggested)" if flag else "Low Risk"}


@st.cache_resource
def load_predictor():
    return TelcoChurnPredictor(
        model_path=str(BASE_DIR / 'best_xgb_churn_model.pkl'),
        config_path=str(BASE_DIR / 'churn_config.pkl'),
    )


def suggest_action(contract, internet, payment):
    if contract == "Month-to-month":
        return "Offer a discount or loyalty reward for moving to a 1 or 2-year contract."
    if internet == "Fiber optic":
        return "Run a service-quality check or assign an account specialist for this fiber customer."
    if payment == "Electronic check":
        return "Offer a small one-time credit for switching to automatic payment."
    return "Bundle security and tech-support add-ons to increase stickiness."


st.set_page_config(page_title="Telco Churn Risk Advisor", page_icon="📞")
st.title("Telco Churn Risk Advisor")
st.caption("Enter a customer's details to see how likely they are to leave, and what to do about it.")

try:
    predictor = load_predictor()
except Exception as e:
    st.error("The model files could not be loaded. Check that best_xgb_churn_model.pkl and "
             "churn_config.pkl are in the same folder as app.py, with no extra file extension.")
    st.exception(e)
    st.stop()

yn = ["Yes", "No"]
addon = ["Yes", "No", "No internet service"]

col_a, col_b = st.columns(2)
with col_a:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", yn)
    dependents = st.selectbox("Dependents", yn)
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone = st.selectbox("Phone Service", yn)
    lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
with col_b:
    sec = st.selectbox("Online Security", addon)
    bak = st.selectbox("Online Backup", addon)
    dev = st.selectbox("Device Protection", addon)
    sup = st.selectbox("Tech Support", addon)
    tv = st.selectbox("Streaming TV", addon)
    mov = st.selectbox("Streaming Movies", addon)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", yn)
    pay = st.selectbox("Payment Method", ["Electronic check", "Mailed check",
                                          "Bank transfer (automatic)", "Credit card (automatic)"])

monthly = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0)
total = st.number_input("Total Charges ($)", 0.0, 10000.0, 840.0)

if st.button("Predict churn risk"):
    result = predictor.predict_one({
        'gender': gender, 'SeniorCitizen': int(senior == "Yes"), 'Partner': partner,
        'Dependents': dependents, 'tenure': float(tenure), 'PhoneService': phone,
        'MultipleLines': lines, 'InternetService': internet, 'OnlineSecurity': sec,
        'OnlineBackup': bak, 'DeviceProtection': dev, 'TechSupport': sup,
        'StreamingTV': tv, 'StreamingMovies': mov, 'Contract': contract,
        'PaperlessBilling': paperless, 'PaymentMethod': pay,
        'MonthlyCharges': monthly, 'TotalCharges': total})

    st.metric("Churn risk score", f"{result['Churn_Probability']:.1%}")
    if result['Predicted_Churn']:
        st.error("HIGH CHURN RISK")
        st.info("Suggested action: " + suggest_action(contract, internet, pay))
    else:
        st.success("LOW CHURN RISK")
        st.write("No intervention needed.")
