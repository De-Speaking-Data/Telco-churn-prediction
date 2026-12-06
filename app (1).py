import streamlit as st, pandas as pd, joblib

ADDON = ['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
CAT = ['gender','Partner','Dependents','PhoneService','MultipleLines','InternetService','OnlineSecurity',
       'OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','Contract',
       'PaperlessBilling','PaymentMethod']

@st.cache_resource
def load():
    return joblib.load('best_xgb_churn_model.pkl'), joblib.load('churn_config.pkl')
model, cfg = load()

def predict(row):
    df = pd.DataFrame([row])
    for c in ADDON: df[c] = df[c].replace('No internet service', 'No')
    df['MultipleLines'] = df['MultipleLines'].replace('No phone service', 'No')
    enc = pd.get_dummies(df, columns=CAT).reindex(columns=cfg['feature_columns'], fill_value=0).astype(float)
    return float(model.predict_proba(enc)[0, 1])

st.title("Telco Churn Risk Advisor")
yn, addon = ["Yes","No"], ["Yes","No","No internet service"]
a, b = st.columns(2)
with a:
    gender = st.selectbox("Gender", ["Female","Male"]); senior = st.selectbox("Senior Citizen", ["No","Yes"])
    partner = st.selectbox("Partner", yn); dependents = st.selectbox("Dependents", yn)
    tenure = st.slider("Tenure (months)", 0, 72, 12); phone = st.selectbox("Phone Service", yn)
    lines = st.selectbox("Multiple Lines", ["Yes","No","No phone service"])
    internet = st.selectbox("Internet Service", ["DSL","Fiber optic","No"])
with b:
    sec = st.selectbox("Online Security", addon); bak = st.selectbox("Online Backup", addon)
    dev = st.selectbox("Device Protection", addon); sup = st.selectbox("Tech Support", addon)
    tv = st.selectbox("Streaming TV", addon); mov = st.selectbox("Streaming Movies", addon)
    contract = st.selectbox("Contract", ["Month-to-month","One year","Two year"])
    paperless = st.selectbox("Paperless Billing", yn)
    pay = st.selectbox("Payment Method", ["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])
monthly = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0)
total = st.number_input("Total Charges ($)", 0.0, 10000.0, 840.0)

if st.button("Predict churn risk"):
    p = predict({'gender':gender,'SeniorCitizen':int(senior=="Yes"),'Partner':partner,'Dependents':dependents,
        'tenure':float(tenure),'PhoneService':phone,'MultipleLines':lines,'InternetService':internet,
        'OnlineSecurity':sec,'OnlineBackup':bak,'DeviceProtection':dev,'TechSupport':sup,'StreamingTV':tv,
        'StreamingMovies':mov,'Contract':contract,'PaperlessBilling':paperless,'PaymentMethod':pay,
        'MonthlyCharges':monthly,'TotalCharges':total})
    st.metric("Churn probability", f"{p:.1%}")
    st.error("HIGH CHURN RISK") if p >= cfg['threshold'] else st.success("LOW CHURN RISK")
