import streamlit as st
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import xgboost as xgb

# Dummy model for demonstration
def load_model():
    model = xgb.XGBClassifier()
    X_dummy = np.random.rand(100, 6)
    y_dummy = (X_dummy[:, 0] + X_dummy[:, 1] > 1).astype(int)
    model.fit(X_dummy, y_dummy)
    return model

def predict_risk(model, input_data):
    df = pd.DataFrame([input_data])
    pred_proba = model.predict_proba(df)[0][1]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(df)
    return pred_proba, shap_values

# UI
st.title("CRC Risk Prediction Prototype")

age = st.slider("Age", 20, 90, 50)
bmi = st.slider("BMI", 15.0, 45.0, 25.0)
cea = st.slider("CEA (ng/mL)", 0.0, 15.0, 2.5)
crp = st.slider("CRP (mg/L)", 0.0, 10.0, 1.0)
fh_crc = st.selectbox("Family History of CRC", ["No", "Yes"])
ulcerative_colitis = st.selectbox("Ulcerative Colitis Diagnosis", ["No", "Yes"])

input_features = {
    "Age": age,
    "BMI": bmi,
    "CEA": cea,
    "CRP": crp,
    "FamilyHistory": 1 if fh_crc == "Yes" else 0,
    "UlcerativeColitis": 1 if ulcerative_colitis == "Yes" else 0
}

if st.button("Predict CRC Risk"):
    model = load_model()
    risk_score, shap_vals = predict_risk(model, input_features)

    st.subheader(f"Predicted CRC Risk Score: {risk_score:.2f}")
    if risk_score < 0.33:
        st.success("Low Risk")
    elif risk_score < 0.66:
        st.warning("Moderate Risk")
    else:
        st.error("High Risk")

    st.subheader("Feature Contributions (SHAP)")
    shap.initjs()
    df = pd.DataFrame([input_features])
    fig, ax = plt.subplots()
    shap.summary_plot(shap_vals, df, show=False)
    st.pyplot(fig)
