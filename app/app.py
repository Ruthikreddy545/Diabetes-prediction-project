# app/app.py
import joblib
import numpy as np
import streamlit as st
from pathlib import Path

# Custom page styling
page_bg = """
<style>
.stApp {
    background-image: url("https://images.pexels.com/photos/6941883/pexels-photo-6941883.jpeg");  
    background-size: cover;
    background-attachment: fixed;
    background-repeat: no-repeat;
    background-position: center;
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)


FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

st.set_page_config(page_title="Diabetes Predictor", page_icon="🩺")

st.title("🩺 Diabetes Prediction")
st.write("Enter patient metrics and press **Predict**")

scaler_path = MODELS_DIR / "scaler.joblib"
model_path = MODELS_DIR / "best_model.joblib"

if not scaler_path.exists() or not model_path.exists():
    st.error("Model files not found. Please run training first (`python src/train.py`).")
    st.stop()

scaler = joblib.load(scaler_path)
model  = joblib.load(model_path)

with st.form("input_form"):
    c1, c2, c3, c4 = st.columns(4)
    Pregnancies = c1.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1)
    Glucose = c2.number_input("Glucose (mg/dL)", min_value=0, max_value=300, value=120, step=1)
    BloodPressure = c3.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=200, value=70, step=1)
    SkinThickness = c4.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20, step=1)

    c5, c6, c7, c8 = st.columns(4)
    Insulin = c5.number_input("Insulin (IU/mL)", min_value=0, max_value=1000, value=80, step=1)
    BMI = c6.number_input("BMI (kg/m²)", min_value=0.0, max_value=80.0, value=28.0, step=0.1, format="%.1f")
    DiabetesPedigreeFunction = c7.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=4.0, value=0.5, step=0.01, format="%.2f")
    Age = c8.number_input("Age (years)", min_value=1, max_value=120, value=35, step=1)

    submitted = st.form_submit_button("Predict")

if submitted:
    x = np.array([[
        Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
    ]], dtype=float)
    x_scaled = scaler.transform(x)
    prob = float(model.predict_proba(x_scaled)[:, 1][0])
    pred = int(prob >= 0.5)

    st.subheader("Result")
    st.write(f"**Prediction:** {'Diabetes' if pred==1 else 'No Diabetes'}")
    st.write(f"**Probability:** {prob:.3f}")
    st.progress(min(max(prob, 0.0), 1.0))
 
