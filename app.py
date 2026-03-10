import streamlit as st
import numpy as np
import pickle

# Load trained model
model = pickle.load(open("diabetes_model.pkl", "rb"))

# App title
st.title("🧠 Diabetes Prediction System")
st.write("Enter patient details to predict whether the person is diabetic or not.")

st.divider()

# Input fields
pregnancies = st.number_input("Number of Pregnancies", min_value=0, max_value=20, value=0)

glucose = st.number_input("Glucose Level", min_value=0, max_value=200, value=100)

blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=150, value=70)

skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)

insulin = st.number_input("Insulin Level", min_value=0, max_value=900, value=80)

bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)

diabetes_pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)

age = st.number_input("Age", min_value=1, max_value=120, value=30)

st.divider()

# Prediction button
if st.button("Predict Diabetes"):

    input_data = np.array([
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        diabetes_pedigree,
        age
    ]).reshape(1, -1)

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ The person is likely **Diabetic**")
    else:
        st.success("✅ The person is **Non-Diabetic**")

st.divider()

st.write("Model trained using Pima Indians Diabetes Dataset")