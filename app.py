import streamlit as st
from src.predict import predict_churn

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("📊 Customer Churn Prediction")
st.write("Enter customer information below to predict whether the customer is likely to churn.")

tenure = st.number_input("Tenure (Months)", min_value=0, max_value=100, value=12)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
total_charges = st.number_input("Total Charges", min_value=0.0, value=1000.0)

gender = st.selectbox("Gender", ["Female", "Male"])
partner = st.selectbox("Partner", ["No", "Yes"])
dependents = st.selectbox("Dependents", ["No", "Yes"])

if st.button("Predict"):

    input_data = [
        1 if gender == "Male" else 0,
        0,
        1 if partner == "Yes" else 0,
        1 if dependents == "Yes" else 0,
        tenure,
        1,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
        monthly_charges,
        total_charges,
        0,
        0
    ]

    prediction = predict_churn(input_data)

    if prediction == 1:
        st.error("⚠️ This customer is likely to Churn.")
    else:
        st.success("✅ This customer is likely to Stay.")