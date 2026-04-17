import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("attrition_model.pkl")

st.set_page_config(page_title="Attrition Predictor", layout="centered")

st.title("💼 Employee Attrition Prediction")
st.write("Fill employee details to predict attrition.")

# -----------------------------
# USER INPUTS
# -----------------------------

age = st.slider("Age", 18, 60, 30)
daily_rate = st.number_input("Daily Rate", 100, 1500, 500)
monthly_income = st.number_input("Monthly Income", 1000, 200000, 5000)
distance_from_home = st.slider("Distance From Home", 1, 50, 10)

education = st.slider("Education (1-5)", 1, 5, 3)
job_level = st.slider("Job Level", 1, 5, 2)
years_at_company = st.slider("Years at Company", 0, 40, 5)
years_in_current_role = st.slider("Years In Current Role", 0, 20, 3)

job_role = st.selectbox("Job Role", [
    "Sales Executive", "Research Scientist", "Laboratory Technician",
    "Manufacturing Director", "Healthcare Representative",
    "Manager", "Sales Representative", "Research Director", "Human Resources"
])

department = st.selectbox("Department", [
    "Sales", "Research & Development", "Human Resources"
])

overtime = st.selectbox("OverTime", ["Yes", "No"])

business_travel = st.selectbox("Business Travel", [
    "Travel_Rarely", "Travel_Frequently", "Non-Travel"
])

marital_status = st.selectbox("Marital Status", [
    "Single", "Married", "Divorced"
])

gender = st.selectbox("Gender", ["Male", "Female"])

# -----------------------------
# CREATE INPUT DATAFRAME
# -----------------------------
input_data = pd.DataFrame([{
    "Age": age,
    "DailyRate": daily_rate,
    "MonthlyIncome": monthly_income,
    "DistanceFromHome": distance_from_home,
    "Education": education,
    "JobLevel": job_level,
    "YearsAtCompany": years_at_company,
    "YearsInCurrentRole": years_in_current_role,
    "JobRole": job_role,
    "Department": department,
    "OverTime": overtime,
    "BusinessTravel": business_travel,
    "MaritalStatus": marital_status,
    "Gender": gender
}])

# -----------------------------
# HANDLE MISSING COLUMNS (CRITICAL FIX)
# -----------------------------
expected_cols = model.feature_names_in_

for col in expected_cols:
    if col not in input_data.columns:
        input_data[col] = 0

# reorder columns
input_data = input_data[expected_cols]

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("Predict Attrition"):
    try:
        prediction = model.predict(input_data)[0]

        if prediction == 1:
            st.error("⚠️ Employee is likely to leave")
        else:
            st.success("✅ Employee is likely to stay")

    except Exception as e:
        st.error(f"Error: {e}")