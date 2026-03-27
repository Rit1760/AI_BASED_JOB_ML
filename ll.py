import joblib
import streamlit as st
import pandas as pd

model = joblib.load("salary_model.pkl")

df = pd.read_csv("AI.csv")

if "job_id" in df.columns:
    df.drop("job_id", axis=1, inplace=True)

df = pd.get_dummies(df, drop_first=True)
cols = df.drop("salary", axis=1).columns

st.title(" Salary Prediction App")

job_openings = st.number_input("Job Openings", 1, 20, 5)
skills_cloud = st.selectbox("Cloud Skills", [0, 1])

remote_type = st.selectbox("Remote Type", ["Remote", "Hybrid", "Onsite"])
company_size = st.selectbox("Company Size", ["Startup", "MNC"])
hiring_urgency = st.selectbox("Hiring Urgency", ["Low", "High"])

input_dict = {
    "job_openings": job_openings,
    "skills_cloud": skills_cloud,
}

if remote_type == "Remote":
    input_dict["remote_type_Remote"] = 1
if remote_type == "Hybrid":
    input_dict["remote_type_Hybrid"] = 1

if company_size == "Startup":
    input_dict["company_size_Startup"] = 1

if hiring_urgency == "Low":
    input_dict["hiring_urgency_Low"] = 1

input_data = pd.DataFrame([input_dict])

input_data = input_data.reindex(columns=cols, fill_value=0)

if st.button("Predict Salary"):
    prediction = model.predict(input_data)
    st.success(f" Predicted Salary: {int(prediction[0])}")