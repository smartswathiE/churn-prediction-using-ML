import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("customer_churn_model.pkl")
scaler = joblib.load("scaler.pkl")
df = pd.read_csv("clean_customer_churn.csv")

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

menu = st.sidebar.selectbox(
"Select Page",
[
"Home",
"Dataset",
"Prediction",
"Business Insights"
]
)

if menu=="Home":
    st.title("Customer Churn Prediction System")
    st.write("### Customer Churn Analysis using Machine Learning")
    st.write(df.head())
    st.metric("Total Customers",len(df))
    st.metric("Columns",len(df.columns))

if menu=="Dataset":
    st.title("Dataset")
    st.dataframe(df)
    st.write(df.describe())

if menu=="Prediction":
    st.title("Customer Churn Prediction")

    # Aligning Streamlit inputs with model features (20 features expected)
    # Features in X: ['customerID', 'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure', 'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'MonthlyCharges', 'TotalCharges']

    # Customer ID is typically not an input for prediction, using a placeholder
    customer_id_placeholder = 0

    gender = st.selectbox("Gender", [0, 1], help="0: Female, 1: Male")
    age = st.number_input("Age", 18, 100, 30)
    senior_citizen = 1 if age >= 65 else 0 # Derive SeniorCitizen from age

    # Default values for features not explicitly asked in UI but needed by model
    partner = 0 # No
    dependents = 0 # No
    phone_service = 1 # Yes
    multiple_lines = 0 # No
    online_security = 0 # No
    online_backup = 0 # No
    device_protection = 0 # No
    tech_support = 0 # No
    streaming_tv = 0 # No
    streaming_movies = 0 # No
    paperless_billing = 1 # Yes

    tenure = st.number_input("Tenure (months)", 0, 100, 20)
    internet_service = st.selectbox("Internet Service", [0, 1, 2], help="0: DSL, 1: Fiber optic, 2: No")
    contract = st.selectbox("Contract Type", [0, 1, 2], help="0: Month-to-month, 1: One year, 2: Two year")
    payment_method = st.selectbox("Payment Method", [0, 1, 2, 3], help="0: Bank transfer, 1: Credit card, 2: Electronic check, 3: Mailed check")
    monthly_charges = st.number_input("Monthly Charges", 18.0, 120.0, 50.0)
    total_charges = st.number_input("Total Charges", 0.0, 9000.0, 1000.0)

    if st.button("Predict"):
        data = [[
            customer_id_placeholder,
            gender,
            senior_citizen,
            partner,
            dependents,
            tenure,
            phone_service,
            multiple_lines,
            internet_service,
            online_security,
            online_backup,
            device_protection,
            tech_support,
            streaming_tv,
            streaming_movies,
            contract,
            paperless_billing,
            payment_method,
            monthly_charges,
            total_charges
        ]]

        scaled_data = scaler.transform(data)
        prediction = model.predict(scaled_data)

        if prediction[0]==1:
            st.error("Customer is likely to Leave")
        else:
            st.success("Customer is likely to Stay")

if menu=="Business Insights":
    st.title("Business Insights")
    st.write("✔ Customers with Monthly Contracts have higher churn.")
    st.write("✔ High Monthly Charges increase churn risk.")
    st.write("✔ Long Tenure customers are loyal.")
    st.write("✔ Better customer support reduces churn.")
    st.write("✔ Random Forest produced the highest accuracy.")

!streamlit run app.py --server.port 8501 &>/dev/null &
