import streamlit as st
import numpy as np
import joblib
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# ------------------------------------------------
# Page Setup
# ------------------------------------------------
st.set_page_config(page_title="Fraud Detection System", layout="wide")
st.title("💳 Intelligent Credit Card Fraud Detection System")

# ------------------------------------------------
# Load Model
# ------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("realistic_rf_model.pkl")

model = load_model()

# ------------------------------------------------
# Sidebar
# ------------------------------------------------
st.sidebar.header("📊 Model Information")
st.sidebar.write("Model: Random Forest Classifier")
threshold = st.sidebar.slider("Fraud Detection Sensitivity", 0.1, 0.9, 0.5)

# ------------------------------------------------
# Customer Information
# ------------------------------------------------
st.subheader("👤 Customer Details")

colA, colB = st.columns(2)

with colA:
    customer_name = st.text_input("Customer Name")
    card_number = st.text_input("Card Number (Last 4 Digits)")

with colB:
    customer_id = st.text_input("Customer ID")
    phone_number = st.text_input("Phone Number")

# ------------------------------------------------
# Transaction Input
# ------------------------------------------------
st.subheader("💳 Transaction Details")

col1, col2 = st.columns(2)

with col1:
    amount = st.number_input("Transaction Amount (₹)", min_value=0.0, value=100.0)
    international = st.selectbox("International Transaction?", ["No", "Yes"])
    night = st.selectbox("Night Transaction?", ["No", "Yes"])

with col2:
    multi_txn = st.selectbox("Multiple Transactions in 1 Hour?", ["No", "Yes"])
    device_change = st.selectbox("Device Changed?", ["No", "Yes"])
    distance = st.number_input("Distance from Usual Location (km)", min_value=0.0, value=10.0)

# Convert inputs
features = np.array([[
    amount,
    1 if international == "Yes" else 0,
    1 if night == "Yes" else 0,
    1 if multi_txn == "Yes" else 0,
    1 if device_change == "Yes" else 0,
    distance
]])

# ------------------------------------------------
# Prediction
# ------------------------------------------------
if st.button("🔍 Analyze Transaction"):

    if not customer_name:
        st.warning("Please enter customer name.")
        st.stop()

    probability = model.predict_proba(features)[0][1]
    fraud_percent = round(probability * 100, 2)

    # Risk Category
    if fraud_percent < 30:
        category = "Low Risk"
        color = "green"
    elif fraud_percent < 70:
        category = "Medium Risk"
        color = "orange"
    else:
        category = "High Risk"
        color = "red"

    st.subheader("🔎 Risk Analysis")

    # Gauge
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=fraud_percent,
        title={'text': "Fraud Risk (%)"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': color},
            'steps': [
                {'range': [0, 30], 'color': "green"},
                {'range': [30, 70], 'color': "yellow"},
                {'range': [70, 100], 'color': "red"}
            ],
        }
    ))

    st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"### Risk Level: **{category}**")

    # Fraud Decision
    if probability >= threshold:
        st.error(f"🚨 FRAUD DETECTED for {customer_name}")
    else:
        st.success(f"✅ Transaction is Safe for {customer_name}")

    # ------------------------------------------------
    # Feature Importance
    # ------------------------------------------------
    st.subheader("📊 Feature Importance")

    importance = model.feature_importances_
    feature_names = [
        "Amount",
        "International",
        "Night",
        "Multiple Transactions",
        "Device Change",
        "Distance"
    ]

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    }).sort_values(by="Importance", ascending=False)

    fig2 = px.bar(importance_df, x="Importance", y="Feature", orientation="h")
    st.plotly_chart(fig2, use_container_width=True)

    # ------------------------------------------------
    # Store Customer Transaction History
    # ------------------------------------------------
    if "history" not in st.session_state:
        st.session_state.history = []

    st.session_state.history.append({
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Customer Name": customer_name,
        "Customer ID": customer_id,
        "Card Last 4": card_number,
        "Amount": amount,
        "Fraud Risk (%)": fraud_percent,
        "Risk Level": category
    })

# ------------------------------------------------
# Show Transaction History
# ------------------------------------------------
st.subheader("📜 Customer Transaction History")

if "history" in st.session_state and st.session_state.history:
    history_df = pd.DataFrame(st.session_state.history)
    st.dataframe(history_df)
else:
    st.info("No transactions yet.")