import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Real-Time Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_fraud_model.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "best_threshold.txt"

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Load threshold
threshold = float(THRESHOLD_PATH.read_text().strip())

# Prediction history
if "history" not in st.session_state:
    st.session_state.history = []

# Dashboard statistics (based on current session predictions)
total_transactions = len(st.session_state.history)

fraud_transactions = sum(
    item["Prediction"] == "Fraudulent"
    for item in st.session_state.history
)

legitimate_transactions = sum(
    item["Prediction"] == "Legitimate"
    for item in st.session_state.history
)

fraud_percentage = (
    (fraud_transactions / total_transactions) * 100
    if total_transactions > 0
    else 0
)
# Application title
st.title("💳 Real-Time Credit Card Fraud Detection")

st.write(
    "An intelligent machine learning system "
    "to identify fraudulent credit card transactions."
)

st.divider()

# DASHBOARD OVERVIEW
st.header("📊 Dashboard Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Transactions", f"{total_transactions:,}")

col2.metric("Fraud Transactions", f"{fraud_transactions:,}")

col3.metric("Legitimate Transactions", f"{legitimate_transactions:,}")

col4.metric("Fraud Percentage", f"{fraud_percentage:.3f}%")

st.divider()

# TRANSACTION VISUALIZATION
st.header("📈 Transaction Analysis")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:

    st.subheader("Fraud vs Legitimate Transactions")

    transaction_counts = pd.DataFrame({
        "Transaction Type": ["Legitimate", "Fraud"],
        "Count": [
            legitimate_transactions,
            fraud_transactions
        ]
    })

    st.bar_chart(
        transaction_counts.set_index("Transaction Type")
    )

with chart_col2:

    st.subheader("Transaction Distribution")

    distribution = pd.DataFrame({
        "Transactions": [
            legitimate_transactions,
            fraud_transactions
        ]
    }, index=["Legitimate", "Fraud"])

    st.bar_chart(distribution)

st.divider()

# FRAUD PREDICTION
st.header("🔍 Transaction Prediction")

st.write("Enter transaction details to check for fraud.")

with st.form("fraud_detection_form"):

    time = st.number_input(
        "Transaction Time",
        min_value=0.0,
        value=0.0
    )

    amount = st.number_input(
        "Transaction Amount",
        min_value=0.0,
        value=100.0
    )

    st.subheader("Transaction Features (V1–V28)")

    features = {}

    columns = st.columns(4)

    for i in range(1, 29):

        with columns[(i - 1) % 4]:

            features[f"V{i}"] = st.number_input(
                f"V{i}",
                value=0.0,
                format="%.6f"
            )

    submitted = st.form_submit_button(
        "Predict Transaction"
    )

# PREDICTION RESULT
if submitted:

    input_data = {
        "Time": time,
        **features,
        "Amount": amount
    }

    feature_names = (
        ["Time"] +
        [f"V{i}" for i in range(1, 29)] +
        ["Amount"]
    )

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_names
    )

    probability = model.predict_proba(input_df)[0][1]

    st.divider()
    st.subheader("Prediction Result")

    st.metric(
        "Fraud Probability",
        f"{probability * 100:.4f}%"
    )

    if probability >= threshold:

        status = "Fraudulent"

        st.error("⚠️ FRAUDULENT TRANSACTION DETECTED!")

        st.write(
            "This transaction is classified as potentially fraudulent."
        )

    else:

        status = "Legitimate"

        st.success("✅ LEGITIMATE TRANSACTION")

        st.write(
            "This transaction is classified as legitimate."
        )

    st.caption(
        f"Decision threshold: {threshold:.6f}"
    )

    # Save prediction history
    st.session_state.history.append({
        "Date & Time": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "Amount": amount,
        "Fraud Probability": round(probability * 100, 4),
        "Prediction": status
    })

# PREDICTION HISTORY
st.divider()

st.header("📋 Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True
    )

    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Prediction History",
        csv,
        "prediction_history.csv",
        "text/csv"
    )

else:

    st.info("No predictions made yet.")
