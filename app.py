import streamlit as st
import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("Customer Churn Prediction")
st.write("Machine Learning Demonstration Application")

# Generate synthetic customer data
np.random.seed(42)

n = 1200

data = pd.DataFrame({
    "tenure": np.random.randint(1, 73, n),
    "monthly_charges": np.random.randint(500, 5001, n),
    "support_calls": np.random.randint(0, 11, n),
    "late_payments": np.random.randint(0, 7, n)
})

# Generate illustrative churn labels
score = (
    -0.045 * data["tenure"]
    + 0.0007 * data["monthly_charges"]
    + 0.20 * data["support_calls"]
    + 0.25 * data["late_payments"]
    - 1.3
)

probability = 1 / (1 + np.exp(-score))
data["churn"] = np.random.binomial(1, probability)

# Train model
X = data.drop("churn", axis=1)
y = data["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

accuracy = accuracy_score(
    y_test, model.predict(X_test)
)

st.subheader("Enter Customer Details")

tenure = st.slider("Customer Tenure (Months)", 1, 72, 24)

charges = st.slider(
    "Monthly Charges (₹)", 500, 5000, 2000
)

calls = st.slider("Support Calls", 0, 10, 3)

payments = st.slider("Late Payments", 0, 6, 1)

if st.button("Predict Customer Churn"):

    customer = pd.DataFrame([{
        "tenure": tenure,
        "monthly_charges": charges,
        "support_calls": calls,
        "late_payments": payments
    }])

    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1]

    st.subheader("Prediction Result")

    st.metric(
        "Estimated Churn Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:
        st.error("Customer is predicted to churn.")
    else:
        st.success("Customer is predicted to stay.")

st.divider()

st.caption(
    "Demonstration model trained on synthetic data."
)

st.write("Model Testing Accuracy:", round(accuracy, 3))
