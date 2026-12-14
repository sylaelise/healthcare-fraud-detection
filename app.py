import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="Healthcare Fraud Detection",
    page_icon="🏥",
    layout="wide"
)

data_path = Path(__file__).parent / "healthcare_fraud_detection(in).csv"
claims = pd.read_csv(data_path)

st.title("Healthcare Fraud Detection")
st.subheader("CS370 Final Project | Group 4")

st.write(
    "An interactive dashboard for exploring "
    "healthcare claims and potential fraud."
)

col1, col2 = st.columns(2)

col1.metric("Total Claims", len(claims))
col2.metric("Dataset Features", len(claims.columns))

st.subheader("Explore the Dataset")

number_of_rows = st.slider(
    "Number of claims to display",
    min_value=5,
    max_value=100,
    value=10
)

st.dataframe(claims.head(number_of_rows))

# API data collection results
st.header("Medical Diagnosis Information")

st.write("""
Medical diagnosis descriptions were collected using the
ICD-10-CM API from the U.S. National Library of Medicine.
This additional data helps us better understand the
diagnosis codes in our original healthcare claims dataset.
""")

# Load the data collected from the API
diagnosis_data = pd.read_csv(
    Path(__file__).parent / "diagnosis_descriptions.csv"
)

# Combine diagnosis descriptions with fraud statistics
diagnosis_summary = (
    claims.groupby("Diagnosis_Code")["Is_Fraud"]
    .agg(["count", "sum", "mean"])
    .reset_index()
)

diagnosis_summary.columns = [
    "Diagnosis_Code",
    "Total Claims",
    "Fraudulent Claims",
    "Fraud Rate"
]

diagnosis_summary["Fraud Rate"] *= 100

# Merge the original data with the API data
diagnosis_summary = diagnosis_summary.merge(
    diagnosis_data,
    on="Diagnosis_Code",
    how="left"
)

st.dataframe(diagnosis_summary.round(2))

st.caption(
    "Fraud Rate is expressed as a percentage. "
    "Source: U.S. National Library of Medicine, ICD-10-CM API."
)

st.markdown(
    "[API Documentation]"
    "(https://clinicaltables.nlm.nih.gov/apidoc/icd10cm/v3/doc.html)"
)

import plotly.express as px

st.header("Healthcare Fraud Analysis")

# Fraud statistics
col1, col2, col3 = st.columns(3)

col1.metric("Fraudulent Claims", int(claims["Is_Fraud"].sum()))
col2.metric("Fraud Rate", f"{claims['Is_Fraud'].mean():.2%}")
col3.metric("Average Claim", f"${claims['Claim_Amount'].mean():,.2f}")

# Interactive visit type filter
visit_type = st.selectbox(
    "Select Visit Type",
    ["All"] + sorted(claims["Visit_Type"].unique().tolist())
)

if visit_type == "All":
    selected = claims.copy()
else:
    selected = claims[claims["Visit_Type"] == visit_type].copy()

selected["Fraud Status"] = selected["Is_Fraud"].map(
    {0: "Non-Fraud", 1: "Fraud"}
)

# Fraud distribution
fig1 = px.pie(
    selected,
    names="Fraud Status",
    title="Fraud vs. Non-Fraud Claims"
)

st.plotly_chart(fig1)

# Claim amount comparison
fig2 = px.box(
    selected,
    x="Fraud Status",
    y="Claim_Amount",
    color="Fraud Status",
    title="Claim Amount by Fraud Status"
)

st.plotly_chart(fig2)

# Fraud rate by diagnosis
fig3 = px.bar(
    diagnosis_summary,
    x="Diagnosis_Code",
    y="Fraud Rate",
    hover_data=["Diagnosis_Description"],
    title="Fraud Rate by Medical Diagnosis"
)

st.write("""
Fraudulent claims generally have higher median claim amounts
and greater variability than non-fraudulent claims.
However, the overlap between the two distributions suggests
that claim amount alone is not sufficient to determine fraud.
""")

st.plotly_chart(fig3)

# Machine Learning Results
import plotly.express as px

st.divider()
st.header("Machine Learning Results")

st.write(
    "Two classification models were evaluated using "
    "five-fold stratified cross-validation to determine "
    "which model was more effective at detecting "
    "fraudulent healthcare claims."
)

# Cross-validation results
model_results = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Accuracy": [0.866, 0.933],
    "Balanced Accuracy": [0.897, 0.615],
    "Precision": [0.377, 0.856],
    "Recall": [0.935, 0.234],
    "F1 Score": [0.537, 0.367],
    "ROC-AUC": [0.955, 0.964]
})

st.subheader("Model Comparison")
st.dataframe(model_results)

# Model comparison chart
fig = px.bar(
    model_results,
    x="Model",
    y=["Accuracy", "Precision", "Recall", "F1 Score"],
    barmode="group",
    title="Cross-Validation Performance",
    labels={"value": "Score", "variable": "Metric"}
)

fig.update_yaxes(range=[0, 1])

st.plotly_chart(fig)

# Selected model
st.subheader("Selected Model: Logistic Regression")

st.write(
    "Logistic Regression was selected because it "
    "achieved a higher cross-validated F1 score "
    "and identified a greater proportion of "
    "fraudulent claims."
)

# Final test results
st.subheader("Final Test Results")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "85.9%")
col2.metric("Precision", "36.4%")
col3.metric("Recall", "94.0%")
col4.metric("F1 Score", "0.524")

st.caption("Results based on 2,000 held-out test claims.")

# Confusion matrix
st.subheader("Confusion Matrix")

matrix = [
    [1561, 273],
    [10, 156]
]

fig = px.imshow(
    matrix,
    text_auto=True,
    x=["Non-Fraud", "Fraud"],
    y=["Non-Fraud", "Fraud"],
    labels={
        "x": "Predicted Classification",
        "y": "Actual Classification",
        "color": "Number of Claims"
    },
    color_continuous_scale="Blues",
    title="Logistic Regression Confusion Matrix"
)

st.plotly_chart(fig)

st.write(
    "The model correctly identified 156 out of "
    "166 fraudulent claims, missing only 10. "
    "However, 273 legitimate claims were incorrectly "
    "flagged as potentially fraudulent."
)
