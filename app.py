import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from data_loader import load_dataset
from data_profiler import profile_dataset
from quality_checks import run_quality_checks
from anomaly_detector import detect_anomalies


st.set_page_config(
    page_title="DataPulse",
    page_icon="📊",
    layout="wide"
)

st.title("📊 DataPulse")

st.markdown("""
<style>

.stApp {
    background-color: #0E1117;
}

[data-testid="stMetric"] {
    background-color: #1B2431;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 15px;
}

[data-testid="stMetricValue"] {
    color: #38BDF8;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

h1 {
    color: #38BDF8 !important;
}

h2, h3 {
    color: #E2E8F0;
}

.stProgress > div > div {
    background-color: #22C55E;
}

</style>
""", unsafe_allow_html=True)

st.markdown(
    "### Intelligent Data Quality "
    "and Anomaly Monitoring System"
)

st.sidebar.title("DataPulse Menu")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Data Preview",
        "Data Profiling",
        "Quality Checks",
        "Anomaly Detection",
        "Download Report"
    ]
)

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success("File uploaded successfully")
    else:
        df = load_dataset(
            str(BASE_DIR / "data" / "sample" / "sample_data.csv")
        )
        st.sidebar.info("Using sample dataset")

    if df.empty:
        st.warning("Dataset is empty.")
        st.stop()

    quality = run_quality_checks(df)

    score = float(quality["quality_score"])

    if score >= 90:
        grade = "Excellent"
        grade_icon = "🟢"

    elif score >= 75:
        grade = "Good"
        grade_icon = "🔵"

    elif score >= 50:
        grade = "Average"
        grade_icon = "🟠"

    else:
        grade = "Poor"
        grade_icon = "🔴"

    anomaly_df = detect_anomalies(df)

    anomaly_count = (
        anomaly_df["Anomaly"] == "Anomaly"
    ).sum()

except Exception as e:
    st.error(f"Dataset processing error: {e}")
    st.stop()


# 1. MAIN DASHBOARD

if page == "Dashboard":

    st.subheader("Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Rows", df.shape[0])

    c2.metric("Total Columns", df.shape[1])

    c3.metric(
        "Quality Score",
        f"{quality['quality_score']}%"
    )

    c4.metric(
        "Anomalies Detected",
        int(anomaly_count)
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Missing Values Analysis")

        missing = (
            df.isnull()
            .sum()
            .reset_index()
        )

        missing.columns = [
            "Column",
            "Missing Values"
        ]

        fig = px.bar(
            missing,
            x="Column",
            y="Missing Values",
            color="Column",
            title="Missing Values per Column"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with col2:

        st.subheader("Anomaly Distribution")

        counts = (
            anomaly_df["Anomaly"]
            .value_counts()
            .reset_index()
        )

        counts.columns = [
            "Status",
            "Count"
        ]

        fig = px.pie(
            counts,
            names="Status",
            values="Count",
            hole=0.5,
            color="Status",
            color_discrete_map={
                "Normal": "#22C55E",
                "Anomaly": "#EF4444"
            }
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        width="stretch"
    )


# 2. DATA PREVIEW

elif page == "Data Preview":

    st.subheader("Dataset Preview")

    st.write("Rows:", df.shape[0])
    st.write("Columns:", df.shape[1])

    st.dataframe(
        df,
        width="stretch"
    )

    st.subheader("Column Data Types")

    st.dataframe(
        df.dtypes.astype(str)
        .rename("Data Type")
        .to_frame()
    )


# 3. DATA PROFILING

elif page == "Data Profiling":

    st.subheader("Automatic Data Profiling")

    profile = profile_dataset(df)

    st.json(profile, expanded=2)


# 4. DATA QUALITY CHECKS

elif page == "Quality Checks":

    st.subheader("Data Quality Analysis")

    score = float(quality["quality_score"])

    st.metric(
        "Overall Quality Score",
        f"{score}%"
    )

    st.progress(
        max(0.0, min(1.0, score / 100))
    )

    st.subheader("Missing Values")

    st.json(quality["missing_values"])

    st.subheader("Duplicate Records")

    st.write(quality["duplicate_rows"])

    st.subheader("Negative Values")

    st.json(quality["negative_values"])

    st.subheader("Constant Columns")

    st.write(quality["constant_columns"])

    st.subheader("Column Data Types")

    st.json(quality["data_types"])


# 5. ANOMALY DETECTION

elif page == "Anomaly Detection":

    st.subheader("Machine Learning Anomaly Detection")

    st.info("Algorithm: Isolation Forest")

    st.metric(
        "Total Anomalies Detected",
        int(anomaly_count)
    )

    anomalies = anomaly_df[
        anomaly_df["Anomaly"] == "Anomaly"
    ]

    st.subheader("Anomalous Records")

    st.dataframe(
        anomalies,
        width="stretch"
    )

    numeric_cols = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    if len(numeric_cols) >= 2:

        x_col = st.selectbox(
            "Select X Axis",
            numeric_cols
        )

        y_col = st.selectbox(
            "Select Y Axis",
            numeric_cols,
            index=1
        )

        fig = px.scatter(
            anomaly_df,
            x=x_col,
            y=y_col,
            color="Anomaly",
            color_discrete_map={
                "Normal": "#22C55E",
                "Anomaly": "#EF4444"
            },
            title="Anomaly Detection Visualization"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    else:
        st.warning(
            "At least two numerical columns "
            "are required for this scatter plot."
        )


# 6. DOWNLOAD REPORT

elif page == "Download Report":

    st.subheader("Data Quality Report")

    st.write("Total Records:", df.shape[0])

    st.write(
        "Quality Score:",
        quality["quality_score"]
    )

    st.write(
        "Total Anomalies:",
        int(anomaly_count)
    )

    csv = anomaly_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download CSV Report",
        data=csv,
        file_name="DataPulse_Report.csv",
        mime="text/csv"
    )

    st.success("Report ready to download")