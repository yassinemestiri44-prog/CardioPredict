
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="CardioPredict",
    page_icon="❤️",
    layout="wide"
)

# =====================================
# LOAD MACHINE LEARNING MODEL
# =====================================

MODEL_PATH = Path("models/cardio_model.pkl")

model = joblib.load(MODEL_PATH)


# =====================================
# MODERN SIDEBAR
# =====================================

st.markdown("""
<style>

/* Sidebar background */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #151D2B 0%, #0E1117 100%);
    border-right: 1px solid #263448;
}

/* Sidebar content */
[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

/* Navigation title */
[data-testid="stSidebar"] h2 {
    color: #F5F7FA;
    font-size: 25px;
    font-weight: 700;
}

/* Sidebar caption */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #94A3B8;
}

/* Radio navigation */
[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 10px;
}

[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: #1B2330;
    border: 1px solid #263448;
    border-radius: 10px;
    padding: 12px 14px;
    transition: all 0.2s ease;
}

/* Selected navigation item */
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: #073D38;
    border: 1px solid #00D4AA;
}

/* Navigation text */
[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #E2E8F0;
    font-weight: 500;
}

/* Hover effect */
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    border-color: #00D4AA;
}

</style>
""", unsafe_allow_html=True)


# Brand
st.sidebar.markdown(
    """
    <div style="text-align: center; padding: 15px 0;">
        <div style="font-size: 42px;">🫀</div>
        <h1 style="color: #F5F7FA; font-size: 27px;">
            CardioPredict
        </h1>
        <p style="color: #94A3B8; font-size: 13px;">
            AI-Powered Cardiovascular Analysis
        </p>
        <hr style="border-color: #263448;">
    </div>
    """,
    unsafe_allow_html=True
)


st.sidebar.markdown("### MENU")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Prediction",
        "Data Analysis",
        "About"
    ],
    format_func=lambda x: {
        "Dashboard": "📊   Dashboard",
        "Prediction": "🫀   Prediction",
        "Data Analysis": "📈   Data Analysis",
        "About": "ℹ️   About"
    }[x],
    label_visibility="collapsed"
)




# =====================================
# DASHBOARD
# =====================================

if page == "Dashboard":

    st.title("❤️ CardioPredict Dashboard")

    st.write(
        "Welcome to CardioPredict, a Machine Learning "
        "application for heart disease prediction."
    )

    st.markdown("---")


    # =====================================
    # MODERN STATISTICS CARDS
    # =====================================

    st.markdown("""
        <style>
        .stat-card {
            background: linear-gradient(145deg, #1B2330, #151B26);
            padding: 22px 18px;
            border-radius: 14px;
            border: 1px solid #2B3648;
            border-left: 4px solid #00D4AA;
            min-height: 125px;
        }

        .stat-icon {
            font-size: 27px;
            margin-bottom: 12px;
        }

        .stat-label {
            color: #AAB6C5;
            font-size: 14px;
            margin-bottom: 8px;
        }

        .stat-value {
            color: #F5F7FA;
            font-size: 29px;
            font-weight: 700;
        }

        .stat-card:hover {
            border-color: #00D4AA;
            transform: translateY(-3px);
            transition: 0.2s ease;
        }
        </style>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
            <div class="stat-card">
                <div class="stat-icon">👥</div>
                <div class="stat-label">Total Patients</div>
                <div class="stat-value">303</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div class="stat-card">
                <div class="stat-icon">🫀</div>
                <div class="stat-label">Medical Features</div>
                <div class="stat-value">13</div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
            <div class="stat-card">
                <div class="stat-icon">📊</div>
                <div class="stat-label">Model Accuracy</div>
                <div class="stat-value">86.89%</div>
            </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
            <div class="stat-card">
                <div class="stat-icon">🤖</div>
                <div class="stat-label">Model Status</div>
                <div class="stat-value">Trained</div>
            </div>
        """, unsafe_allow_html=True)



    # =====================================
    # DASHBOARD CHARTS
    # =====================================

    st.markdown("---")
    st.subheader("📊 Medical Data Analytics")

    df = pd.read_csv("data/heart_disease.csv")
    df["target"] = (df["num"] > 0).astype(int)

    # Dark chart style
    sns.set_theme(style="darkgrid")

    plt.rcParams.update({
        "figure.facecolor": "#0E1117",
        "axes.facecolor": "#1B2330",
        "axes.edgecolor": "#344054",
        "axes.labelcolor": "#F5F7FA",
        "text.color": "#F5F7FA",
        "xtick.color": "#F5F7FA",
        "ytick.color": "#F5F7FA",
        "grid.color": "#344054"
    })


    # =====================================
    # HEART DISEASE DISTRIBUTION
    # =====================================

    st.subheader("Heart Disease Distribution")

    disease_counts = df["target"].value_counts().sort_index()

    chart_df = pd.DataFrame({
        "Heart Disease Status": ["No Disease", "Disease"],
        "Number of Patients": [
            disease_counts.get(0, 0),
            disease_counts.get(1, 0)
        ]
    })

    fig = px.bar(
        chart_df,
        x="Heart Disease Status",
        y="Number of Patients",
        color="Heart Disease Status",
        color_discrete_map={
            "No Disease": "#00D4AA",
            "Disease": "#E76F51"
        },
        text="Number of Patients",
        template="plotly_dark",
        title="Patient Distribution by Heart Disease Status"
    )

    fig.update_layout(
        paper_bgcolor="#0E1117",
        plot_bgcolor="#1B2330",
        showlegend=False,
        font=dict(color="#F5F7FA"),
        height=400
    )

    fig.update_traces(
        textposition="outside",
        hovertemplate="%{x}<br>Patients: %{y}<extra></extra>"
    )

    st.plotly_chart(fig, width="stretch")



    # =====================================
    # PATIENT AGE DISTRIBUTION
    # =====================================

    st.subheader("Patient Age Distribution")

    fig = px.histogram(
        df,
        x="age",
        nbins=15,
        color_discrete_sequence=["#00D4AA"],
        template="plotly_dark",
        title="Distribution of Patient Ages",
        labels={
            "age": "Age (years)",
            "count": "Number of Patients"
        }
    )

    fig.update_layout(
        paper_bgcolor="#0E1117",
        plot_bgcolor="#1B2330",
        font=dict(color="#F5F7FA"),
        height=400,
        bargap=0.12
    )
    fig.update_yaxes(title_text="Number of Patients")

    fig.update_traces(
        hovertemplate="Age range: %{x}<br>Patients: %{y}<extra></extra>"
    )

    st.plotly_chart(fig, width="stretch")



    # =====================================
    # AGE VS HEART DISEASE
    # =====================================

    st.subheader("Age vs Heart Disease")

    df["Heart Disease Status"] = df["target"].map({
        0: "No Heart Disease",
        1: "Heart Disease"
    })

    fig = px.histogram(
        df,
        x="age",
        color="Heart Disease Status",
        nbins=15,
        barmode="stack",
        color_discrete_map={
            "No Heart Disease": "#00D4AA",
            "Heart Disease": "#E76F51"
        },
        template="plotly_dark",
        title="Age Distribution by Heart Disease Status",
        labels={
            "age": "Age (years)",
            "Heart Disease Status": "Heart Disease Status",
            "count": "Number of Patients"
        }
    )

    fig.update_layout(
        paper_bgcolor="#0E1117",
        plot_bgcolor="#1B2330",
        font=dict(color="#F5F7FA"),
        height=450,
        bargap=0.12,
        legend_title_text="Patient Status"
    )

    fig.update_yaxes(title_text="Number of Patients")

    fig.update_traces(
        hovertemplate=(
            "Age: %{x}<br>"
            "Number of Patients: %{y}"
            "<extra></extra>"
        )
    )

    st.plotly_chart(fig, width="stretch")


    # =====================================
    # PROJECT INFORMATION
    # =====================================

    st.markdown("---")
    st.subheader("About CardioPredict")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
            <div class="stat-card">
                <div class="stat-label">MACHINE LEARNING ALGORITHM</div>
                <div class="stat-value">Logistic Regression</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div class="stat-card">
                <div class="stat-label">DATASET SOURCE</div>
                <div class="stat-value">UCI Heart Disease</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("### Project Objective")

    st.write(
        "CardioPredict is an educational Machine Learning "
        "application designed to analyze medical data and "
        "estimate the presence of heart disease."
    )

    st.markdown("### Project Overview")

    st.write(
        "CardioPredict uses Logistic Regression to analyze "
        "13 medical features and estimate the presence "
        "of heart disease."
    )

    st.info(
        "The Machine Learning model is loaded and ready to use. "
        "This application is for educational purposes only, "
        "not for medical diagnosis."
    )




# =====================================
# PREDICTION
# =====================================



elif page == "Prediction":

    # =====================================
    # PREDICTION PAGE DESIGN
    # =====================================

    st.markdown("""
        <style>
        .prediction-header {
            background: linear-gradient(120deg, #17283A, #073D38);
            padding: 25px;
            border-radius: 15px;
            border: 1px solid #24534F;
            margin-bottom: 25px;
        }

        .prediction-header h1 {
            color: #F5F7FA;
            font-size: 30px;
            margin-bottom: 8px;
        }

        .prediction-header p {
            color: #AAB6C5;
            margin-bottom: 0;
        }

        .section-card {
            background: #1B2330;
            border: 1px solid #2B3648;
            border-radius: 12px;
            padding: 18px;
            margin-bottom: 15px;
        }

        .result-card {
            background: linear-gradient(145deg, #1B2330, #151B26);
            border: 1px solid #2B3648;
            border-radius: 14px;
            padding: 22px;
            text-align: center;
            min-height: 125px;
        }

        .result-label {
            color: #AAB6C5;
            font-size: 14px;
            margin-bottom: 12px;
        }

        .result-value {
            color: #00D4AA;
            font-size: 30px;
            font-weight: 700;
        }

        div.stButton > button[kind="primary"] {
            background: #00D4AA;
            color: #0E1117;
            border: none;
            border-radius: 10px;
            font-weight: 700;
            padding: 12px 25px;
            width: 100%;
        }

        div.stButton > button[kind="primary"]:hover {
            background: #00B894;
            color: #0E1117;
            border: none;
        }
        </style>
    """, unsafe_allow_html=True)

    # =====================================
    # HEADER
    # =====================================

    st.markdown("""
        <div class="prediction-header">
            <h1>🫀 Heart Disease Prediction</h1>
            <p>
                Analyze patient information and medical test results
                using Machine Learning.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # =====================================
    # PATIENT INFORMATION
    # =====================================

    st.markdown("### 👤 Patient Information")

    st.caption("Enter the patient's basic information.")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age (years)",
            min_value=1,
            max_value=120,
            value=45
        )

    with col2:
        sex = st.selectbox(
            "Sex",
            options=[0, 1],
            format_func=lambda x: "Female" if x == 0 else "Male"
        )

    cp = st.selectbox(
        "Chest Pain Type",
        [1, 2, 3, 4],
        help="Select the chest pain category recorded in the medical dataset."
    )

    st.markdown("---")

    # =====================================
    # MEDICAL TEST RESULTS
    # =====================================

    st.markdown("### 🩺 Medical Test Results")

    st.info(
        "Enter these values using medical examination results. "
        "Do not guess unknown values."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**🩸 Blood Measurements**")

        trestbps = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=50,
            max_value=250,
            value=120
        )

        chol = st.number_input(
            "Cholesterol (mg/dl)",
            min_value=50,
            max_value=600,
            value=200,
            help="Total serum cholesterol from a blood test."
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        st.markdown("**❤️ Heart Measurements**")

        thalach = st.number_input(
            "Maximum Heart Rate (bpm)",
            min_value=50,
            max_value=250,
            value=150
        )

        restecg = st.selectbox(
            "Resting ECG",
            [0, 1, 2],
            help="Electrocardiogram result recorded at rest."
        )

    with col2:

        st.markdown("**📈 Exercise and ECG Results**")

        exang = st.selectbox(
            "Exercise Induced Angina",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        oldpeak = st.number_input(
            "ST Depression",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1,
            help="ST depression measured during exercise relative to rest."
        )

        slope = st.selectbox(
            "ST Slope",
            [1, 2, 3],
            help="Slope of the peak exercise ST segment."
        )

        ca = st.selectbox(
            "Number of Major Vessels",
            [0, 1, 2, 3]
        )

        thal = st.selectbox(
            "Thalassemia",
            [3, 6, 7],
            help="Thalassemia-related category in the original dataset."
        )

    st.markdown("---")

    # =====================================
    # PREDICTION BUTTON
    # =====================================

    st.markdown("### 🤖 Run Machine Learning Prediction")

    if st.button(
        "🔍 Predict Heart Disease",
        type="primary",
        width="stretch"
    ):

        input_data = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }])

        prediction = model.predict(input_data)

        probabilities = model.predict_proba(input_data)[0]

        disease_probability = probabilities[1]
        no_disease_probability = probabilities[0]

        # =====================================
        # RESULTS
        # =====================================

        st.markdown("---")
        st.markdown("### 📊 Prediction Results")

        if prediction[0] == 1:
            st.error(
                "The model predicts the presence of heart disease."
            )
        else:
            st.success(
                "The model predicts the absence of heart disease."
            )

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">
                        No Heart Disease
                    </div>
                    <div class="result-value">
                        {no_disease_probability * 100:.2f}%
                    </div>
                </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">
                        Heart Disease
                    </div>
                    <div class="result-value">
                        {disease_probability * 100:.2f}%
                    </div>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("#### Heart Disease Probability")

        st.progress(float(disease_probability))

        st.caption(
            f"Estimated probability: "
            f"{disease_probability * 100:.2f}%"
        )

        st.warning(
            "Educational project only. These predictions are not "
            "a medical diagnosis or a substitute for professional "
            "medical evaluation."
        )



# =====================================
# DATA ANALYSIS
# =====================================


elif page == "Data Analysis":

    # =====================================
    # PAGE HEADER
    # =====================================

    st.markdown("""
        <div class="prediction-header">
            <h1>📊 Medical Data Analysis</h1>
            <p>
                Explore medical data, discover patterns
                and analyze heart disease characteristics.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Load dataset
    df = pd.read_csv("data/heart_disease.csv")

    df["target"] = (
        pd.to_numeric(df["num"], errors="coerce") > 0
    ).astype(int)

    # =====================================
    # DATASET OVERVIEW
    # =====================================

    st.subheader("📁 Dataset Overview")

    missing_values = int(df.isnull().sum().sum())

    overview1, overview2, overview3 = st.columns(3)

    with overview1:
        st.metric("Total Patients", len(df))

    with overview2:
        st.metric("Medical Features", 13)

    with overview3:
        st.metric("Missing Values", missing_values)

    st.markdown("---")

    # =====================================
    # HEART DISEASE DISTRIBUTION
    # =====================================

    st.subheader("❤️ Heart Disease Distribution")

    disease_counts = (
        df["target"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    distribution_df = pd.DataFrame({
        "Patient Status": [
            "No Heart Disease",
            "Heart Disease"
        ],
        "Number of Patients": [
            disease_counts[0],
            disease_counts[1]
        ]
    })

    fig = px.bar(
        distribution_df,
        x="Patient Status",
        y="Number of Patients",
        color="Patient Status",
        color_discrete_map={
            "No Heart Disease": "#00D4AA",
            "Heart Disease": "#E76F51"
        },
        text="Number of Patients",
        template="plotly_dark",
        title="Patient Distribution"
    )

    fig.update_layout(
        paper_bgcolor="#0E1117",
        plot_bgcolor="#1B2330",
        font=dict(color="#F5F7FA"),
        showlegend=False,
        height=400
    )

    st.plotly_chart(fig, width="stretch")

    # =====================================
    # PATIENT AGE DISTRIBUTION
    # =====================================

    st.markdown("---")
    st.subheader("👥 Patient Age Distribution")

    fig = px.histogram(
        df,
        x="age",
        nbins=15,
        color_discrete_sequence=["#00D4AA"],
        template="plotly_dark",
        title="Distribution of Patient Ages",
        labels={
            "age": "Age (years)",
            "count": "Number of Patients"
        }
    )

    fig.update_layout(
        paper_bgcolor="#0E1117",
        plot_bgcolor="#1B2330",
        font=dict(color="#F5F7FA"),
        height=400,
        bargap=0.12
    )

    fig.update_yaxes(title_text="Number of Patients")

    st.plotly_chart(fig, width="stretch")

    # =====================================
    # MEDICAL STATISTICS
    # =====================================

    st.markdown("---")
    st.subheader("🩺 Medical Statistics")

    stat1, stat2, stat3, stat4 = st.columns(4)

    with stat1:
        st.metric(
            "Average Age",
            f"{df['age'].mean():.1f} years"
        )

    with stat2:
        st.metric(
            "Average Cholesterol",
            f"{df['chol'].mean():.1f} mg/dl"
        )

    with stat3:
        st.metric(
            "Average Blood Pressure",
            f"{df['trestbps'].mean():.1f} mmHg"
        )

    with stat4:
        st.metric(
            "Maximum Heart Rate",
            f"{df['thalach'].mean():.1f} bpm"
        )

    # =====================================
    # CORRELATION HEATMAP
    # =====================================

    st.markdown("---")
    st.subheader("🔥 Correlation Heatmap")

    st.write(
        "Explore the relationships between numerical medical variables."
    )

    correlation_data = df.select_dtypes(
        include=["number"]
    ).drop(columns=["num"], errors="ignore")

    correlation_matrix = correlation_data.corr()

    fig = px.imshow(
        correlation_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        template="plotly_dark",
        title="Correlation Between Medical Features"
    )

    fig.update_layout(
        paper_bgcolor="#0E1117",
        plot_bgcolor="#1B2330",
        font=dict(color="#F5F7FA"),
        height=650
    )

    st.plotly_chart(fig, width="stretch")

    # =====================================
    # AGE VS HEART DISEASE
    # =====================================

    st.markdown("---")
    st.subheader("👥 Age vs Heart Disease")

    df["Heart Disease Status"] = df["target"].map({
        0: "No Heart Disease",
        1: "Heart Disease"
    })

    fig = px.histogram(
        df,
        x="age",
        color="Heart Disease Status",
        nbins=15,
        barmode="stack",
        color_discrete_map={
            "No Heart Disease": "#00D4AA",
            "Heart Disease": "#E76F51"
        },
        template="plotly_dark",
        title="Age Distribution by Heart Disease Status",
        labels={
            "age": "Age (years)",
            "count": "Number of Patients"
        }
    )

    fig.update_layout(
        paper_bgcolor="#0E1117",
        plot_bgcolor="#1B2330",
        font=dict(color="#F5F7FA"),
        height=450,
        legend_title_text="Patient Status"
    )

    fig.update_yaxes(title_text="Number of Patients")

    st.plotly_chart(fig, width="stretch")

    # =====================================
    # CHOLESTEROL VS HEART DISEASE
    # =====================================

    st.markdown("---")
    st.subheader("🧪 Cholesterol vs Heart Disease")

    fig = px.box(
        df,
        x="Heart Disease Status",
        y="chol",
        color="Heart Disease Status",
        color_discrete_map={
            "No Heart Disease": "#00D4AA",
            "Heart Disease": "#E76F51"
        },
        points="all",
        template="plotly_dark",
        title="Cholesterol Comparison",
        labels={
            "chol": "Cholesterol (mg/dl)",
            "Heart Disease Status": "Patient Status"
        }
    )

    fig.update_layout(
        paper_bgcolor="#0E1117",
        plot_bgcolor="#1B2330",
        font=dict(color="#F5F7FA"),
        height=450,
        showlegend=False
    )

    st.plotly_chart(fig, width="stretch")

    # =====================================
    # STATISTICAL ANALYSIS
    # =====================================

    st.markdown("---")
    st.subheader("📋 Statistical Analysis")

    st.write(
        "Compare medical characteristics between the two patient groups."
    )

    no_disease = df[df["target"] == 0]
    disease = df[df["target"] == 1]

    selected_columns = [
        "age",
        "trestbps",
        "chol",
        "thalach",
        "oldpeak"
    ]

    statistics = pd.DataFrame({
        "No Heart Disease - Mean":
            no_disease[selected_columns].mean(),

        "Heart Disease - Mean":
            disease[selected_columns].mean(),

        "No Heart Disease - Median":
            no_disease[selected_columns].median(),

        "Heart Disease - Median":
            disease[selected_columns].median(),

        "No Heart Disease - Std":
            no_disease[selected_columns].std(),

        "Heart Disease - Std":
            disease[selected_columns].std()
    })

    st.dataframe(
        statistics.round(2),
        width="stretch"
    )

    # =====================================
    # DOWNLOAD STATISTICS
    # =====================================

    csv_data = statistics.round(2).to_csv()

    st.download_button(
        label="📥 Download Statistical Analysis",
        data=csv_data,
        file_name="cardiopredict_analysis.csv",
        mime="text/csv",
        width="stretch"
    )

    # =====================================
    # DATASET PREVIEW
    # =====================================

    st.markdown("---")
    st.subheader("🗂️ Dataset Preview")

    st.caption("First 10 rows of the original UCI Heart Disease dataset.")

    st.dataframe(
        df.head(10),
        width="stretch"
    )


# =====================================
# ABOUT
# =====================================


elif page == "About":

    st.title("ℹ️ About CardioPredict")

    st.write(
        "Learn more about the project, its objectives, "
        "technologies and machine learning model."
    )

    st.markdown("---")

    # Project Overview

    st.subheader("🎯 Project Overview")

    st.write(
        """
        CardioPredict is a machine learning application
        designed to estimate the likelihood of heart disease
        based on medical patient information.

        The application uses a trained Machine Learning model
        to analyze medical features and generate a prediction.
        """
    )

    st.markdown("---")

    # Project Objectives

    st.subheader("🚀 Project Objectives")

    st.markdown(
        """
        - Explore and analyze a medical dataset.
        - Apply data preprocessing techniques.
        - Train a Machine Learning classification model.
        - Predict the likelihood of heart disease.
        - Present results through an interactive web application.
        """
    )

    st.markdown("---")

    # Technologies

    st.subheader("🛠️ Technology Stack")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Programming Language**")
        st.info("Python")

        st.markdown("**Machine Learning**")
        st.info("Scikit-learn")

        st.markdown("**Data Processing**")
        st.info("Pandas, NumPy")

    with col2:
        st.markdown("**Web Application**")
        st.info("Streamlit")

        st.markdown("**Data Visualization**")
        st.info("Plotly")

        st.markdown("**Model Storage**")
        st.info("Joblib")

    st.markdown("---")

    # Machine Learning Model

    st.subheader("🤖 Machine Learning Model")

    st.write(
        """
        CardioPredict uses Logistic Regression, a supervised
        Machine Learning algorithm designed for classification.

        The model was trained using the UCI Heart Disease dataset.
        """
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Model", "Logistic Regression")

    with col2:
        st.metric("Test Accuracy", "86.89%")

    st.markdown("---")

    # Disclaimer

    st.subheader("⚠️ Medical Disclaimer")

    st.warning(
        """
        CardioPredict is an educational academic project.
        Its predictions are not medical diagnoses and must
        not replace professional medical advice.
        """
    )

    st.markdown("---")

    st.caption(
        "CardioPredict | Academic Machine Learning Project | 2026"
    )
