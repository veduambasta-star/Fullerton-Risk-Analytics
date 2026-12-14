
import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------
st.set_page_config(
    page_title="Fullerton Risk Analytics",
    page_icon="🏦",
    layout="wide"
)

# -----------------------------------
# LOAD MODEL
# -----------------------------------

from catboost import CatBoostClassifier, Pool

@st.cache_resource
def load_model():
    calibrated_model = joblib.load("catboost_calibrated.joblib")

    base_model = CatBoostClassifier()
    base_model.load_model("catboost_model.cbm")

    return calibrated_model, base_model

model, shap_model = load_model()

categorical_features = [
    "initial_rating",
    "sector",
    "loan_type",
    "collateral"
]


THRESHOLD = 0.3261

# -----------------------------------
# HEADER
# -----------------------------------
st.title("🏦 Fullerton Risk Analytics")
st.subheader("AI-Powered Corporate Credit Risk Assessment")

st.info(
    "Research demonstration using a synthetic lending dataset. "
    "Predictions are experimental and are not actual lending decisions."
)

# -----------------------------------
# SIDEBAR
# -----------------------------------
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Loan Default Prediction",
        "Model Information",
        "About Project"
    ]
)

# -----------------------------------
# LOAN PREDICTION
# -----------------------------------
if page == "Loan Default Prediction":

    st.header("Borrower Risk Assessment")

    with st.form("loan_form"):

        col1, col2 = st.columns(2)

        with col1:
            credit_score = st.number_input(
                "Credit Score", 300, 850, 700
            )

            coupon_rate = st.number_input(
                "Coupon Rate (%)", 0.0, 30.0, 8.0
            )

            leverage = st.number_input(
                "Leverage", 0.0, 20.0, 2.0
            )

            interest_coverage = st.number_input(
                "Interest Coverage", 0.0, 30.0, 3.0
            )

            debt_to_equity = st.number_input(
                "Debt-to-Equity", 0.0, 20.0, 1.5
            )

            maturity_months = st.selectbox(
                "Loan Maturity (Months)",
                [12, 24, 36, 48, 60, 84, 120]
            )

        with col2:
            origination_year = st.selectbox(
                "Origination Year",
                list(range(2015, 2024))
            )

            initial_rating = st.selectbox(
                "Initial Credit Rating",
                ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]
            )

            sector = st.selectbox(
                "Business Sector",
                [
                    "Consumer", "Energy", "Financials",
                    "Healthcare", "Industrials",
                    "Real_Estate", "Retail", "Technology",
                    "Telecom", "Utilities"
                ]
            )

            loan_type = st.selectbox(
                "Loan Type",
                ["bond", "lease", "mortgage",
                 "revolving", "term_loan"]
            )

            collateral = st.selectbox(
                "Collateral Type",
                ["partially_secured", "secured", "unsecured"]
            )

        submitted = st.form_submit_button(
            "Predict Default Risk",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "credit_score": credit_score,
            "coupon_rate": coupon_rate,
            "leverage": leverage,
            "interest_coverage": interest_coverage,
            "debt_to_equity": debt_to_equity,
            "maturity_months": maturity_months,
            "origination_year": origination_year,
            "initial_rating": initial_rating,
            "sector": sector,
            "loan_type": loan_type,
            "collateral": collateral
        }])

        try:
            probability = model.predict_proba(input_data)[0][1]
            prediction = int(probability >= THRESHOLD)

            st.divider()
            st.header("Prediction Results")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Default Probability",
                    f"{probability:.2%}"
                )

            with col2:
                st.metric(
                    "Classification Threshold",
                    f"{THRESHOLD:.2%}"
                )

            if prediction == 1:
                st.error("Higher Predicted Default Risk")
            else:
                st.success("Lower Predicted Default Risk")

            st.progress(float(probability))

            st.caption(
                "This probability is a model output, not a "
                "validated real-world probability of default."
            )

            st.subheader("Borrower Information")
            st.dataframe(input_data, use_container_width=True)

            # SHAP EXPLANATION
            st.subheader("Model Explanation")

            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(input_data)

                if isinstance(shap_values, list):
                    shap_values = shap_values[1]

                fig, ax = plt.subplots(figsize=(9, 4))

                shap.summary_plot(
                    shap_values,
                    input_data,
                    plot_type="bar",
                    show=False
                )

                st.pyplot(plt.gcf())
                plt.close()

            except Exception as shap_error:
                st.warning(
                    f"SHAP explanation unavailable: {shap_error}"
                )

        except Exception as error:
            st.error(f"Prediction error: {error}")

# -----------------------------------
# MODEL INFORMATION
# -----------------------------------
elif page == "Model Information":

    st.header("Model Performance")

    results = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Random Forest",
            "CatBoost",
            "LightGBM"
        ],
        "Accuracy": [0.6816, 0.8652, 0.8820, 0.8323],
        "Precision": [0.1747, 0.3377, 0.3632, 0.2925],
        "Recall": [0.8079, 0.7247, 0.6445, 0.7829],
        "F1 Score": [0.2873, 0.4607, 0.4646, 0.4258],
        "ROC-AUC": [0.8214, 0.8605, 0.8575, 0.8512],
        "Brier Score": [0.1296, 0.0798, 0.0825, 0.0802]
    })

    st.dataframe(
        results.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}",
            "ROC-AUC": "{:.4f}",
            "Brier Score": "{:.4f}"
        }),
        use_container_width=True
    )

    st.caption(
        "Results are from the chronological test period, "
        "2021–2023, using synthetic data."
    )

# -----------------------------------
# ABOUT PROJECT
# -----------------------------------
elif page == "About Project":

    st.header("About the Project")

    st.write("""
    This project explores the application of machine learning
    in corporate credit-risk management.

    Four algorithms were evaluated:

    - Logistic Regression
    - Random Forest
    - CatBoost
    - LightGBM

    The project uses synthetic corporate lending data covering
    2015–2024.

    CatBoost was selected as the leading classification candidate
    based on its F1-score and Average Precision.
    """)

    st.warning(
        "This is an academic research prototype. "
        "It is not a production-ready credit underwriting system."
    )

st.sidebar.divider()
st.sidebar.caption("Fullerton Risk Analytics | Academic Project")

# -----------------------------------
# SHAP EXPLANATION
# -----------------------------------

st.subheader("Why did the model make this prediction?")

try:
    # Prepare CatBoost input
    shap_input = input_data.copy()

    for col in categorical_features:
        shap_input[col] = shap_input[col].astype(str)

    # Create CatBoost Pool
    shap_pool = Pool(
        data=shap_input,
        cat_features=categorical_features
    )

    # Calculate SHAP contributions
    shap_matrix = shap_model.get_feature_importance(
        data=shap_pool,
        type="ShapValues"
    )

    # Extract feature contributions
    shap_row = shap_matrix[0, :-1]
    base_value = shap_matrix[0, -1]

    # Create SHAP explanation
    explanation = shap.Explanation(
        values=shap_row,
        base_values=base_value,
        data=shap_input.iloc[0].values,
        feature_names=shap_input.columns.tolist()
    )

    # Display waterfall plot
    fig, ax = plt.subplots(figsize=(10, 6))

    shap.plots.waterfall(
        explanation,
        max_display=11,
        show=False
    )

    st.pyplot(plt.gcf(), clear_figure=True)
    plt.close("all")

    st.caption(
        "SHAP values explain the underlying CatBoost model output. "
        "They are not direct percentage-point changes in the "
        "calibrated default probability."
    )

except Exception as e:
    st.error(f"SHAP explanation error: {str(e)}")
