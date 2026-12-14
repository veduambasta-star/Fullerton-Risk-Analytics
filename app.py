
import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import math

from catboost import CatBoostClassifier, Pool


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Fullerton Risk Analytics",
    page_icon="🏦",
    layout="wide"
)


# =====================================================
# 2. LOAD MODELS
# =====================================================

@st.cache_resource
def load_model():

    # Load calibrated CatBoost model
    calibrated_model = joblib.load(
        "catboost_calibrated.joblib"
    )

    # Load original CatBoost model for SHAP
    base_model = CatBoostClassifier()

    base_model.load_model(
        "catboost_model.cbm"
    )

    return calibrated_model, base_model


model, shap_model = load_model()


# Categorical features
categorical_features = [
    "initial_rating",
    "sector",
    "loan_type",
    "collateral"
]


# Classification threshold selected during validation
THRESHOLD = 0.3261


# =====================================================
# 3. HEADER
# =====================================================

st.title("🏦 Fullerton Risk Analytics")

st.subheader(
    "AI-Powered Corporate Credit Risk Assessment"
)

st.info(
    "Research demonstration using a synthetic lending "
    "dataset. Predictions are experimental and are not "
    "actual lending decisions."
)


# =====================================================
# 4. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Loan Default Prediction",
        "Model Information",
        "About Project"
    ]
)


# =====================================================
# 5. LOAN DEFAULT PREDICTION
# =====================================================

if page == "Loan Default Prediction":

    st.header("Borrower Risk Assessment")

    with st.form("loan_form"):

        col1, col2 = st.columns(2)

        # ---------------------------------------------
        # NUMERIC INPUTS
        # ---------------------------------------------

        with col1:

            credit_score = st.number_input(
                "Credit Score",
                min_value=300,
                max_value=850,
                value=700
            )

            coupon_rate = st.number_input(
                "Coupon Rate (%)",
                min_value=0.0,
                max_value=30.0,
                value=8.0
            )

            leverage = st.number_input(
                "Leverage",
                min_value=0.0,
                max_value=20.0,
                value=2.0
            )

            interest_coverage = st.number_input(
                "Interest Coverage",
                min_value=0.0,
                max_value=30.0,
                value=3.0
            )

            debt_to_equity = st.number_input(
                "Debt-to-Equity",
                min_value=0.0,
                max_value=20.0,
                value=1.5
            )

            maturity_months = st.selectbox(
                "Loan Maturity (Months)",
                [12, 24, 36, 48, 60, 84, 120]
            )

        # ---------------------------------------------
        # CATEGORICAL INPUTS
        # ---------------------------------------------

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
                    "Consumer",
                    "Energy",
                    "Financials",
                    "Healthcare",
                    "Industrials",
                    "Real_Estate",
                    "Retail",
                    "Technology",
                    "Telecom",
                    "Utilities"
                ]
            )

            loan_type = st.selectbox(
                "Loan Type",
                [
                    "bond",
                    "lease",
                    "mortgage",
                    "revolving",
                    "term_loan"
                ]
            )

            collateral = st.selectbox(
                "Collateral Type",
                [
                    "partially_secured",
                    "secured",
                    "unsecured"
                ]
            )

        submitted = st.form_submit_button(
            "Predict Default Risk",
            use_container_width=True
        )


    # =================================================
    # 6. PREDICTION
    # =================================================

    if submitted:

        # Create borrower input DataFrame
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

        # Ensure categorical inputs are strings
        for col in categorical_features:
            input_data[col] = input_data[col].astype(str)


        try:

            # -----------------------------------------
            # CALCULATE BASE MODEL PROBABILITY
            # -----------------------------------------

            base_probability = float(
                shap_model.predict_proba(
                    input_data
                )[0][1]
            )


            # -----------------------------------------
            # CALCULATE CALIBRATED PROBABILITY
            # -----------------------------------------

            calibrated_probability = float(
                model.predict_proba(
                    input_data
                )[0][1]
            )


            # Validate probability
            if not math.isfinite(calibrated_probability):
                raise ValueError(
                    "The calibrated model returned an invalid probability."
                )

            if not 0 <= calibrated_probability <= 1:
                raise ValueError(
                    "The calibrated probability is outside the valid range."
                )


            # Use calibrated probability for classification
            prediction = int(
                calibrated_probability >= THRESHOLD
            )


            # =================================================
            # 7. DISPLAY PREDICTION RESULTS
            # =================================================

            st.divider()

            st.header("Prediction Results")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Predicted Default Probability",
                    f"{calibrated_probability * 100:.6f}%"
                )

            with col2:

                st.metric(
                    "Classification Threshold",
                    f"{THRESHOLD * 100:.2f}%"
                )


            # Risk classification
            if prediction == 1:

                st.error(
                    "Higher Predicted Default Risk"
                )

            else:

                st.success(
                    "Lower Predicted Default Risk"
                )


            # Probability progress bar
            st.progress(
                calibrated_probability
            )


            st.caption(
                "The displayed probability is produced by "
                "the calibrated CatBoost model. It is an "
                "experimental model output, not a validated "
                "real-world probability of default."
            )


            # -----------------------------------------
            # TECHNICAL DIAGNOSTICS
            # -----------------------------------------

            with st.expander(
                "View Technical Probability Diagnostics"
            ):

                st.write(
                    "**Base CatBoost Probability:**",
                    f"{base_probability:.10f}"
                )

                st.write(
                    "**Calibrated Probability:**",
                    f"{calibrated_probability:.10f}"
                )

                st.write(
                    "**Classification Threshold:**",
                    f"{THRESHOLD:.4f}"
                )

                st.write(
                    "**Predicted Class:**",
                    prediction
                )


            # -----------------------------------------
            # BORROWER INFORMATION
            # -----------------------------------------

            st.subheader("Borrower Information")

            st.dataframe(
                input_data,
                use_container_width=True
            )


        except Exception as e:

            st.error(
                f"Prediction Error: {str(e)}"
            )


        # =================================================
        # 8. SHAP EXPLANATION
        # =================================================

        st.divider()

        st.subheader(
            "Why did the model make this prediction?"
        )

        try:

            # Prepare CatBoost Pool
            shap_pool = Pool(
                data=input_data,
                cat_features=categorical_features
            )


            # Calculate SHAP values
            shap_matrix = shap_model.get_feature_importance(
                data=shap_pool,
                type="ShapValues"
            )


            # Extract feature contributions
            shap_values = shap_matrix[0, :-1]

            base_value = shap_matrix[0, -1]


            # Create SHAP explanation
            explanation = shap.Explanation(

                values=shap_values,

                base_values=base_value,

                data=input_data.iloc[0].values,

                feature_names=input_data.columns.tolist()

            )


            # Display waterfall chart
            plt.close("all")

            shap.plots.waterfall(
                explanation,
                max_display=11,
                show=False
            )

            fig = plt.gcf()

            fig.set_size_inches(11, 6)

            st.pyplot(
                fig,
                clear_figure=True
            )

            plt.close("all")


            st.caption(
                "SHAP values explain the contribution of "
                "each borrower feature to the underlying "
                "CatBoost model's raw output. They are not "
                "direct percentage-point changes in the "
                "calibrated default probability."
            )


        except Exception as e:

            st.error(
                f"SHAP Explanation Error: {str(e)}"
            )


# =====================================================
# 9. MODEL INFORMATION
# =====================================================

elif page == "Model Information":

    st.header("Model Performance")

    results = pd.DataFrame({

        "Model": [
            "Logistic Regression",
            "Random Forest",
            "CatBoost",
            "LightGBM"
        ],

        "Accuracy": [
            0.6816,
            0.8652,
            0.8820,
            0.8323
        ],

        "Precision": [
            0.1747,
            0.3377,
            0.3632,
            0.2925
        ],

        "Recall": [
            0.8079,
            0.7247,
            0.6445,
            0.7829
        ],

        "F1 Score": [
            0.2873,
            0.4607,
            0.4646,
            0.4258
        ],

        "ROC-AUC": [
            0.8214,
            0.8605,
            0.8575,
            0.8512
        ],

        "Average Precision": [
            0.3507,
            0.4129,
            0.4270,
            0.3956
        ],

        "Brier Score": [
            0.1296,
            0.0798,
            0.0825,
            0.0802
        ]

    })


    st.dataframe(

        results.style.format({

            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}",
            "ROC-AUC": "{:.4f}",
            "Average Precision": "{:.4f}",
            "Brier Score": "{:.4f}"

        }),

        use_container_width=True

    )


    st.caption(
        "Results are from the chronological test period, "
        "2021–2023, using synthetic data."
    )


    st.info(
        "CatBoost achieved the highest F1 score and "
        "Average Precision. Random Forest achieved the "
        "highest ROC-AUC and lowest Brier score."
    )


# =====================================================
# 10. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.header("About the Project")

    st.write("""

    This project explores the application of machine
    learning in corporate credit-risk management.

    **Four algorithms were evaluated:**

    - Logistic Regression
    - Random Forest
    - CatBoost
    - LightGBM

    The project uses synthetic corporate lending data
    covering 2015–2024.

    CatBoost was selected as the leading classification
    candidate based on its F1 score and Average Precision.

    **Project workflow:**

    1. Data collection and validation
    2. Exploratory data analysis
    3. Feature engineering and leakage controls
    4. Chronological model training
    5. Model comparison and evaluation
    6. Probability calibration
    7. SHAP explainability
    8. Streamlit deployment

    """)


    st.warning(
        "This is an academic research prototype. "
        "It is not a production-ready credit underwriting system."
    )


# =====================================================
# 11. SIDEBAR FOOTER
# =====================================================

st.sidebar.divider()

st.sidebar.caption(
    "Fullerton Risk Analytics | Academic Project"
)
