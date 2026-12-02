
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import datetime
import joblib
import pandas as pd
import streamlit as st

# =========================================================
# CREDITLENS | CREDIT RISK ASSESSMENT
# =========================================================

st.set_page_config(
    page_title="CreditLens | Credit Risk Assessment",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "credit_risk_model.pkl"

FEATURES = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

# =========================================================
# CUSTOM STYLING
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: #0a1020;
        color: #e8eef9;
    }

    [data-testid="stSidebar"] {
        background: #101a2c;
        border-right: 1px solid #263650;
    }

    [data-testid="stHeader"] {
        background: rgba(10,16,32,.92);
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        color: #f4f7ff;
    }

    .hero {
        padding: 28px 30px;
        border: 1px solid #2b4161;
        border-radius: 20px;
        background:
            radial-gradient(circle at 85% 20%, #294b7c 0%, transparent 32%),
            linear-gradient(120deg, #14243d, #172b48 60%, #111e34);
        margin-bottom: 22px;
    }

    .eyebrow {
        color: #8fb5ff;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.7px;
    }

    .hero-title {
        font-family: 'Manrope', sans-serif;
        font-size: 31px;
        font-weight: 800;
        margin: 7px 0 5px;
        color: #ffffff;
    }

    .hero-sub {
        color: #b5c4da;
        font-size: 14px;
    }

    .section-label {
        color: #8fb5ff;
        font-weight: 800;
        font-size: 12px;
        letter-spacing: 1px;
        margin: 10px 0 5px;
    }

    .panel {
        background: #111d30;
        border: 1px solid #263854;
        border-radius: 16px;
        padding: 18px 20px;
    }

    .panel-label {
        color: #93a8c7;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.1px;
    }

    .big-number {
        color: #f5f8ff;
        font: 800 26px 'Manrope', sans-serif;
        margin-top: 6px;
    }

    .muted {
        color: #91a3bf;
        font-size: 12px;
    }

    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button {
        background: linear-gradient(90deg, #3978f6, #5b8cff);
        color: white;
        border: 0;
        border-radius: 10px;
        font-weight: 700;
        min-height: 45px;
    }

    div.stButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button:hover {
        background: #2865df;
        border: 0;
    }

    [data-testid="stMetric"] {
        background: #111d30;
        padding: 13px;
        border: 1px solid #263854;
        border-radius: 12px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        background: #111d30;
        border-radius: 9px 9px 0 0;
        padding: 10px 17px;
    }

    hr {
        border-color: #263854;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# MODEL LOADING AND VALIDATION
# =========================================================

@st.cache_resource
def load_model(model_path: str):
    path = Path(model_path)

    if not path.exists():
        return None

    return joblib.load(path)


try:
    model = load_model(str(MODEL_PATH))
    model_error = None

except Exception as exc:
    model = None
    model_error = str(exc)


# =========================================================
# SESSION STATE
# =========================================================

if "assessment_history" not in st.session_state:
    st.session_state.assessment_history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def make_prediction(model_obj, applicant: pd.DataFrame, threshold: float):

    if not hasattr(model_obj, "predict_proba"):
        raise ValueError(
            "The saved model does not support predict_proba()."
        )

    expected = list(
        getattr(model_obj, "feature_names_in_", FEATURES)
    )

    missing = [
        feature for feature in expected
        if feature not in applicant.columns
    ]

    if missing:
        raise ValueError(
            f"Missing model input features: {missing}"
        )

    applicant = applicant[expected]

    probabilities = model_obj.predict_proba(applicant)[0]

    classes = list(model_obj.classes_)

    if 1 not in classes:
        raise ValueError(
            f"Class 1 was not found in model classes: {classes}"
        )

    default_probability = float(
        probabilities[classes.index(1)]
    )

    predicted_class = int(
        default_probability >= threshold
    )

    return predicted_class, default_probability


def add_to_history(
    profile,
    predicted_class,
    probability,
    threshold
):

    record = {
        "Assessment time": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "Age": int(profile["person_age"]),
        "Annual income (USD)": int(profile["person_income"]),
        "Loan amount (USD)": int(profile["loan_amnt"]),
        "Loan purpose": profile["loan_intent"],
        "Default probability": float(probability),
        "Predicted class": int(predicted_class),
        "Threshold": float(threshold),
    }

    st.session_state.assessment_history.insert(
        0, record
    )

    st.session_state.last_result = record


def apply_profile(profile):

    for key, value in profile.items():

        st.session_state[f"field_{key}"] = value


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 💳 CreditLens")

    st.caption(
        "Machine-learning credit assessment"
    )

    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "New assessment",
            "Assessment history",
            "About the model"
        ],
    )

    st.divider()

    st.markdown("**Model status**")

    if model is None:

        st.error("Model unavailable")

        if model_error:
            st.caption(model_error)
        else:
            st.caption(
                "Place credit_risk_model.pkl beside app.py."
            )

    else:

        st.success("Model loaded successfully")

    st.caption(
        "Artifact: credit_risk_model.pkl"
    )

    st.divider()

    st.caption(
        "Educational decision-support prototype. "
        "Not a lending approval system."
    )


# =========================================================
# MAIN HEADER
# =========================================================

st.html(
    """
    <div class="hero">
        <div class="eyebrow">
            CREDIT INTELLIGENCE WORKSPACE
        </div>

        <div class="hero-title">
            Credit Risk Assessment
        </div>

        <div class="hero-sub">
            Assess applicant information, estimate default
            probability, and explore your model's predictions.
        </div>
    </div>
    """
)


if model is None:

    st.error(
        "The model could not be loaded. Make sure "
        "credit_risk_model.pkl is in the same folder as app.py."
    )

    st.stop()


model_features = list(
    getattr(model, "feature_names_in_", FEATURES)
)

if model_features != FEATURES:

    st.warning(
        "The saved model's feature order/schema differs "
        "from this app's expected schema. Verify the "
        "training columns before predicting."
    )


# =========================================================
# PAGE 1: NEW ASSESSMENT
# =========================================================

if page == "New assessment":

    assess_tab, guide_tab = st.tabs(
        [
            "✦ Applicant assessment",
            "ⓘ Input guide"
        ]
    )

    with assess_tab:

        st.markdown("### Applicant profile")

        st.caption(
            "Enter applicant details or load an illustrative sample profile."
        )

        # -----------------------------------------
        # SAMPLE PROFILES
        # -----------------------------------------

        presets = {

            "Balanced profile": {
                "age": 29,
                "income": 65000,
                "employment": 5.0,
                "amount": 9000,
                "rate": 10.5,
                "intent": "PERSONAL",
                "grade": "B",
                "home": "RENT",
                "default": "N",
                "history": 7,
            },

            "Higher loan burden": {
                "age": 24,
                "income": 28000,
                "employment": 1.0,
                "amount": 18000,
                "rate": 16.5,
                "intent": "DEBTCONSOLIDATION",
                "grade": "E",
                "home": "RENT",
                "default": "Y",
                "history": 3,
            },

            "Established profile": {
                "age": 42,
                "income": 110000,
                "employment": 12.0,
                "amount": 12000,
                "rate": 8.5,
                "intent": "HOMEIMPROVEMENT",
                "grade": "A",
                "home": "MORTGAGE",
                "default": "N",
                "history": 18,
            },
        }

        sample_cols = st.columns(3)

        for col, (label, profile) in zip(
            sample_cols,
            presets.items()
        ):

            with col:

                if st.button(
                    f"↳ {label}",
                    use_container_width=True
                ):

                    apply_profile(profile)

                    st.rerun()

        st.divider()

        # -----------------------------------------
        # PERSONAL INFORMATION
        # -----------------------------------------

        st.markdown(
            '<div class="section-label">'
            '01 / PERSONAL & EMPLOYMENT</div>',
            unsafe_allow_html=True,
        )

        p1, p2, p3 = st.columns(3)

        with p1:

            age = st.number_input(
                "Applicant age",
                min_value=18,
                max_value=100,
                value=28,
                step=1,
                key="field_age",
            )

        with p2:

            income = st.number_input(
                "Annual income (USD)",
                min_value=1,
                max_value=10_000_000,
                value=60000,
                step=1000,
                key="field_income",
            )

        with p3:

            employment = st.number_input(
                "Employment length (years)",
                min_value=0.0,
                max_value=60.0,
                value=4.0,
                step=0.5,
                key="field_employment",
            )

        # -----------------------------------------
        # LOAN INFORMATION
        # -----------------------------------------

        st.markdown(
            '<div class="section-label">'
            '02 / LOAN INFORMATION</div>',
            unsafe_allow_html=True,
        )

        l1, l2, l3 = st.columns(3)

        with l1:

            loan_amount = st.number_input(
                "Loan amount (USD)",
                min_value=1,
                max_value=1_000_000,
                value=10000,
                step=500,
                key="field_amount",
            )

        with l2:

            interest_rate = st.number_input(
                "Interest rate (%)",
                min_value=0.0,
                max_value=50.0,
                value=11.0,
                step=0.1,
                key="field_rate",
            )

        with l3:

            loan_intent = st.selectbox(
                "Loan purpose",
                [
                    "PERSONAL",
                    "EDUCATION",
                    "MEDICAL",
                    "VENTURE",
                    "HOMEIMPROVEMENT",
                    "DEBTCONSOLIDATION",
                ],
                key="field_intent",
            )

        q1, q2, q3 = st.columns(3)

        with q1:

            loan_grade = st.selectbox(
                "Loan grade",
                ["A", "B", "C", "D", "E", "F", "G"],
                key="field_grade",
            )

        with q2:

            home_ownership = st.selectbox(
                "Home ownership",
                [
                    "RENT",
                    "MORTGAGE",
                    "OWN",
                    "OTHER"
                ],
                key="field_home",
            )

        with q3:

            previous_default = st.selectbox(
                "Previous default on file?",
                ["N", "Y"],
                key="field_default",
            )

        # -----------------------------------------
        # CREDIT HISTORY
        # -----------------------------------------

        st.markdown(
            '<div class="section-label">'
            '03 / CREDIT HISTORY & MODEL THRESHOLD</div>',
            unsafe_allow_html=True,
        )

        h1, h2 = st.columns(2)

        with h1:

            credit_history = st.number_input(
                "Credit history length (years)",
                min_value=0,
                max_value=60,
                value=5,
                step=1,
                key="field_history",
            )

        with h2:

            threshold = st.slider(
                "Default classification threshold",
                min_value=0.05,
                max_value=0.95,
                value=0.50,
                step=0.01,
                help=(
                    "This changes the class decision cutoff, "
                    "not the model's predicted probability."
                ),
            )

        # -----------------------------------------
        # LIVE LOAN-TO-INCOME RATIO
        # -----------------------------------------

        ratio = float(loan_amount) / float(income)

        st.html(
            f"""
            <div class="panel">
                <div class="panel-label">
                    LIVE LOAN-TO-INCOME RATIO
                </div>

                <div class="big-number">
                    {ratio:.3f}
                </div>

                <div class="muted">
                    Loan amount divided by annual income.
                    This value refreshes when applicant inputs change.
                </div>
            </div>
            """
        )

        loan_percent_income = st.number_input(
            "Loan-to-income ratio sent to model",
            min_value=0.0,
            max_value=5.0,
            value=float(round(ratio, 3)),
            step=0.01,
            format="%.3f",
            help=(
                "Pre-filled using loan amount divided by annual income. "
                "Adjust only if matching a source record."
            ),
        )

        st.caption(
            "The model uses the value above as loan_percent_income. "
            "The app does not silently alter or normalize your input."
        )

        # -----------------------------------------
        # RUN PREDICTION
        # -----------------------------------------

        if st.button(
            "⚡ Run credit risk assessment",
            type="primary",
            use_container_width=True,
        ):

            applicant = pd.DataFrame(
                [{
                    "person_age": int(age),
                    "person_income": int(income),
                    "person_home_ownership": home_ownership,
                    "person_emp_length": float(employment),
                    "loan_intent": loan_intent,
                    "loan_grade": loan_grade,
                    "loan_amnt": int(loan_amount),
                    "loan_int_rate": float(interest_rate),
                    "loan_percent_income": float(
                        loan_percent_income
                    ),
                    "cb_person_default_on_file": previous_default,
                    "cb_person_cred_hist_length": int(
                        credit_history
                    ),
                }],
                columns=FEATURES,
            )

            try:

                predicted_class, default_probability = (
                    make_prediction(
                        model,
                        applicant,
                        threshold,
                    )
                )

                add_to_history(
                    applicant.iloc[0].to_dict(),
                    predicted_class,
                    default_probability,
                    threshold,
                )

                st.success("Assessment completed.")

            except Exception as exc:

                st.error(
                    f"Prediction failed: {exc}"
                )

        # -----------------------------------------
        # DISPLAY PREDICTION RESULT
        # -----------------------------------------

        result = st.session_state.last_result

        if result:

            st.divider()

            st.markdown("### Latest assessment")

            left, right = st.columns([1.15, 1])

            with left:

                if result["Predicted class"] == 1:

                    st.error(
                        "**Model output: Class 1 — Default predicted**\n\n"
                        "The estimated default probability is at or "
                        "above the selected threshold."
                    )

                else:

                    st.success(
                        "**Model output: Class 0 — Non-default predicted**\n\n"
                        "The estimated default probability is below "
                        "the selected threshold."
                    )

            with right:

                st.metric(
                    "Estimated default probability",
                    f'{result["Default probability"]:.1%}',
                )

                st.progress(
                    min(
                        max(
                            result["Default probability"],
                            0.0
                        ),
                        1.0
                    )
                )

                st.caption(
                    f'Threshold used: {result["Threshold"]:.0%}'
                )

            st.caption(
                "Class mapping: 1 = default, 0 = non-default, "
                "according to the notebook's loan_status target."
            )

            with st.expander(
                "View saved assessment details"
            ):

                st.json(result)

            if st.button("Clear latest result"):

                st.session_state.last_result = None

                st.rerun()

    # -----------------------------------------
    # INPUT GUIDE
    # -----------------------------------------

    with guide_tab:

        st.markdown("### Input guide")

        st.markdown(
            """
            - **Personal & employment:** age, annual income, and employment length.
            - **Loan information:** requested amount, interest rate, loan purpose,
              loan grade, and home ownership.
            - **Credit history:** previous default indicator and credit-history length.
            - **Loan-to-income ratio:** loan amount divided by annual income.
            - **Threshold:** probability cutoff used to convert class-1 probability
              into class 0 or class 1.
            """
        )

        st.info(
            "The notebook defines loan_status as the target. "
            "Class 1 represents an applicant who defaulted."
        )

        st.warning(
            "This application is an educational ML demonstration. "
            "It should not be used as the sole basis for real lending decisions."
        )


# =========================================================
# PAGE 2: ASSESSMENT HISTORY
# =========================================================

elif page == "Assessment history":

    st.markdown("### Assessment history")

    history = st.session_state.assessment_history

    if not history:

        st.info(
            "No assessments yet. Run an assessment to see records here."
        )

    else:

        history_df = pd.DataFrame(history)

        total = len(history_df)

        defaults = int(
            (history_df["Predicted class"] == 1).sum()
        )

        avg_probability = history_df[
            "Default probability"
        ].mean()

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Total assessments",
            total
        )

        m2.metric(
            "Class 1 predictions",
            defaults
        )

        m3.metric(
            "Average default probability",
            f"{avg_probability:.1%}"
        )

        st.markdown(
            "#### Default probability by assessment"
        )

        chart_df = history_df[
            ["Default probability"]
        ].copy()

        chart_df.index = [
            f"Case {i + 1}"
            for i in range(len(chart_df))
        ]

        st.bar_chart(
            chart_df,
            use_container_width=True
        )

        st.markdown(
            "#### Applicant assessment records"
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True,
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇ Download history as CSV",
            data=csv_data,
            file_name="credit_risk_assessment_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

        if st.button("Clear assessment history"):

            st.session_state.assessment_history = []

            st.session_state.last_result = None

            st.rerun()

    st.caption(
        "History is stored in the current Streamlit session. "
        "It will reset when the session is cleared or the app restarts."
    )


# =========================================================
# PAGE 3: ABOUT THE MODEL
# =========================================================

else:

    st.markdown("### About the model")

    st.write(
        "CreditLens loads the trained calibrated classification model "
        "from credit_risk_model.pkl."
    )

    a, b, c = st.columns(3)

    a.metric(
        "Input features",
        len(FEATURES)
    )

    b.metric(
        "Target classes",
        "0 and 1"
    )

    c.metric(
        "Probability method",
        "predict_proba()"
    )

    st.markdown(
        "#### Model input features"
    )

    feature_info = pd.DataFrame({

        "Feature": FEATURES,

        "Description": [
            "Applicant age",
            "Annual income",
            "Home ownership category",
            "Employment length",
            "Purpose of loan",
            "Loan grade",
            "Requested loan amount",
            "Loan interest rate",
            "Loan amount divided by annual income",
            "Previous default indicator",
            "Length of credit history",
        ],

        "Type": [
            "Numeric",
            "Numeric",
            "Categorical",
            "Numeric",
            "Categorical",
            "Categorical",
            "Numeric",
            "Numeric",
            "Numeric",
            "Categorical",
            "Numeric",
        ],
    })

    st.dataframe(
        feature_info,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown(
        "#### How the classification threshold works"
    )

    st.code(
        "predicted_class = int(default_probability >= threshold)",
        language="python",
    )

    st.write(
        "The threshold changes the final class decision only. "
        "It does not retrain the model or change the probability "
        "returned by predict_proba()."
    )

    st.warning(
        "The notebook's saved threshold calculation contains an "
        "incorrect F1 expression: it subtracts recall from precision "
        "instead of multiplying them. The saved threshold was also "
        "derived from the uncalibrated XGBoost model, while the exported "
        "artifact contains the calibrated model. Therefore, this app "
        "does not apply best_threshold.pkl automatically and starts "
        "with an adjustable 0.50 threshold. Recalculate and validate "
        "a threshold on the calibrated model before serious evaluation."
    )

    st.caption(
        "This is a student project / educational prototype, not a "
        "regulated credit-scoring service or a substitute for human review."
    )
