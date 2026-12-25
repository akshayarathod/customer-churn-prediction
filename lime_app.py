import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import html

from pycaret.classification import load_model
from sklearn.preprocessing import OrdinalEncoder
from lime.lime_tabular import LimeTabularExplainer

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_PATH = os.path.join(BASE_DIR, "netflix_customer_churn.csv")
MODEL_PATH = os.path.join(BASE_DIR, "netflix_clean_model")

sys.path.insert(0, BASE_DIR)

from recomendation import generate_recommendations


# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="Netflix Customer Churn Prediction",
    page_icon="🎬",
    layout="wide"
)


# --------------------------------------------------
# BACKGROUND (only background and metric cards)
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(180deg, #3A0508 0px, #141414 420px) #141414;
    background-attachment: fixed;
}
[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stMetric"] {
    background-color: #1C1C1C;
    border-left: 4px solid #E50914;
    border-radius: 10px;
    padding: 16px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MESSAGE BOX HELPER
# --------------------------------------------------

def show_message(message, message_type="info"):

    colors = {
        "success": "#22C55E",
        "warning": "#F59E0B",
        "info": "#38BDF8",
        "error": "#E50914"
    }

    border = colors.get(message_type, "#38BDF8")

    text = str(message or "")

    for symbol in ("**", "__", "`"):
        text = text.replace(symbol, "")

    text = text.strip() or "Message is not available."

    safe_text = html.escape(text).replace("\n", "<br>")

    st.markdown(
        f'<div style="background-color:#1C1C1C; color:#FFFFFF; '
        f'border-left:5px solid {border}; border-radius:8px; '
        f'padding:14px 18px; margin-bottom:12px;">{safe_text}</div>',
        unsafe_allow_html=True
    )


# --------------------------------------------------
# APP HEADER
# --------------------------------------------------

st.title("🎬 Netflix Customer Churn Prediction")
st.header("📈 LIME Explainability")

st.write(
    "Predict customer churn and understand individual "
    "predictions using LIME."
)

st.divider()


# --------------------------------------------------
# LOAD DATA AND MODEL
# --------------------------------------------------

@st.cache_resource
def load_assets():

    df = pd.read_csv(CSV_PATH)

    model = load_model(MODEL_PATH)

    X = df.drop(
        columns=[
            "customer_id",
            "watch_hours",
            "last_login_days",
            "avg_watch_time_per_day",
            "churned"
        ],
        errors="ignore"
    )

    categorical_cols = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    X_encoded = X.copy()

    if categorical_cols:
        X_encoded[categorical_cols] = encoder.fit_transform(
            X_encoded[categorical_cols]
        )

    X_encoded = X_encoded.astype(float)

    categorical_features = [
        X.columns.get_loc(col)
        for col in categorical_cols
    ]

    categorical_names = {
        X.columns.get_loc(col): [
            str(value) for value in encoder.categories_[i]
        ]
        for i, col in enumerate(categorical_cols)
    }

    model_classes = list(
        getattr(model, "classes_", [0, 1])
    )

    if len(model_classes) != 2:
        raise ValueError(
            f"Expected binary classification, got classes: {model_classes}"
        )

    churn_class_index = 1

    for i, class_value in enumerate(model_classes):

        if str(class_value).strip().lower() in [
            "1", "churn", "churned", "yes", "true"
        ]:
            churn_class_index = i
            break

    def predict_function(data):

        data = pd.DataFrame(
            data,
            columns=X.columns
        )

        for i, col in enumerate(categorical_cols):

            values = np.rint(
                data[col].to_numpy()
            ).astype(int)

            values = np.clip(
                values,
                0,
                len(encoder.categories_[i]) - 1
            )

            data[col] = [
                encoder.categories_[i][value]
                for value in values
            ]

        probabilities = model.predict_proba(data)

        if isinstance(probabilities, pd.DataFrame):
            probabilities = probabilities.to_numpy()

        probabilities = np.asarray(
            probabilities,
            dtype=float
        )

        if probabilities.ndim == 1:
            probabilities = np.column_stack(
                (1 - probabilities, probabilities)
            )

        if probabilities.shape[1] != 2:
            raise ValueError(
                "Model must return two probability columns."
            )

        return probabilities

    lime_explainer = LimeTabularExplainer(
        training_data=X_encoded.to_numpy(),
        feature_names=X.columns.tolist(),
        class_names=[
            str(value) for value in model_classes
        ],
        categorical_features=categorical_features,
        categorical_names=categorical_names,
        mode="classification",
        discretize_continuous=True,
        random_state=42
    )

    return (
        df,
        model,
        X,
        X_encoded,
        encoder,
        categorical_cols,
        lime_explainer,
        predict_function,
        model_classes,
        churn_class_index
    )


try:

    (
        df,
        model,
        X,
        X_encoded,
        encoder,
        categorical_cols,
        lime_explainer,
        predict_function,
        model_classes,
        churn_class_index
    ) = load_assets()

    show_message("✅ Model loaded successfully!", "success")

except Exception as e:

    show_message(f"Model Loading Error: {e}", "error")
    st.stop()


# --------------------------------------------------
# CUSTOMER INPUT FORM - TWO COLUMNS
# --------------------------------------------------

st.subheader("👤 Enter Customer Details")

tenure_candidates = [
    "tenure",
    "tenure_months",
    "customer_tenure"
]

tenure_column = next(
    (
        col for col in tenure_candidates
        if col in X.columns
    ),
    None
)

with st.form("customer_form"):

    customer_values = {}

    categorical_input_columns = [
        "gender",
        "subscription_type",
        "region",
        "device",
        "payment_method",
        "favorite_genre"
    ]

    numeric_input_columns = [
        "age",
        "monthly_fee",
        "number_of_profiles"
    ]

    left_col, right_col = st.columns(2)

    for i, col in enumerate(numeric_input_columns):

        if col in X.columns:

            default_value = pd.to_numeric(
                X[col],
                errors="coerce"
            ).median()

            if pd.isna(default_value):
                default_value = 0

            with (left_col if i % 2 == 0 else right_col):

                if col == "age":

                    customer_values[col] = st.number_input(
                        "Age",
                        min_value=18,
                        max_value=100,
                        value=max(18, min(100, int(default_value)))
                    )

                elif col == "monthly_fee":

                    customer_values[col] = st.number_input(
                        "Monthly Fee",
                        min_value=0.0,
                        value=max(0.0, float(default_value))
                    )

                elif col == "number_of_profiles":

                    customer_values[col] = st.number_input(
                        "Number of Profiles",
                        min_value=1,
                        max_value=10,
                        value=max(1, min(10, int(default_value)))
                    )

    for i, col in enumerate(categorical_input_columns):

        if col in X.columns:

            options = [
                str(value)
                for value in X[col].dropna().unique()
            ]

            if options:

                with (left_col if i % 2 == 0 else right_col):

                    customer_values[col] = st.selectbox(
                        col.replace("_", " ").title(),
                        options
                    )

    tenure_value = None

    if tenure_column:

        tenure_default = pd.to_numeric(
            X[tenure_column],
            errors="coerce"
        ).median()

        if pd.isna(tenure_default):
            tenure_default = 0

        with left_col:

            tenure_value = st.number_input(
                "Customer Tenure (Months)",
                min_value=0,
                value=max(0, int(tenure_default))
            )

    with left_col:

        watch_hours = st.number_input(
            "Total Watch Hours",
            min_value=0.0,
            value=20.0
        )

    with right_col:

        last_login_days = st.number_input(
            "Days Since Last Login",
            min_value=0,
            value=5
        )

    submit = st.form_submit_button(
        "🎯 Predict Churn",
        type="primary",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION AND LIME EXPLANATION
# --------------------------------------------------

if submit:

    try:

        monthly_fee = customer_values.get("monthly_fee", 0)
        age = customer_values.get("age", "N/A")
        subscription_type = customer_values.get("subscription_type", "N/A")
        region = customer_values.get("region", "N/A")
        device = customer_values.get("device", "N/A")
        payment_method = customer_values.get("payment_method", "N/A")
        number_of_profiles = customer_values.get("number_of_profiles", "N/A")

        customer_data = {}

        for col in X.columns:

            if col in customer_values:

                customer_data[col] = customer_values[col]

            elif tenure_column is not None and col == tenure_column:

                customer_data[col] = tenure_value

            elif col in categorical_cols:

                mode_values = X[col].mode()

                customer_data[col] = (
                    mode_values.iloc[0]
                    if not mode_values.empty
                    else str(
                        encoder.categories_[
                            categorical_cols.index(col)
                        ][0]
                    )
                )

            else:

                default_value = pd.to_numeric(
                    X[col],
                    errors="coerce"
                ).median()

                customer_data[col] = (
                    0 if pd.isna(default_value)
                    else default_value
                )

        new_customer = pd.DataFrame(
            [customer_data],
            columns=X.columns
        )

        # PREDICTION

        prediction_output = model.predict(new_customer)

        if isinstance(prediction_output, pd.DataFrame):

            if "prediction_label" in prediction_output.columns:
                result = prediction_output["prediction_label"].iloc[0]
            else:
                result = prediction_output.iloc[0, 0]

        else:

            result = np.asarray(
                prediction_output
            ).reshape(-1)[0]

        # CHURN PROBABILITY

        probability_output = model.predict_proba(new_customer)

        if isinstance(probability_output, pd.DataFrame):
            probability_output = probability_output.to_numpy()

        probability_output = np.asarray(
            probability_output,
            dtype=float
        )

        probability = float(
            probability_output[0][churn_class_index]
        )

        churn_label = model_classes[churn_class_index]

        is_churn = (
            str(result).strip().lower()
            == str(churn_label).strip().lower()
        )

        # DASHBOARD

        st.divider()

        st.title("📊 Customer Analytics Dashboard")

        st.caption("Netflix Customer Churn Intelligence")

        risk = (
            "High Risk" if probability >= 0.70
            else "Medium Risk" if probability >= 0.40
            else "Low Risk"
        )

        # TOP METRICS

        st.subheader("📌 Key Performance Indicators")

        c1, c2, c3 = st.columns(3)

        c1.metric("🎯 Churn Probability", f"{probability:.2%}")
        c2.metric("⚠️ Risk Level", risk)
        c3.metric("💳 Monthly Fee", f"{monthly_fee:.2f}")

        # PREDICTION STATUS

        st.subheader("🎬 Prediction Status")

        if is_churn:
            show_message("⚠️ Customer is predicted to Churn.", "error")
        else:
            show_message("✅ Customer is predicted Not to Churn.", "success")

        # RISK VISUALIZATION

        st.divider()

        st.subheader("📈 Churn Risk Visualization")

        left, right = st.columns(2)

        with left:

            fig, ax = plt.subplots(figsize=(6, 2.5))

            fig.patch.set_facecolor("#1C1C1C")
            ax.set_facecolor("#1C1C1C")

            bar_color = (
                "#E50914" if probability >= 0.70
                else "#F59E0B" if probability >= 0.40
                else "#22C55E"
            )

            ax.barh(
                ["Churn Risk"],
                [probability * 100],
                color=bar_color,
                height=0.40,
                zorder=3
            )

            ax.set_xlim(0, 100)
            ax.set_ylim(-0.5, 0.5)

            ax.set_xlabel(
                "Probability (%)",
                color="#FFFFFF"
            )

            ax.set_xticks([0, 20, 40, 60, 80, 100])

            # Turn off all gridlines (removes the line behind the label)

            ax.grid(False)

            ax.tick_params(
                colors="#FFFFFF",
                labelsize=9
            )

            for spine in ax.spines.values():
                spine.set_visible(False)

            # Percentage label

            label_x = min(probability * 100 + 2, 88)

            ax.text(
                label_x,
                0,
                f"{probability:.1%}",
                color="#FFFFFF",
                va="center",
                ha="left",
                fontweight="bold",
                fontsize=11,
                zorder=5,
                bbox={"facecolor": "#1C1C1C", "edgecolor": "none", "pad": 2}
            )

            fig.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

        with right:

            st.markdown("### Risk Assessment")

            if probability >= 0.70:

                show_message("🔴 HIGH RISK", "error")

                st.write(
                    "Customer needs immediate retention attention."
                )

            elif probability >= 0.40:

                show_message("🟠 MEDIUM RISK", "warning")

                st.write(
                    "Monitor customer engagement and subscription experience."
                )

            else:

                show_message("🟢 LOW RISK", "success")

                st.write(
                    "Continue regular customer engagement."
                )

        # CUSTOMER PROFILE

        st.divider()

        st.subheader("👤 Customer Profile")

        profile_items = [
            ("Age", age),
            ("Subscription", subscription_type),
            ("Region", region),
            ("Device", device),
            ("Payment", payment_method),
            ("Profiles", number_of_profiles),
            ("Watch Hours", watch_hours),
            ("Inactive Days", last_login_days)
        ]

        profile_cols = st.columns(4)

        for i, (label, value) in enumerate(profile_items):

            with profile_cols[i % 4]:

                st.metric(label, value)

        # LIME EXPLAINABILITY

        st.divider()

        st.header("🧠 LIME Explainability")

        encoded_customer = new_customer.copy()

        if categorical_cols:

            encoded_customer[categorical_cols] = encoder.transform(
                encoded_customer[categorical_cols]
            )

        encoded_customer = encoded_customer.astype(float)

        with st.spinner("Generating LIME explanation..."):

            explanation = lime_explainer.explain_instance(
                data_row=encoded_customer.to_numpy()[0],
                predict_fn=predict_function,
                num_features=min(9, len(X.columns)),
                labels=(churn_class_index,)
            )

        contributions = explanation.as_list(
            label=churn_class_index
        )

        st.subheader("Feature Impact Analysis")

        lime_df = pd.DataFrame(
            contributions,
            columns=["Feature", "Contribution"]
        )

        lime_df = lime_df.sort_values(
            "Contribution",
            ascending=True
        )

        fig, ax = plt.subplots(figsize=(10, 5))

        fig.patch.set_facecolor("#1C1C1C")
        ax.set_facecolor("#1C1C1C")

        bar_colors = [
            "#E50914" if value > 0
            else "#38BDF8"
            for value in lime_df["Contribution"]
        ]

        ax.barh(
            lime_df["Feature"],
            lime_df["Contribution"],
            color=bar_colors
        )

        ax.axvline(
            0,
            color="#FFFFFF",
            linewidth=0.8
        )

        ax.set_xlabel(
            "Contribution toward Churn",
            color="#FFFFFF"
        )

        ax.tick_params(
            colors="#FFFFFF",
            labelsize=9
        )

        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.grid(False)

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "🔴 Positive = pushes toward churn | "
            "🔵 Negative = pushes away from churn."
        )

        with st.expander("📋 View Detailed LIME Contributions"):

            for feature, contribution in contributions:

                st.write(
                    f"**{feature}** : {contribution:.4f}"
                )

        # RECOMMENDATIONS

        st.divider()

        st.header("💡 Customer Retention Strategy")

        if "monthly_fee" in df.columns:

            fee_values = pd.to_numeric(
                df["monthly_fee"],
                errors="coerce"
            ).dropna()

            high_fee_threshold = (
                float(fee_values.quantile(0.75))
                if not fee_values.empty
                else 0.0
            )

        else:

            high_fee_threshold = 0.0

        recommendation_customer = {
            "monthly_fee": monthly_fee,
            "subscription_type": subscription_type,
            "last_login_days": last_login_days,
            "watch_hours": watch_hours,
            "payment_method": payment_method
        }

        if tenure_column is not None:
            recommendation_customer["tenure"] = tenure_value

        recommendation_result = generate_recommendations(
            customer=recommendation_customer,
            lime_explanation=contributions,
            churn_probability=probability,
            high_fee_threshold=high_fee_threshold,
            inactive_threshold=15,
            low_watch_threshold=10
        )

        # REASONS

        st.subheader("⚠️ Identified Risk Factors")

        reasons = recommendation_result.get("reasons", [])

        if reasons:

            for reason in reasons:
                show_message(f"⚠️ {reason}", "warning")

        else:

            show_message("No specific risk factors identified.", "success")

        # ACTIONS

        st.subheader("🚀 Recommended Actions")

        actions = recommendation_result.get("recommendations", [])

        if actions:

            action_cols = st.columns(2)

            for i, action in enumerate(actions):

                with action_cols[i % 2]:
                    show_message(f"✅ {action}", "info")

        else:

            show_message("No additional actions suggested.", "info")

        # OFFERS

        st.divider()

        st.subheader("🎁 Special Retention Offers")

        offers = recommendation_result.get("offers", [])

        if offers:

            offer_cols = st.columns(2)

            for i, offer in enumerate(offers):

                with offer_cols[i % 2]:
                    show_message(f"🎉 {offer}", "success")

        else:

            show_message("No special offers suggested.", "info")

        # FINAL STATUS

        st.divider()

        show_message(
            "✅ Customer churn analysis completed successfully!",
            "success"
        )

    except Exception as e:

        show_message(f"Prediction or LIME Error: {e}", "error")
