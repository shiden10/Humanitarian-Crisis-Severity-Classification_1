
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import shap
import matplotlib.pyplot as plt
import altair as alt
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Humanitarian Crisis Severity Classification",
    page_icon="🌐",
    layout="wide"
)

# Load the trained SVM model
@st.cache_resource
def load_model():
    root = Path(__file__).resolve().parents[1]
    model_path = next(
        (root / "Machine Learning").rglob(
            "humanitarian_severity_model.pkl"
        )
    )
    return joblib.load(model_path)

model = load_model()

# Dashboard header
st.title("🌐 Humanitarian Crisis Severity Classification")
st.subheader("Machine Learning-Based Humanitarian Severity Assessment")


st.divider()

# Model performance
col1, col2, col3, col4 = st.columns(4)

col1.metric("Test Accuracy", "91.67%")
col2.metric("Macro F1 Score", "90.40%")
col3.metric("Severity Classes", "4")
col4.metric("Selected Model", "SVM")

st.divider()

st.success("SVM model loaded successfully!")


# Load training dataset
root = Path(__file__).resolve().parents[1]

train_data = pd.read_csv(
    root / "Feature Engineering" / "train_data.csv"
)

# Extract features in the correct model order
features = list(model.feature_names_in_)

# Load Explainable AI resources

xai_dir = Path(__file__).resolve().parent / "XAI"

@st.cache_data
def load_xai_data():

    permutation_df = pd.read_csv(
        xai_dir / "permutation_importance.csv"
    )

    shap_importance_df = pd.read_csv(
        xai_dir / "shap_importance.csv"
    )

    background = pd.read_csv(
        xai_dir / "shap_background.csv"
    )

    return permutation_df, shap_importance_df, background


permutation_df, shap_importance_df, background = load_xai_data()

background = background[features]

# Initialize SHAP explainer

@st.cache_resource
def load_shap_explainer():

    def predict_scores(data):

        data = pd.DataFrame(
            data,
            columns=features
        )

        return model.decision_function(data)

    return shap.KernelExplainer(
        predict_scores,
        background
    )


explainer = load_shap_explainer()

st.divider()

st.header("Humanitarian Crisis Assessment")

st.write(
    "Adjust the six humanitarian indicators "
    "to classify the severity of a crisis."
)

st.caption(
    "Inputs represent indicator scores, "
    "not raw population counts."
)

# Interactive input form
with st.form("crisis_assessment"):

    col1, col2 = st.columns(2)

    input_values = {}

    for i, feature in enumerate(features):

        column = col1 if i < 3 else col2

        with column:
            input_values[feature] = st.slider(
                label=feature,
                min_value=float(train_data[feature].min()),
                max_value=float(train_data[feature].max()),
                value=float(train_data[feature].median()),
                step=0.01,
                format="%.3f"
            )

    submitted = st.form_submit_button(
        "Analyze Crisis Severity",
        use_container_width=True,
        type="primary"
    )

# Prediction system
if submitted:

    input_df = pd.DataFrame(
        [input_values],
        columns=features
    )

    prediction = model.predict(input_df)[0]

    st.divider()

    st.header("Assessment Result")

    if prediction == "Low":
        st.success("🟢 LOW SEVERITY")

    elif prediction == "Medium":
        st.warning("🟡 MEDIUM SEVERITY")

    elif prediction == "High":
        st.error("🟠 HIGH SEVERITY")

    elif prediction == "Very High":
        st.error("🔴 VERY HIGH SEVERITY")

    st.subheader("Submitted Indicators")

    st.dataframe(
        input_df.T.rename(columns={0: "Indicator Score"})
    )

    st.subheader("Humanitarian Indicator Profile")

    chart_data = pd.DataFrame({
        "Indicator": features,
        "Score": [input_values[f] for f in features]
    })

    st.bar_chart(
        chart_data,
        x="Indicator",
        y="Score",
        horizontal=True,
        color="#0D9488"
    )
    # Local Explainable AI
    st.divider()

    st.subheader("Explainable AI - Prediction Explanation")

    st.write(
        "Understand how each humanitarian indicator "
        "contributed to the predicted severity."
    )

    with st.spinner("Generating SHAP explanation..."):

        shap_values = explainer.shap_values(input_df)

        class_index = list(model.classes_).index(prediction)

        explanation = shap.Explanation(
            values=shap_values[0, :, class_index],
            base_values=explainer.expected_value[class_index],
            data=input_df.iloc[0].values,
            feature_names=features
        )

        shap.plots.waterfall(
            explanation,
            show=False
        )

        fig = plt.gcf()

        st.pyplot(fig)

        plt.close(fig)

    st.caption(
        "Red indicates a positive contribution and blue "
        "indicates a negative contribution to the predicted "
        "class decision score. SHAP values are not probabilities."
    )

    # Downloadable assessment report
    st.subheader("Export Assessment")

    report = input_df.T.reset_index()
    report.columns = ["Indicator", "Value"]

    report.loc[len(report)] = [
        "Predicted Severity",
        prediction
    ]

    csv_report = report.to_csv(index=False)

    st.download_button(
        label="Download Assessment Report",
        data=csv_report,
        file_name="humanitarian_assessment.csv",
        mime="text/csv",
        on_click="ignore"
    )


st.divider()

st.header("Model Performance Analysis")

st.caption("Five-fold group-based cross-validation results")

performance = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "SVM",
        "Decision Tree",
        "Random Forest"
    ],
    "Accuracy": [84.55, 83.66, 77.47, 83.13],
    "Macro F1": [81.04, 81.80, 76.52, 81.96],
    "Critical Recall": [91.67, 95.83, 83.33, 91.67]
})

col1, col2 = st.columns(2)

with col1:
    st.subheader("Comparative Performance")

    st.bar_chart(
        performance,
        x="Model",
        y=["Accuracy", "Macro F1"],
        color=["#0D9488", "#64748B"],
        stack=False
    )

with col2:
    st.subheader("Very High Severity Recall")

    st.bar_chart(
        performance,
        x="Model",
        y="Critical Recall",
        color="#0D9488"
    )

st.subheader("Final Model Selection")

st.info(
    "Support Vector Machine was selected because "
    "it achieved the highest Very High severity "
    "recall of 95.83% during cross-validation, "
    "prioritizing critical crisis detection."
)

with st.expander("View Detailed Model Comparison"):
    st.dataframe(performance, hide_index=True)


# Independent test evaluation
import altair as alt

st.divider()

st.header("Independent Test Evaluation")

st.caption("SVM performance on 48 held-out observations")

classes = ["Low", "Medium", "High", "Very High"]

cm = pd.DataFrame(
    [
        [4, 0, 0, 0],
        [2, 14, 0, 0],
        [0, 2, 16, 0],
        [0, 0, 0, 10]
    ],
    index=classes,
    columns=classes
)

heatmap_data = (
    cm.rename_axis("Actual")
    .reset_index()
    .melt(
        id_vars="Actual",
        var_name="Predicted",
        value_name="Count"
    )
)

base = alt.Chart(heatmap_data).encode(
    x=alt.X(
        "Predicted:N",
        sort=classes,
        axis=alt.Axis(labelAngle=0)
    ),
    y=alt.Y("Actual:N", sort=classes)
)

heatmap = base.mark_rect().encode(
    color=alt.Color(
        "Count:Q",
        scale=alt.Scale(scheme="tealblues")
    ),
    tooltip=["Actual", "Predicted", "Count"]
)

labels = base.mark_text(
    fontSize=18,
    fontWeight="bold"
).encode(
    text="Count:Q",
    color=alt.condition(
        alt.datum.Count >= 8,
        alt.value("white"),
        alt.value("black")
    )
)

st.altair_chart(
    (heatmap + labels).properties(height=350),
    use_container_width=True
)

c1, c2, c3 = st.columns(3)

c1.metric("Correct Predictions", "44 / 48")
c2.metric("Misclassifications", "4 / 48")
c3.metric("Very High Recall", "100%")

st.info(
    "All 10 Very High severity test observations "
    "were correctly classified. Four observations "
    "were underestimated by one severity level."
)


st.divider()
# Global Explainable AI

st.divider()

st.header("Global Explainable AI")

st.write(
    "Understand the overall influence of humanitarian "
    "indicators on the SVM classification model."
)

col1, col2 = st.columns(2)

with col1:

    st.subheader("Permutation Feature Importance")

    permutation_chart = alt.Chart(
        permutation_df
    ).mark_bar(color="#0D9488").encode(
        x=alt.X(
            "Importance:Q",
            title="Mean Decrease in Macro F1"
        ),
        y=alt.Y(
            "Feature:N",
            sort="-x",
            title=None
        ),
        tooltip=["Feature", "Importance", "Std"]
    ).properties(height=350)

    st.altair_chart(
        permutation_chart,
        use_container_width=True
    )

    st.caption(
        "Measures the decrease in model performance "
        "when each indicator is randomly shuffled."
    )

with col2:

    st.subheader("Global SHAP Feature Importance")

    shap_chart = alt.Chart(
        shap_importance_df
    ).mark_bar(color="#9333EA").encode(
        x=alt.X(
            "Mean Absolute SHAP:Q",
            title="Mean Absolute SHAP Value"
        ),
        y=alt.Y(
            "Feature:N",
            sort="-x",
            title=None
        ),
        tooltip=["Feature", "Mean Absolute SHAP"]
    ).properties(height=350)

    st.altair_chart(
        shap_chart,
        use_container_width=True
    )

    st.caption(
        "Measures average absolute feature contributions "
        "across test observations and severity classes."
    )

st.info(
    "Feature importance explains model behaviour, "
    "not causal relationships between humanitarian indicators."
)

st.divider()


st.caption(
    "Research prototype for severity classification. "
    "Not a crisis forecasting or operational decision tool."
)
st.caption("Developed by Shiden Binto | Project Geneva")

