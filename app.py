"""
Cyber Attack Classification Dashboard (Streamlit)

Run with:  streamlit run app.py

Keep this file in the same folder as:
    model.pkl, scaler.pkl, label_encoder.pkl, features.pkl
Optional (for the demo):
    sample_input.csv   (200 unseen test rows, no target column)
"""
import os

import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Cyber Attack Classification Dashboard",
    page_icon="🛡️",
    layout="wide",
)


# ----------------------------------------------------------------------------
# Load the files saved from the notebook
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = pickle.load(open("model.pkl","rb"))           # trained Random Forest
    scaler = pickle.load(open("scaler.pkl",rb"))         # RobustScaler fitted on training data
    encoder = pickle.load(open("label_encoder.pkl","rb"))  # 0..6 -> attack names
    features = pickle.load(open("features.pkl","rb")     # the 34 feature names in training order
    return model, scaler, encoder, features


try:
    model, scaler, le, features = load_artifacts()
except FileNotFoundError as err:
    st.error(
        f"File not found: {err.filename}. Keep app.py in the same folder as "
        "model.pkl, scaler.pkl, label_encoder.pkl and features.pkl."
    )
    st.stop()

# RobustScaler stores the training median of every feature in center_
median_values = dict(zip(features, getattr(scaler, "center_", np.zeros(len(features)))))
importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)


@st.cache_data
def load_sample():
    """Optional demo file created in the notebook (sample_input.csv)."""
    if not os.path.exists("sample_input.csv"):
        return None
    data = pd.read_csv("sample_input.csv")
    data.columns = data.columns.str.strip()
    if all(f in data.columns for f in features):
        return data
    return None


sample_df = load_sample()

# ----------------------------------------------------------------------------
# Risk level (our own rule: attack severity + model confidence)
# ----------------------------------------------------------------------------
SEVERITY = {
    "Normal Traffic": 0,
    "Port Scanning": 1,
    "Brute Force": 2,
    "Web Attacks": 2,
    "Bots": 2,
    "DoS": 3,
    "DDoS": 3,
}
LEVELS = ["Low", "Medium", "High", "Critical"]


def risk_level(label, confidence):
    severity = SEVERITY.get(label, 2)
    if label == "Normal Traffic" and confidence < 80:
        severity = 1  # model is not sure the traffic is really normal
    return LEVELS[severity]


def show_risk_message(label, level, conf):
    if level == "Low":
        st.success(f"Traffic looks normal ({label}). Risk level: {level}")
    elif level == "Medium":
        if label == "Normal Traffic":
            st.info(
                f"Predicted {label}, but the model is only {conf:.0f}% sure (below 80%), "
                f"so the risk level is raised to {level}."
            )
        else:
            st.info(f"Suspicious activity: {label}. Risk level: {level}")
    elif level == "High":
        st.warning(f"Attack detected: {label}. Risk level: {level}")
    else:
        st.error(f"Critical attack detected: {label}. Risk level: {level}")


# ----------------------------------------------------------------------------
# Prediction (same preprocessing as training: same columns, same scaler)
# ----------------------------------------------------------------------------
def predict(df_in):
    X = df_in[features].astype(float)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(pd.Series(median_values))  # fill gaps with training medians
    X_scaled = scaler.transform(X)
    proba = model.predict_proba(X_scaled)
    labels = le.inverse_transform(proba.argmax(axis=1))
    confidence = proba.max(axis=1) * 100
    return labels, confidence, proba


# ----------------------------------------------------------------------------
# Session state for the manual input boxes
# ----------------------------------------------------------------------------
for f in features:
    st.session_state.setdefault(f"in_{f}", float(median_values[f]))


def reset_inputs():
    for f in features:
        st.session_state[f"in_{f}"] = float(median_values[f])


def load_random_sample():
    row = sample_df.sample(1).iloc[0]
    for f in features:
        st.session_state[f"in_{f}"] = float(row[f])


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.title("🛡️ Network IDS")
st.sidebar.write(
    "Classifies network traffic into Normal Traffic or a type of cyber attack "
    "using a Random Forest model trained on the CICIDS2017 data."
)
st.sidebar.markdown("**Traffic classes**")
st.sidebar.markdown("\n".join(f"- {name}" for name in le.classes_))
with st.sidebar.expander("Risk levels"):
    st.markdown(
        "- **Low**: Normal Traffic\n"
        "- **Medium**: Port Scanning (or uncertain Normal)\n"
        "- **High**: Brute Force, Web Attacks, Bots\n"
        "- **Critical**: DoS, DDoS"
    )

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("Cyber Attack Classification Dashboard")
st.caption("Network intrusion detection with Machine Learning (CICIDS2017)")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Model", "Random Forest")
k2.metric("Traffic classes", len(le.classes_))
k3.metric("Input features", len(features))
k4.metric("Test accuracy", "99.86%")

tab_manual, tab_batch, tab_perf, tab_feat, tab_about = st.tabs(
    ["🔍 Predict", "📁 Batch CSV", "📊 Model Performance", "⭐ Feature Importance", "ℹ️ About"]
)

# ----------------------------------------------------------------------------
# Tab 1: manual prediction
# ----------------------------------------------------------------------------
with tab_manual:
    st.subheader("Enter network traffic values")
    st.write(
        "The 8 most important features are shown first. All other features start at "
        "typical (median) values and can be changed under *More features*."
    )

    b1, b2, _ = st.columns([1, 1, 3])
    b1.button("Reset to typical values", on_click=reset_inputs)
    if sample_df is not None:
        b2.button("Load a random sample row", on_click=load_random_sample)

    top_features = importance.index[:8].tolist()
    other_features = [f for f in features if f not in top_features]

    cols = st.columns(4)
    for i, f in enumerate(top_features):
        cols[i % 4].number_input(f, key=f"in_{f}")

    with st.expander("More features"):
        cols_more = st.columns(4)
        for i, f in enumerate(other_features):
            cols_more[i % 4].number_input(f, key=f"in_{f}")

    if st.button("Predict", type="primary"):
        values = {f: st.session_state[f"in_{f}"] for f in features}
        with st.spinner("Analyzing traffic..."):
            labels, confidence, proba = predict(pd.DataFrame([values]))
        label, conf = labels[0], confidence[0]
        level = risk_level(label, conf)

        st.divider()
        show_risk_message(label, level, conf)

        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted class", label)
        r2.metric("Confidence", f"{conf:.2f}%")
        r3.metric("Risk level", level)

        if conf < 70:
            st.warning("Model confidence is low. Treat this prediction with caution.")

        left, right = st.columns([2, 1])
        probs = pd.Series(proba[0] * 100, index=le.classes_, name="Probability (%)")
        left.write("Probability of each class (%)")
        left.bar_chart(probs)
        right.write("Top 3 predictions")
        right.dataframe(probs.sort_values(ascending=False).head(3).round(2))

# ----------------------------------------------------------------------------
# Tab 2: batch prediction for a whole data file
# ----------------------------------------------------------------------------
# Data files kept next to app.py are loaded automatically (no upload needed).
# feature_engineered_data.csv is NOT listed: it is already scaled and must not be scaled again.
DATA_FILES = [
    "cleaned_data.csv",
    "selected_features_data.csv",
    "test_5000.csv",
    "sample_input.csv",
    "DS_Cyber_Attack_Classification.csv",
]
TRAINING_FILES = {"cleaned_data.csv", "selected_features_data.csv", "DS_Cyber_Attack_Classification.csv"}
available_files = [f for f in DATA_FILES if os.path.exists(f)]

TRAINING_NOTE = (
    "This file contains rows the model saw during training, so this number is higher than "
    "the real test accuracy (99.86%)."
)
UNSEEN_NOTE = "These rows were not used for training."
DISPLAY_LIMIT = 20000


def analyze(data):
    """Run the model on a DataFrame and return a compact results table."""
    labels, confidence, _ = predict(data)
    result = pd.DataFrame(
        {
            "Predicted Attack Type": labels,
            "Confidence (%)": confidence.round(2),
            "Risk Level": [risk_level(l, c) for l, c in zip(labels, confidence)],
        }
    )
    if "Attack Type" in data.columns:
        result["Actual Attack Type"] = data["Attack Type"].astype(str).values
    return pd.concat([result, data[features[:5]].reset_index(drop=True)], axis=1)


@st.cache_data(show_spinner=False)
def analyze_file(path, modified):
    """Read and analyze a file from the project folder (cached, so it runs only once)."""
    data = pd.read_csv(path)
    data.columns = data.columns.str.strip()
    missing = [c for c in features if c not in data.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return analyze(data)


@st.cache_data(show_spinner=False)
def make_csv(key, _result):
    return _result.to_csv(index=False).encode("utf-8")


def show_batch_results(result, source_name, note):
    suspicious = int((result["Predicted Attack Type"] != "Normal Traffic").sum())
    critical = int((result["Risk Level"] == "Critical").sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Flows analyzed", f"{len(result):,}")
    m2.metric("Suspicious flows", f"{suspicious:,}")
    m3.metric("Suspicious share", f"{suspicious / len(result) * 100:.1f}%")
    m4.metric("Critical flows", f"{critical:,}")

    if "Actual Attack Type" in result.columns:
        match = (result["Actual Attack Type"] == result["Predicted Attack Type"]).mean() * 100
        st.info(f"Matching predictions: {match:.2f}%. {note}")

    c1, c2 = st.columns(2)
    c1.write("Predicted attack types")
    c1.bar_chart(result["Predicted Attack Type"].value_counts())
    c2.write("Risk levels")
    c2.bar_chart(result["Risk Level"].value_counts().reindex(LEVELS).fillna(0))

    chosen = st.multiselect(
        "Filter by predicted attack type",
        options=sorted(result["Predicted Attack Type"].unique()),
    )
    shown = result[result["Predicted Attack Type"].isin(chosen)] if chosen else result

    st.write(f"Showing {min(len(shown), DISPLAY_LIMIT):,} of {len(shown):,} rows (download for all rows)")
    st.dataframe(shown.head(DISPLAY_LIMIT))

    st.download_button(
        "Download results (CSV)",
        make_csv((source_name, len(result)), result),
        file_name="predictions.csv",
        mime="text/csv",
    )


with tab_batch:
    st.subheader("Predict for a whole data file")

    if available_files:
        mode = st.radio("Data source", ["Project data file", "Upload a CSV"], horizontal=True)
    else:
        mode = "Upload a CSV"
        st.info(
            "No data file found in the project folder. Keep cleaned_data.csv next to app.py "
            "to load it automatically, or upload a CSV below."
        )

    if sample_df is not None:
        st.download_button(
            "Download demo file (sample_input.csv)",
            sample_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_input.csv",
            mime="text/csv",
        )

    if mode == "Project data file":
        chosen_file = st.selectbox("File from the project folder", available_files)
        st.write("The file is loaded and analyzed automatically. The first load of a large file can take a minute.")
        try:
            with st.spinner(f"Analyzing {chosen_file}..."):
                result = analyze_file(chosen_file, os.path.getmtime(chosen_file))
            note = TRAINING_NOTE if chosen_file in TRAINING_FILES else UNSEEN_NOTE
            show_batch_results(result, chosen_file, note)
        except ValueError as err:
            st.error(str(err))
    else:
        st.write(f"The file must contain the {len(features)} feature columns used in training.")
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            data = pd.read_csv(uploaded)
            data.columns = data.columns.str.strip()
            missing = [c for c in features if c not in data.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                with st.spinner(f"Analyzing {len(data):,} flows..."):
                    result = analyze(data)
                show_batch_results(result, uploaded.name, "")
        else:
            st.info("Upload a CSV file to see predictions.")

# ----------------------------------------------------------------------------
# Tab 3: model performance (numbers copied from the notebook evaluation)
# ----------------------------------------------------------------------------
with tab_perf:
    st.subheader("Random Forest on unseen test data (49,779 flows)")

    class_names = ["Bots", "Brute Force", "DDoS", "DoS", "Normal Traffic", "Port Scanning", "Web Attacks"]
    cm = np.array([
        [324, 0, 0, 0, 4, 0, 0],
        [0, 1517, 0, 2, 0, 0, 0],
        [0, 0, 11882, 0, 2, 0, 0],
        [0, 0, 0, 11878, 18, 0, 0],
        [13, 2, 3, 12, 11877, 6, 0],
        [0, 0, 0, 3, 1, 11881, 3],
        [0, 0, 0, 2, 1, 0, 348],
    ])
    tp = np.diag(cm)
    precision = tp / cm.sum(axis=0)
    recall = tp / cm.sum(axis=1)
    f1 = 2 * precision * recall / (precision + recall)

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Accuracy", f"{tp.sum() / cm.sum() * 100:.2f}%")
    p2.metric("Macro F1", f"{f1.mean():.4f}")
    p3.metric("AUC-ROC (OvR, macro)", "0.9999")
    p4.metric("Misclassified flows", f"{cm.sum() - tp.sum()} of {cm.sum():,}")

    left, right = st.columns([3, 2])

    with left:
        st.write("Confusion matrix")
        fig, ax = plt.subplots(figsize=(7, 5.5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)

    with right:
        st.write("Precision, recall and F1 for each class")
        report = pd.DataFrame(
            {"Precision": precision.round(3), "Recall": recall.round(3),
             "F1": f1.round(3), "Support": cm.sum(axis=1)},
            index=class_names,
        )
        st.dataframe(report)
        st.caption("Most errors are between Normal Traffic and Bots/DoS, which have similar flow patterns.")

    st.write("Model comparison")
    comparison = pd.DataFrame(
        {
            "Model": ["Random Forest", "Decision Tree", "Logistic Regression"],
            "Accuracy": [0.9986, 0.9980, 0.4310],
            "Macro F1": [0.9942, 0.9892, 0.2508],
        }
    ).set_index("Model")
    cc1, cc2 = st.columns(2)
    cc1.dataframe(comparison)
    cc2.bar_chart(comparison["Macro F1"])
    st.caption(
        "Logistic Regression failed to converge because the data is highly skewed and non-linear. "
        "These scores are for this dataset; real-world performance may be lower."
    )

# ----------------------------------------------------------------------------
# Tab 4: feature importance
# ----------------------------------------------------------------------------
with tab_feat:
    st.subheader("Which features does the model use most?")
    top_n = st.slider("Number of features to show", min_value=5, max_value=len(features), value=15)
    st.bar_chart(importance.head(top_n))
    with st.expander("Show full importance table"):
        st.dataframe(importance.rename("Importance").round(4))
    st.caption(
        "Packet length, TCP window size, destination port and flow duration contribute most. "
        "Destination port may be specific to this dataset."
    )

# ----------------------------------------------------------------------------
# Tab 5: about
# ----------------------------------------------------------------------------
with tab_about:
    st.subheader("About this project")
    st.markdown(
        """
**Problem:** network traffic contains both normal activity and cyber attacks. Checking it
manually is not practical, so a machine learning model classifies each flow.

**Pipeline**
1. Data collection and cleaning (missing values, invalid values, duplicates)
2. Exploratory data analysis (distribution, outliers, correlation)
3. Feature selection (17 highly correlated columns removed, 34 features kept)
4. Label encoding, stratified split, RobustScaler, SMOTE on training data only
5. Model comparison, hyperparameter tuning, evaluation
6. This Streamlit application

**Risk levels** are assigned by our own rule from the predicted attack and the model confidence:

| Risk | Traffic type |
|---|---|
| Low | Normal Traffic |
| Medium | Port Scanning (or Normal with low confidence) |
| High | Brute Force, Web Attacks, Bots |
| Critical | DoS, DDoS |

**Limitations:** the model is trained on one dataset where the classes are well separated,
so its accuracy on other networks may be lower.
"""
    )
