import os
import sys
import numpy as np
import pandas as pd
import shap
import streamlit as st
from xgboost import XGBClassifier

# Add src/ to sys.path so url_feature_extractor can be imported cleanly
SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from url_feature_extractor import STRICT_URL_FEATURES, extract_url_features

MODEL_PATH = os.path.join("models", "xgb_live_url_model.json")

st.set_page_config(
    page_title="Explainable Phishing URL Risk Assessor",
    page_icon="🛡️",
    layout="centered",
)


@st.cache_resource
def load_model_and_explainer():
    # Load saved XGBoost model and initialize SHAP TreeExplainer once
    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    explainer = shap.TreeExplainer(model)
    return model, explainer


def get_risk_tier(phishing_prob: float) -> tuple[str, str]:
    # Map phishing probability to risk tier label and UI badge style
    if phishing_prob >= 0.70:
        return "HIGH RISK", "error"
    if phishing_prob >= 0.30:
        return "MEDIUM RISK", "warning"
    return "LOW RISK", "success"


st.title("Explainable Phishing URL Risk Assessor")
st.caption(
    "Analyzes URL structure using a trained XGBoost model and SHAP explanations "
    "(21 URL-only features, excluding URLSimilarityIndex)."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model file not found at `{MODEL_PATH}`. Run `python src/train_live_model.py` first."
    )
    st.stop()

model, explainer = load_model_and_explainer()

url_input = st.text_input(
    "Enter a URL to analyze",
    placeholder="https://www.uni-mainz.de",
)

analyze_clicked = st.button("Analyze URL", type="primary")

if analyze_clicked:
    cleaned_url = url_input.strip()
    if not cleaned_url:
        st.warning("Please enter a URL before clicking Analyze URL.")
    else:
        feats_df = extract_url_features(cleaned_url)
        probs = model.predict_proba(feats_df)[0]
        phishing_prob = float(probs[0])
        legit_prob = float(probs[1])
        risk_tier, status_type = get_risk_tier(phishing_prob)

        st.divider()
        if status_type == "error":
            st.error(f"Risk Assessment: **{risk_tier}**")
        elif status_type == "warning":
            st.warning(f"Risk Assessment: **{risk_tier}**")
        else:
            st.success(f"Risk Assessment: **{risk_tier}**")

        col1, col2 = st.columns(2)
        col1.metric("Phishing Probability", f"{phishing_prob:.4f}")
        col2.metric("Legitimate Probability", f"{legit_prob:.4f}")

        shap_vals = explainer.shap_values(feats_df)[0]
        shap_table = pd.DataFrame({
            "Feature": STRICT_URL_FEATURES,
            "Feature Value": [round(float(v), 4) for v in feats_df.iloc[0]],
            "SHAP Value": [round(float(s), 4) for s in shap_vals],
            "Abs Impact": [abs(float(s)) for s in shap_vals],
            "Direction": [
                "Legitimate (1)" if float(s) > 0 else "Phishing (0)"
                for s in shap_vals
            ],
        }).sort_values("Abs Impact", ascending=False)

        st.subheader("Top SHAP Feature Contributions")
        st.bar_chart(shap_table.head(10).set_index("Feature")["SHAP Value"])
        st.dataframe(
            shap_table.drop(columns=["Abs Impact"]).head(10),
            width="stretch",
            hide_index=True,
        )

        st.info(
            "Note: Predictions reflect structural URL patterns from the PhiUSIIL dataset "
            "and serve as a statistical risk signal rather than a security guarantee."
        )