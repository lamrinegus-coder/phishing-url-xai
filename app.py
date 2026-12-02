import os
import sys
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
    layout="wide",
)


@st.cache_resource
def load_model_and_explainer():
    # Load saved XGBoost model and initialize SHAP TreeExplainer once
    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    explainer = shap.TreeExplainer(model)
    return model, explainer


def classify_risk(phishing_prob: float, high_threshold: float) -> tuple[str, str]:
    # Use slider threshold for HIGH RISK, half of it for MEDIUM RISK, below that LOW RISK
    medium_threshold = round(high_threshold * 0.5, 4)
    if phishing_prob >= high_threshold:
        return "HIGH RISK", "error"
    if phishing_prob >= medium_threshold:
        return "MEDIUM RISK", "warning"
    return "LOW RISK", "success"


def build_shap_table(feats_df: pd.DataFrame, shap_vals) -> pd.DataFrame:
    # Build ranked SHAP contribution table for all 21 URL features
    table = pd.DataFrame({
        "Feature": STRICT_URL_FEATURES,
        "Feature Value": [round(float(v), 4) for v in feats_df.iloc[0]],
        "SHAP Value": [round(float(s), 4) for s in shap_vals],
        "Abs Impact": [abs(float(s)) for s in shap_vals],
        "Direction": [
            "Legitimate (1)" if float(s) > 0 else "Phishing (0)"
            for s in shap_vals
        ],
    })
    return table.sort_values("Abs Impact", ascending=False).reset_index(drop=True)


st.title("Explainable Phishing URL Risk Assessor")
st.caption(
    "Analyzes URL structure using a live-trained XGBoost model and SHAP explanations "
    "(21 URL-only features, excluding URLSimilarityIndex)."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model file not found at `{MODEL_PATH}`. Run `python src/train_live_model.py` first."
    )
    st.stop()

model, explainer = load_model_and_explainer()

# Sidebar controls for risk threshold
st.sidebar.header("Risk Settings")
high_risk_threshold = st.sidebar.slider(
    "HIGH RISK Threshold (Phishing Prob)",
    min_value=0.30,
    max_value=0.95,
    value=0.70,
    step=0.05,
)
medium_risk_threshold = round(high_risk_threshold * 0.5, 4)
st.sidebar.caption(
    f"LOW RISK: < {medium_risk_threshold:.2f} | "
    f"MEDIUM RISK: {medium_risk_threshold:.2f} - {high_risk_threshold:.2f} | "
    f"HIGH RISK: >= {high_risk_threshold:.2f}"
)

tab_single, tab_batch = st.tabs(["Single URL Analysis", "Batch CSV URL Check"])

with tab_single:
    url_input = st.text_input(
        "Enter a URL to analyze",
        placeholder="https://www.uni-mainz.de",
    )
    if st.button("Analyze URL", type="primary"):
        cleaned_url = url_input.strip()
        if not cleaned_url:
            st.warning("Please enter a URL before clicking Analyze URL.")
        else:
            feats_df = extract_url_features(cleaned_url)
            probs = model.predict_proba(feats_df)[0]
            phishing_prob = float(probs[0])
            legit_prob = float(probs[1])
            risk_tier, status_type = classify_risk(phishing_prob, high_risk_threshold)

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
            shap_table = build_shap_table(feats_df, shap_vals)

            st.subheader("Top SHAP Feature Contributions (Chart)")
            st.bar_chart(
                shap_table.head(10).set_index("Feature")["SHAP Value"],
                width="stretch",
            )

            st.subheader("All 21 SHAP Feature Contributions (Table)")
            st.dataframe(
                shap_table.drop(columns=["Abs Impact"]),
                width="stretch",
                hide_index=True,
            )

with tab_batch:
    st.write("Upload a CSV file containing a `URL` column (or `url`).")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        url_col = None
        for candidate in ["URL", "url", "Url"]:
            if candidate in batch_df.columns:
                url_col = candidate
                break

        if url_col is None:
            st.error("CSV must contain a `URL` or `url` column.")
        else:
            urls = batch_df[url_col].fillna("").astype(str).str.strip().tolist()
            valid_urls = [u for u in urls if u]

            if not valid_urls:
                st.warning("No non-empty URLs found in the uploaded CSV.")
            else:
                feat_rows = [extract_url_features(u).iloc[0] for u in valid_urls]
                X_batch = pd.DataFrame(feat_rows)[STRICT_URL_FEATURES]
                probs_batch = model.predict_proba(X_batch)

                results = []
                for u, p in zip(valid_urls, probs_batch):
                    p_phish = float(p[0])
                    p_legit = float(p[1])
                    tier, _ = classify_risk(p_phish, high_risk_threshold)
                    results.append({
                        "URL": u,
                        "Risk Tier": tier,
                        "Phishing Prob": round(p_phish, 4),
                        "Legitimate Prob": round(p_legit, 4),
                    })

                results_df = pd.DataFrame(results)
                st.success(f"Analyzed {len(results_df)} URLs.")
                st.dataframe(results_df, width="stretch", hide_index=True)

                csv_bytes = results_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Batch Results as CSV",
                    data=csv_bytes,
                    file_name="url_risk_results.csv",
                    mime="text/csv",
                )

st.divider()
st.info(
    "Note: Predictions reflect structural URL patterns from the PhiUSIIL dataset "
    "and serve as a statistical risk signal rather than a security guarantee."
)