import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import shap
import streamlit as st
import xgboost as xgb

# Ensure project root and src/ are importable
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from url_feature_extractor import extract_url_features

MODEL_PATH = os.path.join(BASE_DIR, "models", "xgb_live_url_model.json")

st.set_page_config(
    page_title="Phishing URL Risk Assessor | SOC XAI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean SOC styling
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .verdict-box {
        padding: 1rem 1.25rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        margin-bottom: 0.75rem;
    }
    .verdict-high {
        background-color: rgba(220, 38, 38, 0.12);
        border-left: 5px solid #dc2626;
    }
    .verdict-low {
        background-color: rgba(22, 163, 74, 0.12);
        border-left: 5px solid #16a34a;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_and_explainer():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    explainer = shap.TreeExplainer(model)
    return model, explainer


def predict_single_url(url: str, model, explainer):
    raw_features = extract_url_features(url)
    booster_names = model.get_booster().feature_names

    if isinstance(raw_features, dict):
        feature_names = booster_names if booster_names else list(raw_features.keys())
        row = {name: raw_features.get(name, 0.0) for name in feature_names}
        df_features = pd.DataFrame([row], columns=feature_names)
    elif isinstance(raw_features, pd.DataFrame):
        feature_names = booster_names if booster_names else list(raw_features.columns)
        df_features = raw_features.reindex(columns=feature_names, fill_value=0.0)
    else:
        arr = np.asarray(raw_features).reshape(1, -1)
        feature_names = (
            booster_names
            if booster_names and len(booster_names) == arr.shape[1]
            else [f"f{i}" for i in range(arr.shape[1])]
        )
        df_features = pd.DataFrame(arr, columns=feature_names)

    # Model class 1 = legitimate; invert so prob = phishing risk
    benign_prob = float(model.predict_proba(df_features)[0][1])
    prob = 1.0 - benign_prob

    shap_values = explainer.shap_values(df_features)
    if isinstance(shap_values, list):
        sv = np.asarray(shap_values[1])[0]
    else:
        sv_arr = np.asarray(shap_values)
        if sv_arr.ndim == 3:
            sv = sv_arr[0, :, 1]
        else:
            sv = sv_arr[0]

    # Flip sign so positive SHAP = increases phishing risk
    sv = -np.asarray(sv, dtype=float)

    shap_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Feature Value": df_features.iloc[0].values,
            "SHAP Value": sv,
            "Abs SHAP": np.abs(sv),
            "Direction": [
                "Increases Risk (Phishing)" if v > 0 else "Lowers Risk (Benign)"
                for v in sv
            ],
        }
    ).sort_values(by="Abs SHAP", ascending=False).reset_index(drop=True)

    return prob, df_features, shap_df


def render_probability_bar(prob: float, threshold: float):
    pct = max(0.0, min(100.0, prob * 100.0))
    thresh_pct = max(0.0, min(100.0, threshold * 100.0))
    bar_color = "#dc2626" if prob >= threshold else "#16a34a"

    st.markdown(
        f"""
        <div style="margin: 0.5rem 0 1rem 0;">
            <div style="display:flex; justify-content:space-between; font-size:0.9rem; margin-bottom:4px;">
                <span><strong>Phishing Probability:</strong> {pct:.1f}%</span>
                <span><strong>Risk Cutoff:</strong> {thresh_pct:.1f}%</span>
            </div>
            <div style="position:relative; width:100%; height:22px; background:#e5e7eb; border-radius:11px; overflow:visible;">
                <div style="width:{pct:.1f}%; height:100%; background:{bar_color}; border-radius:11px; transition:width 0.25s ease;"></div>
                <div title="Risk Threshold ({thresh_pct:.0f}%)" style="position:absolute; top:-4px; left:{thresh_pct:.1f}%; width:3px; height:30px; background:#111827;"></div>
            </div>
            <div style="font-size:0.78rem; color:#6b7280; margin-top:4px;">
                Vertical marker shows your active threshold ({threshold:.2f}). Scores at or above the marker trigger HIGH RISK.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- Sidebar Controls ---
with st.sidebar:
    st.title("🛡️ SOC Controls")
    threshold = st.slider(
        "Risk Threshold Cutoff",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="URLs with phishing probability greater than or equal to this value are flagged as HIGH RISK.",
    )
    st.divider()
    st.markdown("**Model Architecture**")
    st.caption("• Classifier: XGBoost (`xgb_live_url_model.json`)")
    st.caption("• Features: 21 URL-only structural features")
    st.caption("• Explainability: TreeSHAP attributions")

# --- Load Model ---
try:
    model, explainer = load_model_and_explainer()
except Exception as exc:
    st.error(f"Failed to load model or explainer: {exc}")
    st.stop()

# --- Header ---
st.title("Phishing URL Risk Assessor")
st.caption(
    "Explainable structural URL threat assessment powered by XGBoost and SHAP attributions."
)

tab_single, tab_batch, tab_history = st.tabs(
    ["🔍 Single URL Scanner", "📂 Batch CSV Audit", "🕒 Scan History"]
)

# --- Tab 1: Single URL Scanner ---
with tab_single:
    col_input, col_samples = st.columns([3, 1])

    with col_input:
        url_input = st.text_input(
            "Target URL",
            placeholder="https://example.com/login/verify",
            help="Enter a full URL including http:// or https://",
        )
    with col_samples:
        sample_choice = st.selectbox(
            "Quick Samples",
            [
                "Select a sample...",
                "https://www.google.com",
                "http://login-verify-account-update.security-check-xyz.com/auth",
                "http://192.168.1.45/banking/signin.php",
            ],
        )
        if sample_choice != "Select a sample..." and not url_input:
            url_input = sample_choice

    analyze_clicked = st.button("Analyze URL", type="primary", use_container_width=False)

    if analyze_clicked:
        target_url = (url_input or "").strip()
        if not target_url:
            st.warning("Please enter a URL to analyze.")
        else:
            with st.spinner("Extracting URL features and computing SHAP explanations..."):
                prob, df_feat, shap_df = predict_single_url(target_url, model, explainer)

            is_high_risk = prob >= threshold
            verdict_label = "HIGH RISK" if is_high_risk else "LOW RISK"
            top_driver = shap_df.iloc[0]["Feature"] if not shap_df.empty else "N/A"

            if "scan_history" not in st.session_state:
                st.session_state.scan_history = []
            st.session_state.scan_history.insert(
                0,
                {
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "URL": target_url,
                    "Probability": round(prob, 4),
                    "Threshold": threshold,
                    "Verdict": verdict_label,
                    "Top Driver": top_driver,
                },
            )

            # 1. Top KPI Bar
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Risk Verdict", verdict_label)
            k2.metric("Phishing Probability", f"{prob * 100:.1f}%")
            k3.metric("Active Threshold", f"{threshold * 100:.0f}%")
            k4.metric("Top Risk Driver", top_driver)

            # 2. Verdict Banner + Probability Bar
            box_class = "verdict-high" if is_high_risk else "verdict-low"
            summary_msg = (
                "Structural URL patterns strongly match phishing indicators above your threshold."
                if is_high_risk
                else "Structural URL patterns remain below your active phishing risk threshold."
            )
            st.markdown(
                f"""
                <div class="verdict-box {box_class}">
                    <strong>Verdict: {verdict_label}</strong> — {summary_msg}<br/>
                    <span style="font-size:0.85rem; opacity:0.85;">Target: <code>{target_url}</code></span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_probability_bar(prob, threshold)

            # 3. SHAP Top-10 Chart + Full Feature Table
            st.subheader("SHAP Feature Attribution")
            top10_df = shap_df.head(10).iloc[::-1]
            chart_data = top10_df.set_index("Feature")["SHAP Value"]
            st.bar_chart(chart_data, horizontal=True, height=340)

            with st.expander("View Full SHAP Attribution Table", expanded=False):
                st.dataframe(
                    shap_df[["Feature", "Feature Value", "SHAP Value", "Direction"]],
                    use_container_width=True,
                    hide_index=True,
                )

# --- Tab 2: Batch CSV Audit ---
with tab_batch:
    st.markdown("Upload a CSV file containing a **`url`** column to score multiple URLs.")
    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        url_col = next(
            (c for c in batch_df.columns if c.strip().lower() == "url"), None
        )
        if url_col is None:
            st.error("CSV must contain a `url` column.")
        else:
            if st.button("Run Batch Risk Scan", type="primary"):
                results = []
                progress = st.progress(0)
                total = len(batch_df)
                for idx, raw_u in enumerate(batch_df[url_col].astype(str)):
                    clean_u = raw_u.strip()
                    p_val, _, s_df = predict_single_url(clean_u, model, explainer)
                    results.append(
                        {
                            "url": clean_u,
                            "phishing_probability": round(p_val, 4),
                            "risk_verdict": "HIGH RISK" if p_val >= threshold else "LOW RISK",
                            "top_feature": s_df.iloc[0]["Feature"] if not s_df.empty else "",
                        }
                    )
                    progress.progress((idx + 1) / max(total, 1))

                out_df = pd.DataFrame(results)
                st.success(f"Scanned {len(out_df)} URLs at threshold {threshold:.2f}.")
                st.dataframe(out_df, use_container_width=True, hide_index=True)

# --- Tab 3: Scan History ---
with tab_history:
    history = st.session_state.get("scan_history", [])
    if not history:
        st.info("No URLs scanned yet in this session. Run a check in Single URL Scanner.")
    else:
        st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)