import os
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from url_feature_extractor import STRICT_URL_FEATURES, extract_url_features

# 1. Load dataset
csv_path = (
    "data/PhiUSIIL_Phishing_URL_Dataset.csv"
    if os.path.exists("data/PhiUSIIL_Phishing_URL_Dataset.csv")
    else "PhiUSIIL_Phishing_URL_Dataset.csv"
)
df = pd.read_csv(csv_path)

X = df[STRICT_URL_FEATURES]
y = df["label"]  # 1 = legitimate, 0 = phishing

# 2. Same 70% Train / 15% Validation / 15% Test split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# 3. Train XGBoost model
model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    n_jobs=-1,
    eval_metric="logloss",
)
model.fit(X_train, y_train)

# 4. Save trained model artifact for fast reuse
os.makedirs("models", exist_ok=True)
model_path = "models/xgb_phishing_model.json"
model.save_model(model_path)
print(f"Saved trained model to: {model_path}")

# 5. Final evaluation on the held-out Test set (35,370 rows)
y_test_pred = model.predict(X_test)
y_test_prob_legit = model.predict_proba(X_test)[:, 1]

print("\n--- Final Held-Out Test Set Evaluation (XGBoost) ---")
print(f"Accuracy : {accuracy_score(y_test, y_test_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_test_pred):.4f}")
print(f"Recall   : {recall_score(y_test, y_test_pred):.4f}")
print(f"F1-Score : {f1_score(y_test, y_test_pred):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_test_prob_legit):.4f}")
print("\nConfusion Matrix (rows=Actual [0,1], cols=Predicted [0,1]):")
print(confusion_matrix(y_test, y_test_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_test_pred, target_names=["Phishing (0)", "Legitimate (1)"]))

# 6. Test live raw URL extraction + SHAP explanation
explainer = shap.TreeExplainer(model)


def get_risk_tier(phishing_prob: float) -> str:
    if phishing_prob >= 0.70:
        return "HIGH RISK"
    if phishing_prob >= 0.30:
        return "MEDIUM RISK"
    return "LOW RISK"


def analyze_live_url(raw_url: str) -> None:
    feats_df = extract_url_features(raw_url)
    probs = model.predict_proba(feats_df)[0]
    phishing_prob = float(probs[0])
    shap_vals = explainer.shap_values(feats_df)[0]
    top_idx = np.argsort(np.abs(shap_vals))[::-1][:5]

    print("=" * 60)
    print(f"URL                 : {raw_url}")
    print(f"Phishing Probability: {phishing_prob:.4f}")
    print(f"Risk Tier           : {get_risk_tier(phishing_prob)}")
    print("Top 5 SHAP Drivers:")
    for idx in top_idx:
        feat = STRICT_URL_FEATURES[idx]
        val = feats_df.iloc[0, idx]
        s_val = float(shap_vals[idx])
        direction = "Legitimate (1)" if s_val > 0 else "Phishing (0)"
        print(f"  - {feat} = {round(float(val), 4)} | SHAP: {s_val:+.4f} -> {direction}")


analyze_live_url("http://192.168.1.45/login-verify/account?id=99812&redirect=true")
analyze_live_url("https://www.github.com")