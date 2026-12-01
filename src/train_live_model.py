import os
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from url_feature_extractor import STRICT_URL_FEATURES, extract_url_features

csv_path = (
    "data/PhiUSIIL_Phishing_URL_Dataset.csv"
    if os.path.exists("data/PhiUSIIL_Phishing_URL_Dataset.csv")
    else "PhiUSIIL_Phishing_URL_Dataset.csv"
)
df = pd.read_csv(csv_path)

# Extract live-consistent features for all URLs in the dataset
live_feature_rows = [extract_url_features(u).iloc[0] for u in df["URL"]]
X_live = pd.DataFrame(live_feature_rows)[STRICT_URL_FEATURES]
y = df["label"]  # 1 = legitimate, 0 = phishing

X_train, X_temp, y_train, y_temp = train_test_split(
    X_live, y, test_size=0.30, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    n_jobs=-1,
    eval_metric="logloss",
)
model.fit(X_train, y_train)

y_test_pred = model.predict(X_test)
print(f"Live-Model Test Accuracy : {accuracy_score(y_test, y_test_pred):.4f}")
print(f"Live-Model Test Precision: {precision_score(y_test, y_test_pred):.4f}")
print(f"Live-Model Test Recall   : {recall_score(y_test, y_test_pred):.4f}")
print(f"Live-Model Test F1-Score : {f1_score(y_test, y_test_pred):.4f}")

os.makedirs("models", exist_ok=True)
out_path = "models/xgb_live_url_model.json"
model.save_model(out_path)
print(f"Saved live-compatible model to: {out_path}")