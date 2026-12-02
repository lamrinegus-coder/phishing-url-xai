import os
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# 1. Load dataset
csv_path = (
    "data/PhiUSIIL_Phishing_URL_Dataset.csv"
    if os.path.exists("data/PhiUSIIL_Phishing_URL_Dataset.csv")
    else "PhiUSIIL_Phishing_URL_Dataset.csv"
)
df = pd.read_csv(csv_path)

# 2. Pure URL numeric features (no URLSimilarityIndex)
strict_url_features = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "CharContinuationRate",
    "TLDLegitimateProb",
    "URLCharProb",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
]

X = df[strict_url_features]
y = df["label"]

# 3. Same 70% Train / 15% Validation / 15% Test split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# 4. Train best-performing model (XGBoost)
model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    n_jobs=-1,
    eval_metric="logloss",
)
model.fit(X_train, y_train)

# 5. Compute SHAP values on a validation sample for speed
X_val_sample = X_val.sample(n=3000, random_state=42)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_val_sample)

# 6. Rank features by mean absolute SHAP impact
mean_abs_shap = pd.Series(
    abs(shap_values).mean(axis=0), index=strict_url_features
).sort_values(ascending=False)

print("\n--- Top 10 Features by Mean |SHAP| Value ---")
print(mean_abs_shap.head(10).round(4))