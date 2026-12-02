import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# 1. Load dataset
csv_path = (
    "data/PhiUSIIL_Phishing_URL_Dataset.csv"
    if os.path.exists("data/PhiUSIIL_Phishing_URL_Dataset.csv")
    else "PhiUSIIL_Phishing_URL_Dataset.csv"
)
df = pd.read_csv(csv_path)

# 2. Select ONLY URL-based numeric features (no webpage HTML scraping needed)
url_features = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "URLSimilarityIndex",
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

X = df[url_features]
y = df["label"]  # 1 = legitimate, 0 = phishing

# 3. Three-way split: 70% Train, 15% Validation, 15% Test
# First split off 70% Train and 30% Temp (Validation + Test)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# Next split the 30% Temp equally into 15% Validation and 15% Test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print(f"Train rows     : {len(X_train)} (70%)")
print(f"Validation rows: {len(X_val)} (15%)")
print(f"Test rows      : {len(X_test)} (15%)")

# 4. Train our baseline Random Forest on the Training Set
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 5. Evaluate on the VALIDATION set (leaving Test untouched until the end!)
y_val_pred = model.predict(X_val)

print("\n--- Baseline Random Forest Validation Results ---")
print(f"Accuracy : {accuracy_score(y_val, y_val_pred):.4f}")
print(f"Precision: {precision_score(y_val, y_val_pred):.4f}")
print(f"Recall   : {recall_score(y_val, y_val_pred):.4f}")
print(f"F1-Score : {f1_score(y_val, y_val_pred):.4f}")
print("\nDetailed Validation Report:")
print(classification_report(y_val, y_val_pred, target_names=["Phishing (0)", "Legitimate (1)"]))

# 7. Inspect top 10 most important features
importances = pd.Series(model.feature_importances_, index=url_features).sort_values(ascending=False)
print("\nTop 10 Most Important Features:")
print(importances.head(10))

# 8. Check validation score WITHOUT URLSimilarityIndex
strict_features = [c for c in url_features if c != "URLSimilarityIndex"]
X_train_s, X_val_s = X_train[strict_features], X_val[strict_features]

strict_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
strict_model.fit(X_train_s, y_train)
val_pred_s = strict_model.predict(X_val_s)

print("\n--- Without URLSimilarityIndex (Validation) ---")
print(f"Accuracy : {accuracy_score(y_val, val_pred_s):.4f}")
print(f"Precision: {precision_score(y_val, val_pred_s):.4f}")
print(f"Recall   : {recall_score(y_val, val_pred_s):.4f}")
print(f"F1-Score : {f1_score(y_val, val_pred_s):.4f}")