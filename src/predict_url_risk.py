import os
# Import os to check file paths

import numpy as np
# Import numpy for numerical operations

import pandas as pd
# Import pandas for tabular data handling

import shap
# Import shap for model explainability

from sklearn.model_selection import train_test_split
# Import train_test_split to divide the dataset

from xgboost import XGBClassifier
# Import XGBClassifier for gradient-boosted tree modeling

# 1. Load dataset
csv_path = (
    "data/PhiUSIIL_Phishing_URL_Dataset.csv"
    if os.path.exists("data/PhiUSIIL_Phishing_URL_Dataset.csv")
    else "PhiUSIIL_Phishing_URL_Dataset.csv"
)
# Resolve the CSV file location

df = pd.read_csv(csv_path)
# Load the dataset into a DataFrame

# 2. Pure URL numeric features (excluding URLSimilarityIndex)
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
# Use only 21 URL-based numeric features

X = df[strict_url_features]
# Select feature columns

y = df["label"]  # 1 = legitimate, 0 = phishing
# Select target label column

# 3. Same 70% Train / 15% Validation / 15% Test split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
# Split 70% for training and 30% for temporary holdout

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)
# Split the 30% holdout evenly into 15% validation and 15% test

# 4. Train XGBoost model
model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    n_jobs=-1,
    eval_metric="logloss",
)
# Initialize the XGBoost classifier

model.fit(X_train, y_train)
# Fit the model on the training set

# 5. Create SHAP explainer once
explainer = shap.TreeExplainer(model)
# Build a TreeExplainer for the trained XGBoost model

# Plain descriptions for key URL features
feature_notes = {
    "IsHTTPS": "Whether HTTPS is used",
    "DomainLength": "Length of the domain name",
    "NoOfOtherSpecialCharsInURL": "Count of other special characters in URL",
    "LetterRatioInURL": "Ratio of letters in URL",
    "URLLength": "Total character length of the URL",
    "NoOfDegitsInURL": "Count of digits in URL",
    "CharContinuationRate": "Character continuation rate",
    "TLDLegitimateProb": "Legitimacy probability of the top-level domain",
    "NoOfSubDomain": "Number of subdomains",
    "DegitRatioInURL": "Ratio of digits in URL",
}
# Map feature names to readable descriptions

def get_risk_tier(phishing_prob):
    # Map phishing probability to a risk tier
    if phishing_prob >= 0.70:
        return "HIGH RISK"
    elif phishing_prob >= 0.30:
        return "MEDIUM RISK"
    else:
        return "LOW RISK"

def explain_single_row(row_df, actual_label=None):
    # Compute prediction probabilities, risk tier, and top SHAP feature impacts for one row
    probs = model.predict_proba(row_df)[0]
    # probs[0] = Phishing (0) probability, probs[1] = Legitimate (1) probability

    phishing_prob = float(probs[0])
    # Convert phishing probability to standard float

    risk_tier = get_risk_tier(phishing_prob)
    # Determine risk tier from phishing probability

    shap_vals = explainer.shap_values(row_df)[0]
    # Compute per-feature SHAP values for this single row

    # Sort features by absolute SHAP impact for this single row
    top_indices = np.argsort(np.abs(shap_vals))[::-1][:5]
    # Select indices of the top 5 most influential features for this row

    print("=" * 55)
    print(f"Phishing Probability : {phishing_prob:.4f}")
    print(f"Legitimate Probability: {float(probs[1]):.4f}")
    print(f"Risk Tier           : {risk_tier}")
    if actual_label is not None:
        label_text = "Legitimate (1)" if actual_label == 1 else "Phishing (0)"
        print(f"Actual Dataset Label: {label_text}")
    print("\nTop 5 SHAP Factors for This URL:")
    for idx in top_indices:
        feat = strict_url_features[idx]
        val = row_df.iloc[0, idx]
        s_val = float(shap_vals[idx])
        note = feature_notes.get(feat, feat)
        # Positive SHAP pushes toward class 1 (Legitimate); negative SHAP pushes toward class 0 (Phishing)
        direction = "Pushes toward Legitimate (1)" if s_val > 0 else "Pushes toward Phishing (0)"
        print(f"  - {feat} ({note}) = {val} | SHAP: {s_val:+.4f} -> {direction}")

# 6. Test on one Phishing example and one Legitimate example from Validation set
phishing_idx = y_val[y_val == 0].index[0]
# Pick the first actual phishing row from the validation set

legit_idx = y_val[y_val == 1].index[0]
# Pick the first actual legitimate row from the validation set

print("\n--- Sample 1: Actual Phishing URL from Validation ---")
explain_single_row(X_val.loc[[phishing_idx]], actual_label=y_val.loc[phishing_idx])

print("\n--- Sample 2: Actual Legitimate URL from Validation ---")
explain_single_row(X_val.loc[[legit_idx]], actual_label=y_val.loc[legit_idx])