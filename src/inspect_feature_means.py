import os
import pandas as pd

from url_feature_extractor import STRICT_URL_FEATURES, extract_url_features

# 1. Load dataset
csv_path = (
    "data/PhiUSIIL_Phishing_URL_Dataset.csv"
    if os.path.exists("data/PhiUSIIL_Phishing_URL_Dataset.csv")
    else "PhiUSIIL_Phishing_URL_Dataset.csv"
)
df = pd.read_csv(csv_path)
# Load the dataset into a DataFrame

# 2. Compute feature means by class label
legit_means = df[df["label"] == 1][STRICT_URL_FEATURES].mean().round(3)
# Mean feature values for legitimate URLs (label = 1)

phish_means = df[df["label"] == 0][STRICT_URL_FEATURES].mean().round(3)
# Mean feature values for phishing URLs (label = 0)

# 3. Extract features for a sample live URL for side-by-side comparison
sample_url = "https://www.github.com"
sample_feats = extract_url_features(sample_url).iloc[0].round(3)
# Extracted live feature values for the sample URL

summary_df = pd.DataFrame({
    "Phishing (0) Mean": phish_means,
    "Legitimate (1) Mean": legit_means,
    "https://www.github.com": sample_feats,
})
# Combine class means and sample URL features into one table

print(summary_df.to_string())
# Print the full comparison table without truncation