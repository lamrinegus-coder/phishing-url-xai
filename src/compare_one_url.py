import os
import pandas as pd

from url_feature_extractor import STRICT_URL_FEATURES, extract_url_features

csv_path = (
    "data/PhiUSIIL_Phishing_URL_Dataset.csv"
    if os.path.exists("data/PhiUSIIL_Phishing_URL_Dataset.csv")
    else "PhiUSIIL_Phishing_URL_Dataset.csv"
)
df = pd.read_csv(csv_path)

target_url = "https://www.uni-mainz.de"
matches = df[df["URL"] == target_url]

if not matches.empty:
    dataset_row = matches.iloc[0][STRICT_URL_FEATURES]
    live_row = extract_url_features(target_url).iloc[0]
    comp = pd.DataFrame({
        "Dataset Row": dataset_row,
        "Live Extractor": live_row,
        "Diff (Live - Dataset)": live_row - dataset_row,
    })
    print(comp.to_string())
else:
    print("URL not found in dataset.")