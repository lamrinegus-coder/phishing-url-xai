# Explainable Phishing URL Risk Assessor (`phishing-url-xai`)

An interactive machine learning web application that assesses URL phishing risk, categorizes threat tiers (`LOW RISK`, `MEDIUM RISK`, `HIGH RISK`), and explains predictions using **SHAP** (`TreeExplainer`).

## Key Features

- **Live-Aligned XGBoost Model:** Trained on **21 URL-only structural features** extracted directly from URLs (`URLSimilarityIndex` excluded to prevent data leakage and distribution mismatch).
- **Explainable AI (SHAP):** Displays both a top-10 feature contribution bar chart and a full 21-feature SHAP attribution table for each analyzed URL.
- **Dynamic Risk Threshold Slider:** Adjust the `HIGH RISK` probability cutoff in real time from the sidebar (`MEDIUM RISK` automatically scales to half of the `HIGH RISK` threshold).
- **Single URL & Batch CSV Analysis:** Check individual URLs or upload a CSV file (`URL` / `url` column) to score multiple URLs and download results as CSV.

## Project Structure

```text
phishing-url-xai/
├── app.py                        # Streamlit web application (Single URL + Batch CSV + SHAP)
├── models/
│   └── xgb_live_url_model.json   # Live-compatible trained XGBoost model
├── src/
│   ├── url_feature_extractor.py  # Extracts 21 structural URL-only features
│   ├── train_live_model.py       # Trains live-compatible XGBoost model
│   ├── explore_data.py           # Dataset exploration script
│   └── train_models.py           # Baseline model comparison script
└── README.md
```
