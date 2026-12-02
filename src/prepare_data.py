import os
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load dataset (adjust path if your CSV is in the root folder instead of data/)
csv_path = (
    "data/PhiUSIIL_Phishing_URL_Dataset.csv"
    if os.path.exists("data/PhiUSIIL_Phishing_URL_Dataset.csv")
    else "PhiUSIIL_Phishing_URL_Dataset.csv"
)
df = pd.read_csv(csv_path)

# 2. Check column data types
print("Data types summary:")
print(df.dtypes.value_counts())

# 3. Separate target ('label') and drop raw string columns for our first numeric tabular test
target_col = "label"
drop_cols = ["URL", "Domain", "TLD", "Title"]
existing_drops = [c for c in drop_cols if c in df.columns]

X = df.drop(columns=[target_col] + existing_drops)
y = df[target_col]

# Keep only numeric columns for a clean first baseline
non_numeric = X.select_dtypes(exclude=["number"]).columns.tolist()
if non_numeric:
    print("\nDropping non-numeric columns for numeric baseline:", non_numeric)
    X = X.drop(columns=non_numeric)

print("\nFeatures shape (X):", X.shape)
print("Target shape (y):", y.shape)

# 4. Split 80% train / 20% test (stratified keeps the same 0/1 ratio in both)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining set rows:", X_train.shape[0])
print("Testing set rows:", X_test.shape[0])