import os
import pandas as pd

# Load dataset
csv_path = (
    "data/PhiUSIIL_Phishing_URL_Dataset.csv"
    if os.path.exists("data/PhiUSIIL_Phishing_URL_Dataset.csv")
    else "PhiUSIIL_Phishing_URL_Dataset.csv"
)
df = pd.read_csv(csv_path)

# Pick 3 legitimate rows to see exact URL strings vs recorded feature numbers
sample_legit = df[df["label"] == 1][
    [
        "URL",
        "URLLength",
        "DomainLength",
        "NoOfSubDomain",
        "NoOfLettersInURL",
        "LetterRatioInURL",
        "NoOfOtherSpecialCharsInURL",
        "SpacialCharRatioInURL",
        "CharContinuationRate",
        "URLCharProb",
        "TLDLegitimateProb",
    ]
].head(5)

print(sample_legit.to_string(index=False))