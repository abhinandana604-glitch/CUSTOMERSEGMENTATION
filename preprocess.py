"""Cleaning and scaling for the customer segmentation project."""
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]

def load_and_clean(path="data/customer_data.csv"):
    df = pd.read_csv(path).drop_duplicates()
    df = df.dropna(subset=FEATURES)
    return df.reset_index(drop=True)

def scale_features(df, features=FEATURES):
    scaler = StandardScaler()
    X = scaler.fit_transform(df[features])
    return X, scaler

if __name__ == "__main__":
    d = load_and_clean()
    X, _ = scale_features(d)
    print(d.describe().round(1)); print("Scaled mean:", X.mean(0).round(3), "std:", X.std(0).round(3))
