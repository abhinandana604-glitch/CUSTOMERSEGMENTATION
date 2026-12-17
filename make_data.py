"""Create a self-made Mall-Customers-style dataset (200 customers, 5 hidden behaviour groups)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
# (count, age mean/sd, income mean/sd (k$), spending mean/sd)
groups = [(40, 26, 4, 28, 7, 75, 9),    # young, low income, high spend
          (40, 43, 8, 28, 7, 20, 8),    # mid-age, low income, low spend
          (45, 42, 9, 55, 8, 50, 8),    # average
          (38, 32, 6, 88, 9, 82, 8),    # high income, high spend
          (37, 41, 8, 88, 9, 17, 8)]    # high income, low spend
rows = []
for n, am, asd, im, isd, sm, ssd in groups:
    rows.append(pd.DataFrame({"Age": rng.normal(am, asd, n).clip(18, 70).round(),
        "Annual Income (k$)": rng.normal(im, isd, n).clip(10, 140).round(),
        "Spending Score (1-100)": rng.normal(sm, ssd, n).clip(1, 99).round()}))
df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)
df.insert(0, "CustomerID", range(1, len(df) + 1))
df.insert(2, "Gender", rng.choice(["Male", "Female"], len(df), p=[0.44, 0.56]))
df.to_csv("data/customer_data.csv", index=False)
print(df.shape)
