"""Generate a small synthetic Telco-style dataset for testing the pipeline.

For the real project use the Kaggle dataset "Telco Customer Churn" (IBM sample data)
and save it as data/telco_churn.csv. This script is only a fallback so the code can
be run end to end without downloading anything.

Usage: python src/make_sample_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 3000

tenure = rng.integers(0, 73, N)
contract = rng.choice(["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.21, 0.24])
internet = rng.choice(["DSL", "Fiber optic", "No"], N, p=[0.34, 0.44, 0.22])
monthly = np.where(internet == "Fiber optic", rng.normal(90, 12, N),
                   np.where(internet == "DSL", rng.normal(55, 10, N), rng.normal(22, 4, N))).clip(18, 120).round(2)

df = pd.DataFrame({
    "customerID": [f"C{i:05d}" for i in range(N)],
    "gender": rng.choice(["Male", "Female"], N),
    "SeniorCitizen": rng.choice([0, 1], N, p=[0.84, 0.16]),
    "Partner": rng.choice(["Yes", "No"], N),
    "Dependents": rng.choice(["Yes", "No"], N, p=[0.3, 0.7]),
    "tenure": tenure,
    "PhoneService": rng.choice(["Yes", "No"], N, p=[0.9, 0.1]),
    "MultipleLines": rng.choice(["Yes", "No", "No phone service"], N),
    "InternetService": internet,
    "OnlineSecurity": rng.choice(["Yes", "No"], N),
    "TechSupport": rng.choice(["Yes", "No"], N),
    "StreamingTV": rng.choice(["Yes", "No"], N),
    "Contract": contract,
    "PaperlessBilling": rng.choice(["Yes", "No"], N, p=[0.6, 0.4]),
    "PaymentMethod": rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], N),
    "MonthlyCharges": monthly,
})
df["TotalCharges"] = (df["tenure"] * df["MonthlyCharges"]).round(2).astype(str)
df.loc[df["tenure"] == 0, "TotalCharges"] = " "  # same quirk as the real dataset

logit = (-1.0
         + 1.4 * (contract == "Month-to-month")
         - 1.2 * (contract == "Two year")
         + 0.8 * (internet == "Fiber optic")
         - 0.035 * tenure
         + 0.012 * (monthly - 65)
         + 0.4 * (df["TechSupport"] == "No")
         + 0.3 * (df["PaymentMethod"] == "Electronic check"))
prob = 1 / (1 + np.exp(-logit))
df["Churn"] = np.where(rng.random(N) < prob, "Yes", "No")

out = Path(__file__).resolve().parent.parent / "data" / "telco_churn.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"Saved {len(df)} rows to {out} (churn rate {(df.Churn == 'Yes').mean():.1%})")
