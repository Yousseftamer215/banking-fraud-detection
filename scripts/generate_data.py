import argparse, os
import numpy as np
import pandas as pd

def generate(rows=30000, seed=42, output="data/bank_transactions.csv"):
    rng = np.random.default_rng(seed)
    hour = rng.integers(0, 24, rows)
    day = rng.integers(0, 7, rows)
    amount = np.clip(rng.lognormal(mean=3.4, sigma=1.0, size=rows), 1, 5000)
    avg_amount = np.clip(rng.lognormal(mean=3.2, sigma=.65, size=rows), 1, 1500)
    distance = np.clip(rng.exponential(scale=18, size=rows), 0, 500)
    recent = rng.poisson(lam=2.0, size=rows)
    account_age = rng.integers(1, 5000, rows)
    international = rng.binomial(1, .08, rows)
    device = rng.beta(5, 2, rows)
    categories = rng.choice(["grocery", "electronics", "travel", "fuel", "fashion", "other"], rows,
                            p=[.25,.12,.08,.15,.18,.22])
    channels = rng.choice(["POS", "online", "mobile"], rows, p=[.48,.32,.20])

    # A noisy synthetic risk process; no real customer or bank data is used.
    logit = (-5.0
             + .0012 * np.maximum(amount - 100, 0)
             + .018 * distance
             + .42 * recent
             + 1.35 * international
             + 1.15 * (hour <= 4)
             + .85 * (channels == "online")
             + 1.25 * (device < .25)
             + .00025 * np.maximum(800 - account_age, 0)
             + .55 * (amount > 3.5 * avg_amount))
    probability = 1 / (1 + np.exp(-logit))
    fraud = rng.binomial(1, np.clip(probability, 0, .85))
    df = pd.DataFrame({
        "transaction_id": [f"TX{i:08d}" for i in range(rows)],
        "transaction_amount": amount.round(2),
        "hour": hour,
        "day_of_week": day,
        "merchant_category": categories,
        "channel": channels,
        "distance_from_home_km": distance.round(2),
        "avg_customer_amount": avg_amount.round(2),
        "transactions_last_24h": recent,
        "account_age_days": account_age,
        "international": international,
        "device_trust_score": device.round(4),
        "is_fraud": fraud
    })
    # Add a small, reproducible amount of missingness to demonstrate cleaning.
    for col in ["distance_from_home_km", "device_trust_score"]:
        mask = rng.random(rows) < .008
        df.loc[mask, col] = np.nan
    os.makedirs(os.path.dirname(output), exist_ok=True)
    df.to_csv(output, index=False)
    print(f"Created {len(df):,} synthetic rows at {output}; fraud rate={df.is_fraud.mean():.3%}")
    return df

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=30000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="data/bank_transactions.csv")
    a=p.parse_args()
    generate(a.rows,a.seed,a.output)
