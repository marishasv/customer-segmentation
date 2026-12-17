"""Create a synthetic e-commerce customer dataset (600 customers) for the segmentation task."""
import numpy as np, pandas as pd

rng = np.random.default_rng(7)
N = 600
# name: (weight, age, income_lakh, spending_score, orders_per_year, avg_order_value, recency_days)
GROUPS = {
    "premium":  (0.18, (38, 5), (22, 4),  (80, 8),  (24, 5), (3200, 600), (15, 8)),
    "trend":    (0.24, (24, 3.5), (7, 2), (75, 10), (20, 5), (1100, 300), (20, 10)),
    "budget":   (0.26, (45, 8), (5, 1.5), (30, 10), (7, 3),  (700, 200),  (45, 20)),
    "affluent": (0.14, (50, 6), (24, 4),  (28, 9),  (5, 2),  (4200, 900), (60, 25)),
    "atrisk":   (0.18, (36, 9), (11, 4),  (45, 12), (4, 2),  (1500, 500), (190, 50)),
}
CATS = ["Electronics", "Fashion", "Home & Kitchen", "Groceries", "Beauty"]
CAT_P = {"premium": [.35, .25, .25, .05, .10], "trend": [.30, .40, .05, .05, .20],
         "budget": [.05, .15, .25, .50, .05], "affluent": [.30, .15, .40, .02, .13],
         "atrisk": [.25, .25, .20, .15, .15]}
CHANNELS = ["Mobile App", "Website", "Store"]
CH_P = {"premium": [.50, .35, .15], "trend": [.75, .20, .05], "budget": [.20, .25, .55],
        "affluent": [.20, .30, .50], "atrisk": [.30, .40, .30]}
CITIES = ["Chennai", "Bengaluru", "Hyderabad", "Mumbai", "Delhi", "Coimbatore", "Madurai", "Pune"]

names = list(GROUPS)
counts = (np.array([GROUPS[g][0] for g in names]) * N).round().astype(int)
counts[-1] = N - counts[:-1].sum()
rows = []
for g, c in zip(names, counts):
    _, age, inc, sc, od, aov, rec = GROUPS[g]
    for _ in range(c):
        orders = max(1, round(rng.normal(*od)))
        a = max(300, rng.normal(*aov))
        rows.append({
            "Age": int(np.clip(round(rng.normal(*age)), 18, 70)),
            "Gender": rng.choice(["Female", "Male"], p=[.52, .48]),
            "City": rng.choice(CITIES),
            "Annual_Income_Lakh": round(float(np.clip(rng.normal(*inc), 2, 40)), 1),
            "Spending_Score": int(np.clip(round(rng.normal(*sc)), 1, 100)),
            "Orders_Per_Year": int(orders),
            "Avg_Order_Value": int(round(a, -1)),
            "Recency_Days": int(np.clip(round(rng.normal(*rec)), 1, 365)),
            "Favourite_Category": rng.choice(CATS, p=CAT_P[g]),
            "Preferred_Channel": rng.choice(CHANNELS, p=CH_P[g]),
        })
df = pd.DataFrame(rows).sample(frac=1, random_state=7).reset_index(drop=True)
df.insert(0, "Customer_ID", [f"CUST-{1001 + i}" for i in range(len(df))])
df["Total_Spend"] = df["Orders_Per_Year"] * df["Avg_Order_Value"]
df.to_csv("customers.csv", index=False)
print(df.shape); print(df.head(3).to_string())
