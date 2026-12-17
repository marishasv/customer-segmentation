"""
Customer Segmentation with K-Means (scikit-learn).

Steps: load data -> scale features -> choose k (elbow + silhouette) -> fit K-Means
-> name and profile segments -> project to 2D with PCA -> export results.

Run:  python segmentation.py
Outputs: customers_segmented.csv, segment_summary.csv, results.json (used by the dashboard)
"""
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["Age", "Annual_Income_Lakh", "Spending_Score",
            "Orders_Per_Year", "Avg_Order_Value", "Recency_Days"]
K_RANGE = range(2, 9)
SEED = 42

df = pd.read_csv("customers.csv")
X = StandardScaler().fit_transform(df[FEATURES])

# 1) Choose k: elbow (inertia) and silhouette score
scan = []
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    scan.append({"k": k, "inertia": float(km.inertia_),
                 "silhouette": float(silhouette_score(X, km.labels_))})
best_k = max(scan, key=lambda r: r["silhouette"])["k"]
print("k scan:", [(r["k"], round(r["silhouette"], 3)) for r in scan], "-> best k =", best_k)

# 2) Final model
km = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(X)
df["Cluster"] = km.labels_
centers = pd.DataFrame(km.cluster_centers_, columns=FEATURES)  # z-scores


# 3) Name each cluster from its centre (z-scores: >0 above average, <0 below)
def name_cluster(c):
    if c["Recency_Days"] > 0.8:
        return "At-Risk / Lapsed"
    if c["Annual_Income_Lakh"] > 0.5 and c["Spending_Score"] > 0.5:
        return "Premium Loyalists"
    if c["Annual_Income_Lakh"] > 0.5:
        return "Affluent Savers"
    if c["Age"] < -0.5 and c["Spending_Score"] > 0.3:
        return "Young Trendsetters"
    return "Budget Conscious"


names = {}
for i, row in centers.iterrows():
    n = name_cluster(row)
    names[i] = n if n not in names.values() else f"{n} ({i + 1})"
df["Segment"] = df["Cluster"].map(names)

# 4) 2D map with PCA
pcs = PCA(n_components=2, random_state=SEED).fit(X)
xy = pcs.transform(X)
df["PC1"], df["PC2"] = xy[:, 0].round(3), xy[:, 1].round(3)
print("PCA explained variance:", pcs.explained_variance_ratio_.round(3))

# 5) Segment profiles
overall = df[FEATURES + ["Total_Spend"]].mean()
rows = []
for seg, g in df.groupby("Segment"):
    rows.append({
        "Segment": seg, "Customers": len(g), "Customers_%": round(100 * len(g) / len(df), 1),
        "Revenue_%": round(100 * g.Total_Spend.sum() / df.Total_Spend.sum(), 1),
        "Avg_Age": round(g.Age.mean(), 1), "Avg_Income_Lakh": round(g.Annual_Income_Lakh.mean(), 1),
        "Avg_Spending_Score": round(g.Spending_Score.mean(), 1),
        "Avg_Orders_Per_Year": round(g.Orders_Per_Year.mean(), 1),
        "Avg_Order_Value": round(g.Avg_Order_Value.mean()),
        "Avg_Recency_Days": round(g.Recency_Days.mean()),
        "Avg_Total_Spend": round(g.Total_Spend.mean()),
        "Top_Category": g.Favourite_Category.mode()[0], "Top_Channel": g.Preferred_Channel.mode()[0],
    })
summary = pd.DataFrame(rows).sort_values("Avg_Total_Spend", ascending=False)
print(summary.to_string(index=False))

# 6) Export
df.to_csv("customers_segmented.csv", index=False)
summary.to_csv("segment_summary.csv", index=False)

order = list(summary.Segment)
results = {
    "k": int(best_k), "silhouette": round(float(silhouette_score(X, km.labels_)), 3),
    "pca_variance": [round(float(v), 3) for v in pcs.explained_variance_ratio_],
    "scan": scan, "features": FEATURES, "segment_order": order,
    "overall": {k: round(float(v), 2) for k, v in overall.items()},
    "segments": json.loads(summary.to_json(orient="records")),
    "category_share": {s: (g.Favourite_Category.value_counts(normalize=True) * 100).round(1).to_dict()
                       for s, g in df.groupby("Segment")},
    "channel_share": {s: (g.Preferred_Channel.value_counts(normalize=True) * 100).round(1).to_dict()
                      for s, g in df.groupby("Segment")},
    "customers": [
        [r.Customer_ID, int(r.Age), r.Gender, r.City, float(r.Annual_Income_Lakh), int(r.Spending_Score),
         int(r.Orders_Per_Year), int(r.Avg_Order_Value), int(r.Recency_Days), int(r.Total_Spend),
         r.Favourite_Category, r.Preferred_Channel, order.index(r.Segment), float(r.PC1), float(r.PC2)]
        for r in df.itertuples()
    ],
    "customer_fields": ["id", "age", "gender", "city", "income", "score", "orders", "aov", "recency",
                        "spend", "category", "channel", "seg", "x", "y"],
}
with open("results.json", "w") as f:
    json.dump(results, f, separators=(",", ":"))
print("Saved customers_segmented.csv, segment_summary.csv, results.json")
