"""Choose k (elbow + silhouette), train K-Means, save model, scaler, labelled data and charts."""
import json, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples
from preprocess import load_and_clean, scale_features, FEATURES

sns.set_theme(style="whitegrid")
CH = "results/charts/"
df = load_and_clean(); X, scaler = scale_features(df)

# 1. Elbow + silhouette for k = 2..10
ks = list(range(2, 11)); inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertia.append(km.inertia_); sil.append(silhouette_score(X, km.labels_))
best_k = ks[int(np.argmax(sil))]
print("Silhouette by k:", dict(zip(ks, np.round(sil, 3))), "-> best k =", best_k)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ks, inertia, "o-"); ax[0].set(title="Elbow method", xlabel="k", ylabel="Inertia (WCSS)")
ax[1].plot(ks, sil, "o-", color="tab:green"); ax[1].axvline(best_k, ls="--", color="grey")
ax[1].set(title="Silhouette score by k", xlabel="k", ylabel="Score")
plt.tight_layout(); plt.savefig(CH + "elbow_silhouette.png", dpi=130); plt.close()

# 2. Final model
km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X)
df["Cluster"] = km.labels_
final_sil = silhouette_score(X, km.labels_)

# silhouette plot
sv = silhouette_samples(X, km.labels_); fig, ax = plt.subplots(figsize=(6, 5)); y = 10
for c in range(best_k):
    v = np.sort(sv[km.labels_ == c]); ax.fill_betweenx(np.arange(y, y + len(v)), 0, v, alpha=.8, label=f"Cluster {c}"); y += len(v) + 10
ax.axvline(final_sil, color="red", ls="--"); ax.set(title="Silhouette plot", xlabel="Silhouette value", yticks=[]); ax.legend()
plt.tight_layout(); plt.savefig(CH + "silhouette_plot.png", dpi=130); plt.close()

# 3. Name segments from their average income / spending
inc_med, sp_med = df[FEATURES[0]].median(), df[FEATURES[1]].median()
prof = df.groupby("Cluster").agg(Customers=("CustomerID", "count"), Avg_Age=("Age", "mean"),
        Avg_Income=(FEATURES[0], "mean"), Avg_Spending=(FEATURES[1], "mean")).round(1)
def name(r):
    hi_i, hi_s = r.Avg_Income >= 70, r.Avg_Spending >= 65
    lo_i, lo_s = r.Avg_Income < 40, r.Avg_Spending < 35
    if hi_i and hi_s: return "Premium Spenders"
    if hi_i and lo_s: return "Careful Wealthy"
    if lo_i and hi_s: return "Enthusiastic Young Shoppers"
    if lo_i and lo_s: return "Budget Savers"
    return "Mainstream Shoppers"
prof["Segment"] = prof.apply(name, axis=1)
df["Segment"] = df["Cluster"].map(prof["Segment"])
df.to_csv("data/segmented_customers.csv", index=False)
prof.to_csv("results/cluster_profiles.csv")

# 4. Cluster charts
fig, ax = plt.subplots(figsize=(7, 5.5))
sns.scatterplot(data=df, x=FEATURES[0], y=FEATURES[1], hue="Segment", palette="Set2", s=70, ax=ax)
cent = scaler.inverse_transform(km.cluster_centers_); ax.scatter(cent[:, 0], cent[:, 1], c="black", marker="X", s=200, label="Centroids")
ax.set_title(f"Customer segments (K-Means, k={best_k})"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(CH + "clusters_income_spending.png", dpi=130); plt.close()

pca = PCA(n_components=2, random_state=42); P = pca.fit_transform(X)
fig, ax = plt.subplots(figsize=(6.5, 5)); sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=df["Segment"], palette="Set2", s=60, ax=ax)
ax.set(title="Clusters in PCA space", xlabel="PC1", ylabel="PC2"); plt.tight_layout(); plt.savefig(CH + "clusters_pca.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(6.5, 4)); df["Segment"].value_counts().plot.barh(color=sns.color_palette("Set2"), ax=ax)
ax.set(title="Customers per segment", xlabel="Customers"); plt.tight_layout(); plt.savefig(CH + "segment_sizes.png", dpi=130); plt.close()

# 5. Save artefacts
joblib.dump(km, "models/kmeans_model.pkl"); joblib.dump(scaler, "models/scaler.pkl")
json.dump({"best_k": int(best_k), "silhouette": round(float(final_sil), 3),
           "k_values": ks, "inertia": [round(i, 1) for i in inertia], "silhouette_by_k": [round(s, 3) for s in sil],
           "profiles": prof.reset_index().to_dict("records")}, open("results/metrics.json", "w"), indent=2)
print(prof); print("Final silhouette:", round(final_sil, 3))
