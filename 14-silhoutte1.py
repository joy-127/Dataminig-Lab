import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/three.csv")
X = df.iloc[:, :-1]

# Apply K-Means
k = 3
km = KMeans(n_clusters=k, random_state=42)
labels = km.fit_predict(X)

# Calculate Silhouette Score
score = silhouette_score(X, labels)
print(f"Silhouette Score for K={k}: {score:.4f}")

# Calculate silhouette values for each sample
sil_values = silhouette_samples(X, labels)

# Plot silhouette plot
y_lower = 10
plt.figure(figsize=(8, 6))

for i in range(k):
    ith_cluster_silhouette = sil_values[labels == i]
    ith_cluster_silhouette.sort()
    
    size_cluster_i = ith_cluster_silhouette.shape[0]
    y_upper = y_lower + size_cluster_i
    
    color = plt.cm.nipy_spectral(float(i) / k)
    plt.fill_betweenx(np.arange(y_lower, y_upper),
                      0, ith_cluster_silhouette,
                      facecolor=color, edgecolor=color, alpha=0.7)
    
    plt.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
    
    y_lower = y_upper + 10  # 10 for spacing between clusters

plt.title("Silhouette plot for K-Means clustering")
plt.xlabel("Silhouette coefficient values")
plt.ylabel("Cluster label")
plt.axvline(x=score, color="red", linestyle="--", label=f"Average Score = {score:.2f}")
plt.legend()
plt.show()

# Optional: Scatter plot of clusters using first two features
plt.figure(figsize=(6,5))
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=labels, cmap='viridis')
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.title("K-Means Clusters (K=3)")
plt.show()
