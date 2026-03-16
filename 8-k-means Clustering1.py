import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/three.csv")
X = df.iloc[:, :-1]

# --- K-Means clustering ---
kmeans = KMeans(n_clusters=3, random_state=42)
labels = kmeans.fit_predict(X)
print("Cluster Centers:\n", kmeans.cluster_centers_)

# --- 2D Scatter Plot ---
plt.figure(figsize=(6,5))
plt.scatter(X.iloc[:,0], X.iloc[:,1], c=labels, cmap='viridis', s=50, label='Data points')

# Plot cluster centers
plt.scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1], c='red', s=200, marker='X', label='Centers')

plt.xlabel(X.columns[0])
plt.ylabel(X.columns[1])
plt.title("K-Means Clustering (2D view)")
plt.legend()
plt.show()
