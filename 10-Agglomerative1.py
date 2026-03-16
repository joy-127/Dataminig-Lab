import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# --- Load dataset ---
df = pd.read_csv("C:/Users/Admin/Desktop/DataMining Lab/Datamining Lab Dataset/three.csv")
X = df.iloc[:, :-1]

# --- Hierarchical Clustering ---
hc = AgglomerativeClustering(n_clusters=3)
labels = hc.fit_predict(X)
print("Cluster labels (first 20):", labels[:20])



# --- 2. 2D Scatter Plot of Clusters ---
plt.figure(figsize=(6,5))
plt.scatter(X.iloc[:,0], X.iloc[:,1], c=labels, cmap='viridis', s=50)
plt.xlabel(X.columns[0])
plt.ylabel(X.columns[1])
plt.title("Agglomerative Clustering (2D view)")
plt.show()
